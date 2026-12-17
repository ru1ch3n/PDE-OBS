"""pdeobs.bench A02 (INFO-EXT / INFO-fix, phase 2 part C): synthetic checks of the verbatim ports, campaign fixtures through the
bridge and data-gated recomputations of stored results.

Synthetic tests: CPU, deterministic, small arrays. Fixture tests (campaign bridge, separate process) skip without
PDEOBS_REBUTTAL_CODE (+ PDEOBS_REBUTTAL_STACK for calls that import pdeobs) / PDEOBS_REX_CODE. Data-gated tests skip without
  PDEOBS_BENCH_REB_RESULTS   follow-up results root holding rev_info_ext_v1/ (and rev_info_v1/, rev_rino_v1/)
  PDEOBS_BENCH_REX_RESULTS   expansion results root holding info_fix/<step>/main/
  PDEOBS_BENCH_OCT_RESULTS   October per-record exports root holding part-A/update_20261021/per_record/v2eval7.csv.gz
  PDEOBS_BENCH_V2_ROOT       the V2 store (v2_<pde>_<ell>_ref128/)
Tolerances: identical arithmetic in the same interpreter is compared exactly or at the T1 statistics gate 1e-12 (the deployment
record means sum in set order, which the hash seed of each process changes at the ulp level); recomputations of stored rows are T1
(<= 1e-10 relative per value: eigensolvers and least squares of another process / BLAS build).
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import shutil
import warnings
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

from pdeobs.bench.analyses import info_ext as IE
from pdeobs.bench.analyses import info_fix as FX
from pdeobs.bench.data import PopulationError
from pdeobs.bench.keys import ALIASES, AliasNotice
from pdeobs.bench.records import PoolingError
from pdeobs.revision import information as F
from pdeobs.revision.stats import ParentResamples

REPO = Path(__file__).resolve().parents[1]
FORMAL = (1101, 1102, 1103)
REGIMES = ("low", "medium", "high")


# ---------------------------------------------------------------------------------------------------------------- helpers
def _same(a, b, rel=0.0, path="$"):
    """Recursive equality: strings / ints / bools exact, floats exact (rel 0) or within ``rel``, NaN == NaN, dict keys as str."""
    if isinstance(a, dict) and isinstance(b, dict):
        ka, kb = {str(k) for k in a}, {str(k) for k in b}
        assert ka == kb, f"{path}: keys differ {sorted(ka ^ kb)[:8]}"
        bm = {str(k): v for k, v in b.items()}
        for k, v in a.items():
            _same(v, bm[str(k)], rel, f"{path}.{k}")
        return
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a2, b2 = np.asarray(a), np.asarray(b)
        assert a2.shape == b2.shape, f"{path}: shapes {a2.shape} != {b2.shape}"
        if a2.dtype.kind in "fc" or b2.dtype.kind in "fc":
            ok = np.array_equal(a2, b2, equal_nan=True) if rel == 0 else np.allclose(a2, b2, rtol=rel, atol=0.0, equal_nan=True)
            assert ok, f"{path}: arrays differ (max abs {np.nanmax(np.abs(a2 - b2))})"
        else:
            assert np.array_equal(a2, b2), f"{path}: arrays differ"
        return
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        assert len(a) == len(b), f"{path}: lengths {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, rel, f"{path}[{i}]")
        return
    if a is None or b is None or isinstance(a, (str, bool, np.bool_)) or isinstance(b, (str, bool, np.bool_)):
        assert a == b, f"{path}: {a!r} != {b!r}"
        return
    fa, fb = float(a), float(b)
    if math.isnan(fa) or math.isnan(fb):
        assert math.isnan(fa) and math.isnan(fb), f"{path}: {a!r} vs {b!r}"
    elif rel == 0:
        assert fa == fb, f"{path}: {a!r} != {b!r}"
    else:
        assert fa == fb or abs(fa - fb) <= rel * max(abs(fa), abs(fb)), f"{path}: {a!r} vs {b!r} (rel {rel})"


def _js(x):
    """The JSON round trip of a result (what a stored record holds)."""
    return json.loads(json.dumps(x))


def _basis(n=12, r=10, seed=0):
    """Orthonormal modes supported on the interior of an n x n grid (they vanish on the Dirichlet ring) and decreasing lam."""
    rng = np.random.default_rng(seed)
    inner = np.zeros((n, n), dtype=bool)
    inner[1:-1, 1:-1] = True
    rows = np.flatnonzero(inner.ravel())
    Q, _ = np.linalg.qr(rng.standard_normal((len(rows), r)))
    U = np.zeros((n * n, r))
    U[rows] = Q
    lam = np.sort(rng.random(r))[::-1] + 0.1
    return U, lam


def _context(n=12, r=10, seed=0, layouts=("U4", "U8", "U16", "C8", "G256")):
    U, lam = _basis(n, r, seed)
    rng = np.random.default_rng(seed + 1)
    mu = 0.1 * rng.standard_normal(n * n)
    cellvar = ((U * lam) * U).sum(1) + 0.01
    prior = {"U": U, "lam": lam, "mu": mu, "cellvar": cellvar, "s_train": 0.5}
    sel = {"selection": {v: {"cov": {"reg": 1e-4}, "gappy": {"rank": 4, "reg": 1e-2}} for v in layouts}, "stored": {}}
    return IE.slice_context("poisson", "ell0025", prior, selection=sel, grid=n), U, lam, mu


def _mask_fn(n, nested=True):
    """Synthetic layouts from identities: U<K> / C<K> = the first K cells of a per-(family, parent, rep) permutation of the interior
    (nested in K), G256 = a fixed lattice shared by every parent."""
    interior = np.flatnonzero(np.pad(np.ones((n - 2, n - 2), dtype=bool), 1).ravel())

    def fn(layout, parent, rep):
        m = np.zeros(n * n, dtype=bool)
        if layout.startswith("G"):
            m[interior[::5]] = True
            return m.reshape(n, n)
        k = int(layout[1:])
        key = (layout[0], parent, rep) if nested else (layout, parent, rep)
        seed = int.from_bytes(hashlib.sha256(repr(key).encode("utf-8")).digest()[:8], "little")
        order = np.random.default_rng(seed).permutation(interior)
        m[order[:k]] = True
        return m.reshape(n, n)
    return fn


def _panel_rows(n, rng, part, *, slope=2.0, noise=0.01, methods=("cov_oct", "cov_fixed_noise")):
    """Panel rows with a known within-parent relation: log SSE = slope x log Q2 + parent offset + noise."""
    rowsA, rowsB = [], []
    for i in range(n):
        off = rng.normal(0.0, 1.0)
        sid = "s%s%04d" % (part[0], i)
        for j, v in enumerate(IE.LAYOUTS):
            q2 = float(np.exp(rng.normal(3.0 - (j >= 4), 0.5)))
            post0 = float(np.exp(rng.normal(-5.0, 1.0)))
            rowsA.append({"sample_id": sid, "parent_id": "p" + sid, "regime": "r%d" % (i % 3), "protocol": v, "mask_sha256": "", "part": part,
                          "K": 256 if j < 4 else 1024, "q2": q2, "q2_with_boundary": q2, "fill_distance_max": q2 ** 0.5,
                          "fill_distance_max_with_boundary": q2 ** 0.5, "nearest_distance_p50": q2 ** 0.5 / 2, "nearest_distance_p90": q2 ** 0.5,
                          "posterior_risk": post0, "posterior_risk_noiseless": post0, "prior_risk": 1.0, "tail_variance": 0.0})
            sse = float(np.exp(slope * np.log(q2) + rng.normal(0.0, noise) + off))
            for m in methods:
                rowsB.append({"sample_id": sid, "protocol": v, "method": m, "status": "ok", "squared_error": sse, "squared_error_eval": 0.9 * sse,
                              "target_squared_norm": 1.0})
    return rowsA, rowsB


# ---- synthetic stored inputs in the campaign layouts (tables A / B, INFO-MONO, October per-record exports)
def _sid(pde, ell, part, i):
    reg = REGIMES[i % 3]
    parent = "rev8k-v2/%s/%s/%05d" % (pde, reg, (4000 if part == "validation" else 6000) + i)
    return parent + "/" + ell, parent, reg


def _write_info_ext(root, *, slices=IE.SLICES, n_val=24, n_test=36, seed=11):
    rng = np.random.default_rng(seed)
    ids = {}
    for pde, ell, _ in slices:
        ds = IE.dataset_id(pde, ell)
        for part, n in (("validation", n_val), ("test", n_test)):
            ra, rb = [], []
            for i in range(n):
                sid, parent, reg = _sid(pde, ell, part, i)
                ids.setdefault((pde, ell, part), []).append(sid)
                off = float(rng.normal(0.0, 0.5))
                norm2 = float(rng.uniform(50.0, 150.0))
                for j, v in enumerate(IE.LAYOUTS):
                    K = 256 if j < 4 else 1024
                    q2 = float(np.exp(rng.normal(3.0 - 1.2 * (j >= 4) + 0.3 * (j in (1, 5)), 0.4)))
                    h = 1.5 * q2 ** 0.5
                    post0 = float(np.exp(-4.0 + 0.8 * np.log(q2) + rng.normal(0.0, 0.3)))
                    post = 1.1 * post0 + 1e-3
                    ra.append([ds, part, sid, parent, reg, 128, v, 0, "m%s%03d" % (v, i), int(v == "G256"), K, 15876, q2, h, 0.5 * h, 0.9 * h,
                               0.8 * q2, 0.95 * h, "%s:train:rank2048" % ds, 2048, 0.9, 0.01, 1.0, 0.05, post, 1.0 - post, post0, 1.0 - post0,
                               min(K, 2048)])
                    for mi, m in enumerate(("cov_oct", "cov_pinv", "cov_fixed_noise", "interp", "nearest", "gappy")):
                        if part == "test" and i == 3 and j == 2 and m == "gappy":
                            rb.append([ds, part, sid, parent, reg, v, 0, "m", m, "", "", 0.0, "", "", "", norm2, 16384, "numerical_failure"])
                            continue
                        sse = float(np.exp(off + 1.5 * np.log(q2) + 0.2 * mi + rng.normal(0.0, 0.05)))
                        rb.append([ds, part, sid, parent, reg, v, 0, "m", m, "", "", 0.01 if m == "cov_fixed_noise" else 0.0, (sse / norm2) ** 0.5,
                                   sse, 0.97 * sse, norm2, 16384, "ok"])
            IE.write_csv_gz(IE.table_path(root, "A", pde, ell, part), IE.HEADER_A, ra)
            IE.write_csv_gz(IE.table_path(root, "B", pde, ell, part), IE.HEADER_B, rb)
    return ids


def _write_mono(root, pde="poisson", ell="ell0025", n=6, seed=12):
    rng = np.random.default_rng(seed)
    ds = IE.dataset_id(pde, ell)
    ra, rb = [], []
    for i in range(n):
        sid, parent, reg = _sid(pde, ell, "test", 100 + i)
        norm2 = float(rng.uniform(50.0, 150.0))
        for rep in IE.REPS:
            for K in IE.NESTED:
                q2 = float(40.0 / K * np.exp(rng.normal(0.0, 0.05)))
                post0 = float(0.5 / K ** 0.8)
                post = 1.05 * post0 + 1e-4
                ra.append([ds, "test", sid, parent, reg, 128, "U%d" % K, rep, "m", 0, K, 15876, q2, q2 ** 0.5, 0.5 * q2 ** 0.5, 0.9 * q2 ** 0.5,
                           0.8 * q2, 0.9 * q2 ** 0.5, "%s:train:rank2048" % ds, 2048, 0.9, 0.01, 1.0, 0.05, post, 1.0 - post, post0, 1.0 - post0,
                           min(K, 2048)])
                for mi, m in enumerate(("cov_oct", "cov_pinv", "cov_fixed_noise", "interp", "nearest")):
                    bump = 2.0 if (m == "interp" and K == 4096) else 0.0          # a resolved worsening 1024 -> 4096
                    sse = float(np.exp(-0.9 * np.log(K) + 0.1 * mi + bump + rng.normal(0.0, 0.05)))
                    rb.append([ds, "test", sid, parent, reg, "U%d" % K, rep, "m", m, "", "", 0.0, (sse / norm2) ** 0.5, sse, 0.97 * sse, norm2, 16384, "ok"])
    IE.sort_mono_rows(ra, rb)
    IE.write_csv_gz(IE.table_path(root, "mono_A", pde, ell), IE.HEADER_A, ra)
    IE.write_csv_gz(IE.table_path(root, "mono_B", pde, ell), IE.HEADER_B, rb)
    (Path(root) / ("mono_%s_%s.json" % (pde, ell))).write_text(json.dumps({"checks": {"pairs": 90.0, "nested_failures": 0.0, "q2_violations": 0.0,
                                                                                        "worst_posterior_rel": -0.01}}), encoding="utf-8")


def _write_oct(root, ids, slices=(("poisson", "ell0025"), ("darcy", "ell0025")), seed=13) -> list:
    """Synthetic October per-record exports (run_id, view, sample_id, error) in part-A / part-B: V4C FNO and P4 Voronoi complete (P4
    Voronoi with a post-hoc seed 1104), Senseiver under the run token 'senseiver' and CNO partial, P4 FNO with two seeds only."""
    rng = np.random.default_rng(seed)
    fams = (("V4C", "fno", IE.PROTOCOLS, FORMAL), ("P4", "voronoi_cnn", IE.PROTOCOLS, FORMAL + (1104,)),
            ("V4C", "senseiver", ("U256", "C256", "MXR3_K256"), FORMAL), ("V4C", "cno_classic", ("U256", "C256", "MXR3_K256"), FORMAL),
            ("P4", "fno", IE.PROTOCOLS, (1101, 1102)))
    base = {"U256": 0.10, "C256": 0.13, "L256": 0.16, "MXR3_K256": 0.08}
    rows = []
    for pde, ell in slices:
        for cohort, token, protos, seeds in fams:
            for proto in protos:
                for s in seeds:
                    run = "%s__%s__%s__%s__%s__s%d" % (cohort, pde, ell, token, proto, s)
                    for view in IE.LAYOUTS:
                        pen = 0.0 if (proto == "MXR3_K256" or view[:1] == proto[:1]) else 0.04
                        for sid in ids[(pde, ell, "test")]:
                            rows.append([run, view + "__rep0", sid, repr(base[proto] + pen + 0.02 * float(rng.random()))])
    half = len(rows) // 2
    paths = []
    for part, chunk in (("A", rows[:half]), ("B", rows[half:])):
        p = Path(root) / "assets" / "oct_results" / ("part-%s" % part) / "update_20261021" / "per_record" / "v2eval7.csv.gz"
        IE.write_csv_gz(p, ["run_id", "view", "sample_id", "error"], chunk)
        paths.append(p)
    return paths


@pytest.fixture
def synthetic_root(tmp_path):
    """A synthetic follow-up root: results/rev_info_ext_v1 (4 slices, validation + test, INFO-MONO of Poisson rough) and assets/oct_results."""
    root = tmp_path / "reb_root"
    ext = root / "results" / "rev_info_ext_v1"
    ids = _write_info_ext(ext)
    _write_mono(ext)
    paths = _write_oct(root, ids)
    return {"root": root, "ext": ext, "ids": ids, "oct_paths": paths, "oct_results": root / "assets" / "oct_results"}


# ---------------------------------------------------------------------------------------------------------------- INFO-COV / INFO-GEO
def test_table_a_row_matches_the_dense_formulas():
    g, U, lam, mu = _context()
    region = g["region"]
    order = np.random.default_rng(5).permutation(np.flatnonzero(region))
    C = (U * lam) @ U.T
    w = region.astype(np.float64)
    prior = float((np.diag(C) * w).sum())
    assert g["outside_energy"] <= 1e-12 and int(region.sum()) == 100 and abs(g["tail"] - 1.0) < 1e-9
    for K in (4, 8, 16):                                                 # K < r and K > r: both branches of the eigendecomposition
        idx = np.sort(order[:K])
        mask = np.zeros(144, dtype=bool)
        mask[idx] = True
        mask = mask.reshape(12, 12)
        geo = F.geometry(mask, False, g["region2d"], boundary=True)
        L = F.Layout(U, lam, np.flatnonzero(mask.ravel()), g=g["g"])
        row = dict(zip(IE.HEADER_A, IE.table_a_row(g, "test", "s0", "p0", "low", "U%d" % K, 0, "d", 0, geo, L)))
        assert abs(row["prior_risk"] - prior) <= 1e-12 * prior
        dense = F.dense_posterior_risk(U, lam, idx, g["sigma"], region=region)
        assert abs(row["posterior_risk"] - dense) <= 1e-9 * max(dense, 1e-300)
        S = np.eye(144)[idx]
        ev, V = np.linalg.eigh(S @ C @ S.T)
        keep = ev > 1e-10 * ev.max()
        Gp = (V[:, keep] / ev[keep]) @ V[:, keep].T                       # pseudoinverse of S C S^T
        post0 = float((np.diag(C - C @ S.T @ Gp @ S @ C) * w).sum())
        assert abs(row["posterior_risk_noiseless"] - post0) <= 1e-8 * prior
        assert row["information_fraction"] == 1.0 - row["posterior_risk"] / row["prior_risk"]
        assert (row["K"], row["eligible_count"], row["grid"], row["numerical_rank"]) == (K, 100, 12, min(K, 10))
        assert row["noise_std"] == g["sigma"] == 0.01 * 0.5 and row["tail_variance"] == g["tail"]
        assert row["prior_id"] == "v2_poisson_ell0025_ref128:train:rank2048"
        assert row["q2"] == geo["q2"] and row["q2_with_boundary"] <= row["q2"]


def test_covariance_variants_equal_the_dense_conditional_means():
    from pdeobs.revision.covariance import CovarianceReconstructor
    g, U, lam, mu = _context()
    rng = np.random.default_rng(7)
    x = mu + U @ (np.sqrt(lam) * rng.standard_normal(10))
    idx = np.sort(rng.choice(np.flatnonzero(g["region"]), 6, replace=False))
    L = F.Layout(U, lam, idx, g=g["g"])
    z, eps_obs = x[idx], rng.standard_normal(6)
    out = {name: (p, noise) for name, p, noise in IE.covariance_variants(L, mu, U, z, reg_cov=1e-3, sigma=g["sigma"], eps_obs=eps_obs)}
    C = (U * lam) @ U.T
    CS, G, b = C[:, idx], C[np.ix_(idx, idx)], z - mu[idx]

    def close(a, e):
        assert np.max(np.abs(a - e)) <= 1e-9 * max(1.0, float(np.max(np.abs(e))))
    close(out["cov_oct"][0], mu + CS @ np.linalg.solve(G + 1e-3 * np.trace(G) / 6 * np.eye(6), b))
    close(out["cov_pinv"][0], mu + CS @ np.linalg.solve(G, b))
    close(out["cov_fixed_noise"][0], mu + CS @ np.linalg.solve(G + g["sigma"] ** 2 * np.eye(6), z + g["sigma"] * eps_obs - mu[idx]))
    assert (out["cov_oct"][1], out["cov_pinv"][1], out["cov_fixed_noise"][1]) == (0.0, 0.0, g["sigma"])
    rec = CovarianceReconstructor(rank=10)
    rec.mu, rec.U, rec.lam = mu, U, lam
    m = np.zeros(144, dtype=bool)
    m[idx] = True
    close(out["cov_oct"][0], rec.predict(z, m, reg=1e-3, solve="kspace"))          # the October rule of the public reconstructor


def test_classical_rows_scores_and_failure_rows():
    g, U, lam, mu = _context()
    rng = np.random.default_rng(8)
    x = mu + U @ (np.sqrt(lam) * rng.standard_normal(10))
    mask = _mask_fn(12)("U16", "p0", 0)
    L = F.Layout(U, lam, np.flatnonzero(mask.ravel()), g=g["g"])
    eps = F.noise_field(g["ds"], "p0", 0, x.size)
    rows = IE.classical_rows(g, "test", "s0", "p0", "low", "U16", 0, "d", L, mask, x, eps, 1e-4, {"rank": 4, "reg": 1e-2})
    assert [r[8] for r in rows] == ["cov_oct", "cov_pinv", "cov_fixed_noise", "interp", "nearest", "gappy"]
    for r in rows:
        d = dict(zip(IE.HEADER_B, r))
        assert d["status"] == "ok" and d["evaluated_dimension"] == 144 and d["target_squared_norm"] == float((x * x).sum())
        assert d["relative_l2"] == d["squared_error"] ** 0.5 / max(float(np.linalg.norm(x)), IE.EPS)
        assert d["squared_error_eval"] <= d["squared_error"] * (1 + 1e-12)
    assert dict(zip(IE.HEADER_B, rows[2]))["noise_std"] == g["sigma"]
    assert IE.score(np.full(144, np.nan), x, g["region"]) == ("", "", "", "numerical_failure")
    assert not np.array_equal(eps, F.noise_field(g["ds"], "p0", 1, x.size))     # one noise field per (slice, parent, rep)


def test_slice_tables_share_the_grid_layout_sort_rows_and_report_the_october_agreement():
    g, U, lam, mu = _context(layouts=("U8", "C8", "G256"))
    g["sel"]["stored"] = {("U8", "cov_linear"): 0.2}
    rng = np.random.default_rng(9)
    recs = {"ids": ["s2", "s1"], "parents": ["p2", "p1"], "regimes": ["low", "high"],
            "X": [mu + U @ (np.sqrt(lam) * rng.standard_normal(10)) for _ in range(2)]}
    tab = IE.slice_tables(g, "test", recs, layouts=("U8", "C8", "G256"), mask_fn=_mask_fn(12))
    ra, rb = tab["rows_a"], tab["rows_b"]
    assert [(r[2], r[6]) for r in ra] == [(s, v) for s in ("s1", "s2") for v in ("U8", "C8", "G256")]
    gr = [r for r in ra if r[6] == "G256"]
    assert {r[9] for r in gr} == {1} and len({r[8] for r in gr}) == 1 and {r[9] for r in ra if r[6] != "G256"} == {0}
    assert len(rb) == 2 * 3 * 6 and rb == sorted(rb, key=lambda r: (r[2], ("U8", "C8", "G256").index(r[5]), r[8]))
    ag = tab["block"]["agreement_with_october_table"]["U8|cov_oct"]
    mine = float(np.mean([r[12] for r in rb if r[5] == "U8" and r[8] == "cov_oct"]))
    assert ag["replayed"] == mine and ag["rel_diff"] == abs(mine - 0.2) / 0.2 and tab["block"]["agreement_worst"] == ag["rel_diff"]


def test_numeric_checks_on_a_small_basis():
    g, U, lam, mu = _context(n=16, r=12)
    rep = IE.numeric_checks(U, lam, "poisson", ["p0", "p1"], 0.3, layouts=("U8", "C8"), nested=("U4", "U8", "U16"), n=16, mask_fn=_mask_fn(16))
    assert rep["direct_vs_fast_max_rel"] < 1e-9 and rep["order_invariance_max_rel"] < 1e-9
    assert rep["nested_pairs"] == 4 and rep["nested_violations"] == 0 and 0.0 < rep["min_eig_scs"] <= 1.0
    with pytest.raises(RuntimeError):
        IE.numeric_checks(U, lam, "poisson", ["p0"], 0.3, layouts=("U8",), nested=("U8", "U16"), n=16, mask_fn=_mask_fn(16, nested=False))


# ---------------------------------------------------------------------------------------------------------------- INFO-MONO
def test_nested_layouts_never_increase_the_risk_or_the_coverage():
    # r = 40: K = 8, 16, 32 < r < 64, so ONE nested step crosses the rank, as in INFO-MONO (RANK 2048: only 1024 -> 4096). Past the
    # rank the noiseless risk is 0 in exact arithmetic and its computed value is round-off of tr(W C) (~1e-15); with r = 12 the steps
    # 16 -> 32 and 32 -> 64 compared two round-off values relative to max(prev, EPS = 1e-12) at 1e-6 (REB:293 / 297), i.e. at 1e-18.
    g, U, lam, mu = _context(n=16, r=40)
    rng = np.random.default_rng(10)
    x = mu + U @ (np.sqrt(lam) * rng.standard_normal(len(lam)))
    nested = (8, 16, 32, 64)
    ra, rb, viol = IE.mono_rows(g, "s0", "p0", "low", x, 1, nested=nested, reg_cov=1e-4, mask_fn=_mask_fn(16))
    assert viol["pairs"] == 3 and all(viol[k] == 0 for k in ("nested_failures", "posterior_risk_violations", "noiseless_risk_violations", "q2_violations"))
    rows = [dict(zip(IE.HEADER_A, r)) for r in ra]
    post, q2 = [r["posterior_risk"] for r in rows], [r["q2"] for r in rows]
    assert all(b <= a * (1 + 1e-12) for a, b in zip(post, post[1:])) and all(b <= a for a, b in zip(q2, q2[1:]))
    assert {r["rep"] for r in rows} == {1} and {r["part"] for r in rows} == {"test"} and len(rb) == 4 * 5      # no gappy in INFO-MONO
    _, _, bad = IE.mono_rows(g, "s0", "p0", "low", x, 1, nested=nested, reg_cov=1e-4, mask_fn=_mask_fn(16, nested=False))
    assert bad["nested_failures"] == 3                                     # negative control: independent sets are not nested
    tot = IE.merge_mono_checks([viol, bad])
    assert tot["pairs"] == 6 and tot["nested_failures"] == 3 and tot["worst_posterior_rel"] == max(viol["worst_posterior_rel"], bad["worst_posterior_rel"])


def test_mono_analysis_curves_steps_and_seed_rule(synthetic_root):
    ext = synthetic_root["ext"]
    rep = IE.mono_analysis_files(ext, "poisson", "ell0025")
    assert rep["curve"]["K"] == list(IE.NESTED) and rep["checks"]["pairs"] == 90.0
    assert set(rep["models"]) == {"cov_oct", "cov_pinv", "cov_fixed_noise", "interp", "nearest"}
    q2 = rep["curve"]["q2"]
    assert all(b < a for a, b in zip(q2, q2[1:]))
    m = rep["models"]["interp"]
    assert "1024->4096" in m["steps_with_resolved_worsening"] and m["best_K"] == 1024
    rowsA = IE.read_table(IE.table_path(ext, "mono_A", "poisson", "ell0025"))
    rowsB = IE.read_table(IE.table_path(ext, "mono_B", "poisson", "ell0025"))
    two = [[r for r in rowsB if r["method"] == "cov_oct"]] * 2
    assert "net" not in IE.mono_analysis(rowsA, rowsB, neural={"net": two})["models"]   # a model enters with all three formal seeds only
    assert "net" in IE.mono_analysis(rowsA, rowsB, neural={"net": two + two[:1]})["models"]


# ---------------------------------------------------------------------------------------------------------------- difficulty prediction
def test_predict_block_recovers_a_known_relation():
    rng = np.random.default_rng(0)
    Pv = IE.build_panel(*_panel_rows(60, rng, "validation"))
    Pt = IE.build_panel(*_panel_rows(80, rng, "test"))
    res = ParentResamples(Pt.ids, Pt.regime, boot=200, seed=0)
    out = IE.predict_block(Pv, Pt, "cov_oct", res)
    assert abs(out["M1"]["slopes"][1] - 2.0) < 0.05 and abs(out["M1"]["slopes"][0]) < 0.05
    assert out["M1"]["test_r2"] > 0.99 and out["M1"]["ci95"][0] > 0.98 and out["M1_minus_M0"]["diff"] > 0
    assert abs(out["fixed_K_post_hoc"]["K256|q2"]["slope"] - 2.0) < 0.05 and out["fixed_K_post_hoc"]["K1024|q2"]["test_r2"] > 0.99
    assert {f"leave_{f}" for f in IE.FAMILY_IDX} <= set(out) and out["leave_C"]["M1"]["r2"] > 0.99
    assert out["M2"]["test_r2"] < 0.5                                     # the risk column is unrelated here


def test_info_fix_fit_and_score_recover_a_known_relation_with_family_bookkeeping():
    rng = np.random.default_rng(1)
    Pv = FX.build_panel(*_panel_rows(60, rng, "validation"))
    Pt = FX.build_panel(*_panel_rows(80, rng, "test"))
    fit = FX.fit_target(Pv, "cov_oct")
    assert abs(fit["models"]["M1"]["slopes"][1] - 2.0) < 0.05 and fit["validation_parents"] == 60
    sc = FX.score_target(Pt, "cov_oct", fit, ParentResamples(Pt.ids, Pt.regime, boot=200, seed=0))
    assert sc["models"]["M1"]["test_r2"] > 0.99 and sc["k_transfer"]["q2"]["test_r2_within_parent"] > 0.99
    assert sc["k_transfer"]["q2"]["fit_layouts"] == list(IE.LAYOUTS[:4]) and sc["k_transfer"]["q2"]["test_layouts"] == list(IE.LAYOUTS[4:])
    for f, idx in FX.FAMILY_IDX.items():                                   # leave-one-family-out bookkeeping
        assert sc["leave"][f]["M1"]["held_out_layouts"] == [IE.LAYOUTS[j] for j in idx] and sc["leave"][f]["M1"]["r2"] > 0.99
        rest = [j for j in range(len(IE.LAYOUTS)) if j not in idx]
        Xv, yv, gv = FX.stack(FX.design(Pv, "cov_oct")["M1"], Pv.y["cov_oct"], rest)
        assert len(yv) == 60 * len(rest) and fit["leave"][f]["M1"] == F.fit_within_parent(Xv, yv, gv).tolist()
    assert "note" in fit["cross_parent"]["G256"]["q2"] or "slope" in fit["cross_parent"]["G256"]["q2"]
    assert sc["cross_parent"]["U256"]["q2"]["parents"] == 80


def test_fixed_k_concordance_needs_no_fit():
    rng = np.random.default_rng(2)
    rowsA, rowsB = _panel_rows(30, rng, "test", noise=0.0)
    for r in rowsB:                                                        # error ordered exactly as Q2 within every parent
        q2 = next(a["q2"] for a in rowsA if a["sample_id"] == r["sample_id"] and a["protocol"] == r["protocol"])
        r["squared_error"] = q2
    P = IE.build_panel(rowsA, rowsB)
    res = ParentResamples(P.ids, P.regime, boot=100, seed=0)
    c = IE.concordance_block(P, "cov_oct", res)
    assert c["K256|q2"]["mean"] == 1.0 and c["K1024|q2"]["mean"] == 1.0 and c["K256|q2"]["ci95"] == [1.0, 1.0]
    P.y["rev"] = 1.0 / P.y["cov_oct"]
    assert IE.concordance_block(P, "rev", res)["K256|q2"]["mean"] == 0.0
    assert FX.concordance_block(P, "cov_oct", res, FX.K_SETS)["K1024|q2"]["mean"] == 1.0


# ---------------------------------------------------------------------------------------------------------------- INFO-fix rules
def test_the_senseiver_run_token_alias_is_announced():
    assert ALIASES.get("method:senseiver") == "method:senseiver_v2" and FX.METHOD_OF_TOKEN == {"senseiver": "senseiver_v2"}
    with pytest.warns(AliasNotice, match="senseiver"):
        p = FX.parse_run_fixed("V4C__poisson__ell009__senseiver__U256__s1101")
    assert (p["method"], p["run_token"], p["protocol"], p["seed"], p["dataset_id"]) == ("senseiver_v2", "senseiver", "U256", 1101,
                                                                                       "v2_poisson_ell009_ref128")
    with pytest.warns(AliasNotice):
        assert FX.run_id("V4C", "poisson", "ell009", "senseiver_v2", "U256", 1101) == "V4C__poisson__ell009__senseiver__U256__s1101"
    with warnings.catch_warnings():
        warnings.simplefilter("error", AliasNotice)                        # no alias, no notice
        assert FX.run_id("V4C", "darcy", "ell0025", "cno_classic", "MXR3_K256", 1103) == "V4C__darcy__ell0025__cno_classic__MXR3_K256__s1103"
        assert FX.parse_run_fixed("P7__darcy__ell0025__fno__MXR3_K256__nearest__s1103")["protocol"] == "MXR3_K256__nearest"
        assert FX.method_of_token("voronoi_cnn") == "voronoi_cnn"


def test_post_hoc_seeds_never_enter_a_mean(tmp_path):
    per = {(p, s): {w: {"a": 0.1, "b": 0.2} for w in IE.DESTINATIONS} for p in ("U256", "MXR3_K256") for s in (1101, 1102, 1104)}
    with pytest.raises(PoolingError):
        IE.deploy_block(per, ["U256", "MXR3_K256"], {}, seeds=(1101, 1102, 1104))
    with pytest.raises(PoolingError):
        IE.train_deploy({}, {}, seeds=(1101, 9101))
    runs = [{"pde": "poisson", "suite": "v2eval7", "cohort": "P4", "method": "voronoi_cnn", "run_id": "P4__poisson__ell0025__voronoi_cnn__U256__s%d" % s,
             "seed": str(s), "protocol": "U256", "view": "U256__rep0", "mean": str(s - 1100)} for s in (1101, 1102, 1103, 1104, 1105)]
    excluded = []
    err = FX.learned_means(runs, "poisson", "ell0025", "P4", "voronoi_cnn", excluded=excluded)
    assert sorted(err[("U256", "U256")]) == list(FORMAL) and FX.seed_mean3(err[("U256", "U256")]) == 2.0
    assert sorted(int(e["seed"]) for e in excluded) == [1104, 1105] and FX.seed_mean3({1101: 1.0, 1102: 2.0}) is None
    p = tmp_path / "per_record_x.csv.gz"
    IE.write_csv_gz(p, ["task", "view", "noise", "sample_id", "regime", "rel_l2"], [["poisson_rough__RINO__U256__s1104", "U256", "", "a", "low", "0.1"]])
    with pytest.raises(PoolingError):
        FX.rino_records([p])


def test_test_population_calibration_is_refused(tmp_path):
    rng = np.random.default_rng(3)
    Pt = FX.build_panel(*_panel_rows(20, rng, "test"))
    for call in (lambda: FX.fit_target(Pt, "cov_oct"), lambda: FX.calib_constants(Pt, "cov_oct"), lambda: FX.i8_freeze({"Poisson rough": Pt}),
                 lambda: IE.predict_block(Pt, Pt, "cov_oct", None)):
        with pytest.raises(PopulationError):
            call()
    a1, b1 = _panel_rows(10, rng, "validation")
    a2, b2 = _panel_rows(10, rng, "test")
    with pytest.raises(PopulationError):                                   # a mixed panel is not a selection population either
        FX.fit_target(FX.build_panel(a1 + a2, b1 + b2), "cov_oct")
    with pytest.raises(PopulationError):
        FX.i10_freeze({"train": {}, "validation": {}, "test": {}}, {v: {"cov": {"reg": 1e-4}} for v in FX.RPB_VIEWS})
    with pytest.raises(FX.InputAbsent):                                     # the score phase needs the frozen file
        FX.i8_score_file(tmp_path / "absent.json", {})


def test_i8_freeze_then_score_through_the_frozen_file(tmp_path):
    rng = np.random.default_rng(4)
    a, b = _panel_rows(30, rng, "validation", methods=("cov_oct", "cov_pinv", "cov_fixed_noise"))
    Pv = FX.build_panel(a, b)
    FX.add_region_variants(Pv)
    a, b = _panel_rows(40, rng, "test", methods=("cov_oct", "cov_pinv", "cov_fixed_noise"))
    Pt = FX.build_panel(a, b)
    FX.add_region_variants(Pt)
    path = tmp_path / "frozen" / "i8.json"
    fz = FX.i8_freeze({"Poisson rough": Pv}, path=path)
    blk = fz["frozen"]["slices"]["Poisson rough"]
    assert set(blk["targets"]) == {"cov_oct", "cov_pinv", "cov_fixed_noise", "cov_oct@eligible", "cov_pinv@eligible", "cov_fixed_noise@eligible"}
    assert set(blk["calibration"]) == {"cov_oct", "cov_pinv", "cov_fixed_noise"} and blk["validation_population"] == FX.population(Pv.ids)
    with pytest.raises(FileExistsError):
        FX.i8_freeze({"Poisson rough": Pv}, path=path)
    scored = FX.i8_score_file(path, {"Poisson rough": Pt})
    assert scored["frozen"]["file_sha256"] == fz["file_sha256"] and scored["frozen"]["format"] == "bench"
    direct, rows = FX.i8_score(fz["frozen"], {"Poisson rough": Pt})
    _same(_js(FX.finite(scored["slices"])), _js(FX.finite(direct["slices"])))
    assert len(rows) == 6 and len(rows[0]) == len(FX.I8_SUMMARY_HEADER)
    cal = scored["slices"]["Poisson rough"]["calibration"]["cov_oct"]["per_layout"]["U256"]
    c = blk["calibration"]["cov_oct"]["per_layout"]["U256"]["c"]
    assert cal["over_layout_c"] == cal["test_ratio"] / max(c, 1e-300)
    d = json.loads(path.read_text(encoding="utf-8"))
    d["rule"]["slices"]["Poisson rough"]["calibration"]["cov_oct"]["pooled_median_c"] = 1.0
    path.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValueError):                                        # a changed frozen rule is refused
        FX.i8_score_file(path, {"Poisson rough": Pt})


def test_spearman_exact_and_rankdata():
    assert np.allclose(FX.rankdata([3, 1, 3, 2]), [3.5, 1, 3.5, 2])
    r = FX.spearman_exact(list(range(7)), list(range(7)))
    assert r["n"] == 7 and abs(r["rho"] - 1.0) < 1e-12 and abs(r["p_greater"] - 1 / 5040) < 1e-12 and abs(r["p_two_sided"] - 2 / 5040) < 1e-12
    x, y = [1, 2, 3, 4, 5, 6, 7], [5, 1, 2, 4, 3, 7, 6]
    r = FX.spearman_exact(x, y)
    rhos = [1 - 6 * sum((a - b) ** 2 for a, b in zip(x, p)) / 336 for p in permutations(x)]
    assert abs(r["rho"] - (1 - 6 * 24 / 336)) < 1e-12
    assert abs(r["p_two_sided"] - sum(abs(v) >= abs(r["rho"]) - 1e-12 for v in rhos) / len(rhos)) < 1e-12
    assert FX.spearman_exact([1, 2], [2, 1])["rho"] is None and FX.spearman_exact([1, 2, 3, None], [3, 2, 1, 0])["n"] == 3


def test_count_matrices_complete_and_partial():
    R = {"U256": 0.4, "C256": 0.3, "L256": 0.35, "MXR3_K256": 0.2}
    pd = {p: {"U256": 0.1 if p == "U256" else 0.5, "C256": 0.5, "L256": 0.5} for p in R}
    pd["MXR3_K256"] = {"U256": 0.2, "C256": 0.2, "L256": 0.2}

    def mat(protos, ranking):
        return {"family": "x", "protocols": list(protos), "complete_matrix": len(protos) == 4, "ranking": ranking, "n_records": 1800,
                "by_protocol": {p: {"R_deploy_mean": R[p], "R_deploy_per_seed": [R[p]] * 3, "per_destination_mean": pd[p]} for p in protos},
                "paired": {"C256 minus MXR3_K256": {"mean_diff": 0.1, "ci95": [0.05, 0.15]}},
                "best_under_skewed_weights": {"heavier_U256": "MXR3_K256", "heavier_C256": "MXR3_K256", "heavier_L256": "C256"}}
    counts, rows = FX.count_matrices({"Poisson medium|V4C|fno": mat(IE.PROTOCOLS, ["MXR3_K256", "C256", "L256", "U256"]),
                                      "Poisson medium|V4C|cno_classic": mat(("U256", "C256", "MXR3_K256"), ["MXR3_K256", "C256", "U256"])})
    c = counts["all_complete_matrices"]
    assert (c["matrices"], c["mxr3_lowest_resolved"], c["seed_pairs_mxr3_lower"], c["seed_pairs"]) == (1, 1, 9, 9)
    assert (c["skew_mxr3_best"], c["skew_cases"], c["specialist_beats_mxr3_own_view"], c["specialist_cases"]) == (2, 3, 1, 3)
    assert counts["subset_V4C_FNO_and_P4_Voronoi"]["matrices"] == 1 and len(counts["partial_matrices"]) == 1 and len(rows) == 2


def test_exact_task_join_refuses_duplicates_and_resolution_tasks():
    def row(task, mean, sel=""):
        return {"task": task, "dataset_id": "v2_poisson_ell0025_ref128", "view": "U256", "method": "cov_linear", "mean": str(mean), "selection": sel}
    rows = [row("V4cls__poisson__ell0025", 0.0595, '{"cov": {"reg": 0.0001}}'), row("V4cls__poisson__ell0025__g64", 0.0577), row("V4cls__poisson__ell0025__g256", 0.06)]
    assert FX.classical_means(rows, "v2_poisson_ell0025_ref128", "V4cls__poisson__ell0025") == {("U256", "cov_linear"): 0.0595}
    assert FX.classical_selection(rows, "v2_poisson_ell0025_ref128", "V4cls__poisson__ell0025") == {"U256": {"cov": {"reg": 0.0001}}}
    with pytest.raises(RuntimeError):
        FX.classical_means(rows + [row("V4cls__poisson__ell0025", 0.1)], "v2_poisson_ell0025_ref128", "V4cls__poisson__ell0025")
    with pytest.raises(FX.InputAbsent):
        FX.classical_means(rows, "v2_poisson_ell0025_ref128", "V4cls__nothing")


def test_public_october_tables_give_the_audit_values_and_the_senseiver_token():
    if not (REPO / "results" / "revision_october" / "classical_long.part-A.csv").exists():
        pytest.skip("results/revision_october of the source checkout absent")
    rows, _ = FX.read_public("classical_long", REPO)
    cls = FX.classical_means(rows, "v2_poisson_ell0025_ref128", "V4cls__poisson__ell0025")
    for (view, col), exp in FX.AUDIT_PR.items():
        assert abs(cls[(view, {"cov": "cov_linear", "gappy": "gappy_pod_ridge"}[col])] - exp) <= 1e-12 * abs(exp)
    sel = IE.classical_selection("v2_poisson_ell0025_ref128", REPO)
    assert set(IE.LAYOUTS) <= set(sel["selection"]) and sel["stored"][("U256", "cov_linear")] == cls[("U256", "cov_linear")]
    runs, _ = FX.read_public("runs_long", REPO)
    ids = {r["run_id"] for r in runs if r["method"] == "senseiver_v2" and r["suite"] == "v2eval7"}
    with pytest.warns(AliasNotice):
        want = {FX.run_id("V4C", p, e, "senseiver_v2", proto, s) for p, e in (("poisson", "ell009"), ("darcy", "ell0025"))
                for proto in ("U256", "C256", "MXR3_K256") for s in FORMAL}
    assert ids and all("__senseiver__" in i for i in ids) and want <= ids


def test_replay_lists_ledger_rows_and_units():
    runs = FX.i6_runs()
    assert len(runs) == 60 == len(set(runs)) and sum("__senseiver__" in r for r in runs) == 18 and not any("senseiver_v2" in r for r in runs)
    assert len(FX.i7_configs()) == 24
    row = dict(zip(FX.NOISE_HEADER, FX.noise_ledger_row("Darcy rough", {"sigma0": 2.0, "prior_trace_rank_r": 4.0 * 16384, "rank": 2048},
                                                       {"sigma": 0.02 * 7.237, "s_train": 14.474}, {"Darcy rough": {"s_train_config": 14.474}})))
    assert abs(row["ratio_ext_over_info"] - 7.237) < 1e-12 and row["ratio_matches_audit"] and row["s_train_equals_config"] and row["d_cells"] == 16384
    rowsA = [{"protocol": "U256", "q2": "4.0", "fill_distance_max": "3.0", "nearest_distance_p50": "1.0", "nearest_distance_p90": "2.0",
              "q2_with_boundary": "3.0", "fill_distance_max_with_boundary": "2.5", "eligible_count": "15876"}]
    geo = dict(zip(FX.GEOMETRY_HEADER, FX.geometry_physical_rows("Poisson rough", "test", rowsA)[0]))
    assert abs(geo["q2_phys"] - 4.0 / 127 ** 2) < 1e-15 and abs(geo["h_phys"] - 3.0 / 127) < 1e-15 and geo["eligible_count"] == "15876"
    X = np.zeros((2, 5, 5))
    X[1, 2, 2] = 3.0
    assert FX.ring_max_abs(X) == 0.0
    X[0, 0, 3] = -0.5
    assert FX.ring_max_abs(X) == 0.5


# ---------------------------------------------------------------------------------------------------------------- readers and entries
def test_stored_table_readers_labels_and_write_once(tmp_path, synthetic_root):
    ext = synthetic_root["ext"]
    rowsB = IE.read_table(IE.table_path(ext, "B", "poisson", "ell0025", "test"))
    t = IE.table_b_records(rowsB)
    assert len(t) == len(rowsB) and set(t.distinct("method")) == set(IE.METHOD_KEYS.values()) and t.distinct("method_status") == ["reference"]
    failed = [r for r in t.rows if r["status"] == "failed"]
    assert len(failed) == 1 and math.isnan(failed[0]["value"]) and failed[0]["view"] == "L256__rep0"
    s = IE.summarize_table(rowsB, "B")
    assert s["failures"] == {"L256|gappy": 1} and s["population"]["n"] == 36 and s["labels"]["cohort"] == "rev"
    st = IE.read_info_ext(ext)
    assert "mono_poisson_ell0025.json" in st["records"] and st["files"]["tableA_poisson_ell0025_test.csv.gz"]["sha256"]
    with pytest.raises(FileExistsError):
        IE.write_csv_gz(IE.table_path(ext, "B", "poisson", "ell0025", "test"), IE.HEADER_B, [])
    P = IE.build_panel_files(ext, "poisson", "ell0025", "test")
    assert P.population == "test" and P.failed["gappy"] == 1 and P.nonfinite()["gappy"] == 1 and len(P.sources) == 2


def test_info_ext_analyze_entry_on_synthetic_tables(synthetic_root):
    out = IE.run({"step": "analyze", "root": str(synthetic_root["ext"]), "per_record": [str(p) for p in synthetic_root["oct_paths"]]})
    rep = out["analysis"]
    assert set(rep["slices"]) == {lab for _, _, lab in IE.SLICES} and set(rep["mono"]) == {"Poisson rough"}
    blk = rep["slices"]["Poisson rough"]
    assert "prediction" in blk["targets"]["cov_oct"] and "prediction" not in blk["targets"]["V4C_fno_U256"]  # neural: no validation replays
    assert blk["classical_failures"] == {"gappy": 1} and out["labels"]["study"] == "REV-INFO-EXT"
    assert len(out["summary_geo_cov"][0]) == len(IE.SUMMARY_GEO_COV_HEADER) and out["nonfinite"]["Poisson rough"]["test"]["gappy"] == 1
    json.dumps(out, allow_nan=False)                                       # a write-once report (no NaN)
    tr = IE.run({"step": "train", "root": str(synthetic_root["ext"]), "per_record": [str(p) for p in synthetic_root["oct_paths"]]})
    keys = set(tr["train"])
    assert "Poisson rough|V4C|fno" in keys and "Poisson rough|V4C|cno_classic" in keys and not any("senseiver" in k for k in keys)  # F5 reproduced
    assert tr["train"]["Poisson rough|V4C|fno"]["ranking"][0] == "MXR3_K256" and tr["train"]["Poisson rough|V4C|cno_classic"]["complete_matrix"] is False


def test_info_ext_tables_entry_with_real_masks_and_the_october_selection(tmp_path):
    if not (REPO / "results" / "revision_october" / "classical_long.part-A.csv").exists():
        pytest.skip("results/revision_october of the source checkout absent")
    from pdeobs.revision.v2masks import mask_digest, protocol_mask
    U, lam = _basis(128, 12, seed=3)
    rng = np.random.default_rng(4)
    mu = 0.05 * rng.standard_normal(128 * 128)
    np.savez(tmp_path / "prior.npz", U=U, lam=lam, mu=mu, cellvar=((U * lam) * U).sum(1) + 1e-3, s_train=0.3)
    ids = ["rev8k-v2/poisson/low/09001/ell0025", "rev8k-v2/poisson/high/09002/ell0025"]
    parents = [i.rsplit("/", 1)[0] for i in ids]
    np.savez(tmp_path / "records.npz", ids=np.array(ids), parents=np.array(parents), regimes=np.array(["low", "high"]),
             X=np.stack([mu + U @ (np.sqrt(lam) * rng.standard_normal(12)) for _ in ids]))
    cfg = {"step": "tables", "pde": "poisson", "ell": "ell0025", "part": "validation", "prior": str(tmp_path / "prior.npz"),
           "records": str(tmp_path / "records.npz"), "repo": str(REPO)}
    out = IE.run(cfg)
    ra = [dict(zip(out["header_a"], r)) for r in out["rows_a"]]
    sel = IE.classical_selection("v2_poisson_ell0025_ref128", REPO)["selection"]
    assert len(out["rows_b"]) == 2 * sum(6 if "gappy" in sel[v] else 5 for v in IE.LAYOUTS)
    assert len(ra) == 14 and out["block"]["records"] == 2 and "agreement_with_october_table" not in out["block"]
    for r in ra:
        if r["protocol"] != "G256":
            assert r["mask_sha256"] == mask_digest(protocol_mask(r["protocol"], "poisson", r["parent_id"], rep=0, n=128))
    assert len({r["mask_sha256"] for r in ra if r["protocol"] == "G256"}) == 1 and {r["mask_shared"] for r in ra if r["protocol"] == "G256"} == {1}
    mono = IE.run(dict(cfg, mono={"reps": [0], "nested": [64, 128], "select": False}))
    assert len(mono["rows_a"]) == 4 and mono["checks"]["pairs"] == 2.0 and mono["checks"]["nested_failures"] == 0.0
    w = IE.run(dict(cfg, out_tables=str(tmp_path / "tables")))
    assert w["tables"]["rows_a"] == 14 and IE.read_table(w["tables"]["A"])[0]["dataset_id"] == "v2_poisson_ell0025_ref128"


def test_info_fix_entries_on_synthetic_stored_inputs(tmp_path, synthetic_root):
    ext, octr = str(synthetic_root["ext"]), str(synthetic_root["oct_results"])
    i2 = FX.run({"step": "I2", "info_ext": ext, "oct_results": octr})
    td = i2["train_deploy"]
    assert td["Poisson rough|V4C|senseiver_v2"]["run_token"] == "senseiver" and td["Poisson rough|V4C|senseiver_v2"]["complete_matrix"] is False
    assert i2["counts"]["all_complete_matrices"]["matrices"] == 4 and len(i2["counts"]["partial_matrices"]) == 4
    assert any(m["matrix"] == "Poisson rough|P4|fno" for m in i2["missing"]) and td["Poisson rough|V4C|fno"]["n_records"] == 36
    i5 = FX.run({"step": "I5", "info_ext": ext, "oct_results": octr})
    t5 = i5["slices"]["Poisson rough"]["targets"]
    assert t5["cov_oct@eligible"]["domain"].startswith("eligible") and t5["V4C_fno_U256"]["validation_predictions"]["available"] is False
    assert t5["cov_oct"]["layout"]["spearman_q2"]["n"] == 7 and "p_two_sided" in t5["cov_oct"]["layout"]["spearman_q2"]
    fz = FX.run({"step": "I8", "phase": "freeze", "info_ext": ext, "frozen": str(tmp_path / "i8" / "frozen.json")})
    assert fz["targets"]["Poisson rough"] == 12
    sc = FX.run({"step": "I8", "phase": "score", "info_ext": ext, "oct_results": octr, "frozen": str(tmp_path / "i8" / "frozen.json")})
    s = sc["slices"]["Poisson rough"]
    assert "V4C_fno_U256" in s["test_targets_without_validation_fit"] and sc["frozen"]["file_sha256"] == fz["file_sha256"]
    assert set(s["calibration"]) == {"cov_oct", "cov_pinv", "cov_fixed_noise"} and len(sc["summary"]) == 4 * 12
    json.dumps(sc, allow_nan=False)
    with pytest.raises(FX.Unavailable):
        FX.run({"step": "I6"})


def _rpb_split(n, seed, part, hi=0.0):
    rng = np.random.default_rng(seed)
    N = FX.RPB_N
    yy = np.arange(N) / (N - 1)
    X = np.zeros((n, N * N))
    for i in range(n):
        f = np.zeros((N, N))
        for a in range(1, 5):
            for b in range(1, 5):
                f += rng.normal() / (a * a + b * b) * (1.0 + hi * (a + b > 5)) * np.outer(np.sin(np.pi * a * yy), np.sin(np.pi * b * yy))
        X[i] = f.ravel()
    pid = ["rpb/poisson/%s/%05d" % ("out" if part == "ood" else "in", 2000 * (part == "validation") + 3000 * (part == "test") + i) for i in range(n)]
    return {"ids": [p + "/rpb/grid64" for p in pid], "parents": pid, "regimes": ["rpb"] * n, "X": X}


def test_i10_rpb_misspecification_on_synthetic_fields(tmp_path):
    data = {"train": _rpb_split(30, 1, "train"), "validation": _rpb_split(11, 2, "validation")}
    sel = {v: {"cov": {"reg": 1e-4}, "gappy": {"rank": 8, "reg": 1e-2}} for v in FX.RPB_VIEWS}
    fz = FX.i10_freeze(data, sel, path=tmp_path / "frozen" / "i10.json")
    fr = fz["frozen"]
    assert fr["test_or_ood_read"] is False and fr["validation_population"]["n"] == 11 and len(fr["targets"]) == 12
    assert set(fr["calibration"]) == {"cov_oct", "cov_pinv", "cov_fixed_noise"} and fr["prior"]["region_is_all_cells"] is False
    assert fr["prior"]["region_cells"] == 62 * 62 and fz["prior"]["sigma"] == 0.01 * fz["prior"]["s_train"]
    rule, meta = FX.read_frozen(fz["path"], kind=FX.I10_KIND)
    assert meta["format"] == "bench" and rule["targets"] == fr["targets"]
    with np.load(tmp_path / "frozen" / "i10_prior.npz") as z:
        assert np.array_equal(z["U"], fz["prior"]["U"])
    ev = {"test": _rpb_split(11, 3, "test"), "ood": _rpb_split(11, 4, "ood", hi=4.0), "train": data["train"]}
    out = FX.i10_score(rule, fz["prior"], ev)
    assert set(out["targets"]["cov_oct"]) == {"test", "ood"} and math.isfinite(out["targets"]["cov_oct"]["ood"]["models"]["M1"]["test_r2"])
    assert out["calibration"]["cov_pinv"]["ood"]["per_layout"]["U256"]["test_ratio"] > 0 and out["agreement_worst_rel_diff"] is None
    st = FX.build_panel(FX._rows_as_dicts(FX.HEADER_A, out["tables"]["A"]["test"]), FX._rows_as_dicts(FX.HEADER_B, out["tables"]["B"]["test"]), FX.RPB_VIEWS)
    oo = FX.build_panel(FX._rows_as_dicts(FX.HEADER_A, out["tables"]["A"]["ood"]), FX._rows_as_dicts(FX.HEADER_B, out["tables"]["B"]["ood"]), FX.RPB_VIEWS)
    a_ = float(np.nanmean(np.sqrt(oo.y["cov_oct"][:, 0] / np.array([max(oo.norm2[s], FX.EPS ** 2) for s in oo.ids]))))
    b_ = float(np.nanmean(np.sqrt(st.y["cov_oct"][:, 0] / np.array([max(st.norm2[s], FX.EPS ** 2) for s in st.ids]))))
    assert out["misspecification"]["cov_oct"]["U256"]["ratio_ood_over_id"] == a_ / max(b_, 1e-300)
    assert out["diagnostic_out_of_span"]["ood"]["label"].startswith("post hoc diagnostic")
    with pytest.raises(FileExistsError):
        FX.i10_freeze(data, sel, path=tmp_path / "frozen" / "i10.json")


# ---------------------------------------------------------------------------------------------------------------- campaign fixtures
def _bundle(name, *, stack=False):
    from pdeobs.bench.adapters import campaign as CB
    try:
        b = CB.from_env(name)
    except CB.BundleMissing as exc:
        pytest.skip(str(exc))
    if stack and not b.stack:
        pytest.skip("PDEOBS_REBUTTAL_STACK (tree_14ebbec9b479/src holding pdeobs/) not set: this campaign call imports pdeobs")
    return CB, b


def test_fixture_reb_information_equals_the_revision_module(tmp_path):
    """reb.information pure functions vs pdeobs.revision.information (the module this port extends): exact (same arithmetic)."""
    CB, b = _bundle("reb")
    U, lam = _basis(12, 10, seed=21)
    rng = np.random.default_rng(22)
    region = np.zeros((12, 12), dtype=bool)
    region[1:-1, 1:-1] = True
    idx = np.sort(rng.choice(np.flatnonzero(region.ravel()), 7, replace=False))
    X, y, grp = rng.standard_normal((40, 2)), rng.standard_normal(40), np.repeat(np.arange(10), 4)
    a, bb = rng.standard_normal((6, 5)), rng.standard_normal((6, 5))
    ids = ["s%02d" % i for i in range(12)]
    regs = [REGIMES[i % 3] for i in range(12)]
    calls = [("weight_diag", (U, lam, region.ravel()), F.weight_diag(U, lam, region.ravel())),
             ("dense_posterior_risk", (U, lam, idx, 0.05, region.ravel()), F.dense_posterior_risk(U, lam, idx, 0.05, region.ravel())),
             ("noise_field", ("v2_poisson_ell0025_ref128", "p7", 2, 144), F.noise_field("v2_poisson_ell0025_ref128", "p7", 2, 144)),
             ("select_parents", (ids, ["p" + i for i in ids], regs, "v2_poisson_ell0025_ref128", 2), F.select_parents(ids, ["p" + i for i in ids], regs, "v2_poisson_ell0025_ref128", 2)),
             ("fit_within_parent", (X, y, grp), F.fit_within_parent(X, y, grp)),
             ("concordance", (a, bb), F.concordance(a, bb))]
    for k, (fn, args, mine) in enumerate(calls):
        got = CB.call(b, "reb.information:%s" % fn, *args, workdir=tmp_path / ("wd%d" % k)).value
        _same(got, mine)
    beta = F.fit_within_parent(X, y, grp)
    _same(CB.call(b, "reb.information:within_parent_r2", X, y, grp, beta, workdir=tmp_path / "wd_r2").value, F.within_parent_r2(X, y, grp, beta))
    if b.stack:                                                            # geometry imports pdeobs.revision.fill
        m = _mask_fn(12)("U9", "p0", 0)
        _same(CB.call(b, "reb.information:geometry", m, False, region, True, workdir=tmp_path / "wd_geo").value, F.geometry(m, False, region, True))


def test_fixture_reb_row_helpers_are_identical(tmp_path):
    CB, b = _bundle("reb")
    rng = np.random.default_rng(23)
    x, pred, region = rng.standard_normal(144), rng.standard_normal(144), rng.random(144) > 0.3
    _same(CB.call(b, "reb.analyze_information:score", pred, x, region, workdir=tmp_path / "w1").value, IE.score(pred, x, region))
    cols, yv = [rng.random((5, 7)) + 0.5, rng.random((5, 7))], rng.random((5, 7))
    yv[1, 2] = np.nan
    _same(CB.call(b, "reb.analyze_information:stack", cols, yv, [0, 1, 4], workdir=tmp_path / "w2").value, IE.stack(cols, yv, [0, 1, 4]))
    e_v, e_m = {"U256": 0.10, "C256": 0.30, "L256": 0.25}, {"U256": 0.15, "C256": 0.20, "L256": 0.20}
    _same(CB.call(b, "reb.analyze_information:break_even_weight", e_v, e_m, "U256", workdir=tmp_path / "w3").value, IE.break_even_weight(e_v, e_m, "U256"))
    obj = {"a": [1.0, float("nan"), np.float64(2.5)], "b": (np.int64(3), float("inf"))}
    _same(CB.call(b, "reb.analyze_information:finite_json", obj, workdir=tmp_path / "w4").value, IE.finite_json(obj))


def test_fixture_reb_analyze_and_train_steps_on_synthetic_tables(tmp_path, synthetic_root):
    """REV-INFO-EXT step_analyze (panels, calibration, concordance, layout means, within-layout, prediction, INFO-MONO) and step_train
    (INFO-TRAIN) of the campaign on synthetic stored inputs vs this port: exact up to the T1 statistics gate 1e-12."""
    CB, b = _bundle("reb", stack=True)
    root, ext = synthetic_root["root"], synthetic_root["ext"]
    out = tmp_path / "reb_out"
    out.mkdir()
    for name in ("tableA_poisson_ell0025_validation.csv.gz", "tableB_poisson_ell0025_validation.csv.gz", "tableA_poisson_ell0025_test.csv.gz",
                 "tableB_poisson_ell0025_test.csv.gz", "mono_tableA_poisson_ell0025.csv.gz", "mono_tableB_poisson_ell0025.csv.gz",
                 "mono_poisson_ell0025.json"):
        shutil.copy(ext / name, out / name)
    mine = IE.analyze(out, oct_runs=IE.read_oct(IE.ANALYZE_PREFIXES, synthetic_root["oct_paths"]))["analysis"]
    CB.run_module(b, "reb.analyze_information", ["analyze", "--out", str(out), "--repo", str(REPO)], env={"REB_ROOT": str(root)},
                  workdir=tmp_path / "wd_an")
    stored = json.loads((out / "analysis.json").read_text())
    _same(_js(mine), stored, rel=1e-12)
    assert "V4C_fno_U256" in stored["slices"]["Poisson rough"]["targets"] and "Poisson rough" in stored["mono"]
    out2 = tmp_path / "reb_train"
    out2.mkdir()
    for pde, ell, _ in IE.SLICES:
        shutil.copy(ext / ("tableA_%s_%s_test.csv.gz" % (pde, ell)), out2)
    rep, rows = IE.train_deploy(IE.read_oct(IE.TRAIN_PREFIXES, synthetic_root["oct_paths"]),
                                {(p, e): IE.read_table(IE.table_path(out2, "A", p, e, "test")) for p, e, _ in IE.SLICES})
    CB.run_module(b, "reb.analyze_information", ["train", "--out", str(out2), "--repo", str(REPO)], env={"REB_ROOT": str(root)},
                  workdir=tmp_path / "wd_tr")
    _same(_js(IE.finite_json(rep)), json.loads((out2 / "train_deploy.json").read_text()), rel=1e-12)
    with gzip.open(out2 / "train_deploy.csv.gz", "rt", encoding="utf-8") as f:
        stored_rows = list(csv.reader(f))[1:]
    assert [r[:5] for r in stored_rows] == [[str(c) for c in r[:5]] for r in rows]


def test_fixture_rex_pure_functions_are_identical(tmp_path):
    CB, b = _bundle("rex")
    k = iter(range(100))

    def call(fn, *args):
        return CB.call(b, "rex.info_fix:%s" % fn, *args, workdir=tmp_path / ("w%d" % next(k))).value
    for run in ("V4C__poisson__ell0025__fno__MXR3_K256__s1102", "V4C__poisson__ell009__senseiver__U256__s1101", "P7__darcy__ell0025__fno__MXR3_K256__nearest__s1103"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", AliasNotice)
            _same(call("parse_run_fixed", run), FX.parse_run_fixed(run))
            _same(call("run_id", "V4C", "darcy", "ell0025", "senseiver_v2", "C256", 1102), FX.run_id("V4C", "darcy", "ell0025", "senseiver_v2", "C256", 1102))
    rows = [{"task": t, "dataset_id": "v2_poisson_ell0025_ref128", "view": v, "method": m, "mean": str(0.1 * (i + 1)), "selection": ""}
            for i, (t, v, m) in enumerate([("V4cls__poisson__ell0025", "U256", "cov_linear"), ("V4cls__poisson__ell0025__g64", "U256", "cov_linear"),
                                           ("V4cls__poisson__ell0025", "C256", "gappy_pod_ridge")])]
    _same(call("classical_means", rows, "v2_poisson_ell0025_ref128", "V4cls__poisson__ell0025"),
          FX.classical_means(rows, "v2_poisson_ell0025_ref128", "V4cls__poisson__ell0025"))
    runs = [{"pde": "poisson", "suite": "v2eval7", "cohort": "P4", "method": "voronoi_cnn", "run_id": "P4__poisson__ell0025__voronoi_cnn__%s__s%d" % (p, s),
             "seed": str(s), "protocol": p, "view": v + "__rep0", "mean": str(0.01 * s % 7)} for p in ("U256", "C256") for v in ("U256", "L256")
            for s in (1101, 1102, 1103, 1104)]
    _same(call("learned_means", runs, "poisson", "ell0025", "P4", "voronoi_cnn"), dict(FX.learned_means(runs, "poisson", "ell0025", "P4", "voronoi_cnn")))
    _same(call("seed_mean3", {1101: 1.0, 1102: 2.0, 1103: 4.0, 1104: 9.0}), FX.seed_mean3({1101: 1.0, 1102: 2.0, 1103: 4.0, 1104: 9.0}))
    rng = np.random.default_rng(24)
    xs, ys = rng.random(7).tolist(), rng.random(7).tolist()
    ys[3] = None
    _same(call("spearman_exact", xs, ys), FX.spearman_exact(xs, ys))
    a = np.array([3.0, 1.0, 3.0, 2.0, 5.0])
    _same(call("rankdata", a), FX.rankdata(a))
    v9 = np.arange(9.0) ** 1.5
    _same(call("demean_by", v9, np.repeat([0, 1, 2], 3)), FX.demean_by(v9, np.repeat([0, 1, 2], 3)))
    cols, yv = [rng.random((4, 7)) + 0.5, rng.random((4, 7))], rng.random((4, 7))
    yv[0, 0] = 0.0
    _same(call("stack", cols, yv, [1, 2]), FX.stack(cols, yv, [1, 2]))
    x, pred, region = rng.standard_normal(64), rng.standard_normal(64), rng.random(64) > 0.5
    _same(call("score_field", pred, x, region), IE.score(pred, x, region))
    obj = {"a": np.array([1.0, np.nan]), "b": np.bool_(True), "c": np.int32(4)}
    _same(call("finite", obj), FX.finite(obj))


def test_fixture_rex_rpb_prior_is_identical(tmp_path):
    CB, b = _bundle("rex", stack=True)
    X = _rpb_split(20, 31, "train")["X"]
    _same(CB.call(b, "rex.info_fix:rpb_prior", X, workdir=tmp_path / "w").value, FX.rpb_prior(X))


def test_fixture_rex_i2_i5_i8_steps_on_synthetic_inputs(tmp_path, synthetic_root):
    """rex.info_fix I2, I5 and I8 (freeze + score) of the campaign on synthetic stored inputs vs this port (T1 gate 1e-12)."""
    CB, b = _bundle("rex", stack=True)
    root, ext, octr = synthetic_root["root"], str(synthetic_root["ext"]), str(synthetic_root["oct_results"])
    env = {"REB_ROOT": str(root)}

    def rex_dir(res, step, *sub):                                          # REX_ROOT = <work dir>/rex_root (campaign bridge)
        return Path(res.workdir, "rex_root", "results", "info_fix", step, "fx", *sub)
    r2 = CB.run_module(b, "rex.info_fix", ["I2", "--tag", "fx"], env=env, workdir=tmp_path / "wd2")
    d2 = rex_dir(r2, "I2")
    mine2 = FX.run({"step": "I2", "info_ext": ext, "oct_results": octr})
    _same(mine2["train_deploy"], json.loads((d2 / "train_deploy.json").read_text()), rel=1e-12)
    _same(mine2["counts"], json.loads((d2 / "counts.json").read_text()), rel=1e-12)
    _same(mine2["missing"], json.loads((d2 / "missing.json").read_text()))
    _same(mine2["checks"], json.loads((d2 / "checks.json").read_text()))
    r5 = CB.run_module(b, "rex.info_fix", ["I5", "--tag", "fx"], env=env, workdir=tmp_path / "wd5")
    mine5 = FX.run({"step": "I5", "info_ext": ext, "oct_results": octr})
    _same(mine5["slices"], json.loads((rex_dir(r5, "I5") / "analysis.json").read_text())["slices"], rel=1e-12)
    r8 = CB.run_module(b, "rex.info_fix", ["I8", "--phase", "both", "--tag", "fx"], env=env, workdir=tmp_path / "wd8")
    frozen = json.loads((rex_dir(r8, "I8", "freeze") / "frozen_calibration.json").read_text())
    FX.run({"step": "I8", "phase": "freeze", "info_ext": ext, "frozen": str(tmp_path / "i8.json")})
    rule, _ = FX.read_frozen(tmp_path / "i8.json")
    _same(rule["slices"], frozen["slices"], rel=1e-12)
    sc = FX.run({"step": "I8", "phase": "score", "info_ext": ext, "oct_results": octr, "frozen": str(tmp_path / "i8.json")})
    _same(sc["slices"], json.loads((rex_dir(r8, "I8", "score") / "scores.json").read_text())["slices"], rel=1e-12)
    stored_score_from_rex_file = FX.run({"step": "I8", "phase": "score", "info_ext": ext, "oct_results": octr,
                                         "frozen": str(rex_dir(r8, "I8", "freeze") / "frozen_calibration.json")})
    assert stored_score_from_rex_file["frozen"]["format"] == "rex (stored)"
    _same(stored_score_from_rex_file["slices"], sc["slices"], rel=1e-12)


# ---------------------------------------------------------------------------------------------------------------- data-gated
def _env_path(var, *rel, what=""):
    root = os.environ.get(var)
    if not root:
        pytest.skip(f"{var} not set: {what}")
    p = Path(root).joinpath(*rel)
    if not p.exists():
        pytest.skip(f"{p} absent ({var}): {what}")
    return Path(root)


# The stored INFO-EXT tables were written with ONE BLAS thread (the setting recorded with the stored tables). Threaded BLAS
# inside np.linalg.eigh moves eigenpairs at the ulp level with the thread count; the noiseless pseudoinverse limit (PINV_TOL 1e-6:
# conditioning up to 1e12) and the reg-1e-6 / pseudoinverse covariance predictions of clustered layouts amplify that past the T1
# bound. These T1 recomputations therefore run at the stored thread count: in this process when it has it, else in a child pytest
# that has it (the child's result is this test's result; the criterion is unchanged).
_STORED_BLAS_THREADS = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def _ran_at_stored_blas_threads(request) -> bool:
    """False: this process has the stored thread count (run the body here). True: the body ran and passed in a child process."""
    if all(os.environ.get(k) == v for k, v in _STORED_BLAS_THREADS.items()):
        return False
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", request.node.nodeid],
                       cwd=str(request.config.rootpath), env=dict(os.environ, **_STORED_BLAS_THREADS), capture_output=True, text=True)
    out = r.stdout + r.stderr
    assert r.returncode == 0 and "1 passed" in out and "skipped" not in out, out[-6000:]
    return True


def _check_row(stored, mine, header, rel=1e-10):
    for col, m in zip(header, mine):
        s = stored[col]
        if isinstance(m, float):
            assert s != "" and abs(float(s) - m) <= rel * max(abs(m), abs(float(s)), 1e-300), (col, s, m)
        elif isinstance(m, int) and not isinstance(m, bool):
            assert int(s) == m, (col, s, m)
        else:
            assert s == str(m), (col, s, m)


def test_data_table_a_rows_recompute_from_the_stored_basis(request):
    """T1: rows of the stored INFO-EXT table A (Poisson rough, test, first 2 records x 7 layouts) from the stored basis and the
    identity masks; mask digests T0 (exact)."""
    from pdeobs.revision.v2masks import mask_digest, protocol_mask
    d = _env_path("PDEOBS_BENCH_REB_RESULTS", "rev_info_ext_v1", "basis", "poisson_ell0025.npz", what="follow-up results root") / "rev_info_ext_v1"
    if _ran_at_stored_blas_threads(request):
        return
    rows = IE.read_table(IE.table_path(d, "A", "poisson", "ell0025", "test"))
    sids = sorted({r["sample_id"] for r in rows})[:2]
    g = IE.slice_context("poisson", "ell0025", IE.load_prior(d / "basis" / "poisson_ell0025.npz"))
    fixed = IE.fixed_layouts(g)
    n = 0
    for r in (r for r in rows if r["sample_id"] in sids):
        if r["protocol"] in fixed:
            mask, digest, geo, L = fixed[r["protocol"]]
            shared = 1
        else:
            mask = protocol_mask(r["protocol"], "poisson", r["parent_id"], rep=0, n=128)
            digest, shared = mask_digest(mask), 0
            geo = F.geometry(mask, False, g["region2d"], boundary=True)
            L = F.Layout(g["U"], g["lam"], np.flatnonzero(mask.ravel()), g=g["g"])
        _check_row(r, IE.table_a_row(g, r["part"], r["sample_id"], r["parent_id"], r["regime"], r["protocol"], 0, digest, shared, geo, L), IE.HEADER_A)
        n += 1
    assert n == 14


def test_data_table_b_rows_recompute_with_the_stored_fields(request):
    """T1: the classical rows of one stored test record (Poisson rough) from the stored basis, the V2 store and the October selection."""
    d = _env_path("PDEOBS_BENCH_REB_RESULTS", "rev_info_ext_v1", "basis", "poisson_ell0025.npz", what="follow-up results root") / "rev_info_ext_v1"
    store = _env_path("PDEOBS_BENCH_V2_ROOT", "v2_poisson_ell0025_ref128", what="V2 store")
    if not (REPO / "results" / "revision_october" / "classical_long.part-A.csv").exists():
        pytest.skip("results/revision_october of the source checkout absent")
    if _ran_at_stored_blas_threads(request):
        return
    rowsB = IE.read_table(IE.table_path(d, "B", "poisson", "ell0025", "test"))
    sid = sorted({r["sample_id"] for r in rowsB})[0]
    rec = IE.load_split(store, "poisson", "ell0025", ids=[sid])["test"]
    assert rec["ids"] == [sid]
    g = IE.slice_context("poisson", "ell0025", IE.load_prior(d / "basis" / "poisson_ell0025.npz"),
                         selection=IE.classical_selection("v2_poisson_ell0025_ref128", REPO))
    _, rb = IE.slice_rows(g, "test", sid, rec["parents"][0], rec["regimes"][0], rec["X"][0], fixed=IE.fixed_layouts(g))
    rb.sort(key=lambda r: (r[2], IE.LAYOUTS.index(r[5]), r[8]))            # the order of the stored table (REB:240)
    stored = [r for r in rowsB if r["sample_id"] == sid]
    assert len(stored) == len(rb) == 7 * 6
    for s, m in zip(stored, rb):
        _check_row(s, m, IE.HEADER_B)


def test_data_i2_recomputes_the_stored_counts_and_matrices():
    """Stored rex info_fix I2 (main): counts exact, the audit counts reproduced, matrices at the T1 statistics gate (1e-12)."""
    rex = _env_path("PDEOBS_BENCH_REX_RESULTS", "info_fix", "I2", "main", "counts.json", what="expansion results root")
    octr = _env_path("PDEOBS_BENCH_OCT_RESULTS", "part-A", "update_20261021", "per_record", "v2eval7.csv.gz", what="October per-record exports")
    d = _env_path("PDEOBS_BENCH_REB_RESULTS", "rev_info_ext_v1", what="follow-up results root") / "rev_info_ext_v1"
    out = FX.run({"step": "I2", "info_ext": str(d), "oct_results": str(octr)})
    st = FX.read_info_fix(rex, "I2")["content"]
    _same(out["counts"], st["counts.json"], rel=1e-12)
    _same(out["train_deploy"], st["train_deploy.json"], rel=1e-12)
    _same(out["missing"], st["missing.json"])
    for group, exp in FX.AUDIT_COUNTS.items():
        assert {k: out["counts"][group][k] for k in exp} == exp
    assert all(c["pass"] for g_ in out["checks"].values() for c in g_.values())


def test_data_i8_frozen_classical_fits_recompute_from_the_validation_tables():
    """Stored rex info_fix I8 (main) freeze: the classical targets of Poisson rough refitted on the stored validation tables (T1, 1e-10:
    least squares); calibration constants (1e-12); the validation population exactly."""
    rex = _env_path("PDEOBS_BENCH_REX_RESULTS", "info_fix", "I8", "main", "freeze", "frozen_calibration.json", what="expansion results root")
    d = _env_path("PDEOBS_BENCH_REB_RESULTS", "rev_info_ext_v1", what="follow-up results root") / "rev_info_ext_v1"
    frozen = json.loads((rex / "info_fix" / "I8" / "main" / "freeze" / "frozen_calibration.json").read_text())
    blk = frozen["slices"]["Poisson rough"]
    Pv = FX.build_panel_files(*FX.info_ext_tables(d, "poisson", "ell0025", "validation"))
    FX.add_region_variants(Pv)
    assert blk["validation_population"] == FX.population(Pv.ids)
    for name in sorted(Pv.y):
        _same(_js(FX.finite(FX.fit_target(Pv, name))), blk["targets"][name], rel=1e-10)
        c = FX.calib_constants(Pv, name)
        if c:
            _same(_js(FX.finite(c)), blk["calibration"][name], rel=1e-12)


def test_data_i1_recomputes_the_stored_join():
    """Stored rex info_fix I1 (main): rank correlations, checks, classical join and missing families from the stored REV-INFO / REV-RINO
    records and this repository's public October tables (the same files as the follow-up tree)."""
    rex = _env_path("PDEOBS_BENCH_REX_RESULTS", "info_fix", "I1", "main", "checks.json", what="expansion results root")
    reb = _env_path("PDEOBS_BENCH_REB_RESULTS", "rev_info_v1", what="follow-up results root")
    if not (REPO / "results" / "revision_october" / "classical_long.part-A.csv").exists():
        pytest.skip("results/revision_october of the source checkout absent")
    out = FX.run({"step": "I1", "rev_info": str(reb / "rev_info_v1"), "rino": str(reb / "rev_rino_v1"), "repo": str(REPO)})
    st = FX.read_info_fix(rex, "I1")["content"]
    _same(out["rank_correlations"], st["rank_correlations.json"], rel=1e-12)
    _same(out["checks"], st["checks.json"], rel=1e-12)
    _same(out["missing"], st["missing.json"])
    assert out["checks"]["defect_values_changed"] == 14 and out["checks"]["poisson_rough_vs_audit_table"]["pass"]
