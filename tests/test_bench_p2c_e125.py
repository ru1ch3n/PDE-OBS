"""pdeobs.bench phase 2 part C: the post-hoc October analyses E1 (A07, RPB OOD diagnosis), E2 (A08, data-consistent
transfer) and E5 (F10, composition reference; privileged diagnostics) of pdeobs.bench.analyses.e125.

Synthetic tests: CPU, deterministic, well under 30 s (numpy / scipy; torch for the E5 reconstruction tests, h5py for the
stored-block test). Campaign fixtures run the October functions in a separate process through
pdeobs.bench.adapters.campaign when PDEOBS_CAMPAIGN_CODE points at the campaign code (supp/ and rev8k/); the arithmetic is
identical, so they compare exactly. Data-gated tests recompute published numbers from stored files and need
PDEOBS_BENCH_OCT_ROOT (October root), PDEOBS_BENCH_RPB_ROOT (V2 store holding the converted RPB view),
PDEOBS_BENCH_OCT_RESULTS (October per-record exports) and optionally PDEOBS_BENCH_E5_ROOT (root holding the E5 score files).
Every gated test skips cleanly without its variable."""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import numpy as np
import pytest

from pdeobs.bench.adapters import campaign as CB
from pdeobs.bench.analyses import e125 as E
from pdeobs.bench.data import PopulationError
from pdeobs.bench.records import PoolingError
from pdeobs.bench.stats import rank
from pdeobs.revision.classical import rel
from pdeobs.revision.dc import dc_split
from pdeobs.revision.fill import nearest_fill
from pdeobs.revision.scoring import strict_score
from pdeobs.revision.stats import ParentResamples

REPO = Path(__file__).resolve().parents[1]
FINAL = REPO / "results" / "revision_october" / "final_analyses"
IDS = [f"rev8k-v2/poisson/{g}/{k:05d}/ell009" for g in ("low", "medium", "high") for k in range(4)]
REG = {i: i.split("/")[2] for i in IDS}


def _bundle(name: str = "oct"):
    try:
        return CB.from_env(name)                    # "oct" = the October code (supp/, rev8k/)
    except CB.BundleMissing as exc:
        pytest.skip(str(exc))


def _published(name: str) -> dict:
    p = FINAL / E.PUBLISHED[name]
    if not p.is_file():
        pytest.skip(f"{p} is not in this tree")
    return json.loads(p.read_text(encoding="utf-8"))


def _env_dir(var: str) -> Path:
    v = os.environ.get(var)
    if not v or not os.path.isdir(v):
        pytest.skip(f"{var} not set: data-gated test skipped")
    return Path(v)


# ---------------------------------------------------------------------------------------------------------------- E1 (A07)
def _layout(rng, k, n, K):
    out = np.zeros((k, n, n), dtype=bool)
    for i in range(k):
        out[i].reshape(-1)[rng.choice(n * n, K, replace=False)] = True
    return out


def _e1_problem(seed: int = 0, n: int = 8, n_train: int = 80, n_eval: int = 6):
    """Fields of rank 6 + noise on 64 cells; 80 training records (more rows than cells: the chunked covariance branch of
    pod_eig, every one of the 64 modes numerically non-zero, so the kept count is deterministic); OOD = a shifted population;
    layouts with K = 20 and K = 48 cells."""
    rng = np.random.default_rng(seed)
    d = n * n
    Q = np.linalg.qr(np.random.default_rng(11).standard_normal((d, 6)))[0]
    amp = np.array([1.0, 0.8, 0.6, 0.45, 0.3, 0.2])

    def draw(k, shift=0.0):
        a = rng.standard_normal((k, 6)) * amp
        f = 0.5 + a @ Q.T + 0.05 * rng.standard_normal((k, d)) + shift * rng.standard_normal((k, d))
        return f.reshape(k, n, n).astype(np.float32)

    fields = {"train": draw(n_train), "validation": draw(n_eval), "test": draw(n_eval), "ood": draw(n_eval, shift=0.3)}
    masks = {p: {"K20": _layout(rng, n_eval, n, 20), "K48": _layout(rng, n_eval, n, 48)} for p in E.E1_CURVE_PARTS}
    return fields, masks


def _e1_basis_problem(seed: int = 4, n: int = 8, r: int = 20, n_eval: int = 6):
    """A tiny covariance problem with an explicit prior: r = 20 orthonormal modes on 64 cells, eigenvalues 1 ... 0.01. The
    evaluation fields carry a component outside the span (the E1 'OOD' mechanism); K = 12 < r (dual solve) and K = 32 > r
    (primal solve)."""
    rng = np.random.default_rng(seed)
    d = n * n
    U = np.linalg.qr(rng.standard_normal((d, r)))[0]
    lam = np.linspace(1.0, 0.01, r)
    mu = 0.3 + 0.1 * rng.standard_normal(d)
    a = rng.standard_normal((n_eval, r)) * np.sqrt(lam)
    out_of_span = 0.2 * rng.standard_normal((n_eval, d))
    f = (mu + a @ U.T + out_of_span).reshape(n_eval, n, n).astype(np.float32)
    return {"mu": mu, "U": U, "lam": lam}, f, {"K12": _layout(rng, n_eval, n, 12), "K32": _layout(rng, n_eval, n, 32)}


def _direct_cov(mu, U, lam, t, m, alpha):
    """u = mu + C S^T (S C S^T + lam_r I)^-1 (z - S mu), lam_r = alpha trace(S C S^T) / K, by dense solves: the K-space form
    when K <= modes, the push-through form ((S U)^T (S U) + lam_r diag(1 / lam)) c = (S U)^T b when K > modes."""
    SU = U[m]
    b = t[m] - mu[m]
    G = (SU * lam) @ SU.T
    K = G.shape[0]
    lr = alpha * np.trace(G) / K
    if K <= U.shape[1]:
        c = lam * (SU.T @ np.linalg.solve(G + lr * np.eye(K), b))
    else:
        c = np.linalg.solve(SU.T @ SU + lr * np.diag(1.0 / lam), SU.T @ b)
    return mu + U @ c


def _direct_gappy(mu, Ug, t, m, alpha):
    A = Ug[m]
    b = t[m] - mu[m]
    if alpha == 0:
        c = np.linalg.lstsq(A, b, rcond=None)[0]
    else:
        lam = alpha * np.trace(A.T @ A) / A.shape[1]
        c = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ b)
    return mu + Ug @ c


def test_dist_counts_non_finite_values_and_keeps_them_out_of_the_statistics():
    v = [0.5, 2.0, 20.0, float("inf"), float("nan"), 3.0]
    d = E.dist(v)
    f = np.array([0.5, 2.0, 20.0, 3.0])
    assert d["n"] == 4 and d["nonfinite"] == 2 and d["mean"] == float(f.mean()) and d["max"] == 20.0
    assert d["share_gt1"] == 0.75 and d["share_gt10"] == 0.25 and d["p90"] == float(np.quantile(f, 0.9))
    assert E.dist([float("nan")]) == {"n": 0}


def test_spectrum_bands_put_a_single_mode_in_its_band():
    n = 64                                                            # wavenumbers 5 and 20 below the Nyquist index 32
    x = np.arange(n)
    F = np.stack([np.cos(2 * np.pi * 5 * x / n)[None, :].repeat(n, 0), np.cos(2 * np.pi * 20 * x / n)[:, None].repeat(n, 1)])
    b0 = E.spectrum_bands(F[:1])
    assert abs(b0["k4-8"] - 1.0) < 1e-12 and sum(b0.values()) == pytest.approx(1.0, abs=1e-12)
    b = E.spectrum_bands(F)
    assert b["k4-8"] == pytest.approx(0.5, abs=1e-12) and b["k16-24"] == pytest.approx(0.5, abs=1e-12)


def test_cov_multi_equals_the_direct_conditional_mean_in_both_branches():
    rng = np.random.default_rng(1)
    for K, r in ((12, 20), (30, 8)):                    # dual (r > K) and primal (r <= K) solves
        SU = rng.standard_normal((K, r))
        w = rng.random(r) + 0.05
        b = rng.standard_normal(K)
        regs = [0.0, 1e-6, 1e-2, 1.0]
        got = E.cov_multi(SU, w, b, regs)
        G = (SU * w) @ SU.T
        for reg, c in zip(regs, got):
            lr = reg * np.trace(G) / K
            if K <= r:
                ref = w * (SU.T @ np.linalg.solve(G + lr * np.eye(K), b))
            else:
                ref = np.linalg.solve(SU.T @ SU + lr * np.diag(1.0 / w), SU.T @ b)
            np.testing.assert_allclose(c, ref, rtol=1e-9, atol=1e-12)


def test_pod_eig_matches_the_svd_in_both_branches():
    rng = np.random.default_rng(2)
    for shape, r in (((30, 50), 30), ((600, 12), 12)):           # Gram (N <= d) and chunked dsyrk covariance (N > d)
        X = (rng.standard_normal(shape) * np.linspace(2.0, 0.5, shape[1])).astype(np.float32)
        mu, U, s = E.pod_eig(X, r)
        Xc = X.astype(np.float64) - X.astype(np.float64).mean(0)
        _, sv, vt = np.linalg.svd(Xc, full_matrices=False)
        np.testing.assert_allclose(mu, X.mean(0, dtype=np.float64), rtol=0, atol=0)
        k = min(len(sv), r) - 1                                   # the last centred mode of the Gram branch is ~0
        np.testing.assert_allclose(s[:k], sv[:k], rtol=1e-9)
        np.testing.assert_allclose(np.abs(np.sum(U[:, :k] * vt[:k].T, axis=0)), 1.0, atol=1e-8)


def test_e1_basis_keeps_the_nonzero_modes_with_the_eigenvalue_prior():
    fields, _ = _e1_problem()
    tr = fields["train"].reshape(len(fields["train"]), -1)
    b = E.e1_basis(tr)
    Xc = tr.astype(np.float64) - tr.mean(0, dtype=np.float64)
    sv = np.linalg.svd(Xc, compute_uv=False)
    assert b["summary"] == {"train_records": 80, "state_dim": 64, "modes_kept": 64,
                            "energy_at": {"16": float((b["s"][:16] ** 2).sum() / (b["s"] ** 2).sum()),
                                          "64": float((b["s"][:64] ** 2).sum() / (b["s"] ** 2).sum())}}
    np.testing.assert_allclose(b["lam"], sv ** 2 / 79, rtol=1e-9)
    np.testing.assert_allclose(b["U"].T @ b["U"], np.eye(64), atol=1e-10)


def test_e1_curves_and_representation_split_equal_direct_linear_algebra():
    basis, f, masks = _e1_basis_problem()
    mu, U, lam = basis["mu"], basis["U"], basis["lam"]
    setting = {"cov_reg": 1e-4, "gappy_rank": 8, "gappy_reg": 1e-4}
    at_reg = E.E1_ALPHAS.index(1e-4)
    for view in ("K12", "K32"):
        X, M, Z = E.e1_records(f, masks[view])
        curve, at, raw = E.e1_view(X, M, Z, basis, setting, part="ood")
        ts = [X[j].astype(np.float64) for j in range(len(X))]
        for a, alpha in enumerate(E.E1_ALPHAS):
            cov = [rel(_direct_cov(mu, U, lam, ts[j], M[j], alpha), ts[j]) for j in range(len(X))]
            gap = [rel(_direct_gappy(mu, U[:, :8], ts[j], M[j], alpha), ts[j]) for j in range(len(X))]
            np.testing.assert_allclose(raw["cov"][a], cov, rtol=1e-7)
            np.testing.assert_allclose(raw["gappy"][a], gap, rtol=1e-7)
            assert curve["cov"][str(alpha)] == {"mean": float(np.mean(raw["cov"][a])), "median": float(np.median(raw["cov"][a]))}
            assert curve["gappy_rank_8"][str(alpha)]["mean"] == float(np.mean(raw["gappy"][a]))
        assert raw["diag"]["rel"] == raw["cov"][at_reg] and raw["diag"]["gappy_rel"] == raw["gappy"][at_reg]
        for j in range(len(X)):
            t = ts[j]
            pr = np.linalg.norm((t - mu) - U @ (U.T @ (t - mu))) / np.linalg.norm(t)        # outside the training span
            assert raw["diag"]["proj_resid"][j] == pytest.approx(pr, rel=1e-12) and pr > 0.05
            SU = U[M[j]]
            G0 = (SU * lam) @ SU.T
            w = np.linalg.eigvalsh(G0)
            lm = 1e-4 * np.trace(G0) / G0.shape[0]
            assert raw["diag"]["cond"][j] == pytest.approx((max(w.max(), 0) + lm) / (max(w.min(), 0) + lm), rel=1e-12)
            c_hat = np.linalg.lstsq(U, _direct_cov(mu, U, lam, t, M[j], 1e-4) - mu, rcond=None)[0]
            assert raw["diag"]["coef_err"][j] == pytest.approx(np.linalg.norm(U.T @ (t - mu) - c_hat) / np.linalg.norm(t), rel=1e-6)
        assert max(raw["diag"]["split_check"]) < 1e-10 and max(raw["diag"]["kspace_vs_latent"]) < 1e-8
        assert at["rel"] == E.dist(raw["diag"]["rel"]) and at["coef_err"]["n"] == len(X)
    _c, at_val, _r = E.e1_view(*E.e1_records(f, masks["K12"]), basis, setting, part="validation")
    assert at_val is None                                                     # validation: curves only (rpbdiag.py:122-123)


def test_e1_analysis_schema_skips_missing_layouts_and_refuses_a_test_or_ood_setting():
    fields, masks = _e1_problem(seed=3)
    for p in E.E1_CURVE_PARTS:
        masks[p]["L256"] = ValueError("L256 does not exist on this grid")
    sources = {p: 2.0 * f for p, f in fields.items()}
    setting = {"cov_reg": 1e-4, "gappy_rank": 10, "gappy_reg": 1e-4}
    out = E.e1_analysis(fields, masks, setting, sources=sources, views=["K20", "K48", "L256"])
    assert list(out["populations"]) == list(E.E1_PARTS) and out["populations"]["train"]["records"] == 80
    assert out["basis"]["modes_kept"] == 64 and out["basis"]["train_records"] == 80
    assert set(out["populations"]["ood"]) == {"records", "u_norm", "f_norm", "u_spectrum_bands", "f_spectrum_bands"}
    norms = np.linalg.norm(fields["ood"].astype(np.float64).reshape(6, -1), axis=1)
    assert out["populations"]["ood"]["u_norm"]["mean"] == pytest.approx(float(norms.mean()), rel=1e-12)
    assert set(out["curves"]) == set(E.E1_CURVE_PARTS) and set(out["at_reported"]) == {"test", "ood"}
    assert out["curves"]["ood"]["L256"] == {"skipped": "L256 does not exist on this grid"}
    assert out["alpha_grid"] == list(E.E1_ALPHAS) and out["reported_setting"] == setting
    assert set(out["at_reported"]["test"]["K20"]) == set(E.E1_DIAG)
    rep = E.run({"analysis": "analysis:e1_rpb_ood", "arrays": {"fields": fields, "sources": sources, "masks": masks}, "views": ["K20"],
                 "reported_setting": setting, "published": False})
    assert rep["component"] == "A07" and rep["labels"]["post_hoc"] and rep["final"]["at_reported_setting"] == rep["e1"]["at_reported"]
    for pop in ("test", "ood", "confirm"):
        with pytest.raises(PopulationError):
            E.e1_analysis(fields, masks, dict(setting, population=pop), views=["K20"])


def test_e1_published_file_is_internally_consistent():
    pub = _published("e1")
    rs = pub["reported_setting"]
    g = "gappy_rank_%d" % rs["gappy_rank"]
    assert pub["alpha_grid"] == list(E.E1_ALPHAS) and set(pub["curves"]) == set(E.E1_CURVE_PARTS)
    assert set(pub["at_reported_setting"]) == {"test", "ood"} and set(pub["populations"]) == set(E.E1_PARTS)
    for part, views in pub["at_reported_setting"].items():
        assert set(views) == set(E.E1_VIEWS)
        for v, st in views.items():
            cv = pub["curves"][part][v]                    # cs[-1] and the alpha = reg entry are the same coefficients
            assert st["rel"]["mean"] == cv["cov"][str(rs["cov_reg"])]["mean"]
            assert st["rel"]["median"] == cv["cov"][str(rs["cov_reg"])]["median"]
            assert st["gappy_rel"]["mean"] == cv[g][str(rs["gappy_reg"])]["mean"]
            assert st["rel"]["n"] + st["rel"]["nonfinite"] == pub["populations"][part]["records"]


def test_e1_kernels_equal_the_campaign_functions(tmp_path):
    b = _bundle()
    rng = np.random.default_rng(31)
    v = np.concatenate([rng.random(50) * 20.0, [np.inf, np.nan]])
    assert CB.call(b, "rev8k.rpbdiag:dist", v, workdir=tmp_path / "dist").value == E.dist(v)
    F = rng.standard_normal((5, 16, 16))
    assert CB.call(b, "rev8k.rpbdiag:spectrum_bands", F, workdir=tmp_path / "bands").value == E.spectrum_bands(F)
    for K, r in ((12, 20), (30, 8)):
        SU, w, bb, regs = rng.standard_normal((K, r)), rng.random(r) + 0.05, rng.standard_normal(K), [0.0, 1e-8, 1e-4, 1.0]
        got = CB.call(b, "rev8k.nclassical:cov_multi", SU, w, bb, regs, workdir=tmp_path / f"cov{K}").value
        assert all(np.array_equal(x, y) for x, y in zip(got, E.cov_multi(SU, w, bb, regs)))
        got = CB.call(b, "rev8k.nclassical:ridge_multi", SU, bb, regs, workdir=tmp_path / f"ridge{K}").value
        assert all(np.array_equal(x, y) for x, y in zip(got, E.ridge_multi(SU, bb, regs)))
    for shape, r in (((40, 64), 40), ((600, 12), 12)):
        X = rng.standard_normal(shape).astype(np.float32)
        got = CB.call(b, "rev8k.v2classical:pod_eig", X, r, workdir=tmp_path / f"pod{shape[0]}").value
        assert all(np.array_equal(x, y) for x, y in zip(got, E.pod_eig(X, r)))


def test_e1_populations_and_basis_recompute_the_published_values():
    root = _env_dir("PDEOBS_BENCH_RPB_ROOT")
    pub = _published("e1")
    fields, sources, _masks, meta = E.e1_inputs_from_store(root, repo_root=REPO, views=())
    assert {p: m["records"] for p, m in meta.items()} == {"train": 1024, "validation": 128, "test": 256, "ood": 256}
    for part, want in pub["populations"].items():
        cmp = E.compare_tree(E.e1_population(fields[part], sources[part]), want)
        assert cmp["n_missing"] == 0 and cmp["n_mismatched"] == 0 and cmp["max_rel"] <= 1e-12, cmp["worst"]
    basis = E.e1_basis(fields["train"].reshape(len(fields["train"]), -1))["summary"]
    assert (basis["train_records"], basis["state_dim"]) == (pub["basis"]["train_records"], pub["basis"]["state_dim"]) == (1024, 4096)
    # the kept count (s > 1e-10 s_0) includes float32-quantisation modes whose eigenvalues lie near the round-off level of the
    # Gram eigensolver; a different LAPACK build may flip the sign (clip) of a few: reported, bounded, not bit-gated
    assert abs(basis["modes_kept"] - pub["basis"]["modes_kept"]) <= 10, (basis["modes_kept"], pub["basis"]["modes_kept"])
    cmp = E.compare_tree(basis["energy_at"], pub["basis"]["energy_at"])
    assert cmp["n_missing"] == 0 and cmp["max_rel"] <= 1e-10, cmp["worst"]


# ---------------------------------------------------------------------------------------------------------------- E2 (A08)
def _block(rng, n=12, side=6, frac=0.3):
    t = rng.standard_normal((n, side, side, 1)).astype(np.float32)
    p = (t + 0.2 * rng.standard_normal(t.shape)).astype(np.float32)
    m = rng.random((n, side, side, 1)) < frac
    return p, t, m


def test_e2_dc_block_equals_dc_split_aligned_by_id_and_refuses_bad_blocks():
    rng = np.random.default_rng(5)
    p, t, m = _block(rng)
    perm = rng.permutation(len(IDS))
    p_ids = [IDS[k] for k in perm]
    t64 = t.astype(np.float64)
    out = E.e2_dc_block(p_ids, p[perm], m[perm], IDS, t64, IDS)
    ref = dc_split(p, t64, m)
    assert [r[0] for r in out["per_record"]] == IDS
    assert np.array_equal(np.array([r[1:] for r in out["per_record"]]), np.stack([ref["obs"], ref["hid"], ref["hid_rel"]], 1))
    assert np.array_equal(np.array([r[1] for r in out["per_record_raw"]]), ref["raw"])
    assert out["mean"] == {k: float(ref[k].mean()) for k in ("raw", "obs", "hid", "hid_rel")}
    assert out["median"] == {k: float(np.median(ref[k])) for k in ("raw", "hid", "hid_rel")}
    assert out["observed_fraction"] == float(m.mean())
    np.testing.assert_allclose(ref["raw"] ** 2, ref["obs"] ** 2 + ref["hid"] ** 2, rtol=1e-13)
    sc = strict_score(p_ids, p[perm], IDS, t64, IDS)                          # the stored-score check is the raw mean
    assert sc["mean"] == out["mean"]["raw"]
    assert E.e2_dc_block(p_ids, p[perm], None, IDS, t64, IDS) is None
    assert E.e2_dc_block(p_ids[1:], p[perm][1:], m[perm][1:], IDS, t64, IDS) is None
    assert E.e2_dc_block(p_ids, p[perm][:, :5], m[perm][:, :5], IDS, t64, IDS) is None


def test_e2_dc_block_equals_the_campaign_dc_metrics(tmp_path):
    b = _bundle()
    rng = np.random.default_rng(6)
    p, t, m = _block(rng)
    perm = rng.permutation(len(IDS))
    p_ids = [IDS[k] for k in perm]
    t64 = t.astype(np.float64)
    got = CB.call(b, "rev8k.evalblock:dc_metrics", p_ids, p[perm], m[perm], IDS, t64, IDS, workdir=tmp_path / "dc").value
    mine = E.e2_dc_block(p_ids, p[perm], m[perm], IDS, t64, IDS)
    assert set(got) == {"mean", "median", "observed_fraction", "per_record"} and {k: mine[k] for k in got} == got


def _runs_with_means(rng, families, protocols, seeds):
    runs = {}
    for prefix, key, method in families:
        for sd in seeds:
            for proto in protocols:
                rid = f"{prefix}__{key}__ell009__{method}__{proto}__s{sd}"
                runs[rid] = {"protocol": proto, "method": method, "seed": sd,
                             "blocks": {f"{v}__rep0": {"mean": {mm: float(0.1 + (0.0 if v == proto else 0.2) + 0.05 * rng.random())
                                                                for mm in ("raw", "obs", "hid", "hid_rel")}}
                                        for v in ("U256", "C256", "L256", "U1024")}}
    return runs


def test_e2_dc_table_equals_the_direct_formula_and_skips_incomplete_families():
    rng = np.random.default_rng(7)
    spec = E.E2_TASKS["E2dc__v2__poisson__ell009"]
    runs = _runs_with_means(rng, [("P4", "poisson", "voronoi_cnn"), ("V4C", "poisson", "fno")], ("U256", "C256", "L256", "MXR3_K256"),
                            (1101, 1102))
    runs.update(_runs_with_means(rng, [("P5", "poisson", "cno_classic")], ("U256", "C256", "MXR3_K256"), (1101,)))   # no L256 specialist
    out = E.e2_dc_table(runs, **spec)
    assert set(out) == {f"{f}__s{s}" for f in ("P4__poisson__voronoi_cnn", "V4C__poisson__fno") for s in (1101, 1102)}
    lay = spec["specialists"]
    for key, r in out.items():
        fam, sd = key.rsplit("__s", 1)
        cell = {rec["protocol"]: rec for rid, rec in runs.items() if E.e2_family(rid, rec["method"], "v2") == fam and rec["seed"] == int(sd)}
        for mm in E.E2_METRICS:
            d = [cell[p]["blocks"][f"{p}__rep0"]["mean"][mm] for p in lay]
            c = [cell[p]["blocks"][f"{q}__rep0"]["mean"][mm] for p in lay for q in lay if q != p]
            assert r[mm]["D"] == float(np.mean(d)) and r[mm]["C"] == float(np.mean(c))
            assert r[mm]["C_over_D"] == float(np.mean(c) / np.mean(d)) and r[mm]["C_minus_D"] == float(np.mean(c) - np.mean(d))
            assert r[mm]["mixture_MXR3_K256"] == float(np.mean([cell["MXR3_K256"]["blocks"][f"{q}__rep0"]["mean"][mm] for q in lay]))
    labels = E.e2_labels(runs, "v2")
    assert labels["P4__poisson__voronoi_cnn__s1101"]["cohort"] == "oct_v2" and labels["V4C__poisson__fno__s1102"]["cohort"] == "oct_v4"
    assert E.e2_family("H2__darcy__fno__old_darcy__CL__hidden__clean__s1101__zero_mask_geometry", "fno", "old") == "old__darcy__fno"


def test_e2_transfer_three_metrics_share_one_resample_matrix_and_equal_direct_formulas():
    rng = np.random.default_rng(9)
    lay = ("U256", "C256", "L256")
    errors = {mm: {(p, q): {i: float(0.1 + (0.05 if p != q else 0.0) + 0.01 * rng.random() + (0.02 if mm == "hid_rel" else 0.0)) for i in IDS}
                   for p in lay for q in lay} for mm in E.E2_METRICS}
    res = ParentResamples(IDS, REG, boot=300, seed=0)
    out = E.e2_transfer(errors, lay, res)
    for mm in E.E2_METRICS:
        vec = {c: res.vector(v) for c, v in errors[mm].items()}
        diag = [vec[(p, p)] for p in lay]
        off = [vec[(p, q)] for p in lay for q in lay if q != p]
        D, C = np.mean([np.nanmean(v) for v in diag]), np.mean([np.nanmean(v) for v in off])
        bD = np.mean([np.nanmean(v[res.R], axis=1) for v in diag], axis=0)
        bC = np.mean([np.nanmean(v[res.R], axis=1) for v in off], axis=0)
        assert out[mm]["D"] == float(D) and out[mm]["C"] == float(C)
        assert out[mm]["C_over_D"] == float(C / D) and out[mm]["C_minus_D"] == float(C - D)
        assert out[mm]["C_over_D_ci95"] == [float(x) for x in np.quantile(bC / bD, [0.025, 0.975])]
        assert out[mm]["C_minus_D_ci95"] == [float(x) for x in np.quantile(bC - bD, [0.025, 0.975])]
    assert out["population"]["n"] == len(IDS) and out["population"]["B"] == 300
    assert out["population"]["regimes"] == {"high": 4, "low": 4, "medium": 4}
    del errors["hid"][("C256", "U256")]
    with pytest.raises(ValueError):
        E.e2_transfer(errors, lay, res)


def test_e2_reuses_the_e03_scorer_reports_and_refuses_mixed_cohorts():
    from pdeobs.bench.evaluate import score
    from pdeobs.bench.inputs import Prediction, Targets
    rng = np.random.default_rng(10)
    lay = ("U256", "C256")
    t = rng.standard_normal((12, 6, 6)).astype(np.float32)
    tg = Targets(values=t, ids=IDS, task="recovery")

    def report(cohort, k):
        p = (t + 0.1 * (k + 1) * rng.standard_normal(t.shape)).astype(np.float32)
        m = rng.random(t.shape) < 0.3
        pred = Prediction(values=p, ids=IDS, available=m, task="recovery",
                          predictor={"name": "synthetic", "method_status": "qualified", "cohort": cohort}, provenance={"reference_used": False})
        return score(pred, tg, scorer="rev8k_stationary_1", masks=m), p, m

    reps, raw = {}, {}
    for k, cell in enumerate([(a, b) for a in lay for b in lay]):
        reps[cell], p, m = report("oct_v4", k)
        raw[cell] = dc_split(p, t, m)
    errors, lab = E.e2_errors_from_reports(reps)
    assert lab["cohort"] == "oct_v4"
    for cell, d in raw.items():
        np.testing.assert_allclose([errors["hid"][cell][i] for i in IDS], d["hid"], rtol=1e-14)
        np.testing.assert_allclose([errors["raw"][cell][i] for i in IDS], d["raw"], rtol=1e-14)
        assert [errors["hid_rel"][cell][i] for i in IDS] == [float(x) for x in d["hid_rel"]]
    out = E.e2_transfer(errors, lay, ParentResamples(IDS, REG, boot=100, seed=0))
    assert out["hid"]["C_over_D"] > 0
    reps[("C256", "U256")] = report("oct_v2", 9)[0]
    with pytest.raises(PoolingError):
        E.e2_errors_from_reports(reps)


def test_e2_published_dc_tables_recompute_exactly():
    pub = _published("e2")
    assert set(pub["blocks"]) == set(E.E2_TASKS)
    for task, spec in E.E2_TASKS.items():
        blk = pub["blocks"][task]
        assert (blk["scope"], blk["suite"], blk["definition"]) == (spec["scope"], spec["suite"], E.E2_DEFINITION)
        assert E.e2_dc_table(blk["runs"], **spec) == blk["D_C"], task
        for rid, rec in blk["runs"].items():
            for lab, b in rec["blocks"].items():
                assert b["stored_check"] == b["mean"]["raw"], (task, rid, lab)       # strict score = the dc raw arithmetic
        assert all(not str(v["cohort"]).startswith("MIXED") for v in E.e2_labels(blk["runs"], spec["scope"]).values())
    rep = E.run({"analysis": "e2_dc_transfer", "mode": "published", "published": str(FINAL / E.PUBLISHED["e2"])})
    assert all(c["identical"] and c["leaves"] > 0 for c in rep["comparison"].values())


def _write_score(path: Path, ids, p, t64):
    sc = strict_score(list(ids), p, list(ids), t64, list(ids))
    path.write_text(json.dumps(dict(sc, per_record=[[i, e, "low"] for i, e in sc["per_record"]])), encoding="utf-8")
    return sc


def test_e2_per_record_mode_reads_the_stored_layout_and_adds_e06_intervals(tmp_path):
    rng = np.random.default_rng(13)
    lay = ("U256", "C256", "L256")
    task = "E2dc__synthetic"
    spec = {"scope": "v2", "suite": "v2eval7", "blocks": tuple(f"{v}__rep0" for v in lay), "specialists": lay}
    root = tmp_path / "oct"
    t = rng.standard_normal((12, 5, 5)).astype(np.float32)
    t64 = t.astype(np.float64)
    per, runs, want = {}, [], {}
    for proto in lay + ("MXR3_K256",):
        rid = f"P4__poisson__ell009__voronoi_cnn__{proto}__s1101"
        runs.append([rid, None])
        rd = root / "runs" / rid
        (rd / "eval" / "v2eval7").mkdir(parents=True)
        (rd / "identity.json").write_text(json.dumps({"task": {"protocol": proto, "method": "voronoi_cnn", "seed": 1101}}), encoding="utf-8")
        for v in lay:
            p = (t + rng.standard_normal(t.shape) * (0.1 if v == proto else 0.3)).astype(np.float32)
            m = rng.random(t.shape) < 0.2
            dc = E.e2_dc_block(IDS, p, m, IDS, t64, IDS)
            sc = _write_score(rd / "eval" / "v2eval7" / f"{v}__rep0.score.json", IDS, p, t64)
            per.setdefault(rid, {})[f"{v}__rep0"] = dc["per_record"]
            want[(rid, f"{v}__rep0")] = E.e2_block(len(IDS), sc["mean"], dc)
    (root / "runs" / task).mkdir(parents=True)
    (root / "runs" / task / "e2_per_record.json").write_text(json.dumps(per), encoding="utf-8")
    (root / "queue" / "tasks").mkdir(parents=True)
    (root / "queue" / "tasks" / f"{task}.json").write_text(json.dumps({"id": task, "runs": runs}), encoding="utf-8")
    out = E.run({"analysis": "e2_dc_transfer", "mode": "per_record", "root": str(root), "tasks": [task], "specs": {task: spec},
                 "published": False, "intervals": {"boot": 50, "seed": 0}})
    blk = out["blocks"][task]
    for (rid, lab), w in want.items():
        got = blk["runs"][rid]["blocks"][lab]
        assert {k: got[k] for k in ("n", "stored_check", "mean", "median")} == {k: w[k] for k in ("n", "stored_check", "mean", "median")}
        assert got["observed_fraction"] is None and "stored_score_mean" not in got     # needs the masks: not recomputed
    expected_runs = {rid: {"protocol": rid.split("__")[4], "method": "voronoi_cnn", "seed": 1101,
                           "blocks": {lab: w for (r2, lab), w in want.items() if r2 == rid}} for rid, _ in runs}
    assert blk["D_C"] == E.e2_dc_table(expected_runs, **spec)
    iv = out["intervals"][task]["P4__poisson__voronoi_cnn__s1101"]
    assert iv["population"]["n"] == len(IDS) and iv["population"]["B"] == 50 and set(E.E2_METRICS) <= set(iv)
    for mm in E.E2_METRICS:
        assert iv[mm]["D"] == pytest.approx(blk["D_C"]["P4__poisson__voronoi_cnn__s1101"][mm]["D"], rel=1e-13)
    with pytest.raises(ValueError):                                          # E2 had no bootstrap: B and seed are required
        E.run({"analysis": "e2_dc_transfer", "mode": "per_record", "root": str(root), "tasks": [task], "specs": {task: spec},
               "published": False, "intervals": {"boot": 50}})


def test_e2_blocks_mode_rescores_a_stored_prediction_block(tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    rng = np.random.default_rng(17)
    lay = ("U256", "C256")
    task = "E2dc__synthetic_blocks"
    spec = {"scope": "rpb", "suite": "v2eval7", "blocks": tuple(f"{v}__rep0" for v in lay), "specialists": lay}
    root = tmp_path / "oct"
    t = rng.standard_normal((12, 5, 5, 1)).astype(np.float32)                 # bench Targets layout (N, H, W, 1)
    t64 = t.astype(np.float64)
    monkeypatch.setattr(E, "_e2_targets", lambda ptask, v2_root, repo_root, cache: (list(IDS), t64))
    runs, direct = [], {}
    for proto in lay:
        rid = f"RPB__poisson__rpb__fno__{proto}__s1101"
        runs.append([rid, None])
        rd = root / "runs" / rid
        (rd / "eval" / "v2eval7").mkdir(parents=True)
        ident = {"task": {"protocol": proto, "method": "fno", "seed": 1101, "dataset_id": "v2_poisson_rpb_ref128", "grid": 64}}
        (rd / "identity.json").write_text(json.dumps(ident), encoding="utf-8")
        for v in lay:
            p = (np.transpose(t, (0, 3, 1, 2)) + 0.1 * rng.standard_normal((12, 1, 5, 5))).astype(np.float32)   # stored (N, 1, H, W)
            m = rng.random(p.shape) < 0.25
            perm = rng.permutation(len(IDS))
            with h5py.File(rd / "eval" / "v2eval7" / f"{v}__rep0.h5", "w") as f:              # the rev8k write_block layout
                f.create_dataset("ids", data=np.array([IDS[k].encode("utf-8") for k in perm]))
                f.create_dataset("prediction", data=p[perm], compression="gzip", compression_opts=1)
                f.create_dataset("mask", data=np.packbits(m[perm], axis=-1))
                f.attrs["mask_shape"] = json.dumps(list(m.shape))
                f.attrs["contract"] = json.dumps({"eval_id": f"{rid}__{v}"}, sort_keys=True)
            ids_r, p_r, m_r, contract = E.read_block_h5(rd / "eval" / "v2eval7" / f"{v}__rep0.h5")
            assert ids_r == [IDS[k] for k in perm] and np.array_equal(p_r, p[perm]) and np.array_equal(m_r, m[perm]) and contract["eval_id"]
            ref = dc_split(p, t64, m)
            stored = strict_score(list(IDS), p, list(IDS), t64.reshape(12, 1, 5, 5), list(IDS))["mean"]
            direct[(rid, f"{v}__rep0")] = (ref, stored, float(m.mean()))
    block, per = E.e2_from_blocks(root, task, v2_root=tmp_path, spec=spec, task_file=None,
                                  published_task={"runs": {rid: {} for rid, _ in runs}})
    assert block["missing"] == []
    for (rid, lab), (ref, stored, frac) in direct.items():
        b = block["runs"][rid]["blocks"][lab]
        assert b["n"] == len(IDS) and b["stored_check"] == stored == b["mean"]["raw"] and b["observed_fraction"] == frac
        assert b["mean"] == {k: float(ref[k].mean()) for k in ("raw", "obs", "hid", "hid_rel")}
        assert per[rid][lab]["hid"] == [float(x) for x in ref["hid"]]
    assert set(block["D_C"]) == {"RPB__poisson__fno__s1101"}


def test_e2_per_record_files_recompute_the_published_rpb_block():
    root = _env_dir("PDEOBS_BENCH_OCT_ROOT")
    task = "E2dc__rpb__test"
    if not (root / "runs" / task / "e2_per_record.json").is_file():
        pytest.skip(f"{root}/runs/{task}/e2_per_record.json not present")
    pub = _published("e2")["blocks"][task]
    block, _per = E.e2_from_per_record(root, task, published_task=pub)
    cmp = E.compare_tree(E.e2_final(block), E.e2_final(pub))
    assert cmp["n_missing"] == 0 and cmp["n_mismatched"] == 0, (cmp["missing"], cmp["mismatched"])
    assert cmp["exact"] == cmp["leaves"], cmp["worst"]                       # n, stored_check, means, medians, D_C: bit for bit
    assert cmp["n_not_recomputed"] == sum(len(r["blocks"]) for r in pub["runs"].values())   # observed_fraction (needs the masks)


# ---------------------------------------------------------------------------------------------------------------- E5 (F10)
def _ns_problem(seed=21, n=8, N=40):
    rng = np.random.default_rng(seed)
    X = (rng.standard_normal((N, 6)) @ rng.standard_normal((6, n * n)) + 0.05 * rng.standard_normal((N, n * n))).astype(np.float32)
    return rng, X


def test_e5_fit_and_reconstruction_equal_the_direct_conditional_mean():
    torch = pytest.importorskip("torch")
    rng, X = _ns_problem()
    r = 10
    fit = E.e5_fit(X[:30], r)
    U, lam, mu = (fit[k].numpy() for k in ("U", "lam", "mu"))
    Xc = X[:30].astype(np.float64) - X[:30].astype(np.float64).mean(0)
    _, sv, vt = np.linalg.svd(Xc, full_matrices=False)
    np.testing.assert_allclose(lam, sv[:r] ** 2 / 29, rtol=1e-9)
    np.testing.assert_allclose(U.T @ U, np.eye(r), atol=1e-9)
    np.testing.assert_allclose(U @ U.T, vt[:r].T @ vt[:r], atol=1e-8)
    assert fit["train_records"] == 30 and fit["rank"] == r and isinstance(fit["U"], torch.Tensor)
    t = X[33].astype(np.float64)
    m = np.zeros(64, dtype=bool)
    m[rng.choice(64, 8, replace=False)] = True                                # K = 8 < r: S C S^T is invertible
    regs = (1e-6, 1e-3, 1.0)
    SU = U[m]
    G = (SU * lam) @ SU.T
    for reg, u in zip(regs, E.e5_reconstruct(fit, X[33], m, regs)):
        w = np.linalg.solve(G + reg * np.trace(G) / 8 * np.eye(8), t[m] - mu[m])
        np.testing.assert_allclose(u, mu + U @ (lam * (SU.T @ w)), rtol=1e-8, atol=1e-10)


def test_e5_selection_u0_tables_override_and_hidden_slot():
    pytest.importorskip("torch")
    rng, X = _ns_problem(seed=22)
    fit = E.e5_fit(X[:30], 12)
    val, test = X[30:35], X[35:40]
    vmasks = {v: [rng.random(64) < 0.25 for _ in range(5)] for v in ("A", "B")}
    regs = (1e-6, 1e-2, 1.0)
    sel = E.e5_select_reg(fit, val, vmasks, regs=regs, views=("A", "B"))
    sc = np.zeros(3)
    for v in ("A", "B"):
        for j, mm in enumerate(vmasks[v]):
            tt = val[j].astype(np.float64)
            for k, u in enumerate(E.e5_reconstruct(fit, val[j], mm, regs)):
                sc[k] += np.linalg.norm(u - tt) / np.linalg.norm(tt)
    assert sel["reg"] == regs[int(np.argmin(sc))] and list(sel["scores"]) == ["1e-06", "0.01", "1.0"]
    np.testing.assert_allclose(list(sel["scores"].values()), sc / 10, rtol=1e-12)
    with pytest.raises(PopulationError):                                      # the reg is chosen on validation only
        E.e5_select_reg(fit, val, vmasks, regs=regs, views=("A",), population="test")
    ids = [f"rev8k-v2/ns/low/{k:05d}/ell0025" for k in range(5)]
    res = E.e5_u0(fit, test, ids, vmasks, sel["reg"], views=("A", "B"))
    for v in ("A", "B"):
        cov, near = res["tables"][(v, "cov")], res["tables"][(v, "nearest")]
        assert set(cov) == set(ids) and cov[ids[0]].shape == (8, 8) and cov[ids[0]].dtype == np.float32
        for j, i in enumerate(ids):
            m2 = vmasks[v][j].reshape(8, 8)
            assert np.array_equal(near[i], nearest_fill(test[j].reshape(8, 8), m2, True))     # observed values only, periodic
            np.testing.assert_allclose(cov[i].reshape(-1), E.e5_reconstruct(fit, test[j], vmasks[v][j], [sel["reg"]])[0].astype(np.float32))
        errs = list(res["per_record"][v]["cov"].values())
        assert res["u0"][v]["cov"] == {"mean": float(np.mean(errs)), "median": float(np.median(errs))}
    item = {"observations": np.zeros((1, 8, 8, 2), np.float32), "metadata": {"sample_id": ids[1], "resolution": [8, 8]},
            "geometry": np.ones((8, 8, 1), np.float32)}
    obs = E.e5_override(item, res["tables"][("A", "cov")])
    assert obs.shape == (1, 8, 8, 2) and obs.dtype == np.float32 and not obs[..., 1].any()
    assert np.array_equal(obs[0, ..., 0], res["tables"][("A", "cov")][ids[1]]) and not item["observations"].any()
    g = E.e5_hidden_parameter_channel(item)
    assert g.shape == (8, 8, 2) and not g[..., 1].any() and np.array_equal(g[..., :1], item["geometry"])

    class _DS:
        metadata = [{"sample_id": i} for i in ids]

        def __len__(self):
            return len(ids)

        def __getitem__(self, k):
            return {"observations": np.zeros((1, 8, 8, 1), np.float32), "metadata": {"sample_id": ids[k], "resolution": [8, 8]},
                    "geometry": np.ones((8, 8, 1), np.float32)}

    wrapped = E.E5Inputs(_DS(), res["tables"][("B", "nearest")])
    assert len(wrapped) == 5 and wrapped[2]["geometry"].shape == (8, 8, 2)
    assert np.array_equal(wrapped[2]["observations"][0, ..., 0], res["tables"][("B", "nearest")][ids[2]])


def test_e5_reconstruction_equals_the_campaign_closure(tmp_path):
    torch = pytest.importorskip("torch")
    b = _bundle()
    rng, X = _ns_problem(seed=23)
    fit = E.e5_fit(X[:30], 10)
    z_field = X[34].astype(np.float64)
    m = rng.random(64) < 0.2
    regs = [1e-10, 1e-3, 1.0]
    U, lam, mu = (fit[k].numpy() for k in ("U", "lam", "mu"))
    # rev8k/e5compose.py:77-85 is a closure inside main(); its compiled code object is called with cells for U, lam, mu, torch
    expr = ("(lambda types, torch, mod: (lambda code: [u.numpy() for u in types.FunctionType(code, {'__builtins__': __builtins__}, "
            "'cov_recon', None, tuple(types.CellType({'U': torch.from_numpy(U), 'lam': torch.from_numpy(lam), 'mu': torch.from_numpy(mu), "
            "'torch': torch}[name]) for name in code.co_freevars))(torch.from_numpy(z), torch.from_numpy(m), list(regs))])"
            "(next(c for c in mod.main.__code__.co_consts if getattr(c, 'co_name', '') == 'cov_recon')))"
            "(__import__('types'), __import__('torch'), __import__('importlib').import_module('rev8k.e5compose'))")
    zt = torch.from_numpy(z_field)
    mt = torch.from_numpy(m)
    got = CB.call(b, "builtins:eval", expr, {"U": U, "lam": lam, "mu": mu, "z": z_field[m], "m": m, "regs": regs},
                  workdir=tmp_path / "closure").value
    mine = [u.numpy() for u in E.e5_cov_recon({"U": torch.from_numpy(U), "lam": torch.from_numpy(lam), "mu": torch.from_numpy(mu)},
                                               zt[mt], mt, regs)]
    assert len(got) == len(mine) == 3 and all(np.array_equal(x, y) for x, y in zip(got, mine))


def test_e5_forecast_summary_equals_the_strict_scorer_and_the_export_reader(tmp_path):
    rng = np.random.default_rng(3)
    ids = [f"rev8k-v2/ns/{g}/{k:05d}/ell0025" for g in ("low", "high") for k in range(3)]
    t = rng.standard_normal((6, 3, 1, 4, 4))
    p = (t + 0.1 * rng.standard_normal(t.shape)).astype(np.float32)
    sc = E.e5_score_block(ids, p, ids, t, ids)
    summ = E.e5_summary(sc)
    assert summ["valid"] and len(summ["mean_per_horizon"]) == 3
    assert E.e5_summary_from_errors([e for _, e in sc["per_record"]]) == {k: summ[k] for k in ("mean", "median", "p90")}
    path = tmp_path / "e5compose.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
        fh.write("run_id,view,sample_id,error,regime,obs,hid,hid_rel\n")
        for i, e in sc["per_record"]:
            fh.write(f"E5compose__ns__ell0025__s1101,U256__cov,{i},{e!r},low,,,\n")
        fh.write("V4E__other__s1101,U256__cov,x,0.5,low,,,\n")
    per = E.read_e5_per_record(path)
    assert list(per) == [(1101, "U256__cov")] and [i for i, _ in per[(1101, "U256__cov")]] == ids
    fc = E.e5_forecast_from_stored(per, {1101: {"U256__cov": sc}})
    assert fc == {"1101": {"U256__cov": summ}}
    assert E.e5_forecast_from_stored(per)["1101"]["U256__cov"]["mean_per_horizon"] is None       # not stored per record
    with gzip.open(path, "at", encoding="utf-8", newline="") as fh:
        fh.write(f"E5compose__ns__ell0025__s1101,U256__cov,{ids[0]},0.1,low,,,\n")
    with pytest.raises(ValueError):
        E.read_e5_per_record(path)


def test_e5_block_scorer_equals_the_campaign_strict_score(tmp_path):
    b = _bundle()
    rng = np.random.default_rng(8)
    ids = [f"rev8k-v2/ns/{g}/{k:05d}/ell0025" for g in ("low", "high") for k in range(3)]
    t = rng.standard_normal((6, 3, 1, 4, 4))
    p = (t + 0.1 * rng.standard_normal(t.shape)).astype(np.float32)
    got = CB.call(b, "rev8k.evalblock:strict_score", ids, p, ids, t, ids, workdir=tmp_path / "strict").value
    assert got == E.e5_score_block(ids, p, ids, t, ids) and len(got["mean_per_horizon"]) == 3


def test_e5_diagnostics_are_never_ranked():
    e5 = {"forecast": {"1101": {"true_full": {"mean": 0.01}, "U256__cov": {"mean": 0.5}, "U256__nearest": {"mean": 0.6},
                                "C256__cov": {"mean": None}}}}
    entries = E.e5_rank_entries(e5)
    assert set(entries) == {"diag:true_u0_fullstate@true_full@s1101", "diag:e5_compose_cov@U256__cov@s1101",
                            "diag:e5_compose_nearest@U256__nearest@s1101"}
    assert all(lab["method_status"] == "privileged_diagnostic" for _, lab in entries.values())
    with pytest.raises(PoolingError):
        rank(entries)
    for k, v in entries.items():
        with pytest.raises(PoolingError):
            rank({k: v})
        with pytest.raises(PoolingError):                                     # the method status refuses it under any key
            rank({"method:relabelled": v})


def test_run_e5_reads_the_stored_result_labels_it_and_refuses_ranking():
    pub = _published("e5")
    out = E.run({"analysis": "e5_compose", "published": str(FINAL / E.PUBLISHED["e5"])})
    assert out["sources"] == {"u0": "published (not recomputed)", "selection": "published (not recomputed)",
                              "forecast": "stored (not recomputed)"}
    assert out["comparison"]["identical"] and out["final"]["selection"]["reg"] == pub["selection"]["reg"] == 0.001
    assert out["labels"]["method_status"] == "privileged_diagnostic" and out["labels"]["ranked"] is False
    assert len(out["rank_entries"]) == 27
    with pytest.raises(PoolingError):
        rank({k: tuple(v) for k, v in out["rank_entries"].items()})


def test_e5_forecast_blocks_recompute_from_the_per_record_export():
    res = _env_dir("PDEOBS_BENCH_OCT_RESULTS")
    files = sorted(res.rglob("e5compose.csv.gz"))
    if not files:
        pytest.skip(f"no e5compose.csv.gz under {res}")
    pub = _published("e5")
    for f in files:
        per = E.read_e5_per_record(f)
        fc = E.e5_forecast_from_stored(per)
        for sd, blocks in pub["forecast"].items():
            for lab, want in blocks.items():
                assert len(per[(int(sd), lab)]) == 1800, (f, sd, lab)
                assert {k: fc[sd][lab][k] for k in ("mean", "median", "p90")} == {k: want[k] for k in ("mean", "median", "p90")}, (f, sd, lab)
    if os.environ.get("PDEOBS_BENCH_E5_ROOT"):
        scores = E.read_e5_scores(_env_dir("PDEOBS_BENCH_E5_ROOT"))
        for sd, blocks in pub["forecast"].items():
            for lab, want in blocks.items():
                assert scores[int(sd)][lab]["mean_per_horizon"] == want["mean_per_horizon"] and scores[int(sd)][lab]["valid"] is True


# ---------------------------------------------------------------------------------------------------------------- shared
def test_compare_tree_reports_inexact_missing_and_not_recomputed_leaves():
    want = {"a": {"x": 1.0, "y": [1.0, 2.0], "z": 3.0}, "b": True, "c": 0.5}
    got = {"a": {"x": 1.0, "y": [1.0, 2.0 + 1e-12]}, "b": True, "c": None}
    cmp = E.compare_tree(got, want)
    assert cmp["leaves"] == 3 and cmp["exact"] == 2 and cmp["n_missing"] == 1 and cmp["missing"] == ["/a/z"]
    assert cmp["n_not_recomputed"] == 1 and not cmp["identical"] and cmp["max_rel"] == pytest.approx(5e-13, rel=1e-3)
    assert E.compare_tree(want, want)["identical"]
    with pytest.raises(KeyError):
        E.run({"analysis": "analysis:e9_unknown"})
