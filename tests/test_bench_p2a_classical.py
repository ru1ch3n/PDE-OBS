"""pdeobs.bench.classical: ports of the October classical references and their selection rules (synthetic; no data).

Campaign fixture (bitwise): with PDEOBS_CAMPAIGN_CODE (the October campaign code dir holding supp/ and rev8k/; optional
PDEOBS_CAMPAIGN_STACK for the pdeobs that supp.data imports) the campaign functions pod_eig / latent / affine_from_latent /
cov_coeffs / ridge_multi / multi_solve / cov_multi / gappy_multi / noise_vec run in a separate process on the same arrays.
Data test: with PDEOBS_BENCH_V2_ROOT the records() reader is checked on the V2 store."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from pdeobs import bench as B
from pdeobs.bench import classical as CL
from pdeobs.revision import classical as C
from pdeobs.revision import v2masks as VM

V2 = os.environ.get("PDEOBS_BENCH_V2_ROOT")
CODE = os.environ.get("PDEOBS_CAMPAIGN_CODE")


def _fields(n, side, seed, dynamic=False):
    """Smooth random fields on a side x side grid (zero ring for the static Dirichlet families)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:side, 0:side] / (side - 1.0)
    out = []
    for _ in range(n):
        f = np.zeros((side, side))
        for k in range(1, 5):
            a, b = rng.standard_normal(2) / k
            f += a * np.sin(np.pi * k * x) * np.sin(np.pi * (k % 3 + 1) * y) + b * np.sin(np.pi * k * y) * np.sin(np.pi * x)
        if dynamic:
            frames = [f]
            for t in range(3):
                frames.append(0.9 * np.roll(frames[-1], 1, axis=1) + 0.05 * rng.standard_normal((side, side)) * 0.01)
            out.append(np.stack(frames))
        else:
            out.append(f)
    return np.stack(out).astype(np.float32)


def _records(fields, view, part, pde="poisson", side=32, dynamic=False, prefix="r"):
    ids = [f"rev8k-v2/{pde}/{('low', 'medium', 'high')[k % 3]}/{k:05d}/ell0025" for k in range(len(fields))]
    parents = [i.rsplit("/", 1)[0] for i in ids]
    masks = np.stack([VM.protocol_mask(view, pde, p, rep=0, n=side) for p in parents])
    return CL.ClassicalRecords.from_arrays(fields, masks, ids, regimes=[i.split("/")[2] for i in ids], dynamic=dynamic, part=part,
                                           view=view, pde=pde, parents=parents)


def test_pod_eig_gram_and_chunked_covariance_paths_span_the_svd_basis(monkeypatch):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((30, 64)).astype(np.float32) * np.linspace(3, 0.1, 64).astype(np.float32)
    mu, U, s = CL.pod_eig(X, 10)                                       # Gram path (N <= d)
    X64 = X.astype(np.float64)
    assert np.array_equal(mu, X.mean(0, dtype=np.float64))
    _, s_ref, vt = np.linalg.svd(X64 - X64.mean(0), full_matrices=False)
    assert np.allclose(s[:29], s_ref[:29], rtol=1e-9, atol=1e-9)        # the 30th mode is the null mode of centred data
    assert s[29] < 1e-4 * s[0]
    assert np.allclose(np.abs(np.sum(U * vt[:10].T, axis=0)), 1.0, atol=1e-8)
    monkeypatch.setattr(CL, "CHUNK", 7)                                 # several dsyrk chunks
    Y = rng.standard_normal((50, 3, 20)).astype(np.float32)
    mu2, U2, s2 = CL.pod_eig(np.concatenate([Y, Y[:, :1]], axis=1), 6, frames=slice(1, 4))   # covariance path: 150 rows > 20 cells
    rows = np.concatenate([Y, Y[:, :1]], axis=1)[:, 1:4].reshape(-1, 20).astype(np.float64)
    _, s2_ref, vt2 = np.linalg.svd(rows - rows.mean(0), full_matrices=False)
    assert np.allclose(mu2, rows.mean(0), atol=1e-12)
    assert np.allclose(s2[:20], s2_ref, rtol=1e-9, atol=1e-9)
    assert np.allclose(np.abs(np.sum(U2 * vt2[:6].T, axis=0)), 1.0, atol=1e-8)


def test_latent_affine_equals_the_revision_affine_dynamics():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((40, 4, 50))
    mu = X[:, 1:4].mean(axis=(0, 1))
    U = np.linalg.qr(rng.standard_normal((50, 8)))[0]
    for reg in C.REGS:
        W1, b1 = CL.affine_from_latent(CL.latent(X, mu, U), reg)
        W2, b2 = C.affine_dynamics(X, mu, U, reg)
        assert np.allclose(W1, W2, rtol=1e-10, atol=1e-12) and np.allclose(b1, b2, rtol=1e-10, atol=1e-12)


def test_covariance_solves_are_the_gaussian_conditional_mean():
    from pdeobs.revision.covariance import CovarianceReconstructor
    rng = np.random.default_rng(2)
    d, r = 80, 16                                                       # K = 10 < r: S C S^T has full rank
    U = np.linalg.qr(rng.standard_normal((d, r)))[0]
    lam = np.sort(rng.random(r))[::-1] + 0.05
    mu = rng.standard_normal(d)
    m = np.zeros(d, dtype=bool)
    m[rng.choice(d, 10, replace=False)] = True
    z = rng.standard_normal(m.sum())
    Cov = (U * lam) @ U.T
    G = Cov[np.ix_(m, m)]
    for reg in CL.COV_REGS:
        lr = reg * np.trace(G) / m.sum()
        dense = mu + Cov[:, m] @ np.linalg.solve(G + lr * np.eye(m.sum()), z - mu[m])
        kspace = mu + U @ CL.cov_coeffs(U[m], lam, z - mu[m], reg)
        multi = mu + U @ CL.cov_multi(U[m], lam, z - mu[m], [reg])[0]
        assert np.allclose(kspace, dense, rtol=1e-8, atol=1e-10) and np.allclose(multi, dense, rtol=1e-7, atol=1e-9)
        rec = CovarianceReconstructor(rank=r)
        rec.mu, rec.U, rec.lam = mu, U, lam
        assert np.allclose(rec.predict(z, m, reg=reg, solve="kspace"), kspace, rtol=0, atol=1e-12)    # the same K-space solve
        covp = CL.covp_factory(mu, U, lam, m)
        assert np.allclose(covp(z, reg), dense, rtol=1e-7, atol=1e-9)


def test_ridge_and_gappy_multi_are_the_ridge_estimator_on_both_sides():
    rng = np.random.default_rng(3)
    for K, r in ((30, 8), (6, 15)):                                     # primal (r <= K) and dual (r > K)
        A = rng.standard_normal((K, r))
        b = rng.standard_normal(K)
        for lam in (1e-3, 0.5):
            ref = np.linalg.solve(A.T @ A + lam * np.eye(r), A.T @ b)
            assert np.allclose(CL.ridge_multi(A, b, [lam])[0], ref, rtol=1e-8, atol=1e-10)
        mn = CL.ridge_multi(A, b, [0.0])[0]                             # reg 0: minimum-norm least squares
        assert np.allclose(mn, np.linalg.pinv(A) @ b, rtol=1e-7, atol=1e-9)
    U = np.linalg.qr(rng.standard_normal((60, 10)))[0]
    mu = rng.standard_normal(60)
    m = np.zeros(60, dtype=bool)
    m[::3] = True
    z = rng.standard_normal(m.sum())
    for reg in (1e-6, 1e-2):
        a = CL.gappy_multi(U[m], z - mu[m], [reg])[0]
        assert np.allclose(a, C.gappy_coeffs(U, mu, z, m, reg), rtol=1e-8, atol=1e-10)


def test_n2_noise_draw_and_tags():
    from pdeobs.bench import noise as N
    v = CL.noise_vec("poisson", "rid", "U256", 0.01, 2, 7)
    seed = N.h64("n2_test_noise", "poisson", "rid", "U256", 0.01, 2)
    assert np.array_equal(v, np.random.default_rng(seed).standard_normal((7, 1))[:, 0])
    assert not np.array_equal(v, CL.noise_vec("poisson", "rid", "U256", 0.01, 2, 7, tag=CL.N2_VAL_TAG))


def test_selection_rules_read_validation_only_and_pick_the_first_minimum():
    side = 32
    train = _records(_fields(48, side, 4), "U256", "train", side=side)
    dev = {v: _records(_fields(12, side, 5 + i), v, "validation", side=side) for i, v in enumerate(("U256", "C256"))}
    f = CL.fit(train, 64)
    g = CL.select_gappy(f, dev, ranks=(8, 16), regs=C.REGS, catch=(FloatingPointError, np.linalg.LinAlgError))
    assert g["scores"][f"{g['rank']}|{g['reg']}"] == min(g["scores"].values())
    first = next(k for k, s in g["scores"].items() if s == min(g["scores"].values()))
    assert first == f"{g['rank']}|{g['reg']}"
    c = CL.select_cov(f, dev, gappy_rank=g["rank"], gappy_reg=g["reg"], cov_rank=40)
    assert c["scores"][str(c["reg"])] == min(c["scores"].values())
    bad = {"U256": _records(_fields(4, side, 9), "U256", "test", side=side)}
    with pytest.raises(B.PopulationError):
        CL.select_gappy(f, bad, ranks=(8,), regs=(0.0,))
    with pytest.raises(ValueError):
        CL.fit(dev["U256"], 16)                                           # a basis is never fitted on validation records


def test_v4cls_runner_on_a_synthetic_slice_matches_its_own_kernels():
    side = 32
    train = _records(_fields(60, side, 10), "U256", "train", side=side)
    dev = {v: _records(_fields(9, side, 11), v, "validation", side=side) for v in ("U256", "C256", "L256") if v != "L256"}
    tests = {}

    def loader(v):
        if v not in tests:
            tests[v] = _records(_fields(6, side, 12), v, "test", side=side)
        return tests[v]
    out = CL.run_v4cls(train, dev, loader, grid=side)
    assert out["selection"]["views"] == ["U256", "C256"] and "L256" in out["selection"]["skipped_views"]["dev"]
    assert set(out["views"]) == {"U256", "C256", "G256"}                 # the views that exist on 32^2
    g, c = out["selection"]["gappy"], out["selection"]["cov"]
    assert g["rank"] in CL.V4_RANKS and c["reg"] in CL.COV_REGS
    R = tests["C256"]
    f = CL.fit(train, max(max(CL.V4_RANKS), CL.COV_RANK))
    j = 3
    p = f.mu + f.U[:, :CL.COV_RANK] @ CL.cov_coeffs(f.U[:, :CL.COV_RANK][R.M[j]], f.lam[:CL.COV_RANK], R.Z[j] - f.mu[R.M[j]], c["reg"])
    assert out["per_record_full"]["C256"]["cov_linear"]["raw"][j] == C.rel(p, R.X[j].astype(np.float64))
    assert out["per_record"]["C256"]["cov_linear"]["raw"][j] == round(out["per_record_full"]["C256"]["cov_linear"]["raw"][j], 7)
    assert out["views"]["U256"]["cov_linear"]["skill_mu"] is not None
    assert out["diagnostics"] is None and "coverage" not in out["per_record"]["C256"]
    outd = CL.run_v4cls(train, dev, loader, grid=side, diagnostics=True)
    assert outd["per_record_full"] == out["per_record_full"] and outd["selection"] == out["selection"]
    cov = outd["per_record"]["C256"]["coverage"]
    assert len(cov) == len(R.ids) and cov[j]["dist_max"] == round(CL.coverage(R.M[j], side, False)["dist_max"], 4)
    assert set(outd["diagnostics"]["C256"]) == {"coverage_mean", "masked_basis", "hidden_error_4x4"}
    ref = CL.fit_reference("cov_linear", train, dev, grid=side)
    assert ref.selection["cov"]["reg"] == c["reg"] and np.array_equal(ref.predict(R.Z[j], R.M[j]), p)
    p3 = CL.run_p3(train, {"U256": dev["U256"], "C256": dev["C256"], "L256": dev["U256"]}, loader, test_views=("U256", "C256"))
    assert p3["selection"]["rank"] in C.RANKS and set(p3["per_record"]["U256"]) == set(C.STATIC_METHODS)


def test_info_ext_estimators_match_the_dense_formulas():
    from pdeobs.revision.information import Layout
    rng = np.random.default_rng(13)
    d, r = 100, 15
    U = np.linalg.qr(rng.standard_normal((d, r)))[0]
    lam = np.sort(rng.random(r))[::-1] + 0.1
    mu = rng.standard_normal(d)
    idx = np.sort(rng.choice(d, 25, replace=False))
    z = rng.standard_normal(25)
    eps = rng.standard_normal(25)
    L = Layout(U, lam, idx)
    out = CL.info_ext_predictions(L, mu, U, z, reg_cov=1e-4, sigma=0.05, eps_obs=eps)
    Cov = (U * lam) @ U.T
    G = Cov[np.ix_(idx, idx)]
    oct_ = mu + Cov[:, idx] @ np.linalg.solve(G + 1e-4 * np.trace(G) / 25 * np.eye(25), z - mu[idx])
    noisy = mu + Cov[:, idx] @ np.linalg.solve(G + 0.05 ** 2 * np.eye(25), z + 0.05 * eps - mu[idx])
    pinv = mu + Cov[:, idx] @ np.linalg.pinv(G, rcond=1e-12) @ (z - mu[idx])
    assert np.allclose(out["cov_oct"], oct_, rtol=1e-7, atol=1e-9)
    assert np.allclose(out["cov_fixed_noise"], noisy, rtol=1e-7, atol=1e-9)
    assert np.allclose(out["cov_pinv"], pinv, rtol=1e-6, atol=1e-8)
    assert CL.info_ext_score(np.full(d, np.nan), mu, np.ones(d, dtype=bool))[3] == "numerical_failure"
    X = rng.standard_normal((20, 30))
    assert abs(CL.info_ext_s_train(X) - X.std()) < 1e-12


def test_nested_training_subset_follows_nested_train():
    from pdeobs.revision.v2spec import nested_train
    from pdeobs.bench.data import RecordSet

    class Handle:
        def __init__(self, md):
            self.metadata = md
            self.indices = list(range(len(md)))
    md = [{"sample_id": f"rev8k-v2/poisson/{g}/{o:05d}/ell0025", "regime": g, "regime_sample_index": o}
          for g in ("high", "low", "medium") for o in range(3000)]
    md.sort(key=lambda m: m["sample_id"])
    rs = RecordSet(key="v2:poisson_ell0025_ref128", part="train", ids=[m["sample_id"] for m in md],
                   parent_ids=[m["sample_id"].rsplit("/", 1)[0] for m in md], regimes=[m["regime"] for m in md], grid=128, pde="poisson",
                   task="recovery", receipt={}, handle=Handle(md))
    sub = CL.nested_subset(rs, 1800)
    assert len(sub.ids) == 1800 and sub.receipt["n_train"] == 1800
    for g in ("low", "medium", "high"):
        keep = {m["regime_sample_index"] for m in sub.handle.metadata if m["regime"] == g}
        assert keep == set(nested_train("poisson", g, 600))
    assert CL.nested_subset(rs, 9000) is rs


@pytest.mark.skipif(not CODE or not os.path.isdir(os.path.join(CODE or "", "rev8k")),
                    reason="PDEOBS_CAMPAIGN_CODE (October campaign code with rev8k/ and supp/) not set: campaign fixture skipped")
def test_classical_kernels_equal_the_campaign_functions_bitwise(tmp_path):
    rng = np.random.default_rng(21)
    X = (rng.standard_normal((36, 4, 49)) * np.linspace(2, 0.2, 49)).astype(np.float32)
    Xs = X[:, 0].copy()
    m = np.zeros(49, dtype=bool)
    m[rng.choice(49, 15, replace=False)] = True
    b = rng.standard_normal(15)
    np.savez(tmp_path / "in.npz", X=X, Xs=Xs, m=m, b=b)
    prog = r"""
import sys, numpy as np
from rev8k.v2classical import pod_eig, latent, affine_from_latent
from rev8k.v4classical import cov_coeffs
from rev8k import nclassical as N
d = np.load(sys.argv[1]); X, Xs, m, b = d["X"], d["Xs"], d["m"], d["b"]
mu, U, s = pod_eig(Xs, 20); mud, Ud, sd = pod_eig(X, 10, frames=slice(1, 4))
W, bb = affine_from_latent(latent(X, mud, Ud), 1e-4)
lam = s ** 2 / (len(Xs) - 1)
out = dict(mu=mu, U=U, s=s, mud=mud, Ud=Ud, sd=sd, W=W, bb=bb, cc=cov_coeffs(U[m], lam[:U.shape[1]], b, 1e-3),
           cm=np.stack(N.cov_multi(U[m], lam[:U.shape[1]], b, N.REGS_COV)), gm=np.stack(N.gappy_multi(U[m][:, :8], b, N.REGS_GAPPY_NOISE)),
           ms=np.stack(N.multi_solve(U[m] @ U[m].T, b, N.REGS_COV)[0]), nv=N.noise_vec("poisson", "rid", "U256", 0.01, 1, 15))
np.savez(sys.argv[2], **out)
"""
    paths = [CODE, os.environ.get("PDEOBS_CAMPAIGN_STACK", ""), os.environ.get("PYTHONPATH", "")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in paths if p))
    res = subprocess.run([sys.executable, "-c", prog, str(tmp_path / "in.npz"), str(tmp_path / "out.npz")], capture_output=True, text=True,
                         env=env, timeout=600)
    assert res.returncode == 0, res.stderr[-2000:]
    o = np.load(tmp_path / "out.npz")
    mu, U, s = CL.pod_eig(Xs, 20)
    mud, Ud, sd = CL.pod_eig(X, 10, frames=slice(1, 4))
    W, bb = CL.affine_from_latent(CL.latent(X, mud, Ud), 1e-4)
    lam = s ** 2 / (len(Xs) - 1)
    mine = dict(mu=mu, U=U, s=s, mud=mud, Ud=Ud, sd=sd, W=W, bb=bb, cc=CL.cov_coeffs(U[m], lam[:U.shape[1]], b, 1e-3),
                cm=np.stack(CL.cov_multi(U[m], lam[:U.shape[1]], b, CL.N_REGS_COV)), gm=np.stack(CL.gappy_multi(U[m][:, :8], b, CL.N2_REGS_GAPPY)),
                ms=np.stack(CL.multi_solve(U[m] @ U[m].T, b, CL.N_REGS_COV)[0]), nv=CL.noise_vec("poisson", "rid", "U256", 0.01, 1, 15))
    for k, v in mine.items():
        assert np.array_equal(v, o[k]), k


@pytest.mark.skipif(not V2 or not os.path.isdir(V2 or ""), reason="PDEOBS_BENCH_V2_ROOT not set: no V2 store")
def test_records_reader_on_the_v2_store():
    ds = B.dataset("v2:poisson_ell009_ref128", root=V2, part="validation")
    R = CL.records(ds, "C256")
    assert R.X.dtype == np.float32 and R.X.shape == (900, 128 * 128) and R.ids == ds.ids
    for j in (0, 450, 899):
        ref = VM.protocol_mask("C256", "poisson", ds.parent_ids[j], rep=0, n=128).reshape(-1)
        assert np.array_equal(R.M[j], ref) and np.array_equal(R.Z[j], R.X[j][ref].astype(np.float64))
    ns = B.dataset("v2:ns_ell009_ref128", root=V2, part="validation")
    Rn = CL.records(ns, "U256")
    assert Rn.dynamic and Rn.X.shape == (900, 4, 128 * 128) and np.array_equal(Rn.Z[0], Rn.X[0][0][Rn.M[0]].astype(np.float64))
    assert json.dumps(R.receipt) and R.part == "validation"
