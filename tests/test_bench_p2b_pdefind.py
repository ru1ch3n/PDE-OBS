"""pdeobs.bench.forecast, part B: the PDE-FIND hybrid (libraries, regression, discovery, solvers, prior, policy,
encoders, closed-form refinement, population guards). Synthetic data only: analytic heat and the package's own Burgers
solver at low resolution, as the REV-PDEFIND regression tests of the follow-up code."""
from __future__ import annotations

import numpy as np
import pytest

from pdeobs import bench as B
from pdeobs.bench.forecast import data as DA
from pdeobs.bench.forecast import encoders as E
from pdeobs.bench.forecast import pdefind as PF
from pdeobs.bench.forecast import solvers2d as L2

REB_TERM_NAMES = ["1", "u_x", "u_y", "u_xx", "u_xy", "u_yy", "u", "u*u_x", "u*u_y", "u*u_xx", "u*u_xy", "u*u_yy", "uu", "uu*u_x", "uu*u_y",
                  "uu*u_xx", "uu*u_xy", "uu*u_yy"]


def grid(n):
    x = (np.arange(n) + 0.5) / n
    yy, xx = np.meshgrid(x, x, indexing="ij")
    return xx, yy


def heat_case(kap=0.02, n=64):
    dt = 0.25 / 14
    t = np.arange(15) * dt
    xx, yy = grid(n)
    rng = np.random.default_rng(11)
    modes = [(int(rng.integers(0, 5)), int(rng.integers(-4, 5)), float(rng.normal()), float(rng.uniform(0, 6.28))) for _ in range(14)]
    u = sum(c * np.sin(2 * np.pi * (kx * xx + ky * yy) + ph) * np.exp(-kap * (2 * np.pi) ** 2 * (kx ** 2 + ky ** 2) * t[:, None, None])
            for kx, ky, c, ph in modes)
    return u, dt


def _d(traj, dt, family="heat", test=()):
    n = len(traj)
    return {"family": family, "dim": 2, "traj": np.asarray(traj), "dt": dt, "test": np.asarray(test, dtype=int), "train": np.arange(n),
            "dev_train": np.arange(n), "dev_val": np.array([], dtype=int)}


def test_campaign_constants():
    assert PF.RECIPES == {"A": {"time": "central", "kmax": None, "lam": 1e-5, "d_tol": 0.1, "l0_rel": None},
                          "B": {"time": "central", "kmax": 32, "lam": 1e-5, "d_tol": 2e-3, "l0_rel": 5e-3},
                          "C": {"time": "cubic", "kmax": 32, "lam": 1e-5, "d_tol": 2e-3, "l0_rel": 5e-3},
                          "D": {"time": "cubic", "kmax": 16, "lam": 1e-5, "d_tol": 2e-3, "l0_rel": 5e-3}}
    assert PF.PRIOR_K == 3 and PF.P3_TEMPERATURE == 4.0
    assert E.RECIPES_2D == {"E1": {"rank": 128, "rollout": 0.0}, "E2": {"rank": 256, "rollout": 0.0}, "E3": {"rank": 128, "rollout": 1.0},
                            "E4": {"rank": 256, "rollout": 1.0}}
    assert E.RECIPES_1D == {"E1": {"rank": 32, "rollout": 0.0}, "E2": {"rank": 64, "rollout": 0.0}, "E3": {"rank": 32, "rollout": 1.0},
                            "E4": {"rank": 64, "rollout": 1.0}}
    assert set(E.KS_INFEASIBLE) == {"E3", "E4"} and L2.MAX_SUBSTEPS == 256 and L2.MAX_SUBSTEPS_REV == 64


def test_libraries_and_term_orders():
    assert [t[0] for t in L2.terms_for("heat", "rev_pdefind_v1")] == REB_TERM_NAMES
    assert len(L2.terms_for("reaction_diffusion")) == 24 and len(L2.terms_for("navier_stokes")) == 30
    with pytest.raises(ValueError):
        L2.terms_for("navier_stokes", "rev_pdefind_v1")
    xx, yy = grid(16)
    u = np.stack([np.sin(2 * np.pi * xx), np.cos(2 * np.pi * yy)])
    R24 = L2.library(u, "heat")
    R18 = L2.library(u, "heat", lib="rev_pdefind_v1")
    assert R24.shape == (512, 24) and R18.shape == (512, 18) and np.array_equal(R24[:, :18], R18)
    d, uh = L2.derivatives(u)
    assert np.allclose(R18[:, REB_TERM_NAMES.index("u*u_x")], (u * d["u_x"]).ravel()) and np.allclose(R18[:, 0], 1.0)
    names = [t[0] for t in L2.terms_for("navier_stokes")]
    Rns = L2.library(u, "navier_stokes")
    U, V = L2.biot_savart(uh, 16, 16)
    assert np.allclose(Rns[:, names.index("Ux*u_x")], (U * d["u_x"]).ravel())
    assert np.allclose(Rns[:, names.index("F:s(x+y)")], np.broadcast_to(L2.forcing_fields(16, 16)["F:s(x+y)"], u.shape).ravel())
    assert PF.term_names("kuramoto_sivashinsky", 1)[-1] == "uuu*u_xxxx"


def test_spectral_derivatives_are_exact_on_a_mode():
    xx, yy = grid(32)
    a = 2 * np.pi
    u = np.sin(a * (2 * xx + 3 * yy))
    d, _ = L2.derivatives(u)
    assert np.allclose(d["u_x"], 2 * a * np.cos(a * (2 * xx + 3 * yy)), atol=1e-9)
    assert np.allclose(d["u_yy"], -((3 * a) ** 2) * u, atol=1e-8)
    assert np.allclose(d["u_xy"], -(6 * a * a) * u, atol=1e-8)


def test_stridge_recovers_sparse_truth_and_keeps_scale():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 8)) * np.array([1, 10, 0.1, 1, 5, 1, 1, 1])
    truth = np.zeros(8)
    truth[[1, 4]] = [0.3, -2.0]
    y = X @ truth + 1e-4 * rng.normal(size=2000)
    w = PF.stridge(X, y, 1e-5, 10, 0.05)
    assert np.flatnonzero(w).tolist() == [1, 4]
    assert np.allclose(w[[1, 4]], truth[[1, 4]], atol=1e-3)
    assert np.flatnonzero(PF.train_stridge(X, y, 1e-5, 0.1)).tolist() == [1, 4]


@pytest.mark.parametrize("kap", [0.005, 0.02])
def test_discovery_on_analytic_heat(kap):
    u, dt = heat_case(kap)
    res = PF.discover(_d(u[None], dt), [0], PF.RECIPES["C"], lib="rev_pdefind_v1")
    assert set(res["support"]) == {"u_xx", "u_yy"}
    assert np.allclose(res["coefs"][0], kap, rtol=0.05)
    res24 = PF.discover(_d(u[None], dt), [0], PF.RECIPES["C"])
    assert {"u_xx", "u_yy"} <= set(res24["support"])


def test_time_derivative_cubic_is_exact_on_cubics_and_never_extrapolates():
    t = np.arange(4) * 0.1
    u = (t ** 3 - 2 * t ** 2 + t)[:, None, None] * np.ones((4, 2, 2))
    fr, ut = PF.time_derivative(u, 0.1, "cubic", "0-3", None, 2)
    assert fr.shape[0] == 4
    assert np.allclose(ut[:, 0, 0], 3 * t ** 2 - 4 * t + 1, atol=1e-10)
    fr, ut = PF.time_derivative(u, 0.1, "central", "1-3", None, 2)
    assert fr.shape[0] == 1
    fr, ut = PF.time_derivative(np.ones((15, 2, 2)), 0.1, "cubic", "all", None, 2)
    assert fr.shape[0] == 11 and np.allclose(ut, 0)
    fr, ut = PF.time_derivative(np.ones((4, 16)), 0.1, "cubic", "0-3", 4, 1)     # 1-D low-pass in its own dimension
    assert fr.shape == (4, 16) and np.allclose(ut, 0)


def test_linear_rollout_is_exact_for_heat_in_both_solvers():
    pytest.importorskip("torch")
    u, dt = heat_case()
    pred = L2.rollout_np(L2.Solver(64, 64, "heat"), u[:1], ["u_xx", "u_yy"], np.array([0.02, 0.02]), dt)
    assert np.linalg.norm(pred[0] - u[1:4]) / np.linalg.norm(u[1:4]) < 1e-10
    pred = L2.rollout_np_rev(L2.SolverRev(64, 64), u[:1], ["u_xx", "u_yy"], np.array([0.02, 0.02]), dt)
    assert np.linalg.norm(pred[0] - u[1:4]) / np.linalg.norm(u[1:4]) < 1e-10


def test_nonlinear_rollouts_against_the_generator_solver():
    pytest.importorskip("torch")
    from pdeobs.pdes.numerics import advance_burgers
    n = 48
    xx, yy = grid(n)
    st = 0.5 * np.sin(2 * np.pi * xx) + 0.5 * np.cos(2 * np.pi * yy)
    nu, dt = 0.04, 0.025
    frames = [st.copy()]
    for _ in range(3):
        st, _d2 = advance_burgers(st, nu, dt, 1.0 / n, 1.0 / n, "periodic", advection_scheme="spectral")
        frames.append(st.copy())
    u = np.stack(frames)
    sup, coef = ["u_xx", "u_yy", "u*u_x", "u*u_y"], np.array([nu, nu, -1.0, -1.0])
    rev = L2.rollout_np_rev(L2.SolverRev(n, n), u[:1], sup, coef, dt)
    assert np.linalg.norm(rev[0] - u[1:4]) / np.linalg.norm(u[1:4]) < 2e-3          # the REV-PDEFIND bound
    pf5 = L2.rollout_np(L2.Solver(n, n, "burgers"), u[:1], sup, coef, dt)
    assert np.linalg.norm(pf5[0] - u[1:4]) / np.linalg.norm(u[1:4]) < 5e-3


def test_prior_clusters_separate_three_levels_without_labels():
    rng = np.random.default_rng(4)
    levels = np.array([0.005, 0.02, 0.08])
    lab = rng.integers(0, 3, 600)
    c = np.stack([levels[lab] + 1e-4 * rng.normal(size=600), levels[lab] + 1e-4 * rng.normal(size=600)], axis=1)
    pr = PF.prior_clusters(c, 3)
    assert np.allclose(np.sort(pr["centres"][:, 0]), levels, atol=1e-3)
    assert abs(pr["weights"].sum() - 1) < 1e-12 and pr["within"] < pr["between_min"]
    p1 = PF.prior_of(c, 1)
    assert np.array_equal(p1["centres"], c.mean(0, keepdims=True)) and p1["weights"].tolist() == [1.0] and p1["within"] is None


def test_refine_uses_only_observed_values():
    rng = np.random.default_rng(1)
    U, _ = np.linalg.qr(rng.normal(size=(100, 8)))
    idx = np.sort(rng.choice(100, 30, replace=False))
    mu = rng.normal(size=100)
    u0 = rng.normal(size=100)
    c0 = rng.normal(size=8)
    a = E.refine(c0, U[idx], u0[idx] - mu[idx], 0.1, np.ones(8))
    mut = u0.copy()
    mut[np.setdiff1d(np.arange(100), idx)] = 1e6
    assert np.array_equal(a, E.refine(c0, U[idx], mut[idx] - mu[idx], 0.1, np.ones(8)))
    assert np.allclose(E.refine(c0, U[idx], u0[idx] - mu[idx], 0.1, np.full(8, 1e-12)), c0, atol=1e-6)
    ls = np.linalg.lstsq(U[idx], u0[idx] - mu[idx], rcond=None)[0]
    assert np.allclose(E.refine(c0, U[idx], u0[idx] - mu[idx], 1e-6, np.full(8, 1e6)), ls, atol=1e-5)


def test_numerical_failure_is_flagged_not_scored():
    p = np.zeros((3, 3, 4, 4)) + 1.0
    t = np.ones((3, 3, 4, 4)) * 2.0
    p[1, 0, 0, 0] = np.nan
    joint, hor, ok = PF.score(p, t)
    assert ok.tolist() == [True, False, True]
    assert np.isnan(joint[1]) and np.allclose(joint[[0, 2]], 0.5) and np.allclose(hor[[0, 2]], 0.5)


def test_obs_features_read_observed_values_only():
    rng = np.random.default_rng(2)
    u = rng.normal(size=(3, 8, 8))
    m = rng.random((3, 8, 8)) < 0.4
    m[:, 0, 0] = True
    u2 = u.copy()
    u2[~m] = 1e6
    assert np.array_equal(PF.obs_features(u, m), PF.obs_features(u2, m))


def test_policy_forecast_combines_rollouts_as_declared(monkeypatch):
    def fake_roll(d, solver, u0, support, coef, n_frames=3):
        return np.repeat(u0[:, None], 3, 1) * float(np.asarray(coef, dtype=np.float64).sum())
    monkeypatch.setattr(PF, "roll", fake_roll)
    u = np.random.default_rng(0).normal(size=(4, 5, 5))
    m = np.ones((4, 5, 5), dtype=bool)
    centres = np.array([[1.0, 0.0], [2.0, 1.0], [0.5, 0.5]])
    weights = np.array([0.2, 0.3, 0.5])
    base = np.repeat(u[:, None], 3, 1)
    p1 = PF.policy_forecast({"dim": 2}, None, u, ["a", "b"], centres, weights, {"chosen": "P1"}, m, u)
    assert np.allclose(p1, sum(w * base * c.sum() for w, c in zip(weights, centres)))
    p2 = PF.policy_forecast({"dim": 2}, None, u, ["a", "b"], centres, weights, {"chosen": "P2"}, m, u)
    assert np.allclose(p2, base * (centres * weights[:, None]).sum(0).sum())
    cl = {"mu": [0.0] * 5, "sd": [1.0] * 5, "W": np.zeros((6, 3)).tolist(), "temperature": 4.0}
    p3 = PF.policy_forecast({"dim": 2}, None, u, ["a", "b"], centres, weights, {"chosen": "P3", "classifier": cl}, m, u)
    assert np.allclose(p3, sum(base * c.sum() / 3.0 for c in centres))        # zero logits: equal cluster weights
    one = PF.policy_forecast({"dim": 1}, None, u, ["a", "b"], centres[:1], np.ones(1), {"chosen": "P1"}, m, u)
    assert np.allclose(one, base * 1.0)                                         # K = 1 (KS): the mean coefficient


def test_selection_and_fits_refuse_test_rows():
    u, dt = heat_case(n=16)
    d = _d(np.stack([u, u * 0.5]), dt, test=[1])
    with pytest.raises(B.PopulationError):
        PF.discover(d, [0, 1], PF.RECIPES["C"])
    with pytest.raises(B.PopulationError):
        PF.refit(d, [1], PF.RECIPES["C"], "0-3", [3, 5])
    assert PF.refit(d, [1], PF.RECIPES["C"], "0-3", [3, 5], privileged=True).shape == (1, 2)     # explicit diagnostic path
    with pytest.raises(B.PopulationError):
        DA.cov_init(d, [1], [0], "R50")
    with pytest.raises(ValueError):
        PF.lib_of("rev_pdefind_v2")


def test_encoders_zero_hidden_values_and_have_the_campaign_sizes():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(2)
    u = rng.normal(size=(2, 16, 16)).astype(np.float32)
    m = rng.random((2, 16, 16)) < 0.3
    mut = u.copy()
    mut[~m] = 99.0
    a = E.encoder_inputs_2d(u, m, (0.0, 1.0), "cpu")
    assert torch.equal(a, E.encoder_inputs_2d(mut, m, (0.0, 1.0), "cpu")) and a.shape == (2, 6, 16, 16)
    assert float(a[:, 1].sum()) == float(m.sum())
    u1 = rng.normal(size=(2, 128)).astype(np.float32)
    m1 = rng.random((2, 128)) < 0.5
    v1 = u1.copy()
    v1[~m1] = -7.0
    assert torch.equal(E.inputs_1d(u1, m1, (0.1, 2.0), "cpu"), E.inputs_1d(v1, m1, (0.1, 2.0), "cpu"))
    assert sum(p.numel() for p in E.Encoder2D(256).parameters()) == 337408
    assert sum(p.numel() for p in E.Encoder2D(128).parameters()) == 304512
    assert sum(p.numel() for p in E.Encoder1D(64).parameters()) == 160000
    assert E.Encoder1D(32)(torch.zeros(3, 4, 128)).shape == (3, 32) and E.Encoder2D(128)(torch.zeros(1, 6, 128, 128)).shape == (1, 128)


def test_refine_all_decode_and_the_target_free_estimate():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(3)
    U, _ = np.linalg.qr(rng.normal(size=(128, 6)))
    mu = rng.normal(size=128)
    lam = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.5])

    class Zero(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(x.shape[0], 6) + 0.1 * x[:, 0].mean(1, keepdim=True)

    net = {"model": Zero(), "mu": mu, "U": U, "lam": lam, "total": float(lam.sum()) + 0.5 * 128, "scale": (0.0, 1.0), "dim": 1, "tau2": np.ones(6)}
    u0 = rng.normal(size=(3, 128))
    m = rng.random((3, 128)) < 0.5
    c0 = E.encode(net, u0, m, "cpu")
    c1 = E.refine_all(net, c0, u0, m, net["tau2"])
    s2 = E.sigma2_of(net)
    for n in range(3):
        idx = np.flatnonzero(m[n])
        assert np.array_equal(c1[n], E.refine(c0[n], U[idx], u0[n][idx] - mu[idx], s2, net["tau2"]))
    full = E.decode(net, c1, (128,))
    assert full.shape == (3, 128)
    assert np.array_equal(E.estimate_u0(net, np.where(m, u0, 0.0), m, (128,), "cpu"), full)       # hidden values never matter
