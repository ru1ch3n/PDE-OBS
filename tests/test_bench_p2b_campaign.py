"""pdeobs.bench.forecast, part B, against the campaign code run in a SEPARATE process (golden fixtures; the bridge rule of
the API inventory 3.7: the campaign packages are imported read only from their bundles and never into this process).

Environment (each test skips cleanly when its bundle is not given):
  PDEOBS_PF5_CODE         directory holding pf5/ (the five-family bundle, e.g. <pf5 root>/code/pf5_c26b64208ead)
  PDEOBS_REB_CODE         directory holding reb/ (the follow-up bundle reb_d2f5b82a8252)
  PDEOBS_REX_CODE         directory holding rex/ (an expansion bundle with fc5.py; only the CNO1d / train_1d fixture)
  PDEOBS_CAMPAIGN_STACK   optional pdeobs source tree for the campaign process (default: this tree; the public modules the
                          campaign code imports are byte-identical between main 2416fd9 and this branch)
Criterion: bitwise (np.array_equal) for every fixture. Both processes run torch with one intra-op thread."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

PF5 = os.environ.get("PDEOBS_PF5_CODE")
REB = os.environ.get("PDEOBS_REB_CODE")
REX = os.environ.get("PDEOBS_REX_CODE")
needs_pf5 = pytest.mark.skipif(not (PF5 and REB and os.path.isdir(os.path.join(PF5, "pf5")) and os.path.isdir(os.path.join(REB, "reb"))),
                               reason="PDEOBS_PF5_CODE / PDEOBS_REB_CODE not set: campaign fixtures skipped")
needs_rex = pytest.mark.skipif(not (REX and os.path.isdir(os.path.join(REX, "rex"))), reason="PDEOBS_REX_CODE not set: rex fixture skipped")
SRC = str(Path(__file__).resolve().parents[1] / "src")
SUPPORT = ["u_xx", "u_xxxx", "u*u_x"]


def run_campaign(prog: str, tmp_path: Path, *args) -> dict:
    """Run ``prog`` with the campaign bundles first on PYTHONPATH; it writes an npz to argv[1]; returns its arrays."""
    stack = os.environ.get("PDEOBS_CAMPAIGN_STACK") or SRC
    paths = [p for p in (PF5, REB, REX, stack) if p]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), REB_PROCS="1", OMP_NUM_THREADS="1", PF5_TORCH_THREADS="1")
    out = tmp_path / ("fixture_%d.npz" % len(list(tmp_path.glob("fixture_*.npz"))))
    res = subprocess.run([sys.executable, "-c", prog, str(out), *map(str, args)], capture_output=True, text=True, env=env, cwd=str(tmp_path),
                         timeout=3600)
    assert res.returncode == 0, res.stderr[-4000:]
    with np.load(out, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def ks_store(root: Path, n=(70, 10, 10)) -> None:
    """A small pf5_ks_v1-shaped store with true KS frames (no burn-in, frame spacing 0.5) written by this process."""
    pytest.importorskip("torch")
    from pdeobs.bench.forecast import ks1d as KS
    root.mkdir(parents=True, exist_ok=True)
    ids, split = [], []
    for s, k in zip(("train", "validation", "test"), n):
        ids += KS.parent_ids(s)[:k]
        split += [s] * k
    u0 = np.stack([KS.initial_field(p) for p in ids])
    u = np.concatenate([u0[:, None], KS.integrate(u0, 0.5, 14)], axis=1)
    np.savez_compressed(root / "pf5_ks_v1.npz", u=u, ids=np.array(ids), split=np.array(split), frame_dt=0.5, length=22.0)


def one_thread():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    return torch


def assert_same(camp: dict, mine: dict) -> None:
    assert set(camp) == set(mine), sorted(set(camp) ^ set(mine))
    for k in camp:
        assert camp[k].shape == np.asarray(mine[k]).shape, k
        assert np.array_equal(camp[k], np.asarray(mine[k])), k


KS_PROG = r'''
import sys, numpy as np, torch
torch.set_num_threads(1)
from pf5 import ks as KS, lib1d as L1
out = {}
pids = KS.parent_ids("validation")[:6]
u0 = np.stack([KS.initial_field(p) for p in pids]); out["u0"] = u0
for lay in sorted(KS.LAYOUTS):
    for draw in (0, 2):
        out["mask_%s_%d" % (lay, draw)] = KS.masks(lay, pids, draw)
tp = KS.parent_ids("train")[:12]
for e in range(4):
    out["mix_%d" % e] = KS.mixture_masks(tp, e)
out["integrate"] = KS.integrate(u0[:3], 0.5, 3)
out["upsample"] = KS.upsample(u0[:2], 256)
out["lib"] = L1.library(u0[:2]); out["lib_k"] = L1.library(u0[:2], kmax=32)
s = L1.Solver(128, 22.0, "cpu")
coef = np.array([[-1.0, -1.0, -1.0, 0.05], [-0.9, -1.1, -1.0, -0.02]])
out["roll"] = L1.rollout_np(s, u0[:2], ["u_xx", "u_xxxx", "u*u_x", "uu*u_xx"], coef, 0.5, 3)
np.savez(sys.argv[1], **out)
'''


@needs_pf5
def test_ks_data_layouts_and_solver_equal_pf5(tmp_path):
    one_thread()
    from pdeobs.bench.forecast import ks1d as KS
    from pdeobs.bench.forecast import solvers1d as L1
    camp = run_campaign(KS_PROG, tmp_path)
    pids = KS.parent_ids("validation")[:6]
    u0 = np.stack([KS.initial_field(p) for p in pids])
    mine = {"u0": u0, "integrate": KS.integrate(u0[:3], 0.5, 3), "upsample": KS.upsample(u0[:2], 256), "lib": L1.library(u0[:2]),
            "lib_k": L1.library(u0[:2], kmax=32)}
    for lay in sorted(KS.LAYOUTS):
        for draw in (0, 2):
            mine["mask_%s_%d" % (lay, draw)] = KS.masks(lay, pids, draw)
    tp = KS.parent_ids("train")[:12]
    for e in range(4):
        mine["mix_%d" % e] = KS.mixture_masks(tp, e)
    coef = np.array([[-1.0, -1.0, -1.0, 0.05], [-0.9, -1.1, -1.0, -0.02]])
    mine["roll"] = L1.rollout_np(L1.Solver(128, 22.0, "cpu"), u0[:2], ["u_xx", "u_xxxx", "u*u_x", "uu*u_xx"], coef, 0.5, 3)
    assert_same(camp, mine)


LIB2D_PROG = r'''
import sys, numpy as np, torch
torch.set_num_threads(1)
from pf5 import lib2d as L2
from reb import pdefind as P
out = {}
rng = np.random.default_rng(5)
u = rng.normal(size=(4, 32, 32))
for fam in ("heat", "burgers", "reaction_diffusion", "navier_stokes"):
    out["lib_" + fam] = L2.library(u, fam); out["libk_" + fam] = L2.library(u, fam, 16)
out["reb_lib"] = P.library(u); out["reb_libk"] = P.library(u, 16)
x = (np.arange(32) + 0.5) / 32
yy, xx = np.meshgrid(x, x, indexing="ij")
w0 = np.stack([np.sin(2 * np.pi * xx) + 0.5 * np.cos(4 * np.pi * yy), np.cos(2 * np.pi * (xx + yy)) - 0.3 * np.sin(6 * np.pi * xx)])
out["ns"] = L2.rollout_np(L2.Solver(32, 32, "navier_stokes", "cpu"), w0, ["u_xx", "u_yy", "Ux*u_x", "Uy*u_y", "F:s(x+y)", "F:c(x+y)"],
                          np.array([[0.008, 0.008, -1, -1, 0.1, 0.1], [0.02, 0.02, -1, -1, 0.1, 0.1]]), 0.4 / 14)
out["burgers"] = L2.rollout_np(L2.Solver(32, 32, "burgers", "cpu"), w0, ["u_xx", "u_yy", "u*u_x", "u*u_y"], np.array([0.015, 0.015, -1.0, -1.0]), 0.35 / 14)
out["rd"] = L2.rollout_np(L2.Solver(32, 32, "reaction_diffusion", "cpu"), w0, ["u_xx", "u_yy", "u", "uuu"], np.array([0.008, 0.008, 1.5, -1.5]), 0.8 / 14)
out["reb"] = P.rollout_np(P.Solver(32, 32, "cpu"), w0, ["u_xx", "u_yy", "u*u_x", "u*u_y"], np.array([0.015, 0.015, -1.0, -1.0]), 0.35 / 14)
np.savez(sys.argv[1], **out)
'''


@needs_pf5
def test_2d_libraries_and_solvers_equal_pf5_and_reb(tmp_path):
    one_thread()
    from pdeobs.bench.forecast import solvers2d as L2
    camp = run_campaign(LIB2D_PROG, tmp_path)
    rng = np.random.default_rng(5)
    u = rng.normal(size=(4, 32, 32))
    mine = {}
    for fam in ("heat", "burgers", "reaction_diffusion", "navier_stokes"):
        mine["lib_" + fam] = L2.library(u, fam)
        mine["libk_" + fam] = L2.library(u, fam, 16)
    mine["reb_lib"] = L2.library(u, "heat", lib="rev_pdefind_v1")
    mine["reb_libk"] = L2.library(u, "heat", 16, lib="rev_pdefind_v1")
    x = (np.arange(32) + 0.5) / 32
    yy, xx = np.meshgrid(x, x, indexing="ij")
    w0 = np.stack([np.sin(2 * np.pi * xx) + 0.5 * np.cos(4 * np.pi * yy), np.cos(2 * np.pi * (xx + yy)) - 0.3 * np.sin(6 * np.pi * xx)])
    mine["ns"] = L2.rollout_np(L2.Solver(32, 32, "navier_stokes", "cpu"), w0, ["u_xx", "u_yy", "Ux*u_x", "Uy*u_y", "F:s(x+y)", "F:c(x+y)"],
                               np.array([[0.008, 0.008, -1, -1, 0.1, 0.1], [0.02, 0.02, -1, -1, 0.1, 0.1]]), 0.4 / 14)
    mine["burgers"] = L2.rollout_np(L2.Solver(32, 32, "burgers", "cpu"), w0, ["u_xx", "u_yy", "u*u_x", "u*u_y"], np.array([0.015, 0.015, -1.0, -1.0]),
                                    0.35 / 14)
    mine["rd"] = L2.rollout_np(L2.Solver(32, 32, "reaction_diffusion", "cpu"), w0, ["u_xx", "u_yy", "u", "uuu"], np.array([0.008, 0.008, 1.5, -1.5]),
                               0.8 / 14)
    mine["reb"] = L2.rollout_np_rev(L2.SolverRev(32, 32), w0, ["u_xx", "u_yy", "u*u_x", "u*u_y"], np.array([0.015, 0.015, -1.0, -1.0]), 0.35 / 14)
    assert_same(camp, mine)


PIECES_PROG = r'''
import sys, numpy as np
from reb import pdefind as P
from pf5 import discover as D, baselines as BL
out = {}
rng = np.random.default_rng(0)
X = rng.normal(size=(2000, 8)) * np.array([1, 10, 0.1, 1, 5, 1, 1, 1])
truth = np.zeros(8); truth[[1, 4]] = [0.3, -2.0]
y = X @ truth + 1e-3 * rng.normal(size=2000)
out["stridge"] = P.stridge(X, y, 1e-5, 10, 0.05)
out["train_stridge"] = P.train_stridge(X, y, 1e-5, 0.1)
out["train_stridge_rel"] = P.train_stridge(X, y, 1e-5, 2e-3, l0_rel=5e-3)
lab = rng.integers(0, 3, 300)
c = np.stack([np.array([0.005, 0.02, 0.08])[lab] + 1e-3 * rng.normal(size=300), rng.normal(size=300)], axis=1)
pr = P.prior_clusters(c, 3)
out["prior_centres"], out["prior_weights"], out["prior_labels"] = pr["centres"], pr["weights"], pr["labels"]
out["prior1"] = D.prior_of(c[:10], 1)["centres"]
u = rng.normal(size=(15, 16, 16)); v = rng.normal(size=(15, 128))
for how in ("central", "cubic"):
    for frames in ("0-3", "1-3", "all"):
        for kmax in (None, 4):
            out["td2_%s_%s_%s" % (how, frames, kmax)] = D.time_derivative(u, 0.02, how, frames, kmax, 2)[1]
            out["td1_%s_%s_%s" % (how, frames, kmax)] = D.time_derivative(v, 0.5, how, frames, kmax, 1)[1]
m = rng.random((3, 16, 16)) < 0.4; m[:, 0, 0] = True
out["obs_features"] = D.obs_features(u[:3], m)
U, _ = np.linalg.qr(rng.normal(size=(100, 8))); idx = np.sort(rng.choice(100, 30, replace=False))
out["refine"] = P.refine(rng.normal(size=8), U[idx], rng.normal(size=30), 0.1, np.linspace(0.5, 2.0, 8))
traj = rng.normal(size=(50, 4, 20))
model = BL.fit_linear(BL.bases(traj, np.arange(40), 8), 8, 1e-2)
out["lin"] = BL.predict_linear(model, traj[40:, 0])
mk = rng.random((10, 20)) < 0.5; mk[:, 0] = True
outs = BL.retrieve_all(traj[:40, 0], traj[:40, 1:4], traj[40:, 0], mk, BL.RETRIEVAL)
for cfg in BL.RETRIEVAL:
    out["ret_%s_%d_%s" % cfg] = outs[cfg]
np.savez(sys.argv[1], **out)
'''


@needs_pf5
def test_regression_prior_policy_and_reference_pieces_equal_reb_pf5(tmp_path):
    from pdeobs.bench.forecast import baselines as BL
    from pdeobs.bench.forecast import encoders as E
    from pdeobs.bench.forecast import pdefind as PF
    camp = run_campaign(PIECES_PROG, tmp_path)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 8)) * np.array([1, 10, 0.1, 1, 5, 1, 1, 1])
    truth = np.zeros(8)
    truth[[1, 4]] = [0.3, -2.0]
    y = X @ truth + 1e-3 * rng.normal(size=2000)
    mine = {"stridge": PF.stridge(X, y, 1e-5, 10, 0.05), "train_stridge": PF.train_stridge(X, y, 1e-5, 0.1),
            "train_stridge_rel": PF.train_stridge(X, y, 1e-5, 2e-3, l0_rel=5e-3)}
    lab = rng.integers(0, 3, 300)
    c = np.stack([np.array([0.005, 0.02, 0.08])[lab] + 1e-3 * rng.normal(size=300), rng.normal(size=300)], axis=1)
    pr = PF.prior_clusters(c, 3)
    mine.update(prior_centres=pr["centres"], prior_weights=pr["weights"], prior_labels=pr["labels"], prior1=PF.prior_of(c[:10], 1)["centres"])
    u = rng.normal(size=(15, 16, 16))
    v = rng.normal(size=(15, 128))
    for how in ("central", "cubic"):
        for frames in ("0-3", "1-3", "all"):
            for kmax in (None, 4):
                mine["td2_%s_%s_%s" % (how, frames, kmax)] = PF.time_derivative(u, 0.02, how, frames, kmax, 2)[1]
                mine["td1_%s_%s_%s" % (how, frames, kmax)] = PF.time_derivative(v, 0.5, how, frames, kmax, 1)[1]
    m = rng.random((3, 16, 16)) < 0.4
    m[:, 0, 0] = True
    mine["obs_features"] = PF.obs_features(u[:3], m)
    U, _ = np.linalg.qr(rng.normal(size=(100, 8)))
    idx = np.sort(rng.choice(100, 30, replace=False))
    mine["refine"] = E.refine(rng.normal(size=8), U[idx], rng.normal(size=30), 0.1, np.linspace(0.5, 2.0, 8))
    traj = rng.normal(size=(50, 4, 20))
    mine["lin"] = BL.predict_linear(BL.fit_linear(BL.bases(traj, np.arange(40), 8), 8, 1e-2), traj[40:, 0])
    mk = rng.random((10, 20)) < 0.5
    mk[:, 0] = True
    outs = BL.retrieve_all(traj[:40, 0], traj[:40, 1:4], traj[40:, 0], mk, BL.RETRIEVAL)
    for cfg in BL.RETRIEVAL:
        mine["ret_%s_%d_%s" % cfg] = outs[cfg]
    assert_same(camp, mine)


DISCOVER_PROG = r'''
import sys, json, numpy as np, torch
from pathlib import Path
torch.set_num_threads(1)
from pf5 import discover as D, baselines as BL
d = D.load_ks(Path(sys.argv[2]))
out = {}
for name in ("A", "C"):
    res = D.discover(d, d["train"][:8], D.RECIPES[name])
    out["coefs_" + name] = res["coefs"]
    out["support_" + name] = np.array(res["support"], dtype=str)
    out["incl_" + name] = np.array(json.dumps(res["inclusion"], sort_keys=True))
out["refit"] = D.refit(d, d["dev_val"], D.RECIPES["C"], "0-3", [2, 4, 6])
u, m, info = D.cov_init(d, d["train"], d["test"], "KU64", select=(d["dev_train"], d["dev_val"]))
out["cov_u"], out["cov_m"], out["cov_reg"] = u, m, np.array(info["reg"])
np.savez(sys.argv[1], **out)
'''


@needs_pf5
def test_discovery_refit_and_covariance_on_a_ks_store_equal_pf5(tmp_path):
    one_thread()
    from pdeobs.bench.forecast import data as DA
    from pdeobs.bench.forecast import pdefind as PF
    ks_store(tmp_path / "ks")
    camp = run_campaign(DISCOVER_PROG, tmp_path, tmp_path / "ks")
    d = DA.load_ks(tmp_path / "ks")
    mine = {}
    for name in ("A", "C"):
        res = PF.discover(d, d["train"][:8], PF.RECIPES[name])
        mine["coefs_" + name] = res["coefs"]
        mine["support_" + name] = np.array(res["support"], dtype=str)
        mine["incl_" + name] = np.array(json.dumps(res["inclusion"], sort_keys=True))
    mine["refit"] = PF.refit(d, d["dev_val"], PF.RECIPES["C"], "0-3", [2, 4, 6])
    u, m, info = DA.cov_init(d, d["train"], d["test"], "KU64", select=(d["dev_train"], d["dev_val"]))
    mine.update(cov_u=u, cov_m=m, cov_reg=np.array(info["reg"]))
    assert_same(camp, mine)


NET_PROG = r'''
import sys, numpy as np, torch
from pathlib import Path
torch.set_num_threads(1)
from pf5 import discover as D, ks as KS, neural1d as N1, encoders as E
d = D.load_ks(Path(sys.argv[2]))
out = {}
x = torch.as_tensor(np.random.default_rng(1).normal(size=(2, 4, 128)).astype(np.float32))
for name in ("fno", "deeponet"):
    torch.manual_seed(0); net = N1.build(name)
    out["fwd_" + name] = net(x).detach().numpy()
rows = d["train"][:8]
m = N1.train(d, "fno", 1e-3, 1101, 2, "cpu", rows=rows, log=lambda *a: None)
for k, v in m["net"].state_dict().items():
    out["fno_" + k] = v.detach().numpy()
ids = [d["metas"][int(i)]["sample_id"] for i in d["test"]]
out["pred"] = N1.predict(m, d["traj"][d["test"], 0], KS.masks("KU64", ids, 0), "cpu")
coefs = np.tile([-1.0, -1.0, -1.0], (len(rows), 1))
for tag, er in (("plain", {"rank": 6, "rollout": 0.0}), ("rollout", {"rank": 6, "rollout": 1.0})):
    net = E.train_encoder(d, rows, ["u_xx", "u_xxxx", "u*u_x"], coefs, er, 1101, "cpu", 2 if tag == "plain" else 1, lambda *a: None)
    for k, v in net["model"].state_dict().items():
        out["enc_%s_%s" % (tag, k)] = v.detach().numpy()
    out["enc_%s_U" % tag], out["enc_%s_lam" % tag] = net["U"], net["lam"]
    u0 = d["traj"][d["test"], 0]; mk = KS.masks("KC64", ids, 0)
    c0 = E.encode(net, u0, mk, "cpu"); c1 = E.refine_all(net, c0, u0, mk, np.full(6, 0.1))
    out["enc_%s_dec" % tag] = E.decode(net, c1, (128,))
np.savez(sys.argv[1], **out)
'''


@needs_pf5
def test_networks_training_and_encoders_equal_pf5(tmp_path):
    torch = one_thread()
    from pdeobs.bench.forecast import data as DA
    from pdeobs.bench.forecast import encoders as E
    from pdeobs.bench.forecast import ks1d as KS
    from pdeobs.bench.forecast import neural1d as N1
    ks_store(tmp_path / "ks")
    camp = run_campaign(NET_PROG, tmp_path, tmp_path / "ks")
    d = DA.load_ks(tmp_path / "ks")
    mine = {}
    x = torch.as_tensor(np.random.default_rng(1).normal(size=(2, 4, 128)).astype(np.float32))
    for name in ("fno", "deeponet"):
        torch.manual_seed(0)
        mine["fwd_" + name] = N1.build(name)(x).detach().numpy()
    rows = d["train"][:8]
    m = N1.train(d, "fno1d", 1e-3, 1101, 2, "cpu", rows=rows, log=lambda *a: None)
    for k, v in m["net"].state_dict().items():
        mine["fno_" + k] = v.detach().numpy()
    ids = [d["metas"][int(i)]["sample_id"] for i in d["test"]]
    mine["pred"] = N1.predict(m, d["traj"][d["test"], 0], KS.masks("KU64", ids, 0), "cpu")
    coefs = np.tile([-1.0, -1.0, -1.0], (len(rows), 1))
    for tag, er in (("plain", {"rank": 6, "rollout": 0.0}), ("rollout", {"rank": 6, "rollout": 1.0})):
        net = E.train_encoder(d, rows, SUPPORT, coefs, er, 1101, "cpu", 2 if tag == "plain" else 1, lambda *a: None)
        for k, v in net["model"].state_dict().items():
            mine["enc_%s_%s" % (tag, k)] = v.detach().numpy()
        mine["enc_%s_U" % tag], mine["enc_%s_lam" % tag] = net["U"], net["lam"]
        u0 = d["traj"][d["test"], 0]
        mk = KS.masks("KC64", ids, 0)
        mine["enc_%s_dec" % tag] = E.decode(net, E.refine_all(net, E.encode(net, u0, mk, "cpu"), u0, mk, np.full(6, 0.1)), (128,))
    assert_same(camp, mine)


CNO_PROG = r'''
import sys, numpy as np, torch
from pathlib import Path
torch.set_num_threads(1)
from pf5 import discover as D, ks as KS, neural1d as N1
from rex import fc5
d = D.load_ks(Path(sys.argv[2]))
out = {}
x = torch.as_tensor(np.random.default_rng(1).normal(size=(2, 4, 128)).astype(np.float32))
torch.manual_seed(0); out["fwd"] = fc5.build_cno1d()(x).detach().numpy()
m = fc5.train_1d(d, N1, fc5.build_cno1d, 1e-3, 1101, 2, "cpu", fc5.mixture_mask_fn(KS), rows=d["train"][:8], log=lambda *a: None)
for k, v in m["net"].state_dict().items():
    out["cno_" + k] = v.detach().numpy()
c = fc5.train_1d(d, N1, lambda: N1.build("fno"), 1e-3, 1102, 2, "cpu", fc5.full_mask_fn(KS.N), rows=d["train"][:8], log=lambda *a: None)
for k, v in c["net"].state_dict().items():
    out["ctrl_" + k] = v.detach().numpy()
np.savez(sys.argv[1], **out)
'''


@needs_pf5
@needs_rex
def test_cno1d_and_the_full_state_training_equal_rex(tmp_path):
    torch = one_thread()
    from pdeobs.bench.forecast import data as DA
    from pdeobs.bench.forecast import neural1d as N1
    ks_store(tmp_path / "ks")
    camp = run_campaign(CNO_PROG, tmp_path, tmp_path / "ks")
    d = DA.load_ks(tmp_path / "ks")
    x = torch.as_tensor(np.random.default_rng(1).normal(size=(2, 4, 128)).astype(np.float32))
    torch.manual_seed(0)
    mine = {"fwd": N1.build_cno1d()(x).detach().numpy()}
    m = N1.train_1d(d, N1.builder("cno1d"), 1e-3, 1101, 2, "cpu", N1.mixture_mask_fn(), rows=d["train"][:8], log=lambda *a: None)
    mine.update({"cno_" + k: v.detach().numpy() for k, v in m["net"].state_dict().items()})
    c = N1.train_1d(d, N1.builder("fno1d"), 1e-3, 1102, 2, "cpu", N1.full_mask_fn(), rows=d["train"][:8], log=lambda *a: None)
    mine.update({"ctrl_" + k: v.detach().numpy() for k, v in c["net"].state_dict().items()})
    assert_same(camp, mine)


EVAL_PROG = r'''
import sys, numpy as np, torch
from pathlib import Path
torch.set_num_threads(1)
from pf5 import discover as D, evaluate as V, baselines as BL
d = D.load_ks(Path(sys.argv[2]))
V.step_evaluate(d, Path(sys.argv[3]), Path(sys.argv[3]), "cpu")
BL.step_baselines(d, Path(sys.argv[3]), "cpu")
np.savez(sys.argv[1], done=np.array(1))
'''


@needs_pf5
def test_hybrid_evaluation_and_baselines_steps_equal_pf5(tmp_path):
    torch = one_thread()
    import shutil
    from pdeobs.bench.forecast import baselines as BL
    from pdeobs.bench.forecast import data as DA
    from pdeobs.bench.forecast import encoders as E
    from pdeobs.bench.forecast import evaluate as EV
    ks_store(tmp_path / "ks")
    d = DA.load_ks(tmp_path / "ks")
    fam = tmp_path / "artefacts"
    fam.mkdir()
    (fam / "discovery.json").write_text(json.dumps({"chosen": "C", "final": {"support": SUPPORT}}), encoding="utf-8")
    np.savez_compressed(fam / "train_coefs.npz", coefs=np.tile([-1.0, -1.0, -1.0], (len(d["train"]), 1)), labels=np.zeros(len(d["train"]), dtype=int),
                        rows=d["train"], centres=np.array([[-1.0, -1.0, -1.0]]), weights=np.ones(1))
    (fam / "policy.json").write_text(json.dumps({"chosen": "P1"}), encoding="utf-8")
    X0 = d["traj"][d["train"], 0]
    mu, U, lam, total = E.pod_of(X0, 8)
    for s in (1101, 1102):
        torch.manual_seed(s)
        torch.save({"state": E.make_net(1, 8).state_dict(), "mu": mu, "U": U, "lam": lam, "total": total, "scale": (float(X0.mean()), float(X0.std())),
                    "rank": 8, "dim": 1, "tau2": np.full(8, 0.1)}, fam / ("encoder_final_s%d.pt" % s))
    camp_dir = tmp_path / "campaign_out"
    shutil.copytree(fam, camp_dir)
    run_campaign(EVAL_PROG, tmp_path, tmp_path / "ks", camp_dir)
    EV.step_evaluate(d, fam, fam, tmp_path / "bench_eval")
    BL.step_baselines(d, tmp_path / "bench_base")
    ev = EV.compare_per_record(tmp_path / "bench_eval" / "per_record.csv.gz", camp_dir / "per_record.csv.gz", tol_abs=0.0)
    bl = EV.compare_per_record(tmp_path / "bench_base" / "per_record_baselines.csv.gz", camp_dir / "per_record_baselines.csv.gz", tol_abs=0.0)
    assert ev["pass"] and ev["n_new"] == ev["n_stored"] > 0, ev
    assert bl["pass"] and bl["n_new"] == bl["n_stored"] > 0, bl


ENC2D_PROG = r'''
import sys, json, numpy as np, torch
from pathlib import Path
torch.set_num_threads(1)
from reb import pdefind as P
from pf5 import encoders as E
z = np.load(sys.argv[2])
d = {"family": "heat", "dim": 2, "traj": z["traj"], "metas": json.loads(open(sys.argv[3]).read()), "dt": 0.25 / 14, "cfg": P.view_config(Path(sys.argv[4]))}
rows = np.arange(6)
out = {}
for e in (0, 1):
    pos = None
    from pdeobs.revision.contracts import mixture_positions
    pos = mixture_positions([(d["metas"][i]["sample_id"], d["metas"][i]["regime"]) for i in rows], "heat", 3)
    out["mix_%d" % e] = E.epoch_masks(d, rows, e, pos)
net = E.train_encoder(d, rows, ["u_xx", "u_yy"], np.full((6, 2), 0.02), {"rank": 4, "rollout": 1.0}, 1101, "cpu", 1, lambda *a: None)
for k, v in net["model"].state_dict().items():
    out["enc_" + k] = v.detach().numpy()
np.savez(sys.argv[1], **out)
'''


@needs_pf5
def test_2d_mixture_masks_and_encoder_training_equal_pf5(tmp_path):
    torch = one_thread()
    from pdeobs.bench.data import repo_root_default
    from pdeobs.bench.forecast import data as DA
    from pdeobs.bench.forecast import encoders as E
    from pdeobs.revision.contracts import mixture_positions
    rng = np.random.default_rng(9)
    x = (np.arange(128) + 0.5) / 128
    yy, xx = np.meshgrid(x, x, indexing="ij")
    a = rng.normal(size=(6, 3))
    traj = np.stack([[a[i, 0] * np.sin(2 * np.pi * xx) * np.exp(-0.1 * t) + a[i, 1] * np.cos(2 * np.pi * (xx + yy)) * np.exp(-0.2 * t)
                      + a[i, 2] * np.sin(4 * np.pi * yy) for t in range(4)] for i in range(6)]).astype(np.float32)
    metas = [{"sample_id": "seed-20260804/heat/periodic/smooth_grf/%s/%06d" % (("low", "medium", "high")[i % 3], i), "regime": ("low", "medium", "high")[i % 3]}
             for i in range(6)]
    np.savez(tmp_path / "traj.npz", traj=traj)
    (tmp_path / "metas.json").write_text(json.dumps(metas), encoding="utf-8")
    repo = repo_root_default()
    camp = run_campaign(ENC2D_PROG, tmp_path, tmp_path / "traj.npz", tmp_path / "metas.json", repo)
    d = {"family": "heat", "dim": 2, "traj": traj, "metas": metas, "dt": 0.25 / 14, "cfg": DA.view_config(repo), "test": np.array([], dtype=int)}
    rows = np.arange(6)
    pos = mixture_positions([(m["sample_id"], m["regime"]) for m in metas], "heat", 3)
    mine = {"mix_%d" % e: E.epoch_masks(d, rows, e, pos) for e in (0, 1)}
    net = E.train_encoder(d, rows, ["u_xx", "u_yy"], np.full((6, 2), 0.02), {"rank": 4, "rollout": 1.0}, 1101, "cpu", 1, lambda *a: None)
    mine.update({"enc_" + k: v.detach().numpy() for k, v in net["model"].state_dict().items()})
    assert_same(camp, mine)
