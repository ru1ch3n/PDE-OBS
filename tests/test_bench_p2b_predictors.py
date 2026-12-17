"""pdeobs.bench.forecast, part B: the target-free predictors against the campaign code paths (hybrid, covariance +
discovered dynamics, 1-D networks, the full-state control and its diagnostics), the 2-D campaign-FNO replay helpers and the
method cards against the catalogue. Synthetic artefacts in a temporary directory; torch required."""
from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pdeobs import bench as B  # noqa: E402
from pdeobs.bench.forecast import common as C  # noqa: E402
from pdeobs.bench.forecast import control as CT  # noqa: E402
from pdeobs.bench.forecast import data as DA  # noqa: E402
from pdeobs.bench.forecast import encoders as E  # noqa: E402
from pdeobs.bench.forecast import ks1d as KS  # noqa: E402
from pdeobs.bench.forecast import neural1d as N1  # noqa: E402
from pdeobs.bench.forecast import pdefind as PF  # noqa: E402
from pdeobs.bench.forecast import predictors as PR  # noqa: E402

SUPPORT = ["u_xx", "u_xxxx", "u*u_x"]


def ks_dict(n_train=40, n_val=10, n_test=8):
    pids = KS.parent_ids("train")[:n_train] + KS.parent_ids("validation")[:n_val] + KS.parent_ids("test")[:n_test]
    u0 = np.stack([KS.initial_field(p) for p in pids])
    u = np.concatenate([u0[:, None], KS.integrate(u0, 0.5, 3)], axis=1)          # true KS frames 0-3 (no burn-in; short)
    n = len(pids)
    return {"family": "kuramoto_sivashinsky", "dim": 1, "traj": u, "metas": [{"sample_id": p, "regime": "ks"} for p in pids],
            "train": np.arange(n_train), "dev_train": np.arange(n_train), "dev_val": np.arange(n_train, n_train + n_val),
            "test": np.arange(n_train + n_val, n), "dt": 0.5, "receipt": {}, "dev_receipt": {}}


def artefacts(tmp_path, d, policy="P1"):
    fam = tmp_path / "family"
    fam.mkdir()
    (fam / "discovery.json").write_text(json.dumps({"chosen": "C", "final": {"support": SUPPORT}}), encoding="utf-8")
    np.savez_compressed(fam / "train_coefs.npz", coefs=np.tile([-1.0, -1.0, -1.0], (len(d["train"]), 1)), labels=np.zeros(len(d["train"]), dtype=int),
                        rows=d["train"], centres=np.array([[-1.0, -1.0, -1.0]]), weights=np.ones(1))
    (fam / "policy.json").write_text(json.dumps({"chosen": policy}), encoding="utf-8")
    X0 = d["traj"][d["train"], 0]
    mu, U, lam, total = E.pod_of(X0, 8)
    torch.manual_seed(0)
    net = E.make_net(1, 8)
    torch.save({"state": net.state_dict(), "mu": mu, "U": U, "lam": lam, "total": total, "scale": (float(X0.mean()), float(X0.std())), "rank": 8,
                "dim": 1, "tau2": np.full(8, 0.1)}, fam / "encoder_final_s1101.pt")
    return fam


def campaign_inputs(d, view):
    test = d["test"]
    ids = [d["metas"][int(i)]["sample_id"] for i in test]
    return d["traj"][test, 0], KS.masks(view, ids, 0), ids


def test_hybrid_and_cov_discovered_equal_the_campaign_path(tmp_path):
    d = ks_dict()
    fam = artefacts(tmp_path, d)
    recs = KS.records_from_data_dict(d, "test")
    inp = KS.inputs(recs, "ks1d:KC64")
    u0, m, ids = campaign_inputs(d, "KC64")
    disc = PF.load_discovery(fam)
    net = E.load_encoder(fam / "encoder_final_s1101.pt")
    solver = PF.solver_of(d)
    u1 = E.decode(net, E.refine_all(net, E.encode(net, u0, m, "cpu"), u0, m, np.asarray(net["tau2"])), (128,))
    camp = PF.policy_forecast(d, solver, u1, disc["support"], disc["centres"], disc["weights"], {"chosen": "P1"}, m, u0)
    pred = PR.predict(PR.hybrid(d, fam, fam, 1101), inp)
    assert np.array_equal(pred.values[..., 0], camp)
    assert pred.provenance["reference_used"] is False and pred.predictor["permissions"] == ["P-FCST", "P-FCST+u0"]
    j, h, ok = C.score(camp, d["traj"][d["test"], 1:4])
    rep = B.score(pred, KS.targets(recs), scorer="pf5_joint_h3")
    assert [rep.per_record[i]["joint"] for i in ids] == [float(x) if o else None for x, o in zip(j, ok)]
    u_cov, _, _ = DA.cov_init(d, d["train"], d["test"], "KC64", select=(d["dev_train"], d["dev_val"]))
    camp_cov = PF.policy_forecast(d, solver, u_cov, disc["support"], disc["centres"], disc["weights"], {"chosen": "P1"}, m, u0)
    assert np.array_equal(PR.predict(PR.cov_discovered(d, fam, fam, "KC64"), inp).values[..., 0], camp_cov)
    with pytest.raises(B.BenchContractError):
        PR.predict(PR.hybrid(d, fam, fam, 1101), KS.targets(recs))         # targets are never accepted


def test_networks_and_the_control_equal_the_campaign_path():
    d = ks_dict()
    torch.manual_seed(1)
    fno = {"net": N1.build("fno").eval(), "sc_in": (0.1, 1.2), "sc_out": (0.0, 1.1)}
    torch.manual_seed(2)
    ctrl = {"net": N1.build("fno").eval(), "sc_in": (0.0, 1.0), "sc_out": (0.05, 0.9)}
    X0 = d["traj"][d["train"], 0]
    mu, U, lam, total = E.pod_of(X0, 8)
    torch.manual_seed(3)
    enc = {"model": E.make_net(1, 8).eval(), "mu": mu, "U": U, "lam": lam, "total": total, "scale": (float(X0.mean()), float(X0.std())), "dim": 1,
           "tau2": np.full(8, 0.2)}
    recs = KS.records_from_data_dict(d, "test")
    rows, summ = CT.compose_ks(d, enc, ctrl, fno, 1101)
    assert {(r[1], r[2], r[3]) for r in rows} >= {("any", "true_u0", "fullstate_fno1d"), ("KU64", "encoder_refine", "fullstate_fno1d"),
                                                 ("KU96", "encoder_refine", "mxr3_fno1d_onesmask")}
    assert len(rows) == (1 + 2 * len(KS.LAYOUTS)) * len(d["test"])
    for view in ("KU64", "KL64"):
        u0, m, ids = campaign_inputs(d, view)
        inp = KS.inputs(recs, "ks1d:%s" % view)
        assert np.array_equal(PR.predict(PR.neural1d(fno, "fno1d"), inp).values[..., 0], N1.predict(fno, u0, m, "cpu"))
        ctrl_pred = PR.predict(PR.fullstate_control_ks(enc, ctrl), inp).values[..., 0]
        j, _, _ = C.score(ctrl_pred, d["traj"][d["test"], 1:4])
        stored = {r[5]: r[8] for r in rows if r[1] == view and r[2] == "encoder_refine" and r[3] == "fullstate_fno1d"}
        assert [stored[i] for i in ids] == [float(x) for x in j]
        diag = PR.predict(PR.enc_mxr3fno_ones_ks(enc, fno), inp)
        assert diag.predictor["method_status"] == "privileged_diagnostic"
    full = KS.full_inputs(recs)
    jt, _, _ = C.score(PR.predict(PR.true_u0_fullstate_ks(ctrl), full).values[..., 0], d["traj"][d["test"], 1:4])
    assert [float(x) for x in jt] == [r[8] for r in rows if r[1] == "any"]
    with pytest.raises(B.BenchContractError):
        PR.predict(PR.true_u0_fullstate_ks(ctrl), KS.inputs(recs, "ks1d:KU64"))   # a privileged diagnostic needs the complete u0


def test_campaign_fno_replay_helpers(tmp_path):
    arch = {"in_channels": 1, "out_channels": 1, "width": 32, "modes": 12, "layers": 4, "geometry_channels": 1}
    model = CT.build_fno2d_ar(arch)
    assert sum(p.numel() for p in model.parameters()) == 1186497               # the campaign smoke count (rex/fc5.md)
    sd = {"module." + k: v for k, v in model.state_dict().items()}
    got, _ = CT.infer_fno_arch(sd)
    assert got == arch
    mapped, notes = CT.map_state_dict(sd, list(model.state_dict()))
    assert "stripped 'module.'" in notes and set(mapped) == set(model.state_dict())
    bare = {k[len("one_step_model."):]: v for k, v in model.state_dict().items()}
    assert set(CT.map_state_dict(bare, list(model.state_dict()))[0]) == set(model.state_dict())
    with pytest.raises(ValueError):
        CT.infer_fno_arch({"base." + k: v for k, v in bare.items()})            # normaliser-wrapped checkpoints are refused
    torch.save({"model_state": model.state_dict(), "epoch": 500}, tmp_path / "last.pt")
    loaded, info = CT.load_campaign_fno(tmp_path / "last.pt")
    assert info["architecture"] == arch and info["params"] == 1186497
    g = CT.geometry_layout(np.zeros((3, 16, 16, 1), dtype=np.float32))
    assert g.shape == (3, 1, 16, 16) and CT.geometry_layout(np.zeros((3, 16, 16))).shape == (3, 1, 16, 16)
    rng = np.random.default_rng(0)
    u0 = rng.normal(size=(3, 16, 16))
    m = rng.random((3, 16, 16)) < 0.5
    hid = np.where(m, u0, 7.0)
    p1 = CT.predict_ar(loaded, u0, g, m)
    assert p1.shape == (3, 3, 16, 16) and p1.dtype == np.float64
    assert np.array_equal(p1, CT.predict_ar(loaded, hid, g, m))                  # hidden values are zero-filled before the model
    ids = ["a", "b", "c"]
    score = tmp_path / "R50__rep0.score.json"
    score.write_text(json.dumps({"valid": True, "per_record": [[i, 0.5 + k, "low"] for k, i in enumerate(ids)]}), encoding="utf-8")
    ok = CT.replay_compare(ids, np.array([0.5, 1.5, 2.5]) * (1 + 1e-4), np.ones(3, dtype=bool), score)
    bad = CT.replay_compare(ids, np.array([0.5, 1.5, 2.6]), np.ones(3, dtype=bool), score)
    assert ok["ok"] and not bad["ok"] and abs(bad["max_rel_diff"] - 0.04) < 1e-12


def test_method_cards_agree_with_the_catalogue():
    from pdeobs.bench.catalog import COMPONENTS, describe
    for key, card in PR.METHODS.items():
        e = describe(key)
        assert e.component == card["component"], key
        if e.method_status is not None:
            assert e.method_status == card["method_status"], key
        assert set(card["permissions"]) <= set(B.PERMISSIONS) and card["component"] in COMPONENTS
    assert PR.method_card("method:cno1d_ks")["method_status"] == "unqualified"
    assert all(PR.METHODS[k]["method_status"] == "privileged_diagnostic" for k in PR.METHODS if k.startswith("diag:"))
