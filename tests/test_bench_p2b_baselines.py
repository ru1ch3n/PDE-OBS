"""pdeobs.bench.forecast, part B: latent-linear, retrieval and persistence references (F07-F09) on synthetic 1-D data, the
campaign step against the target-free predictors, and the refusal of test-population choices. numpy only."""
from __future__ import annotations

import numpy as np
import pytest

from pdeobs import bench as B
from pdeobs.bench.forecast import baselines as BL
from pdeobs.bench.forecast import common as C
from pdeobs.bench.forecast import ks1d as KS
from pdeobs.bench.forecast import predictors as PR


def ks_dict(n_train=80, n_val=20, n_test=10, seed=0):
    """A synthetic dictionary in the layout of pf5.discover.load_ks (frames 0-3 only; smooth travelling, decaying modes)."""
    rng = np.random.default_rng(seed)
    x = np.arange(128) * 22.0 / 128
    n = n_train + n_val + n_test
    coef = rng.normal(size=(n, 6, 2))
    u = np.zeros((n, 4, 128))
    for t in range(4):
        for m in range(1, 7):
            k = 2 * np.pi * m / 22.0
            decay = np.exp(-0.05 * m * m * t)
            u[:, t] += decay * (coef[:, m - 1, 0:1] * np.cos(k * (x - 0.3 * t)) + coef[:, m - 1, 1:2] * np.sin(k * (x - 0.3 * t)))
    ids = (["ks_v1/train/%05d" % i for i in range(n_train)] + ["ks_v1/validation/%05d" % i for i in range(n_val)]
           + ["ks_v1/test/%05d" % i for i in range(n_test)])
    return {"family": "kuramoto_sivashinsky", "dim": 1, "traj": u, "metas": [{"sample_id": s, "regime": "ks"} for s in ids],
            "train": np.arange(n_train), "dev_train": np.arange(n_train), "dev_val": np.arange(n_train, n_train + n_val),
            "test": np.arange(n_train + n_val, n), "dt": 1.0, "receipt": {}, "dev_receipt": {}}


def test_fit_linear_recovers_exact_latent_maps():
    rng = np.random.default_rng(1)
    Q, _ = np.linalg.qr(rng.normal(size=(30, 5)))
    Z0 = rng.normal(size=(200, 5))
    A = [rng.normal(size=(5, 5)) * 0.5 for _ in range(3)]
    traj = np.zeros((200, 4, 30))
    traj[:, 0] = Z0 @ Q.T + 1.0
    for t in range(3):
        traj[:, t + 1] = (Z0 @ A[t]) @ Q.T - 0.5
    model = BL.fit_linear(BL.bases(traj, np.arange(200), 5), 5, 1e-12)
    assert np.allclose(BL.predict_linear(model, traj[:, 0]), traj[:, 1:4], atol=1e-6)


def test_retrieve_all_equals_brute_force_masked_distances():
    rng = np.random.default_rng(2)
    bank0, bankf = rng.normal(size=(20, 6, 6)), rng.normal(size=(20, 3, 6, 6))
    q0 = rng.normal(size=(4, 6, 6))
    masks = rng.random((4, 6, 6)) < 0.5
    masks[:, 0, 0] = True
    outs = BL.retrieve_all(bank0, bankf, q0, masks, BL.RETRIEVAL)
    B0 = bank0.reshape(20, -1)
    for (dist, k, w), got in outs.items():
        for i in range(4):
            m = masks[i].ravel()
            z, b = q0[i].ravel()[m], B0[:, m]
            a = (b @ z) / (b * b).sum(1)
            e = ((b - z) ** 2).mean(1) if dist == "raw" else ((a[:, None] * b - z) ** 2).mean(1)
            nn = np.argsort(e, kind="stable")[:k]
            wt = np.ones(k) if w == "uniform" else 1.0 / e[nn]
            wt = wt / wt.sum()
            amp = a[nn] if dist == "scaled" else np.ones(k)
            assert np.allclose(got[i], np.tensordot(wt * amp, bankf[nn], axes=(0, 0)), atol=1e-10)
    q_mod = q0.copy()
    q_mod[~masks] = 1e6                                   # hidden query values never enter the distances
    again = BL.retrieve_all(bank0, bankf, q_mod, masks, BL.RETRIEVAL)
    assert all(np.array_equal(outs[c], again[c]) for c in BL.RETRIEVAL)


def test_campaign_step_and_target_free_predictors_agree(tmp_path):
    d = ks_dict()
    BL.step_baselines(d, tmp_path / "out", views=["KU64", "KC64"])
    rows = C.read_csv_gz(tmp_path / "out" / "per_record_baselines.csv.gz")
    summ = C.read_json(tmp_path / "out" / "baselines_summary.json")
    assert {r["method"] for r in rows} == {"linear_ref", "persistence", "retrieval"} and len(rows) == 2 * 3 * 10
    assert summ["KU64"]["linear_choice"]["rank"] in BL.RANKS_1D and summ["KU64"]["retrieval_choice"]["k"] in (1, 4, 16)
    with pytest.raises(FileExistsError):
        BL.step_baselines(d, tmp_path / "out", views=["KU64"])           # results are written once
    recs = KS.records_from_data_dict(d, "test")
    test = d["test"]
    u0, tgt = d["traj"][test, 0], d["traj"][test, 1:4]
    for view in ("KU64", "KC64"):
        inp = KS.inputs(recs, "ks1d:%s" % view)
        m = KS.masks(view, recs.ids, 0)
        fr = BL.FittedReferences(d, view)
        assert fr.selection["linear"] == (summ[view]["linear_choice"]["rank"], summ[view]["linear_choice"]["ridge"])
        for key, name, pf5 in (("method:latent_linear", "latent_linear", "linear_ref"), ("method:persistence_cov", "persistence_cov", "persistence"),
                               ("method:retrieval_traj", "retrieval_traj", "retrieval")):
            pred = PR.predict(PR.references(d, view)[key], inp)
            camp = fr.forecast(name, u0, m)                  # campaign path: true u0, hidden values multiplied by zero
            assert np.array_equal(pred.values[..., 0], camp)
            j, _, ok = C.score(camp, tgt)
            stored = {r["sample_id"]: float(r["rel_l2_joint"]) for r in rows if r["view"] == view and r["method"] == pf5}
            assert [stored[i] for i in recs.ids] == [float(x) for x in j]
            rep = B.score(pred, KS.targets(recs), scorer="pf5_joint_h3")
            assert [rep.per_record[i]["joint"] for i in recs.ids] == [float(x) for x in j]
            assert pred.provenance["reference_used"] is False and pred.predictor["method_status"] == "reference"


def test_choices_never_read_test_rows():
    d = ks_dict()
    d["dev_val"] = d["test"]                              # a mis-wired dictionary: the selection would read test records
    with pytest.raises(B.PopulationError):
        BL.select_view(d, "KU64")
