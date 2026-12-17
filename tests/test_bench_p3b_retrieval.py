"""pdeobs.bench.forecast.retrieval_obs: the observation-only retrieval forecaster (component M12, method:retrieval_obs) under the
target-free forecasting contract.

Synthetic tests (CPU, numpy, small arrays, deterministic): the predictor equals the campaign retrieval core of
pdeobs.bench.analyses.overlap (select_on_dev / retrieve, the verbatim REV-OVERLAP port) record by record under the bench
scorer pf5_joint_h3; hand-checkable golden cases; the contract refusals. Data test (skipped unless PDEOBS_PAPER_DATA, the
paper data root with <pde>/<boundary>/smooth_grf/*/shard_*.h5, and PDEOBS_BENCH_REB_RESULTS, the follow-up results root with
rev_overlap_v1/<pde>/{selection.json, retrieval_per_record.csv.gz}, are set): the Heat R50 retrieval of REV-OVERLAP replayed
(selection T0 / T1, per-record errors T1 1e-10). Skips are not passes."""
from __future__ import annotations

import csv
import gzip
import inspect
import json
import os
from pathlib import Path

import numpy as np
import pytest

from pdeobs import bench as B
from pdeobs.bench.analyses import overlap as OV
from pdeobs.bench.forecast import retrieval_obs as RO
from pdeobs.bench.inputs import BenchContractError, FieldInputs, Targets

REG3 = ("high", "low", "medium")
TRAIN, TEST = np.arange(14), np.arange(14, 20)
DEV_TRAIN, DEV_VAL = np.arange(10), np.arange(10, 14)


def family(n=20, nt=6, h=6, seed=8):
    rng = np.random.default_rng(seed)
    traj = rng.standard_normal((n, nt, h, h)).astype(np.float32)
    ids = ["seed-H/heat/periodic/smooth_grf/%s/%05d" % (REG3[k % 3], k) for k in range(n)]
    masks = rng.random((n, h, h)) < 0.5
    masks[:, 0, 0] = True                                         # every record observes at least one cell
    return traj, ids, masks


def inputs_of(traj, rows, masks, ids, view="R50", task="forecast"):
    u0 = traj[rows, 0]
    return FieldInputs(values=np.where(masks, u0, np.nan)[..., None], available=masks, ids=[ids[i] for i in rows], pde="heat", task=task,
                       horizon=3 if task == "forecast" else 0, periodic=True, observation={"key": "paper:%s" % view, "name": view},
                       context=[{"sample_id": ids[i]} for i in rows])


def targets_of(traj, rows, ids):
    return Targets(values=np.asarray(traj[rows, 1:4], dtype=np.float32)[..., None], ids=[ids[i] for i in rows], task="forecast")


def predictor(traj, masks, **kw):
    return RO.from_arrays(traj, train=TRAIN, dev_train=DEV_TRAIN, dev_val=DEV_VAL, dev_masks=masks[DEV_VAL], test=TEST, family="heat", view="R50", **kw)


def test_predictor_equals_the_campaign_retrieval_record_by_record():
    traj, ids, masks = family()
    p = predictor(traj, masks)
    t5 = traj[..., None]
    sel = OV.select_on_dev(t5, DEV_TRAIN, DEV_VAL, masks[DEV_VAL], False)
    assert p.selection == {k: sel[k] for k in ("mode", "k", "weight")} and p.key == RO.KEY
    assert p.card["selection_record"]["table"] == sel["table"] and p.card["bank_rows"] == len(TRAIN)
    pred = RO.predict(p, inputs_of(traj, TEST, masks[TEST], ids))
    assert pred.values.shape == (len(TEST), 3, 6, 6, 1) and pred.values.dtype == np.float64 and pred.task == "forecast"
    assert pred.provenance["reference_used"] is False and pred.provenance["inputs_sha256"]
    card = pred.predictor
    assert (card["name"], card["component"], card["method_status"], card["permissions"], card["cohort"]) == (RO.KEY, "M12", "reference", ["P-FCST"], "rev")
    rep = B.score(pred, targets_of(traj, TEST, ids), scorer="pf5_joint_h3")
    assert rep.valid and rep.n_nonfinite == 0
    camp = OV.retrieve(t5, OV.Bank(t5, TRAIN, False), TEST, masks[TEST], sel)
    for (j, joint, hor, first, dist) in camp:
        r = rep.per_record[ids[j]]
        assert r["joint"] == joint and [r["h1"], r["h2"], r["h3"]] == hor          # the campaign arithmetic, bitwise
    u0 = np.where(masks[TEST], traj[TEST, 0], 0.0).astype(np.float64)
    _, first, dist = p.forecast(u0, masks[TEST])
    assert first.tolist() == [c[3] for c in camp] and dist.tolist() == [c[4] for c in camp]


def test_extended_bank_arm_equals_the_campaign_extended_retrieval():
    traj, ids, masks = family(seed=3)
    with pytest.raises(B.Unavailable):
        predictor(traj, masks, ext=True)                          # the stored-time-offset rule must allow it
    p = predictor(traj, masks, ext=True, ext_allowed=True)
    assert p.key == RO.KEY_EXT and p.card["bank_rows"] == len(TRAIN) * (traj.shape[1] - 3) and p.describe()["arm"] == "retrieval_ext"
    t5 = traj[..., None]
    sel = OV.select_on_dev(t5, DEV_TRAIN, DEV_VAL, masks[DEV_VAL], True)
    camp = OV.retrieve(t5, OV.Bank(t5, TRAIN, True), TEST, masks[TEST], sel)
    rep = B.score(RO.predict(p, inputs_of(traj, TEST, masks[TEST], ids)), targets_of(traj, TEST, ids), scorer="pf5_joint_h3")
    assert all(rep.per_record[ids[j]]["joint"] == joint for j, joint, _, _, _ in camp)


def test_golden_nearest_state_cases():
    rng = np.random.default_rng(0)
    traj = rng.standard_normal((8, 5, 4, 4)).astype(np.float32)
    train, dev_train, dev_val, test = np.arange(6), np.arange(4), np.array([4, 5]), np.array([6, 7])
    traj[6, 0] = traj[2, 0]                                       # an exact copy of training state 2
    traj[7, 0] = 2.0 * traj[1, 0]                                 # twice training state 1
    masks = rng.random((8, 4, 4)) < 0.6
    masks[:, 0, 0] = True
    ids = ["r%d" % k for k in range(8)]
    common = dict(train=train, dev_train=dev_train, dev_val=dev_val, dev_masks=masks[dev_val], test=test)
    u0 = np.where(masks[test], traj[test, 0], 0.0).astype(np.float64)
    p = RO.from_arrays(traj, selection={"mode": "raw", "k": 1, "weight": "uniform"}, **common)
    pred, first, dist = p.forecast(u0, masks[test])
    # the distance of an exact copy is 0 up to the rounding of two summation orders (BLAS product vs numpy sum)
    assert first[0] == 2 and abs(dist[0]) <= 1e-12 and np.array_equal(pred[0, ..., 0], traj[2, 1:4].astype(np.float64))
    assert p.card["selection_source"].startswith("supplied")
    s = RO.from_arrays(traj, selection={"mode": "scaled", "k": 1, "weight": "uniform"}, **common)
    pred, first, dist = s.forecast(u0, masks[test])
    assert first[1] == 1 and abs(dist[1]) <= 1e-12                # the amplitude-scaled residual of 2 x state 1 vanishes
    assert np.allclose(pred[1, ..., 0], 2.0 * traj[1, 1:4].astype(np.float64), rtol=1e-12, atol=0.0)
    k2 = RO.from_arrays(traj, selection={"mode": "raw", "k": 2, "weight": "uniform"}, **common)
    pred, first, _ = k2.forecast(u0, masks[test])
    m = masks[6].ravel()
    d = [float(((traj[i, 0].ravel().astype(np.float64) - traj[6, 0].ravel()) ** 2 * m).sum() / m.sum()) for i in train]
    second = int(np.argsort(d, kind="stable")[1])
    want = (traj[2, 1:4].astype(np.float64) + traj[second, 1:4].astype(np.float64)) / 2.0
    assert first[0] == 2 and np.array_equal(pred[0, ..., 0], want)


def test_target_free_and_training_only():
    traj, ids, masks = family(seed=5)
    p = predictor(traj, masks)
    inp = inputs_of(traj, TEST, masks[TEST], ids)
    a = RO.predict(p, inp).values
    assert p.bank.traj.shape[0] == len(TRAIN)                     # the bank holds training trajectories only
    other = traj.copy()
    other[TEST] = 99.0                                            # test trajectories (inputs and futures) changed after the fit
    q = predictor(other, masks)
    assert q.selection == p.selection and q.card["selection_record"] == p.card["selection_record"]
    assert np.array_equal(RO.predict(q, inp).values, a)
    traj[TEST, 1:] = -5.0                                         # the futures of the test records never reach the predictor
    assert np.array_equal(RO.predict(p, inp).values, a)
    assert np.array_equal(RO.predict(p, inp).values, a)           # deterministic
    hidden = inputs_of(traj, TEST, masks[TEST], ids)
    hidden.values[~hidden.available] = 1e6                        # values at hidden cells are never read (zero fill)
    assert np.array_equal(RO.predict(p, hidden).values, a)


def test_contract_refusals():
    traj, ids, masks = family(seed=6)
    p = predictor(traj, masks)
    assert list(inspect.signature(RO.predict).parameters) == ["predictor", "inputs"]          # no target argument exists
    with pytest.raises(BenchContractError):
        RO.predict(p, targets_of(traj, TEST, ids))
    with pytest.raises(BenchContractError):
        RO.predict(p, inputs_of(traj, TEST, masks[TEST], ids, task="recovery"))
    with pytest.raises(BenchContractError):
        RO.predict(p, inputs_of(traj, TEST, masks[TEST], ids, view="H"))                      # chosen for R50, not H
    with pytest.raises(BenchContractError):
        RO.predict(B.zero_fill(), inputs_of(traj, TEST, masks[TEST], ids))
    with pytest.raises(B.PopulationError):
        RO.from_arrays(traj, train=TRAIN, dev_train=DEV_TRAIN, dev_val=DEV_VAL, dev_masks=masks[DEV_VAL], test=np.arange(12, 20))
    with pytest.raises(B.PopulationError):
        RO.from_arrays(traj, train=TRAIN, dev_train=DEV_TRAIN[:-1], dev_val=DEV_VAL, dev_masks=masks[DEV_VAL])
    with pytest.raises(BenchContractError):
        RO.from_arrays(traj, train=TRAIN, dev_train=DEV_TRAIN, dev_val=DEV_VAL, dev_masks=masks[DEV_TRAIN])
    for bad in ({"mode": "raw", "k": 3, "weight": "uniform"}, {"mode": "raw", "k": 1, "weight": "inverse"}, {"mode": "l1", "k": 4, "weight": "uniform"}):
        with pytest.raises(ValueError):
            predictor(traj, masks, selection=bad)
    with pytest.raises(B.Unavailable):
        RO.retrieval_obs({"dim": 1, "family": "kuramoto_sivashinsky"}, "KU64")
    with pytest.raises(B.Unavailable):
        RO.retrieval_obs({"dim": 2, "family": "poisson"}, "R50")


def test_selection_is_written_once_and_cards_describe_the_rule(tmp_path):
    traj, ids, masks = family(seed=7)
    out = tmp_path / "selection_R50.json"
    p = predictor(traj, masks, selection_out=out)
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["key"] == RO.KEY and {k: rec["t0"][k] for k in ("mode", "k", "weight")} == p.selection and rec["view"] == "R50"
    with pytest.raises(FileExistsError):
        predictor(traj, masks, selection_out=out)
    again = predictor(traj, masks)
    assert again.selection == p.selection and again.card == {k: v for k, v in p.card.items()}
    assert RO.method_card(RO.KEY)["permissions"] == ("P-FCST",) and RO.method_card(RO.KEY_EXT)["component"] == "M12"
    with pytest.raises(KeyError):
        RO.method_card("method:retrieval_traj")
    d = RO.describe()
    assert set(d["keys"]) == {RO.KEY, RO.KEY_EXT} and d["families"] == ["heat", "reaction_diffusion", "burgers", "navier_stokes"] and len(d["views"]) == 9


def _write_rows(path, rows):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(RO.RETRIEVAL_HEAD)
        w.writerows(rows)


def test_receipt_core_on_constructed_stored_files_and_a_perturbed_copy(tmp_path):
    """The P3B-M1 core on a synthetic family: stored files written as REV-OVERLAP wrote them (selection.json, then the
    retrieval rows of retrieve()); the replay passes exactly; a copy with one error moved by 1e-6 fails (negative control)."""
    from pdeobs.bench.forecast import data as DA
    rng = np.random.default_rng(11)
    traj = rng.standard_normal((20, 6, 16, 16)).astype(np.float32)
    ids = ["seed-H/heat/periodic/smooth_grf/%s/%05d" % (REG3[k % 3], k) for k in range(20)]
    metas = [{"sample_id": s, "regime": REG3[k % 3], "stored_time_values": [0.1 * t for t in range(6)]} for k, s in enumerate(ids)]
    d = {"family": "heat", "dim": 2, "traj": traj, "metas": metas, "train": TRAIN, "test": TEST, "dev_train": DEV_TRAIN, "dev_val": DEV_VAL,
         "cfg": {"R50": {"protocol": "random_3pct", "ratio": 0.5}}, "receipt": {}}
    t5 = traj[..., None]
    dev_m, test_m = DA.view_masks(d, DEV_VAL, "R50"), DA.view_masks(d, TEST, "R50")
    stored = tmp_path / "rev_overlap_v1" / "heat"
    stored.mkdir(parents=True)
    sel = {"R50": {key: OV.select_on_dev(t5, DEV_TRAIN, DEV_VAL, dev_m, ext) for key, ext in (("t0", False), ("ext", True))}}
    (stored / "selection.json").write_text(json.dumps(sel), encoding="utf-8")
    rows = []
    for arm, key, ext in (("retrieval_t0", "t0", False), ("retrieval_ext", "ext", True)):
        for j, joint, hor, first, dist in OV.retrieve(t5, OV.Bank(t5, TRAIN, ext), TEST, test_m, sel["R50"][key]):
            rows.append(["heat", "R50", arm, ids[j], metas[j]["regime"], joint, *hor, first, dist])
    _write_rows(stored / "retrieval_per_record.csv.gz", rows)
    rec = RO.replay_rev_overlap(d, "R50", stored, workdir=tmp_path / "receipt")
    assert rec["pass"], rec
    assert rec["arms"][RO.KEY]["max_rel_joint"] == 0.0 and rec["arms"][RO.KEY_EXT]["first_bank_row_differences"] == 0
    assert rec["arms"][RO.KEY]["selection"]["identical"] == {"mode": True, "k": True, "weight": True, "bank_rows": True}
    assert (tmp_path / "receipt" / "retrieval_per_record__heat__R50.csv.gz").is_file()
    bad = [list(r) for r in rows]
    bad[0][5] = bad[0][5] * (1 + 1e-6)
    _write_rows(stored / "retrieval_per_record.csv.gz", bad)
    assert not RO.replay_rev_overlap(d, "R50", stored)["pass"]
    assert RO.replay_rev_overlap(d, "H", stored)["status"] == "not_found"


@pytest.mark.skipif(not (os.environ.get("PDEOBS_PAPER_DATA") and os.environ.get("PDEOBS_BENCH_REB_RESULTS")),
                    reason="PDEOBS_PAPER_DATA and PDEOBS_BENCH_REB_RESULTS not set: REV-OVERLAP retrieval replay skipped")
def test_data_heat_r50_replays_rev_overlap(tmp_path):
    """M12 receipt sample (T0 setting / first bank rows, T1 1e-10 errors and distances): Heat, R50, the t0 bank."""
    from pdeobs.bench.forecast import data as DA
    stored = Path(os.environ["PDEOBS_BENCH_REB_RESULTS"]) / "rev_overlap_v1" / "heat"
    if not (stored / "selection.json").is_file():
        pytest.skip("%s has no selection.json" % stored)
    d = DA.load2d("heat", os.environ["PDEOBS_PAPER_DATA"])
    rec = RO.replay_rev_overlap(d, "R50", stored, arms=(RO.KEY,), workdir=tmp_path / "receipt")
    arm = rec["arms"][RO.KEY]
    assert rec["pass"], {k: v for k, v in arm.items() if k != "selection"}
    assert arm["records"] == 200 and arm["first_bank_row_differences"] == 0 and arm["selection"]["identical"]["mode"]
