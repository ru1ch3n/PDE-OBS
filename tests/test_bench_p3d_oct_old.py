"""pdeobs.bench.results_oct_old (component T02, results-only): run-id parsing, the labels every row carries (cohort, method status,
permissions, checkpoint status), the expected evaluation blocks, the reader of a stored run directory (valid / invalid / missing
blocks kept as states), the development scores and the H0 choice, and the card (synthetic run trees; no data).

Gated test (skips cleanly; skips are not passes):
  PDEOBS_BENCH_OCT_ROOT   the October campaign root holding runs/H2__*, P2__*, H3__*, H5__*, H7__*: every stored old-data block is
                          read with its labels; the per-record values equal bench.records.read_score_json of the same file (T0);
                          Navier-Stokes runs are labelled purged; the post-hoc seeds are labelled oct_posthoc"""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import pytest

from pdeobs.bench import results_oct_old as O
from pdeobs.bench.records import PoolingError, read_score_json
from pdeobs.bench.stats import seed_summary

OCT = os.environ.get("PDEOBS_BENCH_OCT_ROOT")
IDS = ["seed-20260804/poisson/dirichlet/smooth_grf/%s/%06d" % (r, i) for i, r in enumerate(("low", "medium", "high", "low"))]


def _run(root, rid, *, status="completed", blocks=None, invalid=(), missing=(), fail=None):
    d = Path(root) / "runs" / rid
    d.mkdir(parents=True)
    if status:
        (d / "completion.json").write_text(json.dumps({"status": status, "checkpoint_sha256": "0" * 64, "epochs": 500}))
    if fail:
        (d / "failure.json").write_text(json.dumps({"error": fail}))
    suite, labels = O.expected_blocks(O.parse_run_id(rid))
    ev = d / "eval" / suite
    ev.mkdir(parents=True)
    for k, lab in enumerate(blocks or labels):
        if lab in missing:
            continue
        if lab in invalid:
            (ev / (lab + ".score.json")).write_text(json.dumps({"valid": False, "reason": "non-finite prediction", "n": 4}))
            continue
        pr = [[sid, 0.1 * (k + 1) + 0.01 * j, sid.split("/")[4]] for j, sid in enumerate(IDS)]
        (ev / (lab + ".score.json")).write_text(json.dumps({"valid": True, "n": len(pr), "mean": 0.1, "per_record": pr, "eval_id": rid + "__" + lab}))
    return d


def test_parse_run_id_and_refusals():
    p = O.parse_run_id("H2__poisson__fno__old_poisson__R50__hidden__clean__s1101__zero_mask_geometry")
    assert (p["package"], p["pde"], p["method"], p["protocol"], p["parameter_slot"], p["seed"]) == ("H2", "poisson", "fno", "R50", "hidden", 1101)
    p = O.parse_run_id("H5__burgers__fno__old_burgers__FULL__supplied__clean__s1101__zero_mask_geometry_parameter")
    assert p["protocol"] == "FULL" and p["parameter_slot"] == "supplied"
    assert O.parse_run_id("H7__ns__fno__old_ns__R50__hidden__clean__s1101__voronoi_mask_geometry")["pde"] == "navier_stokes"
    d = O.parse_run_id("H0dev__darcy__fno__lr1e-3__s9101")
    assert d["development"] and d["lr"] == 1e-3 and d["seed"] == 9101
    for bad in ("X5S__poisson__ell009__cno_classic__U256__s1101", "H2__poisson__fno__old_darcy__R50__hidden__clean__s1101__zero_mask_geometry",
                "H2__poisson__fno__old_poisson__U256__hidden__clean__s1101__zero_mask_geometry",
                "H2__poisson__fno__old_poisson__R50__shown__clean__s1101__zero_mask_geometry"):
        with pytest.raises(O.OldDataLayoutError):
            O.parse_run_id(bad)
    assert len(O.PROTOCOLS) == 12 and O.OLD9_LABELS[0] == "R50__rep0" and len(O.OLD9_LABELS) == 9


def test_labels_permissions_status_cohort_and_blocks():
    lab = O.labels_of(O.parse_run_id("H2__poisson__fno__old_poisson__MXR3__hidden__clean__s1101__zero_mask_geometry"))
    assert lab["permissions"] == ("P-STAT",) and lab["method_status"] == "qualified" and lab["policy"].startswith("mixture:MXR3")
    assert lab["cohort"] == "oct_old" and lab["dataset"] == "paper:poisson"
    lab = O.labels_of(O.parse_run_id("P2__ns__deeponet__old_ns__R50__hidden__clean__s1104__zero_mask_geometry"))
    assert lab["cohort"] == "oct_posthoc" and lab["permissions"] == ("P-FCST",) and "never in a mean" in lab["note"]
    lab = O.labels_of(O.parse_run_id("H5__heat__fno__old_heat__R50__supplied__clean__s1101__zero_mask_geometry_parameter"))
    assert lab["permissions"] == ("P-FCST", "P-PARAM") and lab["method_status"] == "privileged_diagnostic"
    lab = O.labels_of(O.parse_run_id("H5__burgers__fno__old_burgers__FULL__supplied__clean__s1101__zero_mask_geometry_parameter"))
    assert set(lab["permissions"]) == {"P-FCST", "P-PARAM", "P-ORACLE"} and lab["policy"].startswith("full_state")
    lab = O.labels_of(O.parse_run_id("H3__poisson__senseiver__old_poisson__R50__hidden__clean__s1101__zero_mask_geometry"))
    assert lab["method_status"] == "unqualified" and "blocked" in lab["note"]
    lab = O.labels_of(O.parse_run_id("H7__poisson__fno__old_poisson__R50__hidden__clean__s1101__voronoi_mask_geometry"))
    assert "+fill:nearest" in lab["policy"]
    assert O.expected_blocks(O.parse_run_id("H5__heat__fno__old_heat__R50__hidden__clean__s1101__zero_mask_geometry_parameter")) == (
        "h5", ("R50__rep0", "R50__rep1", "R50__rep2"))
    assert O.expected_blocks(O.parse_run_id("H5__burgers__fno__old_burgers__FULL__supplied__clean__s1101__zero_mask_geometry_parameter")) == ("h5", ("FULL",))
    assert O.checkpoint_status(O.parse_run_id("H2__ns__fno__old_ns__R50__hidden__clean__s1101__zero_mask_geometry")) == "purged"
    assert O.checkpoint_status(O.parse_run_id("H2__heat__fno__old_heat__R50__hidden__clean__s1101__zero_mask_geometry")) == "archived"


def test_read_run_keeps_invalid_and_missing_blocks_as_states(tmp_path):
    rid = "H2__poisson__fno__old_poisson__R50__hidden__clean__s1101__zero_mask_geometry"
    _run(tmp_path, rid, invalid=("H__rep0",), missing=("CL__rep0",))
    run = O.read_run(tmp_path / "runs" / rid)
    assert run.state == "completed" and run.checkpoint == "archived"
    st = Counter(b["state"] for b in run.blocks.values())
    assert st == {"ok": 7, "invalid": 1, "missing": 1} and run.blocks["H__rep0"]["reason"] == "non-finite prediction"
    assert len(run.table) == 7 * len(IDS)
    row = run.table.rows[0]
    assert row["cohort"] == "oct_old" and row["permissions"] == ("P-STAT",) and row["method_status"] == "qualified"
    assert row["view"] == "R50__rep0" and row["regime"] == "low" and row["value"] == pytest.approx(0.1)
    stored = read_score_json(tmp_path / "runs" / rid / "eval" / "old9" / "R50__rep0.score.json", run_id=rid, view="R50__rep0")
    assert [r["value"] for r in run.table.rows[:len(IDS)]] == [r["value"] for r in stored.rows]
    d = run.to_dict()
    assert d["rows"] == 28 and "excluded-checkpoint archive" in d["checkpoint_note"]


def test_failed_run_ns_purged_and_posthoc_cohort(tmp_path):
    fid = "H2__heat__deeponet__old_heat__MXF3__hidden__clean__s1102__zero_mask_geometry"
    _run(tmp_path, fid, status="failed_gate", missing=O.OLD9_LABELS)
    run = O.read_run(tmp_path / "runs" / fid)
    assert run.state == "failed" and run.checkpoint == "none" and len(run.table) == 0
    nid = "P2__ns__deeponet__old_ns__H__hidden__clean__s1105__zero_mask_geometry"
    _run(tmp_path, nid)
    ns = O.read_run(tmp_path / "runs" / nid)
    assert ns.checkpoint == "purged" and ns.labels["cohort"] == "oct_posthoc" and ns.table.rows[0]["cohort"] == "oct_posthoc"
    pid = "H2__poisson__fno__old_poisson__R50__hidden__clean__s1101__zero_mask_geometry"
    _run(tmp_path, pid)
    runs = O.read_root(tmp_path)
    assert {r.run_id for r in runs} == {fid, nid, pid}
    t = O.per_record(runs)
    assert sorted(t.source["cohorts"]) == ["oct_old", "oct_posthoc"]
    with pytest.raises(PoolingError):
        t.values()                                       # one table holding two cohorts and many runs is never pooled silently
    with pytest.raises(PoolingError):
        seed_summary({1101: 0.1, 1105: 0.2})             # post-hoc seeds never enter a mean
    s = O.summary(runs)
    assert s["by_state"] == {"failed": 1, "completed": 2} and s["by_checkpoint"] == {"none": 1, "purged": 1, "archived": 1}


def test_development_scores_h0_choice_and_recipe_lock(tmp_path):
    for lr, score in ((1e-3, 0.2), (3e-4, 0.1)):
        rid = "H0dev__darcy__fno__lr%s__s9101" % ("1e-3" if lr == 1e-3 else "3e-4")
        d = tmp_path / "runs" / rid
        d.mkdir(parents=True)
        (d / "completion.json").write_text(json.dumps({"status": "completed"}))
        (d / "dev_eval.json").write_text(json.dumps({"task": rid, "pde": "darcy", "method": "fno", "lr": lr, "seed": 9101, "selection_score": score,
                                                     "views": {v: {"n": 2, "mean": score, "rows": [[IDS[0], score], [IDS[1], score]]} for v in O.MIX3},
                                                     "dev_receipt": {"part": "dev_val"}}))
    recs = [O.read_dev_eval(p) for p in sorted((tmp_path / "runs").glob("H0dev__*/dev_eval.json"))]
    assert O.h0_choice(recs)["learning_rate"] == 3e-4
    run = O.read_run(tmp_path / "runs" / "H0dev__darcy__fno__lr3e-4__s9101")
    assert len(run.table) == 6 and {r["part"] for r in run.table.rows} == {"dev_val"} and run.blocks["R50"]["state"] == "ok"
    with pytest.raises(O.OldDataLayoutError):
        O.h0_choice(recs + [dict(recs[0], pde="poisson")])
    lock = tmp_path / "recipes.lock.json"
    lock.write_text(json.dumps({"recipes": {"darcy/fno": {"learning_rate": 0.0003}, "navier_stokes/deeponet": {"learning_rate": 0.001}}}))
    assert O.read_recipe_lock(lock) == {("darcy", "fno"): 3e-4, ("navier_stokes", "deeponet"): 1e-3}
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"dev_receipt": {"part": "test"}}))
    with pytest.raises(O.OldDataLayoutError):
        O.read_dev_eval(bad)


def test_card_states_why_there_is_no_training_path():
    c = O.card()
    assert "PI decision 7" in c["why_no_executable_path"] and "purged" in c["why_no_executable_path"]
    assert c["ported_elsewhere"]["rule:h0_lr"] == "pdeobs.bench.policies.h0_lr_rule" and c["component"] == "T02"
    assert set(c["packages"]) >= {"H0dev", "H2", "P2", "H3", "H5", "H7"} and set(O.SOURCES) >= {"supp/train.py", "supp/data.py", "supp/masks.py"}


@pytest.mark.skipif(not (OCT and os.path.isdir(os.path.join(OCT or "", "runs"))), reason="PDEOBS_BENCH_OCT_ROOT not set: stored old-data runs skipped")
def test_stored_old_data_blocks_are_read_with_labels():
    runs = O.read_root(OCT)
    assert runs, "no old-data run under PDEOBS_BENCH_OCT_ROOT/runs"
    s = O.summary(runs)
    assert s["by_package"].get("H2", 0) + s["by_package"].get("P2", 0) > 0
    checked = 0
    for r in runs:
        if r.parsed["pde"] == "navier_stokes" and r.state == "completed":
            assert r.checkpoint == "purged"
        if r.parsed["seed"] in (1104, 1105):
            assert r.labels["cohort"] == "oct_posthoc"
        for lab, b in r.blocks.items():
            if b["state"] == "ok" and checked < 50:
                suite = b["suite"]
                stored = read_score_json(Path(OCT) / "runs" / r.run_id / "eval" / suite / (lab + ".score.json"), run_id=r.run_id, view=lab)
                mine = [x for x in r.table.rows if x["view"] == lab]
                assert [x["value"] for x in mine] == [x["value"] for x in stored.rows]
                assert [x["sample_id"] for x in mine] == [x["sample_id"] for x in stored.rows]
                checked += 1
    assert checked > 0
