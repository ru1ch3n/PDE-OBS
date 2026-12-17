"""pdeobs.bench.health: health checks and the failure policy (component T09).

Synthetic tests (no data, no torch): the Trainer's monitors replayed on constructed failing and healthy series (sustained
loss spike, constant-output collapse, sustained large gradient, non-finite values, insufficient validation improvement,
the policies off / record / fail), the campaign completion gate, the STATIC-5 pathology detectors on constructed outputs,
the population statistics and the failure ledger. Data tests: PDEOBS_OCT_ROOT (the October campaign root with
runs/<run id>/{history.json, health.json, identity.json, completion.json}) re-derives the stored completion verdicts (T0);
PDEOBS_BENCH_REX_RESULTS (the expansion results root with static5/aggregate/<tag>/{aggregate.json, flags.csv,
per_record/*.csv.gz}) recomputes the stored pathology flags (T0). Skips are not passes."""
from __future__ import annotations

import csv
import glob
import gzip
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from pdeobs.bench import health as H


def test_thresholds_are_the_trainer_defaults_and_are_validated():
    t = H.thresholds()
    assert (t["loss_spike_ratio"], t["loss_spike_consecutive_windows"], t["loss_spike_scope"]) == (10.0, 3, "batch")
    assert (t["gradient_norm_warning"], t["gradient_warning_consecutive_windows"], t["gradient_warning_fatal"]) == (1000.0, 3, True)
    assert (t["output_std_ratio_collapse_max"], t["collapse_consecutive_windows"], t["health_policy"]) == (1.0e-4, 100, "record")
    s = H.thresholds({"health_policy": "fail", "loss_spike_scope": "epoch", "collapse_consecutive_windows": 20, "learning_rate": 1e-3})
    assert s["health_policy"] == "fail" and s["collapse_consecutive_windows"] == 20 and set(s["_overridden"]) == {"health_policy", "loss_spike_scope",
                                                                                                                  "collapse_consecutive_windows"}
    with pytest.raises(ValueError):
        H.thresholds({"health_policy": "ignore"})
    with pytest.raises(ValueError):
        H.thresholds({"loss_spike_ratio": 1.0})


def test_sustained_loss_spike_on_constructed_series():
    m = H.HealthMonitor()
    for v in [1.0] * 5 + [20.0, 20.0, 20.0]:
        m.batch(loss=v)
    assert len(m.health_events) == 1
    e = m.health_events[0]
    assert (e["kind"], e["loss"], e["trailing_median"], e["ratio"], e["optimizer_step"]) == ("sustained_loss_spike", 20.0, 1.0, 20.0, 7)
    healthy = H.HealthMonitor()
    for v in [1.0, 1.2, 0.9, 5.0, 1.1, 9.9, 1.0, 1.05]:           # isolated jumps, never three spikes in a row
        healthy.batch(loss=v)
    assert healthy.health_events == []
    ep = H.HealthMonitor({"loss_spike_scope": "epoch"})
    for k, v in enumerate([2.0, 1.5, 1.0, 30.0, 31.0, 32.0]):
        ep.batch(loss=v)                                          # batch values do not count under epoch scope
        ep.epoch(v, k + 1)
    assert [e["kind"] for e in ep.health_events] == ["sustained_loss_spike"] and ep.health_events[0]["epoch"] == 6
    # medians of the trailing window at epochs 4, 5, 6: 1.5, 1.75, 2.0 -> three spikes in a row, the event at epoch 6
    rep = H.replay_epoch_losses([2.0, 1.5, 1.0, 30.0, 31.0, 32.0], {"loss_spike_scope": "epoch"})
    assert len(rep["events"]) == 1 and rep["events"][0]["trailing_median"] == 2.0 and rep["events"][0]["ratio"] == 16.0
    with pytest.raises(ValueError):
        H.replay_epoch_losses([1.0, 2.0])                         # batch scope: per-batch values are not stored


def test_constant_output_collapse_and_the_target_floor():
    m = H.HealthMonitor({"collapse_consecutive_windows": 20})
    for k in range(19):
        m.batch(loss=1.0, target_std=1.0, prediction_std=1e-5)
    m.batch(loss=1.0, target_std=1e-13, prediction_std=1e-5)      # target std <= 1e-12: skipped, the counter is kept
    assert m.health_events == []
    m.batch(loss=1.0, target_std=1.0, prediction_std=5e-5)
    assert [(e["kind"], e["output_std_ratio"]) for e in m.health_events] == [("constant_output_collapse", 5e-5)]
    s = m.epoch(1.0, 1)
    assert s["output_std_ratio_min"] == 1e-5 and s["pathology_event_count"] == 1
    ok = H.HealthMonitor({"collapse_consecutive_windows": 3})
    for r in (1e-5, 1e-5, 0.5, 1e-5, 1e-5, 0.9):                   # a healthy batch resets the window
        ok.batch(loss=1.0, target_std=1.0, prediction_std=r)
    assert ok.health_events == []
    assert H.std_ratio(np.zeros(5), np.zeros(5)) is None and H.std_ratio(np.array([0.0, 2.0]), np.array([0.0, 1.0])) == 2.0


def test_gradient_pathology_nonfinite_values_and_policies():
    m = H.HealthMonitor()
    for g in (2000.0, 1500.0, 999.0, 2000.0, 3000.0, 4000.0):
        m.batch(loss=1.0, preclip_norm=g)
    assert [(e["kind"], e["preclip_gradient_norm"], e["optimizer_step"], e["postclip_guard"]) for e in m.health_events] == [
        ("sustained_large_gradient", 4000.0, 5, 1.0)]
    assert m.epoch(1.0, 1)["gradient_warning_steps"] == 5
    w = H.HealthMonitor({"gradient_warning_fatal": False})
    for g in (2000.0,) * 3:
        w.batch(loss=1.0, preclip_norm=g)
    assert w.health_events == [] and [x["kind"] for x in w.health_warnings] == ["sustained_large_gradient"]
    for kw, msg in (({"loss": float("nan")}, "Non-finite data loss"), ({"loss": 1.0, "physics_loss": float("inf")}, "Non-finite physics loss"),
                    ({"loss": 1.0, "nonfinite_gradients": 3}, "Non-finite gradients encountered: 3 values"),
                    ({"loss": 1.0, "nonfinite_postclip": 1}, "Non-finite post-clip"), ({"loss": 1.0, "nonfinite_parameters": 2}, "Non-finite parameters")):
        with pytest.raises(FloatingPointError, match=msg):
            H.HealthMonitor().batch(**kw)
    f = H.HealthMonitor({"health_policy": "fail"})
    with pytest.raises(H.TrainingPathology, match="training pathology: sustained_loss_spike"):
        for v in [1.0] * 5 + [20.0] * 3:
            f.batch(loss=v)
    assert isinstance(H.TrainingPathology("x"), RuntimeError) and len(f.health_events) == 1
    off = H.HealthMonitor({"health_policy": "off"})
    for v in [1.0] * 5 + [20.0] * 3:
        off.batch(loss=v, preclip_norm=5000.0)
    assert off.health_events == [] and off.health_warnings == [] and off.optimizer_steps == 8
    v = H.HealthMonitor({"validation_improvement_min_fraction": 0.5})
    v.fit_end([{"val_loss": 1.0}, {"val_loss": 0.8}], best_metric=0.8)
    assert [(e["kind"], round(e["improvement_fraction"], 12)) for e in v.health_events] == [("insufficient_validation_improvement", 0.2)]
    H.HealthMonitor().fit_end([{"val_loss": 1.0}], best_metric=0.1)       # no fraction configured: never an event


def test_completion_gate_on_constructed_histories():
    hist = [{"epoch": k + 1, "train_loss": 0.5 / (k + 1)} for k in range(250)]
    # P6 (N 1,800, 9,000 draws per epoch, batch 4): ceil(9000 / 4) x 250 = 562,500 steps; V4P6 batch 8: 281,250
    assert H.expected_optimizer_steps(epochs=250, batch_size=4, records_per_epoch=9000, train_records=1800) == 562500
    assert H.expected_optimizer_steps(epochs=250, batch_size=8, records_per_epoch=9000) == 281250
    assert H.expected_optimizer_steps(epochs=3, batch_size=4, train_records=10) == 9
    ok = H.completion_gate(hist, epochs=250, optimizer_steps=562500, batch_size=4, records_per_epoch=9000)
    assert ok["status"] == "completed" and ok["accepted"] and all(ok["checks"].values())
    for kw, failed in ((dict(optimizer_steps=562499), "optimizer_steps"), (dict(health_events=[{"kind": "sustained_large_gradient"}]), "no_health_event")):
        r = H.completion_gate(hist, **dict(dict(epochs=250, optimizer_steps=562500, batch_size=4, records_per_epoch=9000), **kw))
        assert r["status"] == "failed_gate" and not r["accepted"] and not r["checks"][failed]
    short = H.completion_gate(hist[:-1], epochs=250, optimizer_steps=562500, batch_size=4, records_per_epoch=9000)
    assert not short["checks"]["epochs"] and short["status"] == "failed_gate"
    bad = [dict(r) for r in hist]
    bad[10]["train_loss"] = float("nan")
    assert not H.completion_gate(bad, epochs=250, optimizer_steps=562500, batch_size=4, records_per_epoch=9000)["checks"]["finite_losses"]
    bad[10]["train_loss"] = None                                  # a non-finite value written as null stays a failure
    assert H.completion_gate(bad, epochs=250, optimizer_steps=562500, batch_size=4, records_per_epoch=9000)["status"] == "failed_gate"
    with pytest.raises(ValueError):
        H.expected_optimizer_steps(epochs=1, batch_size=4)


def test_check_stored_run_on_a_constructed_run_directory(tmp_path):
    d = tmp_path / "runs" / "P6__darcy__ell0025__fno__MXR3_K256__N1800__s1101"
    d.mkdir(parents=True)
    hist = [{"epoch": k + 1, "train_loss": 0.1} for k in range(5)]
    (d / "history.json").write_text(json.dumps({"status": "completed", "history": hist}))
    (d / "identity.json").write_text(json.dumps({"task": {"batch_size": 4, "records_per_epoch": 40}, "epochs": 5, "train_records": 18}))
    (d / "health.json").write_text(json.dumps({"status": "completed", "accepted": True, "events": [], "warnings": [], "epochs_completed": 5,
                                               "optimizer_steps": 50, "expected_optimizer_steps": 50}))
    (d / "completion.json").write_text(json.dumps({"status": "completed"}))
    rec = H.check_stored_run(d)
    assert rec["pass"] and rec["recomputed"]["expected_optimizer_steps"] == 50 and rec["class"] == "T0"
    (d / "health.json").write_text(json.dumps({"status": "completed", "accepted": True, "events": [], "epochs_completed": 5,
                                               "optimizer_steps": 49, "expected_optimizer_steps": 50}))
    assert not H.check_stored_run(d)["pass"]                       # a gate the stored verdict passed wrongly is reported
    assert H.check_stored_run(tmp_path / "missing")["status"] == "not_found"


def views7(base):
    return {v: list(base) for v in H.VIEWS_V2}


def test_pathology_detectors_on_constructed_outputs():
    base = [0.1, 0.2, 0.3]
    inv = H.detect(views7(base), H.own_views("PM", "U256"), {})
    assert inv == [["input_independent_output", {"max_cross_view_spread": 0.0, "views": 7}]]
    near = {v: [x + k * 1e-5 for x in (0.2, 0.3, 0.4)] for k, v in enumerate(H.VIEWS_V2)}
    got = H.detect(near, (), {})
    assert [f for f, _ in got] == ["near_constant_output"] and abs(got[0][1]["view_mean_relative_spread"] - 6e-5 / 0.30003) < 1e-12
    big = {v: [0.1 + 0.05 * k] * 3 for k, v in enumerate(H.VIEWS_V2)}
    big["U256"] = [2.5, 2.7, 2.9]
    flags = H.detect(big, H.own_views("PM", "U256"), {"U256": 0.9})
    assert [f for f, _ in flags] == ["own_view_error_at_least_1", "own_view_worse_than_training_mean"]
    assert flags[0][1] == {"view": "U256", "mean": float(np.mean([2.5, 2.7, 2.9]))}
    mix = H.detect(big, H.own_views("PM", "MIX"), {"U256": 5.0, "C256": 0.1, "L256": None})
    assert [(f, d["view"]) for f, d in mix] == [("own_view_error_at_least_1", "U256"), ("own_view_worse_than_training_mean", "C256")]
    healthy = {v: [0.1 + 0.05 * k, 0.2 + 0.05 * k] for k, v in enumerate(H.VIEWS_V2)}
    assert H.detect(healthy, H.own_views("PM", "MIX"), {v: 0.9 for v in H.VIEWS_V2}) == []
    few = {v: list(base) for v in H.VIEWS_V2[:4]}
    assert H.detect(few, (), {}) == []                            # fewer than 5 views: no cross-view flag
    nan = views7(base)
    nan["U256"] = [float("nan"), 0.2, 0.3]
    assert H.detect(nan, ("U256",), {"U256": 0.0}) == []          # non-finite arrays: no flag (the failure is counted elsewhere)
    assert H.own_views("RPB", "MIX") == ("U256", "C256") and H.protocol("RPB", "MIX") == "MXR2_K256" and H.protocol("PR", "MIX") == "MXR3_K256"


def test_detect_run_population_order_and_train_mean_vectors():
    ids = ["a", "b", "c"]
    errs = {v: {"c": 0.3, "a": 0.1, "b": 0.2} for v in H.VIEWS_V2}
    flags = H.detect_run(errs, ids, setting="DR", policy="U256", train_mean={"U256": {"a": 0.0, "b": 0.1, "c": 0.2}})
    assert [f for f, _ in flags] == ["input_independent_output", "own_view_worse_than_training_mean"]
    assert flags[1][1]["train_mean"] == pytest.approx(0.1, abs=1e-15)
    errs["C256"] = {"a": 0.1, "b": 0.2}                            # a block with other ids is absent (as a dropped block)
    assert [f for f, _ in H.detect_run(errs, ids, setting="DR", policy="U256", train_mean={})] == ["input_independent_output"]
    kp = H.known_pathologies({"P5__darcy__ell009__cno_classic__U256__s1101": ["own_view_error_at_least_1"]},
                             evaluated=["P5__darcy__ell009__cno_classic__U256__s1101"])
    assert len(kp) == len(H.KNOWN_PATHOLOGIES) == 5
    assert [k["all_expected_detected"] for k in kp] == [False, False, False, True, False] and kp[3]["evaluated"]


def test_failure_policy_counts_and_never_replaces():
    st = H.population_stats([0.1, float("nan"), 0.3])
    assert st == {"n": 3, "n_nonfinite": 1, "mean": None, "median": None, "p90": None, "max": None, "mean_finite_subset": 0.2}
    ok = H.population_stats([0.1, 0.2, 0.3, 0.4])
    assert ok["mean"] == pytest.approx(0.25, abs=1e-15) and ok["n_nonfinite"] == 0 and ok["mean_finite_subset"] is None and ok["max"] == 0.4
    led = H.FailureLedger()
    led.add("training_failed", setting="RPB", arm="Voronoi-CNN|U256", seed=1101, run_id="RPB__poisson__rpb__voronoi_cnn__U256__s1101",
            detail="sustained_large_gradient")
    led.add("pathology_flag", setting="DR", split="test", run_id="V4C__darcy__ell0025__senseiver__MXR3_K256__s1101", detail="input_independent_output")
    led.add("pathology_flag", setting="DM", split="test", run_id="P5__darcy__ell009__cno_classic__U256__s1101", detail="own_view_error_at_least_1")
    assert len(led) == 3 and led.counts() == {"training_failed": 1, "pathology_flag": 2}
    assert led.to_dicts()[0]["kind"] == "training_failed" and tuple(led.to_dicts()[0]) == H.FAILURE_COLUMNS
    d = H.describe()
    assert d["component"] == "T09" and "never replaced" in d["failure_policy"]["keep"] and len(d["known_pathologies"]) == 5


@pytest.mark.skipif(not os.environ.get("PDEOBS_OCT_ROOT"), reason="PDEOBS_OCT_ROOT not set: stored completion verdicts not replayed")
def test_data_stored_completion_verdicts_rederive():
    """T09 receipt sample (T0): the completion gate of up to 12 stored October runs (sha256 order of the run ids)."""
    import hashlib
    runs = [p for p in glob.glob(os.path.join(os.environ["PDEOBS_OCT_ROOT"], "runs", "*", "health.json"))]
    runs = sorted(runs, key=lambda p: hashlib.sha256(Path(p).parent.name.encode()).hexdigest())[:12]
    if not runs:
        pytest.skip("no runs/<id>/health.json under PDEOBS_OCT_ROOT")
    for p in runs:
        rec = H.check_stored_run(Path(p).parent)
        assert rec["pass"], rec


@pytest.mark.skipif(not os.environ.get("PDEOBS_BENCH_REX_RESULTS"), reason="PDEOBS_BENCH_REX_RESULTS not set: STATIC-5 flags not replayed")
def test_data_static5_flags_recompute_from_the_stored_per_record_tables():
    """T09 receipt (T0): the flags of the stored STATIC-5 aggregate recomputed from its own per-record tables."""
    aggs = sorted(glob.glob(os.path.join(os.environ["PDEOBS_BENCH_REX_RESULTS"], "static5", "aggregate", "*", "aggregate.json")))
    if not aggs:
        pytest.skip("no static5/aggregate/<tag>/aggregate.json")
    d = Path(aggs[-1]).parent
    stored = defaultdict(set)
    with open(d / "flags.csv", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            stored[(r["setting"], r["arm"], r["seed"])].add(r["flag"])
    got = defaultdict(set)
    for f in sorted((d / "per_record").glob("*__test.csv.gz")):
        rows = defaultdict(dict)
        tm = defaultdict(dict)
        setting = None
        with gzip.open(f, "rt", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                setting = r["setting"]
                if r["arm"] == "classical|train_mean":
                    tm[r["view"]][r["sample_id"]] = float(r["error"])
                elif not r["arm"].startswith("classical|"):
                    rows[(r["arm"], r["seed"])].setdefault(r["view"], {})[r["sample_id"]] = float(r["error"])
        if setting is None:
            continue
        pop = sorted({s for v in tm.values() for s in v}) or sorted({s for e in rows.values() for v in e.values() for s in v})
        for (arm, seed), errs in rows.items():
            # non-finite records stay in: detect itself skips the cross-view test and non-finite own views (counted as failures)
            for flag, _ in H.detect_run(errs, pop, setting=setting, policy=arm.split("|")[-1], train_mean={v: tm.get(v) for v in H.SETTING_VIEWS[setting]}):
                got[(setting, arm, seed)].add(flag)
    mine = {k: sorted(v) for k, v in got.items() if v}
    theirs = {k: sorted(v) for k, v in stored.items()}
    assert mine == theirs, {"only_bench": sorted(set(mine) - set(theirs))[:5], "only_stored": sorted(set(theirs) - set(mine))[:5],
                            "different": [k for k in set(mine) & set(theirs) if mine[k] != theirs[k]][:5]}
