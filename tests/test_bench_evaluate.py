"""pdeobs.bench inputs, prediction, scoring, per-record tables, statistics and rules (synthetic; no data needed)."""
from __future__ import annotations

import gzip
import inspect
import json

import numpy as np
import pytest

from pdeobs import bench as B
from pdeobs.bench.cli import main
from pdeobs.bench.records import PoolingError
from pdeobs.revision.stats import ParentResamples, paired_difference


def _inputs(n=6, h=16, seed=0, task="recovery"):
    rng = np.random.default_rng(seed)
    field = rng.standard_normal((n, h, h, 1)).astype(np.float32)
    avail = rng.random((n, h, h)) < 0.3
    avail[:, 0, 0] = True
    ids = [f"rev8k-v2/poisson/{('low', 'medium', 'high')[k % 3]}/{3300 + k:05d}/ell0025" for k in range(n)]
    inp = B.FieldInputs(values=np.where(avail[..., None], field, np.nan), available=avail, ids=ids, pde="poisson", task=task,
                        horizon=3 if task == "forecast" else 0)
    return inp, field, ids


def test_predict_is_target_free_and_records_its_inputs():
    assert "targets" not in inspect.signature(B.predict).parameters and "reference" not in inspect.signature(B.predict).parameters
    inp, field, ids = _inputs()
    pred = B.predict(B.zero_fill(), inp)
    assert pred.provenance["reference_used"] is False and pred.provenance["inputs_sha256"] == inp.sha256()
    assert np.array_equal(pred.values, inp.zero_filled())
    with pytest.raises(B.BenchContractError):
        B.predict(B.zero_fill(), B.Targets(values=field, ids=ids))


def test_reference_isolation_another_target_changes_the_score_never_the_prediction():
    inp, field, ids = _inputs()
    p1 = B.predict(B.nearest_fill(), inp)
    s1 = B.score(p1, B.Targets(values=field, ids=ids))
    p2 = B.predict(B.nearest_fill(), inp)
    s2 = B.score(p2, B.Targets(values=field * 2.0 + 1.0, ids=ids))
    assert np.array_equal(p1.values, p2.values)
    assert s1.valid and s2.valid and s1.summaries["error"]["mean"] != s2.summaries["error"]["mean"]


def test_inputs_hide_unavailable_values_and_refuse_non_finite_inputs():
    inp, field, ids = _inputs()
    assert np.isnan(inp.values[~inp.available]).all()
    bad = field.copy()
    bad[0, 0, 0, 0] = np.nan
    with pytest.raises(B.BenchContractError):
        B.FieldInputs(values=bad, available=inp.available, ids=ids)
    with pytest.raises(B.BenchContractError):
        B.FieldInputs(values=field, available=inp.available, ids=ids[:-1] + [ids[0]])     # repeated id


def test_packages_round_trip_and_keep_inputs_and_targets_apart(tmp_path):
    inp, field, ids = _inputs()
    inp.save(tmp_path / "inputs.npz")
    B.Targets(values=field, ids=ids).save(tmp_path / "targets.npz")
    back = B.FieldInputs.load(tmp_path / "inputs.npz")
    assert back.sha256() == inp.sha256()
    with pytest.raises(B.BenchContractError):
        B.FieldInputs.load(tmp_path / "targets.npz")
    with pytest.raises(FileExistsError):
        inp.save(tmp_path / "inputs.npz")


def test_strict_scorer_is_the_revision_scorer_and_refuses_population_changes():
    from pdeobs.revision.scoring import strict_score
    inp, field, ids = _inputs()
    pred = B.predict(B.nearest_fill(), inp)
    rep = B.score(pred, B.Targets(values=field, ids=ids))
    ref = strict_score(ids, pred.values, ids, field.astype(np.float64), ids)       # default: targets upcast to float64
    assert rep.summaries["error"]["mean"] == ref["mean"]
    assert [rep.per_record[i]["error"] for i in ids] == [e for _, e in ref["per_record"]]
    given = B.score(pred, B.Targets(values=field, ids=ids), targets_dtype="as_given")
    ref32 = strict_score(ids, pred.values, ids, field, ids)                           # opt-in: the float32 targets as given
    assert [given.per_record[i]["error"] for i in ids] == [e for _, e in ref32["per_record"]]
    assert rep.summaries["arithmetic"]["targets_scored_as"] == "float64" and given.summaries["arithmetic"]["targets_scored_as"] == "float32"
    with pytest.raises(B.BenchContractError):
        B.score(pred, B.Targets(values=field, ids=ids), targets_dtype="float16")
    assert B.score(pred, B.Targets(values=field, ids=ids), expected_ids=ids + ["extra"]).status == "invalid"
    pred.values[1, 2, 2, 0] = np.inf
    bad = B.score(pred, B.Targets(values=field, ids=ids))
    assert bad.status == "invalid" and "non-finite" in bad.reason


def _october_strict(pred32, target32):
    """The rev8k-strict-v1 arithmetic of the October evaluation blocks, written out: float32 predictions read back from the
    block file and upcast (rev8k evalblock strict_score), float32 dataset targets upcast by target.double() (target_arrays)."""
    p = np.asarray(pred32).astype(np.float64)
    t = np.asarray(target32, dtype=np.float32).astype(np.float64)
    n = len(p)
    num = np.sqrt(((p - t) ** 2).reshape(n, -1).sum(1))
    den = np.maximum(np.sqrt((t ** 2).reshape(n, -1).sum(1)), 1e-12)
    return num / den


def test_rev8k_strict_default_reproduces_the_october_block_arithmetic_bit_for_bit():
    rng = np.random.default_rng(11)
    n = 12
    t32 = (rng.standard_normal((n, 1, 64, 64)) * 3.0).astype(np.float32)
    p32 = (t32 + (0.05 * rng.standard_normal(t32.shape)).astype(np.float32)).astype(np.float32)
    ids = ["rev8k-v2/poisson/low/%05d/ell009" % (3300 + k) for k in range(n)]
    pred = B.Prediction(values=p32, ids=ids, provenance={"reference_used": False})
    rep = B.score(pred, B.Targets(values=t32, ids=ids))
    want = _october_strict(p32, t32)
    assert [rep.per_record[i]["error"] for i in ids] == [float(x) for x in want]          # bitwise, not approximately
    assert rep.summaries["error"]["mean"] == float(want.mean())
    as_given = B.score(pred, B.Targets(values=t32, ids=ids), targets_dtype="as_given")
    d = max(abs(as_given.per_record[i]["error"] - rep.per_record[i]["error"]) / rep.per_record[i]["error"] for i in ids)
    assert d < 1e-5                                   # float32 accumulation of ||t||: a rounding-level difference only


def test_read_score_json_reads_both_stored_layouts_exactly(tmp_path):
    vals = [0.025461523011700276, 0.6350698715134039, 0.1, 3.0000000000000004]
    ids = ["rev8k-v2/poisson/%s/%05d/ell009" % (g, 3300 + k) for k, g in enumerate(("low", "medium", "high", "low"))]
    two = {"valid": True, "scorer_version": "rev8k-strict-v1", "per_record": [[i, v] for i, v in zip(ids, vals)]}
    three = {"valid": True, "scorer_version": "rev8k-strict-v1", "per_record": [[i, v, i.split("/")[2]] for i, v in zip(ids, vals)]}
    (tmp_path / "two.score.json").write_text(json.dumps(two), encoding="utf-8")
    (tmp_path / "three.score.json").write_text(json.dumps(three), encoding="utf-8")
    t2 = B.read_score_json(tmp_path / "two.score.json", run_id="r", view="U256__rep0")
    t3 = B.read_score_json(tmp_path / "three.score.json", run_id="r", view="U256__rep0")
    stored = json.loads((tmp_path / "three.score.json").read_text(encoding="utf-8"))["per_record"]
    assert [r["sample_id"] for r in t3.rows] == ids                      # stored order
    assert [r["value"] for r in t3.rows] == [e for _, e, _ in stored]   # exactly the stored values
    assert [r["regime"] for r in t3.rows] == ["low", "medium", "high", "low"]
    assert [r["value"] for r in t2.rows] == vals and all(r["regime"] is None for r in t2.rows)
    assert t3.values() == dict(zip(ids, vals))
    (tmp_path / "bad.score.json").write_text(json.dumps(dict(three, per_record=[[ids[0], 0.1, "low", "x"]])), encoding="utf-8")
    with pytest.raises(ValueError):
        B.read_score_json(tmp_path / "bad.score.json", run_id="r", view="U256__rep0")
    (tmp_path / "invalid.score.json").write_text(json.dumps({"valid": False, "reason": "id mismatch"}), encoding="utf-8")
    with pytest.raises(ValueError):
        B.read_score_json(tmp_path / "invalid.score.json", run_id="r", view="U256__rep0")


def test_forecast_scorer_counts_failures_and_keeps_them():
    rng = np.random.default_rng(3)
    t = rng.standard_normal((5, 3, 8, 8, 1))
    p = t + 0.1 * rng.standard_normal(t.shape)
    p[2, 1, 3, 3, 0] = np.nan
    ids = [f"r{k}" for k in range(5)]
    pred = B.Prediction(values=p.astype(np.float32), ids=ids, task="forecast", provenance={"reference_used": False})
    rep = B.score(pred, B.Targets(values=t, ids=ids, task="forecast"), scorer="pf5_joint_h3")
    assert rep.valid and rep.n == 5 and rep.n_nonfinite == 1 and rep.per_record["r2"]["joint"] is None
    pp = p.astype(np.float32).astype(np.float64)
    k = 0
    e = np.linalg.norm((pp[k] - t[k]).ravel()) / np.linalg.norm(t[k].ravel())
    assert abs(rep.per_record["r0"]["joint"] - e) < 1e-12
    h1 = np.linalg.norm((pp[k, 0] - t[k, 0]).ravel()) / np.linalg.norm(t[k, 0].ravel())
    assert abs(rep.per_record["r0"]["h1"] - h1) < 1e-12
    assert rep.summaries["joint"]["n"] == 4


def test_stationary_split_adds_up_and_refuses_forecasts_and_noise():
    inp, field, ids = _inputs()
    pred = B.predict(B.nearest_fill(), inp)
    rep = B.score(pred, B.Targets(values=field, ids=ids), scorer="rev8k_stationary_1")
    for i in ids:
        r = rep.per_record[i]
        assert abs(r["raw"] ** 2 - r["observed"] ** 2 - r["hidden"] ** 2) < 1e-10
        assert r["observed"] < 1e-6                                   # the fill keeps the observed values
    noisy = B.Prediction(values=pred.values, ids=ids, available=pred.available,
                         provenance={"reference_used": False, "perturbation": {"noise": {"level": 0.01}}})
    with pytest.raises(B.BenchContractError):
        B.score(noisy, B.Targets(values=field, ids=ids), scorer="rev8k_stationary_1")


def test_cli_score_equals_the_api(tmp_path):
    inp, field, ids = _inputs()
    pred = B.predict(B.nearest_fill(), inp)
    pred.save(tmp_path / "pred.npz")
    B.Targets(values=field, ids=ids).save(tmp_path / "t.npz")
    assert main(["score", "--prediction", str(tmp_path / "pred.npz"), "--targets", str(tmp_path / "t.npz"), "--out", str(tmp_path / "s.json")]) == 0
    cli = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    api = B.score(B.Prediction.load(tmp_path / "pred.npz"), B.Targets(values=field, ids=ids))
    assert cli["per_record"] == {k: dict(v) for k, v in api.per_record.items()}
    assert main(["score", "--prediction", str(tmp_path / "pred.npz"), "--targets", str(tmp_path / "t.npz"), "--targets-dtype", "as_given",
                 "--out", str(tmp_path / "s32.json")]) == 0
    cli32 = json.loads((tmp_path / "s32.json").read_text(encoding="utf-8"))
    api32 = B.score(B.Prediction.load(tmp_path / "pred.npz"), B.Targets(values=field, ids=ids), targets_dtype="as_given")
    assert cli32["per_record"] == {k: dict(v) for k, v in api32.per_record.items()}
    with pytest.raises(SystemExit):                                  # results are never overwritten
        main(["score", "--prediction", str(tmp_path / "pred.npz"), "--targets", str(tmp_path / "t.npz"), "--out", str(tmp_path / "s.json")])


def test_per_record_tables_readers_and_labels(tmp_path):
    p = tmp_path / "v2eval7.csv.gz"
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        fh.write("run_id,view,sample_id,error\n")
        for k in range(4):
            fh.write(f"V4C__poisson__ell0025__fno__U256__s1101,U256__rep0,id{k},{0.1 * (k + 1)}\n")
            fh.write(f"V4C__poisson__ell0025__fno__C256__s1101,U256__rep0,id{k},\n")
    t = B.read_october_per_record(p)
    a = t.filter(run_id="V4C__poisson__ell0025__fno__U256__s1101")
    assert a.values() == {f"id{k}": pytest.approx(0.1 * (k + 1)) for k in range(4)}
    assert a.distinct("seed") == [1101] and a.distinct("cohort") == ["V4C"]
    b = t.filter(run_id="V4C__poisson__ell0025__fno__C256__s1101")
    assert all(r["status"] == "failed" for r in b.rows)            # an empty error is a failure, kept
    with pytest.raises(PoolingError):
        t.values()                                                   # two runs: refuse
    t.write(tmp_path / "bench.csv.gz")
    back = B.read_table(tmp_path / "bench.csv.gz")
    assert len(back) == len(t) and back.filter(run_id=a.rows[0]["run_id"]).values() == a.values()
    g = tmp_path / "per_identity_heat.jsonl.gz"
    with gzip.open(g, "wt", encoding="utf-8") as fh:
        for k in range(3):
            fh.write(json.dumps({"model": "heat/fno/random_50pct", "test_view": "random_65pct", "identity": f"i{k}", "rel_l2_joint": 0.2,
                                 "rel_l2_by_horizon": [0.1, 0.2, 0.3]}) + "\n")
    gt = B.per_record(g, horizons=True)
    assert len(gt) == 12 and gt.filter(metric="rel_l2_h3").values() == {f"i{k}": 0.3 for k in range(3)}


def _table(cohort, values, run="r", status=None):
    t = B.PerRecordTable()
    for sid, v in values.items():
        t.add(run_id=run, cohort=cohort, view="U256", sample_id=sid, metric="rel_l2", value=v, part="test", method_status=status)
    return t


def test_resamples_and_paired_equal_the_revision_engine():
    ids = [f"rev8k-v2/poisson/{g}/{k:05d}/ell0025" for g in ("low", "medium", "high") for k in range(20)]
    reg = {i: i.split("/")[2] for i in ids}
    res = B.resamples(ids, reg, preset_key="st5_frozen")
    ref = ParentResamples(ids, reg, boot=10000, seed=20261110)
    assert np.array_equal(res.R, ref.R)
    rng = np.random.default_rng(5)
    va = {i: float(x) for i, x in zip(ids, rng.random(len(ids)))}
    vb = {i: float(x) for i, x in zip(ids, rng.random(len(ids)))}
    got = B.paired(_table("oct_v4", va), _table("oct_v4", vb), res)
    want = paired_difference(ref, ref.vector(va), ref.vector(vb))
    assert got["mean_diff"] == want["mean_diff"] and got["ci95"] == want["ci95"]
    with pytest.raises(ValueError):
        B.resamples(ids, reg, preset_key="oct_t7")                  # B and seed come from the T7 task file


def test_cohort_pooling_and_diagnostic_ranking_are_refused():
    ids = [f"p{k}" for k in range(12)]
    res = B.resamples(ids, None, boot=100, seed=0)
    v = {i: 0.1 for i in ids}
    with pytest.raises(PoolingError):
        B.paired(_table("oct_v4", v), _table("x5", v), res)
    assert B.paired(_table("oct_v4", v), _table("x5", v), res, allow_cross_cohort=True)["n"] == 12
    with pytest.raises(PoolingError):
        B.rank({"diag:true_u0_fullstate": (0.01, {"cohort": "pf5"}), "method:pdefind_hybrid": (0.1, {"cohort": "pf5"})})
    with pytest.raises(PoolingError):
        B.rank({"a": (0.1, {"cohort": "pf5"}), "b": (0.2, {"cohort": "x5"})})
    assert [k for k, _ in B.rank({"a": (0.2, {"cohort": "x5"}), "b": (0.1, {"cohort": "x5"})})] == ["b", "a"]
    with pytest.raises(PoolingError):
        B.seed_summary({1101: 0.1, 1102: 0.2, 1104: 0.3})          # post-hoc seeds never enter a mean
    s = B.seed_summary({1101: 0.1, 1102: 0.2, 1103: 0.3})
    assert abs(s["mean"] - 0.2) < 1e-15 and abs(s["sd"] - 0.1) < 1e-12


def test_pf5_paired_is_the_campaign_rule():
    rng = np.random.default_rng(2)
    ids = [f"r{k:03d}" for k in range(30)]
    a = {i: float(x) for i, x in zip(ids, rng.random(30))}
    b = {i: a[i] + 0.05 + 0.01 * float(z) for i, z in zip(ids, rng.standard_normal(30))}
    reg = {i: ("low", "medium", "high")[k % 3] for k, i in enumerate(ids)}
    out = B.pf5_paired(a, b, reg)
    assert out["n"] == 30 and out["delta"] == float(np.mean([b[i] - a[i] for i in sorted(ids)])) and out["lo"] < out["delta"] < out["hi"]
    assert B.pf5_paired({i: a[i] for i in ids[:9]}, b, reg) is None
    a2 = dict(a)
    a2[ids[0]] = float("nan")
    assert B.pf5_paired(a2, b, reg)["n"] == 29


def test_frozen_rules_are_write_once_and_tamper_evident(tmp_path):
    fr = B.freeze("comparisons", {"pairs": [["a", "b"]], "boot": 2000}, tmp_path / "frozen.json", before="before any test score is read")
    assert B.require_frozen(tmp_path / "frozen.json", sha=fr.sha256).sha256 == fr.sha256
    with pytest.raises(FileExistsError):
        B.freeze("comparisons", {"pairs": []}, tmp_path / "frozen.json", before="x")
    with pytest.raises(ValueError):
        B.freeze("comparisons", {}, tmp_path / "other.json", before="  ")
    d = json.loads((tmp_path / "frozen.json").read_text(encoding="utf-8"))
    d["rule"]["boot"] = 10
    (tmp_path / "tampered.json").write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValueError):
        B.require_frozen(tmp_path / "tampered.json")
    with pytest.raises(FileNotFoundError):
        B.require_frozen(tmp_path / "missing.json")
    B.write_once_json(tmp_path / "status.live.json", {"a": 1})
    B.write_once_json(tmp_path / "status.live.json", {"a": 2})       # status files may be rewritten
    with pytest.raises(FileExistsError):
        B.write_once_json(tmp_path / "frozen.json", {})


def test_selection_rules_refuse_evaluation_populations():
    for bad in ("test", "confirm", "ood", "test_in", "test_out"):
        with pytest.raises(B.PopulationError):
            B.check_selection_population(bad)
        with pytest.raises(B.PopulationError):
            B.SelectionRule("rule:h0_lr", (3e-4, 1e-3), "dev error", "prefer:0.001", bad)
    rule = B.SelectionRule("rule:h0_lr", (3e-4, 1e-3), "dev error", "prefer:0.001", "dev_val")
    assert B.select(rule, {3e-4: 0.2, 1e-3: 0.2}, population="dev_val")["selected"] == 1e-3     # an exact tie keeps 1e-3
    assert B.select(rule, {3e-4: 0.1, 1e-3: 0.2}, population="dev_val")["selected"] == 3e-4
    with pytest.raises(B.PopulationError):
        B.select(rule, {3e-4: 0.1, 1e-3: 0.2}, population="test")


def test_scrub_removes_hosts_accounts_and_paths():
    rec = {"host": "login1", "path": "/lustre/cluster/scratch/someone/x.json", "note": "ran on D:/work/y", "n": 3}
    out = B.scrub(rec)
    assert out["host"] == "<scrubbed>" and "<path>" in out["path"] and "/lustre" not in json.dumps(out) and out["n"] == 3
