"""pdeobs.bench.policies_x5 (component T07): the STATIC-5 screen chooser, the formal X5S tasks, the X5F nearest-fill arms, the
FORECAST-5 2-D CNO H0 rule, the RINO x5B plan and recipe rule, the SDIFT fc5 T choice (synthetic run tables; no data).

Gated tests (they skip cleanly; skips are not passes):
  PDEOBS_REX_CODE + PDEOBS_REBUTTAL_CODE   the rex / reb bundles: the ported rules equal rex.sdift_fc5 / rex.rino_qual in a separate
                                           process (bench.adapters.campaign; class T0, identical values)
  PDEOBS_BENCH_ST5_ROOT                    the STATIC-5 training root (runs/X5dev__* screens, runs/X5S__* formal runs): the chooser
                                           reproduces the stored formal variants (identity.json v4_variant / recipe_source)
  PDEOBS_BENCH_FC5_ROOT                    the FORECAST-5 training root (runs/X5dev__<family>__cno__lr*__s9101, runs/X5__*__cno__*):
                                           the H0 choice reproduces the formal learning rate
  PDEOBS_BENCH_REX_RESULTS                 the expansion results root (stageA_sdift/forecast5/<family>/dev/, s6 kappa_up.json): the
                                           SDIFT T choice reproduces every stored choice.json"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest

from pdeobs.bench import policies_x5 as T
from pdeobs.bench.analyses import x5_static5 as S5
from pdeobs.bench.rules import SelectionRule

REX = os.environ.get("PDEOBS_REX_CODE")
REB = os.environ.get("PDEOBS_REBUTTAL_CODE")
needs_rex = pytest.mark.skipif(not (REX and REB and os.path.isdir(REX) and os.path.isdir(REB)),
                               reason="PDEOBS_REX_CODE / PDEOBS_REBUTTAL_CODE not set: rex bridge checks skipped")
ST5 = os.environ.get("PDEOBS_BENCH_ST5_ROOT")
FC5 = os.environ.get("PDEOBS_BENCH_FC5_ROOT")
REXR = os.environ.get("PDEOBS_BENCH_REX_RESULTS")


def _s(score, state="completed"):
    return {"state": state, "selection_score": score}


# ------------------------------------------------------------------------------------------------ STATIC-5 screens
def test_screen_plan_ids_and_adapter_grid():
    rows = T.screen_plan()
    assert len(rows) == 15 and len({r["run_id"] for r in rows}) == 15
    assert T.screen_run_id("PR", "CNO", "n1") == "X5dev__poisson__ell0025__cno_classic__n1__u20000"
    assert T.screen_run_id("RPB", "Senseiver", "n3") == "X5dev__poisson__rpb__senseiver_v2__n3__u20000"
    assert T.screen_run_id("DM", "Senseiver", "m1") == "X5dev__darcy__ell009__senseiver_v2__m1__u20000"
    assert {r["protocol"] for r in rows if r["setting"] == "RPB"} == {"MXR2_K256"}
    assert {r["protocol"] for r in rows if r["setting"] != "RPB"} == {"MXR3_K256"}
    assert {r["seed"] for r in rows} == {9101} and all(r["population"] == "validation" for r in rows)
    assert T.parse_screen_id("X5dev__darcy__ell009__senseiver_v2__m1__u20000") == {"setting": "DM", "method": "Senseiver", "variant": "m1"}
    for bad in (("PM", "CNO", "n1"), ("PR", "CNO", "n3"), ("DR", "Senseiver", "n1")):
        with pytest.raises(ValueError):
            T.screen_run_id(*bad)
    with pytest.raises(ValueError):
        T.parse_screen_id("X5dev__poisson__ell009__cno_classic__n1__u20000")      # PM has no screen
    assert T.adapter_grid("CNO", "RPB")["in_size"] == 64 and T.adapter_grid("Senseiver", "PR")["image_size"] == 128


def test_st5_choose_lowest_score_tie_order_and_failures():
    assert T.st5_choose({"n1": _s(0.2), "m1": _s(0.1)}, "CNO")["chosen"] == "m1"
    assert T.st5_choose({"n1": _s(0.1), "m1": _s(0.1)}, "CNO")["chosen"] == "n1"                         # tie: n1 > m1
    assert T.st5_choose({"n1": _s(0.3), "m1": _s(0.2), "n3": _s(0.2)}, "Senseiver")["chosen"] == "m1"    # tie: m1 > n3
    assert T.st5_choose({"n1": _s(0.01, "failed"), "m1": _s(0.5)}, "CNO")["chosen"] == "m1"              # a failed run loses
    assert T.st5_choose({"n1": _s(float("nan")), "m1": _s(0.5)}, "CNO")["chosen"] == "m1"
    assert T.st5_choose({"n1": _s(None), "m1": _s(0.5)}, "CNO")["chosen"] == "m1"
    r = T.st5_choose({"n1": _s(0.1, "failed"), "m1": _s(None)}, "CNO")
    assert r["chosen"] is None and r["status"].startswith("BLOCKED")
    with pytest.raises(ValueError):
        T.st5_choose({"n1": _s(0.1)}, "CNO")                                            # a declared variant without a screen
    with pytest.raises(ValueError):
        T.st5_choose({"n1": _s(0.1), "m1": _s(0.2), "n3": _s(0.3)}, "CNO")              # n3 is not a CNO variant
    rule = T.selection_rules()["rule:st5_chooser"]
    assert isinstance(rule, SelectionRule) and rule.population == "validation" and rule.candidates == ("n1", "m1", "n3")
    with pytest.raises(ValueError):
        SelectionRule(key="x", candidates=("n1",), objective="o", tie_break="first", population="test")


def _screen_dir(runs, rid, score, *, status="completed", fail=False, part="validation"):
    d = Path(runs) / rid
    d.mkdir(parents=True)
    (d / "completion.json").write_text(json.dumps({"status": status, "checkpoint_sha256": "0" * 64}))
    (d / "dev_eval.json").write_text(json.dumps({"selection_score": score, "selection_rule": "mean over dev views of the per-view mean",
                                                 "views": {"U256": {"mean": score}}, "dev_receipt": {"part": part}}))
    (d / "dev_curve.json").write_text(json.dumps({"selection_score_by_epoch": {"10": 2 * score, "40": score}}))
    (d / "identity.json").write_text(json.dumps({"task": {"v4_variant": rid.split("__")[4], "protocol": "MXR3_K256"}}))
    if fail:
        (d / "failure.json").write_text(json.dumps({"error": "collapse"}))


def test_st5_choose_runs_formal_tasks_and_identity_check(tmp_path):
    scores = {"n1": 0.2, "m1": 0.3, "n3": 0.25}
    for row in T.screen_plan():
        fail = (row["setting"], row["method"], row["variant"]) == ("DM", "Senseiver", "n1")
        _screen_dir(tmp_path, row["run_id"], scores[row["variant"]], fail=fail)
    res = T.st5_choose_runs(tmp_path)
    choices = {k: v["chosen"] for k, v in res.items()}
    assert choices == {("PR", "CNO"): "n1", ("DM", "CNO"): "n1", ("RPB", "CNO"): "n1",
                       ("PR", "Senseiver"): "n1", ("DM", "Senseiver"): "n3", ("RPB", "Senseiver"): "n1"}
    assert res[("DM", "Senseiver")]["screens"]["n1"]["state"] == "failed"
    tasks = T.st5_formal_tasks(choices)
    assert len(tasks) == 36 and len({t["run_id"] for t in tasks}) == 36
    x5s = {r["primary"]["run_id"] for r in S5.plan() if r["primary"] and r["primary"]["cohort"] == "X5S"}
    assert {t["run_id"] for t in tasks} == x5s
    t = next(t for t in tasks if t["run_id"] == "X5S__darcy__ell009__senseiver_v2__MXR3_K256__s1102")
    assert t["v4_variant"] == "n3" and t["recipe_source"] == "X5dev__darcy__ell009__senseiver_v2__n3__u20000" and t["n_train"] == 9000
    assert next(x for x in tasks if x["setting"] == "RPB")["n_train"] == 1024
    good = {"id": t["run_id"], "v4_variant": "n3", "recipe_source": t["recipe_source"]}
    assert T.check_formal_identity(good, choices) == []
    assert len(T.check_formal_identity(dict(good, v4_variant="m1", recipe_source="X5dev__x__m1__u20000"), choices)) == 2
    assert len(T.st5_formal_tasks(T.ST5_CHOICES_AT_FREEZE)) == 36


def test_read_screen_refuses_a_test_population(tmp_path):
    _screen_dir(tmp_path, "X5dev__poisson__ell0025__cno_classic__n1__u20000", 0.1, part="test")
    with pytest.raises(ValueError, match="validation"):
        T.read_screen(tmp_path / "X5dev__poisson__ell0025__cno_classic__n1__u20000")


# ------------------------------------------------------------------------------------------------ X5F nearest-fill arms
def test_x5f_plan_and_task_rule():
    p = T.x5f_plan()
    assert len(p) == 30 and all(r["run_id"] == "X5F__%s__nearest" % r["zero_partner"] for r in p)
    assert "X5F__RPB__poisson__rpb__fno__MXR2_K256__s1101__nearest" in {r["run_id"] for r in p}
    zero = {"id": "V4C__poisson__ell009__fno__U256__s1101", "lr": 3e-4, "seed": 1101, "initialization_group": "g1", "protocol": "U256",
            "batch_size": 8, "epochs": 250, "v4_norm": "train_scalar"}
    t = T.x5f_task(zero)
    assert t["id"] == "X5F__V4C__poisson__ell009__fno__U256__s1101__nearest" and t["fill_input"] == "nearest"
    assert {k: v for k, v in t.items() if k not in ("id", "fill_input")} == {k: v for k, v in zero.items() if k != "id"}
    assert T.check_x5f_task(zero, t) == []
    assert T.check_x5f_task(zero, dict(t, seed=1102)) and T.check_x5f_task(zero, dict(t, fill_input="zero"))
    with pytest.raises(ValueError):
        T.x5f_task(t)
    with pytest.raises(ValueError):
        T.x5f_task(dict(zero, fill_input="nearest"))


# ------------------------------------------------------------------------------------------------ FORECAST-5 2-D CNO (H0 rule)
def test_fc5_cno_h0_rule_ids_and_plan():
    assert T.fc5_cno_choose({3e-4: 0.1, 1e-3: 0.2})["learning_rate"] == 3e-4
    assert T.fc5_cno_choose({3e-4: 0.2, 1e-3: 0.2})["learning_rate"] == 1e-3          # an exact tie keeps 1e-3
    assert T.fc5_cno_choose({3e-4: 0.3, 1e-3: 0.2})["learning_rate"] == 1e-3
    with pytest.raises(ValueError):
        T.fc5_cno_choose({3e-4: 0.1})                                                   # both candidates are required
    assert T.fc5_cno_dev_run_id("navier_stokes", 3e-4) == "X5dev__navier_stokes__cno__lr3e-4__s9101"
    assert T.fc5_cno_dev_run_id("heat", 1e-3) == "X5dev__heat__cno__lr1e-3__s9101"
    with pytest.raises(ValueError):
        T.fc5_cno_dev_run_id("kuramoto_sivashinsky", 3e-4)
    plan = T.fc5_cno_plan()
    assert len(plan) == 20 and sum(1 for r in plan if r["run_id"].startswith("X5dev__")) == 8
    assert "X5__ns__cno__old_ns__MXR3__hidden__clean__s1101__zero_mask_geometry" in {r["run_id"] for r in plan}
    assert T.selection_rules()["rule:fc5_cno_h0"].population == "dev_val"


def test_fc5_cno_choose_runs(tmp_path):
    for f in T.FC5_FAMILIES_2D:
        for lr in T.FC5_CNO_LRS:
            d = tmp_path / T.fc5_cno_dev_run_id(f, lr)
            d.mkdir()
            score = {3e-4: 0.10, 1e-3: 0.12}[lr] if f != "heat" else 0.2
            (d / "dev_eval.json").write_text(json.dumps({"lr": lr, "seed": 9101, "selection_score": score,
                                                         "views": {v: {"mean": score, "finite": True} for v in ("R50", "H", "CL")}}))
    res = T.fc5_cno_choose_runs(tmp_path)
    assert {f: r["learning_rate"] for f, r in res.items()} == {"heat": 1e-3, "burgers": 3e-4, "reaction_diffusion": 3e-4, "navier_stokes": 3e-4}


# ------------------------------------------------------------------------------------------------ RINO x5B
def test_x5b_plan_r1_rule_recipe_and_choose_on_validation():
    p = T.x5b_plan()
    assert len(p) == 48 and len({r["tid"] for r in p}) == 48 and sum(r["static5"] for r in p) == 24
    assert "x5v2__poisson__ell0025__RINO__MXR3_K256__s1103" in {r["tid"] for r in p}
    assert T.x5b_identical_to_r1("poisson_rough", "v1_stored", {"atoms": 64, "lam": 1e-5})
    assert not T.x5b_identical_to_r1("poisson_medium", "v1_stored", {"atoms": 64, "lam": 1e-5})
    assert not T.x5b_identical_to_r1("poisson_rough", "c6_deep_w10", {"atoms": 64, "lam": 1e-5})
    assert not T.x5b_identical_to_r1("darcy_rough", "v1_stored", {"atoms": 48, "lam": 1e-3})
    r = T.x5b_recipe("darcy_rough", {"chosen": "v1_stored"},
                     {"chosen_recipe": {"atoms": 48, "lam": 1e-3, "omega0": 20.0}, "dictionary": {"candidate": "v1_stored"}})
    assert r["q"] == 48 and r["lam"] == 1e-3 and not r["identical_to_rev_rino_v1_R1"]
    with pytest.raises(ValueError, match="dictionary"):
        T.x5b_recipe("darcy_rough", {"chosen": "c6_deep_w10"}, {"chosen_recipe": {"atoms": 64, "lam": 1e-5}, "dictionary": {"candidate": "v1_stored"}})
    with pytest.raises(ValueError, match="chose nothing"):
        T.x5b_recipe("darcy_rough", {"chosen": "c6_deep_w10"}, {"chosen_recipe": None})
    g = T.x5b_per_record_glob(Path("results") / "stageA_rino" / "x5b" / "v2" / "final")
    assert g.endswith("per_record_x5v2__{pde}__{ell}__RINO__{protocol}__s{seed}.csv.gz")
    sweep = [{"validation": {"mse_over_max2": v}} for v in (0.3, 0.1, 0.1, 0.2)]
    assert T.choose_on_validation(sweep) == 1                                          # ties by sweep order


# ------------------------------------------------------------------------------------------------ SDIFT fc5 (rules only)
def test_sdift_constants_candidates_and_choice():
    assert (T.SDIFT_R, T.SDIFT_FTM_EPOCHS, T.SDIFT_GPSD_STEPS, T.SDIFT_HEUN, len(T.SDIFT_DRAWS)) == (48, 1000, 15001, 20, 8)
    assert all(t <= T.SDIFT_T_MAX for t in T.SDIFT_CANDIDATE_T)
    c = T.sdift_candidates(26.96)
    assert list(c) == ["T0.5_nb", "T1_nb", "T2_nb"]
    assert c["T2_nb"]["zeta_rel"] == pytest.approx(2 * 26.96) and c["T0.5_nb"]["kappa_mult"] == 0.5 and c["T1_nb"]["c"] == 0.45
    table = {"T0.5_nb": {"n_records_mean_nonfinite": 0, "objective_finite": 0.3}, "T1_nb": {"n_records_mean_nonfinite": 0, "objective_finite": 0.2},
             "T2_nb": {"n_records_mean_nonfinite": 0, "objective_finite": 0.2}}
    assert T.sdift_choose(table, c) == "T1_nb"                                          # objective tie -> smaller T
    table["T1_nb"]["n_records_mean_nonfinite"] = 1
    assert T.sdift_choose(table, c) == "T2_nb"                                          # fewest non-finite first
    table["T2_nb"]["objective_finite"] = None
    assert T.sdift_choose(table, c) == "T0.5_nb"                                        # a missing objective counts as infinity
    assert T.selection_rules()["rule:sdift_t"].population == "dev_val"


def _sdift_stats(mean, nonfin=0):
    return {"mean_of_draws_mean": mean, "expected_single_mean": None if mean is None else mean + 0.01, "n_records_mean_nonfinite": nonfin,
            "n_draws_nonfinite": nonfin, "n_draws_diverged": 0, "u0_rel_median": 0.1, "r_obs_median": 0.2}


def test_sdift_dev_table_and_family_choice(tmp_path):
    c = T.sdift_candidates(10.0)
    means = {"T0.5_nb": (0.3, 0.3, 0.3), "T1_nb": (0.2, 0.1, 0.3), "T2_nb": (0.2, 0.2, None)}
    for nm, ms in means.items():
        for v, m in zip(("R50", "H", "CL"), ms):
            (tmp_path / ("dev_%s_%s.json" % (nm, v))).write_text(json.dumps({"stats": _sdift_stats(m, nonfin=1 if m is None else 0)}))
    stats = T.read_sdift_dev(tmp_path, c)
    table = T.sdift_dev_table(stats, c)
    assert table["T1_nb"]["objective_finite"] == pytest.approx(0.2) and table["T2_nb"]["objective_finite"] is None
    assert table["T2_nb"]["n_records_mean_nonfinite"] == 1
    out = T.sdift_choose_family(tmp_path, 10.0)
    assert out["chosen"] == "T1_nb" and out["population"] == "dev_val"
    (tmp_path / "choice.json").write_text(json.dumps({"chosen": "T1_nb", "table": table}))
    assert T.sdift_choose_family(tmp_path, 10.0, tmp_path / "choice.json")["agrees"] is True
    (tmp_path / "choice2.json").write_text(json.dumps({"chosen": "T2_nb", "table": table}))
    assert T.sdift_choose_family(tmp_path, 10.0, tmp_path / "choice2.json")["agrees"] is False


def test_describe_lists_sources_assumptions_and_counts():
    d = T.describe()
    assert d["screens"] == 15 and d["x5s_formal"] == 36 and d["x5f_arms"] == 30 and d["x5b"] == 48
    assert set(d["sources"]) == {"rex/static5.py", "rex/fc5.py", "rex/rino_qual.py", "rex/sdift_fc5.py", "supp/train.py"}
    assert len(d["assumptions"]) >= 4 and "x5_choose_st5" in T.__doc__ and "NOT on this" in T.__doc__


# ------------------------------------------------------------------------------------------------ gated: campaign bridge and stored runs
@needs_rex
def test_rules_equal_rex_in_a_separate_process(tmp_path):
    from pdeobs.bench.adapters import campaign as CB
    b = CB.from_env("rex", allow_tree_pdeobs=True)
    c = T.sdift_candidates(26.96)
    assert CB.call(b, "rex.sdift_fc5:candidates", 26.96, workdir=tmp_path / "a").value == c
    table = {"T0.5_nb": {"n_records_mean_nonfinite": 2, "objective_finite": 0.1}, "T1_nb": {"n_records_mean_nonfinite": 0, "objective_finite": 0.3},
             "T2_nb": {"n_records_mean_nonfinite": 0, "objective_finite": 0.25}}
    assert CB.call(b, "rex.sdift_fc5:choose", table, c, workdir=tmp_path / "b").value == T.sdift_choose(table, c)
    sweep = [{"validation": {"mse_over_max2": v}} for v in (0.3, 0.1, 0.1, 0.2)]
    assert CB.call(b, "rex.rino_qual:choose_on_validation", sweep, workdir=tmp_path / "c").value == T.choose_on_validation(sweep)
    for ds, p, s in (("darcy_medium", "C256", 1102), ("poisson_rough", "MXR3_K256", 1103)):
        assert CB.call(b, "rex.rino_qual:x5b_tid", ds, p, s, workdir=tmp_path / ("d" + ds + p)).value == T.x5b_tid(ds, p, s)
    assert CB.call(b, "rex.fc5:run_id", "x5", "navier_stokes", "cno", 1101, workdir=tmp_path / "e").value == T.fc5_run_id("x5", "navier_stokes", "cno", 1101)


@pytest.mark.skipif(not (ST5 and os.path.isdir(os.path.join(ST5 or "", "runs"))), reason="PDEOBS_BENCH_ST5_ROOT not set: stored screens skipped")
def test_st5_chooser_reproduces_the_stored_formal_variants():
    res = T.st5_choose_runs(Path(ST5) / "runs")
    choices = {k: v["chosen"] for k, v in res.items()}
    assert choices == dict(T.ST5_CHOICES_AT_FREEZE)
    checked = 0
    for t in T.st5_formal_tasks(choices):
        ident = Path(ST5) / "runs" / t["run_id"] / "identity.json"
        if ident.is_file():
            task = json.loads(ident.read_text(encoding="utf-8"))["task"]
            assert T.check_formal_identity(task, choices) == [], t["run_id"]
            checked += 1
    assert checked > 0


@pytest.mark.skipif(not (FC5 and os.path.isdir(os.path.join(FC5 or "", "runs"))), reason="PDEOBS_BENCH_FC5_ROOT not set: stored CNO dev runs skipped")
def test_fc5_cno_choice_reproduces_the_formal_learning_rate():
    res = T.fc5_cno_choose_runs(Path(FC5) / "runs")
    assert {f: r["learning_rate"] for f, r in res.items()} == dict(T.FC5_CNO_CHOICES_AT_FREEZE)
    for f in T.FC5_FAMILIES_2D:
        for s in (1101, 1102, 1103):
            ident = Path(FC5) / "runs" / T.fc5_run_id("x5", f, "cno", s) / "identity.json"
            if ident.is_file():
                assert abs(float(json.loads(ident.read_text(encoding="utf-8"))["learning_rate"]) - res[f]["learning_rate"]) < 1e-15


@pytest.mark.skipif(not (REXR and os.path.isdir(os.path.join(REXR or "", "stageA_sdift", "forecast5"))),
                    reason="PDEOBS_BENCH_REX_RESULTS not set: stored SDIFT dev files skipped")
def test_sdift_choice_reproduces_every_stored_choice():
    kap = json.loads((Path(REXR) / "stageA_sdift" / "s6" / "ns_medium" / "v1" / "kappa_up.json").read_text(encoding="utf-8"))["kappa_up"]
    for fam in T.SDIFT_FAMILIES:
        dev = Path(REXR) / "stageA_sdift" / "forecast5" / fam / "dev"
        out = T.sdift_choose_family(dev, float(kap), dev / "choice.json")
        assert out["agrees"] is True, (fam, out["chosen"], out.get("stored_chosen"))
