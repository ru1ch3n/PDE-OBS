"""pdeobs.bench.analyses.x5_static5 (component A13, STATIC-5): slot plan (180 rows), coverage statuses on synthetic run trees, no
score read before the freeze, the frozen named comparisons (1,140; adapted family 196) and the frozen-before-read checks, the
detectors, an end-to-end aggregate on one small setting, the R04 recomputation from the per-record export (with a negative
control) and the admission path. Synthetic fixtures under tmp_path with small populations and a small bootstrap (as the
campaign's own tests: EXPECTED_N and BOOT are patched for the fixture only).

Gated tests (skip cleanly; skips are not passes):
  PDEOBS_REX_CODE + PDEOBS_REBUTTAL_CODE   plan / named_comparisons / adapted_comparisons equal rex.static5 in a separate process
  PDEOBS_BENCH_REX_RESULTS                 the expansion results root: the stored frozen_static5_named.json passes the frozen-file
                                           check (1,140) and the final coverage has the recorded status counts
  PDEOBS_BENCH_P3D_HEAVY=1 (with the above)   R04 STATIC-5 part: the 1,140 + 196 named comparisons recomputed from the final
                                           aggregate's per-record export equal named.csv / named_adapted.csv (minutes of CPU)"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from pdeobs.bench.analyses import x5_static5 as S

REGIMES = ("high", "low", "medium")
SMALL_N = 9
SMALL_RPB = 4
REX = os.environ.get("PDEOBS_REX_CODE")
REB = os.environ.get("PDEOBS_REBUTTAL_CODE")
REXR = os.environ.get("PDEOBS_BENCH_REX_RESULTS")
HEAVY = os.environ.get("PDEOBS_BENCH_P3D_HEAVY") == "1"


# ------------------------------------------------------------------------------------------------ fixtures and writers
@pytest.fixture
def roots(tmp_path, monkeypatch):
    d = {"oct": tmp_path / "oct", "imp": tmp_path / "imp", "st5": tmp_path / "st5", "reb": tmp_path / "reb", "rex": tmp_path / "rex"}
    for p in d.values():
        p.mkdir(parents=True)
    (d["reb"] / "results").mkdir()
    (d["rex"] / "results").mkdir()
    small = {key: (SMALL_RPB if key[0] == "RPB" else SMALL_N) for key in S.EXPECTED_N}
    monkeypatch.setattr(S, "EXPECTED_N", small)
    monkeypatch.setattr(S, "BOOT", 200)
    r = S.Roots(oct_root=d["oct"], oct_import=d["imp"], st5_root=d["st5"], reb_results=d["reb"] / "results", results=d["rex"] / "results",
                reb_root=d["reb"])
    return r, d


def v2_ids(setting="medium_grf", pde="poisson"):
    ids, reg = [], []
    for r in REGIMES:
        for j in range(SMALL_N // len(REGIMES)):
            ids.append("seed-G/%s/dirichlet/%s/%s/%05d" % (pde, setting, r, j))
            reg.append(r)
    return ids, reg


def errors(base, view, n, constant=False):
    vi = 0 if constant else S.VIEWS_V2.index(view) if view in S.VIEWS_V2 else 0
    scale = base * (1.0 + 0.7 * vi)
    return [scale * (1.0 + 0.05 * j) for j in range(n)]


def write_run(root, rid, views, ids, regs, base, *, constant=False, stored_sha=None, status="completed", task=None, drop=None,
              suite="v2eval7", suffix="__rep0"):
    rd = root / "runs" / rid
    (rd / "checkpoints").mkdir(parents=True, exist_ok=True)
    blob = ("weights of %s" % rid).encode()
    (rd / "checkpoints" / "last.pt").write_bytes(blob)
    sha = hashlib.sha256(blob).hexdigest()
    (rd / "completion.json").write_text(json.dumps({"status": status, "checkpoint_sha256": stored_sha or sha, "final_train_loss": 0.1,
                                                    "epochs": 250}))
    (rd / "receipt.json").write_text(json.dumps({"terminal_checkpoint": {"path": "checkpoints/last.pt", "sha256": sha}}))
    (rd / "identity.json").write_text(json.dumps({"task": task or {}}))
    ev = rd / "eval" / suite
    ev.mkdir(parents=True, exist_ok=True)
    for v in views:
        e = errors(base, v, len(ids), constant)
        pr = [[i, float(x), g] for i, x, g in zip(ids, e, regs)]
        if drop and drop[0] == v:
            pr = [row for row in pr if row[0] != drop[1]]
        (ev / (v + suffix + ".score.json")).write_text(json.dumps({"valid": True, "n": len(pr), "mean": float(np.mean(e)), "per_record": pr}))
    (ev / "summary.json").write_text(json.dumps({"checkpoint_sha256": sha, "all_valid": True}))
    return sha


def write_classical(root, task, views, ids, inf_at=None):
    rd = root / "runs" / task
    rd.mkdir(parents=True, exist_ok=True)
    per, summ = {}, {}
    for v in views:
        per[v], summ[v] = {}, {}
        for key, base in (("cov_linear", 0.001), ("gappy_pod_ridge", 0.1), ("linear_interp_nearest_fallback", 0.2), ("train_mean", 1.0)):
            vals = errors(base, v, len(ids)) if key != "train_mean" else [1.0] * len(ids)
            if inf_at and key == "cov_linear" and v == inf_at[0]:
                vals[inf_at[1]] = float("inf")
            vals = [round(x, 7) if np.isfinite(x) else x for x in vals]
            fin = [x for x in vals if np.isfinite(x)]
            per[v][key] = {"raw": vals, "dc": [None] * len(ids)}
            summ[v][key] = {"raw": {"n": len(fin), "mean": float(np.mean(fin))}}
    (rd / "v4_classical.json").write_text(json.dumps({"task": task, "test_ids": ids, "per_record": per, "views": summ,
                                                      "selection": {"gappy": {"rank": 16, "reg": 0.01}, "cov": {"reg": 1e-8, "cov_rank": 2048}}}))


def queue(root, tid, *, task=None, done=False, failed=None, claim=False):
    q = root / "queue"
    for d in ("tasks", "done", "failed", "claims"):
        (q / d).mkdir(parents=True, exist_ok=True)
    if task is not None:
        (q / "tasks" / (tid + ".json")).write_text(json.dumps(dict({"id": tid}, **task)))
    if done:
        (q / "done" / (tid + ".json")).write_text("{}")
    if failed is not None:
        (q / "failed" / (tid + ".json")).write_text(json.dumps(failed))
    if claim:
        (q / "claims" / tid).write_text("{}")


def rows_of(rec):
    return {r["slot_id"]: r for r in rec["rows"]}


# ------------------------------------------------------------------------------------------------ plan and frozen family
def test_plan_counts_ids_and_classes():
    rows = S.plan()
    assert sum(r["kind"] == "static5" for r in rows) == 150 and sum(r["kind"] == "fno2x2" for r in rows) == 30
    ids = {r["slot_id"]: r for r in rows}
    assert len(ids) == 180
    r = ids["S5|DR|Senseiver|MIX|s1101"]
    assert r["primary"]["run_id"] == "V4C__darcy__ell0025__senseiver__MXR3_K256__s1101" and "s3" in r["primary"]["notes"]
    assert ids["S5|RPB|Voronoi-CNN|U256|s1102"]["history"][0]["run_id"] == "RPB__poisson__rpb__voronoi_cnn__U256__s1102"
    assert ids["S5|DM|CNO|MIX|s1101"]["primary"]["run_id"] == "X5S__darcy__ell009__cno_classic__MXR3_K256__s1101"
    assert ids["S5|PR|Senseiver|U256|s1101"]["primary"]["alt_ids"] == ["X5S__poisson__ell0025__senseiver__U256__s1101"]
    assert ids["S5|PM|RINO|U256|s1101"]["primary"] is None
    assert ids["F2|RPB|FNO-nearest|MIX|s1101"]["primary"]["run_id"] == "X5F__RPB__poisson__rpb__fno__MXR2_K256__s1101__nearest"
    assert ids["S5|DR|Voronoi-CNN|U256|s1101"]["primary"]["root_key"] == "oct_import"
    cls = Counter(r["primary"]["class"] for r in rows if r["kind"] == "static5" and r["primary"])
    assert cls == {"REUSE": 48, "REUSE-WITH-CAVEAT": 36, "UNQUALIFIED": 12, "NEW": 36}
    assert sum(1 for r in rows if r["kind"] == "static5" and r["primary"] is None) == 18
    assert "first account" in S.NOTES["a1"] and "second account" in S.NOTES["q2"]


def test_named_family_and_adapted_family():
    comps = S.named_comparisons()
    assert len(comps) == len({c["id"] for c in comps}) == 1140
    assert Counter(c["block"] for c in comps) == {"MIXvsU256": 190, "vsCOV": 380, "PAIR": 380, "FNO2x2": 190}
    allowed = {"%s-%s" % p for p in S.PAIRS}
    for c in comps:
        for coef, arm in c["terms"]:
            assert coef in (1, -1) and (arm == "classical|covariance" or arm.split("|")[1] in S.POLICIES)
        if c["block"] == "PAIR":
            assert c["label"].split("|")[0] in allowed
        if c["setting"] == "RPB":
            assert c["view"] in S.VIEWS_RPB
    ad = S.adapted_comparisons(comps, "RINO", ("PM", "PR", "DM", "DR"))
    assert len(ad) == len({c["id"] for c in ad}) == 196
    assert Counter(c["block"] for c in ad) == {"MIXvsU256": 28, "vsCOV": 56, "PAIR": 112}
    assert all(c["id"].startswith("ADAPTED|") and c["mirrors"] in {x["id"] for x in comps} for c in ad)
    assert all(any(arm.startswith("RINO_adapt|") for _, arm in c["terms"]) for c in ad)


def test_recipe_check_and_queue_state(roots):
    r, d = roots
    assert S._recipe_check({"lr": 0.0003, "batch_size": 8}, {"lr": 0.0003, "batch_size": 8}) == "ok"
    assert S._recipe_check({"lr": "3e-4"}, {"lr": 0.0003}) == "ok"
    assert S._recipe_check({"lr": 0.001}, {"lr": 0.0003}).startswith("MISMATCH")
    assert "unrecorded" in S._recipe_check({}, {"lr": 0.0003}) and S._recipe_check({}, {}) == "no expectation"
    st5 = d["st5"]
    queue(st5, "a", task={"max_attempts": 1})
    queue(st5, "b", task={"max_attempts": 1}, claim=True)
    queue(st5, "c", task={"max_attempts": 2}, failed={"attempts": 1})
    queue(st5, "d", task={"max_attempts": 1}, failed={"attempts": 1, "error": "x"})
    queue(st5, "e", task={}, done=True)
    got = {t: S._queue_state(st5, t)["state"] for t in ("a", "b", "c", "d", "e", "zz")}
    assert got == {"a": "queued", "b": "running", "c": "retry", "d": "failed", "e": "done", "zz": "absent"}


# ------------------------------------------------------------------------------------------------ coverage
def test_coverage_statuses(roots):
    r, d = roots
    oct_, st5, reb = d["oct"], d["st5"], d["reb"]
    ids, regs = v2_ids()
    write_run(oct_, "V4C__poisson__ell009__fno__U256__s1101", S.VIEWS_V2, ids, regs, 0.03,
              task={"lr": 0.0003, "batch_size": 8, "epochs": 250, "v4_norm": "train_scalar"})
    write_run(oct_, "V4C__poisson__ell009__fno__U256__s1102", S.VIEWS_V2, ids, regs, 0.03, stored_sha="0" * 64)
    pr_ids, pr_regs = v2_ids("rough_grf")
    queue(st5, "X5S__poisson__ell0025__cno_classic__U256__s1101", task={"max_attempts": 1})
    write_run(st5, "X5S__poisson__ell0025__cno_classic__U256__s1102", S.VIEWS_V2, pr_ids, pr_regs, 0.05)
    queue(st5, "X5S__poisson__ell0025__cno_classic__U256__s1102", task={"max_attempts": 1}, done=True)
    queue(st5, "X5S__poisson__ell0025__cno_classic__U256__s1103", task={"max_attempts": 1}, failed={"attempts": 1, "error": "collapse"})
    dm_ids, dm_regs = v2_ids(pde="darcy")
    write_run(d["imp"], "P5__darcy__ell009__cno_classic__U256__s1101", S.VIEWS_V2, dm_ids, dm_regs, 2.7)
    fin = reb / "results" / "rev_rino_v1" / "poisson_rough" / "final"
    (fin / "done").mkdir(parents=True)
    tid = "poisson_rough__RINO__U256__s1101"
    (fin / (tid + ".pt")).write_bytes(b"rino")
    (fin / "done" / (tid + ".json")).write_text(json.dumps({"recipe": {"omega0": 20}}))
    with gzip.open(fin / ("per_record_%s.csv.gz" % tid), "wt") as f:
        f.write("task,view,noise,sample_id,regime,rel_l2\n")
    rec = S.coverage(r, hash_ckpt=True)
    rows = rows_of(rec)
    x = rows["S5|PM|FNO|U256|s1101"]
    assert x["status"] == "REUSE" and x["run_state"] == "completed" and x["inspection"]["ckpt_check"] == "match"
    assert x["recipe_check"] == "ok" and x["inspection"]["receipt_check"] == "match" and x["account"] == ""
    assert rows["S5|PM|FNO|U256|s1102"]["inspection"]["ckpt_check"] == "MISMATCH"
    assert rows["S5|PM|FNO|U256|s1103"]["status"] == "REUSE" and rows["S5|PM|FNO|U256|s1103"]["run_state"] == "absent"
    assert rows["S5|PR|CNO|U256|s1101"]["status"] == "PENDING"
    x = rows["S5|PR|CNO|U256|s1102"]
    assert x["status"] == "NEW-X5S" and x["run_state"] == "completed" and x["inspection"]["v2eval7"]["n_valid"] is None
    assert rows["S5|PR|CNO|U256|s1103"]["status"] == "NEW-X5S" and rows["S5|PR|CNO|U256|s1103"]["run_state"] == "failed"
    assert rows["S5|DM|CNO|U256|s1101"]["status"] == "UNQUALIFIED" and rows["S5|DM|CNO|U256|s1101"]["history"][0]["run_state"] == "completed"
    assert rows["S5|DM|CNO|U256|s1102"]["status"] == "MISSING"
    assert rows["S5|PR|RINO|U256|s1101"]["status"] == "UNQUALIFIED" and rows["S5|PR|RINO|U256|s1101"]["run_state"] == "completed"
    assert rows["S5|PM|RINO|U256|s1101"]["status"] == "MISSING" and rows["F2|PM|FNO-nearest|U256|s1101"]["status"] == "MISSING"
    assert rec["n_rows"] == 180 and sum(rec["counts_static5"].values()) == 150 and sum(rec["counts_fno2x2"].values()) == 30
    out = S.write_coverage(rec, d["rex"] / "cov1")
    with open(Path(out["dir"]) / "coverage.csv", newline="", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 180 and set(csv_rows[0]) == set(S.COV_COLS) and all(c["status"] in S.STATUSES for c in csv_rows)
    with pytest.raises(FileExistsError):
        S.write_coverage(rec, d["rex"] / "cov1")


def test_coverage_needs_every_root(roots):
    r, d = roots
    with pytest.raises(S.RootMissing):
        S.coverage(S.Roots(oct_root=d["oct"], st5_root=d["st5"], reb_results=d["reb"], results=d["rex"]))


def test_coverage_reads_no_new_score_before_the_freeze(roots):
    r, d = roots
    st5 = d["st5"]
    pr_ids, pr_regs = v2_ids("rough_grf")
    rid = "X5S__poisson__ell0025__senseiver_v2__U256__s1101"
    write_run(st5, rid, S.VIEWS_V2, pr_ids, pr_regs, 0.2)
    queue(st5, rid, task={"max_attempts": 1}, done=True)
    for f in (st5 / "runs" / rid / "eval" / "v2eval7").glob("*.score.json"):
        f.write_text("{not json")                     # would break any reader
    before = rows_of(S.coverage(r))["S5|PR|Senseiver|U256|s1101"]
    assert before["status"] == "NEW-X5S" and before["inspection"]["v2eval7"]["n_valid"] is None
    assert "not read" in before["reason"]
    S.freeze(r)
    after = rows_of(S.coverage(r))["S5|PR|Senseiver|U256|s1101"]
    assert after["inspection"]["v2eval7"]["n_valid"] == 0 and after["status"] == "PENDING"


def test_alias_ambiguity_refused(roots):
    r, d = roots
    queue(d["st5"], "X5S__darcy__ell009__senseiver_v2__U256__s1101", task={})
    queue(d["st5"], "X5S__darcy__ell009__senseiver__U256__s1101", task={})
    with pytest.raises(ValueError, match="alias ambiguity"):
        S.coverage(r)


def test_rino_verdict_rules(roots):
    r, d = roots
    fin = d["reb"] / "results" / "rev_rino_v1" / "darcy_rough" / "final"
    (fin / "done").mkdir(parents=True)
    tid = "darcy_rough__RINO__U256__s1101"
    (fin / (tid + ".pt")).write_bytes(b"rino")
    (fin / "done" / (tid + ".json")).write_text("{}")
    with gzip.open(fin / ("per_record_%s.csv.gz" % tid), "wt") as f:
        f.write("task,view,noise,sample_id,regime,rel_l2\n")
    vdir = d["rex"] / "results" / "stageA_rino"
    vdir.mkdir(parents=True)
    (vdir / "verdict.json").write_text(json.dumps({"qualified": True, "reuse_rev_rino_v1": True, "recipe": "R1"}))
    rows = rows_of(S.coverage(r))
    assert rows["S5|DR|RINO|U256|s1101"]["status"] == "REUSE-WITH-CAVEAT"
    assert rows["S5|DR|RINO|U256|s1102"]["status"] == "MISSING" and rows["S5|DM|RINO|U256|s1101"]["status"] == "MISSING"
    (vdir / "verdict.json").write_text(json.dumps({"recipe": "R1"}))
    with pytest.raises(ValueError, match="qualified"):
        S.coverage(r)


# ------------------------------------------------------------------------------------------------ freeze and frozen-before-read checks
def test_freeze_once_and_frozen_file_checks(roots):
    r, d = roots
    out = S.freeze(r)
    doc = json.loads(S.frozen_path(r).read_text())
    assert out["family_size"] == 1140 and doc["named_comparisons"]["family_size"] == 1140
    assert doc["bootstrap"]["B"] == S.BOOT and doc["bootstrap"]["seed"] == 20261110
    assert "cov_n1" in doc["covariance"]["not_used"] and doc["code"]["ported_from"]["file"] == "rex/static5.py"
    assert S.check_frozen_named(doc)["per_block"] == {"MIXvsU256": 190, "vsCOV": 380, "PAIR": 380, "FNO2x2": 190}
    with pytest.raises(FileExistsError):
        S.freeze(r)
    bad = json.loads(json.dumps(doc))
    bad["named_comparisons"]["comparisons"][5]["terms"][0][0] = -1
    with pytest.raises(RuntimeError, match="differs"):
        S.check_frozen_named(bad)
    bad = json.loads(json.dumps(doc))
    bad["bootstrap"]["seed"] = 1
    with pytest.raises(RuntimeError, match="bootstrap"):
        S.check_frozen_named(bad)


def test_freeze_refused_after_aggregate_outputs_and_aggregate_requires_freeze(roots):
    r, d = roots
    rec = S.coverage(r)
    cov = S.write_coverage(rec, d["rex"] / "cov")
    with pytest.raises(RuntimeError, match="freeze"):
        S.aggregate(r, coverage_path=Path(cov["dir"]) / "coverage.json")
    agg = d["rex"] / "results" / "static5" / "aggregate" / "x"
    agg.mkdir(parents=True)
    (agg / "cells.csv").write_text("x")
    with pytest.raises(RuntimeError, match="before the freeze"):
        S.freeze(r)


def test_aggregate_refuses_a_changed_bootstrap(roots, monkeypatch):
    r, d = roots
    cov = S.write_coverage(S.coverage(r), d["rex"] / "cov")
    S.freeze(r)
    monkeypatch.setattr(S, "BOOT", 300)
    with pytest.raises(RuntimeError, match="bootstrap"):
        S.aggregate(r, coverage_path=Path(cov["dir"]) / "coverage.json")


# ------------------------------------------------------------------------------------------------ detectors and statistics
def test_detect():
    a = np.linspace(0.1, 0.2, 10)
    assert "input_independent_output" in [f[0] for f in S.detect({v: a.copy() for v in S.VIEWS_V2}, ("U256",), {"U256": 1.0})]
    varied = {v: a * (1 + i) for i, v in enumerate(S.VIEWS_V2)}
    fl = [f[0] for f in S.detect(varied, ("U256",), {"U256": 1.0})]
    assert "input_independent_output" not in fl and "near_constant_output" not in fl
    near = {v: a + 1e-6 * i for i, v in enumerate(S.VIEWS_V2)}
    assert "near_constant_output" in [f[0] for f in S.detect(near, ("U256",), {"U256": 1.0})]
    bad = {v: None for v in S.VIEWS_V2}
    bad["U256"] = np.full(10, 2.0)
    assert [f[0] for f in S.detect(bad, ("U256",), {"U256": 0.5})] == ["own_view_error_at_least_1", "own_view_worse_than_training_mean"]


def test_paired_and_shared_resamples():
    from pdeobs.revision.stats import ParentResamples
    ids = ["p%d" % i for i in range(9)]
    reg = {i: REGIMES[k % 3] for k, i in enumerate(ids)}
    res = ParentResamples(ids, reg, boot=100, seed=S.BOOT_SEED)
    for row in res.R:
        assert Counter(reg[res.ids[j]] for j in row) == Counter(reg.values())
    d = np.full(9, 0.5)
    out = S._paired(res, d)
    assert out["mean_diff"] == pytest.approx(0.5) and out["ci95"] == pytest.approx([0.5, 0.5]) and out["share_b_better"] == 1.0
    d[3] = np.inf
    out = S._paired(res, d)
    assert out["mean_diff"] is None and out["ci95"] is None and out["n_nonfinite"] == 1 and out["finite_subset"]["n"] == 8


# ------------------------------------------------------------------------------------------------ end to end (one setting) + R04 recompute
def _e2e(r, d):
    oct_ = d["oct"]
    ids, regs = v2_ids()
    cohorts = (("fno", "V4C", 0.03), ("voronoi_cnn", "P4", 0.02), ("cno_classic", "V4C", 0.04), ("senseiver", "V4C", 0.25))
    for token, cohort, base in cohorts:
        for p, mult in (("U256", 1.0), ("MXR3_K256", 1.5)):
            for sd in S.SEEDS:
                rid = "%s__poisson__ell009__%s__%s__s%d" % (cohort, token, p, sd)
                write_run(oct_, rid, S.VIEWS_V2, ids, regs, base * mult * (1 + 0.01 * (sd - 1101)),
                          constant=(token == "senseiver" and p == "U256" and sd == 1101),
                          drop=("C256", ids[0]) if (token == "fno" and p == "MXR3_K256" and sd == 1103) else None)
    write_classical(oct_, "V4cls__poisson__ell009", S.VIEWS_V2, ids, inf_at=("C256", 2))
    cov = S.write_coverage(S.coverage(r), d["rex"] / "cov")
    S.freeze(r)
    res = S.aggregate(r, coverage_path=Path(cov["dir"]) / "coverage.json")
    out = S.write_aggregate(res, d["rex"] / "agg")
    return Path(cov["dir"]) / "coverage.json", Path(out["dir"]), res


def test_aggregate_end_to_end(roots):
    r, d = roots
    cov_path, agg, res = _e2e(r, d)
    rep = json.loads((agg / "aggregate.json").read_text())
    assert rep["populations"]["PM|test"]["n"] == SMALL_N and rep["populations"]["PM|test"]["regime_counts"] == {"high": 3, "low": 3, "medium": 3}
    assert rep["outputs"] and rep["frozen"]["sha256"] and rep["code"]["ported_from"]["sha256"] == S.SOURCE["sha256"]
    with open(agg / "named.csv", newline="", encoding="utf-8") as f:
        named = {x["comparison_id"]: x for x in csv.DictReader(f)}
    assert len(named) == 1140
    x = named["MIXvsU256|PM|test|U256|FNO"]
    assert x["status"] == "computed" and float(x["mean_diff"]) > 0 and x["ci95_lo"] and x["seed_sd_of_diffs"]
    assert json.loads(x["seed_diffs"]).keys() == {"1101", "1102", "1103"}
    assert named["MIXvsU256|PM|test|C256|FNO"]["status"].startswith("FNO|MIX incomplete") and "1103" in named["MIXvsU256|PM|test|C256|FNO"]["status"]
    x = named["vsCOV|PM|test|C256|Voronoi-CNN|U256"]
    assert x["status"] == "computed" and x["n_nonfinite"] == "1" and x["mean_diff"] == ""
    assert named["vsCOV|PM|test|U256|Voronoi-CNN|U256"]["n_nonfinite"] == "0"
    assert "withheld" in named["MIXvsU256|PM|test|U256|RINO"]["status"] and "withheld" in named["PAIR|PM|test|U256|RINO-FNO|U256"]["status"]
    assert named["PAIR|PM|test|U256|CNO-FNO|U256"]["status"] == "computed"
    assert named["MIXvsU256|PR|test|U256|FNO"]["status"].startswith("withheld: no population")
    # the computed mean difference is the parent mean of the seed-mean errors (the frozen definition), recomputed by hand
    mix = np.mean([errors(0.03 * 1.5 * (1 + 0.01 * (sd - 1101)), "U256", SMALL_N) for sd in S.SEEDS], axis=0)
    u = np.mean([errors(0.03 * (1 + 0.01 * (sd - 1101)), "U256", SMALL_N) for sd in S.SEEDS], axis=0)
    assert float(named["MIXvsU256|PM|test|U256|FNO"]["mean_diff"]) == pytest.approx(float(np.mean(mix - u)), rel=1e-12)
    with open(agg / "flags.csv", newline="", encoding="utf-8") as f:
        flagged = {(z["run_id"], z["flag"]) for z in csv.DictReader(f)}
    assert ("V4C__poisson__ell009__senseiver__U256__s1101", "input_independent_output") in flagged
    with open(agg / "failures.csv", newline="", encoding="utf-8") as f:
        kinds = Counter(z["kind"] for z in csv.DictReader(f))
    assert kinds["classical_nonfinite"] == 1 and kinds["block_identity_mismatch"] == 1 and kinds["pathology_flag"] >= 1
    with gzip.open(agg / "per_record" / "PM__test.csv.gz", "rt", encoding="utf-8") as f:
        pr = list(csv.DictReader(f))
    assert len(pr) == ((4 * 2 * 3 * 7 - 1) + 4 * 7) * SMALL_N
    with open(agg / "cells_seedmean.csv", newline="", encoding="utf-8") as f:
        sm = {(z["arm"], z["view"]): z for z in csv.DictReader(f)}
    assert sm[("FNO|U256", "U256")]["n_seeds_valid"] == "3" and sm[("FNO|MIX", "C256")]["n_seeds_valid"] == "2"


def test_recompute_named_from_the_export_and_a_negative_control(roots):
    r, d = roots
    cov_path, agg, res = _e2e(r, d)
    rep = S.recompute_named(agg, cov_path, S.frozen_path(r))
    fam = rep["families"]["named.csv"]
    assert rep["passed"] and fam["rows"] == fam["stored_rows"] == 1140 and fam["status_or_field_differences"] == 0
    assert fam["max_abs_numeric_difference"] <= 1e-12 and fam["by_state"]["computed"] > 0
    bad = d["rex"] / "agg_bad"
    shutil.copytree(agg, bad)
    p = bad / "per_record" / "PM__test.csv.gz"
    with gzip.open(p, "rt", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    k = next(i for i, x in enumerate(rows) if i and x[5] == "FNO|U256" and x[2] == "U256")
    rows[k][11] = repr(float(rows[k][11]) * 1.01)                     # a perturbed stored value must fail the receipt
    with gzip.open(p, "wt", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    assert not S.recompute_named(bad, cov_path, S.frozen_path(r))["passed"]


# ------------------------------------------------------------------------------------------------ admission of a labelled adaptation
ADM_LABEL = "RINO, PDE-OBS task adaptation (v2 dictionary), fidelity limits stated"


def test_admission_records_are_checked_and_mark_the_admitted_slots(roots):
    r, d = roots
    S.freeze(r)
    res_root = d["rex"] / "results"
    glob = str(res_root / "stageA_rino" / "x5b" / "v2" / "final" / "per_record_x5v2__{pde}__{ell}__RINO__{protocol}__s{seed}.csv.gz")
    vp = res_root / "stageA_rino" / "r7" / "v2" / "verdict.json"
    vp.parent.mkdir(parents=True)
    vp.write_text(json.dumps({"verdict": "adaptation_with_fidelity_gap", "static5_verdict": {"qualified": False, "recipe": "x5v2",
                                                                                             "per_record_glob": glob, "label": ADM_LABEL}}))
    ver = S._verdict_record(vp)
    base_p = S.frozen_path(r)
    base = json.loads(base_p.read_text())
    doc = S.adapted_frozen_document("rino", ADM_LABEL, "E-0016", ver, base, base_p, r)
    assert doc["named_comparisons"]["family_size"] == 196 and doc["presence_at_freeze"]["n_present"] == 0
    fp = S.adapted_frozen_path("rino", r)
    fp.write_text(json.dumps(doc))
    ap = S.admission_path("rino", r)
    ap.parent.mkdir(parents=True)
    rec = {"schema": S.ADMISSION_SCHEMA, "method": "RINO", "status": S.ADMITTED, "label": ADM_LABEL, "decision": "E-0016",
           "settings": ["PM", "PR", "DM", "DR"], "uncovered": S.ADMITTABLE["rino"]["uncovered"],
           "verdict": {k: ver[k] for k in ("path", "sha256", "schema", "verdict", "qualified")},
           "source": {"per_record_glob": glob, "recipe": "x5v2"}, "frozen_adapted": {"path": str(fp), "sha256": S._sha256(fp)}}
    ap.write_text(json.dumps(rec))
    assert set(S.admissions(r)) == {"RINO"}
    rows = rows_of(S.coverage(r))
    x = rows["S5|PM|RINO|U256|s1101"]
    assert x["status"] == S.ADMITTED and x["run_state"] == "absent" and x["adaptation_label"] == ADM_LABEL and x["decision"] == "E-0016"
    assert rows["S5|RPB|RINO|U256|s1101"]["status"] == "MISSING" and "no runs on RPB" in rows["S5|RPB|RINO|U256|s1101"]["reason"]
    assert rows["S5|PR|RINO|MIX|s1102"]["history"][0]["class"] == "UNQUALIFIED"
    vp.write_text(vp.read_text() + " ")                              # the verdict changed after the admission: refused
    with pytest.raises(RuntimeError, match="changed since the admission"):
        S.admissions(r)


# ------------------------------------------------------------------------------------------------ gated: rex bridge and stored results
@pytest.mark.skipif(not (REX and REB and os.path.isdir(REX) and os.path.isdir(REB)), reason="PDEOBS_REX_CODE / PDEOBS_REBUTTAL_CODE not set")
def test_design_equals_rex_static5_in_a_separate_process(tmp_path):
    from pdeobs.bench.adapters import campaign as CB
    b = CB.from_env("rex", allow_tree_pdeobs=True)
    assert CB.call(b, "rex.static5:named_comparisons", workdir=tmp_path / "a").value == S.named_comparisons()
    theirs = CB.call(b, "rex.static5:plan", workdir=tmp_path / "b").value
    mine = S.plan()
    assert [x["slot_id"] for x in theirs] == [x["slot_id"] for x in mine]
    assert [(x["primary"] or {}).get("run_id") for x in theirs] == [(x["primary"] or {}).get("run_id") for x in mine]
    comps = S.named_comparisons()
    got = CB.call(b, "rex.static5:adapted_comparisons", comps, "RINO", ["PM", "PR", "DM", "DR"], workdir=tmp_path / "c").value
    assert got == S.adapted_comparisons(comps, "RINO", ["PM", "PR", "DM", "DR"])
    assert CB.call(b, "rex.static5:protocol", "RPB", "MIX", workdir=tmp_path / "d").value == S.protocol("RPB", "MIX")


@pytest.mark.skipif(not (REXR and os.path.isfile(os.path.join(REXR or "", "static5", "frozen_static5_named.json"))),
                    reason="PDEOBS_BENCH_REX_RESULTS not set: stored STATIC-5 files skipped")
def test_stored_frozen_file_and_final_coverage():
    from pdeobs.bench.analyses.x5 import FINAL_AGGREGATES
    fr = json.loads((Path(REXR) / "static5" / "frozen_static5_named.json").read_text(encoding="utf-8"))
    assert S.check_frozen_named(fr)["family_size"] == 1140
    cov = json.loads((Path(REXR) / FINAL_AGGREGATES["static5"]["coverage"]).read_text(encoding="utf-8"))
    counts = Counter(r["status"] for r in cov["rows"])
    assert dict(counts) == FINAL_AGGREGATES["static5"]["recorded"]["coverage_static5_and_fno2x2"]
    assert cov["utc"] > fr["utc"]                                     # the final coverage was made after the freeze


@pytest.mark.skipif(not (HEAVY and REXR and os.path.isdir(os.path.join(REXR or "", "static5", "aggregate", "20261113T032817Z_adm1"))),
                    reason="PDEOBS_BENCH_P3D_HEAVY=1 and PDEOBS_BENCH_REX_RESULTS needed: R04 STATIC-5 recompute skipped")
def test_r04_static5_named_comparisons_recomputed_from_the_final_export():
    from pdeobs.bench.analyses.x5 import FINAL_AGGREGATES
    base = Path(REXR)
    fa = FINAL_AGGREGATES["static5"]
    rep = S.recompute_named(base / fa["aggregate"], base / fa["coverage"], base / fa["frozen"],
                            adapted_json={m: base / p for m, p in fa["adapted_frozen"].items()})
    assert rep["passed"], rep
    assert rep["families"]["named.csv"]["by_state"]["computed"] == fa["recorded"]["named_computed"]
    assert rep["families"]["named_adapted.csv"]["rows"] == fa["recorded"]["named_adapted_rows"]
