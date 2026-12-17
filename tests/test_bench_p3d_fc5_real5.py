"""pdeobs.bench.analyses.x5_fc5 / x5_real5 / x5 (component A13, FORECAST-5 and REAL-5): the per-record store and its rules, the
75 + 15 slot coverage, the paired comparisons against the hybrid, the SDIFT admission loader, the reuse check, the frozen rule
check, the KS collect step, an end-to-end FORECAST-5 aggregate on tiny files; REAL-5 N1-N6 (130 paired comparisons), the run
aggregation rule and an end-to-end REAL-5 aggregate on synthetic per-record files (no data).

Gated tests (skip cleanly; skips are not passes):
  PDEOBS_REX_CODE + PDEOBS_REBUTTAL_CODE   rex.real5.named_comparisons / rex.fc5.coverage_rows equal the ports (separate process)
  PDEOBS_BENCH_REX_RESULTS                 the stored frozen rule files (fc5/frozen/frozen_aggregate.json, real5/frozen_xw256.json)
                                           pass the frozen-file checks; the final FORECAST-5 coverage has the recorded counts"""
from __future__ import annotations

import csv
import gzip
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from pdeobs.bench.analyses import x5 as X
from pdeobs.bench.analyses import x5_fc5 as F
from pdeobs.bench.analyses import x5_real5 as R
from pdeobs.bench.rules import sha256_file, write_once_json
from pdeobs.bench.stats import pf5_paired

REX = os.environ.get("PDEOBS_REX_CODE")
REB = os.environ.get("PDEOBS_REBUTTAL_CODE")
REXR = os.environ.get("PDEOBS_BENCH_REX_RESULTS")
needs_rex = pytest.mark.skipif(not (REX and REB and os.path.isdir(REX) and os.path.isdir(REB)), reason="PDEOBS_REX_CODE / PDEOBS_REBUTTAL_CODE not set")


def _gz(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return path


def _recs(n, fam="heat"):
    regs = ("low", "medium", "high")
    return ["seed-20260804/%s/periodic/smooth_grf/%s/%06d" % (fam, regs[i % 3], i) for i in range(n)]


# ------------------------------------------------------------------------------------------------ FORECAST-5 store and rules
def test_store_per_record_mean_and_crosscheck():
    st = F.Store()
    st.put("heat", "R50", "fno", 1101, "low/000001", joint=0.1, hor=(0.1, 0.2, 0.3), regime="low", src="a")
    st.put("heat", "R50", "fno", 1102, "low/000001", joint=float("nan"))
    st.put("heat", "R50", "fno", 1101, "low/000002", joint=0.2)
    st.put("heat", "R50", "fno", 1102, "low/000002", joint=0.4)
    pr, seeds, sm = F.per_record_mean(st.v[("heat", "R50", "fno")])
    assert seeds == ["1101", "1102"] and math.isnan(pr["low/000001"]) and pr["low/000002"] == pytest.approx(0.3)
    assert sm["1101"] == pytest.approx(0.15) and sm["1102"] == pytest.approx(0.4)
    assert F.mean_of(pr) == (pytest.approx(0.3), 1, 1)
    assert F.seed_sd({"a": 1.0, "b": 3.0}) == pytest.approx(math.sqrt(2.0)) and F.seed_sd({"a": 1.0, "b": None}) is None
    st.camp[("heat", "R50", "fno", "1101", "low/000002")] = 0.2
    st.camp[("heat", "R50", "fno", "1101", "low/000009")] = 0.5
    cc = st.crosscheck()
    assert cc["compared"] == 1 and cc["n_mismatches"] == 1
    assert F.rid("seed-20260804/heat/periodic/smooth_grf/low/000007") == "low/000007"
    assert all(math.isnan(x) for x in F.hz_of({"status": "numerical_failure", "h1": "0.1", "h2": "0.1", "h3": "0.1"}))
    h = F.hz_of({"status": "ok", "h1": "0.1", "h2": "0.2", "h3": "x"})
    assert h[:2] == (0.1, 0.2) and math.isnan(h[2])


def test_paired_is_pf5_paired_and_needs_ten_records():
    a = {"r%02d" % i: 0.1 + 0.01 * i for i in range(12)}
    b = {k: v + 0.05 for k, v in a.items()}
    reg = {k: ("low", "high")[i % 2] for i, k in enumerate(sorted(a))}
    got = F.paired(reg, "heat", a, b)
    want = pf5_paired(a, b, reg, ks=False, boot=10000, seed=20261109)
    assert got == want and got["delta"] == pytest.approx(0.05)
    assert F.paired(reg, "kuramoto_sivashinsky", a, b) == pf5_paired(a, b, reg, ks=True)
    assert F.paired(reg, "heat", {k: a[k] for k in list(a)[:9]}, b) is None and F.paired(reg, "heat", None, b) is None


def _fill(st, fam, method, seeds, views, n, base=0.1, short=None):
    for s in seeds:
        for v in views:
            m = n - 1 if short == (s, v) else n
            for i, r in enumerate(_recs(m, fam)):
                st.put(fam, v, method, s, F.rid(r), joint=base + 0.001 * i, hor=(base, base, base), regime=r.split("/")[4])


def test_coverage_rows_statuses_and_counts():
    st = F.Store()
    _fill(st, "heat", "hybrid", (1101, 1102, 1103), F.VIEWS_2D, 200)
    _fill(st, "heat", "fno", (1101, 1102, 1103), F.VIEWS_2D, 200, short=(1102, "BD"))
    _fill(st, "heat", "cno", (1101,), F.VIEWS_2D, 200)
    sd = {"qualified": False, "reason": "MISSING: Stage A verdict = not qualified (x)"}
    rows = F.coverage_rows(st, {("heat", "deeponet", 1101): "custom reason"}, sd, families=("heat",))
    by = {(r["method"], r["seed"]): r for r in rows}
    assert len(rows) == 6 * 3
    assert by[("hybrid", 1101)]["status"] == "EXISTS" and by[("hybrid", 1101)]["cohort"] == "pf5-20261109"
    assert by[("fno", 1102)]["status"] == "MISSING" and "199 of 200" in by[("fno", 1102)]["reason"]
    assert by[("cno", 1101)]["status"] == "NEW" and by[("cno", 1102)]["status"] == "MISSING"
    assert by[("deeponet", 1101)]["reason"] == "custom reason" and by[("sdift", 1103)]["reason"].startswith("MISSING: Stage A")
    adm = {"sdift": {"data_method": "sdift_adapt", "label": "L", "verdict": "unqualified_local_adaptation", "decision": "E-0019"}}
    rows = F.coverage_rows(st, {}, sd, families=("heat",), admitted=adm)
    s = [r for r in rows if r["method"] == "sdift"]
    assert all(r["status"] == F.ADMITTED and r["data_state"] == "absent" and r["decision"] == "E-0019" for r in s)
    allrows = F.coverage_rows(F.Store(), {}, sd)
    assert sum(1 for r in allrows if r["method"] in F.SLOT_METHODS) == 75 and sum(1 for r in allrows if r["method"] == "ctrl_fullstate") == 15


def test_table_main_delta_against_the_hybrid():
    st = F.Store()
    _fill(st, "heat", "hybrid", (1101, 1102, 1103), ("R50",), 30, base=0.1)
    _fill(st, "heat", "fno", (1101, 1102, 1103), ("R50",), 30, base=0.3)
    rows = F.table_main(st)
    r = next(x for x in rows if x["method"] == "fno" and x["view"] == "R50")
    assert r["baseline"] == "hybrid" and r["delta_vs_baseline"] == pytest.approx(0.2) and r["n_paired"] == 30
    assert r["cohort"] == "pf5-20261109" and r["seed_semantics"] == "training seed" and r["baseline_better"] is True
    h = next(x for x in rows if x["method"] == "hybrid" and x["view"] == "R50")
    assert h["delta_vs_baseline"] is None
    assert len(F.table_horizons(st)) == 2 * 3 and any(x["seed"] == "sd" for x in F.table_seeds(st))


def test_labels_with_admission_order_and_flags():
    active = {"sdift": {"label": "SDIFT, local adaptation (unqualified, s8 v2)", "decision": "E-0019",
                        "verdict": {"verdict": "unqualified_local_adaptation"}}}
    lab = F.labels_with(active)
    keys = list(lab)
    assert keys.index("sdift_adapt") == keys.index("sdift_single") + 1 and keys.index("sdift_adapt_single") == keys.index("sdift_adapt") + 1
    assert lab["sdift_adapt"][0].endswith("mean of the posterior draws") and F.labels_with({}) is F.LABELS
    fl = F.adapted_flags(active)
    assert fl["sdift_adapt_single"]["admission"] == F.ADMITTED and F.adapted_slots(active)["sdift"]["data_method"] == "sdift_adapt"


SD_HEADER = ["family", "view", "seed", "sample_id", "regime", "status", "rel_l2_joint", "h1", "h2", "h3", "kind", "draw"]


def test_load_sdift_adapted_refuses_repeated_records_and_counts_skipped_kinds(tmp_path):
    adm = {"decision": "E-0019", "verdict": {"verdict": "unqualified_local_adaptation"}}
    r0 = _recs(1)[0]
    rows = [["heat", "R50", 1101, r0, "low", "ok", 0.4, 0.4, 0.4, 0.4, "mean_of_draws", ""],
            ["heat", "R50", 1101, r0, "low", "ok", 0.5, 0.5, 0.5, 0.5, "single", 0],
            ["heat", "R50", 1101, r0, "low", "ok", 0.7, 0.7, 0.7, 0.7, "single", 1],
            ["heat", "R50", 1101, r0, "low", "ok", 0.9, 0.9, 0.9, 0.9, "odd_kind", 0]]
    _gz(tmp_path / "a" / "heat" / "s1101" / "per_record_s1101.csv.gz", SD_HEADER, rows)
    st = F.Store()
    info = F.load_sdift_adapted(st, tmp_path / "a", adm)
    assert info["skipped_kinds"] == {"odd_kind": 1} and info["rows_used"] == 3
    assert st.v[("heat", "R50", "sdift_adapt")]["1101"]["low/000000"] == pytest.approx(0.4)
    assert st.v[("heat", "R50", "sdift_adapt_single")]["1101"]["low/000000"] == pytest.approx(0.6)
    _gz(tmp_path / "a" / "heat" / "s1101b" / "per_record_s1101.csv.gz", SD_HEADER, rows[:1])
    with pytest.raises(RuntimeError, match="repeated SDIFT record"):
        F.load_sdift_adapted(F.Store(), tmp_path / "a", adm)


def test_reuse_check_and_frozen_rule_check(tmp_path):
    main = [{"family": "heat", "view": "R50", "method": "fno", "mean_rel_l2": 0.25, "delta_vs_baseline": 0.1, "ci_lo": 0.05, "ci_hi": 0.15}]
    p = tmp_path / "table1.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["family", "view", "method", "status", "mean_rel_l2", "delta_vs_hybrid", "ci_lo", "ci_hi"])
        w.writeheader()
        w.writerow({"family": "heat", "view": "R50", "method": "fno", "status": "ok", "mean_rel_l2": 0.25, "delta_vs_hybrid": 0.1,
                    "ci_lo": 0.05, "ci_hi": 0.15})
    assert F.reuse_check(main, p)["state"] == "ok"
    main[0]["ci_hi"] = 0.16
    rc = F.reuse_check(main, p)
    assert rc["state"] == "mismatch" and rc["n_mismatches"] == 1 and F.reuse_check(main, tmp_path / "x.csv")["state"] == "missing"
    root = tmp_path / "res"
    for name in F.FROZEN_RULES:
        write_once_json(root / "fc5" / "frozen" / name, F.frozen_rule_document(name))
        assert F.require_frozen(root, name)["sha256"] == sha256_file(root / "fc5" / "frozen" / name)
    d = json.loads((root / "fc5" / "frozen" / "frozen_aggregate.json").read_text())
    d["rule"]["bootstrap"]["seed"] = 1
    (root / "fc5" / "frozen" / "frozen_aggregate.json").write_text(json.dumps(d))
    with pytest.raises(RuntimeError, match="differs"):
        F.require_frozen(root, "frozen_aggregate.json")
    with pytest.raises(RuntimeError, match="missing"):
        F.require_frozen(tmp_path / "none", "frozen_aggregate.json")


def test_ks_collect_combines_three_verified_seeds(tmp_path):
    for s in F.SEEDS:
        rows = [["kuramoto_sivashinsky", "KU64", "cno", s, "ks/%05d" % i, "ks", "ok", 0.1, 0.1, 0.1, 0.1, ""] for i in range(3)]
        p = _gz(tmp_path / ("per_record_s%d.csv.gz" % s), F.HEADER_NEURAL, rows)
        (tmp_path / ("final_s%d.json" % s)).write_text(json.dumps({"files": {p.name: sha256_file(p)}, "views": {"KU64": {"mean": 0.1, "failed": 0}},
                                                                   "train": {"seconds": 1.0}}))
    out = F.ks_collect(tmp_path)
    assert len(out["rows"]) == 9 and out["summary"]["KU64|1102"] == {"mean": 0.1, "failed": 0} and len(out["test_ids"]) == 3
    (tmp_path / "final_s1103.json").write_text(json.dumps({"files": {"per_record_s1103.csv.gz": "0" * 64}}))
    with pytest.raises(RuntimeError, match="digest"):
        F.ks_collect(tmp_path)


def test_fc5_aggregate_end_to_end_on_tiny_files(tmp_path):
    res_root, pf5 = tmp_path / "rex", tmp_path / "pf5"
    for name in F.FROZEN_RULES:
        write_once_json(res_root / "fc5" / "frozen" / name, F.frozen_rule_document(name))
    rows = []
    for meth, base in (("hybrid", 0.1), ("fno", 0.2)):
        for s in F.SEEDS:
            for i, r in enumerate(_recs(12)):
                rows.append([meth, "heat", "R50", s, F.rid(r), r.split("/")[4], base + 0.001 * i])
    _gz(pf5 / "aggregate_per_record" / "per_record_scores.csv.gz", ["method", "family", "view", "seed", "record", "regime", "rel_l2_joint_or_u0"], rows)
    res = F.aggregate(results_root=res_root, pf5_results=pf5, no_reuse_check=True)
    s = res["summary"]
    assert s["coverage"]["slots"] == 75 and sum(s["coverage"]["by_status"].values()) == 75 and s["sdift"]["qualified"] is False
    main = {(r["family"], r["view"], r["method"]): r for r in res["tables"]["table_main.csv"]}
    assert main[("heat", "R50", "fno")]["delta_vs_baseline"] == pytest.approx(0.1)
    out = F.write_aggregate(res, tmp_path / "out")
    assert set(json.loads((Path(out["dir"]) / "aggregate.json").read_text())["files"]) == {
        "per_record_fc5.csv.gz", "table_main.csv", "table_extra_pairs.csv", "table_horizons.csv", "table_seeds.csv", "coverage_75.csv",
        "coverage_control.csv"}
    with pytest.raises(FileExistsError):
        F.write_aggregate(res, tmp_path / "out")


# ------------------------------------------------------------------------------------------------ REAL-5
def test_real5_named_comparisons_and_frozen_check():
    nc = R.named_comparisons()
    assert [c["id"] for c in nc] == ["N1", "N2", "N3", "N4", "N5", "N6"]
    ex = R.expanded_comparisons()
    assert len(ex) == 130 and Counter(e[0] for e in ex) == {"N1": 20, "N2": 40, "N3": 10, "N4": 20, "N5": 20, "N6": 20}
    assert all(e[3] == "XW256" and e[5] == "U256@x5" for e in ex if e[0] in ("N1", "N5"))
    assert R.check_frozen_named({"named_comparisons": nc, "bootstrap": {"B": 2000, "seed": 0}})["expanded"] == 130
    bad = json.loads(json.dumps(nc))
    bad[1]["views"] = bad[1]["views"][:4]
    with pytest.raises(RuntimeError):
        R.check_frozen_named({"named_comparisons": bad})
    with pytest.raises(RuntimeError):
        R.check_frozen_named({"named_comparisons": nc, "bootstrap": {"B": 1000, "seed": 0}})
    assert R.describe()["coverage_rows"] == 120


def test_run_vector_rule():
    vals = {(("net", "fno", "U256"), "test_in", "U256", "rel_hidden"): {
        1101: {"1/20": 0.1, "1/60": 0.3, "2/20": float("nan"), "2/60": 0.4, "3/20": 0.5},
        1102: {"1/20": 0.2, "2/20": 0.2}}}
    rv = R.run_vector_of(vals, ("net", "fno", "U256"), "test_in", "U256", "rel_hidden")
    assert rv["runs"] == 2 and rv["seeds"] == 2 and rv["records"] == 7 and rv["nonfinite"] == 1
    assert rv["vec"]["1"] == pytest.approx((0.2 + 0.2) / 2) and rv["vec"]["2"] == pytest.approx((0.4 + 0.2) / 2)
    assert R.run_vector_of(vals, ("cls", "covariance"), "test_in", "U256", "rel_hidden") is None
    assert R.arm_label(("net", "voronoi", "MXR2")) == "voronoi MXR2" and R.arm_label(("cls", "gappy_pod")) == "gappy_pod"


def _real5_fixture(tmp_path):
    runs_in, runs_out = [str(i) for i in range(1, 11)], [str(i) for i in range(11, 21)]
    sup = tmp_path / "support.json"
    sup.write_text(json.dumps({"split_runs": {"test_in": runs_in, "test_out": runs_out}}))
    keys = {"test_in": ["%s/20" % r for r in runs_in], "test_out": ["%s/20" % r for r in runs_out]}
    std_h = ["run", "part", "view", "key", "rel_hidden", "rel_V", "rel_all", "nrmse_u_hidden", "nrmse_v_hidden"]
    net_h = ["run", "part", "view", "key"] + list(R.METRICS)
    nets_root, entries = tmp_path / "nets", []
    for s in R.SEEDS:
        run = "fno__U256__s%d" % s
        stored = _gz(tmp_path / "stored" / run / "per_record.csv.gz", std_h,
                     [[run, part, v, k, 0.1 + 0.001 * j, 0.1, 0.1, 0.1, 0.1] for part in R.PARTS for v in R.STD_VIEWS for j, k in enumerate(keys[part])])
        entries.append({"run": run, "method": "fno", "protocol": "U256", "seed": s, "stored_primary": {"path": str(stored)}})
        _gz(nets_root / run / "per_record.csv.gz", net_h,
            [[run, part, v, k] + [(0.2 if v == "XW256" else 0.1) + 0.001 * j] * len(R.METRICS)
             for part in R.PARTS for v in ("U256@x5", "XW256") for j, k in enumerate(keys[part])])
    cls_h = ["method", "part", "view", "key", "rel_hidden", "rel_V", "nrmse_u_hidden", "nrmse_v_hidden"]
    cstored = _gz(tmp_path / "stored_cls.csv.gz", cls_h, [[m, part, v, k, 0.15, 0.15, 0.15, 0.15] for m in R.CLASSICAL for part in R.PARTS
                                                          for v in R.STD_VIEWS for k in keys[part]])
    frozen = {"networks": entries, "inputs": {"classical_per_record": {"path": str(cstored)}}, "named_comparisons": R.named_comparisons(),
              "bootstrap": {"B": 2000, "seed": 0}}
    fz = tmp_path / "frozen_xw256.json"
    fz.write_text(json.dumps(frozen))
    for e in entries:
        (nets_root / e["run"] / "summary.json").write_text(json.dumps({"frozen_sha256": sha256_file(fz)}))
    cdir = tmp_path / "classical"
    _gz(cdir / "per_record.csv.gz", ["method", "part", "view", "key", "rel_hidden", "rel_V", "nrmse_u_hidden", "nrmse_v_hidden", "rel_E_hidden",
                                     "rel_outE_hidden"],
        [[m, part, v, k] + [0.3 if v == "XW256" else 0.15] * 6 for m in R.CLASSICAL for part in R.PARTS for v in ("U256@x5", "XW256") for k in keys[part]])
    (cdir / "summary.json").write_text(json.dumps({"frozen_sha256": sha256_file(fz)}))
    return fz, nets_root, cdir, sup


def test_real5_aggregate_end_to_end(tmp_path):
    fz, nets, cdir, sup = _real5_fixture(tmp_path)
    res = R.aggregate(frozen_file=fz, nets_root=nets, classical_dir=cdir, support_json=sup, verdict_path=tmp_path / "absent.json")
    assert len(res["comparisons"]) == 130 and len(res["coverage"]) == 120
    n1 = [c for c in res["analysis"]["comparisons"] if c["id"] == "N1" and c["a"][0] == "fno U256" and c["part"] == "test_in"][0]
    assert n1["n"] == 10 and n1["mean_diff"] == pytest.approx(0.1) and n1["sign"].startswith("a - b")
    n6 = [c for c in res["analysis"]["comparisons"] if c["id"] == "N6" and c["part"] == "test_out"][0]
    assert n6["mean_diff"] == pytest.approx(0.0)
    missing = [c for c in res["analysis"]["comparisons"] if c.get("status") == "missing input"]
    assert missing and all(c["a"][0] != "fno U256" or c["id"] != "N1" for c in missing)
    cov = Counter(r[4] for r in res["coverage"])
    assert cov["MISSING"] >= 20 and cov["NEW_X5"] > 0 and all(r[4] == "MISSING" for r in res["coverage"] if r[0] == "rino")
    out = R.write_aggregate(res, tmp_path / "agg")
    assert out["comparisons"] == 130 and (Path(out["dir"]) / "analysis.json").is_file()
    (nets / "fno__U256__s1101" / "summary.json").write_text(json.dumps({"frozen_sha256": "0" * 64}))
    with pytest.raises(RuntimeError, match="another frozen file"):
        R.aggregate(frozen_file=fz, nets_root=nets, classical_dir=cdir, support_json=sup, verdict_path=tmp_path / "absent.json")


def test_x5_run_dispatch_and_describe():
    for name in X.ANALYSES:
        out = X.run({"analysis": name, "step": "describe"})
        assert out["component"] == "A13" and out["study"] == name
    with pytest.raises(ValueError):
        X.run({"analysis": "other"})
    with pytest.raises(ValueError):
        X.run({"analysis": "static5", "step": "nope"})
    d = X.describe()
    assert d["static5"]["named_comparisons"] == 1140 and d["static5"]["adapted_family_rino"] == 196 and d["static5"]["slots"] == 180
    assert d["forecast5"]["slots"] == 75 and d["forecast5"]["control_slots"] == 15 and d["real5"]["expanded"] == 130


# ------------------------------------------------------------------------------------------------ gated
@needs_rex
def test_real5_and_fc5_designs_equal_rex(tmp_path):
    from pdeobs.bench.adapters import campaign as CB
    b = CB.from_env("rex", allow_tree_pdeobs=True)
    assert CB.call(b, "rex.real5:named_comparisons", workdir=tmp_path / "a").value == R.named_comparisons()
    reg = {"r%02d" % i: ("low", "high")[i % 2] for i in range(12)}
    a = {k: 0.1 + 0.01 * i for i, k in enumerate(sorted(reg))}
    bb = {k: v + 0.03 for k, v in a.items()}
    assert CB.call(b, "rex.fc5:paired", reg, "heat", a, bb, workdir=tmp_path / "b").value == {k: v for k, v in F.paired(reg, "heat", a, bb).items()
                                                                                             if k != "direction"}


@pytest.mark.skipif(not (REXR and os.path.isdir(os.path.join(REXR or "", "fc5", "frozen"))), reason="PDEOBS_BENCH_REX_RESULTS not set")
def test_stored_fc5_rules_and_final_coverage():
    for name in F.FROZEN_RULES:
        F.require_frozen(REXR, name)
    fa = X.FINAL_AGGREGATES["forecast5"]
    with open(Path(REXR) / fa["aggregate"] / "coverage_75.csv", newline="", encoding="utf-8") as f:
        cov = Counter(r["status"] for r in csv.DictReader(f))
    assert dict(cov) == fa["recorded"]["coverage_75"]
    fr = json.loads((Path(REXR) / X.FINAL_AGGREGATES["real5"]["frozen"]).read_text(encoding="utf-8"))
    assert R.check_frozen_named(fr)["expanded"] == 130
