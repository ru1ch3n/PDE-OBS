"""pdeobs.bench.sdift (component F05, tier R): results-only readers of the stored SDIFT per-record layouts, the Stage A verdict and
admission records, the population checks and the plugin protocol (synthetic; no data and no SDIFT code needed).

The data-gated tests (receipt R17: schema, population, ids and labels; class T0) read the stored campaign files and skip cleanly
without them:
  PDEOBS_BENCH_REB_RESULTS   the follow-up results root (holding rev_sdift_v1/) or the rev_sdift_v1 directory itself
  PDEOBS_BENCH_REX_RESULTS   the expansion results root (holding stageA_sdift/ and fc5/)
Nothing here imports, runs or bridges SDIFT code: R17 is results-only."""
from __future__ import annotations

import ast
import csv
import gzip
import hashlib
import inspect
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from pdeobs import bench as B
from pdeobs.bench import sdift as S
from pdeobs.bench.rules import sha256_file
from pdeobs.revision.contracts import ids_sha256

REB = os.environ.get("PDEOBS_BENCH_REB_RESULTS")
REX = os.environ.get("PDEOBS_BENCH_REX_RESULTS")
needs_reb = pytest.mark.skipif(not REB or not os.path.isdir(REB), reason="PDEOBS_BENCH_REB_RESULTS not set: no follow-up results root")
needs_rex = pytest.mark.skipif(not REX or not os.path.isdir(REX), reason="PDEOBS_BENCH_REX_RESULTS not set: no expansion results root")

REV_IDS = ["rev8k-v2/ns/high/03301/ell009", "rev8k-v2/ns/low/03300/ell009", "rev8k-v2/ns/medium/03302/ell009"]
X5_IDS = ["seed-20260804/heat/periodic/smooth_grf/low/000007", "seed-20260804/heat/periodic/smooth_grf/high/000003"]
LABELS = {"cohort": ["rev"], "method": ["sdift_local"], "method_status": ["unqualified"], "permissions": [("P-FCST", "P-PRIOR-FRAMES")],
          "part": ["test"]}


def _gz(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return path


def _rev_rows(views=("U256", "C256"), draws=2, fail=("C256", 1, 0), inf=("U256", 0, 2)):
    """The row order of reb/sdift.py:386 / 395: per view, the draws over the records (kind single), then the mean of the draws."""
    rows = []
    for view in views:
        failed = set()
        for d in range(draws):
            for n, sid in enumerate(REV_IDS):
                reg = sid.split("/")[2]
                if (view, d, n) == fail:
                    failed.add(n)
                    rows.append([view, "single", d, sid, reg, "numerical_failure", "", "", "", "", "nan"])
                    continue
                j = 0.1 * (n + 1) + 0.01 * d
                joint = "inf" if (view, d, n) == inf else repr(j)
                rows.append([view, "single", d, sid, reg, "ok", joint, repr(j / 2), repr(j), repr(1.5 * j), repr(0.2 + 0.01 * n)])
        for n, sid in enumerate(REV_IDS):
            reg = sid.split("/")[2]
            if n in failed:
                rows.append([view, "mean_of_draws", draws, sid, reg, "numerical_failure", "", "", "", "", ""])
            else:
                m = 0.05 * (n + 1)
                rows.append([view, "mean_of_draws", draws, sid, reg, "ok", repr(m), repr(m), repr(m), repr(m), ""])
    return rows


def _x5_rows(seed=1101, recipe="T1_nb", views=("R50", "H"), draws=2, fail=("H", 0, 1), div=("R50", 1, 0)):
    """The row order of rex/sdift_fc5.py:332-353: per record, its draws (kind single), then the mean of the draws."""
    rows = []
    for view in views:
        for k, sid in enumerate(X5_IDS):
            reg = sid.split("/")[4]
            nonfin = ndiv = 0
            for d in range(draws):
                if (view, d, k) == fail:
                    nonfin += 1
                    rows.append(["heat", view, seed, sid, reg, "numerical_failure", "", "", "", "", "single", d, recipe, "", "", 0, "", ""])
                    continue
                dv = int((view, d, k) == div)
                ndiv += dv
                j = 0.2 + 0.1 * k + 0.01 * d
                rows.append(["heat", view, seed, sid, reg, "ok", repr(j), repr(j), repr(j), repr(j), "single", d, recipe,
                             repr(2.5 if dv else 0.3), repr(0.05), dv, "", ""])
            m = 0.15 + 0.1 * k
            ok = nonfin == 0
            rows.append(["heat", view, seed, sid, reg, "ok" if ok else "numerical_failure", repr(m) if ok else "",
                         *([repr(m)] * 3 if ok else ["", "", ""]), "mean_of_draws", "", recipe, "", "", "", nonfin, ndiv])
    return rows


def _fc5_rows(verdict=S.LABEL, methods=("sdift_adapt", "sdift_adapt_single")):
    """per_record_fc5.csv.gz with an active admission (rex/fc5.py:2280-2297): other methods carry empty admission columns."""
    info = ("ordinary information; labelled adaptation admitted by the PI (E-0019), Stage A verdict unqualified_local_adaptation: not "
            "qualified, never pooled with qualified methods")
    rows = [["heat", "R50", "hybrid", "1101", "low/000007", "low", "0.1", "0.1", "0.1", "0.1", "pf5-20261109", "ordinary", "", "", "", ""]]
    for m in methods:
        for rec, reg, v in (("low/000007", "low", 0.3), ("high/000003", "high", float("nan"))):
            rows.append(["heat", "R50", m, "1101", rec, reg, repr(v), repr(v), repr(v), repr(v), "x5-20261110", info,
                         "ADAPTATION-ADMITTED", "E-0019", S.ADMISSION_LABEL, verdict])
    return rows


# ---------------------------------------------------------------------------------------------------------------- per-record readers
def test_rev_reader_labels_every_row_and_keeps_failures(tmp_path):
    p = _gz(tmp_path / "rev_sdift_v1" / "ns_medium" / "per_record_s1101.csv.gz", S.REV_HEADER, _rev_rows())
    t = S.read_rev_per_record(p)
    assert len(t) == 2 * (6 * 5 + 3 * 4)                     # per view: 2 draws x 3 records x 5 metrics + 3 means x 4 metrics
    assert t.labels() == LABELS and t.distinct("policy") == [S.LABEL] and t.distinct("seed") == [1101]
    assert t.distinct("dataset") == ["v2:ns_ell009_ref128"]
    assert t.distinct("run_id") == ["REV-SDIFT__ns_medium__SDIFT__shared_prior_frames0to3__s1101"]
    assert {r["parent_id"] for r in t.rows} == {i.rsplit("/", 1)[0] for i in REV_IDS}
    bad = t.filter(view="C256", metric="rel_l2_joint__draw1")
    assert {r["sample_id"]: r["status"] for r in bad.rows} == {REV_IDS[0]: "failed", REV_IDS[1]: "ok", REV_IDS[2]: "ok"}
    assert math.isnan(bad.values()[REV_IDS[0]])               # a stored failure stays in the population
    assert t.filter(view="C256", metric="u0_rel_l2__draw1", sample_id=REV_IDS[0]).rows[0]["status"] == "failed"
    mean = t.filter(view="C256", metric="rel_l2_joint__mean_of_draws").values()
    assert math.isnan(mean[REV_IDS[0]]) and mean[REV_IDS[1]] == 0.05 * 2
    inf = t.filter(view="U256", metric="rel_l2_joint__draw0", sample_id=REV_IDS[2]).rows[0]
    assert inf["status"] == "failed" and inf["value"] == float("inf")     # non-finite under status ok: kept as a failure
    ch = t.source["checks"]
    assert ch["stored_failures"] == {"single": 1, "mean_of_draws": 1} and ch["ok_values_nonfinite"] == 1 and ch["failed_values_finite"] == 0
    assert ch["records"] == 3 and ch["draws"] == 2 and ch["views"] == ["U256", "C256"] and ch["ids_sha256"] == ids_sha256(REV_IDS)
    assert t.source["sha256"] == sha256_file(p) and t.source["label"] == S.LABEL and ch["problems"] == []
    back = B.read_table(t.write(tmp_path / "bench.csv.gz"))   # the labels survive the bench table format
    assert len(back) == len(t) and back.labels() == LABELS and back.distinct("policy") == [S.LABEL]
    assert len(S.read_per_record(p)) == len(t)
    only = S.read_rev_per_record(p, metrics=("rel_l2_joint",), kinds="mean_of_draws")
    assert len(only) == 2 * 3 and {S.parse_metric(m)[:2] for m in only.distinct("metric")} == {("rel_l2_joint", "mean_of_draws")}


def test_rev_reader_refuses_wrong_layouts_and_inconsistent_files(tmp_path):
    rows = _rev_rows()
    loose = _gz(tmp_path / "copy" / "sdift_rows.csv.gz", S.REV_HEADER, rows)
    with pytest.raises(S.SDIFTLayoutError):
        S.read_rev_per_record(loose)                                         # slice and seed come from the stored path
    assert len(S.read_rev_per_record(loose, slice_name="ns_medium", seed=1101)) == 84
    for kw in ({"slice_name": "ns_rough", "seed": 1101}, {"slice_name": "ns_medium", "seed": 9101}):
        with pytest.raises(S.SDIFTLayoutError):
            S.read_rev_per_record(loose, **kw)                               # ell009 ids are not NS rough records; 9101 is not formal

    def bad(name, mutate, strict=True):
        rr = [list(r) for r in rows]
        mutate(rr)
        return S.read_rev_per_record(_gz(tmp_path / name / "ns_medium" / "per_record_s1101.csv.gz", S.REV_HEADER, rr), strict=strict)

    for name, mutate in (("dup", lambda rr: rr.append(list(rr[0]))), ("kind", lambda rr: rr[0].__setitem__(1, "median")),
                         ("status", lambda rr: rr[0].__setitem__(5, "error")), ("number", lambda rr: rr[1].__setitem__(6, "abc")),
                         ("ordinal", lambda rr: rr[1].__setitem__(3, "rev8k-v2/ns/low/03000/ell009")),
                         ("regime", lambda rr: rr[1].__setitem__(4, "high")), ("u0", lambda rr: rr[-1].__setitem__(10, "0.3")),
                         ("missing", lambda rr: rr.pop(0))):
        with pytest.raises(S.SDIFTLayoutError):
            bad(name, mutate)
    assert bad("missing2", lambda rr: rr.pop(0), strict=False).source["checks"]["problems"]      # listed, not hidden
    phase1 = _gz(tmp_path / "p1" / "ns_medium" / "per_record_s1101.csv.gz", ["task", "view", "noise", "sample_id", "regime", "rel_l2"],
                 [["t", "U256", "", REV_IDS[0], "high", "0.1"]])
    stage_a = _gz(tmp_path / "records.csv.gz", list(S.STAGEA_RECORD_HEADER) + ["label"],
                  [["D1", "U256", 0, REV_IDS[0], REV_IDS[0][:-7], "high", "ok", 0.1, 0.2, 0.1, 0.2, 0.3, 0.05, "deployable"]])
    extra = _gz(tmp_path / "x" / "ns_medium" / "per_record_s1101.csv.gz", list(S.REV_HEADER) + ["extra"], [r + [""] for r in rows])
    for path in (phase1, extra):
        with pytest.raises(S.SDIFTLayoutError):
            S.read_per_record(path)
    with pytest.raises(S.SDIFTLayoutError):
        S.read_rev_per_record(phase1)
    with pytest.raises(S.SDIFTLayoutError, match="Stage A"):
        S.read_per_record(stage_a)                                           # validation diagnostics, not results


def test_x5_forecast5_reader_labels_parts_counts_and_expected_single(tmp_path):
    base = tmp_path / "stageA_sdift" / "forecast5" / "heat"
    p = _gz(base / "s1101" / "per_record_s1101.csv.gz", S.X5_HEADER, _x5_rows())
    t = S.read_x5_per_record(p)
    assert len(t) == 2 * 2 * (2 * 7 + 6)                       # views x records x (draws x 7 single metrics + 6 mean metrics)
    assert t.labels() == dict(LABELS, cohort=["x5"]) and t.distinct("policy") == [S.LABEL]
    assert t.distinct("run_id") == ["X5-FC5__heat__SDIFT__s1101"] and t.distinct("dataset") == ["paper:heat"]
    assert t.filter(view="R50", metric="diverged__draw1").values() == {X5_IDS[0]: 1.0, X5_IDS[1]: 0.0}
    mean = t.filter(view="H", metric="rel_l2_joint__mean_of_draws")
    assert {r["sample_id"]: r["status"] for r in mean.rows} == {X5_IDS[0]: "ok", X5_IDS[1]: "failed"}
    assert t.filter(view="H", metric="n_draws_nonfinite__mean_of_draws").values()[X5_IDS[1]] == 1.0
    ch = t.source["checks"]
    assert ch["stored_failures"] == {"single": 1, "mean_of_draws": 1} and ch["diverged_draws"] == 1 and ch["recipe"] == "T1_nb"
    assert ch["records"] == 2 and ch["draws"] == 2 and ch["views"] == ["R50", "H"] and t.source["part"] == "test"
    es = S.expected_single(t).filter(view="H", metric="rel_l2_joint__expected_single").values()
    assert es[X5_IDS[0]] == float(np.mean([0.2 + 0.1 * 0 + 0.01 * d for d in range(2)]))   # the FC5 rule (rex/fc5.py:2036-2041)
    assert math.isnan(es[X5_IDS[1]])                                                       # a failed draw fails the record
    summ = {"cohort": "x5-20261110", "family": "heat", "seed": 1101, "label": S.ADMISSION_LABEL, "recipe": {"R": 48},
            "choice": {"path": "/lustre/x/choice.json", "sha256": "aa" * 32, "chosen": "T1_nb"}, "views": {},
            "totals": {"n_draws": 8, "n_draws_nonfinite": 1, "n_draws_diverged": 1, "n_records_mean_nonfinite": 1},
            "files": {p.name: sha256_file(p)}, "population_test": {"n": 2, "ids_sha256": ids_sha256(X5_IDS), "rule": "heat test records"}}
    (base / "s1101" / "summary.json").write_text(json.dumps(summ), encoding="utf-8")
    sm = S.read_x5_summary(base / "s1101" / "summary.json")
    assert sm["chosen"] == "T1_nb" and sm["files"][p.name] == t.source["sha256"]
    S.require_population(t, n=2, sha256=sm["population_test"]["ids_sha256"], views=("R50", "H"))
    dev = _gz(base / "dev" / "dev_T1_nb_R50.csv.gz", S.X5_HEADER, _x5_rows(seed=9101, views=("R50",), fail=None, div=None))
    found = S.find_files(tmp_path)
    assert found["x5_per_record"] == [("heat", 1101, p)] and found["x5_summary"][("heat", 1101)] == base / "s1101" / "summary.json"
    assert found["x5_dev"] == [("heat", dev)] and found["x5_unexpected"] == []
    td = S.read_x5_per_record(dev)
    assert td.distinct("part") == ["dev_val"] and td.distinct("run_id") == ["X5-FC5-DEV__heat__SDIFT__T1_nb__s9101"]
    with pytest.raises(S.SDIFTLayoutError):
        S.read_x5_per_record(_gz(tmp_path / "t9" / "heat" / "s9101" / "per_record_s9101.csv.gz", S.X5_HEADER, _x5_rows(seed=9101)))
    with pytest.raises(S.SDIFTLayoutError):
        S.read_x5_per_record(_gz(base / "dev" / "dev_T1_nb_H.csv.gz", S.X5_HEADER, _x5_rows(views=("H",))))   # a formal seed on dev-val
    rows = _x5_rows()
    rows[-1][16] = 0                              # n_draws_nonfinite of a failed mean row no longer counts its failed draw
    with pytest.raises(S.SDIFTLayoutError):
        S.read_x5_per_record(_gz(tmp_path / "bad" / "heat" / "s1101" / "per_record_s1101.csv.gz", S.X5_HEADER, rows))
    ks = [["kuramoto_sivashinsky"] + r[1:] for r in _x5_rows()]
    with pytest.raises(S.SDIFTLabelError):
        S.read_x5_per_record(_gz(tmp_path / "ks" / "per_record_s1101.csv.gz", S.X5_HEADER, ks))             # the KS gap


def test_fc5_aggregate_reader_takes_the_admitted_sdift_rows_only(tmp_path):
    header = list(S.FC5_HEADER) + list(S.FC5_ADMISSION_COLUMNS)
    p = _gz(tmp_path / "fc5" / "aggregate" / "t1" / "per_record_fc5.csv.gz", header, _fc5_rows())
    t = S.read_fc5_aggregate(p)
    assert len(t) == 2 * 2 * 4 and t.source["skipped_methods"] == {"hybrid": 1} and t.distinct("policy") == [S.LABEL]
    assert {S.parse_metric(m)[1] for m in t.distinct("metric")} == {"mean_of_draws", "expected_single"}
    v = t.filter(view="R50", metric="rel_l2_joint__mean_of_draws").values()
    assert v["low/000007"] == 0.3 and math.isnan(v["high/000003"])
    assert {r["status"] for r in t.rows if r["sample_id"] == "high/000003"} == {"failed"}
    assert S.read_per_record(p).source["layout"] == t.source["layout"] == "x5_fc5_aggregate"
    assert S.find_files(tmp_path)["fc5_aggregate"] == [p]
    assert S.record_key(X5_IDS[0]) == "low/000007"
    for name, hdr, rows in (("q", header, _fc5_rows(methods=("sdift",))),                    # the qualified path
                            ("v", header, _fc5_rows(verdict="qualified")),                   # another verdict
                            ("n", S.FC5_HEADER, [r[:12] for r in _fc5_rows()])):             # SDIFT rows without admission columns
        with pytest.raises(S.SDIFTLabelError):
            S.read_fc5_aggregate(_gz(tmp_path / f"{name}.csv.gz", hdr, rows))
    empty = S.read_fc5_aggregate(_gz(tmp_path / "e.csv.gz", S.FC5_HEADER, [r[:12] for r in _fc5_rows(methods=())]))
    assert len(empty) == 0 and empty.source["skipped_methods"] == {"hybrid": 1}


# ---------------------------------------------------------------------------------------------------------------- JSON records
GATES_FILE = {"cohort": "x5-20261110", "study": "stageA_sdift",
              "gates": {"G1_settings": {"rule": "the six formal R48 pipelines", "ftm_epochs": 1000, "gpsd_steps": 15001},
                        "G2_equivalence": {"rule": "s2 verdict pass on both slices", "tolerances": {"frames_rel_l2_matched": 1e-06}},
                        "G3_stability": {"rule": "s6 chose a recipe on both slices", "r_obs_max": 0.1, "e0_max": 1.0, "e0_div": 2.0,
                                         "share_div_max": 0.05},
                        "G4_multitime": {"rule": "s5 notebook settings", "g4_factor": 0.5},
                        "verdict": "qualified iff G1, G2, G3 and G4 pass on both slices; otherwise unqualified_local_adaptation."},
              "open_items": ["SDIFT upstream has no licence: internal use only"], "utc": "2026-11-10T09:49:29Z", "code": {"rex": "rex/1"}}


def _verdict(gates_sha, verdict=S.LABEL):
    return {"cohort": "x5-20261110", "step": "s8", "verdict": verdict, "incomplete": [],
            "gates": {"G1_settings": {"status": "pass", "pipelines": {"ns_medium/R48_s1101": "ok"}},
                      "G2_equivalence": {"status": "fail",
                                         "rule": "floor (frozen in /lustre/cluster/scratch/someone/freeze/v2/frozen_gates.json)"},
                      "G3_stability": {"status": "fail", "per_slice": {"ns_medium": {"status": "fail", "chosen": None}}},
                      "G4_multitime": {"status": "fail"}},
            "changes_vs_v1": {"v1_verdict_file": {"path": "/lustre/x/s8/v1/verdict.json", "sha256": "ab" * 32}, "v1_verdict": S.LABEL,
                              "gate_status": {"G2_equivalence": {"v1": "fail", "now": "fail"}}},
            "frozen_gates": {"path": "/lustre/cluster/scratch/someone/freeze/v2/frozen_gates.json", "sha256": gates_sha},
            "inputs": {"s1": {"path": "/lustre/x/s1/v1/result.json", "sha256": "cd" * 32}},
            "information_permissions": {"test_time": "frame-0 values at the acquired cells only"},
            "keeps": "rev_sdift_v1 results stay as recorded", "open_items": [], "code": {"module_sha256": "ef" * 32},
            "env": {"host": "node-06", "slurm_job": "1234567"}, "utc": "2026-11-10T19:38:39Z"}


def _write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    return path


def test_stagea_verdict_criteria_admission_and_gap_readers(tmp_path):
    st = tmp_path / "stageA_sdift"
    gp = _write(st / "freeze" / "v2" / "frozen_gates.json", GATES_FILE)
    sha = hashlib.sha256(gp.read_bytes()).hexdigest()
    vp = _write(st / "s8" / "v2" / "verdict.json", _verdict(sha))
    v = S.read_verdict(vp, gates=gp)
    assert v.verdict == S.LABEL and not v.qualified and v.tag == "v2" and v.incomplete == () and v.frozen_gates_sha256 == sha
    assert v.gates == {"G1_settings": "pass", "G2_equivalence": "fail", "G3_stability": "fail", "G4_multitime": "fail"}
    assert v.criteria["gates"]["G3_stability"]["r_obs_max"] == 0.1 and v.criteria["tag"] == "v2"
    assert v.changes_vs_v1["v1_verdict_sha256"] == "ab" * 32 and v.inputs_sha256 == {"s1": "cd" * 32}
    public = json.dumps(v.to_dict())
    assert "/lustre" not in public and "node-06" not in public and "1234567" not in public
    for name, d in (("q", _verdict(sha, verdict="qualified")), ("u", _verdict(sha, verdict="maybe")),
                    ("m", dict(_verdict(sha), incomplete=["G2_equivalence"])), ("s", dict(_verdict(sha), step="s6"))):
        with pytest.raises(S.SDIFTLayoutError):
            S.read_verdict(_write(st / "s8" / name / "verdict.json", d))
    with pytest.raises(S.SDIFTLabelError):
        S.read_verdict(vp, expected_sha256="0" * 64)
    with pytest.raises(S.SDIFTLabelError):                       # criteria of another freeze: not the digest the verdict records
        S.read_verdict(vp, gates=_write(st / "freeze" / "v3" / "frozen_gates.json", dict(GATES_FILE, utc="changed")))
    adm = {"label": S.ADMISSION_LABEL, "pi_decision": "2026-11-10 15:5x E-0019",
           "verdict_file": {"path": str(vp), "sha256": v.sha256, "verdict": S.LABEL}, "qualified": False,
           "admitted_as": "labelled local adaptation", "method": "sdift",
           "kinds": {"mean_of_draws": "sdift (one row per record)", "single": "sdift_single (8 rows per record)"},
           "families": list(S.X5_FAMILIES), "seeds": [1101, 1102, 1103],
           "gaps": {"kuramoto_sivashinsky": {"reason": "KS (native 1D) SDIFT is a gap.", "file": "/lustre/x/gap.json"}},
           "per_record_glob": "results/stageA_sdift/forecast5/**/per_record*.csv.gz", "frozen": None, "cohort": "x5-20261110",
           "code": {}, "utc": "2026-11-10T16:00:00Z"}
    ap = _write(st / "forecast5" / "admission.json", adm)
    a = S.read_admission(ap, verdict=v)
    assert a.layout == "forecast5" and a.label == S.ADMISSION_LABEL and a.verdict == S.LABEL and not a.qualified
    assert a.decision == "E-0019" and a.gaps == {"kuramoto_sivashinsky": "KS (native 1D) SDIFT is a gap."}
    assert "/lustre" not in json.dumps(a.to_dict())
    with pytest.raises(S.SDIFTLabelError):                       # rests on another verdict file
        S.read_admission(_write(st / "other" / "admission.json", dict(adm, verdict_file=dict(adm["verdict_file"], sha256="0" * 64))),
                         verdict=v)
    for name, d in (("relabel", dict(adm, label="SDIFT (qualified)")), ("qual", dict(adm, qualified=True)),
                    ("cohort", dict(adm, cohort="rev"))):
        with pytest.raises(S.SDIFTLabelError):
            S.read_admission(_write(st / name / "admission.json", d))
    fc5 = {"schema": "rex.fc5.admission/1", "cohort": "x5-20261110", "study": "fc5", "method": "sdift", "slot_method": "sdift",
           "method_keys": {"mean_of_draws": "sdift_adapt", "single": "sdift_adapt_single"}, "status": "ADAPTATION-ADMITTED",
           "label": S.ADMISSION_LABEL, "decision": "E-0019",
           "verdict": {"path": str(vp), "sha256": v.sha256, "verdict": S.LABEL, "qualified": False, "gates": dict(v.gates)},
           "frozen": {"name": "frozen_aggregate_adapted.json", "path": "/lustre/x", "sha256": "12" * 32, "frozen_utc": "x"},
           "records": {"dir": "/lustre/x", "glob": "**/per_record*.csv.gz", "present_at_admission": [], "opened": False},
           "producer_admission": {"path": str(ap), "sha256": sha256_file(ap)}, "rule": "labelled adaptation", "utc": "x", "code": {},
           "env": {}}
    fp = _write(tmp_path / "fc5" / "admission" / "admit_sdift.json", fc5)
    f = S.read_admission(fp, verdict=v)
    assert f.layout == "fc5" and f.status == "ADAPTATION-ADMITTED" and f.producer_admission_sha256 == a.sha256
    assert f.method_keys == {"mean_of_draws": "sdift_adapt", "single": "sdift_adapt_single"}
    gap = {"family": "kuramoto_sivashinsky", "method": "sdift", "status": "MISSING", "reason": "KS (native 1D) SDIFT is a gap.",
           "cohort": "x5-20261110", "utc": "x"}
    gpath = _write(st / "forecast5" / "kuramoto_sivashinsky" / "gap.json", gap)
    assert S.read_gap(gpath)["status"] == "MISSING"
    with pytest.raises(S.SDIFTLabelError):
        S.read_gap(_write(st / "gap2.json", dict(gap, status="DONE")))
    found = S.find_files(tmp_path)
    assert found["verdicts"]["v2"] == vp and found["frozen_gates"]["v2"] == gp and found["x5_admission"] == ap
    assert found["x5_gap"] == gpath and found["fc5_admission"] == fp


# ---------------------------------------------------------------------------------------------------------------- populations
def test_population_checks_ids_digest_and_the_rev_id_rule(tmp_path):
    t = S.read_rev_per_record(_gz(tmp_path / "ns_medium" / "per_record_s1101.csv.gz", S.REV_HEADER, _rev_rows(fail=None, inf=None)))
    rep = S.require_population(t, n=3, per_regime=1, ids=REV_IDS, views=("U256", "C256"))
    assert rep["records"] == 3 and rep["ids_sha256"] == ids_sha256(REV_IDS) and rep["uniform_within_runs"] and rep["failed_rows"] == 0
    for kw in ({"n": 300}, {"ids": REV_IDS[:2]}, {"sha256": "0" * 64}, {"per_regime": 100}):
        with pytest.raises(S.PopulationMismatch):
            S.require_population(t, **kw)
    with pytest.raises(S.PopulationMismatch):
        S.require_population(t.filter(view="U256"), views=S.REV_VIEWS)
    med, rough = S.rev_population("ns_medium"), S.rev_population("ns_rough")
    assert len(med) == len(set(med)) == S.REV_RECORDS and med == sorted(med) and all(i.endswith("/ell009") for i in med)
    assert all(3300 <= int(i.split("/")[3]) < 3900 for i in med)
    assert {g: sum(1 for i in med if i.split("/")[2] == g) for g in ("low", "medium", "high")} == {"low": 100, "medium": 100, "high": 100}
    assert {i.rsplit("/", 1)[0] for i in med} != {i.rsplit("/", 1)[0] for i in rough}       # the slice name enters the order

    def h(*parts):                                                       # reb.common.seed64, written out
        return int.from_bytes(hashlib.sha256("\x1f".join(str(x) for x in parts).encode("utf-8")).digest()[:8], "little") >> 1
    lows = sorted((f"rev8k-v2/ns/low/{o:05d}" for o in range(3300, 3900)),
                  key=lambda q: (h("rev_sdift_population", "ns_medium/test", q), q))
    assert sorted(f"{q}/ell009" for q in lows[:100]) == [i for i in med if "/low/" in i]
    assert len(S.rev_population("ns_medium", "validation")) == S.REV_RECORDS
    pop = {"slice": "ns_medium", "parents": [i.rsplit("/", 1)[0] for i in med], "ids": med, "regimes": [i.split("/")[2] for i in med],
           "rule": "within regime, smallest seed64(rev_sdift_population, slice/test, parent), 100 per regime"}
    rp = S.read_rev_population(_write(tmp_path / "ns_medium" / "test_population.json", pop))
    assert rp["n"] == 300 and rp["ids_sha256"] == ids_sha256(med) and rp["per_regime"] == {"high": 100, "low": 100, "medium": 100}
    with pytest.raises(S.SDIFTLayoutError):
        S.read_rev_population(_write(tmp_path / "bad_population.json", dict(pop, parents=pop["parents"][::-1])))


# ---------------------------------------------------------------------------------------------------------------- plugin protocol
PLUGIN_SOURCE = '''
import numpy as np


class MeanDriftPlugin:
    """Test fixture written by the PDE-OBS test suite: a mean-field prior and its mean drift (no third-party code)."""

    name = "mean_drift_fixture"
    permissions = ("P-FCST", "P-PRIOR-FRAMES")
    licence = "MIT (PDE-OBS test fixture; no third-party code)"

    def fit_prior(self, frames, *, ids, seed):
        return {"mean": np.asarray(frames, dtype=np.float64).mean(axis=0)}

    def predict(self, state, values, available, *, horizon, context, seed):
        m = state["mean"]
        x0 = np.where(available[..., None], values, m[0][None])
        return x0[:, None] + (m[1:horizon + 1] - m[0])[None]


def make():
    return MeanDriftPlugin()


class NoPredict:
    name = "incomplete"
    permissions = ("P-FCST", "P-PRIOR-FRAMES")
    licence = "MIT"

    def fit_prior(self, frames, *, ids, seed):
        return None
'''


@pytest.fixture
def plugin_module(tmp_path, monkeypatch):
    name = "p2c_sdift_plugin_fixture"
    (tmp_path / f"{name}.py").write_text(PLUGIN_SOURCE, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, name, raising=False)
    yield name
    for m in (name, "p2c_fake_clone_mod", "p2c_plugin_importing_clone"):
        sys.modules.pop(m, None)


def test_plugin_protocol_load_and_refusals(plugin_module, tmp_path, monkeypatch):
    p = S.load_plugin(f"{plugin_module}:MeanDriftPlugin")
    assert isinstance(p, S.SDIFTPlugin) and S.check_plugin(p)["name"] == "mean_drift_fixture"
    assert S.load_plugin(f"{plugin_module}:make").name == "mean_drift_fixture"
    with pytest.raises(S.SDIFTPluginError):
        S.load_plugin(f"{plugin_module}:NoPredict")                         # incomplete: no predict
    for spec in ("reb.sdift:anything", "rex.sdift_fc5:x", "rex.sdift_qual:y", "no_colon", "a:b:c", f"{plugin_module}:Missing"):
        with pytest.raises(S.SDIFTPluginError):
            S.load_plugin(spec)                                              # the campaign wrappers are refused before any import
    mod = sys.modules[plugin_module]

    class Oracle(mod.MeanDriftPlugin):
        permissions = ("P-FCST", "P-ORACLE")

    class Unlicensed(mod.MeanDriftPlugin):
        licence = ""

    class Peeks(mod.MeanDriftPlugin):
        def predict(self, state, values, available, *, horizon, context, seed, target=None):
            return super().predict(state, values, available, horizon=horizon, context=context, seed=seed)

    class NoPrior(mod.MeanDriftPlugin):
        permissions = ("P-FCST",)

    for bad in (Oracle(), Unlicensed(), Peeks(), NoPrior(), mod.MeanDriftPlugin):
        with pytest.raises(S.SDIFTPluginError):
            S.check_plugin(bad)
    clone = tmp_path / "SDIFT"                          # a module from a directory laid out as the upstream clone is refused
    clone.mkdir()
    (clone / "p2c_fake_clone_mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "p2c_plugin_importing_clone.py").write_text(PLUGIN_SOURCE + "\nimport p2c_fake_clone_mod  # noqa: E402,F401\n",
                                                           encoding="utf-8")
    monkeypatch.syspath_prepend(str(clone))
    with pytest.raises(S.SDIFTPluginError, match="SDIFT"):
        S.load_plugin("p2c_plugin_importing_clone:MeanDriftPlugin")
    assert not set(inspect.signature(S.SDIFTPlugin.predict).parameters) & set(S.FORBIDDEN_PARAMETERS)


def test_plugin_predictions_are_target_free_labelled_and_scored(plugin_module):
    plugin = S.load_plugin(f"{plugin_module}:MeanDriftPlugin")
    rng = np.random.default_rng(7)
    train = rng.standard_normal((6, 4, 8, 8)).astype(np.float32)
    tids = [f"train/{k}" for k in range(6)]
    pred = S.as_predictor(plugin, frames=train, ids=tids, part="train", seed=1101)
    assert pred.method_status == "unqualified" and pred.permissions == S.PERMISSIONS and pred.name == "user_plugin:mean_drift_fixture"
    assert not {"target", "targets", "reference"} & set(inspect.signature(S.as_predictor).parameters)
    field0 = rng.standard_normal((3, 8, 8, 1)).astype(np.float32)
    avail = rng.random((3, 8, 8)) < 0.3
    avail[:, 0, 0] = True
    ids = ["r0", "r1", "r2"]
    inp = B.FieldInputs(values=np.where(avail[..., None], field0, np.nan), available=avail, ids=ids, task="forecast", horizon=3,
                        periodic=True)
    out = B.predict(pred, inp)                                               # bench.predict: no target argument exists
    assert out.values.shape == (3, 3, 8, 8, 1) and out.provenance["reference_used"] is False
    assert out.provenance["inputs_sha256"] == inp.sha256() and out.predictor["label"] == S.PLUGIN_LABEL
    assert out.predictor["component"] == "F05" and out.predictor["prior"]["records"] == 6 and out.predictor["prior"]["part"] == "train"
    m = train.astype(np.float64).mean(0)[..., None]
    x0 = np.where(avail[..., None], field0, m[0][None])
    assert np.allclose(out.values, (x0[:, None] + (m[1:4] - m[0])[None]).astype(np.float32))
    tg = B.Targets(values=rng.standard_normal((3, 3, 8, 8, 1)), ids=ids, task="forecast")
    rep = B.score(out, tg, scorer="pf5_joint_h3", labels=S.plugin_labels(out))
    assert rep.valid and rep.n == 3 and rep.labels["label"] == S.PLUGIN_LABEL and rep.labels["method_status"] == "unqualified"
    out2 = B.predict(pred, inp)
    rep2 = B.score(out2, B.Targets(values=tg.values * 2.0 + 1.0, ids=ids, task="forecast"), scorer="pf5_joint_h3")
    assert np.array_equal(out.values, out2.values) and rep.summaries["joint"]["mean"] != rep2.summaries["joint"]["mean"]
    with pytest.raises(ValueError):
        S.plugin_labels(B.predict(B.zero_fill(), inp))
    with pytest.raises(B.BenchContractError):
        B.predict(pred, B.FieldInputs(values=inp.values, available=avail, ids=ids, task="recovery"))          # a plugin forecasts
    with pytest.raises(B.BenchContractError):
        B.predict(pred, B.FieldInputs(values=inp.values, available=avail, ids=ids, task="forecast", horizon=2))
    for part in ("test", "confirm", "validation", "dev_val"):
        with pytest.raises(B.PopulationError):
            S.as_predictor(plugin, frames=train, ids=tids, part=part)        # the prior reads training frames only
    with pytest.raises(B.BenchContractError):
        S.as_predictor(plugin, frames=np.zeros((6, 15, 8, 8), np.float32), ids=tids)   # frames 0-3 only
    with pytest.raises(ValueError):
        S.as_predictor(plugin, frames=train, ids=tids, cohort="x5")          # never a campaign cohort label
    fitted = S.fit_plugin(plugin, train, ids=tids, part="dev_train")
    assert S.as_predictor(fitted).card["prior"]["part"] == "dev_train" and fitted.prior["ids_sha256"] == ids_sha256(tids)


def test_the_module_holds_no_sdift_code_and_imports_nothing_of_it():
    tree = ast.parse(Path(S.__file__).read_text(encoding="utf-8"))
    top = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            top |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            top.add((node.module or "").split(".")[0])
    assert top <= {"__future__", "abc", "csv", "gzip", "hashlib", "importlib", "inspect", "json", "math", "re", "sys", "time",
                   "dataclasses", "pathlib", "typing", "numpy"}
    c = S.card()
    assert c["tier"] == "R" and c["method_status"] == "unqualified" and c["label"] == S.LABEL and tuple(c["permissions"]) == S.PERMISSIONS
    assert c["catalogue"]["id"] == "F05" and "no licence" in S.LICENCE and any("ftm.pt" in x for x in S.NEVER_REDISTRIBUTED)
    with pytest.raises(B.Unavailable, match="results-only"):
        B.require(S.METHOD_KEY)                                              # the card stays results-only: no executable path


# ---------------------------------------------------------------------------------------------------------------- stored files (R17)
def _reb_found():
    f = S.find_files(REB)
    if not f["rev_per_record"]:
        pytest.skip(f"no rev_sdift_v1 per-record files under {REB}")
    return f


@needs_reb
def test_r17_rev_sdift_v1_files_counts_ids_and_labels():
    f = _reb_found()
    assert sorted((s, seed) for s, seed, _ in f["rev_per_record"]) == sorted((s, x) for s in S.REV_SLICES for x in S.REV_SEEDS)
    assert sha256_file(f["rev_analysis"]) == S.REV_SHA256["analysis.json"]
    analysis = json.loads(Path(f["rev_analysis"]).read_text(encoding="utf-8"))
    for slice_name, ell in S.REV_SLICES.items():
        pop = S.read_rev_population(f["rev_population"][slice_name])
        assert pop["sha256"] == S.REV_SHA256[f"{slice_name}/test_population.json"]
        assert pop["n"] == S.REV_RECORDS and pop["per_regime"] == {"high": 100, "low": 100, "medium": 100}
        assert sorted(pop["ids"]) == S.rev_population(slice_name)              # the stored id rule reproduces the population
        failures = 0
        for s, seed, path in f["rev_per_record"]:
            if s != slice_name:
                continue
            assert sha256_file(path) == S.REV_SHA256[f"{slice_name}/per_record_s{seed}.csv.gz"]
            t = S.read_rev_per_record(path)
            ch = t.source["checks"]
            assert ch["csv_rows"] == len(S.REV_VIEWS) * (S.REV_DRAWS + 1) * S.REV_RECORDS
            assert ch["records"] == S.REV_RECORDS and ch["draws"] == S.REV_DRAWS and ch["views"] == list(S.REV_VIEWS)
            S.require_population(t, n=S.REV_RECORDS, per_regime=S.REV_PER_REGIME, ids=pop["ids"], views=S.REV_VIEWS)
            assert t.labels() == LABELS and t.distinct("policy") == [S.LABEL]
            assert t.distinct("dataset") == [f"v2:ns_{ell}_ref128"] and t.distinct("seed") == [seed]
            failures += ch["stored_failures"]["single"] + ch["stored_failures"]["mean_of_draws"]
            del t
        assert failures == analysis[slice_name]["numerical_failures"] and analysis[slice_name]["records"] == S.REV_RECORDS


@needs_reb
def test_r17_rev_summary_csv_is_reproduced_from_the_reader_values():
    """reb/aggregate_rest.py:230-280 recomputed from the reader's rows (failures skipped, as there): T1, gate 1e-12 relative."""
    f = _reb_found()
    assert sha256_file(f["rev_summary"]) == S.REV_SHA256["summary.csv"]
    with open(f["rev_summary"], newline="", encoding="utf-8") as fh:
        stored = {(r["slice"], r["view"]): r for r in csv.DictReader(fh)}
    for slice_name in S.REV_SLICES:
        single, meanp, ids = defaultdict(lambda: defaultdict(list)), defaultdict(dict), set()
        for s, seed, path in sorted(x for x in f["rev_per_record"] if x[0] == slice_name):
            for r in S.read_rev_per_record(path, metrics=("rel_l2_joint",)).rows:     # stored order
                ids.add(r["sample_id"])
                if r["status"] != "ok":
                    continue
                kind = S.parse_metric(r["metric"])[1]
                if kind == "single":
                    single[(seed, r["view"])][r["sample_id"]].append(r["value"])
                else:
                    meanp[(seed, r["view"])][r["sample_id"]] = r["value"]
        ids = sorted(ids)
        for view in S.REV_VIEWS:
            seeds = sorted(s for s, v in single if v == view)
            exp = {s: {i: float(np.mean(single[(s, view)][i])) for i in ids if i in single[(s, view)]} for s in seeds}
            es = float(np.mean([float(np.mean(list(exp[s].values()))) for s in seeds]))
            m8 = float(np.mean([float(np.mean(list(meanp[(s, view)].values()))) for s in seeds]))
            row = stored[(slice_name, view)]
            assert int(row["seeds"]) == len(seeds) == len(S.REV_SEEDS)
            assert abs(es - float(row["expected_single"])) <= 1e-12 * abs(float(row["expected_single"]))
            assert abs(m8 - float(row["mean_of_8"])) <= 1e-12 * abs(float(row["mean_of_8"]))


@needs_rex
def test_r17_stagea_verdicts_and_their_criteria():
    f = S.find_files(REX)
    if not {"v1", "v2"} <= set(f["verdicts"]):
        pytest.skip(f"no stageA_sdift/s8 v1 + v2 verdicts under {REX}")
    v1 = S.read_verdict(f["verdicts"]["v1"], gates=f["frozen_gates"]["v1"])
    v2 = S.read_verdict(f["verdicts"]["v2"], gates=f["frozen_gates"]["v2"])
    for v in (v1, v2):
        assert v.verdict == S.LABEL and not v.qualified and v.incomplete == () and v.criteria is not None
        assert v.gates == {"G1_settings": "pass", "G2_equivalence": "fail", "G3_stability": "fail", "G4_multitime": "fail"}
    assert v2.changes_vs_v1["v1_verdict_sha256"] == v1.sha256                     # v2 rests on the stored v1 file


@needs_rex
def test_r17_forecast5_files_counts_ids_labels_and_admission():
    f = S.find_files(REX)
    v2 = S.read_verdict(f["verdicts"]["v2"]) if "v2" in f["verdicts"] else None
    if f["x5_admission"] is not None:
        a = S.read_admission(f["x5_admission"], verdict=v2)
        assert a.label == S.ADMISSION_LABEL and set(a.gaps) <= {S.X5_GAP_FAMILY}
    if f["fc5_admission"] is not None:
        a5 = S.read_admission(f["fc5_admission"], verdict=v2)
        assert a5.status == "ADAPTATION-ADMITTED" and a5.decision == S.DECISION
        if f["x5_admission"] is not None and a5.producer_admission_sha256:
            assert a5.producer_admission_sha256 == sha256_file(f["x5_admission"])
    if f["x5_gap"] is not None:
        assert S.read_gap(f["x5_gap"])["status"] == "MISSING"
    assert f["x5_unexpected"] == []                                              # no KS or stray per-record file
    if not f["x5_per_record"]:
        pytest.skip("no stageA_sdift/forecast5 per-record file yet (the SDIFT FORECAST-5 evaluation has not finished)")
    digests = defaultdict(set)
    for fam, seed, path in f["x5_per_record"]:
        assert (fam, seed) in f["x5_summary"], f"{path}: summary.json missing"
        summ = S.read_x5_summary(f["x5_summary"][(fam, seed)])
        assert summ["files"][path.name] == sha256_file(path) and summ["population_test"]["n"] == S.X5_N_TEST
        t = S.read_x5_per_record(path)
        ch, tot = t.source["checks"], summ["totals"]
        assert ch["csv_rows"] == len(S.X5_VIEWS) * (S.X5_DRAWS + 1) * S.X5_N_TEST
        assert tot["n_draws"] == len(S.X5_VIEWS) * S.X5_DRAWS * S.X5_N_TEST
        assert ch["records"] == S.X5_N_TEST and ch["draws"] == S.X5_DRAWS and ch["views"] == list(S.X5_VIEWS)
        assert ch["recipe"] == summ["chosen"]
        rep = S.require_population(t, n=S.X5_N_TEST, sha256=summ["population_test"]["ids_sha256"], views=S.X5_VIEWS)
        assert ch["stored_failures"]["single"] == tot["n_draws_nonfinite"] and ch["diverged_draws"] == tot["n_draws_diverged"]
        assert ch["stored_failures"]["mean_of_draws"] == tot["n_records_mean_nonfinite"]
        assert t.labels() == dict(LABELS, cohort=["x5"]) and t.distinct("policy") == [S.LABEL]
        digests[fam].add(rep["ids_sha256"])
        del t
    assert all(len(d) == 1 for d in digests.values())                            # one test population per family over the seeds


@needs_rex
def test_r17_fc5_aggregate_sdift_rows_equal_the_forecast5_files():
    f = S.find_files(REX)
    tables = [(p, t) for p, t in ((p, S.read_fc5_aggregate(p, metrics=("rel_l2_joint",))) for p in f["fc5_aggregate"]) if len(t)]
    if not tables:
        pytest.skip("no FC5 aggregate with admitted SDIFT rows yet")
    per = {}
    for fam, seed, path in f["x5_per_record"]:
        t5 = S.read_x5_per_record(path, metrics=S.ERROR_METRICS)
        for r in t5.filter(metric="rel_l2_joint__mean_of_draws").rows:
            per[(fam, r["view"], seed, S.record_key(r["sample_id"]), "mean_of_draws")] = r["value"] if r["status"] == "ok" else math.nan
        for r in S.expected_single(t5).filter(metric="rel_l2_joint__expected_single").rows:
            per[(fam, r["view"], seed, S.record_key(r["sample_id"]), "expected_single")] = r["value"]
    for p, t in tables:
        assert t.labels()["method_status"] == ["unqualified"] and t.distinct("policy") == [S.LABEL] and t.source["admission"]
        compared = 0
        for r in t.rows:
            key = (r["dataset"].split(":", 1)[1], r["view"], r["seed"], r["sample_id"], S.parse_metric(r["metric"])[1])
            if key in per:
                a, b = per[key], r["value"]
                assert (math.isnan(a) and math.isnan(b)) or a == b, (str(p), key, a, b)
                compared += 1
        assert compared or not per
