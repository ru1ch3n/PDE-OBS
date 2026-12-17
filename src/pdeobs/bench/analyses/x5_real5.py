"""REAL-5 of the expansion cohort x5-20261110 (component A13, part REAL-5): the frozen named comparisons N1-N6, the run-level
aggregation rule, the cell means with the run bootstrap and the coverage table (tier P port of the aggregation of ``rex.real5``;
the REAL-5 aggregate results/real5/x5-20261110/aggregate/main is frozen).

Source (own code, read only; ported verbatim: same arithmetic, constants, seeds, defaults, tie rules and refusals)::

  rex/real5.py  sha256 736a7d54388cc6ca9afb64cfb00520aeaf6831f3857b268ffabd99995e8158bd  (1,085 lines)
    constants (views, parts, labels, frames, methods, policies, seeds, classical, bootstrap, metrics)   lines 65-82, 89
    named_comparisons N1-N6                                       321-339
    frozen_part_keys, arm_key, run_vector_of, arm_label           845-882
    step_aggregate                                                885-1018
    rino_verdict                                                  1026-1031

The XW256 rule, the scoring partition and the REAL-5 classical references are ported in :mod:`pdeobs.measurements.regions`
(part A, component O12); its constants are reused here (XW, U256X, VIEWS5, CLASSICAL). The evaluation steps (eval-nets,
classical) stay there and on the campaign bridge; this module only aggregates stored per-record files.

Deliberate differences: the frozen file, the network / classical result folders, the REAL store's support.json and the Stage A
verdict are arguments (the rex roots under ``rex.paths`` are not used); paths recorded inside the frozen file (the networks'
``stored_primary`` and ``classical_per_record`` inputs) are rewritten through ``remap`` {recorded prefix: local prefix};
:func:`aggregate` returns the tables and the analysis record and :func:`write_aggregate` writes them into a NEW directory (the
rex ``staged`` partial folder is not reproduced); environment records carry no host or job id. The RINO-PIV gate (step_rino) is
not ported: RINO has no PIV implementation, and the 20 RINO coverage rows stay MISSING with the verdict's reason.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

from ...measurements.regions import CLASSICAL, U256X, VIEWS5, XW
from ..rules import sha256_file, utc, write_once_json

SOURCE = {"file": "rex/real5.py", "sha256": "736a7d54388cc6ca9afb64cfb00520aeaf6831f3857b268ffabd99995e8158bd",
          "lines": "65-89, 321-339, 845-1018, 1026-1031", "cohort": "x5-20261110"}
COHORT = "x5-20261110"
STD_VIEWS = ("U256", "C256", "U1024", "G256")       # the study's TEST_VIEWS, stored per-record
PARTS = ("test_in", "test_out")
LABEL = {"test_in": "official in_dist (ID)", "test_out": "official out_dist (OOD)"}
FRAMES = tuple(range(20, 3990, 40))
METHODS_NET = ("fno", "voronoi")
POLICIES = ("U256", "C256", "MXR2")
SEEDS = (1101, 1102, 1103)
BOOT, BOOT_SEED = 2000, 0
METRICS = ("rel_hidden", "rel_V", "rel_all", "nrmse_u_hidden", "nrmse_v_hidden", "rel_E_hidden", "rel_outE_hidden")
FROZEN_NAME = "frozen_xw256.json"
COVERAGE_HEADER = ["method", "training_policy", "view", "population", "status", "records", "runs", "seeds", "nonfinite_records", "source"]
CELLS_HEADER = ["arm", "part", "population", "view", "metric", "mean", "ci95_lo", "ci95_hi", "seed_sd", "runs", "seeds", "records",
                "nonfinite_records", "source"]
COMPARISONS_HEADER = ["id", "comparison", "part", "population", "a", "a_view", "b", "b_view", "metric", "n", "a_mean", "b_mean", "mean_diff",
                      "ci95_lo", "ci95_hi", "median_diff", "share_b_better", "status"]


def finite(x):
    """JSON-safe copy: numpy scalars to numbers, non-finite floats to None (rex/real5.py:149-163)."""
    import numpy as np
    if isinstance(x, dict):
        return {str(k): finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return finite(x.tolist())
    return x


def read_csv_gz(path) -> list:
    import gzip
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x) -> float:
    return float(x) if x not in ("", None) else float("nan")


def _remap(path, remap: Mapping[str, str] | None) -> Path:
    s = str(path or "")
    for a, b in sorted((remap or {}).items(), key=lambda kv: -len(kv[0])):
        if s.startswith(a):
            return Path(b + s[len(a):])
    return Path(s)


def named_comparisons() -> list:
    """N1-N6, written into the frozen file; the aggregate computes exactly these (rex/real5.py:321-339)."""
    nets = [["net", m, p] for m in METHODS_NET for p in POLICIES]
    cls = [["cls", m] for m in CLASSICAL]
    return [
        {"id": "N1", "name": "exclusion cost", "metric": "rel_hidden", "a_view": XW, "b_view": U256X, "arms": nets + cls,
         "definition": "per physical run: arm on XW256 minus the same arm on U256 re-scored by rex (same weights, kernel, records)"},
        {"id": "N2", "name": "network minus covariance", "metric": "rel_hidden", "views": list(VIEWS5),
         "arms": [["net", m, p] for m in METHODS_NET for p in ("U256", "MXR2")], "reference": ["cls", "covariance"],
         "definition": "per physical run: seed-mean error of the network arm minus the covariance error, each view"},
        {"id": "N3", "name": "Voronoi-CNN MXR2 minus covariance (pre-named, audit P1-5)", "metric": "rel_hidden", "views": list(VIEWS5),
         "arms": [["net", "voronoi", "MXR2"]], "reference": ["cls", "covariance"]},
        {"id": "N4", "name": "MXR2 minus U256 training policy", "metric": "rel_hidden", "views": list(VIEWS5),
         "pairs": [[["net", m, "MXR2"], ["net", m, "U256"]] for m in METHODS_NET]},
        {"id": "N5", "name": "error on the hidden cells inside E, XW256 minus U256 (diagnostic)", "metric": "rel_E_hidden", "a_view": XW,
         "b_view": U256X, "arms": nets + cls, "diagnostic": True},
        {"id": "N6", "name": "classical references minus covariance", "metric": "rel_hidden", "views": list(VIEWS5),
         "pairs": [[["cls", "interp_linear_nearest"], ["cls", "covariance"]], [["cls", "gappy_pod"], ["cls", "covariance"]]]},
    ]


def expanded_comparisons(named=None) -> list:
    """(id, name, arm a, view a, arm b, view b, metric, part) of every paired comparison the aggregate computes, in its order
    (rex/real5.py:977-989): 130 = (N1 10 + N2 20 + N3 5 + N4 10 + N5 10 + N6 10) x 2 parts."""
    out = []
    for nc in (named if named is not None else named_comparisons()):
        for part in PARTS:
            if nc["id"] in ("N1", "N5"):
                for arm in nc["arms"]:
                    out.append((nc["id"], nc["name"], tuple(arm), nc["a_view"], tuple(arm), nc["b_view"], nc["metric"], part))
            elif nc["id"] in ("N2", "N3"):
                for arm in nc["arms"]:
                    for view in nc["views"]:
                        out.append((nc["id"], nc["name"], tuple(arm), view, tuple(nc["reference"]), view, nc["metric"], part))
            elif nc["id"] in ("N4", "N6"):
                for pa, pb in nc["pairs"]:
                    for view in nc["views"]:
                        out.append((nc["id"], nc["name"], tuple(pa), view, tuple(pb), view, nc["metric"], part))
    return out


def check_frozen_named(frozen: Mapping[str, Any]) -> dict:
    """Frozen-before-read check: the stored frozen file holds exactly this code's N1-N6 and the bootstrap B / seed (a new check
    of the bench; the campaign's aggregate read the stored list)."""
    want = named_comparisons()
    if json.dumps(frozen.get("named_comparisons"), sort_keys=True) != json.dumps(want, sort_keys=True):
        raise RuntimeError("the frozen REAL-5 named comparisons differ from the code's N1-N6")
    b = frozen.get("bootstrap") or {}
    if b and (b.get("B", b.get("boot")) not in (None, BOOT) or b.get("seed") not in (None, BOOT_SEED)):
        raise RuntimeError("the frozen REAL-5 bootstrap %r differs from B %d, seed %d" % (b, BOOT, BOOT_SEED))
    return {"named": len(want), "expanded": len(expanded_comparisons(want))}


def frozen_part_keys(support_json, part: str) -> list:
    """Record keys of a part from support.json split lists x frames, no field read (rex/real5.py:845-848)."""
    rec = json.loads(Path(support_json).read_text())
    return ["%s/%d" % (r, f) for r in rec["split_runs"][part] for f in FRAMES]


def arm_key(arm) -> tuple:
    return tuple(arm)


def run_vector_of(vals: dict, arm, part: str, view: str, metric: str):
    """The study's aggregation rule (reb/aggregate_rest.py:309-332; rex/real5.py:860-878): run means of the records (nanmean;
    non-finite records counted), then the mean over seeds per physical run. Returns {run: value}, the per-seed cell means, counts;
    None if the cell is absent."""
    import numpy as np
    block = vals.get((arm_key(arm), part, view, metric))
    if not block:
        return None
    per_seed = {}
    nonfinite, records = 0, 0
    for s, d in block.items():
        g = defaultdict(list)
        for key, v in d.items():
            g[key.split("/")[0]].append(v)
            nonfinite += int(not np.isfinite(v))
            records += 1
        per_seed[s] = {r: (float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")) for r, x in ((r, np.asarray(v, dtype=np.float64)) for r, v in g.items())}
    runs = sorted(set.intersection(*[set(x) for x in per_seed.values()]), key=int)
    vec = {r: float(np.mean([per_seed[s][r] for s in per_seed])) for r in runs}
    seed_means = {s: float(np.mean([per_seed[s][r] for r in runs])) for s in sorted(per_seed)}
    return {"vec": vec, "seed_means": seed_means, "nonfinite": nonfinite, "records": records, "runs": len(runs), "seeds": len(per_seed)}


def arm_label(arm) -> str:
    return "%s %s" % (arm[1], arm[2]) if arm[0] == "net" else arm[1]


def rino_verdict(verdict_path) -> dict:
    """rex/real5.py:1026-1031 with the verdict path as an argument."""
    p = Path(verdict_path)
    if not p.exists():
        return {"status": "absent", "path": str(p)}
    v = json.loads(p.read_text(encoding="utf-8"))
    qualified = v.get("qualified") is True or str(v.get("verdict", "")).lower() == "qualified"
    return {"status": "qualified" if qualified else "not qualified", "path": str(p), "sha256": sha256_file(p), "verdict": v.get("verdict", v.get("qualified"))}


class InputAbsent(RuntimeError):
    """A stored input does not exist (rex/real5.py:100-101)."""


def aggregate(*, frozen_file, nets_root, classical_dir, support_json, verdict_path, allow_missing: bool = False,
              remap: Mapping[str, str] | None = None) -> dict:
    """step_aggregate (rex/real5.py:885-1018) without writing: the frozen file (results/real5/frozen_xw256.json), the per-network
    folders <nets_root>/<run>/{per_record.csv.gz, summary.json} (rex: results/real5/x5-20261110/nets), the classical folder
    (results/real5/x5-20261110/classical/<tag>), the REAL store's support.json (split_runs) and the Stage A RINO verdict.
    Returns {"coverage", "cells", "comparisons" (rows of the three CSV files), "analysis" (analysis.json content)}."""
    import numpy as np
    from ...revision.stats import ParentResamples, paired_difference
    fpath = Path(frozen_file)
    if not fpath.exists():
        raise RuntimeError("%s is absent: the REAL-5 rule is frozen before anything is scored" % fpath)
    frozen, fsha = json.loads(fpath.read_text(encoding="utf-8")), sha256_file(fpath)
    nets_root, cls_dir = Path(nets_root), Path(classical_dir)
    inputs = {}
    vals = defaultdict(lambda: defaultdict(dict))
    missing = []
    for ent in frozen["networks"]:
        arm = ("net", ent["method"], ent["protocol"])
        sp = _remap(ent["stored_primary"]["path"], remap)
        if not sp.exists():
            missing.append(str(sp))
            continue
        inputs[str(sp)] = sha256_file(sp)
        for r in read_csv_gz(sp):
            if r["view"] in STD_VIEWS and r["part"] in PARTS:
                for m in ("rel_hidden", "rel_V", "rel_all", "nrmse_u_hidden", "nrmse_v_hidden"):
                    vals[(arm, r["part"], r["view"], m)][ent["seed"]][r["key"]] = fnum(r[m])
        rp = nets_root / ent["run"] / "per_record.csv.gz"
        if not rp.exists():
            missing.append(str(rp))
            continue
        inputs[str(rp)] = sha256_file(rp)
        summ = json.loads((nets_root / ent["run"] / "summary.json").read_text())
        if summ.get("frozen_sha256") != fsha:
            raise RuntimeError("%s was scored under another frozen file" % rp)
        for r in read_csv_gz(rp):
            for m in METRICS:
                vals[(arm, r["part"], r["view"], m)][ent["seed"]][r["key"]] = fnum(r[m])
    sc = _remap(frozen["inputs"]["classical_per_record"]["path"], remap)
    inputs[str(sc)] = sha256_file(sc)
    for r in read_csv_gz(sc):
        if r["view"] in STD_VIEWS and r["part"] in PARTS and r["method"] in CLASSICAL:
            for m in ("rel_hidden", "rel_V", "nrmse_u_hidden", "nrmse_v_hidden"):
                vals[(("cls", r["method"]), r["part"], r["view"], m)][0][r["key"]] = fnum(r[m])
    rc = cls_dir / "per_record.csv.gz"
    if rc.exists():
        csumm = json.loads((cls_dir / "summary.json").read_text())
        if csumm.get("frozen_sha256") != fsha:
            raise RuntimeError("%s was computed under another frozen file" % rc)
        inputs[str(rc)] = sha256_file(rc)
        for r in read_csv_gz(rc):
            for m in ("rel_hidden", "rel_V", "nrmse_u_hidden", "nrmse_v_hidden", "rel_E_hidden", "rel_outE_hidden"):
                vals[(("cls", r["method"]), r["part"], r["view"], m)][0][r["key"]] = fnum(r[m])
    else:
        missing.append(str(rc))
    if missing and not allow_missing:
        raise InputAbsent("aggregate inputs absent (use allow_missing=True to aggregate what exists, labelled): %s" % missing[:6])
    res = {}
    for part in PARTS:
        runs = sorted({k.split("/")[0] for k in frozen_part_keys(support_json, part)}, key=int)
        res[part] = ParentResamples(runs, None, boot=BOOT, seed=BOOT_SEED)

    def run_vector(arm, part, view, metric):
        return run_vector_of(vals, arm, part, view, metric)

    cells = []
    arms = [("net", m, p) for m in METHODS_NET for p in POLICIES] + [("cls", m) for m in CLASSICAL]
    views_all = list(STD_VIEWS) + [U256X, XW]
    for arm in arms:
        for part in PARTS:
            for view in views_all:
                for metric in METRICS:
                    rv = run_vector(arm, part, view, metric)
                    if rv is None:
                        continue
                    r = res[part]
                    v = r.vector(rv["vec"])
                    lo, hi = np.nanquantile(r.boot_mean(v), [0.025, 0.975])
                    sm = list(rv["seed_means"].values())
                    cells.append({"arm": arm_label(arm), "kind": arm[0], "method": arm[1], "policy": arm[2] if arm[0] == "net" else "", "part": part,
                                  "population": LABEL[part], "view": view, "metric": metric, "mean": float(np.nanmean(v)), "ci95": [float(lo), float(hi)],
                                  "seed_sd": float(np.std(sm, ddof=1)) if len(sm) > 1 else None, "per_seed": rv["seed_means"], "runs": rv["runs"],
                                  "seeds": rv["seeds"], "records": rv["records"], "nonfinite_records": rv["nonfinite"],
                                  "source": "rex x5 (%s)" % ("cufft_compat kernel for GPU-trained FNO" if arm[0] == "net" and arm[1] == "fno" and arm[2] != "U256" else "same kernel as training") if view in (XW, U256X) else "stored REV-REAL per-record (primary)"})
    comps = []

    def paired(arm_a, view_a, arm_b, view_b, metric, part, cid, label):
        ra, rb = run_vector(arm_a, part, view_a, metric), run_vector(arm_b, part, view_b, metric)
        if ra is None or rb is None:
            comps.append({"id": cid, "comparison": label, "part": part, "population": LABEL[part], "status": "missing input",
                          "a": [arm_label(arm_a), view_a], "b": [arm_label(arm_b), view_b], "metric": metric})
            return
        r = res[part]
        d = paired_difference(r, r.vector(ra["vec"]), r.vector(rb["vec"]))
        comps.append({"id": cid, "comparison": label, "part": part, "population": LABEL[part], "a": [arm_label(arm_a), view_a], "b": [arm_label(arm_b), view_b],
                      "metric": metric, "a_mean": float(np.mean(list(ra["vec"].values()))), "b_mean": float(np.mean(list(rb["vec"].values()))), **d,
                      "sign": "a - b per physical run; positive: b better"})

    for nc in frozen["named_comparisons"]:
        for part in PARTS:
            if nc["id"] in ("N1", "N5"):
                for arm in nc["arms"]:
                    paired(tuple(arm), nc["a_view"], tuple(arm), nc["b_view"], nc["metric"], part, nc["id"], nc["name"])
            elif nc["id"] in ("N2", "N3"):
                for arm in nc["arms"]:
                    for view in nc["views"]:
                        paired(tuple(arm), view, tuple(nc["reference"]), view, nc["metric"], part, nc["id"], nc["name"])
            elif nc["id"] in ("N4", "N6"):
                for pa, pb in nc["pairs"]:
                    for view in nc["views"]:
                        paired(tuple(pa), view, tuple(pb), view, nc["metric"], part, nc["id"], nc["name"])
    verdict = rino_verdict(verdict_path)
    cov_rows = []
    for arm in arms:
        for view in VIEWS5:
            for part in PARTS:
                rv = run_vector(arm, part, view, "rel_hidden")
                status = "MISSING" if rv is None else ("NEW_X5" if view == XW else "EXISTS_STORED")
                cov_rows.append([arm[1], arm[2] if arm[0] == "net" else "none", view, LABEL[part], status, "" if rv is None else rv["records"],
                                 "" if rv is None else rv["runs"], "" if rv is None else rv["seeds"], "" if rv is None else rv["nonfinite"],
                                 "XW256: rex x5 run" if view == XW else "REV-REAL stored per-record"])
    for pol in ("U256", "MXR2"):
        for view in VIEWS5:
            for part in PARTS:
                cov_rows.append(["rino", pol, view, LABEL[part], "MISSING", "", "", "", "", "RINO-PIV not run: Stage A verdict %s" % verdict["status"]])
    cell_rows = [[c["arm"], c["part"], c["population"], c["view"], c["metric"], c["mean"], c["ci95"][0], c["ci95"][1], c["seed_sd"], c["runs"], c["seeds"],
                  c["records"], c["nonfinite_records"], c["source"]] for c in cells]
    comp_rows = [[c["id"], c["comparison"], c["part"], c["population"], c["a"][0], c["a"][1], c["b"][0], c["b"][1], c["metric"], c.get("n"), c.get("a_mean"),
                  c.get("b_mean"), c.get("mean_diff"), (c.get("ci95") or [None, None])[0], (c.get("ci95") or [None, None])[1], c.get("median_diff"),
                  c.get("share_b_better"), c.get("status", "ok")] for c in comps]
    analysis = {"cohort": COHORT, "frozen": str(fpath), "frozen_sha256": fsha, "cells": cells, "comparisons": comps,
                "labels": LABEL, "missing_inputs": missing, "rino": verdict, "inputs": inputs,
                "kernel_note": "XW256 / U256@x5 of FNO C256 and MXR2 use the cuFFT-compatible CPU kernel; their stored views use the GPU primary scores. N1 / N5 pair same-kernel rex scores.",
                "bootstrap": frozen.get("bootstrap"),
                "code": {"module": "pdeobs.bench.analyses.x5_real5", "module_sha256": sha256_file(__file__), "ported_from": dict(SOURCE)},
                "env": {"python": sys.version.split()[0], "numpy": np.__version__, "device": "cpu", "cohort": COHORT}, "utc": utc()}
    return {"coverage": cov_rows, "cells": cell_rows, "comparisons": comp_rows, "analysis": analysis}


def _write_csv(path, header, rows) -> None:
    """rex/real5.py:189-199 (non-finite floats are written as Python prints them, as there)."""
    path = Path(path)
    if path.exists():
        raise FileExistsError("%s exists; results are never overwritten" % path)
    tmp = path.with_name(path.name + ".tmp-%d" % os.getpid())
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, path)


def write_aggregate(result: Mapping[str, Any], out_dir) -> dict:
    """coverage.csv, cells.csv, comparisons.csv and analysis.json into a NEW directory (rex/real5.py:1004-1017)."""
    d = Path(out_dir)
    if d.exists() and any(d.iterdir()):
        raise FileExistsError("%s is not empty; results go into a new directory" % d)
    d.mkdir(parents=True, exist_ok=True)
    _write_csv(d / "coverage.csv", COVERAGE_HEADER, result["coverage"])
    _write_csv(d / "cells.csv", CELLS_HEADER, result["cells"])
    _write_csv(d / "comparisons.csv", COMPARISONS_HEADER, result["comparisons"])
    write_once_json(d / "analysis.json", finite(result["analysis"]))
    return {"dir": str(d), "cells": len(result["cells"]), "comparisons": len(result["comparisons"]),
            "missing_inputs": len(result["analysis"]["missing_inputs"])}


def describe() -> dict:
    return {"source": dict(SOURCE), "named": [c["id"] for c in named_comparisons()], "expanded": len(expanded_comparisons()),
            "coverage_rows": (len(METHODS_NET) * len(POLICIES) + len(CLASSICAL)) * len(VIEWS5) * len(PARTS) + 2 * len(VIEWS5) * len(PARTS),
            "bootstrap": {"B": BOOT, "seed": BOOT_SEED, "unit": "physical run"}}


__all__ = ["BOOT", "BOOT_SEED", "CLASSICAL", "InputAbsent", "LABEL", "METHODS_NET", "METRICS", "PARTS", "POLICIES", "SEEDS", "SOURCE",
           "STD_VIEWS", "aggregate", "arm_label", "check_frozen_named", "describe", "expanded_comparisons", "frozen_part_keys",
           "named_comparisons", "rino_verdict", "run_vector_of", "write_aggregate"]
