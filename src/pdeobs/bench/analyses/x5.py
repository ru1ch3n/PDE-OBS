"""Study aggregations of the expansion cohort x5-20261110 (component A13): STATIC-5, FORECAST-5 and REAL-5.

Tier P since the aggregates are frozen (the campaign's GPU work ended 2026-11-12; final read-outs: STATIC-5
results/static5/aggregate/20261113T032817Z_adm1 with coverage 20261113T032816Z_postadmit, FORECAST-5
results/fc5/aggregate/x5final_adm_20261112, REAL-5 results/real5/x5-20261110/aggregate/main). Three helper modules hold the
verbatim ports; each names its source file, sha256 and line ranges:

  x5_static5  rex/static5.py  a2d1d23bba6b9d52a71666aa89c11b19424fe321244b5207e82b81871c904736   180 coverage rows (150 slots + 30
              nearest-fill arms), statuses REUSE / REUSE-WITH-CAVEAT / UNQUALIFIED / NEW-X5S / PENDING / MISSING (+ ADAPTATION-ADMITTED),
              1,140 frozen named comparisons (+ the 196 of the admitted RINO adaptation), the aggregate, the R04 recomputation
  x5_fc5      rex/fc5.py      4dde357b0e4bf4995881a2f05c9b8eb34125a49f243f11e6b23a5a3f84c82bf8   75 + 15 slots, the tables, the
              SDIFT admission, the KS collect step
  x5_real5    rex/real5.py    736a7d54388cc6ca9afb64cfb00520aeaf6831f3857b268ffabd99995e8158bd   N1-N6 (130 paired comparisons),
              cells with the run bootstrap, 120 coverage rows

They are pure functions over stored files: every cluster root is an argument or an environment variable (never the rex.paths
defaults); nothing is written except by the explicit ``write_*`` functions into a NEW directory. ``run(config)`` serves
``bench.analyze("static5" | "forecast5" | "real5", config)``.

Config keys (``config["analysis"]`` selects the study; paths may be omitted where an environment variable names them):
  static5    step: describe | coverage | aggregate | recompute_named
             roots: {oct_root, oct_import, st5_root, reb_results, results, reb_root} (default: PDEOBS_BENCH_OCT_ROOT,
               PDEOBS_BENCH_OCT_IMPORT, PDEOBS_BENCH_ST5_ROOT, PDEOBS_BENCH_REB_RESULTS, PDEOBS_BENCH_REX_RESULTS,
               PDEOBS_BENCH_REB_ROOT), remap {recorded prefix: local prefix}
             coverage: hash_ckpt (true); aggregate: coverage (coverage.json), frozen (default <results>/static5/frozen_static5_named.json),
               crosscheck (false); recompute_named: aggregate_dir, coverage, frozen, adapted {method: adapted frozen file}
             out_dir: a NEW directory for the written tables (coverage / aggregate)
  forecast5  step: describe | aggregate | ks_collect; results_root, pf5_results (PDEOBS_PF5_RESULTS), pf5_table1, rescore_dirs,
             compose2d_dirs, ks_dir, sdift_verdict, sdift_dir, remap, out_dir
  real5      step: describe | aggregate; frozen, nets_root, classical_dir, support_json, verdict, allow_missing, remap, out_dir
"""
from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from . import x5_fc5 as fc5
from . import x5_real5 as real5
from . import x5_static5 as static5

ANALYSES = ("static5", "forecast5", "real5")
COMPONENT = "A13"
COHORT = "x5-20261110"
SOURCES = {"rex/static5.py": static5.SOURCE["sha256"], "rex/fc5.py": fc5.SOURCE["sha256"], "rex/real5.py": real5.SOURCE["sha256"]}
# paths relative to the expansion results root (rex.paths.RESULTS; here PDEOBS_BENCH_REX_RESULTS)
FINAL_AGGREGATES = {
    "static5": {"coverage": "static5/coverage/20261113T032816Z_postadmit/coverage.json",
                "aggregate": "static5/aggregate/20261113T032817Z_adm1", "frozen": "static5/frozen_static5_named.json",
                "adapted_frozen": {"RINO": "static5/frozen_static5_named_adapted_rino.json"},
                "recorded": {"coverage_static5_and_fno2x2": {"REUSE": 48, "REUSE-WITH-CAVEAT": 36, "ADAPTATION-ADMITTED": 24, "NEW-X5S": 66,
                                                             "MISSING": 6},
                             "named_rows": 1140, "named_computed": 874, "named_withheld": 266, "named_adapted_rows": 196,
                             "training_failed": 6, "pathology_flag": 32, "blocks_loaded": 1266, "classical_vectors": 152}},
    "forecast5": {"aggregate": "fc5/aggregate/x5final_adm_20261112", "frozen": "fc5/frozen/frozen_aggregate.json",
                  "recorded": {"coverage_75": {"EXISTS": 45, "NEW": 12, "ADAPTATION-ADMITTED": 15, "MISSING": 3},
                               "crosscheck_compared": 43200, "crosscheck_mismatches": 0, "reuse_check_compared": 1025,
                               "reuse_check_mismatches": 0}},
    "real5": {"aggregate": "real5/x5-20261110/aggregate/main", "frozen": "real5/frozen_xw256.json",
              "recorded": {"cells": 632, "comparisons": 130, "coverage_rows": 120}},
}
FINAL_AGGREGATES_SOURCE = ("expansion STATE.md, 2026-11-12 entries 20:19 (FORECAST-5 complete) and 22:31 (STATIC-5 final read-out); "
                           "REAL-5 counts from an independent verification script of 2026-11-13 (scripts/groups/x5_qual_real.py)")


def _p(x) -> Path | None:
    return None if x in (None, "") else Path(x)


def _roots(cfg: Mapping[str, Any]) -> static5.Roots:
    r = dict(cfg.get("roots") or {})
    remap = dict(cfg.get("remap") or {})
    return static5.Roots.from_env(**{k: _p(v) for k, v in r.items()}, remap=remap)


def _env(name: str):
    v = os.environ.get(name)
    return Path(v) if v else None


def describe() -> dict[str, Any]:
    return {"component": COMPONENT, "cohort": COHORT, "analyses": list(ANALYSES), "sources": dict(SOURCES),
            "static5": static5.describe(), "forecast5": fc5.describe(), "real5": real5.describe(),
            "final_aggregates": FINAL_AGGREGATES, "final_aggregates_source": FINAL_AGGREGATES_SOURCE}


def _static5(cfg: Mapping[str, Any]) -> dict[str, Any]:
    step = cfg.get("step", "describe")
    if step == "describe":
        return {"study": "static5", **static5.describe()}
    roots = _roots(cfg)
    if step == "coverage":
        rec = static5.coverage(roots, hash_ckpt=bool(cfg.get("hash_ckpt", True)))
        out = {"study": "static5", "step": step, "counts_static5": rec["counts_static5"], "counts_fno2x2": rec["counts_fno2x2"],
               "n_rows": rec["n_rows"], "freeze_present": rec["freeze_present"]}
        if cfg.get("out_dir"):
            out["written"] = static5.write_coverage(rec, cfg["out_dir"])
        return out
    if step == "aggregate":
        res = static5.aggregate(roots, coverage_path=cfg["coverage"], frozen_file=cfg.get("frozen"), crosscheck=bool(cfg.get("crosscheck")))
        out = {"study": "static5", "step": step, "counts": res["report"]["counts"], "populations": res["report"]["populations"],
               "known_pathologies": res["report"]["known_pathologies"], "adapted": res["report"].get("adapted")}
        if cfg.get("out_dir"):
            out["written"] = static5.write_aggregate(res, cfg["out_dir"])
        return out
    if step == "recompute_named":
        return {"study": "static5", "step": step, **static5.recompute_named(cfg["aggregate_dir"], cfg["coverage"], cfg["frozen"],
                                                                             adapted_json=cfg.get("adapted") or {})}
    raise ValueError(f"static5: unknown step {step!r} (describe | coverage | aggregate | recompute_named)")


def _forecast5(cfg: Mapping[str, Any]) -> dict[str, Any]:
    step = cfg.get("step", "describe")
    if step == "describe":
        return {"study": "forecast5", **fc5.describe()}
    if step == "ks_collect":
        r = fc5.ks_collect(cfg["ks_cno_dir"])
        return {"study": "forecast5", "step": step, "rows": len(r["rows"]), "summary": r["summary"]}
    if step == "aggregate":
        results_root = _p(cfg.get("results_root")) or _env("PDEOBS_BENCH_REX_RESULTS")
        pf5_results = _p(cfg.get("pf5_results")) or _env("PDEOBS_PF5_RESULTS")
        if results_root is None or pf5_results is None:
            raise static5.RootMissing("forecast5 aggregate: results_root (PDEOBS_BENCH_REX_RESULTS) and pf5_results (PDEOBS_PF5_RESULTS) "
                                      "are required")
        res = fc5.aggregate(results_root=results_root, pf5_results=pf5_results, pf5_table1=cfg.get("pf5_table1"),
                            rescore_dirs=list(cfg.get("rescore_dirs") or ()), compose2d_dirs=list(cfg.get("compose2d_dirs") or ()),
                            ks_dir=cfg.get("ks_dir"), sdift_verdict=cfg.get("sdift_verdict"), sdift_dir=cfg.get("sdift_dir"),
                            allow_mismatch=bool(cfg.get("allow_mismatch")), no_reuse_check=bool(cfg.get("no_reuse_check")),
                            remap=cfg.get("remap"), tag=str(cfg.get("tag") or ""))
        s = res["summary"]
        out = {"study": "forecast5", "step": step, "coverage": s["coverage"], "crosscheck": {k: s["crosscheck"][k] for k in ("compared", "n_mismatches")},
               "reuse_check": {k: s["reuse_check"].get(k) for k in ("state", "n_compared", "n_mismatches")},
               "table_rows": {k: len(v) for k, v in res["tables"].items()}, "per_record_rows": len(res["per_record"][1])}
        if cfg.get("out_dir"):
            out["written"] = fc5.write_aggregate(res, cfg["out_dir"])
        return out
    raise ValueError(f"forecast5: unknown step {step!r} (describe | aggregate | ks_collect)")


def _real5(cfg: Mapping[str, Any]) -> dict[str, Any]:
    step = cfg.get("step", "describe")
    if step == "describe":
        return {"study": "real5", **real5.describe()}
    if step == "aggregate":
        res = real5.aggregate(frozen_file=cfg["frozen"], nets_root=cfg["nets_root"], classical_dir=cfg["classical_dir"],
                              support_json=cfg["support_json"], verdict_path=cfg["verdict"], allow_missing=bool(cfg.get("allow_missing")),
                              remap=cfg.get("remap"))
        out = {"study": "real5", "step": step, "cells": len(res["cells"]), "comparisons": len(res["comparisons"]),
               "coverage": dict(Counter(r[4] for r in res["coverage"])), "missing_inputs": res["analysis"]["missing_inputs"]}
        if cfg.get("out_dir"):
            out["written"] = real5.write_aggregate(res, cfg["out_dir"])
        return out
    raise ValueError(f"real5: unknown step {step!r} (describe | aggregate)")


def run(config: Mapping[str, Any]) -> dict[str, Any]:
    """bench.analyze entry: config["analysis"] in static5 | forecast5 | real5, config["step"] as in the module docstring."""
    name = config.get("analysis")
    if name not in ANALYSES:
        raise ValueError(f"x5: config['analysis'] must be one of {ANALYSES}, got {name!r}")
    out = {"static5": _static5, "forecast5": _forecast5, "real5": _real5}[name](config)
    out.update(component=COMPONENT, cohort=COHORT, sources=dict(SOURCES))
    return out


__all__ = ["ANALYSES", "COMPONENT", "FINAL_AGGREGATES", "SOURCES", "describe", "fc5", "real5", "run", "static5"]
