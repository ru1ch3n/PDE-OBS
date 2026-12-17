"""Phase-3d subcommands of ``python -m pdeobs.bench`` (the same code as the API), kept in their own module so the merge step only
wires them into :mod:`pdeobs.bench.cli` (``add_parsers(sub)`` + ``dispatch(args)``). Standalone: ``python -m pdeobs.bench.cli_p3d``.

    x5 choose-st5      --runs <ST5 root>/runs [--out choices.json]          STATIC-5 screen chooser (T07; validation records only)
    x5 choose-fc5-cno  --runs <FC5 root>/runs [--out choices.json]          FORECAST-5 2-D CNO H0 rule (T07; dev-val records only)
    x5 choose-sdift    --dev-dir <forecast5>/<family>/dev --kappa-up K [--stored-choice choice.json]   SDIFT T choice (T07)
    x5 static5-coverage   [roots] [--no-hash] --out NEW_DIR                   A13 STATIC-5 coverage (180 rows)
    x5 static5-aggregate  [roots] --coverage coverage.json [--frozen F] [--crosscheck] --out NEW_DIR
    x5 static5-recompute  --aggregate DIR --coverage coverage.json --frozen F [--adapted RINO=F] --out receipt.json   (R04 part)
    x5 fc5-aggregate      --results R --pf5-results P [--rescore-dir D ...] [--compose2d-dir D ...] [--ks-dir D] --out NEW_DIR
    x5 real5-aggregate    --frozen F --nets DIR --classical DIR --support-json F --verdict F [--allow-missing] --out NEW_DIR
    oct-old               --root <October root> [--packages H2,P2,H3,H5,H7] [--out per_record.csv.gz] [--summary summary.json]
Roots of the STATIC-5 steps: --oct-root, --oct-import, --st5-root, --reb-results, --results, --reb-root (default: the
environment variables PDEOBS_BENCH_OCT_ROOT, PDEOBS_BENCH_OCT_IMPORT, PDEOBS_BENCH_ST5_ROOT, PDEOBS_BENCH_REB_RESULTS,
PDEOBS_BENCH_REX_RESULTS, PDEOBS_BENCH_REB_ROOT) and --remap OLD=NEW (prefix of the paths recorded in stored files).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

COMMANDS = ("x5", "oct-old")


def _finite(x):
    import math
    if isinstance(x, dict):
        return {str(k): _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    item = getattr(x, "item", None)
    if callable(item) and not isinstance(x, (str, bytes)):
        try:
            return _finite(item())
        except (TypeError, ValueError):
            return str(x)
    return x


def _emit(obj, out: str | None) -> None:
    if out:
        from .rules import write_once_json
        write_once_json(Path(out), _finite(obj))
    print(json.dumps(_finite(obj), indent=1, default=str))


def _roots_args(p) -> None:
    for name in ("oct-root", "oct-import", "st5-root", "reb-results", "results", "reb-root"):
        p.add_argument("--" + name, default=None)
    p.add_argument("--remap", action="append", default=[], help="OLD=NEW prefix of paths recorded in stored files (repeatable)")


def _roots(a):
    from .analyses.x5_static5 import Roots
    remap = dict(item.split("=", 1) for item in a.remap)
    kw = {k: getattr(a, k) for k in ("oct_root", "oct_import", "st5_root", "reb_results", "results", "reb_root") if getattr(a, k)}
    return Roots.from_env(**kw, remap=remap)


def add_parsers(sub) -> None:
    x = sub.add_parser("x5", help="expansion cohort x5: the T07 choosers and the A13 aggregations (STATIC-5, FORECAST-5, REAL-5)")
    xs = x.add_subparsers(dest="x5_cmd", required=True)
    p = xs.add_parser("choose-st5", help="STATIC-5 recipe screens -> chosen variant per (setting, method)")
    p.add_argument("--runs", required=True)
    p.add_argument("--out", default=None)
    p = xs.add_parser("choose-fc5-cno", help="FORECAST-5 2-D CNO development -> learning rate per family (H0 rule)")
    p.add_argument("--runs", required=True)
    p.add_argument("--out", default=None)
    p = xs.add_parser("choose-sdift", help="SDIFT fc5 T choice of one family from its dev files")
    p.add_argument("--dev-dir", required=True)
    p.add_argument("--kappa-up", type=float, required=True)
    p.add_argument("--stored-choice", default=None)
    p.add_argument("--out", default=None)
    p = xs.add_parser("static5-coverage", help="STATIC-5 coverage (180 rows) into a new directory")
    _roots_args(p)
    p.add_argument("--no-hash", action="store_true")
    p.add_argument("--out", required=True)
    p = xs.add_parser("static5-aggregate", help="STATIC-5 aggregate into a new directory (needs the frozen file)")
    _roots_args(p)
    p.add_argument("--coverage", required=True)
    p.add_argument("--frozen", default=None)
    p.add_argument("--crosscheck", action="store_true")
    p.add_argument("--out", required=True)
    p = xs.add_parser("static5-recompute", help="R04 (STATIC-5 part): named comparisons recomputed from a stored aggregate's export")
    p.add_argument("--aggregate", required=True)
    p.add_argument("--coverage", required=True)
    p.add_argument("--frozen", required=True)
    p.add_argument("--adapted", action="append", default=[], help="METHOD=adapted frozen file (repeatable)")
    p.add_argument("--out", default=None)
    p = xs.add_parser("fc5-aggregate", help="FORECAST-5 aggregate into a new directory")
    p.add_argument("--results", required=True)
    p.add_argument("--pf5-results", required=True)
    p.add_argument("--pf5-table1", default=None)
    p.add_argument("--rescore-dir", action="append", default=[])
    p.add_argument("--compose2d-dir", action="append", default=[])
    p.add_argument("--ks-dir", default=None)
    p.add_argument("--sdift-verdict", default=None)
    p.add_argument("--sdift-dir", default=None)
    p.add_argument("--remap", action="append", default=[])
    p.add_argument("--allow-mismatch", action="store_true")
    p.add_argument("--out", required=True)
    p = xs.add_parser("real5-aggregate", help="REAL-5 aggregate into a new directory")
    p.add_argument("--frozen", required=True)
    p.add_argument("--nets", required=True)
    p.add_argument("--classical", required=True)
    p.add_argument("--support-json", required=True)
    p.add_argument("--verdict", required=True)
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--remap", action="append", default=[])
    p.add_argument("--out", required=True)
    o = sub.add_parser("oct-old", help="October old-data H-blocks: read the stored per-record results (results-only, T02)")
    o.add_argument("--root", required=True)
    o.add_argument("--packages", default="H2,P2,H3,H5,H7")
    o.add_argument("--out", default=None, help="per-record table (pdeobs-per-record/1, .csv or .csv.gz; never overwritten)")
    o.add_argument("--summary", default=None)


def dispatch(a) -> int:
    if a.cmd == "oct-old":
        from . import results_oct_old as O
        runs = O.read_root(a.root, packages=tuple(x for x in a.packages.split(",") if x))
        if a.out:
            O.per_record(runs).write(a.out)
        _emit(dict(O.summary(runs), card=O.card()["why_no_executable_path"]), a.summary)
        return 0
    from . import policies_x5 as T
    from .analyses import x5_fc5, x5_real5, x5_static5 as S5
    c = a.x5_cmd
    if c == "choose-st5":
        res = T.st5_choose_runs(a.runs)
        _emit({"%s|%s" % k: {kk: vv for kk, vv in v.items() if kk != "screens"} for k, v in res.items()}, a.out)
        return 0
    if c == "choose-fc5-cno":
        res = T.fc5_cno_choose_runs(a.runs)
        _emit({f: {k: v for k, v in r.items() if k != "dev"} for f, r in res.items()}, a.out)
        return 0
    if c == "choose-sdift":
        _emit(T.sdift_choose_family(a.dev_dir, a.kappa_up, a.stored_choice), a.out)
        return 0
    if c == "static5-coverage":
        rec = S5.coverage(_roots(a), hash_ckpt=not a.no_hash)
        _emit(S5.write_coverage(rec, a.out), None)
        return 0
    if c == "static5-aggregate":
        res = S5.aggregate(_roots(a), coverage_path=a.coverage, frozen_file=a.frozen, crosscheck=a.crosscheck)
        _emit(S5.write_aggregate(res, a.out), None)
        return 0
    if c == "static5-recompute":
        adapted = dict(item.split("=", 1) for item in a.adapted)
        rep = S5.recompute_named(a.aggregate, a.coverage, a.frozen, adapted_json=adapted)
        _emit(rep, a.out)
        return 0 if rep["passed"] else 2
    if c == "fc5-aggregate":
        res = x5_fc5.aggregate(results_root=a.results, pf5_results=a.pf5_results, pf5_table1=a.pf5_table1, rescore_dirs=a.rescore_dir,
                               compose2d_dirs=a.compose2d_dir, ks_dir=a.ks_dir, sdift_verdict=a.sdift_verdict, sdift_dir=a.sdift_dir,
                               allow_mismatch=a.allow_mismatch, remap=dict(item.split("=", 1) for item in a.remap))
        _emit(x5_fc5.write_aggregate(res, a.out), None)
        return 0
    if c == "real5-aggregate":
        res = x5_real5.aggregate(frozen_file=a.frozen, nets_root=a.nets, classical_dir=a.classical, support_json=a.support_json,
                                 verdict_path=a.verdict, allow_missing=a.allow_missing, remap=dict(item.split("=", 1) for item in a.remap))
        _emit(x5_real5.write_aggregate(res, a.out), None)
        return 0
    raise SystemExit(f"unknown x5 command {c!r}")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pdeobs.bench.cli_p3d", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_parsers(sub)
    return dispatch(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
