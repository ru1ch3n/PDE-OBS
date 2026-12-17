"""Phase-3a subcommands of ``python -m pdeobs.bench`` (the same implementation as the API: :mod:`pdeobs.bench.load`,
:mod:`pdeobs.bench.load_receipts`), kept in their own module so the merge step only wires them into
:mod:`pdeobs.bench.cli` (``add_parsers(sub)`` + ``dispatch(args)``). Standalone use: ``python -m pdeobs.bench.cli_p3a``.

    load        --key method:fno_v2 --recipe RUN_ID --checkpoint weights.pt (--sha256 H | --models-manifest F | --unverified)
                [--trust-checkpoint] [--device cpu] [--fft auto|native|cufft_compat] [--v4-record F] [--v4-stats-root ROOT]
                | --run-dir <root>/runs/<run id> [--stats-root ROOT | --no-stats-root] [--trust-checkpoint] ...
                (prints the predictor card: architecture, digest verdict, normaliser guard, parameters, fft; no data read)
    load-replay the load options + --suite S --data-root V2 --stored (EVAL_DIR | per_record/<suite>.csv.gz)
                [--stored-run-id ID] [--noise-record F] [--test-dataset KEY] [--views P:R,...] [--max-records N]
                [--class auto|T2-OCT|T3] [--trained-device NAME] --out NEW_DIR      (writes R05__<run>__<suite>.json once)
    r05-sample  --runs-long A=results/revision_october/runs_long.part-A.csv --runs-long B=... [--exclude RUN_ID ...] [--out F]

Exit codes: 0 done (replay: receipt pass), 1 replay fail, 2 refused (digest, guard, architecture, inputs), 3 unavailable.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

COMMANDS = ("load", "load-replay", "r05-sample")


def _add_load_options(p) -> None:
    p.add_argument("--key", default=None, help="method:fno_v2 | method:voronoi_cnn (default: from the run)")
    p.add_argument("--recipe", default=None, help="the run id (frozen recipe of configs/paper/october/recipes.yaml)")
    p.add_argument("--checkpoint", default=None)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--sha256", default=None)
    g.add_argument("--models-manifest", default=None, help="october2026 models_manifest.part-N.json (weights_sha256)")
    g.add_argument("--unverified", action="store_true", help="load without an expected digest (labelled)")
    p.add_argument("--run-dir", default=None, help="a campaign run directory <root>/runs/<run id> (completion + identity task)")
    s = p.add_mutually_exclusive_group()
    s.add_argument("--stats-root", default=None, help="the root holding config/v4_norm_stats (default: the root of --run-dir)")
    s.add_argument("--no-stats-root", action="store_true", help="skip the root record rule (a copied run directory)")
    p.add_argument("--v4-record", default=None, help="a frozen v4_norm_stats record to check the buffers against")
    p.add_argument("--v4-stats-root", default=None, help="with --checkpoint: the campaign root rule for the V4 record")
    p.add_argument("--trust-checkpoint", action="store_true", help="allow a pickled training payload (your own files only)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--fft", default="auto", choices=("auto", "native", "cufft_compat"))
    p.add_argument("--batch", type=int, default=32)


def add_parsers(sub) -> None:
    lo = sub.add_parser("load", help="load an October FNO / Voronoi-CNN checkpoint (digest, normaliser guard) and print its card")
    _add_load_options(lo)
    rp = sub.add_parser("load-replay", help="R05: replay a run's suite through bench against the stored per-record errors")
    _add_load_options(rp)
    rp.add_argument("--suite", required=True)
    rp.add_argument("--data-root", required=True)
    rp.add_argument("--stored", required=True, help="campaign eval directory runs/<eval id>/eval/<suite> or per_record/<suite>.csv.gz")
    rp.add_argument("--stored-run-id", default=None)
    rp.add_argument("--noise-record", default=None)
    rp.add_argument("--test-dataset", default=None)
    rp.add_argument("--views", default=None, help="rpbood / n7confirm: PROTO:REP,PROTO:REP")
    rp.add_argument("--max-records", type=int, default=None, help="quick check only (never a receipt)")
    rp.add_argument("--class", dest="klass", default="auto", choices=("auto", "T2-OCT", "T3"))
    rp.add_argument("--trained-device", default=None)
    rp.add_argument("--out", required=True)
    sm = sub.add_parser("r05-sample", help="the R05 sample chosen by identity from the run-level tables")
    sm.add_argument("--runs-long", action="append", required=True, help="PART=path (A=..., B=...) or a path")
    sm.add_argument("--exclude", action="append", default=[], help="run ids whose checkpoint is not available")
    sm.add_argument("--out", default=None)


def _predictor(a):
    from . import load as L
    if a.run_dir:
        stats = False if a.no_stats_root else (a.stats_root or None)
        return L.load_run(a.run_dir, stats_root=stats, v4_record=a.v4_record, trust_checkpoint=a.trust_checkpoint, device=a.device,
                          fft=a.fft, batch=a.batch)
    if not (a.recipe and a.checkpoint):
        raise SystemExit("give --run-dir, or --recipe RUN_ID with --checkpoint")
    key = a.key
    if key is None:
        key = L.architecture(a.recipe).method_key
    return L.load(key, a.checkpoint, recipe=a.recipe, expected_sha256=a.sha256, models_manifest=a.models_manifest,
                  allow_unverified=a.unverified, trust_checkpoint=a.trust_checkpoint, device=a.device, fft=a.fft, batch=a.batch,
                  v4_record=a.v4_record, v4_stats_root=a.v4_stats_root)


def _views(text):
    if not text:
        return None
    out = []
    for item in text.split(","):
        proto, _, rep = item.strip().partition(":")
        out.append((proto, int(rep or 0)))
    return out


def _runs_long(items):
    out = {}
    for i, item in enumerate(items):
        part, sep, path = item.partition("=")
        if sep:
            out[part] = path
        else:
            out["A" if "part-A" in item else "B" if "part-B" in item else str(i)] = item
    return out


def dispatch(a) -> int:
    from .catalog import Unavailable
    from .inputs import BenchContractError
    from .load import LoadError
    try:
        if a.cmd == "load":
            from .load import describe
            print(json.dumps(describe(_predictor(a)), indent=1, default=str))
            return 0
        if a.cmd == "load-replay":
            from .load_receipts import replay
            p = _predictor(a)
            rec = replay(p, p.card["run_id"], a.suite, data_root=a.data_root, stored=a.stored, stored_run_id=a.stored_run_id,
                         noise_record=a.noise_record, test_dataset=a.test_dataset, views=_views(a.views), max_records=a.max_records,
                         klass=a.klass, trained_device=a.trained_device, out=a.out)
            print(json.dumps({k: rec.get(k) for k in ("run_id", "suite", "status", "pass", "class", "summary", "stored_run_id")}, indent=1,
                             default=str))
            return 0 if rec["pass"] else 1
        if a.cmd == "r05-sample":
            from .load_receipts import r05_sample
            s = r05_sample(_runs_long(a.runs_long), exclude=a.exclude)
            if a.out:
                from .rules import write_once_json
                write_once_json(Path(a.out), s)
            print(json.dumps(s, indent=1, default=str))
            return 0
    except Unavailable as exc:
        print(str(exc), file=sys.stderr)
        return 3
    except (LoadError, BenchContractError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pdeobs.bench.cli_p3a", description="pdeobs.bench phase-3a commands (bench.load, R05)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_parsers(sub)
    return dispatch(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["COMMANDS", "add_parsers", "dispatch", "main"]
