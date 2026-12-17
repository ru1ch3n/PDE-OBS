"""Phase-3b subcommands of ``python -m pdeobs.bench`` (same implementation as the API), kept in their own module so the merge
step only wires them into :mod:`pdeobs.bench.cli` (``add_parsers(sub)`` + ``dispatch(args)``). Standalone use:
``python -m pdeobs.bench.cli_p3b <command> ...``.

    suite-plan  v2eval7_prefix_pass250 (--task P6_TASK.json | --dataset KEY [--parent RUN] [--grid N]) --out plan.json
                e5compose --seed S [--reg R] [--task E5_TASK.json] --out plan.json                      (no data read)
    health      gate --run-dir DIR [--batch-size N] [--records-per-epoch N] [--train-records N] [--epochs N]
                (re-derive the completion gate of a stored campaign run and compare it with its health.json; exit 0 equal,
                1 different, 4 not found) | describe
    mixture     describe | config --base BASE_CONFIG.json --pde P --method M --epochs E --out study.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

COMMANDS = ("suite-plan", "health", "mixture")


def _write_new(path: str, obj) -> None:
    from .cli_p2a import _finite
    from .rules import write_once_json
    write_once_json(Path(path), _finite(obj))


def add_parsers(sub) -> None:
    p = sub.add_parser("suite-plan", help="plans of suite:v2eval7_prefix_pass250 and suite:e5compose (no data read)")
    p.add_argument("suite", choices=("v2eval7_prefix_pass250", "e5compose"))
    p.add_argument("--task", default=None, help="a P6 / V4P6 training task file, or the E5compose task file")
    p.add_argument("--dataset", default=None)
    p.add_argument("--parent", default=None)
    p.add_argument("--grid", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--reg", type=float, default=None)
    p.add_argument("--out", required=True)
    h = sub.add_parser("health", help="T09 health: the completion gate of a stored run; the detectors and the failure policy")
    h.add_argument("action", choices=("gate", "describe"))
    h.add_argument("--run-dir", default=None)
    h.add_argument("--batch-size", type=int, default=None)
    h.add_argument("--records-per-epoch", type=int, default=None)
    h.add_argument("--train-records", type=int, default=None)
    h.add_argument("--epochs", type=int, default=None)
    m = sub.add_parser("mixture", help="the S-MIX5 training mixture mix:mixed_nine_views (O03)")
    m.add_argument("action", choices=("describe", "config"))
    m.add_argument("--base", default=None, help="the frozen builder's config of the base view random_50pct (JSON)")
    m.add_argument("--pde", default=None)
    m.add_argument("--method", default=None)
    m.add_argument("--epochs", type=int, default=None)
    m.add_argument("--out", default=None)


def dispatch(a) -> int:
    if a.cmd == "suite-plan":
        from . import suites_p3 as SP3
        task = json.loads(Path(a.task).read_text(encoding="utf-8")) if a.task else None
        if a.suite == "e5compose":
            if a.seed is None:
                raise SystemExit("e5compose plans are per training seed: --seed")
            p = SP3.plan_e5_from_task(task, a.seed, reg=a.reg) if task else SP3.plan_e5(a.seed, reg=a.reg)
            blocks = len(p.arms)
        else:
            if task:
                p = SP3.plan_prefix_from_task(task)
            else:
                if not a.dataset:
                    raise SystemExit("give --task or --dataset")
                p = SP3.plan_prefix(dataset=a.dataset, parent_run_id=a.parent, grid=a.grid)
            blocks = len(p.blocks)
        _write_new(a.out, dict(p.to_dict(), plan_sha256=p.sha256()))
        print(json.dumps({"plan": a.out, "suite": p.suite, "blocks": blocks, "eval_id": p.eval_id, "sha256": p.sha256()}))
        return 0
    if a.cmd == "health":
        from . import health as H
        if a.action == "describe":
            print(json.dumps(H.describe(), indent=1, default=str))
            return 0
        if not a.run_dir:
            raise SystemExit("health gate needs --run-dir")
        rec = H.check_stored_run(a.run_dir, batch_size=a.batch_size, records_per_epoch=a.records_per_epoch, train_records=a.train_records,
                                 epochs=a.epochs)
        print(json.dumps(rec, indent=1, default=str))
        if rec.get("status") == "not_found":
            return 4
        return 0 if rec.get("pass") else 1
    if a.cmd == "mixture":
        from . import policies_p3 as PL3
        if a.action == "describe":
            print(json.dumps(PL3.describe(), indent=1, default=str))
            return 0
        if not (a.base and a.pde and a.method and a.epochs and a.out):
            raise SystemExit("mixture config needs --base, --pde, --method, --epochs and --out")
        base = json.loads(Path(a.base).read_text(encoding="utf-8"))
        cfg = PL3.study_config(base, pde=a.pde, method=a.method, epochs=a.epochs)
        _write_new(a.out, cfg)
        print(json.dumps({"config": a.out, "name": cfg["name"], "mask": cfg["data"]["mask"]}))
        return 0
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pdeobs.bench.cli_p3b", description="pdeobs.bench phase-3b commands (suite plans, health, mixture)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_parsers(sub)
    return dispatch(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["COMMANDS", "add_parsers", "dispatch", "main"]
