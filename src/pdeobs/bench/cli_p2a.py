"""Phase-2a subcommands of ``python -m pdeobs.bench`` (same implementation as the API), kept in their own module so the
merge step only wires them into :mod:`pdeobs.bench.cli` (``add_parsers(sub)`` + ``dispatch(args)``). Standalone use:
``python -m pdeobs.bench.cli_p2a <command> ...``.

    plan       <suite> --dataset KEY [--parent RUN] [--eval-id ID] [--test-dataset KEY] [--noise-record F] [--noise-declaration F]
               [--frozen-geometry F] [--views U256:0,C256:1] [--grid N] --out plan.json          (no data read)
    plan-task  --task TASK.json [--noise-record F] [--noise-declaration F] [--frozen-geometry F] --out plan.json
    policy     (--run RUN_ID | --task TASK.json) [--recipes F]                                    (prints the policy and recipe)
    classical  v4cls | p3 --dataset KEY --root V2 [--test-part test|ood|confirm] [--grid N] --out result.json
               (CPU; reads the training, validation and test splits; the selection is written into the result before the
               test loop starts)
The XW256 commands live with the measurement interface: ``python -m pdeobs.measurements.regions check | convert``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

COMMANDS = ("plan", "plan-task", "policy", "classical")


def _finite(x):
    """JSON-safe copy: numpy scalars to Python numbers; a non-finite float (a failed solve scored inf, a dynamic dc NaN)
    becomes null, never Infinity / NaN in a written result."""
    import math
    import numpy as np
    if isinstance(x, dict):
        return {str(k): _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    if isinstance(x, np.generic):
        return _finite(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _write_new(path: str, obj) -> None:
    from .rules import write_once_json
    write_once_json(Path(path), _finite(obj))


def _views(text: str | None):
    if not text:
        return None
    out = []
    for item in text.split(","):
        proto, _, rep = item.strip().partition(":")
        out.append((proto, int(rep or 0)))
    return out


def add_parsers(sub) -> None:
    p = sub.add_parser("plan", help="the evaluation plan of a suite (labels, layouts, noise, population; no data read)")
    p.add_argument("suite")
    p.add_argument("--dataset", required=True)
    p.add_argument("--parent", default=None)
    p.add_argument("--eval-id", default=None)
    p.add_argument("--test-dataset", default=None)
    p.add_argument("--noise-record", default=None)
    p.add_argument("--noise-declaration", default=None)
    p.add_argument("--frozen-geometry", default=None)
    p.add_argument("--views", default=None, help="n7confirm / rpbood: PROTO:REP,PROTO:REP")
    p.add_argument("--grid", type=int, default=None)
    p.add_argument("--out", required=True)
    t = sub.add_parser("plan-task", help="the plan of a campaign evaluation task file")
    t.add_argument("--task", required=True)
    t.add_argument("--noise-record", default=None)
    t.add_argument("--noise-declaration", default=None)
    t.add_argument("--frozen-geometry", default=None)
    t.add_argument("--out", required=True)
    q = sub.add_parser("policy", help="the training policy of a run id (public recipes) or of a campaign task file")
    g = q.add_mutually_exclusive_group(required=True)
    g.add_argument("--run")
    g.add_argument("--task")
    q.add_argument("--recipes", default=None)
    c = sub.add_parser("classical", help="P3 / V4cls classical references with their validation selection (CPU)")
    c.add_argument("study", choices=("v4cls", "p3"))
    c.add_argument("--dataset", required=True)
    c.add_argument("--root", required=True)
    c.add_argument("--test-part", default="test", choices=("test", "ood", "confirm"))
    c.add_argument("--grid", type=int, default=None)
    c.add_argument("--diagnostics", action="store_true")
    c.add_argument("--out", required=True)


def dispatch(a) -> int:
    if a.cmd == "plan":
        from .suites_p2 import plan
        fz = a.frozen_geometry
        if fz:
            from .suites_p2 import load_frozen_geometry
            fz = load_frozen_geometry(fz)
        decl = json.loads(Path(a.noise_declaration).read_text(encoding="utf-8")) if a.noise_declaration else None
        p = plan(a.suite, dataset=a.dataset, parent_run_id=a.parent, eval_id=a.eval_id, test_dataset=a.test_dataset,
                 noise_record=a.noise_record, noise_declaration=decl, frozen_geometry=fz, views=_views(a.views), grid=a.grid)
        _write_new(a.out, dict(p.to_dict(), plan_sha256=p.sha256()))
        print(json.dumps({"plan": a.out, "suite": p.suite, "blocks": len(p.blocks), "dataset": p.dataset, "part": p.part,
                          "expected_n": p.expected_n, "eval_id": p.eval_id, "sha256": p.sha256()}))
        return 0
    if a.cmd == "plan-task":
        from .suites_p2 import load_frozen_geometry, plan_from_task
        task = json.loads(Path(a.task).read_text(encoding="utf-8"))
        fz = load_frozen_geometry(a.frozen_geometry) if a.frozen_geometry else None
        decl = json.loads(Path(a.noise_declaration).read_text(encoding="utf-8")) if a.noise_declaration else None
        p = plan_from_task(task, noise_record=a.noise_record, noise_declaration=decl, frozen_geometry=fz)
        _write_new(a.out, dict(p.to_dict(), plan_sha256=p.sha256()))
        print(json.dumps({"plan": a.out, "suite": p.suite, "blocks": len(p.blocks), "eval_id": p.eval_id, "sha256": p.sha256()}))
        return 0
    if a.cmd == "policy":
        from .policies import run_spec
        spec = run_spec(task=json.loads(Path(a.task).read_text(encoding="utf-8"))) if a.task else run_spec(a.run, recipes_path=a.recipes)
        print(json.dumps(spec.to_dict(), indent=1, default=str))
        return 0
    if a.cmd == "classical":
        from .classical import VIEWS_DEV, records, run_p3, run_v4cls
        from .data import dataset
        grid = a.grid
        train = records(dataset(a.dataset, root=a.root, part="train", grid=grid), "U256")
        val = dataset(a.dataset, root=a.root, part="validation", grid=grid)
        dev = {}
        for v in VIEWS_DEV:
            try:
                dev[v] = records(val, v)
            except ValueError:                                   # a view that does not exist on the grid (V4cls skips it)
                continue
        test = dataset(a.dataset, root=a.root, part=a.test_part, grid=grid)

        def loader(v):
            return records(test, v)
        out = run_v4cls(train, dev, loader, grid=grid or train.side, diagnostics=a.diagnostics) if a.study == "v4cls" else run_p3(train, dev, loader)
        out.update(dataset=a.dataset, test_part=a.test_part, test_receipt=test.receipt)
        _write_new(a.out, out)
        sel = out["selection"]
        print(json.dumps({"result": a.out, "selection": {k: sel[k] for k in sel if k in ("gappy", "cov", "rank", "reg")}}, default=str))
        return 0
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pdeobs.bench.cli_p2a", description="pdeobs.bench phase-2a commands (plans, policies, classical)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_parsers(sub)
    return dispatch(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["COMMANDS", "add_parsers", "dispatch", "main"]
