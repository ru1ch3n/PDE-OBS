"""Phase-3c subcommands of ``python -m pdeobs.bench`` (same implementation as the API: the ``run(config)`` entries of
:mod:`pdeobs.bench.analyses.confirm` (A10) and :mod:`pdeobs.bench.analyses.cost` (A06)), kept in their own module so the
merge step only wires them into :mod:`pdeobs.bench.cli` (``add_parsers(sub)`` + ``dispatch(args)``). Standalone use:
``python -m pdeobs.bench.cli_p3c <command> ...``.

    confirm t7  --task T7_TASK.json (--root OCT | --neural F [--classical F] [--regimes F]) [--stored-t7 t7.json]
                [--c1-csv label_t7_c1_1425.csv] [--exclude-models not_in_stored | ID,ID] [--slice-seeds JSON] [--lenient]
                [--expected-n N] [--per-regime N] --out <new dir>
    confirm e4  (--root OCT | --id-test F --ood F [--v4-id F] [--v4-ood F]) [--task E4_TASK.json] [--published F | none]
                [--stored-e4 e4.json] [--lenient] [--expected-n N] --out <new dir>
    cost protocol                                                              [--out <new dir>]
    cost plan   [--parents parents.json] [--x5-models ID,ID] [--stamp S] [--frozen-ref ref.json] [--no-pf5]
                [--pool-budget-s S] [--pool-chunk N]                           [--out <new dir>]
    cost check  [--rex-results REX/results] [--plan STAMP] [--oct-root OCT] [--pf5-results R --pf5-stage-csv F
                [--pf5-old D] [--pf5-roots A:B]] --out <new dir>
    cost read   FILE [FILE ...]                                                [--out <new dir>]
    cost stages --pf5-results R [--pf5-old D] [--pf5-roots A:B] [--pf5-stage-csv F] [--cost-files A:B] [--out <new dir>]
    cost t8-classical --root V2 --dataset v2:<pde>_<ell>_ref128 (--n7 n7.json | --settings JSON) [--views U256,C256,U1024]
                [--interp] --out <new dir>                                    (CPU; a NEW timing = an environment record)
    cost freeze --out frozen_cost.json                                         (write-once definition file)

Every command writes report.json once into a NEW directory (``--out``; the analysis report schema of bench.analyze) or
prints it. Exit code: 0 pass (or no comparison), 1 partial / not_found, 2 fail.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

COMMANDS = ("confirm", "cost")


def _list(text: str | None, sep: str = ",") -> list[str]:
    return [x for x in (text or "").split(sep) if x]


def _json_arg(text: str | None) -> Any:
    if text is None:
        return None
    p = Path(text)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else json.loads(text)


def add_parsers(sub) -> None:
    c = sub.add_parser("confirm", help="A10: T7 confirmation statistics / E4 RPB paired statistics (bench.analyses.confirm)")
    csub = c.add_subparsers(dest="confirm_cmd", required=True)
    t7 = csub.add_parser("t7", help="T7 (rev8k/n7stats.py) from an October root or per-record tables")
    t7.add_argument("--task", required=True, help="the T7 task file (B and seed)")
    t7.add_argument("--root", default=None)
    t7.add_argument("--neural", default=None, help="per-record file(s) of the n7confirm blocks, ':'-separated")
    t7.add_argument("--classical", default=None, help="per-record file(s) of the N7cls references, ':'-separated")
    t7.add_argument("--regimes", default=None, help="JSON file {sample_id: regime} (the October exports carry no regime)")
    t7.add_argument("--stored-t7", default=None)
    t7.add_argument("--c1-csv", default=None)
    t7.add_argument("--exclude-models", default=None, help="not_in_stored or a comma list of model ids")
    t7.add_argument("--slice-seeds", default=None, help="JSON {\"<key>__<ell>\": seed} (file or text)")
    t7.add_argument("--expected-n", type=int, default=600)
    t7.add_argument("--per-regime", type=int, default=200, help="declared parents per regime; 0 = unchecked")
    t7.add_argument("--lenient", action="store_true", help="strict=False, require_complete=False (the campaign's silent handling)")
    t7.add_argument("--out", default=None)
    e4 = csub.add_parser("e4", help="E4 (rev8k/rpbstats.py) from an October root or per-record tables")
    e4.add_argument("--task", default=None)
    e4.add_argument("--root", default=None)
    e4.add_argument("--id-test", default=None, help="per-record file(s) of the v2eval7 RPB / RPBn blocks, ':'-separated")
    e4.add_argument("--ood", default=None, help="per-record file(s) of the rpbood blocks, ':'-separated")
    e4.add_argument("--v4-id", default=None, help="runs/V4cls__poisson__rpb/v4_classical.json")
    e4.add_argument("--v4-ood", default=None, help="runs/V4cls__poisson__rpb__ood/v4_classical.json")
    e4.add_argument("--published", default=None, help="final_analyses/e4_rpb_paired_bootstrap.json (default: the repository file; 'none')")
    e4.add_argument("--stored-e4", default=None)
    e4.add_argument("--expected-n", type=int, default=256)
    e4.add_argument("--lenient", action="store_true")
    e4.add_argument("--out", default=None)

    k = sub.add_parser("cost", help="A06: COST protocol, plans, R19 protocol checks, stored timing records, PF5 stage seconds")
    ksub = k.add_subparsers(dest="cost_cmd", required=True)
    p = ksub.add_parser("protocol", help="the frozen definition, the T8 protocol and task files, their protocol digests")
    p.add_argument("--out", default=None)
    p = ksub.add_parser("plan", help="the x5 COST plan (rex/stageF.py cost-plan without the file system)")
    p.add_argument("--parents", default=None, help="JSON [[run, root, views] | [run, views], ...] (file or text); default the October list")
    p.add_argument("--x5-models", default=None, help="comma list of the x5 model ids (U256, s1101)")
    p.add_argument("--stamp", default="<stamp>")
    p.add_argument("--frozen-ref", default=None, help="JSON {path, sha256} of the frozen definition (file or text)")
    p.add_argument("--no-pf5", action="store_true")
    p.add_argument("--pool-budget-s", type=float, default=None)
    p.add_argument("--pool-chunk", type=int, default=None)
    p.add_argument("--out", default=None)
    p = ksub.add_parser("check", help="receipt R19: protocol identity of the stored COST / T8 / PF5 artefacts (T5)")
    p.add_argument("--rex-results", default=None)
    p.add_argument("--plan", default=None)
    p.add_argument("--oct-root", default=None)
    p.add_argument("--pf5-results", default=None)
    p.add_argument("--pf5-stage-csv", default=None)
    p.add_argument("--pf5-old", default=None)
    p.add_argument("--pf5-roots", default=None, help="':'-separated campaign run roots")
    p.add_argument("--out", default=None)
    p = ksub.add_parser("read", help="stored timing records as public environment records")
    p.add_argument("paths", nargs="+")
    p.add_argument("--out", default=None)
    p = ksub.add_parser("stages", help="PF5 stage seconds (pf5/aggregate.py table5_stages) and accounting rows")
    p.add_argument("--pf5-results", required=True)
    p.add_argument("--pf5-old", default=None)
    p.add_argument("--pf5-roots", default=None)
    p.add_argument("--pf5-stage-csv", default=None)
    p.add_argument("--cost-files", default=None, help="':'-separated accounting JSON files")
    p.add_argument("--out", default=None)
    p = ksub.add_parser("t8-classical", help="a new T8 classical timing on CPU (environment record)")
    p.add_argument("--root", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--n7", default=None)
    p.add_argument("--settings", default=None, help="JSON {cov_reg, gappy_rank, gappy_reg} (file or text)")
    p.add_argument("--views", default=None)
    p.add_argument("--interp", action="store_true")
    p.add_argument("--repo-root", default=None)
    p.add_argument("--out", required=True)
    p = ksub.add_parser("freeze", help="write the frozen COST definition once")
    p.add_argument("--out", required=True)


def config_of(a: argparse.Namespace) -> tuple[str, dict[str, Any]]:
    """(analysis key, config) of a parsed command line: the exact config the API receives."""
    if a.cmd == "confirm":
        if a.confirm_cmd == "t7":
            cfg: dict[str, Any] = {"analysis": "t7_confirm", "task": a.task, "expected_n": a.expected_n,
                                   "per_regime": a.per_regime or None, "strict": not a.lenient, "require_complete": not a.lenient}
            if a.root:
                cfg["root"] = a.root
            else:
                cfg["tables"] = {"neural": _list(a.neural, ":"), "classical": _list(a.classical, ":") or None}
                if a.regimes:
                    cfg["regimes"] = a.regimes
            for key, val in (("stored_t7", a.stored_t7), ("stored_c1_csv", a.c1_csv)):
                if val:
                    cfg[key] = val
            if a.exclude_models:
                cfg["exclude_models"] = a.exclude_models if a.exclude_models == "not_in_stored" else _list(a.exclude_models)
            if a.slice_seeds:
                cfg["slice_seeds"] = _json_arg(a.slice_seeds)
            return "t7_confirm", cfg
        cfg = {"analysis": "e4_rpb_paired", "task": a.task, "expected_n": a.expected_n, "strict": not a.lenient, "require_complete": not a.lenient}
        if a.root:
            cfg["root"] = a.root
        else:
            cfg["tables"] = {k: _list(v, ":") for k, v in (("id_test", a.id_test), ("ood", a.ood)) if v}
            cfg["v4_classical"] = {k: v for k, v in (("id_test", a.v4_id), ("ood", a.v4_ood)) if v}
        if a.published:
            cfg["published"] = False if a.published.lower() == "none" else a.published
        if a.stored_e4:
            cfg["stored_e4"] = a.stored_e4
        return "e4_rpb_paired", cfg
    cmd = a.cost_cmd
    if cmd == "protocol":
        return "cost", {"mode": "protocol"}
    if cmd == "plan":
        cfg = {"mode": "plan", "stamp": a.stamp, "pf5": not a.no_pf5}
        if a.parents:
            cfg["parents"] = _json_arg(a.parents)
        if a.x5_models:
            cfg["x5_models"] = _list(a.x5_models)
        if a.frozen_ref:
            cfg["frozen"] = _json_arg(a.frozen_ref)
        if a.pool_budget_s is not None:
            cfg["pool_budget_s"] = a.pool_budget_s
        if a.pool_chunk is not None:
            cfg["pool_chunk"] = a.pool_chunk
        return "cost", cfg
    if cmd == "check":
        cfg = {"mode": "check"}
        for key, val in (("rex_results", a.rex_results), ("plan", a.plan), ("oct_root", a.oct_root), ("pf5_results", a.pf5_results),
                         ("pf5_stage_csv", a.pf5_stage_csv), ("pf5_old", a.pf5_old)):
            if val:
                cfg[key] = val
        if a.pf5_roots:
            cfg["pf5_roots"] = _list(a.pf5_roots, ":")
        return "cost", cfg
    if cmd == "read":
        return "cost", {"mode": "read", "paths": list(a.paths)}
    if cmd == "stages":
        cfg = {"mode": "stages", "pf5_results": a.pf5_results, "pf5_old": a.pf5_old, "pf5_roots": _list(a.pf5_roots, ":")}
        if a.pf5_stage_csv:
            cfg["pf5_stage_csv"] = a.pf5_stage_csv
        if a.cost_files:
            cfg["cost_files"] = _list(a.cost_files, ":")
        return "cost", cfg
    if cmd == "t8-classical":
        cfg = {"mode": "t8_classical", "root": a.root, "dataset": a.dataset, "interp": bool(a.interp), "repo_root": a.repo_root}
        if a.n7:
            cfg["n7"] = a.n7
        if a.settings:
            cfg["settings"] = _json_arg(a.settings)
        if a.views:
            cfg["views"] = _list(a.views)
        return "cost", cfg
    raise ValueError(f"unknown cost command {cmd!r}")


def run_report(key: str, config: Mapping[str, Any], out: str | None) -> dict[str, Any]:
    """bench.analyze semantics for the two modules (the dispatcher entry is added at the merge): a NEW output directory,
    the analysis report schema, utc and the bench code digest, report.json written once."""
    from .rules import code_sha, utc, write_once_json
    if out is not None:
        d = Path(out)
        if d.exists() and any(d.iterdir()):
            raise FileExistsError(f"{d} is not empty; analyses write into a new directory")
    if key == "cost":
        from .analyses.cost import run
    else:
        from .analyses.confirm import run
    report = dict(run(dict(config)))
    report.update({"schema": "pdeobs-bench-analysis/1", "utc": utc(), "code": code_sha()})
    if out is not None:
        write_once_json(Path(out) / "report.json", report)
    return report


def _exit(status: Any) -> int:
    return {"fail": 2, "partial": 1, "not_found": 1}.get(str(status), 0)


def dispatch(a: argparse.Namespace) -> int:
    if a.cmd == "cost" and a.cost_cmd == "freeze":
        from .analyses.cost import freeze_cost
        print(json.dumps(freeze_cost(a.out), indent=1))
        return 0
    key, cfg = config_of(a)
    rep = run_report(key, cfg, a.out)
    status = rep.get("status")
    if a.out is None:
        print(json.dumps(rep, indent=1, default=str))
    else:
        print(json.dumps({"analysis": rep.get("analysis"), "mode": rep.get("mode"), "status": status, "report": str(Path(a.out) / "report.json")}))
    return _exit(status)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pdeobs.bench.cli_p3c", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_parsers(sub)
    a = ap.parse_args(argv)
    return dispatch(a)


if __name__ == "__main__":
    sys.exit(main())
