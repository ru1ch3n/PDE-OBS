"""Command line of :mod:`pdeobs.bench` (same implementation as the Python API).

    python -m pdeobs.bench list [--kind datasets] [--availability adapter] [--status phase2] [--study REV-RINO] [--entries methods]
    python -m pdeobs.bench describe cno_classic | O08 | v2:C256
    python -m pdeobs.bench require method:cno_classic                       # exit 3 with the reason when not executable
    python -m pdeobs.bench suite n2noise [--pde poisson] [--grid 128]
    python -m pdeobs.bench masks --observation v2:C256 --pde poisson --parents parents.txt [--grid 128] [--epoch 0] --out masks.npz
    python -m pdeobs.bench score --prediction p.npz --targets t.npz [--scorer rev8k_strict_v1] [--targets-dtype float64] --out score.json
    python -m pdeobs.bench compare --a a.csv.gz --b b.csv.gz --run-a RUN --run-b RUN --view V [--preset st5_frozen] --out cmp.json
    python -m pdeobs.bench freeze --kind comparisons --rule rule.json --before "before any test score is read" --out frozen.json
    python -m pdeobs.bench analyze deploy --config deploy.json --out <new dir>
    python -m pdeobs.bench catalog-md --out docs/bench_catalog.md
  phase 2, part A (pdeobs.bench.cli_p2a):
    python -m pdeobs.bench plan <suite> --dataset KEY [--parent RUN] [--noise-record F] [--frozen-geometry F] [--views P:R,...] --out plan.json
    python -m pdeobs.bench plan-task --task TASK.json [--noise-record F] --out plan.json
    python -m pdeobs.bench policy (--run RUN_ID | --task TASK.json)
    python -m pdeobs.bench classical v4cls|p3 --dataset KEY --root V2 [--test-part test|ood|confirm] [--grid N] --out result.json
  phase 2, parts B and C (forwarded unchanged):
    python -m pdeobs.bench forecast <command> ...      = python -m pdeobs.bench.forecast <command> ...
    python -m pdeobs.bench adapters <command> ...      = python -m pdeobs.bench.adapters <command> ...
  phase 3, part A (pdeobs.bench.cli_p3a):
    python -m pdeobs.bench load (--recipe RUN_ID --checkpoint F (--sha256 H | --models-manifest F | --unverified)
        | --run-dir <root>/runs/<run id> [--stats-root R | --no-stats-root]) [--key method:fno_v2|method:voronoi_cnn]
        [--trust-checkpoint] [--device cpu] [--fft auto|native|cufft_compat] [--v4-record F] [--v4-stats-root R] [--batch 32]
    python -m pdeobs.bench load-replay <load options> --suite S --data-root V2
        --stored (<root>/runs/<eval id>/eval/<suite> | per_record/<suite>.csv.gz) [--stored-run-id ID] [--noise-record F]
        [--test-dataset KEY] [--views P:R,...] [--max-records N] [--class auto|T2-OCT|T3] [--trained-device NAME] --out NEW_DIR
    python -m pdeobs.bench r05-sample --runs-long A=results/revision_october/runs_long.part-A.csv
        --runs-long B=results/revision_october/runs_long.part-B.csv [--exclude RUN_ID] [--out sample.json]
  phase 3, part B (pdeobs.bench.cli_p3b):
    python -m pdeobs.bench suite-plan v2eval7_prefix_pass250 (--task P6_TASK.json | --dataset KEY [--parent RUN] [--grid N]) --out plan.json
    python -m pdeobs.bench suite-plan e5compose --seed S [--reg R] [--task E5compose__ns__ell0025.json] --out plan.json
    python -m pdeobs.bench health gate --run-dir DIR [--batch-size N] [--records-per-epoch N] [--train-records N] [--epochs N]
        | describe                                    # exit 0 equal, 1 different, 4 not found
    python -m pdeobs.bench mixture describe | config --base BASE.json --pde P --method M --epochs E --out study.json
  phase 3, part C (pdeobs.bench.cli_p3c):
    python -m pdeobs.bench confirm t7 --task T7_TASK.json (--root OCT | --neural F [--classical F] [--regimes F]) [--stored-t7 t7.json]
        [--c1-csv label_t7_c1_1425.csv] [--exclude-models not_in_stored|IDS] [--slice-seeds JSON] [--lenient] --out <new dir>
    python -m pdeobs.bench confirm e4 (--root OCT | --id-test F --ood F [--v4-id F] [--v4-ood F]) [--task E4_TASK.json]
        [--published F|none] [--stored-e4 e4.json] [--lenient] --out <new dir>
    python -m pdeobs.bench cost protocol|plan|check|read|stages|t8-classical|freeze ... [--out <new dir>]
        # exit 0 pass / no comparison, 1 partial / not_found, 2 fail
  phase 3, part D (pdeobs.bench.cli_p3d):
    python -m pdeobs.bench x5 choose-st5 --runs <ST5 root>/runs [--out F] | choose-fc5-cno --runs <FC5 root>/runs [--out F]
        | choose-sdift --dev-dir D --kappa-up K [--stored-choice F]
    python -m pdeobs.bench x5 static5-coverage [roots] [--no-hash] --out NEW | static5-aggregate [roots] --coverage F [--frozen F]
        [--crosscheck] --out NEW | static5-recompute --aggregate D --coverage F --frozen F [--adapted RINO=F] [--out F]
    python -m pdeobs.bench x5 fc5-aggregate --results R --pf5-results P [--rescore-dir D ...] [--compose2d-dir D ...] --out NEW
        | real5-aggregate --frozen F --nets D --classical D --support-json F --verdict F --out NEW
    python -m pdeobs.bench oct-old --root <October root> [--packages H2,P2,H3,H5,H7] [--out per_record.csv.gz] [--summary F]

``score`` reads a prediction and a separately supplied targets file; ``predict`` is an API call (bench.predict) because a
predictor is code. ``--plugin MODULE`` imports a module first (adapters register themselves there).
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Sequence

# subcommands forwarded with their own argument parsers (phase 2, parts B and C): name -> module with main(argv)
DELEGATES = {"forecast": "pdeobs.bench.forecast.cli", "adapters": "pdeobs.bench.adapters.__main__"}


def _delegated(argv: Sequence[str] | None):
    """(subcommand, remaining arguments, plugins) when the command line is ``[--plugin M ...] forecast|adapters ...``; the
    remainder (including its own --help) is passed on unchanged, so it never goes through this parser."""
    args = list(sys.argv[1:] if argv is None else argv)
    plugins, i = [], 0
    while i < len(args):
        if args[i] == "--plugin" and i + 1 < len(args):
            plugins.append(args[i + 1])
            i += 2
        elif args[i].startswith("--plugin="):
            plugins.append(args[i].split("=", 1)[1])
            i += 1
        else:
            break
    if i < len(args) and args[i] in DELEGATES:
        return args[i], args[i + 1:], plugins
    return None


def _print(obj) -> None:
    print(json.dumps(obj, indent=1, default=str))


def _write_new(path: str, text: str) -> None:
    p = Path(path)
    if p.exists():
        raise SystemExit(f"refusing to overwrite {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def _read_table(path: str, run: str | None, view: str | None):
    from .records import read_october_per_record, read_table
    try:
        t = read_table(path)
    except ValueError:
        t = read_october_per_record(path, None if run is None else [run])
    if run is not None:
        t = t.filter(run_id=run)
    if view is not None:
        t = t.view(view)
    return t


def main(argv: Sequence[str] | None = None) -> int:
    from . import cli_p2a, cli_p3a, cli_p3b, cli_p3c, cli_p3d
    forward = _delegated(argv)
    if forward is not None:
        name, rest, plugins = forward
        for mod in plugins:
            importlib.import_module(mod)
        rc = importlib.import_module(DELEGATES[name]).main(rest)
        return int(rc or 0)
    ap = argparse.ArgumentParser(prog="python -m pdeobs.bench", description="PDE-OBS unified component API (see docs/bench.md)")
    ap.add_argument("--plugin", action="append", default=[], help="module to import first")
    sub = ap.add_subparsers(dest="cmd", required=True)
    li = sub.add_parser("list", help="catalogue cards or registry entries")
    li.add_argument("--kind")
    li.add_argument("--availability")
    li.add_argument("--tier")
    li.add_argument("--status")
    li.add_argument("--cohort")
    li.add_argument("--study")
    li.add_argument("--entries", help="list a registry instead: datasets, observations, suites, methods, ...")
    d = sub.add_parser("describe", help="one card or registry entry")
    d.add_argument("key")
    r = sub.add_parser("require", help="exit 0 when executable, 3 with the reason otherwise")
    r.add_argument("key")
    s = sub.add_parser("suite", help="the views of a declared suite")
    s.add_argument("key")
    s.add_argument("--pde", default="poisson")
    s.add_argument("--grid", type=int, default=128)
    m = sub.add_parser("masks", help="masks from identities only")
    m.add_argument("--observation", required=True)
    m.add_argument("--pde", required=True)
    m.add_argument("--parents", required=True, help="text file: one parent id per line (or '<record id> <parent id>')")
    m.add_argument("--regimes", help="mixtures: JSON {parent id: regime} of the whole training list")
    m.add_argument("--grid", type=int, default=128)
    m.add_argument("--epoch", type=int, default=0)
    m.add_argument("--rep", type=int, default=None)
    m.add_argument("--out", required=True)
    sc = sub.add_parser("score", help="score a prediction against separately supplied targets")
    sc.add_argument("--prediction", required=True)
    sc.add_argument("--targets", required=True)
    sc.add_argument("--scorer", default="rev8k_strict_v1")
    sc.add_argument("--targets-dtype", default="float64", choices=("float64", "as_given"),
                    help="rev8k_strict_v1: float64 (default; the October arithmetic) or as_given (the targets' own dtype)")
    sc.add_argument("--out", required=True)
    c = sub.add_parser("compare", help="paired comparison of two per-record tables on shared resamples")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--run-a")
    c.add_argument("--run-b")
    c.add_argument("--view")
    c.add_argument("--preset", default=None)
    c.add_argument("--boot", type=int, default=None)
    c.add_argument("--seed", type=int, default=None)
    c.add_argument("--allow-cross-cohort", action="store_true")
    c.add_argument("--out", required=True)
    f = sub.add_parser("freeze", help="write a rule once (sha, utc, code digest)")
    f.add_argument("--kind", required=True)
    f.add_argument("--rule", required=True)
    f.add_argument("--before", required=True)
    f.add_argument("--out", required=True)
    an = sub.add_parser("analyze", help="run an analysis: transfer_dc, deploy, info, sub, overlap, info_ext, info_fix, e1_rpb_ood, "
                                        "e2_dc_transfer, e5_compose, cost, t7_confirm, e4_rpb_paired, static5, forecast5, real5")
    an.add_argument("key")
    an.add_argument("--config", required=True)
    an.add_argument("--out", required=True)
    cm = sub.add_parser("catalog-md", help="write the generated catalogue page")
    cm.add_argument("--out", required=True)
    cli_p2a.add_parsers(sub)                                  # phase 2, part A: plan, plan-task, policy, classical
    cli_p3a.add_parsers(sub)                                  # phase 3, part A: load, load-replay, r05-sample
    cli_p3b.add_parsers(sub)                                  # phase 3, part B: suite-plan, health, mixture
    cli_p3c.add_parsers(sub)                                  # phase 3, part C: confirm, cost
    cli_p3d.add_parsers(sub)                                  # phase 3, part D: x5, oct-old
    for name, help_text in (("forecast", "phase 2, part B: python -m pdeobs.bench.forecast ... (forecasting components)"),
                            ("adapters", "phase 2, part C: python -m pdeobs.bench.adapters ... (pinned upstream adapters, bridge)")):
        dp = sub.add_parser(name, add_help=False, help=help_text)
        dp.add_argument("args", nargs=argparse.REMAINDER)      # forwarded unchanged (handled before parsing, see _delegated)
    a = ap.parse_args(argv)
    for mod in a.plugin:
        importlib.import_module(mod)
    from . import catalog as K
    if a.cmd == "list":
        if a.entries:
            _print([e.to_dict() for e in K.list_entries(a.entries)])
        else:
            _print([{"id": x.id, "name": x.name, "tier": x.tier, "availability": x.availability, "status": x.status, "receipts": list(x.receipts),
                     "receipt_status": x.receipt_status} for x in K.list_cards(a.kind, availability=a.availability, tier=a.tier, cohort=a.cohort,
                                                                                study=a.study, status=a.status)])
        return 0
    if a.cmd == "describe":
        _print(K.describe(a.key).to_dict())
        return 0
    if a.cmd == "require":
        try:
            card = K.require(a.key)
        except K.Unavailable as exc:
            print(str(exc), file=sys.stderr)
            return 3
        _print({"key": a.key, "component": card.id, "status": card.status, "implementation": card.implementation})
        return 0
    if a.cmd == "suite":
        from .suites import suite
        _print(suite(a.key, pde=a.pde, grid=a.grid).to_dict())
        return 0
    if a.cmd == "masks":
        from .observe import masks, observation
        rows = [ln.split() for ln in Path(a.parents).read_text(encoding="utf-8").splitlines() if ln.strip()]
        rids = [x[0] for x in rows]
        parents = [x[-1] for x in rows]
        spec = observation(a.observation) if a.rep is None else observation(a.observation, rep=a.rep)
        regimes = None if not a.regimes else json.loads(Path(a.regimes).read_text(encoding="utf-8"))
        blk = masks(spec, pde=a.pde, parents=parents, record_ids=rids, n=a.grid, epoch=a.epoch, regimes=regimes)
        blk.save(a.out)
        _print({"masks": a.out, **blk.summary()})
        return 0
    if a.cmd == "score":
        from .evaluate import score
        from .inputs import Prediction, Targets
        rep = score(Prediction.load(a.prediction), Targets.load(a.targets), scorer=a.scorer, targets_dtype=a.targets_dtype)
        _write_new(a.out, json.dumps(rep.to_dict(), indent=1, default=str))
        _print({"status": rep.status, "reason": rep.reason, "n": rep.n, "n_nonfinite": rep.n_nonfinite, "score": a.out,
                "summaries": {k: v for k, v in rep.summaries.items() if k != "metrics"}})
        return 0 if rep.valid else 2
    if a.cmd == "compare":
        from .data import regimes_from_ids
        from .stats import paired, resamples
        ta = _read_table(a.a, a.run_a, a.view)
        tb = _read_table(a.b, a.run_b, a.view)
        ids = sorted(set(ta.values()) & set(tb.values()))
        res = resamples(ids, regimes_from_ids(ids), preset_key=a.preset, boot=a.boot, seed=a.seed)
        out = paired(ta, tb, res, allow_cross_cohort=a.allow_cross_cohort, label_a=a.run_a or a.a, label_b=a.run_b or a.b)
        out["preset"] = a.preset
        _write_new(a.out, json.dumps(out, indent=1, default=str))
        _print({k: out.get(k) for k in ("n", "mean_diff", "ci95", "share_b_better", "direction")})
        return 0
    if a.cmd == "freeze":
        from .rules import freeze
        fr = freeze(a.kind, json.loads(Path(a.rule).read_text(encoding="utf-8")), a.out, before=a.before)
        _print({"frozen": fr.path, "sha256": fr.sha256, "file_sha256": fr.file_sha256, "utc": fr.utc})
        return 0
    if a.cmd == "analyze":
        from .analyses import analyze
        rep = analyze(a.key, json.loads(Path(a.config).read_text(encoding="utf-8")), out=a.out)
        _print({"analysis": a.key, "report": str(Path(a.out) / "report.json"), "keys": sorted(rep)})
        return 0
    if a.cmd == "catalog-md":
        _write_new(a.out, K.catalog_markdown())
        _print({"written": a.out, **K.counts()})
        return 0
    if a.cmd in cli_p2a.COMMANDS:
        return cli_p2a.dispatch(a)
    if a.cmd in cli_p3a.COMMANDS:
        return cli_p3a.dispatch(a)
    if a.cmd in cli_p3b.COMMANDS:
        return cli_p3b.dispatch(a)
    if a.cmd in cli_p3c.COMMANDS:
        return cli_p3c.dispatch(a)
    if a.cmd in cli_p3d.COMMANDS:
        return cli_p3d.dispatch(a)
    if a.cmd in DELEGATES:                                     # reached only through an unusual argument order
        return int(importlib.import_module(DELEGATES[a.cmd]).main(list(a.args)) or 0)
    return 1


if __name__ == "__main__":
    sys.exit(main())
