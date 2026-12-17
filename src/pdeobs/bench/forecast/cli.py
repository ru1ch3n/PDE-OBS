"""Command line of :mod:`pdeobs.bench.forecast` (the same implementation as the Python API). ``python -m pdeobs.bench forecast
...`` forwards here once the shared CLI is merged; until then ``python -m pdeobs.bench.forecast ...``.

    describe                                             components, method cards, grid kinds, the CNO1d gate record
    gate [--choice choice.json]                          the E-0010 record or a stored choice: exit 3 when unqualified
    ks-qualify --out DIR                                 frame-spacing rule + refinement checks (writes ks_qualification.json)
    ks-generate --out DIR                                pf5_ks_v1.npz + receipt from the qualification in DIR
    ks-masks --ks-root K --layout KU64 [--part test] [--epoch E] --out masks.npz   (layout mix:ks_MXR3: training epoch E)
    discover  DATA --out NEW [--cohort pf5|rev_pdefind_v1] [--processes N]
    policy    DATA --disc-dir D --out NEW
    encoder   DATA --disc-dir D --phase dev|devtrain|devscore|final --out DIR [--policy policy.json] [--epochs 300] [--seeds ...]
    evaluate  DATA --disc-dir D --family-dir F --out NEW [--views R50,H,CL] [--cohort pf5|rev_pdefind_v1]
    baselines DATA --out NEW [--views ...]
    integral  DATA --disc-dir D --out NEW
    neural1d  --ks-root K --method fno1d|deeponet1d|cno1d --phase dev|final [--seed S] --out DIR
    ks-control --ks-root K --seed S --out DIR
    compose-ks --ks-root K --encoder-dir E --control-dir C --pf5-fno-dir F --out NEW [--seeds 1101,1102,1103] [--with-cov]
    compose2d DATA --encoder-dir E --x5c-runs X --pf5-runs P --out NEW [--seeds ...] [--with-cov]   (replay gates first)
    receipt NAME --config cfg.json [--out NEW]            a pdeobs.bench.forecast.receipts check; exit 2 when it fails
DATA is ``--family <heat|burgers|reaction_diffusion|navier_stokes> --paper-data <root> [--repo <tree>]`` or
``--family kuramoto_sivashinsky --ks-root <dir with pf5_ks_v1.npz>``. Common options: --device (cpu), --threads.
Outputs go to NEW directories and are written once.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence


def _print(obj) -> None:
    print(json.dumps(obj, indent=1, default=str))


def _data(a):
    from . import data as DA
    if a.family == "kuramoto_sivashinsky":
        if not a.ks_root:
            raise SystemExit("--ks-root is required for kuramoto_sivashinsky")
        return DA.load_ks(a.ks_root)
    if not a.paper_data:
        raise SystemExit("--paper-data is required for the 2-D families")
    return DA.load2d(a.family, a.paper_data, a.repo)


def _seeds(text) -> tuple:
    from .common import FORMAL_SEEDS
    seeds = tuple(int(x) for x in str(text).split(",") if x.strip())
    if not seeds or any(s not in FORMAL_SEEDS for s in seeds):
        raise SystemExit("seeds must be a non-empty subset of %s" % (FORMAL_SEEDS,))
    return seeds


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pdeobs.bench.forecast", description="PDE-OBS forecasting components (docs/bench_p2b.md)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def data_args(p, disc=False, fam_dir=False):
        p.add_argument("--family", required=True, choices=("heat", "burgers", "reaction_diffusion", "navier_stokes", "kuramoto_sivashinsky"))
        p.add_argument("--paper-data")
        p.add_argument("--ks-root")
        p.add_argument("--repo")
        p.add_argument("--device", default="cpu")
        p.add_argument("--threads", type=int, default=None)
        p.add_argument("--out", required=True)
        if disc:
            p.add_argument("--disc-dir", required=True)
        if fam_dir:
            p.add_argument("--family-dir", required=True)

    sub.add_parser("describe")
    g = sub.add_parser("gate")
    g.add_argument("--choice")
    for name in ("ks-qualify", "ks-generate"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--device", default="cpu")
    km = sub.add_parser("ks-masks")
    km.add_argument("--ks-root", required=True)
    km.add_argument("--layout", required=True)
    km.add_argument("--part", default="test")
    km.add_argument("--epoch", type=int, default=0)
    km.add_argument("--out", required=True)
    p = sub.add_parser("discover")
    data_args(p)
    p.add_argument("--cohort", default="pf5", choices=("pf5", "rev_pdefind_v1"))
    p.add_argument("--processes", type=int, default=1)
    p = sub.add_parser("policy")
    data_args(p, disc=True)
    p = sub.add_parser("encoder")
    data_args(p, disc=True)
    p.add_argument("--phase", required=True, choices=("dev", "devtrain", "devscore", "final"))
    p.add_argument("--policy")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--seeds", default="1101,1102,1103")
    p = sub.add_parser("evaluate")
    data_args(p, disc=True, fam_dir=True)
    p.add_argument("--views")
    p.add_argument("--cohort", default="pf5", choices=("pf5", "rev_pdefind_v1"))
    p = sub.add_parser("baselines")
    data_args(p)
    p.add_argument("--views")
    p = sub.add_parser("integral")
    data_args(p, disc=True)
    n1 = sub.add_parser("neural1d")
    n1.add_argument("--ks-root", required=True)
    n1.add_argument("--method", required=True, choices=("fno1d", "deeponet1d", "cno1d"))
    n1.add_argument("--phase", required=True, choices=("dev", "final"))
    n1.add_argument("--seed", type=int, default=1101)
    n1.add_argument("--device", default="cpu")
    n1.add_argument("--threads", type=int, default=None)
    n1.add_argument("--out", required=True)
    kc = sub.add_parser("ks-control")
    kc.add_argument("--ks-root", required=True)
    kc.add_argument("--seed", type=int, required=True)
    kc.add_argument("--device", default="cpu")
    kc.add_argument("--threads", type=int, default=None)
    kc.add_argument("--out", required=True)
    ck = sub.add_parser("compose-ks")
    ck.add_argument("--ks-root", required=True)
    ck.add_argument("--encoder-dir", required=True)
    ck.add_argument("--control-dir", required=True)
    ck.add_argument("--pf5-fno-dir", required=True)
    ck.add_argument("--seeds", default="1101,1102,1103")
    ck.add_argument("--with-cov", action="store_true")
    ck.add_argument("--device", default="cpu")
    ck.add_argument("--threads", type=int, default=None)
    ck.add_argument("--out", required=True)
    c2 = sub.add_parser("compose2d")
    data_args(c2)
    c2.add_argument("--encoder-dir", required=True)
    c2.add_argument("--x5c-runs", required=True)
    c2.add_argument("--pf5-runs", required=True)
    c2.add_argument("--seeds", default="1101,1102,1103")
    c2.add_argument("--with-cov", action="store_true")
    rc = sub.add_parser("receipt")
    rc.add_argument("name")
    rc.add_argument("--config", required=True, help="JSON: keyword arguments of the receipt function (paths as strings)")
    rc.add_argument("--out", help="the receipt record (written once)")
    a = ap.parse_args(argv)

    from . import neural1d as N1
    if a.cmd == "describe":
        from . import COMPONENTS, FORECAST_VERSION
        from .grids import GRID_KINDS
        from .predictors import METHODS
        _print({"version": FORECAST_VERSION, "components": COMPONENTS, "grid_kinds": [k.to_dict() for _, k in GRID_KINDS.items()],
                "methods": {k: {kk: (list(v) if isinstance(v, tuple) else v) for kk, v in c.items()} for k, c in METHODS.items()},
                "cno1d_gate": N1.CNO1D_GATE_E0010})
        return 0
    if a.cmd == "gate":
        if a.choice:
            from .common import read_json
            ch = read_json(a.choice)
            q = ch.get("qualification") or {}
            rep = N1.gate_report(q, method="cno1d")
            rep["stored_qualified"] = ch.get("qualified")
        else:
            rep = dict(N1.gate_report(N1.CNO1D_GATE_E0010["qualification"], method="cno1d"), record=N1.CNO1D_GATE_E0010)
        _print(rep)
        return 0 if rep["qualified"] else 3
    if a.cmd == "ks-qualify":
        from . import ks1d as KS
        r = KS.qualify(Path(a.out), a.device)
        _print({"frame_dt": r["frame_dt"], "error_floor": r["error_floor_task_frames"], "persistence": r["persistence_validation"]})
        return 0
    if a.cmd == "ks-generate":
        from . import ks1d as KS
        _print(KS.generate(Path(a.out), a.device))
        return 0
    if a.cmd == "ks-masks":
        import numpy as np
        from . import ks1d as KS
        recs = KS.dataset(a.ks_root, a.part)
        blk = KS.mask_block(a.layout, recs.parent_ids, epoch=a.epoch)
        out = Path(a.out)
        if out.exists():
            raise SystemExit("refusing to overwrite %s" % out)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, masks=blk.masks, record_id=np.asarray(blk.record_ids, dtype=str), digests=np.asarray(blk.digests, dtype=str),
                            schema=np.asarray(json.dumps({"schema_version": "pdeobs-bench-masks/1", **blk.summary()}, default=str)))
        _print({"masks": str(out), **blk.summary()})
        return 0
    try:
        if a.cmd == "discover":
            from . import pdefind as PF
            _print(PF.step_discover(_data(a), Path(a.out), a.device, cohort=a.cohort, processes=a.processes, threads=a.threads))
        elif a.cmd == "policy":
            from . import pdefind as PF
            _print(PF.step_policy(_data(a), a.disc_dir, Path(a.out), a.device, threads=a.threads))
        elif a.cmd == "encoder":
            from . import encoders as E
            _print(E.step_encoder(_data(a), a.disc_dir, Path(a.out), a.phase, a.device, a.epochs, policy_path=a.policy, seeds=_seeds(a.seeds),
                                  threads=a.threads))
        elif a.cmd == "evaluate":
            from . import evaluate as EV
            views = a.views.split(",") if a.views else None
            if a.cohort == "rev_pdefind_v1":
                _print(EV.step_evaluate_rev(_data(a), a.disc_dir, Path(a.out), a.device, views=views, threads=a.threads))
            else:
                _print(EV.step_evaluate(_data(a), a.disc_dir, a.family_dir, Path(a.out), a.device, views=views, threads=a.threads))
        elif a.cmd == "baselines":
            from . import baselines as BL
            _print(BL.step_baselines(_data(a), Path(a.out), a.device, views=a.views.split(",") if a.views else None))
        elif a.cmd == "integral":
            from . import pdefind as PF
            _print(PF.step_integral(_data(a), a.disc_dir, Path(a.out), a.device, threads=a.threads))
        elif a.cmd == "neural1d":
            from . import data as DA
            d = DA.load_ks(a.ks_root)
            if a.phase == "dev":
                _print(N1.step_dev(d, Path(a.out), a.method, a.device, threads=a.threads))
            else:
                _print(N1.step_final(d, Path(a.out), a.method, a.seed, a.device, threads=a.threads))
        elif a.cmd == "ks-control":
            from . import control as CT
            from . import data as DA
            _print(CT.step_ks_control(DA.load_ks(a.ks_root), Path(a.out), a.seed, a.device, threads=a.threads))
        elif a.cmd == "compose-ks":
            from . import control as CT
            from . import data as DA
            _print(CT.step_compose_ks(DA.load_ks(a.ks_root), a.encoder_dir, a.control_dir, a.pf5_fno_dir, Path(a.out), _seeds(a.seeds), a.device,
                                      with_cov=a.with_cov, threads=a.threads))
        elif a.cmd == "compose2d":
            from . import control as CT
            res = CT.step_compose2d(_data(a), a.paper_data, a.encoder_dir, a.x5c_runs, a.pf5_runs, Path(a.out), _seeds(a.seeds), a.device,
                                    with_cov=a.with_cov, threads=a.threads)
            _print(res)
            return 1 if res["failures"] else 0
        elif a.cmd == "receipt":
            from . import receipts as RC
            from .common import clean, read_json, write_json_once
            fn = getattr(RC, a.name, None)
            if fn is None or a.name.startswith("_") or a.name not in RC.__all__:
                raise SystemExit("unknown receipt %r; receipts: %s" % (a.name, ", ".join(RC.__all__)))
            cfg = dict(read_json(a.config))
            if "d" in cfg:
                spec = cfg.pop("d")
                from . import data as DA
                cfg["d"] = DA.load_ks(spec["ks_root"]) if spec.get("family") == "kuramoto_sivashinsky" else DA.load2d(spec["family"], spec["paper_data"],
                                                                                                                    spec.get("repo"))
            rec = clean(fn(**cfg))
            if a.out:
                write_json_once(a.out, rec)
            _print(rec)
            return 0 if rec.get("pass") in (True, None) else 2
    except N1.GateFailed as exc:
        print(str(exc), file=sys.stderr)
        _print(exc.record)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
