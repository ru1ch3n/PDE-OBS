"""Command line of the adapters (same functions as the Python API).

    python -m pdeobs.bench.adapters pins
    python -m pdeobs.bench.adapters record-lock --key cno_classic --checkout <clone that trained the checkpoints> --out <new lock.json>
    python -m pdeobs.bench.adapters verify --key senseiver --checkout <your clone> --lock <lock.json>
    python -m pdeobs.bench.adapters toolchain [--record <root>/config/cno_toolchain.json] [--extensions-dir /tmp/x]
    python -m pdeobs.bench.adapters forward-check --method cno_classic --run V4C__poisson__ell009__cno_classic__U256__s1101 \
        --checkpoint <ckpt> --checkout <clone> --lock <lock.json> --data-root <V2 store> [--run-root <October root>/runs] \
        [--per-record <export>.csv.gz] [--device cuda] [--toolchain <record>] [--extra-site <dir>] [--trust-checkpoint] \
        [--views U256 C256] [--max-records 64] --out <new report.json>
    python -m pdeobs.bench.adapters bridge --bundle reb            # code hashes of a configured campaign bundle

Exit codes: 0 success; 2 a check failed (forward check outside T2-OCT); 3 not available here (missing checkout, lock,
toolchain or bundle; the message says what is needed).
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence


def _print(obj) -> None:
    print(json.dumps(obj, indent=1, default=str))


def main(argv: Sequence[str] | None = None) -> int:
    from ..catalog import Unavailable
    ap = argparse.ArgumentParser(prog="python -m pdeobs.bench.adapters", description="pinned upstream adapters and the campaign bridge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pins", help="the upstream pins (commits, pinned paths, licences)")
    rl = sub.add_parser("record-lock", help="record the file digests of a clean checkout at the pinned commit (write-once)")
    rl.add_argument("--key", required=True, choices=("cno_classic", "senseiver"))
    rl.add_argument("--checkout", required=True)
    rl.add_argument("--out", required=True)
    rl.add_argument("--role", default="campaign clone that trained the checkpoints")
    ve = sub.add_parser("verify", help="attest a checkout against the pin and a lock")
    ve.add_argument("--key", required=True, choices=("cno_classic", "senseiver"))
    ve.add_argument("--checkout", required=True)
    ve.add_argument("--lock", default=None)
    tc = sub.add_parser("toolchain", help="the cno_classic toolchain gate (no build)")
    tc.add_argument("--record", default=None)
    tc.add_argument("--extensions-dir", default=None)
    tc.add_argument("--cpu-ok", action="store_true", help="do not require a CUDA device (report only)")
    fc = sub.add_parser("forward-check", help="replay v2eval7 of a stored run through the adapter and compare per record")
    fc.add_argument("--method", required=True, choices=("cno_classic", "senseiver_v2"))
    fc.add_argument("--run", required=True)
    fc.add_argument("--checkpoint", required=True)
    fc.add_argument("--checkout", required=True)
    fc.add_argument("--lock", default=None)
    fc.add_argument("--data-root", required=True)
    fc.add_argument("--run-root", default=None)
    fc.add_argument("--per-record", default=None)
    fc.add_argument("--device", default="cuda")
    fc.add_argument("--toolchain", default=None)
    fc.add_argument("--extra-site", default=None)
    fc.add_argument("--trust-checkpoint", action="store_true")
    fc.add_argument("--expected-sha256", default=None)
    fc.add_argument("--views", nargs="*", default=None)
    fc.add_argument("--max-records", type=int, default=None)
    fc.add_argument("--batch", type=int, default=32)
    fc.add_argument("--out", required=True)
    br = sub.add_parser("bridge", help="describe a configured campaign bundle (paths and code hashes)")
    br.add_argument("--bundle", required=True, choices=("oct", "reb", "pf5", "rex"))
    a = ap.parse_args(argv)
    try:
        if a.cmd == "pins":
            from .upstream import PINS
            _print({k: p.to_dict() for k, p in PINS.items()})
            return 0
        if a.cmd == "record-lock":
            from .upstream import record_lock
            lock = record_lock(a.checkout, a.key, a.out, role=a.role)
            _print({"written": a.out, "key": lock["key"], "commit": lock["commit"], "n_files": lock["n_files"], "tree_sha256": lock["tree_sha256"]})
            return 0
        if a.cmd == "verify":
            from .upstream import verify_checkout
            _print(verify_checkout(a.checkout, a.key, lock=a.lock))
            return 0
        if a.cmd == "toolchain":
            import os
            from . import cno
            applied = cno.apply_toolchain(a.record)
            if a.extensions_dir:
                os.environ["TORCH_EXTENSIONS_DIR"] = a.extensions_dir
            os.environ.setdefault("TORCH_EXTENSIONS_DIR", cno.extensions_dir())
            rep = cno.toolchain_report()
            out = {"applied": applied, "report": rep}
            try:
                cno.require_toolchain(rep, need_cuda=not a.cpu_ok)
                out["gate"] = "pass"
            except cno.ToolchainError as exc:
                out["gate"] = str(exc)
                _print(out)
                return 3
            _print(out)
            return 0
        if a.cmd == "forward-check":
            from pathlib import Path
            from ..rules import write_once_json
            from . import external as X
            if a.method == "cno_classic":
                from . import cno as M
                pred = M.load(a.checkpoint, checkout=a.checkout, lock=a.lock, run_id=a.run, device=a.device, toolchain=a.toolchain,
                              trust_checkpoint=a.trust_checkpoint, expected_sha256=a.expected_sha256, batch=a.batch, extra_site=a.extra_site)
            else:
                from . import senseiver as M
                pred = M.load(a.checkpoint, checkout=a.checkout, lock=a.lock, run_id=a.run, device=a.device, trust_checkpoint=a.trust_checkpoint,
                              expected_sha256=a.expected_sha256, batch=a.batch, extra_site=a.extra_site)
            rep = X.forward_check(pred, a.run, data_root=a.data_root, run_root=a.run_root, per_record=a.per_record, views=a.views,
                                  max_records=a.max_records)
            rep["predictor"] = pred.describe()
            write_once_json(Path(a.out), rep)
            _print({"out": a.out, **rep["summary"]})
            return 0 if rep["summary"]["all_T2_OCT"] else 2
        if a.cmd == "bridge":
            from . import campaign as CB
            b = CB.from_env(a.bundle)
            h = b.hashes()
            _print({"bundle": b.to_dict(), "packages": {k: {"tree_sha256": v["tree_sha256"], "n_files": v["n_files"]} for k, v in h["packages"].items()},
                    "stack": {k: v for k, v in (h["stack"] or {}).items() if k != "files"} if h["stack"] else None})
            return 0
    except Unavailable as exc:
        print(str(exc), file=sys.stderr)
        return 3
    return 1


if __name__ == "__main__":
    sys.exit(main())
