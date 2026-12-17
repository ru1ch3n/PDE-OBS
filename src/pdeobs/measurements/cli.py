"""Command line for the measurement interface (same implementation as the Python API).

    python -m pdeobs.measurements describe <package.npz>
    python -m pdeobs.measurements predict --inputs inputs.npz (--checkpoint ck.pt --architecture NAME [--geometry g.npy] [--domain d.npy]
                                          | --covariance cov.npz) --out prediction.npz [--plugin MODULE]
    python -m pdeobs.measurements score --prediction prediction.npz --reference reference.npz --out score.json
                                        [--group-by run_id] [--channel-scale 0.06,0.07] [--bootstrap 2000]

``predict`` never reads a reference. ``--plugin`` imports a module that registers architectures (for example
``pdeobs.measurements.realpdebench``); the core command has no dataset-specific branches.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np


def _summary(path: str) -> dict:
    from . import contract as K
    with np.load(path, allow_pickle=False) as d:
        role = json.loads(str(d["schema"])).get("role") if "schema" in d.files else None
    if role == K.ROLE_INPUTS:
        return K.MeasurementInputs.load(path).summary()
    if role == K.ROLE_REFERENCE:
        return K.EvaluationReference.load(path).summary()
    if role == K.ROLE_PREDICTION:
        return K.MeasurementPrediction.load(path).summary()
    raise SystemExit(f"{path}: not a measurement package (role {role!r})")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pdeobs.measurements", description="PDE-OBS measurement interface (see docs/measurements.md)")
    ap.add_argument("--plugin", action="append", default=[], help="module to import first (registers dataset adapters / architectures)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("describe", help="summarise an inputs, reference or prediction package")
    d.add_argument("path")
    p = sub.add_parser("predict", help="target-free prediction from an inputs package")
    p.add_argument("--inputs", required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--architecture")
    p.add_argument("--geometry", help=".npy (H, W) geometry channel, as the architecture declares")
    p.add_argument("--domain", help=".npy (H, W) bool region the model was built for")
    p.add_argument("--covariance", help=".npz written by CovarianceFieldPredictor.save")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out", required=True)
    s = sub.add_parser("score", help="score a prediction against a separately supplied reference")
    s.add_argument("--prediction", required=True)
    s.add_argument("--reference", required=True)
    s.add_argument("--group-by", default="run_id")
    s.add_argument("--channel-scale", default=None, help="comma-separated fixed per-channel scales for NRMSE")
    s.add_argument("--bootstrap", type=int, default=0, help="run-bootstrap replicates (0 = none)")
    s.add_argument("--validity", default="restrict", choices=("restrict", "ignore"))
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    for mod in a.plugin:
        importlib.import_module(mod)
    from . import contract as K
    from . import predict, score
    from .predictors import CovarianceFieldPredictor, load_torch_predictor
    if a.cmd == "describe":
        print(json.dumps(_summary(a.path), indent=1, default=str))
        return 0
    if a.cmd == "predict":
        inputs = K.MeasurementInputs.load(a.inputs)
        if a.covariance:
            predictor = CovarianceFieldPredictor.load(a.covariance)
        elif a.checkpoint and a.architecture:
            geometry = None if a.geometry is None else np.load(a.geometry)
            domain = None if a.domain is None else np.load(a.domain).astype(bool)
            predictor = load_torch_predictor(a.architecture, a.checkpoint, geometry=geometry, domain=domain, grid_shape=inputs.grid.shape,
                                             device=a.device, batch_size=a.batch_size)
        else:
            raise SystemExit("predict needs --covariance, or --checkpoint with --architecture")
        prediction = predict(predictor, inputs)
        prediction.save(a.out)
        print(json.dumps({"prediction": a.out, "summary": prediction.summary()}, default=str))
        return 0
    prediction = K.MeasurementPrediction.load(a.prediction)
    reference = K.EvaluationReference.load(a.reference)
    scale = None if a.channel_scale is None else [float(x) for x in a.channel_scale.split(",")]
    report = score(prediction, reference, group_by=a.group_by or None, channel_scale=scale, validity=a.validity, bootstrap=a.bootstrap)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    agg = report.get("aggregate", {})
    print(json.dumps({"status": report["status"], "errors": report.get("errors"), "score": str(out),
                      "means": {m: {"mean_of_group_means": v.get("mean_of_group_means"), "record_mean": v.get("record_mean"),
                                    "failed_records": v.get("failed_records")} for m, v in agg.items()}}, default=str))
    return 0 if report["status"] == "valid" else 2


if __name__ == "__main__":
    sys.exit(main())
