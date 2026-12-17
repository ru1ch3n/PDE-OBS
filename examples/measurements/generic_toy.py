"""Example A - generic measurement input on SYNTHETIC fields (a software example, not a real-data experiment).

What it shows, with no dataset-specific code:
  1. a user supplies sensor readings as physical coordinates + values for two named channels;
  2. the coordinates are mapped onto the declared grid with the explicit adapter (cells_from_coordinates);
  3. a covariance reconstruction is fitted on synthetic TRAINING fields (ridge chosen on synthetic validation fields);
  4. target-free prediction (no reference exists at that point; no score is produced);
  5. optional scoring with a separately supplied reference, grouped by "run";
  6. reference isolation: a different reference changes the score but not the prediction;
  7. the command line gives the same numbers (python -m pdeobs.measurements predict / score).

    python examples/measurements/generic_toy.py --out <new directory>
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from pdeobs import measurements as M

H, W = 24, 40
GRID = M.GridSpec(shape=(H, W), spacing=(0.5, 0.25), origin=(0.0, 0.0), units="cm")
CHANNELS = [M.Channel("a", "arb.", "synthetic channel"), M.Channel("b", "arb.", "synthetic channel")]


def synthetic_fields(n: int, rng: np.random.Generator) -> np.ndarray:
    """Smooth two-channel fields from 48 Fourier modes per channel with decaying random amplitudes (a toy, not a physical
    model). The family has 96 degrees of freedom, more than the 80 scalar readings of 40 two-channel sensors, so the
    reconstruction cannot be exact and the score is a genuine (synthetic) reconstruction error."""
    y, x = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")
    modes = [np.sin(np.pi * (i + 1) * x) * np.cos(np.pi * j * y) for i in range(8) for j in range(6)]
    a = rng.normal(size=(n, len(modes))) / (1 + np.arange(len(modes)))
    b = rng.normal(size=(n, len(modes))) / (1 + np.arange(len(modes)))
    ch0 = np.tensordot(a, modes, axes=1)
    ch1 = np.tensordot(b, modes, axes=1) + 0.5 * ch0
    return np.stack([ch0, ch1], axis=-1).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="new directory for the example's files")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(20261109)
    domain = np.ones((H, W), dtype=bool)
    domain[10:14, 8:12] = False          # a declared obstacle: no sensor and no prediction there
    train, val, test = synthetic_fields(400, rng), synthetic_fields(60, rng), synthetic_fields(10, rng)

    # 1-2. sensors given as physical coordinates (y, x) in cm, mapped onto the grid
    ys, xs = GRID.cell_centres()
    cand = np.flatnonzero(domain.ravel())
    pick = np.sort(rng.choice(cand, size=40, replace=False))
    points = np.stack([ys[pick // W], xs[pick % W]], axis=1)
    cells = M.cells_from_coordinates(points, GRID)
    assert np.array_equal(cells, pick)

    # 3. fit on synthetic training fields; ridge chosen on synthetic validation fields
    predictor = M.fit_covariance(train, channels=CHANNELS, domain=domain, reg=1e-6, rank=64, provenance={"fitted_on": "synthetic training fields"})
    vval = predictor.vectorise(val)
    mvec = np.zeros(predictor.idx.size * 2, dtype=bool)
    mvec[np.concatenate([predictor.pos[cells], predictor.pos[cells] + predictor.idx.size])] = True
    sel = predictor.rec.select_reg(((vval[k], mvec) for k in range(len(vval))), [1e-8, 1e-6, 1e-4, 1e-2])
    predictor.reg = sel["reg"]

    # 4. prediction inputs: the readings only (two "runs" of five "frames")
    avail = M.availability([cells] * len(test), (H, W))
    records = M.RecordTable(record_id=[f"toy/{k // 5}/{k % 5}" for k in range(len(test))], run_id=[f"toy-run-{k // 5}" for k in range(len(test))],
                            frame_id=[k % 5 for k in range(len(test))], split=["test"] * len(test))
    inputs = M.MeasurementInputs(values=np.where(avail[..., None], test, np.nan), available=avail, channels=CHANNELS, grid=GRID, records=records,
                                 domain=domain, provenance={"case_id": "synthetic-toy", "measurement_type": "synthetic"},
                                 observation={"layout": "user sensors", "locations_per_record": 40})
    result = M.run(predictor, inputs)                       # no reference: no score
    pred = result["prediction"]
    print(json.dumps({"step": "target-free prediction", "score": result["score"], "note": result["note"],
                      "locations": int(inputs.locations_per_record[0]), "scalar_readings": int(inputs.readings_per_record[0]),
                      "reference_used": pred.provenance["reference_used"], "defined_cells": int(pred.defined.sum())}))

    # 5. scoring with a separately supplied reference
    reference = M.EvaluationReference(values=test, channels=CHANNELS, grid=GRID, records=records, scoring_support=domain,
                                      support_provenance={"construction": "the declared domain (fixed before any test field existed)"},
                                      reference_type="synthetic complete fields")
    report = M.score(pred, reference, group_by="run_id")
    print(json.dumps({"step": "score", "status": report["status"], "hidden_mean_of_runs": report["aggregate"]["hidden"]["mean_of_group_means"],
                      "support_mean_of_runs": report["aggregate"]["support"]["mean_of_group_means"], "runs": report["population"]["groups"],
                      "validity": report["reference"]["validity"]["status"]}))

    # 6. reference isolation
    other = M.EvaluationReference(values=test + rng.normal(scale=0.5, size=test.shape).astype(np.float32), channels=CHANNELS, grid=GRID,
                                  records=records, scoring_support=domain, reference_type="perturbed synthetic fields")
    again = M.predict(predictor, inputs)
    report2 = M.score(again, other, group_by="run_id")
    print(json.dumps({"step": "reference isolation", "prediction_identical": bool(np.array_equal(pred.values, again.values, equal_nan=True)),
                      "hidden_mean_with_other_reference": report2["aggregate"]["hidden"]["mean_of_group_means"]}))

    # 7. the command line on the same packages
    inputs.save(out / "inputs.npz")
    reference.save(out / "reference.npz")
    predictor.save(str(out / "covariance.npz"))
    exe = [sys.executable, "-m", "pdeobs.measurements"]
    subprocess.run(exe + ["predict", "--inputs", str(out / "inputs.npz"), "--covariance", str(out / "covariance.npz"), "--out", str(out / "prediction.npz")],
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run(exe + ["score", "--prediction", str(out / "prediction.npz"), "--reference", str(out / "reference.npz"), "--out", str(out / "score.json")],
                   check=True, stdout=subprocess.DEVNULL)
    cli = json.loads((out / "score.json").read_text())
    print(json.dumps({"step": "command line", "hidden_mean_of_runs": cli["aggregate"]["hidden"]["mean_of_group_means"],
                      "same_as_api": abs(cli["aggregate"]["hidden"]["mean_of_group_means"] - report["aggregate"]["hidden"]["mean_of_group_means"]) < 1e-12}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
