"""Example B - RealPDEBench Cylinder PIV through the measurement interface: load -> observations -> predict -> score.

ONE demonstration invocation on ONE physical experimental run (100 frames) of one test population, with one stored
network checkpoint and the covariance reference of the completed REV-REAL evaluation. It is not the full multi-run
evaluation; that is replayed by ``reproduce/measurements/realpdebench_replay.py``.

The source data (CC BY-NC 4.0) are not distributed with PDE-OBS: point --store at the prepared store of the REV-REAL study
(<root>/assets/real_piv_v1) on your own storage, and --results at its results directory (<root>/results/rev_real_v1) for the
checkpoints, the validation-selected ridge and, with --compare, the stored per-record scores.

    python examples/measurements/realpdebench_piv.py --store <real_piv_v1> --results <rev_real_v1> --run 3093 --part test_in \
        --view U256 --network voronoi__MXR2__s1101 --out <new directory> --compare
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from pdeobs import measurements as M
from pdeobs.measurements import realpdebench as R


def stored_rows(path: Path, method: str | None, part: str, view: str, keys: set[str]) -> dict[str, dict]:
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["part"] == part and row["view"] == view and row["key"] in keys and (method is None or row["method"] == method):
                out[row["key"]] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--run", default="3093")
    ap.add_argument("--part", default="test_in", choices=R.PARTS)
    ap.add_argument("--view", default="U256")
    ap.add_argument("--network", default="voronoi__MXR2__s1101")
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", action="store_true", help="compare per-record scores with the stored REV-REAL files")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    results = Path(a.results)
    support, info = R.load_support(a.store)
    frames = R.load_prepared(a.store, a.part)
    index = [i for i, r in enumerate(frames["run"]) if str(r) == a.run]
    if not index:
        raise SystemExit(f"run {a.run} is not in part {a.part}")
    inputs, reference = R.to_measurements(frames, a.part, a.view, support, info, index=index, store=str(a.store))
    print(json.dumps({"step": "inputs", "physical_runs": inputs.records.summary()["runs"], "records": inputs.n_records,
                      "locations_per_record": int(inputs.locations_per_record[0]), "scalar_readings_per_record": int(inputs.readings_per_record[0]),
                      "domain_cells": int(inputs.domain.sum()), "validity": inputs.validity.status}))

    run_dir = results / "runs" / a.network
    net = R.predictor_from_checkpoint(run_dir / "last.pt", support)
    free = M.run(net, inputs)                                           # target-free: no reference, no score
    print(json.dumps({"step": "target-free prediction", "network": a.network, "score": free["score"],
                      "finite": bool(np.isfinite(free["prediction"].values).all()), "reference_used": free["prediction"].provenance["reference_used"]}))

    scale = list(net.normaliser.std)
    rep = M.score(free["prediction"], reference, channel_scale=scale)
    summary = json.loads((results / "classical" / "summary.json").read_text())
    reg = summary["select|" + a.view]["cov"]["reg"]
    cov = R.covariance_predictor(a.store, support, reg)
    cov_pred = M.predict(cov, inputs)
    cov_rep = M.score(cov_pred, reference, channel_scale=scale)
    print(json.dumps({"step": "scores (this run only)", "network_hidden": rep["aggregate"]["hidden"]["mean_of_group_means"],
                      "covariance_hidden": cov_rep["aggregate"]["hidden"]["mean_of_group_means"], "covariance_reg": reg,
                      "records": rep["population"]["records"], "runs": rep["population"]["groups"]}))

    # reference isolation: same inputs, a different reference -> identical prediction, different score
    shuffled = M.EvaluationReference(values=reference.values[::-1].copy(), channels=reference.channels, grid=reference.grid,
                                     records=reference.records, scoring_support=reference.scoring_support,
                                     support_provenance=reference.support_provenance, validity=reference.validity,
                                     reference_type="frames of the same run in reverse order (isolation check only)")
    again = M.predict(net, inputs)
    rep2 = M.score(again, shuffled, channel_scale=scale)
    print(json.dumps({"step": "reference isolation", "prediction_identical": bool(np.array_equal(again.values, free["prediction"].values)),
                      "hidden_with_other_reference": rep2["aggregate"]["hidden"]["mean_of_group_means"]}))

    if a.compare:
        comp = json.loads((run_dir / "completion.json").read_text())
        stored = run_dir / ("per_record.csv.gz" if comp.get("device") == "cpu" else "reeval_cpu/per_record.csv.gz")
        keys = set(inputs.records.record_id)
        rows = stored_rows(stored, None, a.part, a.view, keys)
        crow = stored_rows(results / "classical" / "per_record.csv.gz", "covariance", a.part, a.view, keys)
        new = dict(zip(rep["per_record"]["record_id"], rep["per_record"]["hidden"]))
        newc = dict(zip(cov_rep["per_record"]["record_id"], cov_rep["per_record"]["hidden"]))
        dn = [abs(new[k] - float(rows[k]["rel_hidden"])) for k in keys]
        dc = [abs(newc[k] - float(crow[k]["rel_hidden"])) for k in keys]
        print(json.dumps({"step": "comparison with the stored REV-REAL per-record scores (this run, this view)", "stored_network_file": str(stored),
                          "records": len(keys), "network_max_abs_diff": max(dn), "covariance_max_abs_diff": max(dc)}))
    inputs.save(out / "inputs.npz")
    reference.save(out / "reference.npz")
    free["prediction"].save(out / "prediction_network.npz")
    cov_pred.save(out / "prediction_covariance.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
