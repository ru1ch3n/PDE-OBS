"""Scoring of a :class:`MeasurementPrediction` against a separately supplied :class:`EvaluationReference`.

Metric (per record, all channels jointly, physical units, float64):

    rel_l2(region) = sqrt( sum_c sum_{x in region} (p_c(x) - r_c(x))^2 ) / max( sqrt( sum_c sum_{x in region} r_c(x)^2 ), 1e-12 )

Regions:
    hidden   declared scoring support minus the locations available to the predictor (the primary score: values the
             predictor did not receive)
    support  the declared scoring support
    all      every grid cell; only scored when the prediction is defined everywhere and the reference is finite everywhere
Optional per-channel NRMSE on the hidden region: sqrt(mean_{hidden} (p_c - r_c)^2) / scale_c with a FIXED scale per channel
(for example the training standard deviation stored with the model); never a statistic of the test references.

Aggregation (the rule of the REV-REAL study): mean over the records of each group (``group_by``, by default the
physical run), then the unweighted mean over groups; record-level means are reported as well. A record whose prediction is
non-finite on a scored region is a failure: it is counted and shown as NaN, never dropped silently or replaced. When the
reference carries a source validity mask, ``validity='restrict'`` scores only the cells marked valid and says so; with
validity ``unknown`` nothing is restricted and the status is reported.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .contract import EvaluationReference, MeasurementContractError, MeasurementPrediction, SCHEMA_VERSION

REGIONS = ("hidden", "support", "all")
METRIC = {"name": "vector_relative_l2", "units": "dimensionless",
          "definition": "sqrt(sum over channels and region cells of (p - r)^2) / max(sqrt(sum over channels and region cells of r^2), 1e-12)",
          "regions": {"hidden": "scoring support minus available locations (primary)", "support": "scoring support",
                      "all": "all grid cells (only when the prediction is defined everywhere and the reference is finite everywhere)"},
          "nrmse": "sqrt(mean over hidden cells of (p_c - r_c)^2) / fixed per-channel scale"}


def _align(prediction: MeasurementPrediction, reference: EvaluationReference) -> list[int]:
    pids, rids = prediction.records.record_id, reference.records.record_id
    if [c.name for c in prediction.channels] != [c.name for c in reference.channels]:
        raise MeasurementContractError(f"channels differ: prediction {[c.name for c in prediction.channels]}, reference "
                                       f"{[c.name for c in reference.channels]}")
    if tuple(prediction.grid.shape) != tuple(reference.grid.shape):
        raise MeasurementContractError("prediction and reference grids differ")
    if len(set(rids)) != len(rids) or set(pids) != set(rids):
        missing = sorted(set(pids) - set(rids))[:5]
        extra = sorted(set(rids) - set(pids))[:5]
        raise MeasurementContractError(f"record identities differ (missing in reference {missing}, extra {extra}); a score never "
                                       "shrinks or widens the population silently")
    pos = {r: k for k, r in enumerate(rids)}
    return [pos[r] for r in pids]


def per_record_errors(prediction: MeasurementPrediction, reference: EvaluationReference, *, channel_scale: Sequence[float] | None = None,
                      validity: str = "restrict") -> dict[str, Any]:
    order = _align(prediction, reference)
    n, h, w, nc = prediction.values.shape
    if channel_scale is not None:
        channel_scale = [float(s) for s in channel_scale]
        if len(channel_scale) != nc or min(channel_scale) <= 0:
            raise MeasurementContractError("channel_scale needs one positive value per channel")
    use_valid = validity == "restrict" and reference.validity.status == "provided"
    defined_all = bool(np.all(prediction.defined))
    ref_all_finite = bool(np.isfinite(reference.values).all())
    regions = ["hidden", "support"] + (["all"] if defined_all and ref_all_finite else [])
    out: dict[str, Any] = {r: np.full(n, np.nan) for r in regions}
    if channel_scale is not None:
        for c in range(nc):
            out["nrmse_" + prediction.channels[c].name] = np.full(n, np.nan)
    out["hidden_cells"] = np.zeros(n, dtype=np.int64)
    failures: list[dict[str, Any]] = []
    for k in range(n):
        rk = order[k]
        sup = np.asarray(reference.support_for(rk), dtype=bool)
        if use_valid:
            sup = sup & reference.validity.mask[rk]
        p = np.asarray(prediction.values[k], dtype=np.float64)
        r = np.asarray(reference.values[rk], dtype=np.float64)
        avail = prediction.available[k]
        masks = {"hidden": sup & ~avail, "support": sup}
        if "all" in regions:
            masks["all"] = np.ones((h, w), dtype=bool)
        out["hidden_cells"][k] = int(masks["hidden"].sum())
        dfn = prediction.defined_for(k)
        for name, m in masks.items():
            if not m.any():
                continue
            if not np.all(dfn[m]):
                failures.append({"record": prediction.records.record_id[k], "region": name, "reason": "prediction undefined on part of the region"})
                continue
            e = p[m] - r[m]
            if not np.isfinite(e).all():
                failures.append({"record": prediction.records.record_id[k], "region": name, "reason": "non-finite prediction"})
                continue
            out[name][k] = float(np.sqrt(np.sum(e * e)) / max(float(np.sqrt(np.sum(r[m] * r[m]))), 1e-12))
        if channel_scale is not None and masks["hidden"].any():
            mh = masks["hidden"]
            for c in range(nc):
                e = p[..., c][mh] - r[..., c][mh]
                if np.isfinite(e).all():
                    out["nrmse_" + prediction.channels[c].name][k] = float(np.sqrt(np.mean(e * e)) / channel_scale[c])
    out["failures"] = failures
    out["regions"] = regions
    out["validity_used"] = "restricted to cells marked valid by the source" if use_valid else (
        "not restricted: source validity unknown" if reference.validity.status == "unknown" else "not restricted (validity='ignore')")
    return out


def aggregate(values: np.ndarray, groups: Mapping[str, Sequence[int]] | None) -> dict[str, Any]:
    v = np.asarray(values, dtype=np.float64)
    out: dict[str, Any] = {"records": int(v.size), "failed_records": int((~np.isfinite(v)).sum()),
                           "record_mean": float(np.nanmean(v)) if np.isfinite(v).any() else None}
    if groups:
        gm = {g: (float(np.nanmean(v[list(ix)])) if np.isfinite(v[list(ix)]).any() else None) for g, ix in groups.items()}
        vals = [x for x in gm.values() if x is not None]
        out.update({"groups": len(gm), "group_means": gm, "mean_of_group_means": float(np.mean(vals)) if vals else None})
    return out


def run_bootstrap(group_means: Mapping[str, float], *, boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Percentile interval of the mean of group means, resampling groups (physical runs) with replacement."""
    from ..revision.stats import ParentResamples
    ids = sorted(g for g, v in group_means.items() if v is not None)
    if len(ids) < 2:
        return {"n_groups": len(ids), "ci95": None}
    res = ParentResamples(ids, None, boot=boot, seed=seed)
    b = res.boot_mean(res.vector(group_means))
    lo, hi = np.quantile(b, [0.025, 0.975])
    return {"n_groups": len(ids), "boot": int(boot), "seed": int(seed), "ci95": [float(lo), float(hi)],
            "scope": "resamples physical runs (groups) only; not a training-seed or time-block interval"}


def score(prediction: MeasurementPrediction, reference: EvaluationReference, *, group_by: str | None = "run_id",
          channel_scale: Sequence[float] | None = None, validity: str = "restrict", bootstrap: int = 0, seed: int = 0) -> dict[str, Any]:
    """Score a prediction against an independently supplied reference. Returns a report with the metric definition,
    the population, per-record errors and aggregates; ``status`` is 'invalid' with errors when the two do not align."""
    if validity not in ("restrict", "ignore"):
        raise ValueError("validity must be 'restrict' or 'ignore'")
    try:
        per = per_record_errors(prediction, reference, channel_scale=channel_scale, validity=validity)
    except MeasurementContractError as exc:
        return {"schema_version": SCHEMA_VERSION, "status": "invalid", "errors": [str(exc)]}
    groups = prediction.records.groups(group_by) if group_by else None
    metrics = list(per["regions"]) + [k for k in per if k.startswith("nrmse_")]
    agg = {m: aggregate(per[m], groups) for m in metrics}
    if bootstrap and groups:
        for m in metrics:
            if agg[m].get("group_means"):
                agg[m]["run_bootstrap"] = run_bootstrap(agg[m]["group_means"], boot=int(bootstrap), seed=seed)
    return {"schema_version": SCHEMA_VERSION, "status": "valid", "metric": METRIC, "regions_scored": per["regions"],
            "aggregation": {"group_by": group_by, "rule": "mean over the records of each group, then the unweighted mean over groups"
                            if group_by else "mean over records"},
            "population": {"records": len(prediction.records), "groups": None if not groups else len(groups),
                           "hidden_cells_per_record": {"min": int(per["hidden_cells"].min()), "max": int(per["hidden_cells"].max())}},
            "reference": {"reference_type": reference.reference_type, "validity": reference.validity.describe(),
                          "validity_used": per["validity_used"], "support_provenance": reference.support_provenance},
            "channel_scale": None if channel_scale is None else [float(s) for s in channel_scale],
            "aggregate": agg, "failures": per["failures"],
            "per_record": {"record_id": list(prediction.records.record_id),
                           **{m: [None if not np.isfinite(x) else float(x) for x in per[m]] for m in metrics}},
            "prediction_provenance": prediction.provenance, "predictor": prediction.predictor}


__all__ = ["METRIC", "REGIONS", "aggregate", "per_record_errors", "run_bootstrap", "score"]
