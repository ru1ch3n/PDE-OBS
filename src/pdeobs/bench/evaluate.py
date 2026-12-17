"""Scoring of :mod:`pdeobs.bench`: a score exists only for a prediction and a separately supplied reference.

Scorers (registry ``scorers``):
  rev8k_strict_v1        :func:`pdeobs.revision.scoring.strict_score`, unchanged: id alignment, float64 relative L2 joint
                         over the target frames (per-horizon means for rollouts); missing / extra / duplicate ids, shape
                         mismatch and non-finite predictions make the block invalid with a reason. The targets are cast
                         to float64 first (``targets_dtype="float64"``, the default): this is the arithmetic of the
                         October evaluation blocks (rev8k ``target_arrays``: ``target.double()``; predictions float32
                         upcast), so stored October blocks re-score bit for bit. ``targets_dtype="as_given"`` (opt-in)
                         keeps the supplied dtype; with float32 targets the denominator ||t|| is then accumulated in
                         float32 (relative differences of order 1e-7 against the stored scores)
  rev8k_stationary_1     :func:`pdeobs.revision.scoring.stationary_diagnostics` + :func:`pdeobs.revision.dc.dc_split`: raw,
                         observed, hidden, data-consistent and hid_rel (static, noise-free recovery only)
  pf5_joint_h3           port of reb.pdefind.score_records (PF5 / FC5): joint and per-horizon relative L2 with floor 1e-12;
                         a non-finite record is a counted failure, kept in the population, never replaced or dropped
  pdeobs_measurements_1  :func:`pdeobs.measurements.score` (measured data; MeasurementPrediction + EvaluationReference)
Every report carries the labels (cohort, method, method status, permissions) and the prediction provenance.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .inputs import BenchContractError, Prediction, Targets

EPS = 1e-12
SCORERS = ("rev8k_strict_v1", "rev8k_stationary_1", "pf5_joint_h3", "pdeobs_measurements_1")
TARGETS_DTYPES = ("float64", "as_given")


@dataclass
class ScoreReport:
    scorer: str
    status: str
    reason: str | None
    n: int
    n_nonfinite: int
    per_record: dict[str, dict[str, float | None]]
    summaries: dict[str, Any]
    labels: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        return self.status == "valid"

    def values(self, metric: str | None = None) -> dict[str, float | None]:
        m = metric or next(iter(self.summaries.get("metrics", ["error"])), "error")
        return {i: r.get(m) for i, r in self.per_record.items()}

    def to_dict(self) -> dict[str, Any]:
        return {"schema": "pdeobs-bench-score/1", "scorer": self.scorer, "status": self.status, "reason": self.reason, "n": self.n,
                "n_nonfinite": self.n_nonfinite, "summaries": self.summaries, "labels": self.labels, "provenance": self.provenance,
                "per_record": self.per_record}


def _summ(v: np.ndarray) -> dict[str, Any]:
    f = v[np.isfinite(v)]
    if not f.size:
        return {"n": 0}
    return {"n": int(f.size), "mean": float(f.mean()), "median": float(np.median(f)), "p90": float(np.quantile(f, 0.9)), "max": float(f.max())}


def pf5_score_records(pred: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """reb.pdefind.score_records: per record joint and per-horizon relative L2 where finite; failure flags where not.
    pred, target: (N, T, ...) with the horizon on axis 1. A non-finite target value is an error (never skipped)."""
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if p.shape != t.shape:
        raise BenchContractError("shape mismatch %s vs %s" % (p.shape, t.shape))
    if not np.isfinite(t).all():
        raise BenchContractError("non-finite target values")
    n = len(p)
    joint, hor = np.full(n, np.nan), np.full((n, t.shape[1]), np.nan)
    ok = np.isfinite(p.reshape(n, -1)).all(1)
    if ok.any():
        pk, tk = p[ok], t[ok]
        m = len(pk)
        joint[ok] = np.sqrt(((pk - tk) ** 2).reshape(m, -1).sum(1)) / np.maximum(np.sqrt((tk ** 2).reshape(m, -1).sum(1)), EPS)
        hn = np.sqrt(((pk - tk) ** 2).reshape(m, tk.shape[1], -1).sum(2))
        hd = np.maximum(np.sqrt((tk ** 2).reshape(m, tk.shape[1], -1).sum(2)), EPS)
        hor[ok] = hn / hd
    return joint, hor, ok


def score(prediction: Any, targets: Any, *, scorer: str = "rev8k_strict_v1", expected_ids: Sequence[str] | None = None,
          masks: np.ndarray | None = None, labels: Mapping[str, Any] | None = None, targets_dtype: str = "float64",
          **options: Any) -> ScoreReport:
    """Score ``prediction`` against the separately supplied ``targets``. ``expected_ids`` (default: the target ids) is the
    planned population; ``masks`` (N, H, W) bool are the observation masks (default: the prediction's availability).
    ``targets_dtype`` (rev8k_strict_v1): ``"float64"`` (default; the October rev8k-strict-v1 arithmetic) or ``"as_given"``
    (opt-in; the targets' own dtype). The other bench scorers always compute in float64."""
    if targets_dtype not in TARGETS_DTYPES:
        raise BenchContractError(f"targets_dtype must be one of {TARGETS_DTYPES}, got {targets_dtype!r}")
    name = scorer.split(":", 1)[1] if scorer.startswith("scorer:") else scorer
    lab = dict(labels or {})
    if name == "pdeobs_measurements_1":
        from ..measurements import score as mscore
        rep = mscore(prediction, targets, **options)
        per = rep.get("per_record") or {}
        rid = per.get("record_id", [])
        metrics = [k for k in per if k != "record_id"]
        pr = {str(r): {m: per[m][k] for m in metrics} for k, r in enumerate(rid)}
        return ScoreReport("pdeobs_measurements_1", rep["status"], "; ".join(rep.get("errors") or []) or None, len(rid),
                           int(sum(1 for r in pr.values() for v in r.values() if v is None)), pr,
                           {"metrics": metrics, "aggregate": rep.get("aggregate"), "failures": rep.get("failures")}, lab,
                           {"prediction": rep.get("prediction_provenance"), "measurements_report": {k: rep.get(k) for k in ("metric", "aggregation", "population", "reference")}})
    if not isinstance(prediction, Prediction) or not isinstance(targets, Targets):
        raise BenchContractError("score takes a bench Prediction and a separately supplied bench Targets")
    if prediction.provenance.get("reference_used") is not False:
        raise BenchContractError("the prediction does not record reference_used = False; it was not made by bench.predict")
    exp = [str(i) for i in (expected_ids if expected_ids is not None else targets.ids)]
    lab.setdefault("method", prediction.predictor.get("name"))
    lab.setdefault("method_status", prediction.predictor.get("method_status"))
    lab.setdefault("permissions", prediction.predictor.get("permissions"))
    lab.setdefault("cohort", prediction.predictor.get("cohort"))
    prov = {"prediction": prediction.provenance, "targets": targets.provenance}
    if name == "rev8k_strict_v1":
        from ..revision.scoring import strict_score
        t_arr = np.asarray(targets.values)
        given = str(t_arr.dtype)
        if targets_dtype == "float64":
            t_arr = t_arr.astype(np.float64)              # exact upcast: rev8k target_arrays uses target.double()
        arithmetic = {"targets_dtype": targets_dtype, "targets_supplied_as": given, "targets_scored_as": str(t_arr.dtype),
                      "predictions_scored_as": "float64 (upcast of the supplied %s values)" % np.asarray(prediction.values).dtype}
        prov["arithmetic"] = arithmetic
        res = strict_score(list(prediction.ids), np.asarray(prediction.values), list(targets.ids), t_arr, exp)
        if not res.get("valid"):
            return ScoreReport(name, "invalid", res.get("reason"), len(exp), int(res.get("n_nonfinite_records", 0)), {},
                               {"metrics": ["error"], "detail": {k: v for k, v in res.items() if k != "per_record"},
                                "arithmetic": arithmetic}, lab, prov)
        pr = {str(i): {"error": float(e)} for i, e in res["per_record"]}
        summ = {"metrics": ["error"], "error": {k: res[k] for k in ("n", "mean", "median", "p90", "max")}, "arithmetic": arithmetic}
        if "mean_per_horizon" in res:
            summ["mean_per_horizon"] = res["mean_per_horizon"]
        return ScoreReport(name, "valid", None, int(res["n"]), 0, pr, summ, lab, prov)
    # the remaining scorers align by id first (missing / extra ids are refused, never skipped)
    if len(set(exp)) != len(exp) or set(prediction.ids) != set(exp) or set(targets.ids) != set(exp):
        return ScoreReport(name, "invalid", "id mismatch between prediction, targets and the expected population", len(exp), 0, {},
                           {"metrics": []}, lab, prov)
    pi = {i: k for k, i in enumerate(prediction.ids)}
    ti = {i: k for k, i in enumerate(targets.ids)}
    p = np.asarray(prediction.values)[[pi[i] for i in exp]]
    t = np.asarray(targets.values)[[ti[i] for i in exp]]
    if p.shape != t.shape:
        return ScoreReport(name, "invalid", f"shape mismatch {p.shape} vs {t.shape}", len(exp), 0, {}, {"metrics": []}, lab, prov)
    if name == "pf5_joint_h3":
        if targets.task != "forecast" or p.ndim < 3:
            raise BenchContractError("pf5_joint_h3 scores forecasts (N, T, ...) with the horizon on axis 1")
        joint, hor, ok = pf5_score_records(p, t)
        pr = {}
        for k, i in enumerate(exp):
            row = {"joint": float(joint[k]) if ok[k] else None}
            for h in range(hor.shape[1]):
                row[f"h{h + 1}"] = float(hor[k, h]) if ok[k] else None
            pr[i] = row
        summ = {"metrics": ["joint"] + [f"h{h + 1}" for h in range(hor.shape[1])], "joint": _summ(joint),
                "per_horizon": [_summ(hor[:, h]) for h in range(hor.shape[1])], "failures": int((~ok).sum()),
                "failure_rule": "non-finite prediction = counted numerical failure, kept in the accounting, never replaced or clipped"}
        return ScoreReport(name, "valid", None, len(exp), int((~ok).sum()), pr, summ, lab, prov)
    if name == "rev8k_stationary_1":
        from ..revision.dc import dc_split
        from ..revision.scoring import stationary_diagnostics
        if targets.task != "recovery":
            raise BenchContractError("rev8k_stationary_1 is defined for static recovery only (never for forecasts)")
        if (prediction.provenance.get("perturbation") or {}).get("noise"):
            raise BenchContractError("rev8k_stationary_1 is defined for noise-free observations only")
        m = masks if masks is not None else prediction.available
        if m is None:
            raise BenchContractError("rev8k_stationary_1 needs the observation masks")
        m = np.asarray(m, dtype=bool)
        if m.shape[0] == len(prediction.ids) and list(exp) != list(prediction.ids):
            m = m[[pi[i] for i in exp]]
        if not np.isfinite(p).all():
            bad = int((~np.isfinite(p.reshape(len(p), -1))).any(1).sum())
            return ScoreReport(name, "invalid", "non-finite prediction values", len(exp), bad, {}, {"metrics": []}, lab, prov)
        pp, tt = (p[..., 0], t[..., 0]) if p.ndim == 4 and p.shape[-1] == 1 else (p, t)
        sd = stationary_diagnostics(pp, tt, m)
        dc = dc_split(pp, tt, m)
        metrics = ("raw", "observed", "hidden", "data_consistent", "hid_rel")
        cols = {"raw": sd["raw"], "observed": sd["observed"], "hidden": sd["hidden"], "data_consistent": sd["data_consistent"], "hid_rel": dc["hid_rel"]}
        pr = {i: {mm: float(cols[mm][k]) for mm in metrics} for k, i in enumerate(exp)}
        return ScoreReport(name, "valid", None, len(exp), 0, pr, {"metrics": list(metrics), **{mm: _summ(cols[mm]) for mm in metrics},
                                                                   "contract": sd["contract"]}, lab, prov)
    raise BenchContractError(f"unknown scorer {scorer!r}; scorers: {SCORERS}")


__all__ = ["SCORERS", "ScoreReport", "TARGETS_DTYPES", "pf5_score_records", "score"]
