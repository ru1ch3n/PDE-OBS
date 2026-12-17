"""Predictors of :mod:`pdeobs.bench` (phase 1: bring-your-own method and the fill references).

``predict(predictor, inputs)`` has no target argument. Its output records ``reference_used: False``, the SHA-256 of the
inputs and the operator; no accuracy number. A score exists only after :func:`pdeobs.bench.evaluate.score` with a
separately supplied :class:`~pdeobs.bench.inputs.Targets`.

Built-ins (labelled references, never ranked as methods):
  zero_fill     the observed values with hidden cells 0 (forecast: the filled initial state held over the horizon)
  nearest_fill  the nearest-observation fill (pdeobs.revision.fill; torus distance on periodic grids)
``from_callable(fn)`` wraps ``fn(values, available, context) -> prediction`` where ``values`` is the zero- or
nearest-filled (N, H, W, C) float32 input, ``available`` (N, H, W) bool and ``context`` the per-record task keys.
Phase 2: fitted classical references ``bench.classical.fit_reference(...).predictor()`` (part A), forecasting predictors
``bench.forecast.predictors`` (part B; ``method(key)`` returns their cards), the fail-closed adapters ``bench.adapters.cno`` /
``bench.adapters.senseiver`` and RINO ``bench.rino`` (part C). October FNO / Voronoi-CNN checkpoints: bench.load (phase 3a).
Phase 3, part B: the observation-only retrieval keys (M12) return their method card through ``method(key)``
(``bench.forecast.retrieval_obs``).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .inputs import BenchContractError, FieldInputs, Prediction


@dataclass
class Predictor:
    name: str
    fn: Callable[[np.ndarray, np.ndarray, list], np.ndarray]
    fill: str = "zero"
    method_status: str = "unqualified"
    permissions: tuple[str, ...] = ("P-STAT",)
    cohort: str | None = None
    card: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "fill": self.fill, "method_status": self.method_status, "permissions": list(self.permissions),
                "cohort": self.cohort, **self.card}


def _hold(x: np.ndarray, horizon: int) -> np.ndarray:
    return np.repeat(x[:, None], int(horizon), axis=1)


def zero_fill() -> Predictor:
    return Predictor("zero_fill", lambda v, a, c: v, fill="zero", method_status="reference",
                     card={"component": "I02", "note": "labelled reference: the zero-filled observation (persistence for forecasts)"})


def nearest_fill() -> Predictor:
    return Predictor("nearest_fill", lambda v, a, c: v, fill="nearest", method_status="reference",
                     card={"component": "I02", "note": "labelled reference: nearest-observation fill (persistence for forecasts)"})


def from_callable(fn: Callable, *, name: str = "callable", fill: str = "zero", method_status: str = "unqualified",
                  permissions: tuple[str, ...] = ("P-STAT",), cohort: str | None = None) -> Predictor:
    """Wrap a user function ``fn(values, available, context) -> prediction`` (see the module docstring)."""
    if fill not in ("zero", "nearest"):
        raise ValueError("fill must be zero or nearest")
    if not callable(fn):
        raise TypeError("fn must be callable")
    return Predictor(name, fn, fill=fill, method_status=method_status, permissions=tuple(permissions), cohort=cohort,
                     card={"component": "I02", "convention": "fn(values (N,H,W,C) float32 filled, available (N,H,W) bool, context) -> prediction"})


def predict(predictor: Predictor, inputs: FieldInputs) -> Prediction:
    """Target-free prediction: only :class:`FieldInputs` are accepted; there is no reference argument."""
    if not isinstance(inputs, FieldInputs):
        raise BenchContractError("predict takes FieldInputs (prediction inputs only)")
    t0 = time.perf_counter()
    x = inputs.zero_filled() if predictor.fill == "zero" else inputs.nearest_filled()
    ctx = [dict(c) for c in inputs.context] or [{"sample_id": i} for i in inputs.ids]
    out = np.asarray(predictor.fn(x, inputs.available.copy(), ctx))
    if predictor.name in ("zero_fill", "nearest_fill") and inputs.task == "forecast":
        out = _hold(out, inputs.horizon)
    n = len(inputs)
    want = (n, *x.shape[1:]) if inputs.task == "recovery" else (n, int(inputs.horizon), *x.shape[1:])
    if out.shape != want:
        raise BenchContractError(f"{predictor.name}: prediction shape {out.shape} != expected {want} ({inputs.task})")
    if out.dtype.kind != "f":
        raise BenchContractError(f"{predictor.name}: prediction dtype {out.dtype} is not floating point")
    prov = {"reference_used": False, "inputs_sha256": inputs.sha256(), "observation": inputs.observation,
            "perturbation": inputs.perturbation, "inputs_provenance": inputs.provenance, "seconds": round(time.perf_counter() - t0, 4)}
    return Prediction(values=out.astype(np.float32), ids=list(inputs.ids), available=inputs.available, task=inputs.task,
                      predictor=predictor.describe(), provenance=prov)


BUILTINS = {"method:zero_fill": zero_fill, "method:nearest_fill": nearest_fill}


def method(key: str):
    """A built-in predictor by key (a :class:`Predictor`). The forecasting keys of phase 2 part B return their method card
    (a dict: component, method status, permissions, cohort, label, seed semantics, ``constructor``), because a forecasting
    predictor needs stored artefacts (discovery, policy, encoders, checkpoints) that ``method`` cannot choose. Every other
    method key resolves to its catalogue card (``bench.require``) and names its documented API."""
    from .catalog import REGISTRIES, require
    full = REGISTRIES["methods"].resolve(key)
    if full in BUILTINS:
        return BUILTINS[full]()
    require(full)
    from .forecast.predictors import METHODS as FORECAST_METHODS, method_card
    if full in FORECAST_METHODS:
        return dict(method_card(full), constructor=REGISTRIES["methods"].get(full).note)
    from .forecast.retrieval_obs import METHODS as RETRIEVAL, method_card as retrieval_card
    if full in RETRIEVAL:
        return dict(retrieval_card(full), constructor=REGISTRIES["methods"].get(full).note)
    raise BenchContractError(f"{full}: use its documented API ({REGISTRIES['methods'].get(full).component}: "
                             f"{REGISTRIES['methods'].get(full).note or 'see bench.describe'}); October checkpoints: bench.load; "
                             "fitted classical references: bench.classical.fit_reference")


__all__ = ["BUILTINS", "Predictor", "from_callable", "method", "nearest_fill", "predict", "zero_fill"]
