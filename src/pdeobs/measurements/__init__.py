"""Bring your own measurement data: a documented interface for user-supplied measured fields.

    from pdeobs import measurements as M

    inputs = M.MeasurementInputs(values=values, available=available, channels=["u", "v"],
                                 grid=M.GridSpec(shape=(64, 128), spacing=(dy, dx), origin=(y0, x0), units="m"),
                                 records=M.RecordTable(record_id=ids, run_id=runs, frame_id=frames, split=splits))
    prediction = M.predict(predictor, inputs)        # target-free: no reference is accepted, no score is returned
    report = M.score(prediction, reference)          # only with a separately supplied M.EvaluationReference

Predictors: :class:`TorchFieldPredictor` (a trained field model with a frozen normaliser, built from a checkpoint with
:func:`load_torch_predictor`) and :class:`CovarianceFieldPredictor` (the covariance-weighted reconstruction fitted on
training fields). RealPDEBench Cylinder PIV is the worked integration example: :mod:`pdeobs.measurements.realpdebench`.
Command line: ``python -m pdeobs.measurements --help``. Guide: ``docs/measurements.md``.
"""
from __future__ import annotations

import time
from typing import Any

from .contract import (Channel, EvaluationReference, GridSpec, MeasurementContractError, MeasurementInputs, MeasurementPrediction, RecordTable,
                       SCHEMA_VERSION, Validity, load_inputs, load_prediction, load_reference)
from .layouts import availability, cells_from_coordinates, sample_cells
from .predictors import (ChannelNormaliser, CovarianceFieldPredictor, FieldPredictor, IncompatibleInputs, TorchFieldPredictor, check_compatibility,
                         fit_covariance, load_torch_predictor, register_architecture)
from .scoring import METRIC, score


def predict(predictor: FieldPredictor, inputs: MeasurementInputs) -> MeasurementPrediction:
    """Target-free prediction. Only :class:`MeasurementInputs` are accepted; there is no reference argument."""
    if not isinstance(inputs, MeasurementInputs):
        raise MeasurementContractError("predict takes MeasurementInputs (prediction inputs only)")
    check_compatibility(predictor, inputs)
    t0 = time.perf_counter()
    values, defined = predictor.predict_fields(inputs)
    k = inputs.locations_per_record
    provenance: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "reference_used": False, "inputs_sha256": inputs.sha256(),
                                  "inputs_provenance": inputs.provenance, "observation": inputs.observation,
                                  "input_validity": inputs.validity.describe(),
                                  "locations_per_record": {"min": int(k.min()), "max": int(k.max())},
                                  "scalar_readings_per_record": {"min": int(k.min()) * len(inputs.channels), "max": int(k.max()) * len(inputs.channels)},
                                  "seconds": round(time.perf_counter() - t0, 4), "units": "physical units of the input channels"}
    return MeasurementPrediction(values=values, defined=defined, available=inputs.available, channels=inputs.channels, grid=inputs.grid,
                                 records=inputs.records, predictor=predictor.describe(), provenance=provenance)


def run(predictor: FieldPredictor, inputs: MeasurementInputs, reference: EvaluationReference | None = None, **score_options: Any) -> dict[str, Any]:
    """Predict, and score only if a reference is supplied separately. Without a reference no accuracy number is produced."""
    prediction = predict(predictor, inputs)
    if reference is None:
        return {"prediction": prediction, "score": None, "note": "no evaluation reference supplied; no accuracy score computed"}
    return {"prediction": prediction, "score": score(prediction, reference, **score_options)}


__all__ = ["Channel", "ChannelNormaliser", "CovarianceFieldPredictor", "EvaluationReference", "FieldPredictor", "GridSpec", "IncompatibleInputs",
           "METRIC", "MeasurementContractError", "MeasurementInputs", "MeasurementPrediction", "RecordTable", "SCHEMA_VERSION",
           "TorchFieldPredictor", "Validity", "availability", "cells_from_coordinates", "check_compatibility", "fit_covariance",
           "load_inputs", "load_prediction", "load_reference", "load_torch_predictor", "predict", "register_architecture", "run",
           "sample_cells", "score"]
