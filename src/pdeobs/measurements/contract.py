"""Data contract for user-supplied measurement data (schema ``pdeobs-measurements/1``).

Three roles are kept in separate objects so that a predictor can never receive a reference value by accident:

``MeasurementInputs``      permitted prediction inputs: the observed values, where they are (grid indices of a declared
                           regular 2-D grid), the channel names and order, the availability mask, an optional declared
                           domain, and the record table. Values at unavailable locations are not inputs; they are stored
                           as NaN and never read.
``EvaluationReference``    optional: reference values for scoring, the declared scoring support, the source validity
                           status and how the support was built.
provenance / grouping      ``RecordTable`` (record, physical run, frame, split) plus free-form provenance dictionaries
                           (case / source / licence / preprocessing / normalisation) carried by both objects.

Array conventions (channels-last, as in the rest of PDE-OBS):

    values      (N, H, W, C) float32   N records, an H x W grid (rows = first axis of GridSpec.axis_order), C channels
    available   (N, H, W)    bool      True = the values of ALL C channels at that location are given to the predictor
    domain      (H, W)       bool      optional: where measurements may exist / where a predictor is defined
    support     (H, W) or (N, H, W)    the evaluation region (reference only)

Counting: a record with K available locations and C channels carries K spatial locations and K x C scalar readings
(e.g. two velocity components at 256 locations = 256 locations, 512 readings). Records, physical runs, frames and
software executions are different things: ``RecordTable.run_id`` groups records that come from one physical
experiment, ``frame_id`` is the source frame / time index inside that run, and neither is a job or process id.

Measurement quality: an availability mask says which values a predictor receives; it is NOT a validity mask. Source
validity is either ``provided`` (a boolean array) or ``unknown`` (no array is invented). The scoring support is a
separate, declared region and is not derived from the availability mask.

Files: one ``.npz`` per object with the arrays and a JSON ``schema`` entry (role, channels, grid, validity, provenance,
declared observation). Inputs and reference are separate files; ``load_inputs`` refuses a reference file and vice versa.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

SCHEMA_VERSION = "pdeobs-measurements/1"
ROLE_INPUTS = "prediction_inputs"
ROLE_REFERENCE = "evaluation_reference"
ROLE_PREDICTION = "prediction"
GRID_KINDS = ("regular_2d",)
VALIDITY_STATUSES = ("provided", "unknown")


class MeasurementContractError(ValueError):
    """Raised when arrays or metadata do not satisfy the measurement data contract."""


# ----------------------------------------------------------------------------------------------------------------------
# metadata objects
# ----------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Channel:
    """One measured quantity. ``unit`` is recorded as given; "unspecified" is allowed and kept explicit."""

    name: str
    unit: str = "unspecified"
    description: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "unit": self.unit, "description": self.description}

    @classmethod
    def from_any(cls, value: Any) -> "Channel":
        if isinstance(value, Channel):
            return value
        if isinstance(value, str):
            return cls(value)
        if isinstance(value, Mapping):
            return cls(str(value["name"]), str(value.get("unit", "unspecified")), str(value.get("description", "")))
        raise MeasurementContractError(f"cannot read a channel from {value!r}")


def channels_of(values: Iterable[Any]) -> tuple[Channel, ...]:
    out = tuple(Channel.from_any(v) for v in values)
    names = [c.name for c in out]
    if not names or any(not n for n in names):
        raise MeasurementContractError("channels must be a non-empty list of named channels")
    if len(set(names)) != len(names):
        raise MeasurementContractError(f"channel names must be unique, got {names}")
    return out


@dataclass(frozen=True)
class GridSpec:
    """A regular 2-D grid. Cell (i, j) has its centre at origin + (i * spacing[0], j * spacing[1]) along axis_order.

    Only ``regular_2d`` grids are supported. Scattered coordinates must first be mapped onto such a grid with
    :func:`pdeobs.measurements.layouts.cells_from_coordinates` (an explicit adapter that refuses points that do not lie
    on a cell centre within a tolerance)."""

    shape: tuple[int, int]
    spacing: tuple[float, float] | None = None
    origin: tuple[float, float] | None = None
    units: str = "unspecified"
    axis_order: tuple[str, str] = ("y", "x")
    kind: str = "regular_2d"

    def __post_init__(self) -> None:
        if self.kind not in GRID_KINDS:
            raise MeasurementContractError(f"grid kind {self.kind!r} is not supported; supported: {GRID_KINDS} "
                                           "(unstructured meshes and point clouds need an explicit mapping adapter)")
        shape = tuple(int(v) for v in self.shape)
        if len(shape) != 2 or min(shape) < 1:
            raise MeasurementContractError(f"grid shape must be two positive integers (H, W), got {self.shape!r}")
        object.__setattr__(self, "shape", shape)
        if self.spacing is not None:
            sp = tuple(float(v) for v in self.spacing)
            if len(sp) != 2 or not all(np.isfinite(sp)) or min(sp) <= 0:
                raise MeasurementContractError(f"grid spacing must be two positive numbers, got {self.spacing!r}")
            object.__setattr__(self, "spacing", sp)
        if self.origin is not None:
            og = tuple(float(v) for v in self.origin)
            if len(og) != 2 or not all(np.isfinite(og)):
                raise MeasurementContractError(f"grid origin must be two finite numbers, got {self.origin!r}")
            object.__setattr__(self, "origin", og)
        if len(tuple(self.axis_order)) != 2 or len(set(self.axis_order)) != 2:
            raise MeasurementContractError("axis_order must name two different axes, e.g. ('y', 'x')")
        object.__setattr__(self, "axis_order", tuple(str(a) for a in self.axis_order))

    def cell_centres(self) -> tuple[np.ndarray, np.ndarray]:
        """Physical coordinates of the row and column centres; needs spacing and origin."""
        if self.spacing is None or self.origin is None:
            raise MeasurementContractError("this grid declares no spacing / origin, so physical coordinates are unknown")
        rows = self.origin[0] + self.spacing[0] * np.arange(self.shape[0])
        cols = self.origin[1] + self.spacing[1] * np.arange(self.shape[1])
        return rows, cols

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "shape": list(self.shape), "spacing": None if self.spacing is None else list(self.spacing),
                "origin": None if self.origin is None else list(self.origin), "units": self.units, "axis_order": list(self.axis_order)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "GridSpec":
        return cls(shape=tuple(d["shape"]), spacing=None if d.get("spacing") is None else tuple(d["spacing"]),
                   origin=None if d.get("origin") is None else tuple(d["origin"]), units=str(d.get("units", "unspecified")),
                   axis_order=tuple(d.get("axis_order", ("y", "x"))), kind=str(d.get("kind", "regular_2d")))


@dataclass
class RecordTable:
    """Identity and grouping of the N records. Only ``record_id`` is required; it must be unique and non-empty.

    ``run_id``    the physical experimental run (trajectory, experiment) a record comes from; used for grouping and
                  run-level aggregation. It is never a software execution id.
    ``frame_id``  the source frame / time-step index inside the run.
    ``split``     train / validation / test assignment of the record (whole runs should share one split).
    ``time``      physical time of the frame, if known."""

    record_id: list[str]
    run_id: list[str] | None = None
    frame_id: list[int] | None = None
    split: list[str] | None = None
    time: list[float] | None = None

    def __post_init__(self) -> None:
        self.record_id = [str(v) for v in self.record_id]
        if any(not v for v in self.record_id):
            raise MeasurementContractError("record_id entries must be non-empty strings")
        if len(set(self.record_id)) != len(self.record_id):
            dup = sorted({v for v in self.record_id if self.record_id.count(v) > 1})[:5]
            raise MeasurementContractError(f"record_id must be unique; repeated: {dup}")
        n = len(self.record_id)
        if self.run_id is not None:
            self.run_id = [str(v) for v in self.run_id]
            if any(not v for v in self.run_id):
                raise MeasurementContractError("run_id entries must be non-empty strings when run_id is given")
        if self.frame_id is not None:
            arr = np.asarray(self.frame_id)
            if arr.dtype.kind not in "iu":
                raise MeasurementContractError("frame_id must hold integers (source frame indices)")
            self.frame_id = [int(v) for v in arr.tolist()]
        if self.split is not None:
            self.split = [str(v) for v in self.split]
        if self.time is not None:
            self.time = [float(v) for v in self.time]
        for name in ("run_id", "frame_id", "split", "time"):
            col = getattr(self, name)
            if col is not None and len(col) != n:
                raise MeasurementContractError(f"{name} has {len(col)} entries but there are {n} records")
        if self.run_id is not None and self.split is not None:
            seen: dict[str, str] = {}
            for r, s in zip(self.run_id, self.split):
                if seen.setdefault(r, s) != s:
                    raise MeasurementContractError(f"physical run {r!r} is assigned to more than one split ({seen[r]!r}, {s!r}); "
                                                   "records of one run must not cross splits")

    def __len__(self) -> int:
        return len(self.record_id)

    def groups(self, by: str = "run_id") -> dict[str, list[int]]:
        col = getattr(self, by, None)
        if col is None:
            raise MeasurementContractError(f"grouping by {by!r} needs that column in the record table")
        out: dict[str, list[int]] = {}
        for k, g in enumerate(col):
            out.setdefault(str(g), []).append(k)
        return out

    def subset(self, index: Sequence[int]) -> "RecordTable":
        pick = lambda col: None if col is None else [col[i] for i in index]  # noqa: E731
        return RecordTable(record_id=pick(self.record_id), run_id=pick(self.run_id), frame_id=pick(self.frame_id),
                           split=pick(self.split), time=pick(self.time))

    def arrays(self) -> dict[str, np.ndarray]:
        out = {"record_id": np.asarray(self.record_id, dtype=str)}
        if self.run_id is not None:
            out["run_id"] = np.asarray(self.run_id, dtype=str)
        if self.frame_id is not None:
            out["frame_id"] = np.asarray(self.frame_id, dtype=np.int64)
        if self.split is not None:
            out["split"] = np.asarray(self.split, dtype=str)
        if self.time is not None:
            out["time"] = np.asarray(self.time, dtype=np.float64)
        return out

    @classmethod
    def from_arrays(cls, data: Mapping[str, Any]) -> "RecordTable":
        get = lambda k, f: None if k not in data else [f(v) for v in np.asarray(data[k]).tolist()]  # noqa: E731
        return cls(record_id=get("record_id", str), run_id=get("run_id", str), frame_id=get("frame_id", int),
                   split=get("split", str), time=get("time", float))

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {"records": len(self)}
        if self.run_id is not None:
            runs = self.groups("run_id")
            out["runs"] = len(runs)
            out["records_per_run"] = {"min": min(map(len, runs.values())), "max": max(map(len, runs.values()))}
        if self.split is not None:
            out["splits"] = {s: self.split.count(s) for s in sorted(set(self.split))}
        return out


@dataclass
class Validity:
    """Source measurement validity. ``unknown`` means the source supplies no validity information: no mask is invented
    and the values are not described as individually verified measurements. ``provided`` carries a (N, H, W) bool mask
    (True = the source marks the value valid)."""

    status: str = "unknown"
    mask: np.ndarray | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if self.status not in VALIDITY_STATUSES:
            raise MeasurementContractError(f"validity status must be one of {VALIDITY_STATUSES}, got {self.status!r}")
        if self.status == "unknown" and self.mask is not None:
            raise MeasurementContractError("validity 'unknown' must not carry a mask; use status='provided' with the source's mask")
        if self.status == "provided":
            if self.mask is None:
                raise MeasurementContractError("validity 'provided' needs the source's (N, H, W) boolean mask")
            m = np.asarray(self.mask)
            if m.dtype != bool:
                raise MeasurementContractError("a validity mask must be boolean (True = marked valid by the source)")
            self.mask = m

    def describe(self) -> dict[str, Any]:
        out = {"status": self.status, "note": self.note}
        if self.mask is not None:
            out["valid_fraction"] = float(np.mean(self.mask))
        return out


# ----------------------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------------------


def _bool_array(a: Any, name: str) -> np.ndarray:
    arr = np.asarray(a)
    if arr.dtype == bool:
        return arr
    if arr.dtype.kind in "iuf" and np.isfinite(arr).all() and np.isin(arr, (0, 1)).all():
        return arr.astype(bool)
    raise MeasurementContractError(f"{name} must be boolean (or exactly 0/1); got dtype {arr.dtype}")


def _json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=str)


def _read_npz(path: str | Path, role: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    target = Path(path)
    if target.suffix.lower() != ".npz":
        raise MeasurementContractError(f"measurement files are .npz packages with a 'schema' entry, got {target.name!r}")
    with np.load(target, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    if "schema" not in arrays:
        raise MeasurementContractError(f"{target.name} has no 'schema' entry; bare arrays without declared channels and grid are not accepted")
    schema = json.loads(str(arrays.pop("schema")))
    if schema.get("schema_version") != SCHEMA_VERSION:
        raise MeasurementContractError(f"{target.name}: schema {schema.get('schema_version')!r} is not {SCHEMA_VERSION!r}")
    if schema.get("role") != role:
        raise MeasurementContractError(f"{target.name} holds a {schema.get('role')!r} package, expected {role!r} "
                                       "(prediction inputs and evaluation references are separate files)")
    return arrays, schema


def _write_npz(path: str | Path, arrays: Mapping[str, np.ndarray], schema: Mapping[str, Any]) -> Path:
    target = Path(path)
    if target.suffix.lower() != ".npz":
        raise MeasurementContractError("measurement packages are written as .npz")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    np.savez_compressed(target, schema=np.asarray(_json(dict(schema))), **arrays)
    return target


# ----------------------------------------------------------------------------------------------------------------------
# prediction inputs
# ----------------------------------------------------------------------------------------------------------------------


@dataclass
class MeasurementInputs:
    """Everything a predictor may see (see the module docstring for shapes)."""

    values: np.ndarray
    available: np.ndarray
    channels: Sequence[Any]
    grid: GridSpec
    records: RecordTable
    domain: np.ndarray | None = None
    validity: Validity = field(default_factory=Validity)
    provenance: dict[str, Any] = field(default_factory=dict)
    observation: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.channels = channels_of(self.channels)
        if not isinstance(self.grid, GridSpec):
            self.grid = GridSpec.from_dict(self.grid) if isinstance(self.grid, Mapping) else GridSpec(shape=tuple(self.grid))
        if not isinstance(self.records, RecordTable):
            raise MeasurementContractError("records must be a RecordTable")
        vals = np.asarray(self.values)
        if vals.ndim == 3 and len(self.channels) == 1:
            vals = vals[..., None]
        if vals.ndim != 4:
            raise MeasurementContractError(f"values must be (N, H, W, C) channels-last, got shape {vals.shape}")
        if vals.dtype.kind not in "f":
            raise MeasurementContractError(f"values must be floating point, got dtype {vals.dtype}")
        n, h, w, c = vals.shape
        if (h, w) != self.grid.shape:
            raise MeasurementContractError(f"values grid {h}x{w} differs from the declared grid {self.grid.shape}")
        if c != len(self.channels):
            raise MeasurementContractError(f"values have {c} channel(s) but {len(self.channels)} channel name(s) were declared "
                                           f"({[ch.name for ch in self.channels]}); a channel layout is never guessed")
        avail = _bool_array(self.available, "available")
        if avail.shape == (n, h, w, 1):
            avail = avail[..., 0]
        if avail.shape != (n, h, w):
            raise MeasurementContractError(f"available must be (N, H, W) = {(n, h, w)}, got {avail.shape}")
        if len(self.records) != n:
            raise MeasurementContractError(f"the record table has {len(self.records)} records but values have {n}")
        used = vals[avail]
        if not np.isfinite(used).all():
            bad = int((~np.isfinite(used)).any(axis=-1).sum())
            raise MeasurementContractError(f"{bad} available location(s) carry non-finite values; mark them unavailable or "
                                           "supply finite values (non-finite inputs are never passed to a predictor)")
        if self.domain is not None:
            dom = _bool_array(self.domain, "domain")
            if dom.shape != (h, w):
                raise MeasurementContractError(f"domain must be (H, W) = {(h, w)}, got {dom.shape}")
            outside = avail & ~dom[None]
            if outside.any():
                raise MeasurementContractError(f"{int(outside.sum())} available location(s) lie outside the declared domain")
            self.domain = dom
        if self.validity.mask is not None and self.validity.mask.shape != (n, h, w):
            raise MeasurementContractError(f"validity mask must be (N, H, W) = {(n, h, w)}")
        self.values = np.where(avail[..., None], vals, np.nan).astype(np.float32)
        self.available = avail
        k = self.locations_per_record
        if (k == 0).any():
            raise MeasurementContractError(f"{int((k == 0).sum())} record(s) have no available location")
        declared = self.observation.get("locations_per_record")
        if declared is not None and not np.all(k == int(declared)):
            raise MeasurementContractError(f"the observation declares {int(declared)} locations per record but the availability "
                                           f"mask holds {int(k.min())}..{int(k.max())}; counts must match exactly")

    # counts -----------------------------------------------------------------------------------------------------------
    @property
    def n_records(self) -> int:
        return int(self.values.shape[0])

    @property
    def locations_per_record(self) -> np.ndarray:
        return self.available.reshape(self.available.shape[0], -1).sum(axis=1)

    @property
    def readings_per_record(self) -> np.ndarray:
        """Scalar readings = locations x channels (every channel is read at every available location)."""
        return self.locations_per_record * len(self.channels)

    def summary(self) -> dict[str, Any]:
        k = self.locations_per_record
        return {"role": ROLE_INPUTS, "records": self.records.summary(), "channels": [c.to_dict() for c in self.channels],
                "grid": self.grid.to_dict(), "locations_per_record": {"min": int(k.min()), "max": int(k.max())},
                "scalar_readings_per_record": {"min": int(k.min()) * len(self.channels), "max": int(k.max()) * len(self.channels)},
                "domain_cells": None if self.domain is None else int(self.domain.sum()), "validity": self.validity.describe(),
                "observation": dict(self.observation), "provenance": dict(self.provenance), "sha256": self.sha256()}

    def sha256(self) -> str:
        """Content hash of what a predictor can see: available values, the availability mask, channels, grid, ids."""
        h = hashlib.sha256()
        h.update(_json({"channels": [c.name for c in self.channels], "grid": self.grid.to_dict(), "ids": self.records.record_id}).encode())
        h.update(np.ascontiguousarray(self.available).tobytes())
        h.update(np.ascontiguousarray(self.values[self.available]).tobytes())
        if self.domain is not None:
            h.update(np.ascontiguousarray(self.domain).tobytes())
        return h.hexdigest()

    def subset(self, index: Sequence[int]) -> "MeasurementInputs":
        idx = list(index)
        val = self.validity if self.validity.mask is None else Validity("provided", self.validity.mask[idx], self.validity.note)
        return MeasurementInputs(values=self.values[idx], available=self.available[idx], channels=self.channels, grid=self.grid,
                                 records=self.records.subset(idx), domain=self.domain, validity=val, provenance=dict(self.provenance),
                                 observation=dict(self.observation))

    # files ------------------------------------------------------------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        arrays = {"values": self.values, "available": self.available, **self.records.arrays()}
        if self.domain is not None:
            arrays["domain"] = self.domain
        if self.validity.mask is not None:
            arrays["validity"] = self.validity.mask
        schema = {"schema_version": SCHEMA_VERSION, "role": ROLE_INPUTS, "layout": "channels_last",
                  "available_semantics": "True = all channels at this grid location are given to the predictor; not a validity mask",
                  "channels": [c.to_dict() for c in self.channels], "grid": self.grid.to_dict(),
                  "validity": {"status": self.validity.status, "note": self.validity.note},
                  "provenance": self.provenance, "observation": self.observation}
        return _write_npz(path, arrays, schema)

    @classmethod
    def load(cls, path: str | Path) -> "MeasurementInputs":
        arrays, schema = _read_npz(path, ROLE_INPUTS)
        allowed = {"values", "available", "domain", "validity", "record_id", "run_id", "frame_id", "split", "time"}
        unknown = set(arrays) - allowed
        if unknown:
            raise MeasurementContractError(f"undeclared arrays in an inputs package: {sorted(unknown)} "
                                           "(reference values belong in a separate evaluation-reference file)")
        v = schema.get("validity") or {}
        validity = Validity(v.get("status", "unknown"), arrays.get("validity"), v.get("note", ""))
        return cls(values=arrays["values"], available=arrays["available"], channels=schema["channels"],
                   grid=GridSpec.from_dict(schema["grid"]), records=RecordTable.from_arrays(arrays), domain=arrays.get("domain"),
                   validity=validity, provenance=schema.get("provenance") or {}, observation=schema.get("observation") or {})


# ----------------------------------------------------------------------------------------------------------------------
# evaluation reference
# ----------------------------------------------------------------------------------------------------------------------


@dataclass
class EvaluationReference:
    """Reference values for scoring, kept apart from the prediction inputs.

    ``scoring_support``   the declared evaluation region, (H, W) or (N, H, W) bool. It must be fixed independently of the
                          test references (for example from training statistics) and is described in
                          ``support_provenance``. It is not the availability mask.
    ``reference_type``    what the values are, e.g. "processed PIV velocity, invalid vectors interpolated by the source".
    """

    values: np.ndarray
    channels: Sequence[Any]
    grid: GridSpec
    records: RecordTable
    scoring_support: np.ndarray
    support_provenance: dict[str, Any] = field(default_factory=dict)
    validity: Validity = field(default_factory=Validity)
    reference_type: str = "unspecified"
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.channels = channels_of(self.channels)
        if not isinstance(self.grid, GridSpec):
            self.grid = GridSpec.from_dict(self.grid) if isinstance(self.grid, Mapping) else GridSpec(shape=tuple(self.grid))
        vals = np.asarray(self.values)
        if vals.ndim == 3 and len(self.channels) == 1:
            vals = vals[..., None]
        if vals.ndim != 4 or vals.dtype.kind != "f":
            raise MeasurementContractError(f"reference values must be floating (N, H, W, C), got {vals.shape} {vals.dtype}")
        n, h, w, c = vals.shape
        if (h, w) != self.grid.shape or c != len(self.channels):
            raise MeasurementContractError(f"reference shape {vals.shape} does not match the grid {self.grid.shape} and "
                                           f"{len(self.channels)} channel(s)")
        if len(self.records) != n:
            raise MeasurementContractError(f"the record table has {len(self.records)} records but reference values have {n}")
        sup = _bool_array(self.scoring_support, "scoring_support")
        if sup.shape not in ((h, w), (n, h, w)):
            raise MeasurementContractError(f"scoring_support must be (H, W) or (N, H, W), got {sup.shape}")
        if not sup.any():
            raise MeasurementContractError("scoring_support is empty")
        full = np.broadcast_to(sup, (n, h, w))
        if not np.isfinite(vals[full]).all():
            raise MeasurementContractError("reference values are non-finite inside the declared scoring support")
        if self.validity.mask is not None and self.validity.mask.shape != (n, h, w):
            raise MeasurementContractError(f"validity mask must be (N, H, W) = {(n, h, w)}")
        self.values = vals
        self.scoring_support = sup

    def support_for(self, k: int) -> np.ndarray:
        return self.scoring_support if self.scoring_support.ndim == 2 else self.scoring_support[k]

    def summary(self) -> dict[str, Any]:
        cells = int(self.scoring_support.sum()) if self.scoring_support.ndim == 2 else None
        return {"role": ROLE_REFERENCE, "records": self.records.summary(), "channels": [c.to_dict() for c in self.channels],
                "grid": self.grid.to_dict(), "scoring_support_cells": cells, "support_provenance": dict(self.support_provenance),
                "validity": self.validity.describe(), "reference_type": self.reference_type, "provenance": dict(self.provenance)}

    def subset(self, index: Sequence[int]) -> "EvaluationReference":
        idx = list(index)
        sup = self.scoring_support if self.scoring_support.ndim == 2 else self.scoring_support[idx]
        val = self.validity if self.validity.mask is None else Validity("provided", self.validity.mask[idx], self.validity.note)
        return EvaluationReference(values=self.values[idx], channels=self.channels, grid=self.grid, records=self.records.subset(idx),
                                   scoring_support=sup, support_provenance=dict(self.support_provenance), validity=val,
                                   reference_type=self.reference_type, provenance=dict(self.provenance))

    def save(self, path: str | Path) -> Path:
        arrays = {"values": self.values, "scoring_support": self.scoring_support, **self.records.arrays()}
        if self.validity.mask is not None:
            arrays["validity"] = self.validity.mask
        schema = {"schema_version": SCHEMA_VERSION, "role": ROLE_REFERENCE, "layout": "channels_last",
                  "channels": [c.to_dict() for c in self.channels], "grid": self.grid.to_dict(),
                  "validity": {"status": self.validity.status, "note": self.validity.note}, "reference_type": self.reference_type,
                  "support_provenance": self.support_provenance, "provenance": self.provenance}
        return _write_npz(path, arrays, schema)

    @classmethod
    def load(cls, path: str | Path) -> "EvaluationReference":
        arrays, schema = _read_npz(path, ROLE_REFERENCE)
        allowed = {"values", "scoring_support", "validity", "record_id", "run_id", "frame_id", "split", "time"}
        unknown = set(arrays) - allowed
        if unknown:
            raise MeasurementContractError(f"undeclared arrays in a reference package: {sorted(unknown)}")
        v = schema.get("validity") or {}
        return cls(values=arrays["values"], channels=schema["channels"], grid=GridSpec.from_dict(schema["grid"]),
                   records=RecordTable.from_arrays(arrays), scoring_support=arrays["scoring_support"],
                   support_provenance=schema.get("support_provenance") or {},
                   validity=Validity(v.get("status", "unknown"), arrays.get("validity"), v.get("note", "")),
                   reference_type=str(schema.get("reference_type", "unspecified")), provenance=schema.get("provenance") or {})


# ----------------------------------------------------------------------------------------------------------------------
# predictions
# ----------------------------------------------------------------------------------------------------------------------


@dataclass
class MeasurementPrediction:
    """Predicted fields in physical units for the records of a :class:`MeasurementInputs`.

    ``defined`` marks where the predictor returns values ((H, W) or (N, H, W)); elsewhere the values are NaN (e.g. a
    reconstruction fitted on a domain). ``available`` is the availability mask of the inputs that produced the
    prediction (part of the prediction inputs, needed to separate observed from hidden locations when scoring).
    ``provenance['reference_used']`` is always False: predictions are made without any reference."""

    values: np.ndarray
    defined: np.ndarray
    available: np.ndarray
    channels: Sequence[Any]
    grid: GridSpec
    records: RecordTable
    predictor: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.channels = channels_of(self.channels)
        vals = np.asarray(self.values)
        n, h, w, c = vals.shape
        if (h, w) != self.grid.shape or c != len(self.channels) or len(self.records) != n:
            raise MeasurementContractError("prediction arrays do not match the grid, channels and records")
        self.defined = _bool_array(self.defined, "defined")
        self.available = _bool_array(self.available, "available")

    def defined_for(self, k: int) -> np.ndarray:
        return self.defined if self.defined.ndim == 2 else self.defined[k]

    def summary(self) -> dict[str, Any]:
        return {"role": ROLE_PREDICTION, "records": self.records.summary(), "channels": [c.to_dict() for c in self.channels],
                "grid": self.grid.to_dict(), "defined_cells": int(self.defined.sum()) if self.defined.ndim == 2 else None,
                "finite_on_defined": bool(np.isfinite(self.values[np.broadcast_to(self.defined, self.values.shape[:3])]).all()),
                "predictor": self.predictor, "provenance": self.provenance}

    def save(self, path: str | Path) -> Path:
        arrays = {"values": self.values, "defined": self.defined, "available": self.available, **self.records.arrays()}
        schema = {"schema_version": SCHEMA_VERSION, "role": ROLE_PREDICTION, "layout": "channels_last",
                  "channels": [c.to_dict() for c in self.channels], "grid": self.grid.to_dict(), "predictor": self.predictor,
                  "provenance": self.provenance}
        return _write_npz(path, arrays, schema)

    @classmethod
    def load(cls, path: str | Path) -> "MeasurementPrediction":
        arrays, schema = _read_npz(path, ROLE_PREDICTION)
        return cls(values=arrays["values"], defined=arrays["defined"], available=arrays["available"], channels=schema["channels"],
                   grid=GridSpec.from_dict(schema["grid"]), records=RecordTable.from_arrays(arrays),
                   predictor=schema.get("predictor") or {}, provenance=schema.get("provenance") or {})


def load_inputs(path: str | Path) -> MeasurementInputs:
    return MeasurementInputs.load(path)


def load_reference(path: str | Path) -> EvaluationReference:
    return EvaluationReference.load(path)


def load_prediction(path: str | Path) -> MeasurementPrediction:
    return MeasurementPrediction.load(path)


__all__ = ["Channel", "EvaluationReference", "GridSpec", "MeasurementContractError", "MeasurementInputs", "MeasurementPrediction",
           "RecordTable", "SCHEMA_VERSION", "Validity", "channels_of", "load_inputs", "load_prediction", "load_reference"]
