"""Target-free prediction inputs, separately held targets and predictions (schemas ``pdeobs-bench-inputs/1``,
``pdeobs-bench-targets/1``, ``pdeobs-bench-prediction/1``), in the style of :mod:`pdeobs.measurements`.

``FieldInputs``  what a predictor may see: the observed values of the input state (NaN where not available; noise, when
                 declared, already on the visible values), the availability mask, record and parent ids, the grid, the
                 task (recovery / forecast and the horizon), the observation operator and perturbation. Never a target.
``Targets``      the reference fields of the same records, kept in a separate object and file; ``predict`` never takes one.
``Prediction``   predicted fields with ``provenance['reference_used'] = False`` and the SHA-256 of the inputs.

Arrays are channels-last: inputs (N, H, W, C); recovery targets / predictions (N, H, W, C); forecast targets /
predictions (N, T, H, W, C) with T the horizon (frames 1..T).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SCHEMA = "pdeobs-bench/1"
ROLE_INPUTS = "pdeobs-bench-inputs/1"
ROLE_TARGETS = "pdeobs-bench-targets/1"
ROLE_PREDICTION = "pdeobs-bench-prediction/1"


class BenchContractError(ValueError):
    """Arrays or metadata that do not satisfy the bench input / target / prediction contract."""


def _ids(ids: Sequence[Any], n: int, what: str) -> list[str]:
    out = [str(i) for i in ids]
    if len(out) != n:
        raise BenchContractError(f"{what}: {len(out)} ids for {n} records")
    if len(set(out)) != len(out) or any(not i for i in out):
        raise BenchContractError(f"{what}: record ids must be unique and non-empty")
    return out


def _write(path: str | Path, role: str, arrays: Mapping[str, np.ndarray], meta: Mapping[str, Any]) -> Path:
    target = Path(path)
    if target.suffix.lower() != ".npz":
        raise BenchContractError("bench packages are .npz files")
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, schema=np.asarray(json.dumps({"schema": SCHEMA, "role": role, **meta}, sort_keys=True, default=str)), **arrays)
    return target


def _read(path: str | Path, role: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(Path(path), allow_pickle=False) as d:
        arrays = {k: d[k] for k in d.files}
    if "schema" not in arrays:
        raise BenchContractError(f"{path}: no schema entry")
    meta = json.loads(str(arrays.pop("schema")))
    if meta.get("role") != role:
        raise BenchContractError(f"{path} holds a {meta.get('role')!r} package, expected {role!r} (inputs, targets and predictions are separate files)")
    return arrays, meta


@dataclass
class FieldInputs:
    values: np.ndarray
    available: np.ndarray
    ids: Sequence[str]
    parent_ids: Sequence[str] | None = None
    pde: str = ""
    task: str = "recovery"
    horizon: int = 0
    periodic: bool = False
    observation: dict[str, Any] = field(default_factory=dict)
    perturbation: dict[str, Any] = field(default_factory=dict)
    context: list[dict[str, Any]] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        v = np.asarray(self.values)
        if v.ndim == 3:
            v = v[..., None]
        if v.ndim != 4 or v.dtype.kind != "f":
            raise BenchContractError(f"inputs must be floating (N, H, W, C), got {v.shape} {v.dtype}")
        a = np.asarray(self.available)
        if a.dtype != bool:
            raise BenchContractError("available must be boolean")
        if a.shape != v.shape[:3]:
            raise BenchContractError(f"available {a.shape} does not match the values {v.shape[:3]}")
        if self.task not in ("recovery", "forecast"):
            raise BenchContractError("task must be recovery or forecast")
        if self.task == "forecast" and int(self.horizon) < 1:
            raise BenchContractError("a forecast input declares its horizon (number of target frames)")
        if not np.isfinite(v[a]).all():
            raise BenchContractError("non-finite values at available locations")
        self.values = np.where(a[..., None], v, np.nan).astype(np.float32)
        self.available = a
        self.ids = _ids(self.ids, v.shape[0], "inputs")
        if self.parent_ids is not None:
            self.parent_ids = [str(p) for p in self.parent_ids]
            if len(self.parent_ids) != len(self.ids):
                raise BenchContractError("parent_ids must match the records")
        if (a.reshape(len(a), -1).sum(1) == 0).any():
            raise BenchContractError("a record without any available location")

    def __len__(self) -> int:
        return len(self.ids)

    def zero_filled(self) -> np.ndarray:
        return np.where(self.available[..., None], self.values, 0.0).astype(np.float32)

    def nearest_filled(self) -> np.ndarray:
        """Nearest-observation fill (pdeobs.revision.fill.nearest_index; torus distance on periodic grids)."""
        from ..revision.fill import nearest_index
        out = np.empty_like(self.values)
        z = self.zero_filled()
        for i in range(len(self.ids)):
            idx = nearest_index(self.available[i], bool(self.periodic))
            h, w, c = z[i].shape
            out[i] = z[i].reshape(h * w, c)[idx.ravel()].reshape(h, w, c)
        return out

    def sha256(self) -> str:
        h = hashlib.sha256()
        h.update(json.dumps({"ids": list(self.ids), "task": self.task, "horizon": int(self.horizon), "observation": self.observation},
                            sort_keys=True, default=str).encode())
        h.update(np.ascontiguousarray(self.available).tobytes())
        h.update(np.ascontiguousarray(self.values[self.available]).tobytes())
        return h.hexdigest()

    def summary(self) -> dict[str, Any]:
        k = self.available.reshape(len(self.ids), -1).sum(1)
        return {"role": ROLE_INPUTS, "records": len(self.ids), "grid": list(self.values.shape[1:3]), "channels": int(self.values.shape[-1]),
                "task": self.task, "horizon": int(self.horizon), "locations_per_record": {"min": int(k.min()), "max": int(k.max())},
                "observation": self.observation, "perturbation": self.perturbation, "sha256": self.sha256()}

    def save(self, path: str | Path) -> Path:
        arrays = {"values": self.values, "available": self.available, "ids": np.asarray(self.ids, dtype=str)}
        if self.parent_ids is not None:
            arrays["parent_ids"] = np.asarray(self.parent_ids, dtype=str)
        meta = {"pde": self.pde, "task": self.task, "horizon": int(self.horizon), "periodic": bool(self.periodic), "observation": self.observation,
                "perturbation": self.perturbation, "context": self.context, "provenance": self.provenance}
        return _write(path, ROLE_INPUTS, arrays, meta)

    @classmethod
    def load(cls, path: str | Path) -> "FieldInputs":
        a, m = _read(path, ROLE_INPUTS)
        extra = set(a) - {"values", "available", "ids", "parent_ids"}
        if extra:
            raise BenchContractError(f"undeclared arrays in an inputs package: {sorted(extra)} (targets belong in a separate file)")
        return cls(values=a["values"], available=a["available"], ids=a["ids"].tolist(),
                   parent_ids=a["parent_ids"].tolist() if "parent_ids" in a else None, pde=m.get("pde", ""), task=m.get("task", "recovery"),
                   horizon=int(m.get("horizon", 0)), periodic=bool(m.get("periodic", False)), observation=m.get("observation") or {},
                   perturbation=m.get("perturbation") or {}, context=m.get("context") or [], provenance=m.get("provenance") or {})


@dataclass
class Targets:
    values: np.ndarray
    ids: Sequence[str]
    task: str = "recovery"
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        v = np.asarray(self.values)
        if v.dtype.kind != "f" or v.ndim < 3:
            raise BenchContractError(f"targets must be floating arrays with a leading record axis, got {v.shape} {v.dtype}")
        self.values = v
        self.ids = _ids(self.ids, v.shape[0], "targets")

    def __len__(self) -> int:
        return len(self.ids)

    def save(self, path: str | Path) -> Path:
        return _write(path, ROLE_TARGETS, {"values": self.values, "ids": np.asarray(self.ids, dtype=str)},
                      {"task": self.task, "provenance": self.provenance})

    @classmethod
    def load(cls, path: str | Path) -> "Targets":
        a, m = _read(path, ROLE_TARGETS)
        return cls(values=a["values"], ids=a["ids"].tolist(), task=m.get("task", "recovery"), provenance=m.get("provenance") or {})


@dataclass
class Prediction:
    values: np.ndarray
    ids: Sequence[str]
    available: np.ndarray | None = None
    task: str = "recovery"
    predictor: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        v = np.asarray(self.values)
        if v.dtype.kind != "f":
            raise BenchContractError("predictions must be floating point")
        self.values = v
        self.ids = _ids(self.ids, v.shape[0], "prediction")
        if self.available is not None:
            self.available = np.asarray(self.available, dtype=bool)

    def save(self, path: str | Path) -> Path:
        arrays = {"values": self.values, "ids": np.asarray(self.ids, dtype=str)}
        if self.available is not None:
            arrays["available"] = self.available
        return _write(path, ROLE_PREDICTION, arrays, {"task": self.task, "predictor": self.predictor, "provenance": self.provenance})

    @classmethod
    def load(cls, path: str | Path) -> "Prediction":
        a, m = _read(path, ROLE_PREDICTION)
        return cls(values=a["values"], ids=a["ids"].tolist(), available=a.get("available"), task=m.get("task", "recovery"),
                   predictor=m.get("predictor") or {}, provenance=m.get("provenance") or {})


# ---------------------------------------------------------------------------------------------------------------- from data
CONTEXT_KEYS = ("sample_id", "parent_id", "dataset_id", "split", "pde", "boundary", "setting", "state_representation", "resolution", "T",
                "view", "stored_frame_indices", "stored_time_values", "mask_id", "mask_parent_id", "mask_contract", "observation_count",
                "observation_ratio")


def inputs(records, spec, *, perturbation=None, horizon: int | None = None) -> FieldInputs:
    """Target-free inputs of a V2 / RPB record set under one test layout (``v2:`` namespace), with the declared noise on
    the visible values. The per-record context holds the task keys only (reproduce/october/score_method.py), never the
    target, the generating parameters, the parent seed or the regime."""
    from ..revision.data import apply_layout
    from .noise import add_visible_noise, seed_of
    from .observe import observation
    spec = observation(spec) if isinstance(spec, str) else spec
    if spec.namespace != "v2":
        raise BenchContractError(f"{spec.key}: bench.inputs builds V2 / RPB test layouts (v2:); paper views go through pdeobs.api, "
                                 "measured data through pdeobs.measurements, mixtures and augmentations are training-only")
    ds = records.handle
    if ds is None or not hasattr(ds, "layout_fn"):
        raise BenchContractError("inputs() needs a V2 / RPB record set from bench.data.dataset")
    apply_layout(ds, spec.name, pde=records.pde, rep=int(spec.params.get("rep", 0)))
    saved_fill, ds.fill = ds.fill, None                     # raw values; a fill is the predictor's input representation
    noise = getattr(perturbation, "noise", None)
    vals, avail, ctx = [], [], []
    try:
        for i in range(len(ds)):
            item = ds[i]
            md = dict(item.get("metadata") or {})
            obs = np.asarray(item["observations"], dtype=np.float32)
            m = np.asarray(item["mask"]) > 0.5
            frame = obs.reshape(-1, *obs.shape[-3:])[0]
            m2 = m.reshape(-1, *m.shape[-3:])[0][..., 0]
            if noise is not None:
                if noise.s_train is None:
                    raise BenchContractError("noise needs the frozen s_train of the slice (bench.noise.read_noise_scale)")
                sd = float(noise.level) * float(noise.s_train)
                frame = add_visible_noise(frame, m2, sd, seed_of(noise.rule, records.pde, str(md.get("sample_id")), spec.name, noise.level,
                                                                 noise.realization))
            vals.append(np.where(m2[..., None], frame, np.nan))
            avail.append(m2)
            ctx.append({k: md[k] for k in CONTEXT_KEYS if k in md})
            del item
    finally:
        ds.fill = saved_fill
    task = records.task
    hz = int(horizon if horizon is not None else (3 if task == "forecast" else 0))
    pert = {} if perturbation is None else perturbation.to_dict()
    return FieldInputs(values=np.stack(vals), available=np.stack(avail), ids=list(records.ids), parent_ids=list(records.parent_ids),
                       pde=records.pde, task=task, horizon=hz, periodic=records.pde not in ("poisson", "darcy", "helmholtz"),
                       observation=spec.to_dict(), perturbation=pert, context=ctx,
                       provenance={"dataset": records.key, "part": records.part, "receipt": records.receipt})


def targets(records) -> Targets:
    """The reference fields of a V2 / RPB record set (a separate object; never passed to a predictor). Values are kept as
    the stored float32; the rev8k_strict_v1 scorer upcasts them to float64 (the October arithmetic) unless told otherwise."""
    ds = records.handle
    vals = []
    for i in range(len(ds)):
        vals.append(np.asarray(ds[i]["target"], dtype=np.float32))
    return Targets(values=np.stack(vals), ids=list(records.ids), task=records.task,
                   provenance={"dataset": records.key, "part": records.part, "receipt": records.receipt})


__all__ = ["BenchContractError", "CONTEXT_KEYS", "FieldInputs", "Prediction", "ROLE_INPUTS", "ROLE_PREDICTION", "ROLE_TARGETS", "SCHEMA",
           "Targets", "inputs", "targets"]
