"""Predictors for measurement inputs: a trained PyTorch field model with a frozen per-channel normaliser, and the
covariance-weighted linear reconstruction of the October revision. Both take a :class:`MeasurementInputs` and return
physical-unit fields; neither can receive a reference.

Compatibility is checked before any computation (:func:`check_compatibility`): channel names and order, the grid
shape, the domain the predictor was built for, and the presence of a frozen normalisation artifact. A mismatch raises
:class:`IncompatibleInputs` naming what would be needed (an adapter that maps the data onto the expected channels and
grid, or a model trained for them). Accepting a new dataset through this interface does not show that a model trained
elsewhere generalises to it; that is a separate, empirical question.

Normalisation: statistics are frozen artifacts (typically training-set means and standard deviations stored with a
checkpoint). They are never recomputed from the inputs being predicted; :class:`ChannelNormaliser` has no method that
fits on test data.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .contract import Channel, MeasurementContractError, MeasurementInputs, channels_of

ENCODINGS = ("zero_fill", "nearest_fill")


class IncompatibleInputs(MeasurementContractError):
    """The inputs do not match what the predictor was built for."""


@dataclass(frozen=True)
class ChannelNormaliser:
    """Frozen per-channel affine normalisation x_n = (x - mean[c]) / std[c].

    ``source`` documents where the statistics come from (e.g. "training split of <dataset>, stored in <checkpoint>").
    There is deliberately no constructor that fits on the inputs of a prediction."""

    mean: tuple[float, ...]
    std: tuple[float, ...]
    source: str

    def __post_init__(self) -> None:
        mean = tuple(float(v) for v in self.mean)
        std = tuple(float(v) for v in self.std)
        if len(mean) != len(std) or not mean:
            raise MeasurementContractError("normaliser mean and std need one entry per channel")
        if not all(np.isfinite(mean)) or not all(np.isfinite(std)) or min(std) <= 0:
            raise MeasurementContractError("normaliser statistics must be finite with positive std")
        if not str(self.source).strip():
            raise MeasurementContractError("a normaliser must state where its statistics come from (source)")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", std)

    @classmethod
    def from_mapping(cls, d: Mapping[str, Any], source: str) -> "ChannelNormaliser":
        """Read {'mu': [...], 'sigma': [...]} or {'mean': [...], 'std': [...]} stored with a model artifact."""
        mean = d.get("mean", d.get("mu"))
        std = d.get("std", d.get("sigma"))
        if mean is None or std is None:
            raise MeasurementContractError("normaliser mapping needs 'mean'/'std' (or 'mu'/'sigma')")
        return cls(tuple(mean), tuple(std), source)

    @classmethod
    def from_training_fields(cls, fields: np.ndarray, source: str) -> "ChannelNormaliser":
        """Global per-channel mean / std of TRAINING fields (N, H, W, C). For fitting a new model only; a prediction never
        calls this."""
        x = np.asarray(fields)
        return cls(tuple(float(x[..., c].mean()) for c in range(x.shape[-1])), tuple(float(x[..., c].std()) for c in range(x.shape[-1])), source)

    def describe(self) -> dict[str, Any]:
        return {"mean": list(self.mean), "std": list(self.std), "source": self.source, "fitted_on_prediction_inputs": False}


class FieldPredictor:
    """Base class: ``predict_fields(inputs) -> (values (N, H, W, C) float32, defined (H, W) bool)``."""

    kind = "abstract"

    def __init__(self, channels: Sequence[Any], grid_shape: Sequence[int], domain: np.ndarray | None, provenance: Mapping[str, Any] | None = None):
        self.channels = channels_of(channels)
        self.grid_shape = tuple(int(v) for v in grid_shape)
        self.domain = None if domain is None else np.asarray(domain, dtype=bool)
        if self.domain is not None and self.domain.shape != self.grid_shape:
            raise MeasurementContractError("predictor domain shape differs from its grid shape")
        self.provenance = dict(provenance or {})

    def describe(self) -> dict[str, Any]:
        return {"kind": self.kind, "channels": [c.to_dict() for c in self.channels], "grid_shape": list(self.grid_shape),
                "domain_cells": None if self.domain is None else int(self.domain.sum()), "provenance": self.provenance}

    def predict_fields(self, inputs: MeasurementInputs) -> tuple[np.ndarray, np.ndarray]:  # pragma: no cover - interface
        raise NotImplementedError


def check_compatibility(predictor: FieldPredictor, inputs: MeasurementInputs) -> None:
    """Raise :class:`IncompatibleInputs` unless channels, grid and domain match what the predictor was built for."""
    problems = []
    want = [c.name for c in predictor.channels]
    got = [c.name for c in inputs.channels]
    if want != got:
        problems.append(f"channels {got} differ from the predictor's {want} (names and order must match; map the data with an "
                        "adapter or use a model trained on these channels)")
    want_units = [c.unit for c in predictor.channels]
    got_units = [c.unit for c in inputs.channels]
    if want == got and want_units != got_units and "unspecified" not in want_units + got_units:
        problems.append(f"channel units {got_units} differ from the predictor's {want_units}")
    if tuple(inputs.grid.shape) != predictor.grid_shape:
        problems.append(f"grid {tuple(inputs.grid.shape)} differs from the predictor's {predictor.grid_shape} (this predictor "
                        "does not resample; supply data on its grid or a model built for this grid)")
    if not problems and predictor.domain is not None:
        outside = inputs.available & ~predictor.domain[None]
        if outside.any():
            problems.append(f"{int(outside.sum())} available location(s) lie outside the region the predictor was built for")
    if problems:
        raise IncompatibleInputs("; ".join(problems))


# ----------------------------------------------------------------------------------------------------------------------
# PyTorch field models
# ----------------------------------------------------------------------------------------------------------------------


ARCHITECTURES: dict[str, dict[str, Any]] = {}


def register_architecture(name: str, builder: Callable[[], Any], *, channels: Sequence[Any], encoding: str, geometry: str | None,
                          description: str) -> None:
    """Register a model builder for :func:`load_torch_predictor`. ``geometry`` documents the meaning of the model's
    geometry input channel (None = the model takes none)."""
    if encoding not in ENCODINGS:
        raise ValueError(f"encoding must be one of {ENCODINGS}")
    ARCHITECTURES[name] = {"builder": builder, "channels": channels_of(channels), "encoding": encoding, "geometry": geometry,
                           "description": description}


class TorchFieldPredictor(FieldPredictor):
    """A trained 2-D field model ``model(observations, mask=..., geometry=...)`` working on normalised channels.

    Input construction for one record (all in float32, as in the training code of the October revision and REV-REAL):
    normalise the available values with the frozen normaliser; ``zero_fill`` keeps zeros at unavailable locations,
    ``nearest_fill`` copies to every location the normalised values of its nearest available location (grid-index
    distance, ties to the smallest flat index; :func:`pdeobs.revision.fill.nearest_index`). The availability mask is
    passed as one channel; ``geometry`` (H, W), if the model takes one, is passed as declared (``geometry_semantics``).
    The output is denormalised to physical units."""

    kind = "torch_field_model"

    def __init__(self, model: Any, *, channels: Sequence[Any], grid_shape: Sequence[int], normaliser: ChannelNormaliser, encoding: str,
                 geometry: np.ndarray | None = None, geometry_semantics: str | None = None, periodic: bool = False,
                 device: str = "cpu", batch_size: int = 32, domain: np.ndarray | None = None, provenance: Mapping[str, Any] | None = None,
                 fft: str = "native"):
        super().__init__(channels, grid_shape, domain, provenance)
        if encoding not in ENCODINGS:
            raise ValueError(f"encoding must be one of {ENCODINGS}")
        if fft not in ("native", "cufft_compat"):
            raise ValueError("fft must be 'native' or 'cufft_compat' (CPU replay of an FNO trained on NVIDIA GPUs; see pdeobs.revision.fftcompat)")
        self.fft = fft
        if not isinstance(normaliser, ChannelNormaliser):
            raise MeasurementContractError("a TorchFieldPredictor needs a frozen ChannelNormaliser artifact")
        if len(normaliser.mean) != len(self.channels):
            raise MeasurementContractError("normaliser has a different number of channels than the model")
        if geometry is not None:
            geometry = np.asarray(geometry, dtype=np.float32)
            if geometry.shape != self.grid_shape:
                raise MeasurementContractError("geometry must be (H, W) on the predictor grid")
            if not geometry_semantics:
                raise MeasurementContractError("state what the geometry channel means (geometry_semantics)")
        self.model = model
        self.normaliser = normaliser
        self.encoding = encoding
        self.geometry = geometry
        self.geometry_semantics = geometry_semantics
        self.periodic = bool(periodic)
        self.device = device
        self.batch_size = int(batch_size)

    def describe(self) -> dict[str, Any]:
        out = super().describe()
        out.update({"encoding": self.encoding, "normaliser": self.normaliser.describe(), "geometry_semantics": self.geometry_semantics,
                    "periodic": self.periodic, "batch_size": self.batch_size, "device": str(self.device), "fft": self.fft,
                    "parameters": int(sum(p.numel() for p in self.model.parameters()))})
        return out

    def _fill_index(self, available: np.ndarray) -> np.ndarray:
        from ..revision.fill import nearest_index
        return np.stack([nearest_index(a, self.periodic).reshape(-1) for a in available]).astype(np.int64)

    def predict_fields(self, inputs: MeasurementInputs) -> tuple[np.ndarray, np.ndarray]:
        import contextlib
        check_compatibility(self, inputs)
        if self.fft == "cufft_compat":
            from ..revision.fftcompat import cufft_c2r_on_cpu
            context = cufft_c2r_on_cpu()
        else:
            context = contextlib.nullcontext()
        with context:
            return self._predict(inputs)

    def _predict(self, inputs: MeasurementInputs) -> tuple[np.ndarray, np.ndarray]:
        import torch
        dev = torch.device(self.device)
        self.model.to(dev)
        self.model.eval()
        mu = torch.as_tensor(self.normaliser.mean, dtype=torch.float32, device=dev)[None, :, None, None]
        sg = torch.as_tensor(self.normaliser.std, dtype=torch.float32, device=dev)[None, :, None, None]
        h, w = self.grid_shape
        n = inputs.n_records
        x_all = np.ascontiguousarray(np.moveaxis(np.where(inputs.available[..., None], inputs.values, 0.0).astype(np.float32), -1, 1))  # (N, C, H, W)
        geom = None if self.geometry is None else torch.as_tensor(self.geometry, device=dev)[None, None]
        out = []
        with torch.no_grad():
            for s in range(0, n, self.batch_size):
                e = min(n, s + self.batch_size)
                b = torch.as_tensor(x_all[s:e], device=dev)
                bn = (b - mu) / sg
                m = torch.as_tensor(inputs.available[s:e], device=dev, dtype=torch.float32)[:, None]
                if self.encoding == "zero_fill":
                    inp = bn * m
                else:
                    idx = torch.as_tensor(self._fill_index(inputs.available[s:e]), device=dev)
                    flat = bn.flatten(2)
                    inp = torch.gather(flat, 2, idx[:, None, :].expand(-1, flat.shape[1], -1)).view(bn.shape)
                kwargs = {"mask": m}
                if geom is not None:
                    kwargs["geometry"] = geom.expand(e - s, -1, -1, -1)
                pred = self.model(inp, **kwargs) * sg + mu
                out.append(pred.detach().cpu().numpy())
        values = np.moveaxis(np.concatenate(out, axis=0), 1, -1).astype(np.float32)
        if values.shape != (n, h, w, len(self.channels)):
            raise MeasurementContractError(f"model output {values.shape} does not match the declared channels / grid")
        return values, np.ones((h, w), dtype=bool)


def load_torch_predictor(architecture: str, checkpoint: str, *, geometry: np.ndarray | None = None, domain: np.ndarray | None = None,
                         grid_shape: Sequence[int], state_key: str | None = "model", normaliser_key: str = "norm",
                         normaliser: ChannelNormaliser | None = None, device: str = "cpu", batch_size: int = 32,
                         fft: str = "native") -> TorchFieldPredictor:
    """Build a registered architecture and load its weights and frozen normaliser from a checkpoint file. ``fft='cufft_compat'``
    reproduces on a CPU the inverse FFT of NVIDIA GPUs for FNO checkpoints trained there (``pdeobs.revision.fftcompat``)."""
    import torch
    if architecture not in ARCHITECTURES:
        raise IncompatibleInputs(f"unknown architecture {architecture!r}; registered: {sorted(ARCHITECTURES)} "
                                 "(register a builder with register_architecture)")
    spec = ARCHITECTURES[architecture]
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload[state_key] if (state_key and isinstance(payload, Mapping) and state_key in payload) else payload
    model = spec["builder"]()
    model.load_state_dict(state)
    if normaliser is None:
        if not (isinstance(payload, Mapping) and normaliser_key in payload):
            raise MeasurementContractError(f"checkpoint {checkpoint} stores no normaliser under {normaliser_key!r}; pass the frozen "
                                           "training normaliser explicitly (never fit it on the inputs)")
        normaliser = ChannelNormaliser.from_mapping(payload[normaliser_key], source=f"stored with checkpoint {checkpoint} [{normaliser_key}]")
    if spec["geometry"] is not None and geometry is None:
        raise IncompatibleInputs(f"architecture {architecture!r} takes a geometry channel ({spec['geometry']}); supply it")
    with open(checkpoint, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    meta = {k: payload.get(k) for k in ("method", "protocol", "seed", "epoch") if isinstance(payload, Mapping) and k in payload}
    return TorchFieldPredictor(model, channels=spec["channels"], grid_shape=grid_shape, normaliser=normaliser, encoding=spec["encoding"],
                               geometry=geometry, geometry_semantics=spec["geometry"], device=device, batch_size=batch_size, domain=domain,
                               fft=fft, provenance={"architecture": architecture, "description": spec["description"], "checkpoint": str(checkpoint),
                                                    "checkpoint_sha256": digest, "checkpoint_meta": meta})


# ----------------------------------------------------------------------------------------------------------------------
# covariance-weighted reconstruction
# ----------------------------------------------------------------------------------------------------------------------


class CovarianceFieldPredictor(FieldPredictor):
    """Gaussian conditional mean of :class:`pdeobs.revision.covariance.CovarianceReconstructor` on a domain.

    Vector layout: the C channels stacked channel-major over the domain cells in flat (row-major) order, i.e.
    [ch0 at domain cells, ch1 at domain cells, ...]; an available location contributes all C channels. The prediction
    is defined on the domain only (NaN elsewhere). ``reg`` is a dimensionless ridge chosen on validation data."""

    kind = "covariance_reconstruction"

    def __init__(self, reconstructor: Any, *, channels: Sequence[Any], grid_shape: Sequence[int], domain: np.ndarray, reg: float,
                 provenance: Mapping[str, Any] | None = None):
        super().__init__(channels, grid_shape, domain, provenance)
        if self.domain is None:
            raise MeasurementContractError("a covariance predictor needs the domain it was fitted on")
        self.idx = np.flatnonzero(self.domain.ravel())
        d = len(self.idx) * len(self.channels)
        if reconstructor.mu is None or reconstructor.mu.shape != (d,):
            raise MeasurementContractError(f"the reconstructor was fitted on vectors of length {None if reconstructor.mu is None else reconstructor.mu.shape}, "
                                           f"expected {d} = domain cells x channels")
        self.rec = reconstructor
        self.reg = float(reg)
        self.pos = -np.ones(int(np.prod(self.grid_shape)), dtype=np.int64)
        self.pos[self.idx] = np.arange(len(self.idx))

    def describe(self) -> dict[str, Any]:
        out = super().describe()
        out.update({"rank": int(self.rec.U.shape[1]), "reg": self.reg, "vector_layout": "channel-major over domain cells"})
        return out

    def vectorise(self, fields: np.ndarray) -> np.ndarray:
        """(N, H, W, C) -> (N, C * domain cells), channel-major."""
        f = np.asarray(fields)
        n = f.shape[0]
        return np.concatenate([f[..., c].reshape(n, -1)[:, self.idx] for c in range(f.shape[-1])], axis=1).astype(np.float64)

    def predict_fields(self, inputs: MeasurementInputs) -> tuple[np.ndarray, np.ndarray]:
        check_compatibility(self, inputs)
        n = inputs.n_records
        h, w = self.grid_shape
        nc = len(self.channels)
        d = len(self.idx)
        out = np.full((n, h * w, nc), np.nan, dtype=np.float64)
        for k in range(n):
            cells = np.flatnonzero(inputs.available[k].ravel())
            q = self.pos[cells]
            m = np.zeros(nc * d, dtype=bool)
            for c in range(nc):
                m[q + c * d] = True
            z = np.concatenate([inputs.values[k].reshape(-1, nc)[cells, c].astype(np.float64) for c in range(nc)])
            full = self.rec.predict(z, m, reg=self.reg)
            for c in range(nc):
                out[k, self.idx, c] = full[c * d:(c + 1) * d]
        return out.reshape(n, h, w, nc), self.domain.copy()  # float64, as computed (no rounding of the reconstruction)

    def save(self, path: str) -> str:
        """Store the fitted reconstruction (mean, modes, eigenvalues, domain, channels, reg, provenance) as .npz."""
        np.savez(path, mu=self.rec.mu, U=self.rec.U, lam=self.rec.lam, domain=self.domain,
                 meta=np.asarray(json.dumps({"channels": [c.to_dict() for c in self.channels], "grid_shape": list(self.grid_shape),
                                             "reg": self.reg, "rank": int(self.rec.U.shape[1]), "provenance": self.provenance}, default=str)))
        return path

    @classmethod
    def load(cls, path: str) -> "CovarianceFieldPredictor":
        from ..revision.covariance import CovarianceReconstructor
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(str(d["meta"]))
            rec = CovarianceReconstructor(rank=int(meta["rank"]))
            rec.mu, rec.U, rec.lam = d["mu"], d["U"], d["lam"]
            domain = d["domain"]
        return cls(rec, channels=[Channel.from_any(c) for c in meta["channels"]], grid_shape=meta["grid_shape"], domain=domain,
                   reg=float(meta["reg"]), provenance=dict(meta.get("provenance") or {}, artifact=str(path)))


def fit_covariance(training_fields: np.ndarray, *, channels: Sequence[Any], domain: np.ndarray, reg: float, rank: int = 2048,
                   provenance: Mapping[str, Any] | None = None) -> CovarianceFieldPredictor:
    """Fit the reconstruction on COMPLETE TRAINING fields (N, H, W, C) restricted to ``domain``. ``reg`` must come from a
    validation-split selection (``CovarianceReconstructor.select_reg``), never from test data."""
    from ..revision.covariance import CovarianceReconstructor
    f = np.asarray(training_fields)
    if f.ndim != 4:
        raise MeasurementContractError("training fields must be (N, H, W, C)")
    dom = np.asarray(domain, dtype=bool)
    idx = np.flatnonzero(dom.ravel())
    X = np.concatenate([f[..., c].reshape(len(f), -1)[:, idx] for c in range(f.shape[-1])], axis=1).astype(np.float64)
    rec = CovarianceReconstructor(rank=int(rank)).fit(X)
    return CovarianceFieldPredictor(rec, channels=channels, grid_shape=f.shape[1:3], domain=dom, reg=reg,
                                    provenance=dict(provenance or {}, fitted_on_records=int(len(f)), rank_requested=int(rank)))


__all__ = ["ARCHITECTURES", "ChannelNormaliser", "CovarianceFieldPredictor", "ENCODINGS", "FieldPredictor", "IncompatibleInputs",
           "TorchFieldPredictor", "check_compatibility", "fit_covariance", "load_torch_predictor", "register_architecture"]
