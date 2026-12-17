"""Target-free forecast predictors of :mod:`pdeobs.bench` (the bench contract for the forecasting components of part B):
inputs are observed values of frame 0 only, :func:`predict` has no target argument, its output records
``reference_used: False`` and the inputs digest, and a score exists only after :func:`pdeobs.bench.score` with separately
supplied targets (scorer ``pf5_joint_h3``, the PF5 / FC5 arithmetic).

Inputs:
  2-D paper families  :func:`paper_inputs` -> :class:`pdeobs.bench.FieldInputs` (task forecast, horizon 3, float32 values,
                      exact for the float32 paper data; NaN where not observed) with the frozen paper view masks
  KS (1-D)            :func:`~.ks1d.inputs` -> :class:`~.ks1d.Inputs1D` (float64, grid kind periodic_1d)
Targets: :func:`paper_targets` / :func:`~.ks1d.targets` -> :class:`pdeobs.bench.Targets` (N, 3, *grid, 1), task forecast.

Predictions keep float64 (the campaign scored float64 rollouts and de-normalised network outputs; the generic
``pdeobs.bench.predict`` casts to float32 and is therefore not used here). Hidden entries reach the methods as zeros: the
campaign code multiplied hidden values by the zero mask or never indexed them, so the zero fill reproduces its products.

Record order is part of some methods: the 2-D solver chooses its substep count per batch of 32 records and the 1-D solver
per batch of 512 (largest |u| and coefficient of the batch); the pf5 numbers are reproduced with the campaign order (the
test rows of ``d``) and full blocks. Every predictor carries its card: bench key, component, method status, permissions,
cohort, seed semantics, sources.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np

from . import common as C
from . import data as DA
from . import encoders as E
from . import ks1d as KS
from . import neural1d as N1
from . import pdefind as PF

# bench key -> (component, method status, permissions, cohort, label, seed semantics)
METHODS: dict[str, dict[str, Any]] = {
    "method:pdefind_hybrid": {"component": "F01", "method_status": "qualified", "permissions": ("P-FCST", "P-FCST+u0"), "cohort": C.COHORT_PF5,
                              "label": "Hybrid: PDE-FIND discovery + encoder + closed-form refinement + rollout with the frozen policy",
                              "seeds": "encoder seed: three encoder trainings on ONE deterministic discovery fit and frozen policy"},
    "method:pdefind_cov_discovered": {"component": "F01", "method_status": "qualified", "permissions": ("P-FCST",), "cohort": C.COHORT_PF5,
                                      "label": "Covariance init + discovered dynamics (frozen policy)", "seeds": "deterministic"},
    "method:fno1d_ks": {"component": "F02", "method_status": "qualified", "permissions": ("P-FCST",), "cohort": C.COHORT_PF5,
                        "label": "FNO1d (width 64, modes 16, 4 layers) on the KS mixture", "seeds": "training seed"},
    "method:deeponet1d_ks": {"component": "F03", "method_status": "qualified", "permissions": ("P-FCST",), "cohort": C.COHORT_PF5,
                             "label": "DeepONet1d on the KS mixture", "seeds": "training seed"},
    "method:cno1d_ks": {"component": "F04", "method_status": "unqualified", "permissions": ("P-FCST",), "cohort": C.COHORT_X5,
                        "label": "CompactCNO1d, native-1D labelled adaptation; FAILED its pre-declared fit gate (E-0010: 0.1168 > 0.1)",
                        "seeds": "training seed (no formal seed exists: refused by the gate)"},
    "method:latent_linear": {"component": "F07", "method_status": "reference", "permissions": ("P-FCST",), "cohort": C.COHORT_PF5,
                             "label": "Covariance init + latent linear dynamics (pf5 linear_ref)", "seeds": "deterministic"},
    "method:retrieval_traj": {"component": "F08", "method_status": "reference", "permissions": ("P-FCST",), "cohort": C.COHORT_PF5,
                              "label": "Retrieval of training trajectories (observation only)", "seeds": "deterministic"},
    "method:persistence_cov": {"component": "F09", "method_status": "reference", "permissions": ("P-FCST",), "cohort": C.COHORT_PF5,
                               "label": "Persistence (covariance-filled u0 held)", "seeds": "deterministic"},
    "method:fullstate_control": {"component": "F06", "method_status": "reference", "permissions": ("P-FCST", "P-FCST+u0"), "cohort": C.COHORT_X5,
                                 "label": "Supervision control: frozen PF5 encoder + refinement u0_hat -> full-state FNO",
                                 "seeds": "pipeline seed s = PF5 encoder seed s + full-state FNO seed s"},
    "method:fullstate_control_cov": {"component": "F06", "method_status": "reference", "permissions": ("P-FCST",), "cohort": C.COHORT_X5,
                                     "label": "Control variant: covariance u0 -> full-state FNO", "seeds": "full-state FNO seed"},
    "method:fno_ar": {"component": "F02", "method_status": "qualified", "permissions": ("P-FCST",), "cohort": C.COHORT_PF5,
                      "label": "2-D FNO rollout trained on MXR3 (campaign checkpoint, replayed through the public classes)",
                      "seeds": "training seed"},
    "diag:true_u0_fullstate": {"component": "F10", "method_status": "privileged_diagnostic", "permissions": ("P-ORACLE",), "cohort": C.COHORT_X5,
                               "label": "True complete u0 -> full-state FNO", "seeds": "full-state FNO seed"},
    "diag:true_u0_discovered": {"component": "F10", "method_status": "privileged_diagnostic", "permissions": ("P-ORACLE",), "cohort": C.COHORT_PF5,
                                "label": "True complete u0 -> discovered dynamics (frozen policy)", "seeds": "deterministic"},
    "diag:true_equation_true_params": {"component": "F10", "method_status": "privileged_diagnostic", "permissions": ("P-ORACLE", "P-PARAM"),
                                       "cohort": C.COHORT_PF5, "label": "Estimated u0 -> true equation and true per-record parameters",
                                       "seeds": "encoder seed (encoder init) / deterministic (covariance init)"},
    "diag:enc_mxr3fno_ones": {"component": "F10", "method_status": "privileged_diagnostic", "permissions": ("P-FCST", "P-FCST+u0"), "cohort": C.COHORT_X5,
                              "label": "Zero-training diagnostic: u0_hat -> PF5 MXR3 FNO with an all-ones mask (ordinary information; never ranked)",
                              "seeds": "pipeline seed s = PF5 encoder seed s + PF5 FNO seed s"},
}


def method_card(key: str) -> dict:
    k = str(key).strip().lower()
    if k not in METHODS:
        raise KeyError("%r is not a part-B forecast key; keys: %s" % (key, sorted(METHODS)))
    return dict(METHODS[k], key=k)


@dataclass
class ForecastPredictor:
    """``fn(u0 zero-filled (N, *grid) float64, available (N, *grid) bool, context) -> (N, 3, *grid) float64``."""

    key: str
    fn: Callable[[np.ndarray, np.ndarray, list], np.ndarray]
    grid_dim: int
    card: dict = field(default_factory=dict)
    requires_full_observation: bool = False

    def describe(self) -> dict:
        c = method_card(self.key)
        return {"name": self.key, **{k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()}, **self.card}


def _as_arrays(inputs) -> tuple[np.ndarray, np.ndarray, int]:
    from ..inputs import BenchContractError, FieldInputs
    if isinstance(inputs, KS.Inputs1D):
        return inputs.zero_filled(), inputs.available, 1
    if isinstance(inputs, FieldInputs):
        if inputs.task != "forecast" or int(inputs.horizon) != 3:
            raise BenchContractError("forecast predictors take forecast inputs with horizon 3")
        if inputs.values.shape[-1] != 1:
            raise BenchContractError("the forecast families have a scalar state (one channel)")
        return inputs.zero_filled()[..., 0].astype(np.float64), inputs.available, 2
    raise BenchContractError("predict takes FieldInputs (2-D forecast) or Inputs1D (KS); targets are never accepted")


def predict(predictor: ForecastPredictor, inputs):
    """Target-free forecast: (N, 3, *grid, 1) float64 :class:`pdeobs.bench.Prediction` with reference_used False."""
    from ..inputs import BenchContractError, Prediction
    u0, avail, dim = _as_arrays(inputs)
    if dim != predictor.grid_dim:
        raise BenchContractError("%s is a %d-D method; the inputs are %d-D" % (predictor.key, predictor.grid_dim, dim))
    if predictor.requires_full_observation and not bool(avail.all()):
        raise BenchContractError("%s is a privileged diagnostic that needs the complete u0 (every site observed)" % predictor.key)
    t0 = time.perf_counter()
    ctx = [dict(c) for c in (inputs.context or [])] or [{"sample_id": i} for i in inputs.ids]
    out = np.asarray(predictor.fn(u0, avail.copy(), ctx))
    want = (len(inputs.ids), 3) + tuple(u0.shape[1:])
    if out.shape != want:
        raise BenchContractError("%s: prediction shape %s != expected %s" % (predictor.key, out.shape, want))
    if out.dtype.kind != "f":
        raise BenchContractError("%s: prediction dtype %s is not floating point" % (predictor.key, out.dtype))
    prov = {"reference_used": False, "inputs_sha256": inputs.sha256(), "observation": inputs.observation, "perturbation": inputs.perturbation,
            "inputs_provenance": inputs.provenance, "seconds": round(time.perf_counter() - t0, 4), "dtype": "float64 (campaign arithmetic)"}
    return Prediction(values=out.astype(np.float64)[..., None], ids=list(inputs.ids), available=avail, task="forecast", predictor=predictor.describe(),
                      provenance=prov)


# ------------------------------------------------------------------------------------------------------- 2-D inputs / targets
def _rows_of(d, part):
    if isinstance(part, str):
        key = {"test": "test", "train": "train", "dev_train": "dev_train", "dev_val": "dev_val", "validation": "dev_val"}.get(part)
        if key is None:
            from ..data import PopulationError
            raise PopulationError("parts of the paper forecast data: train, test, dev_train, dev_val (validation = dev_val)")
        return np.asarray(d[key]), part
    return np.asarray(part), "rows"


def paper_inputs(d, part="test", view: str = "R50"):
    """Target-free FieldInputs of a 2-D family under a frozen paper view: frame 0 at the view's cells (the campaign masks,
    reb/overlap.py:130-141), task forecast, horizon 3, periodic grid. The context carries the sample ids only."""
    from ..inputs import FieldInputs
    from ..observe import observation
    rows, label = _rows_of(d, part)
    m = DA.view_masks(d, rows, view)
    u0 = np.asarray(d["traj"][rows, 0], dtype=np.float32)
    ids = [str(d["metas"][int(i)]["sample_id"]) for i in rows]
    spec = observation("paper:%s" % view)
    return FieldInputs(values=np.where(m, u0, np.nan)[..., None], available=m, ids=ids, pde=d["family"], task="forecast", horizon=3, periodic=True,
                       observation=dict(spec.to_dict(), mask_rule="derive_seed(20260804, 'mask', sample_id, protocol) (reb/overlap.py view_masks)"),
                       context=[{"sample_id": i} for i in ids],
                       provenance={"dataset": "paper:%s" % d["family"], "part": label, "split_receipt": {k: (d.get("receipt") or {}).get(k)
                                                                                                         for k in ("test_sample_ids_sha256", "seed")}})


def paper_targets(d, part="test"):
    """Frames 1-3 of the records as Targets (N, 3, H, W, 1) float32 (the scorer upcasts exactly), task forecast."""
    from ..inputs import Targets
    rows, label = _rows_of(d, part)
    ids = [str(d["metas"][int(i)]["sample_id"]) for i in rows]
    return Targets(values=np.asarray(d["traj"][rows, 1:4], dtype=np.float32)[..., None], ids=ids, task="forecast",
                   provenance={"dataset": "paper:%s" % d["family"], "part": label, "frames": [1, 2, 3]})


# ------------------------------------------------------------------------------------------------------- constructors
def _dyn(d) -> dict:
    """The part of the data dictionary the dynamics need (dim, dt, family, grid shape); no field values."""
    return {"family": d["family"], "dim": d["dim"], "dt": d["dt"], "traj": np.empty((0, 0) + tuple(d["traj"].shape[2:]))}


def hybrid(d, disc_dir, family_dir, seed: int, device: str = "cpu", *, threads: int | None = None) -> ForecastPredictor:
    """method:pdefind_hybrid of one encoder seed from stored (or new) artefacts: discovery (support, prior), the frozen
    policy, the final encoder of ``seed`` with its frozen tau2."""
    disc = PF.load_discovery(disc_dir)
    policy = C.read_json(f"{family_dir}/policy.json")
    enc = E.load_encoder(f"{family_dir}/encoder_final_s{int(seed)}.pt", device)
    dyn = _dyn(d)
    solver = PF.solver_of(dyn, device, threads)
    shape = d["traj"].shape[2:]

    def fn(u0, avail, ctx):
        u1 = E.estimate_u0(enc, u0, avail, shape, device)
        return PF.policy_forecast(dyn, solver, u1, disc["support"], disc["centres"], disc["weights"], policy, avail, u0)
    return ForecastPredictor("method:pdefind_hybrid", fn, d["dim"], {"seed": int(seed), "support": disc["support"], "policy": policy["chosen"],
                                                                    "encoder_sha256": enc["file_sha256"], "inputs": disc["files"]})


def cov_discovered(d, disc_dir, family_dir, view: str, device: str = "cpu", *, threads: int | None = None) -> ForecastPredictor:
    """method:pdefind_cov_discovered for one view: the train-fitted covariance initial state (ridge chosen on development
    records of the view) + the discovered dynamics with the frozen policy."""
    disc = PF.load_discovery(disc_dir)
    policy = C.read_json(f"{family_dir}/policy.json")
    reg, sel = DA.select_cov_reg(d, view)
    dyn = _dyn(d)
    solver = PF.solver_of(dyn, device, threads)

    def fn(u0, avail, ctx):
        u1, _, _ = DA.cov_init(d, d["train"], np.arange(len(avail)), view, reg_fixed=reg, values=u0, masks=avail)
        return PF.policy_forecast(dyn, solver, u1, disc["support"], disc["centres"], disc["weights"], policy, avail, u0)
    return ForecastPredictor("method:pdefind_cov_discovered", fn, d["dim"], {"view": view, "cov_reg": reg, "support": disc["support"],
                                                                            "policy": policy["chosen"], "inputs": disc["files"]})


def references(d, view: str) -> dict:
    """method:latent_linear, method:retrieval_traj and method:persistence_cov for one view (fitted on training and
    development records with the campaign's choices)."""
    from .baselines import FittedReferences
    fr = FittedReferences(d, view)
    out = {}
    for key, name in (("method:latent_linear", "latent_linear"), ("method:retrieval_traj", "retrieval_traj"), ("method:persistence_cov", "persistence_cov")):
        out[key] = ForecastPredictor(key, (lambda nm: (lambda u0, avail, ctx: fr.forecast(nm, u0, avail)))(name), d["dim"],
                                     {"view": view, "selection": {"cov_reg": fr.selection["cov_reg"], "linear": list(fr.selection["linear"]),
                                                                  "retrieval": list(fr.selection["retrieval"])}})
    return out


def neural1d(model: dict, method: str, device: str = "cpu", *, choice: dict | None = None) -> ForecastPredictor:
    """method:fno1d_ks / deeponet1d_ks / cno1d_ks of a loaded network (:func:`~.neural1d.load_model`). A CNO1d predictor is
    refused unless ``choice`` records a passed gate: the stored choice failed (E-0010), so no qualified CNO1d exists."""
    key = N1.METHOD_KEYS[method]
    if method == "cno1d":
        N1.require_qualified(choice or {"qualification": dict(N1.CNO1D_GATE_E0010["qualification"])}, method=key)

    def fn(u0, avail, ctx):
        return N1.predict(model, u0, avail, device)
    return ForecastPredictor(key, fn, 1, {"model_sha256": model.get("file_sha256")})


def fullstate_control_ks(encoder: dict, control: dict, device: str = "cpu") -> ForecastPredictor:
    """method:fullstate_control (KS): encoder + refinement u0_hat -> full-state FNO1d fed on the full layout."""
    def fn(u0, avail, ctx):
        uh = E.estimate_u0(encoder, u0, avail, u0.shape[1:], device)
        return N1.predict(control, uh, np.ones(uh.shape, dtype=bool), device)
    return ForecastPredictor("method:fullstate_control", fn, 1, {"encoder_sha256": encoder.get("file_sha256"), "control_sha256": control.get("file_sha256")})


def enc_mxr3fno_ones_ks(encoder: dict, pf5_fno: dict, device: str = "cpu") -> ForecastPredictor:
    """diag:enc_mxr3fno_ones (KS): the same u0_hat -> the pf5 MXR3 FNO1d with an all-ones mask (never ranked)."""
    def fn(u0, avail, ctx):
        uh = E.estimate_u0(encoder, u0, avail, u0.shape[1:], device)
        return N1.predict(pf5_fno, uh, np.ones(uh.shape, dtype=bool), device)
    return ForecastPredictor("diag:enc_mxr3fno_ones", fn, 1, {"encoder_sha256": encoder.get("file_sha256"), "fno_sha256": pf5_fno.get("file_sha256")})


def true_u0_fullstate_ks(control: dict, device: str = "cpu") -> ForecastPredictor:
    """diag:true_u0_fullstate (KS): the complete true u0 -> full-state FNO1d; needs every site observed (privileged)."""
    def fn(u0, avail, ctx):
        return N1.predict(control, u0, avail, device)
    return ForecastPredictor("diag:true_u0_fullstate", fn, 1, {"control_sha256": control.get("file_sha256")}, requires_full_observation=True)


def true_u0_discovered(d, disc_dir, family_dir, device: str = "cpu", *, threads: int | None = None) -> ForecastPredictor:
    """diag:true_u0_discovered: the complete true u0 -> the discovered dynamics with the frozen policy (privileged input)."""
    disc = PF.load_discovery(disc_dir)
    policy = C.read_json(f"{family_dir}/policy.json")
    dyn = _dyn(d)
    solver = PF.solver_of(dyn, device, threads)

    def fn(u0, avail, ctx):
        return PF.policy_forecast(dyn, solver, u0, disc["support"], disc["centres"], disc["weights"], policy, avail, u0)
    return ForecastPredictor("diag:true_u0_discovered", fn, d["dim"], {"support": disc["support"], "policy": policy["chosen"]},
                             requires_full_observation=True)


def true_equation_true_params(d, init: ForecastPredictor | None, regimes: Mapping[str, str], device: str = "cpu", *, encoder: dict | None = None,
                              threads: int | None = None) -> ForecastPredictor:
    """diag:true_equation_true_params: an estimated u0 (``encoder`` + refinement, or the complete u0 when ``encoder`` is None
    and the inputs are complete) rolled out with the generator equation and the record's TRUE parameters. ``regimes``
    ({sample id: regime}) is the privileged information, supplied explicitly and recorded on the card (P-ORACLE, P-PARAM)."""
    from . import solvers1d as L1
    from . import solvers2d as L2
    dyn = _dyn(d)
    solver = PF.solver_of(dyn, device, threads)
    shape = d["traj"].shape[2:]

    def fn(u0, avail, ctx):
        ids = [str(c.get("sample_id")) for c in ctx]
        if d["dim"] == 1:
            sup, cf = L1.true_support()
            coef = np.tile(cf, (len(ids), 1))
        else:
            tt = [L2.true_terms(d["family"], {"regime": regimes[i]}) for i in ids]
            sup = list(tt[0].keys())
            coef = np.array([[t[k] for k in sup] for t in tt], dtype=np.float64)
        u_init = E.estimate_u0(encoder, u0, avail, shape, device) if encoder is not None else u0
        return PF.roll(dyn, solver, u_init, sup, coef)
    return ForecastPredictor("diag:true_equation_true_params", fn, d["dim"], {"privileged_inputs": "true per-record parameters (regime)",
                                                                             "init": "encoder_refine" if encoder is not None else "true_u0"},
                             requires_full_observation=encoder is None)


def fno_ar_campaign(checkpoint, geometry: np.ndarray, device: str = "cpu") -> ForecastPredictor:
    """method:fno_ar (2-D): a campaign FNO checkpoint (PF5 MXR3 run) replayed through AutoregressiveModel(CompactFNO2d) with the
    zero-filled masked input, the mask and the geometry channel; CPU inference uses the cuFFT-compatible inverse FFT.
    ``geometry``: (G, H, W) shared by every record, or (N, G, H, W) in input order."""
    from . import control as CT
    model, info = CT.load_campaign_fno(checkpoint, device)
    fft, label = CT.fft_guard(device)

    def fn(u0, avail, ctx):
        g = np.asarray(geometry, dtype=np.float32)
        g = np.broadcast_to(g[None], (len(u0),) + g.shape) if g.ndim == 3 else g
        with fft():
            return CT.predict_ar(model, u0, g, avail, device)
    return ForecastPredictor("method:fno_ar", fn, 2, {"checkpoint_sha256": info["checkpoint_sha256"], "architecture": info["architecture"], "fft": label})


def fullstate_control_2d(encoder: dict, x5c_checkpoint, geometry: np.ndarray, device: str = "cpu") -> ForecastPredictor:
    """method:fullstate_control (2-D): encoder + refinement u0_hat -> the X5C full-state FNO on the full layout."""
    from . import control as CT
    model, info = CT.load_campaign_fno(x5c_checkpoint, device)
    fft, label = CT.fft_guard(device)

    def fn(u0, avail, ctx):
        uh = E.estimate_u0(encoder, u0, avail, u0.shape[1:], device)
        g = np.asarray(geometry, dtype=np.float32)
        g = np.broadcast_to(g[None], (len(u0),) + g.shape) if g.ndim == 3 else g
        with fft():
            return CT.predict_ar(model, uh, g, None, device)
    return ForecastPredictor("method:fullstate_control", fn, 2, {"encoder_sha256": encoder.get("file_sha256"), "x5c_checkpoint_sha256": info["checkpoint_sha256"],
                                                                "fft": label})


__all__ = ["ForecastPredictor", "METHODS", "cov_discovered", "enc_mxr3fno_ones_ks", "fno_ar_campaign", "fullstate_control_2d", "fullstate_control_ks",
           "hybrid", "method_card", "neural1d", "paper_inputs", "paper_targets", "predict", "references", "true_equation_true_params",
           "true_u0_discovered", "true_u0_fullstate_ks"]
