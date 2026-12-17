"""Health checks and the failure policy (component T09; study FAIL-AUDIT, every training cohort, X5-ST5).

Three layers, each a verbatim port of the code that judged the stored runs:

  training health   the pathology monitors of :class:`pdeobs.training.Trainer` as a replay on recorded values
                    (:class:`HealthMonitor`): sustained loss spike, constant-output collapse, sustained large gradient,
                    non-finite loss / gradients / parameters, insufficient validation improvement; the health policy
                    off | record | fail. The thresholds are the fields of :class:`pdeobs.training.TrainingConfig` (read, not
                    copied; the TrainingConfig validation is reused).
  completion gate   the campaign's acceptance of a finished training (:func:`completion_gate`): every epoch run, the
                    expected optimizer steps, no health event, finite losses; else ``failed_gate`` (kept, never retried
                    silently, never replaced).
  pathology flags   the descriptive detectors of the STATIC-5 aggregate (:func:`detect`): input-independent output,
                    near-constant output, own-view error >= 1, own-view error above the training-mean reference; flagged
                    runs stay as finite poor results in every table.

Failure policy (:data:`FAILURE_POLICY`): a failure is kept and counted, never replaced, imputed, clipped or dropped. A
non-finite per-record value is counted and makes the full-population mean undefined (``None``); a finite-subset value is
reported only as a labelled diagnostic (:func:`population_stats`). :class:`FailureLedger` holds the failure rows in the
STATIC-5 layout.

Sources (own code; read only; sha256 of the files read for this port, line ranges of that file):
  src/pdeobs/training.py (this repository)
      sha256 48d421a1729852261b0992db5cbaab764926b862d77e61a8f6bfe249e9a3400d
      TrainingConfig health fields 75-84 and their validation 168-185; the loss window and counters 635-638;
      _record_health_event 654-660; _record_health_warning 662-667; _check_loss_spike 669-686; run_epoch: non-finite losses
      757-770, batch-scope spike 771-774, output-std collapse 776-790, gradients 792-829 (non-finite 799-803, the warning
      windows 805-829), post-clip 832-836, optimizer step 841, parameters 844-850, last_epoch_health 864-880; fit:
      epoch-scope spike 889-890, insufficient validation improvement 945-953.
      The campaign stack copy (experiments/supp-20261001/stack/pdeobs/training.py, sha256
      9d7758ddafa973dddafbeab7c03fdd32b9ca94da771cf6e2f78189340d17cb59, the file pinned in the S-MIX5 receipts) differs
      from this file only in the module docstring and in _forward (target-free inference): every health line is identical
      (its line numbers are 4 lower after line 517).
  experiments/supp-20261001/code/supp/train.py (October campaign trainer)
      sha256 208cb43198e4c7905464e41d8426c3330d111cd63934ab575b63c7346261d744
      epoch-scope loss spike in fit_slice 191-192; the history row 193-203; the completion gate 483-500 (expected steps
      ceil(draws per epoch / batch) x epochs; health.json / completion.json fields 489-498).
  experiments/expansion-20261110/code/rex/static5.py (STATIC-5 aggregate)
      sha256 a2d1d23bba6b9d52a71666aa89c11b19424fe321244b5207e82b81871c904736
      VIEWS_V2 / VIEWS_RPB 65-66; INVARIANCE_TOL / NEAR_CONSTANT_REL 91-92; SETTINGS views 94-111; KNOWN_PATHOLOGIES 171-184;
      protocol / own_views 194-203; completeness and pathology_detectors text 1158-1168; _stats 1317-1328; failure rows
      1363-1370; detect 1266-1296 and its use 1601-1620 (train-mean reference = the mean of the classical train_mean
      vector of the view).
Nothing here trains or reads data; every function is a pure function of recorded values. Tier P (verbatim port).
"""
from __future__ import annotations

import json
import math
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

HEALTH_VERSION = "pdeobs-bench-health/1"

SOURCES = {
    "src/pdeobs/training.py": {"sha256": "48d421a1729852261b0992db5cbaab764926b862d77e61a8f6bfe249e9a3400d",
                               "lines": "75-84, 168-185, 635-638, 654-686, 757-850, 864-880, 889-890, 945-953",
                               "campaign_stack_copy_sha256": "9d7758ddafa973dddafbeab7c03fdd32b9ca94da771cf6e2f78189340d17cb59"},
    "supp/train.py": {"sha256": "208cb43198e4c7905464e41d8426c3330d111cd63934ab575b63c7346261d744", "lines": "191-203, 483-500"},
    "rex/static5.py": {"sha256": "a2d1d23bba6b9d52a71666aa89c11b19424fe321244b5207e82b81871c904736",
                       "lines": "65-66, 91-111, 171-184, 194-203, 1158-1168, 1266-1296, 1317-1328, 1363-1370, 1601-1620"},
}

# ---------------------------------------------------------------------------------------------------------------- constants
# src/pdeobs/training.py:635 (the trailing loss window) and :780 (the target-std floor of the collapse monitor)
LOSS_WINDOW = 20
TARGET_STD_FLOOR = 1.0e-12
# the TrainingConfig fields that drive the health monitors (training.py:64, 75-84)
THRESHOLD_FIELDS = ("health_policy", "loss_spike_ratio", "loss_spike_consecutive_windows", "loss_spike_scope", "gradient_norm_warning",
                    "gradient_warning_consecutive_windows", "gradient_warning_fatal", "output_std_ratio_collapse_max",
                    "collapse_consecutive_windows", "validation_improvement_min_fraction", "grad_clip")
HEALTH_POLICIES = ("off", "record", "fail")
EVENT_KINDS = ("sustained_loss_spike", "constant_output_collapse", "sustained_large_gradient", "insufficient_validation_improvement")
NONFINITE_KINDS = ("nonfinite_data_loss", "nonfinite_physics_loss", "nonfinite_loss", "nonfinite_gradients", "nonfinite_postclip_gradients",
                   "nonfinite_parameters")
# rex/static5.py:65-66, 91-92
VIEWS_V2 = ("U256", "C256", "L256", "U1024", "C1024", "L1024", "G256")
VIEWS_RPB = ("U256", "C256", "U1024", "C1024", "G256")
INVARIANCE_TOL = 1e-9                     # input-independent output: identical per-record errors on all views
NEAR_CONSTANT_REL = 1e-3                  # near-constant output: relative spread of the view means
SETTING_VIEWS = {"PM": VIEWS_V2, "PR": VIEWS_V2, "DM": VIEWS_V2, "DR": VIEWS_V2, "RPB": VIEWS_RPB}    # rex/static5.py:94-111
# rex/static5.py:1162-1167
DETECTORS = {
    "input_independent_output": "per-record errors identical (<= %g) on all >= 5 views of a run" % INVARIANCE_TOL,
    "near_constant_output": "relative spread of the per-view means <= %g" % NEAR_CONSTANT_REL,
    "own_view_error_at_least_1": "mean error >= 1 on a view of its own training policy (worse than a zero output)",
    "own_view_worse_than_training_mean": "mean error above the training-mean reference on a view of its own policy",
    "use": "descriptive flags; flagged runs stay as finite poor results in every table",
}
# rex/static5.py:171-184: pathologies found in "completed" October runs; the generic detectors must flag them (receipt)
KNOWN_PATHOLOGIES = (
    {"run_id": "V4C__darcy__ell0025__senseiver__MXR3_K256__s1101", "role": "STATIC-5 cell (DR Senseiver MIX s1101)",
     "expected": ["input_independent_output"], "record": "mean/median/p90/max 0.118917/0.111608/0.215868/0.528085 on all 7 views"},
    {"run_id": "P5__darcy__ell009__cno_classic__MXR3_K256__s1102", "role": "UNQUALIFIED history (DM CNO)",
     "expected": ["near_constant_output", "own_view_worse_than_training_mean"], "record": "view means 0.25702-0.25709"},
    {"run_id": "P5__darcy__ell009__cno_classic__MXR3_K256__s1101", "role": "UNQUALIFIED history (DM CNO)",
     "expected": ["own_view_worse_than_training_mean"], "record": "view means 0.6437-0.6567: view-dependent, not constant"},
    {"run_id": "P5__darcy__ell009__cno_classic__U256__s1101", "role": "UNQUALIFIED history (DM CNO)",
     "expected": ["own_view_error_at_least_1"], "record": "U256 2.6956"},
    {"run_id": "P5__darcy__ell009__cno_classic__U256__s1103", "role": "UNQUALIFIED history (DM CNO)",
     "expected": ["own_view_error_at_least_1"], "record": "U256 2.1143"},
)
# rex/static5.py:1363 / 1774 (failures.csv columns)
FAILURE_COLUMNS = ("kind", "setting", "split", "arm", "method", "policy", "seed", "run_id", "view", "detail")
# rex/static5.py:1158-1161 and the bench principles (docs/bench.md section 1)
FAILURE_POLICY = {
    "keep": "a failure (a failed gate, a pathology event, a non-finite record, a failed solve) is kept and counted, never replaced, "
            "imputed, clipped, dropped or silently retried",
    "nonfinite": "non-finite per-record values are counted; the full-population mean and interval are then undefined (null); a "
                 "finite-subset value is reported only as a labelled diagnostic",
    "incomplete": "a cell missing a seed is listed with the missing / failed seeds and no interval; no imputation",
    "flags": "pathology flags are descriptive: flagged runs stay as finite poor results in every table",
    "gate": "a run that misses its completion gate is 'failed_gate': reported, never promoted to completed",
}


class TrainingPathology(RuntimeError):
    """A health event under ``health_policy: fail`` (the RuntimeError ``training pathology: <kind>: <values>`` of
    :meth:`pdeobs.training.Trainer._record_health_event`)."""


# ---------------------------------------------------------------------------------------------------------------- thresholds
def thresholds(config: Any = None) -> dict[str, Any]:
    """The health thresholds: the defaults of :class:`pdeobs.training.TrainingConfig`, overridden by ``config`` (a
    TrainingConfig, or a mapping such as the ``training`` section of a resolved run config). The TrainingConfig validation
    is applied to the overrides (unknown health keys are refused)."""
    from dataclasses import fields as dc_fields
    from ..training import TrainingConfig
    defaults = {f.name: f.default for f in dc_fields(TrainingConfig)}
    if config is None:
        given: dict[str, Any] = {}
    elif isinstance(config, TrainingConfig):
        given = {k: getattr(config, k) for k in THRESHOLD_FIELDS}
    elif isinstance(config, Mapping):
        given = {k: config[k] for k in THRESHOLD_FIELDS if k in config}
    else:
        raise TypeError("config must be a pdeobs.training.TrainingConfig or a mapping")
    checked = TrainingConfig(**given)                       # TrainingConfig.__post_init__ validates and normalises
    out = {k: getattr(checked, k) for k in THRESHOLD_FIELDS}
    out["_defaults_from"] = "pdeobs.training.TrainingConfig"
    out["_overridden"] = sorted(k for k in given if given[k] != defaults.get(k))
    return out


# ---------------------------------------------------------------------------------------------------------------- monitors
class HealthMonitor:
    """Replay of the Trainer's health state machine on recorded values (src/pdeobs/training.py, see the module docstring).

    Per batch: :meth:`batch` (the order of run_epoch: loss finiteness, batch-scope loss spike, output-std collapse, gradient
    finiteness and the large-gradient windows, post-clip finiteness, the optimizer step, parameter finiteness). Per epoch:
    :meth:`epoch` (epoch-scope loss spike, as Trainer.fit and the campaign's fit_slice). After fit: :meth:`fit_end`
    (insufficient validation improvement). Events and warnings have the Trainer's layout ``{"kind", "optimizer_step",
    ...}``. A non-finite value raises FloatingPointError exactly where the Trainer raises it."""

    def __init__(self, config: Any = None):
        self.config = thresholds(config)
        self.health_events: list[dict[str, Any]] = []
        self.health_warnings: list[dict[str, Any]] = []
        self._loss_window: deque = deque(maxlen=LOSS_WINDOW)
        self._loss_spike_windows = 0
        self._gradient_warning_windows = 0
        self._collapse_windows = 0
        self._optimizer_steps = 0
        self._epoch: dict[str, list] = {"output_std_ratios": [], "preclip_norms": [], "postclip_norms": [], "gradient_warning_steps": [0]}

    @property
    def optimizer_steps(self) -> int:
        return int(self._optimizer_steps)

    # training.py:654-667
    def _record_health_event(self, kind: str, **values: Any) -> None:
        if self.config["health_policy"] == "off":
            return
        event = {"kind": kind, "optimizer_step": int(self._optimizer_steps), **values}
        self.health_events.append(event)
        if self.config["health_policy"] == "fail":
            raise TrainingPathology(f"training pathology: {kind}: {values}")

    def _record_health_warning(self, kind: str, **values: Any) -> None:
        if self.config["health_policy"] == "off":
            return
        self.health_warnings.append({"kind": kind, "optimizer_step": int(self._optimizer_steps), **values})

    # training.py:669-686
    def check_loss_spike(self, loss_value: float, **context: Any) -> None:
        if self._loss_window:
            trailing_median = float(np.median(tuple(self._loss_window)))
            is_spike = trailing_median > 0.0 and loss_value > self.config["loss_spike_ratio"] * trailing_median
            self._loss_spike_windows = self._loss_spike_windows + 1 if is_spike else 0
            if self._loss_spike_windows >= self.config["loss_spike_consecutive_windows"]:
                self._loss_spike_windows = 0
                self._record_health_event("sustained_loss_spike", loss=loss_value, trailing_median=trailing_median,
                                          ratio=loss_value / trailing_median, **context)
        self._loss_window.append(loss_value)

    def batch(self, *, loss: float, target_std: float | None = None, prediction_std: float | None = None, preclip_norm: float | None = None,
              nonfinite_gradients: int = 0, postclip_norm: float | None = None, nonfinite_postclip: int = 0, nonfinite_parameters: int = 0,
              data_loss: float | None = None, physics_loss: float = 0.0, training: bool = True) -> None:
        """One batch of run_epoch (training.py:757-850) on recorded values. ``loss`` is the weighted total loss of the batch
        (the value the spike monitor sees); ``data_loss`` defaults to it; ``target_std`` / ``prediction_std`` the population
        standard deviations (unbiased=False) of the batch target and prediction; ``preclip_norm`` the pre-clip gradient norm."""
        dl = float(loss) if data_loss is None else float(data_loss)
        if not math.isfinite(dl):
            raise FloatingPointError(f"Non-finite data loss encountered: {dl}")
        if not math.isfinite(float(physics_loss)):
            raise FloatingPointError(f"Non-finite physics loss encountered: {float(physics_loss)}")
        if not math.isfinite(float(loss)):
            raise FloatingPointError(f"Non-finite loss encountered: {float(loss)}")
        if not training:
            return
        loss_value = float(loss)
        if self.config["loss_spike_scope"] == "batch":
            self.check_loss_spike(loss_value)
        if target_std is not None and prediction_std is not None:
            t_std, p_std = float(target_std), float(prediction_std)
            if t_std > TARGET_STD_FLOOR:
                std_ratio = p_std / t_std
                self._epoch["output_std_ratios"].append(std_ratio)
                collapsed = std_ratio <= self.config["output_std_ratio_collapse_max"]
                self._collapse_windows = self._collapse_windows + 1 if collapsed else 0
                if self._collapse_windows >= self.config["collapse_consecutive_windows"]:
                    self._collapse_windows = 0
                    self._record_health_event("constant_output_collapse", output_std_ratio=std_ratio)
        if int(nonfinite_gradients):
            raise FloatingPointError(f"Non-finite gradients encountered: {int(nonfinite_gradients)} values")
        if preclip_norm is not None:
            norm = float(preclip_norm)
            self._epoch["preclip_norms"].append(norm)
            above_warning = norm > self.config["gradient_norm_warning"]
            self._epoch["gradient_warning_steps"][0] += int(above_warning)
            self._gradient_warning_windows = self._gradient_warning_windows + 1 if above_warning else 0
            if self._gradient_warning_windows >= self.config["gradient_warning_consecutive_windows"]:
                self._gradient_warning_windows = 0
                recorder = self._record_health_event if self.config["gradient_warning_fatal"] else self._record_health_warning
                recorder("sustained_large_gradient", preclip_gradient_norm=norm, warning_threshold=self.config["gradient_norm_warning"],
                         postclip_guard=None if self.config["grad_clip"] is None else float(self.config["grad_clip"]))
        if int(nonfinite_postclip):
            raise FloatingPointError(f"Non-finite post-clip gradients encountered: {int(nonfinite_postclip)} values")
        if postclip_norm is not None:
            self._epoch["postclip_norms"].append(float(postclip_norm))
        self._optimizer_steps += 1
        if int(nonfinite_parameters):
            raise FloatingPointError(f"Non-finite parameters encountered: {int(nonfinite_parameters)} values")

    def epoch(self, train_loss: float, epoch: int) -> dict[str, Any]:
        """End of one training epoch: the epoch-scope loss spike (training.py:889-890; supp/train.py:191-192) and the
        epoch's health summary (the monitor fields of training.py:864-880); the per-epoch lists are reset."""
        if self.config["loss_spike_scope"] == "epoch":
            self.check_loss_spike(float(train_loss), epoch=int(epoch))
        e = self._epoch
        out = {"preclip_gradient_norm_max": max(e["preclip_norms"], default=0.0),
               "preclip_gradient_norm_mean": float(np.mean(e["preclip_norms"])) if e["preclip_norms"] else 0.0,
               "postclip_gradient_norm_max": max(e["postclip_norms"], default=0.0),
               "output_std_ratio_min": min(e["output_std_ratios"], default=1.0),
               "gradient_warning_steps": int(e["gradient_warning_steps"][0]), "pathology_event_count": len(self.health_events)}
        self._epoch = {"output_std_ratios": [], "preclip_norms": [], "postclip_norms": [], "gradient_warning_steps": [0]}
        return out

    def fit_end(self, history: Sequence[Mapping[str, Any]], best_metric: float) -> None:
        """training.py:945-953: with validation_improvement_min_fraction set, the relative improvement of the best monitored
        value over the first epoch's val_loss below the fraction is the event insufficient_validation_improvement."""
        frac = self.config["validation_improvement_min_fraction"]
        if history and frac is not None:
            initial = float(history[0]["val_loss"])
            improvement = (initial - float(best_metric)) / max(abs(initial), 1.0e-12)
            if improvement < frac:
                self._record_health_event("insufficient_validation_improvement", improvement_fraction=improvement, required_fraction=frac)

    def report(self) -> dict[str, Any]:
        return {"schema": HEALTH_VERSION, "events": list(self.health_events), "warnings": list(self.health_warnings),
                "optimizer_steps": int(self._optimizer_steps), "thresholds": {k: v for k, v in self.config.items() if not k.startswith("_")}}


def replay_epoch_losses(train_losses: Sequence[float], config: Any = None) -> dict[str, Any]:
    """The epoch-scope loss-spike monitor over a stored history (``loss_spike_scope: epoch``, the October and S-MIX5
    configurations): the events the Trainer recorded from the per-epoch train losses alone. Batch-scope monitors need
    per-batch values, which the stored histories do not hold."""
    cfg = dict(thresholds(config))
    if cfg["loss_spike_scope"] != "epoch":
        raise ValueError("replay_epoch_losses replays the epoch-scope spike monitor; the configuration has loss_spike_scope "
                         f"{cfg['loss_spike_scope']!r} (per-batch values are not stored)")
    mon = HealthMonitor(config)
    for k, v in enumerate(train_losses):
        mon.epoch(float(v), k + 1)
    return {"events": [e for e in mon.health_events if e["kind"] == "sustained_loss_spike"], "epochs": len(train_losses)}


def std_ratio(prediction: np.ndarray, target: np.ndarray) -> float | None:
    """prediction std / target std (population standard deviations) of one batch, None when the target std is <= 1e-12
    (training.py:776-782). The Trainer computes the two std in float32 torch; this numpy float64 helper is for outputs a
    user inspects, not a bitwise replay of a stored training."""
    t = float(np.std(np.asarray(target, dtype=np.float64)))
    if t <= TARGET_STD_FLOOR:
        return None
    return float(np.std(np.asarray(prediction, dtype=np.float64))) / t


# ---------------------------------------------------------------------------------------------------------------- completion gate
def expected_optimizer_steps(*, epochs: int, batch_size: int, records_per_epoch: int | None = None, train_records: int | None = None) -> int:
    """supp/train.py:484-486: ceil(draws per epoch / batch) x epochs; draws per epoch = records_per_epoch (P6 pass
    sampler) or the number of training records."""
    per_epoch = int(records_per_epoch or train_records or 0)
    if per_epoch < 1:
        raise ValueError("give records_per_epoch (P6) or train_records")
    return math.ceil(per_epoch / int(batch_size)) * int(epochs)


def completion_gate(history: Sequence[Mapping[str, Any]], *, epochs: int, optimizer_steps: int, batch_size: int,
                    records_per_epoch: int | None = None, train_records: int | None = None,
                    health_events: Sequence[Any] = (), health_warnings: Sequence[Any] = ()) -> dict[str, Any]:
    """The completion gate of supp/train.py:483-500 (the v7 runner's): accepted iff the history has every epoch, the
    optimizer took the expected number of steps, no health event was recorded and every train loss is finite. The result
    has the health.json layout of the campaign (supp/train.py:491-494) plus the individual checks; a failed gate is
    'failed_gate' (kept as a failure, never replaced). A null train loss (the bench writers store a non-finite value as
    null) counts as non-finite."""
    expected = expected_optimizer_steps(epochs=epochs, batch_size=batch_size, records_per_epoch=records_per_epoch, train_records=train_records)
    finite = all(math.isfinite(float(r["train_loss"])) if r.get("train_loss") is not None else False for r in history)
    checks = {"epochs": len(history) == int(epochs), "optimizer_steps": int(optimizer_steps) == expected, "no_health_event": not health_events,
              "finite_losses": finite}
    ok = all(checks.values())
    return {"status": "completed" if ok else "failed_gate", "accepted": ok, "events": list(health_events), "warnings": list(health_warnings),
            "epochs_completed": len(history), "optimizer_steps": int(optimizer_steps), "expected_optimizer_steps": expected, "checks": checks,
            "rule": "supp/train.py:483-500: epochs, optimizer steps = ceil(draws per epoch / batch) x epochs, no health event, finite losses"}


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def check_stored_run(run_dir: str | Path, *, batch_size: int | None = None, records_per_epoch: int | None = None,
                     train_records: int | None = None, epochs: int | None = None) -> dict[str, Any]:
    """Re-derive the completion gate of a stored campaign run (supp layout: history.json, health.json, identity.json,
    completion.json, resolved.yaml) and compare it with the stored verdict (receipt class T0: accepted flag, status,
    expected steps and the event list identical). Missing identity fields come from the arguments; nothing is guessed."""
    d = Path(run_dir)
    hist, health, ident, comp = (_read(d / n) for n in ("history.json", "health.json", "identity.json", "completion.json"))
    if hist is None or health is None:
        return {"run_dir": str(d), "status": "not_found", "missing": [n for n, v in (("history.json", hist), ("health.json", health)) if v is None]}
    task = (ident or {}).get("task") or {}
    bs = batch_size
    if bs is None and (d / "resolved.yaml").is_file():          # the gate used cfg["training"]["batch_size"] (supp/train.py:484)
        import yaml
        bs = ((yaml.safe_load((d / "resolved.yaml").read_text(encoding="utf-8")) or {}).get("training") or {}).get("batch_size")
    if bs is None:
        bs = task.get("batch_size")
    if bs is None:
        raise ValueError(f"{d}: no batch size in resolved.yaml or the identity.json task; pass batch_size")
    ep = epochs if epochs is not None else (ident or {}).get("epochs")
    if ep is None:
        raise ValueError(f"{d}: no epoch count in identity.json; pass epochs")
    rpe = records_per_epoch if records_per_epoch is not None else task.get("records_per_epoch")
    ntr = train_records if train_records is not None else (ident or {}).get("train_records")
    mine = completion_gate(hist.get("history") or [], epochs=int(ep), optimizer_steps=int(health.get("optimizer_steps", -1)), batch_size=int(bs),
                           records_per_epoch=rpe, train_records=ntr, health_events=health.get("events") or [],
                           health_warnings=health.get("warnings") or [])
    same = {"accepted": bool(health.get("accepted")) == mine["accepted"], "status": health.get("status") == mine["status"],
            "expected_optimizer_steps": health.get("expected_optimizer_steps") == mine["expected_optimizer_steps"],
            "epochs_completed": health.get("epochs_completed") == mine["epochs_completed"],
            "completion_status": comp is None or comp.get("status") == mine["status"]}
    return {"run_dir": str(d), "class": "T0", "recomputed": {k: mine[k] for k in ("status", "accepted", "expected_optimizer_steps", "checks")},
            "stored": {k: health.get(k) for k in ("status", "accepted", "expected_optimizer_steps", "optimizer_steps", "epochs_completed")},
            "identical": same, "pass": all(same.values())}


# ---------------------------------------------------------------------------------------------------------------- pathology flags
def protocol(setting: str, policy: str) -> str:
    """rex/static5.py:194-197: the training protocol of a STATIC-5 policy (U256 specialist; MIX = MXR3_K256, MXR2_K256 on RPB)."""
    if policy == "U256":
        return "U256"
    return "MXR2_K256" if setting == "RPB" else "MXR3_K256"


def own_views(setting: str, policy: str) -> tuple:
    """rex/static5.py:200-203: the views of a run's own training policy."""
    if policy == "U256":
        return ("U256",)
    return ("U256", "C256") if setting == "RPB" else ("U256", "C256", "L256")


def detect(arrays: Mapping[str, Any], own: Sequence[str], train_mean: Mapping[str, float | None]) -> list:
    """rex/static5.py:1266-1296 (verbatim): descriptive pathology flags of one run from its per-view per-record error arrays
    (same parent order). ``arrays`` {view: errors or None}; ``own`` the views of its own training policy; ``train_mean``
    {view: mean error of the training-mean reference}. Returns [[flag, detail], ...]."""
    flags = []
    views = [v for v in arrays if arrays[v] is not None]
    if len(views) >= 5:
        M = np.stack([np.asarray(arrays[v], dtype=np.float64) for v in views])
        if np.isfinite(M).all():
            spread = float(np.max(M.max(0) - M.min(0)))
            scale = float(np.mean(M))
            if spread <= INVARIANCE_TOL * max(1.0, scale):
                flags.append(["input_independent_output", {"max_cross_view_spread": spread, "views": len(views)}])
            else:
                bm = M.mean(1)
                rel = float((bm.max() - bm.min()) / max(float(bm.mean()), 1e-12))
                if rel <= NEAR_CONSTANT_REL:
                    flags.append(["near_constant_output", {"view_mean_relative_spread": rel}])
    for v in own:
        a = arrays.get(v)
        if a is None:
            continue
        a = np.asarray(a, dtype=np.float64)
        if not np.isfinite(a).all():
            continue
        m = float(a.mean())
        if m >= 1.0:
            flags.append(["own_view_error_at_least_1", {"view": v, "mean": m}])
        tm = train_mean.get(v)
        if tm is not None and math.isfinite(tm) and m > tm:
            flags.append(["own_view_worse_than_training_mean", {"view": v, "mean": m, "train_mean": tm}])
    return flags


def detect_run(errors: Mapping[str, Mapping[str, float]], population: Sequence[str], *, setting: str, policy: str,
               train_mean: Mapping[str, Mapping[str, float] | float | None]) -> list:
    """The STATIC-5 call of :func:`detect` (rex/static5.py:1601-1611): per view the run's errors in the population order
    (``errors`` {view: {sample id: error}}; a view whose ids differ from the population is absent, as a dropped block),
    the own views of (setting, policy), and per view the training-mean reference as the MEAN of its per-record vector
    (a dict of per-record errors in population order) or an already computed mean."""
    views = SETTING_VIEWS[setting]
    arrays = {}
    for v in views:
        e = errors.get(v)
        arrays[v] = None if e is None or set(e) != set(population) else np.asarray([e[i] for i in population], dtype=np.float64)
    tm = {}
    for v in views:
        ref = train_mean.get(v)
        if ref is None:
            tm[v] = None
        elif isinstance(ref, Mapping):
            tm[v] = float(np.mean(np.asarray([ref[i] for i in population], dtype=np.float64)))
        else:
            tm[v] = float(ref)
    return detect(arrays, own_views(setting, policy), tm)


def known_pathologies(flags_by_run: Mapping[str, Iterable[str]], evaluated: Iterable[str] = ()) -> list[dict[str, Any]]:
    """rex/static5.py:1616-1620: for every known pathology the flags the detectors gave its run and whether every expected
    flag was detected."""
    ev = set(evaluated)
    out = []
    for kp in KNOWN_PATHOLOGIES:
        got = sorted(set(flags_by_run.get(kp["run_id"], [])))
        out.append(dict(kp, detected=got, all_expected_detected=all(e in got for e in kp["expected"]), evaluated=kp["run_id"] in ev))
    return out


# ---------------------------------------------------------------------------------------------------------------- failure policy
def population_stats(a: Sequence[float]) -> dict[str, Any]:
    """rex/static5.py:1317-1328 (verbatim): n, n_nonfinite; with a non-finite record mean / median / p90 / max are None and
    the finite-subset mean is reported apart (a labelled diagnostic); otherwise the full-population statistics."""
    a = np.asarray(a, dtype=np.float64)
    fin = np.isfinite(a)
    st = {"n": int(a.size), "n_nonfinite": int(a.size - fin.sum())}
    if st["n_nonfinite"]:
        sub = a[fin]
        st.update(mean=None, median=None, p90=None, max=None, mean_finite_subset=float(sub.mean()) if sub.size else None)
    else:
        st.update(mean=float(a.mean()), median=float(np.median(a)), p90=float(np.quantile(a, 0.9)), max=float(a.max()),
                  mean_finite_subset=None)
    return st


@dataclass
class FailureLedger:
    """The failure rows of an aggregate (rex/static5.py:1363-1370, failures.csv columns :data:`FAILURE_COLUMNS`). Rows are
    only appended: a failure is never removed or replaced."""

    rows: list = field(default_factory=list)

    def add(self, kind: str, *, setting: str = "", split: str = "", arm: str = "", method: str = "", policy: str = "", seed: Any = "",
            run_id: Any = "", view: str = "", detail: Any = "") -> None:
        self.rows.append([kind, setting, split, arm, method, policy, seed, run_id, view, detail])

    def counts(self) -> dict[str, int]:
        return dict(Counter(r[0] for r in self.rows))

    def __len__(self) -> int:
        return len(self.rows)

    def to_dicts(self) -> list[dict[str, Any]]:
        return [dict(zip(FAILURE_COLUMNS, r)) for r in self.rows]


def describe() -> dict[str, Any]:
    return {"version": HEALTH_VERSION, "component": "T09", "monitors": list(EVENT_KINDS), "nonfinite": list(NONFINITE_KINDS),
            "policies": list(HEALTH_POLICIES), "detectors": dict(DETECTORS), "failure_policy": dict(FAILURE_POLICY),
            "known_pathologies": [k["run_id"] for k in KNOWN_PATHOLOGIES], "sources": dict(SOURCES)}


__all__ = ["DETECTORS", "EVENT_KINDS", "FAILURE_COLUMNS", "FAILURE_POLICY", "FailureLedger", "HEALTH_POLICIES", "HEALTH_VERSION",
           "HealthMonitor", "INVARIANCE_TOL", "KNOWN_PATHOLOGIES", "LOSS_WINDOW", "NEAR_CONSTANT_REL", "NONFINITE_KINDS", "SETTING_VIEWS",
           "SOURCES", "TARGET_STD_FLOOR", "THRESHOLD_FIELDS", "TrainingPathology", "VIEWS_RPB", "VIEWS_V2", "check_stored_run",
           "completion_gate", "describe", "detect", "detect_run", "expected_optimizer_steps", "known_pathologies", "own_views",
           "population_stats", "protocol", "replay_epoch_losses", "std_ratio", "thresholds"]
