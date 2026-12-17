"""Observation-only retrieval forecaster (component M12; method keys ``method:retrieval_obs`` and the extra-training-
information arm ``method:retrieval_obs_extended_bank``; study REV-OVERLAP stage D, cohort ``rev``) under the target-free
forecasting contract of :mod:`pdeobs.bench.forecast.predictors`.

The method: the training state(s) nearest to the test frame 0 on its OBSERVED cells (the hidden cells of the initial
state and every future frame take no part), and their continuation frames 1-3 as the forecast. Neighbour count k, the
distance normalisation (raw, or scaled = residual after the best amplitude) and the weighting (uniform, inverse distance)
are chosen on the development partition per (PDE, view): bank = the 1,500 development-training trajectories, queries =
the 300 development-validation parents, score = mean joint relative L2 over frames 1-3, the lowest wins (ties: the first in
sorted-name order). The choice is made, and optionally written once, before any test record is seen. At test time the
bank is frame 0 of the 1,800 training trajectories (``method:retrieval_obs``) or, where the stored time offsets allow it,
every stored training frame t <= T - 4 with its continuation t+1..t+3 (``method:retrieval_obs_extended_bank``, an extra
training-information arm, as REV-OVERLAP labelled it). Permission P-FCST (partial frame 0 -> frames 1-3), not P-STAT.

    from pdeobs.bench.forecast import data as DA, predictors as FP, retrieval_obs as RO
    d    = DA.load2d("heat", PAPER_DATA)                    # the campaign data dictionary (train / dev / test rows)
    pred = RO.predict(RO.retrieval_obs(d, "R50"), FP.paper_inputs(d, "test", "R50"))   # float64, reference_used False
    rep  = B.score(pred, FP.paper_targets(d, "test"), scorer="pf5_joint_h3")

Sources (own code of the follow-up, experiments/followup_2026/code/reb; read only):
  reb/overlap.py  sha256 7fb295c79a6781e88f8f123c2c7db760a483aaf2bb64052e85a92349381cc053
                  KS / MODES / WEIGHTS 27-29; Bank 144-171; flat_masks 174-175; combine 178-187; nearest_rows 190-191;
                  select_on_dev 194-215; retrieve 218-229 (the prediction lines 220-226; the score lines 227-228 are the
                  scorer's job here); time_offsets 232-242; run_pde: partition 278-280, extended-bank rule 284-288, banks
                  334-335, per-view selection written before the test records 356-363, retrieval rows 364-373 / 389
  reb/common.py   sha256 62a8342d388128f12ec38ba30198a6982142923514b94038684fc3ab0b93115e
                  per_record_rel_l2 114-134 (the stored scores; the bench scorer pf5_joint_h3 is the same arithmetic)
The numpy core is NOT copied: Bank, flat_masks, combine, nearest_rows, select_on_dev, time_offsets, extended_bank_allowed and
check_partition are those of :mod:`pdeobs.bench.analyses.overlap` (the verbatim part-C port, receipt R13). The data, the
paper view masks and the inputs are those of :mod:`pdeobs.bench.forecast.data` / :mod:`~.predictors`.

Arithmetic. The query values reach the discrepancy as float64 of the stored float32 values, hidden entries 0 (the campaign
multiplied them by the zero mask): the products are the campaign's, up to the sign of exact zeros. The predictions are
float64 (the continuation frames upcast, the scaled mode multiplies by the fitted amplitude). The stored numbers are
reproduced with the 200 test records of the campaign order in one call (a matrix product's blocking may depend on the
number of queries: any other block is class T1). The predictor holds a training-only copy of the bank: no test trajectory
is kept in it.
"""
from __future__ import annotations

import csv
import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import common as C
from . import data as DA
from .predictors import ForecastPredictor
from .predictors import predict as _forecast_predict

KEY = "method:retrieval_obs"
KEY_EXT = "method:retrieval_obs_extended_bank"
FAMILIES = ("heat", "reaction_diffusion", "burgers", "navier_stokes")        # reb/common.py:30 (PDES_TEMPORAL), run_pde families
VIEWS = tuple(DA.VIEW_LABEL.values())                                       # R50 ... CL (reb/overlap.py:356 over C.VIEW_LABEL)
ARMS = {KEY: "retrieval_t0", KEY_EXT: "retrieval_ext"}                      # stored arm names (reb/overlap.py:365)
SELECTION_KEYS = {KEY: "t0", KEY_EXT: "ext"}                                # selection.json keys (reb/overlap.py:360-362)
COHORT = "rev"
SOURCES = {"reb/overlap.py": {"sha256": "7fb295c79a6781e88f8f123c2c7db760a483aaf2bb64052e85a92349381cc053",
                              "lines": "27-29, 144-229, 232-242, 278-288, 334-335, 356-373, 389"},
           "reb/common.py": {"sha256": "62a8342d388128f12ec38ba30198a6982142923514b94038684fc3ab0b93115e", "lines": "114-134"}}
SELECTION_RULE = {"population": "dev_val (300 development-validation parents); bank: dev_train (1,500 trajectories)",
                  "candidates": "mode in (raw, scaled) x k in (1, 2, 4, 8, 16, 32) x weight in (uniform, inverse); (k 1, inverse) excluded",
                  "score": "mean joint relative L2 over frames 1-3 (reb.common.per_record_rel_l2)",
                  "choice": "lowest mean; ties: the first candidate in sorted-name order",
                  "frozen": "chosen (and written once with selection_out) before any test record is read; never re-chosen on test"}
METHODS: dict[str, dict[str, Any]] = {
    KEY: {"component": "M12", "method_status": "reference", "permissions": ("P-FCST",), "cohort": COHORT,
          "label": "Observation-only retrieval: continuation of the training state(s) nearest to frame 0 on the observed cells; "
                   "k, normalisation and weighting chosen on the development partition per (PDE, view)",
          "seeds": "deterministic", "arm": "retrieval_t0", "bank": "frame 0 of the training trajectories, continuation frames 1-3"},
    KEY_EXT: {"component": "M12", "method_status": "reference", "permissions": ("P-FCST",), "cohort": COHORT,
              "label": "Observation-only retrieval on the extended bank (extra training-information arm): every stored training "
                       "frame t <= T - 4 with its continuation t+1..t+3; settings chosen on the development partition",
              "seeds": "deterministic", "arm": "retrieval_ext",
              "bank": "every stored training frame t <= T - 4 (equal stored time offsets required), continuation t+1..t+3"},
}


def method_card(key: str) -> dict:
    k = str(key).strip().lower()
    if k not in METHODS:
        raise KeyError("%r is not an M12 retrieval key; keys: %s" % (key, sorted(METHODS)))
    return dict(METHODS[k], key=k)


def _ov():
    from ..analyses import overlap as OV
    return OV


def check_selection(sel: Mapping[str, Any]) -> dict[str, Any]:
    """A retrieval setting (mode, k, weight) that is one of the campaign's candidates (reb/overlap.py:203-209)."""
    OV = _ov()
    mode, k, w = str(sel["mode"]), int(sel["k"]), str(sel["weight"])
    if mode not in OV.MODES or k not in OV.KS or w not in OV.WEIGHTS or (k == 1 and w == "inverse"):
        raise ValueError("retrieval setting %r is not a candidate of the development rule (%s)" % ({"mode": mode, "k": k, "weight": w},
                                                                                                   SELECTION_RULE["candidates"]))
    return {"mode": mode, "k": k, "weight": w}


def retrieve_predictions(bank, states: np.ndarray, masks: np.ndarray, sel: Mapping[str, Any], channels: int = 1):
    """reb/overlap.py:220-226 (the prediction part of ``retrieve``; the scoring lines 227-228 are not here: a score exists
    only in the scorer): discrepancy of every query to every bank row on the query's observed values, the k nearest rows in
    increasing distance (stable argsort), their combined continuation. ``states`` (Q, d) zero-filled float, ``masks``
    (Q, H, W) bool. Returns (predictions (Q, 3, H, W, C) float64, first selected bank row (Q,), its distance (Q,))."""
    OV = _ov()
    s = check_selection(sel)
    raw, scaled, amp = bank.discrepancy(states, OV.flat_masks(np.asarray(masks, dtype=bool), channels))
    dmat = raw if s["mode"] == "raw" else scaled
    preds, first, dist = [], [], []
    for q in range(len(states)):
        rows = OV.nearest_rows(dmat[:, q], s["k"])
        preds.append(OV.combine(bank.future(rows), dmat[rows, q], amp[rows, q], s["mode"], s["k"], s["weight"]))
        first.append(int(rows[0]))
        dist.append(float(dmat[rows[0], q]))
    return np.stack(preds), np.asarray(first, dtype=np.int64), np.asarray(dist, dtype=np.float64)


@dataclass
class RetrievalPredictor(ForecastPredictor):
    """A fitted M12 predictor: the training-only bank, the development-chosen setting and its view. ``fn`` follows the
    ForecastPredictor convention (zero-filled frame 0 (N, H, W) float64, availability, context -> (N, 3, H, W) float64)."""

    bank: Any = None
    selection: dict = field(default_factory=dict)
    view: str | None = None
    channels: int = 1

    def __post_init__(self) -> None:
        if self.fn is None:
            self.fn = self._fn

    def describe(self) -> dict:
        c = method_card(self.key)
        return {"name": self.key, **{k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()}, **self.card}

    def forecast(self, u0: np.ndarray, available: np.ndarray):
        """(predictions (N, 3, H, W, C) float64, first bank rows, first distances) of zero-filled frames 0 (N, H, W)."""
        u = np.asarray(u0, dtype=np.float64)
        return retrieve_predictions(self.bank, u.reshape(len(u), -1), np.asarray(available, dtype=bool), self.selection, self.channels)

    def _fn(self, u0, avail, ctx):
        return self.forecast(u0, avail)[0][..., 0]


def _as_rows(x) -> np.ndarray:
    return np.asarray([int(i) for i in x], dtype=np.int64)


def from_arrays(traj: np.ndarray, *, train: Sequence[int], dev_train: Sequence[int], dev_val: Sequence[int], dev_masks: np.ndarray,
                test: Sequence[int] | None = None, ext: bool = False, ext_allowed: bool = False, selection: Mapping[str, Any] | None = None,
                selection_out: str | Path | None = None, family: str | None = None, view: str | None = None) -> RetrievalPredictor:
    """The M12 predictor from trajectories ``traj`` (N, T, H, W) or (N, T, H, W, 1) and the row sets of the campaign
    partition (dev_train + dev_val = train; disjoint from ``test`` when given). ``dev_masks`` (len(dev_val), H, W) bool are
    the view's masks of the development-validation parents. ``selection``: a stored setting (mode, k, weight; e.g. from
    rev_overlap_v1/<pde>/selection.json) instead of the development choice. ``selection_out``: the chosen setting is written
    there once, before the predictor exists. ``ext`` (extended bank) needs ``ext_allowed`` (the stored-time-offset rule,
    :func:`pdeobs.bench.analyses.overlap.extended_bank_allowed`) and T >= 5."""
    from ..catalog import Unavailable
    from ..data import PopulationError
    from ..inputs import BenchContractError
    from ..rules import write_once_json
    OV = _ov()
    t = np.asarray(traj)
    t5 = t[..., None] if t.ndim == 4 else t
    if t5.ndim != 5 or t5.shape[-1] != 1:
        raise BenchContractError("trajectories (N, T, H, W) or (N, T, H, W, 1) of a scalar state are required, got %s" % (t.shape,))
    if t5.dtype.kind != "f":
        raise BenchContractError("trajectories must be floating point")
    tr, dtr, dva = _as_rows(train), _as_rows(dev_train), _as_rows(dev_val)
    if set(dtr.tolist()) | set(dva.tolist()) != set(tr.tolist()) or set(dtr.tolist()) & set(dva.tolist()):
        raise PopulationError("partition violated: dev_train and dev_val must split the training rows (reb/overlap.py:279-280)")
    if test is not None:
        if set(map(int, test)) & set(tr.tolist()):
            raise PopulationError("partition violated: training and test rows overlap; the bank and the selection read training rows only")
    dm = np.asarray(dev_masks)
    if dm.dtype != bool or dm.shape != (len(dva),) + tuple(t5.shape[2:4]):
        raise BenchContractError("dev_masks must be bool (len(dev_val), H, W) = %s, got %s %s" % ((len(dva),) + tuple(t5.shape[2:4]), dm.shape, dm.dtype))
    T = int(t5.shape[1])
    if T < 4:
        raise BenchContractError("the retrieval needs frames 0-3 (T >= 4), got T = %d" % T)
    if ext and not (ext_allowed and T >= 5):
        raise Unavailable("the extended bank is refused here: it needs one stored time-offset pattern in train and test, uniform "
                          "within a record, and T >= 5 (reb/overlap.py:284-288); it is never re-timed")
    if selection is None:
        full = OV.select_on_dev(t5, dtr, dva, dm, bool(ext))
        source = "chosen on the development partition (dev_val queries, dev_train bank)"
    else:
        full = dict(selection)
        source = "supplied (a stored setting, not re-chosen)"
    sel = check_selection(full)
    key = KEY_EXT if ext else KEY
    if selection_out is not None:
        write_once_json(selection_out, {"key": key, "family": family, "view": view, SELECTION_KEYS[key]: full, "source": source,
                                        "rule": dict(SELECTION_RULE)})
    frames = T if ext else 4                                                 # t0 bank: frame 0 + the continuation 1-3
    bank_traj = np.ascontiguousarray(t5[:, :frames][tr])                     # training-only copy, the campaign's row order
    bank = OV.Bank(bank_traj, np.arange(len(tr)), bool(ext))
    card = {"family": family, "view": view, "selection": sel, "selection_source": source,
            "selection_record": {k: full.get(k) for k in ("dev_score", "dev_parents", "bank_rows", "table") if k in full},
            "selection_rule": dict(SELECTION_RULE), "bank_rows": int(bank.x.shape[0]), "train_records": int(len(tr)),
            "extended_bank": bool(ext), "sources": dict(SOURCES)}
    return RetrievalPredictor(key=key, fn=None, grid_dim=2, card=card, bank=bank, selection=sel, view=view, channels=1)


def retrieval_obs(d: Mapping[str, Any], view: str, *, ext: bool = False, selection: Mapping[str, Any] | None = None,
                  selection_out: str | Path | None = None) -> RetrievalPredictor:
    """``method:retrieval_obs`` (``ext=True``: ``method:retrieval_obs_extended_bank``) of one paper view for a 2-D campaign data
    dictionary ``d`` (:func:`pdeobs.bench.forecast.data.load2d`): partition checks, the extended-bank rule from the stored
    time offsets of the training and test records (metadata only), the view masks of the development-validation parents,
    the development choice, the training-only bank."""
    from ..catalog import Unavailable
    from ..keys import BenchKeyError
    OV = _ov()
    if d.get("dim") != 2:
        raise Unavailable("M12 is the 2-D REV-OVERLAP retrieval; the KS retrieval reference is method:retrieval_traj (F08, "
                          "pdeobs.bench.forecast.predictors.references)")
    if d["family"] not in FAMILIES:
        raise Unavailable("M12 was run on %s (REV-OVERLAP); %r is not one of them" % (", ".join(FAMILIES), d["family"]))
    if view not in VIEWS:
        raise BenchKeyError("%r is not a frozen paper view label (%s)" % (view, ", ".join(VIEWS)))
    for rows, what in ((d["train"], "retrieval bank"), (d["dev_train"], "retrieval development bank"), (d["dev_val"], "retrieval choice")):
        DA.check_disjoint(d, rows, what)
    OV.check_partition(d["train"], d["dev_train"], d["dev_val"], d["test"])
    T = int(d["traj"].shape[1])
    ext_ok = OV.extended_bank_allowed(OV.time_offsets(d["metas"], d["train"]), OV.time_offsets(d["metas"], d["test"]), T)
    dev_masks = DA.view_masks(d, d["dev_val"], view)
    return from_arrays(d["traj"], train=d["train"], dev_train=d["dev_train"], dev_val=d["dev_val"], dev_masks=dev_masks, test=d["test"],
                       ext=ext, ext_allowed=bool(ext_ok), selection=selection, selection_out=selection_out, family=d["family"], view=view)


def _declared_view(observation: Mapping[str, Any] | None) -> str | None:
    """The paper view label an inputs object declares (``name`` R50 / random_50pct, or ``key`` paper:R50), None if none."""
    if not observation:
        return None
    for raw in (observation.get("name"), str(observation.get("key") or "").split(":", 1)[-1] or None):
        if not raw:
            continue
        r = str(raw).strip()
        if r.upper() in {v.upper() for v in VIEWS}:
            return next(v for v in VIEWS if v.upper() == r.upper())
        if r.lower() in DA.VIEW_LABEL:
            return DA.VIEW_LABEL[r.lower()]
        return "undeclared paper view %r" % r
    return None


def predict(predictor: RetrievalPredictor, inputs):
    """Target-free forecast of an M12 predictor (``pdeobs.bench.forecast.predictors.predict`` after one more check: inputs
    that declare a paper view must declare the view the setting was chosen for). There is no target argument; targets,
    recovery inputs and 1-D inputs are refused."""
    from ..inputs import BenchContractError, FieldInputs
    if not isinstance(predictor, RetrievalPredictor):
        raise BenchContractError("retrieval_obs.predict takes a RetrievalPredictor (retrieval_obs / from_arrays)")
    if isinstance(inputs, FieldInputs) and predictor.view is not None:
        declared = _declared_view(inputs.observation)
        if declared is not None and declared != predictor.view:
            raise BenchContractError("the retrieval setting was chosen on development records of view %s; the inputs declare %s"
                                     % (predictor.view, declared))
    return _forecast_predict(predictor, inputs)


# ---------------------------------------------------------------------------------------------------------------- receipt core
RETRIEVAL_HEAD = ["pde", "view", "arm", "sample_id", "regime", "rel_l2_joint", "h1", "h2", "h3", "first_bank_row", "first_distance"]


def read_stored_rows(path: str | Path, *, pde: str, view: str, arm: str) -> dict[str, dict[str, str]]:
    """{sample id: row} of one (pde, view, arm) of a stored rev_overlap_v1/<pde>/retrieval_per_record.csv.gz (a repeated
    sample id is refused)."""
    out: dict[str, dict[str, str]] = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["pde"] == pde and r["view"] == view and r["arm"] == arm:
                if r["sample_id"] in out:
                    raise ValueError("%s: repeated record %s for (%s, %s, %s)" % (path, r["sample_id"], pde, view, arm))
                out[r["sample_id"]] = r
    return out


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-300)


def replay_rev_overlap(d: Mapping[str, Any], view: str, stored_dir: str | Path, *, arms: Sequence[str] = (KEY, KEY_EXT), tol: float = 1e-10,
                       workdir: str | Path | None = None) -> dict[str, Any]:
    """Receipt core (M12 vs REV-OVERLAP): for each arm of one (family, view), the development choice recomputed and compared
    with the stored ``selection.json`` (T0: mode, k, weight, bank rows; T1: dev score and the candidate table, ``tol``
    relative), then the test forecasts of the campaign order scored (float64 relative L2, joint and per horizon) and compared
    record by record with ``retrieval_per_record.csv.gz`` (T1 ``tol`` relative; first bank row T0; first distance T1). An arm
    absent from the stored selection (extended bank refused for the family) is reported, never a pass. ``workdir`` (new or
    empty): the recomputed per-record rows are written there once."""
    from .predictors import paper_inputs, paper_targets
    stored_dir = Path(stored_dir)
    sel_all = json.loads((stored_dir / "selection.json").read_text(encoding="utf-8"))
    if view not in sel_all:
        return {"family": d["family"], "view": view, "status": "not_found", "reason": "view absent from selection.json", "pass": False}
    inp = paper_inputs(d, "test", view)
    tgt = paper_targets(d, "test")
    ids = list(inp.ids)
    regime = {str(d["metas"][int(j)]["sample_id"]): d["metas"][int(j)].get("regime") for j in d["test"]}
    u0 = inp.zero_filled()[..., 0].astype(np.float64)
    out: dict[str, Any] = {"family": d["family"], "view": view, "arms": {}, "tolerance": tol,
                           "class": "T0 (setting, bank rows, first bank row) / T1 (dev score and table, per-record errors, first distance)"}
    rows_out = []
    for key in arms:
        skey, arm = SELECTION_KEYS[key], ARMS[key]
        stored_sel = sel_all[view].get(skey)
        if stored_sel is None:
            out["arms"][key] = {"status": "not_found", "reason": "no stored %r selection (extended bank refused for the family?)" % skey}
            continue
        try:
            p = retrieval_obs(d, view, ext=(key == KEY_EXT))
        except Exception as exc:  # noqa: BLE001 - reported (never a pass)
            out["arms"][key] = {"status": "error", "reason": "%s: %s" % (type(exc).__name__, exc)}
            continue
        mine = p.card["selection_record"]
        sel_same = {k: p.selection[k] == stored_sel[k] for k in ("mode", "k", "weight")}
        sel_same["bank_rows"] = int(mine.get("bank_rows", -1)) == int(stored_sel.get("bank_rows", -2))
        table_rel = max((_rel(float(mine["table"][k]), float(stored_sel["table"][k])) for k in stored_sel.get("table", {})), default=0.0) \
            if set(mine.get("table", {})) == set(stored_sel.get("table", {})) else float("inf")
        dev_rel = _rel(float(mine["dev_score"]), float(stored_sel["dev_score"]))
        pred, first, dist = p.forecast(u0, inp.available)
        joint, hor, ok = C.score(pred, np.asarray(tgt.values))
        stored = read_stored_rows(stored_dir / "retrieval_per_record.csv.gz", pde=d["family"], view=view, arm=arm)
        n_rel, h_rel, d_rel, first_diff, missing = 0.0, 0.0, 0.0, 0, sorted(set(ids) ^ set(stored))
        for q, sid in enumerate(ids):
            rows_out.append([d["family"], view, arm, sid, regime.get(sid), float(joint[q]), *[float(x) for x in hor[q]], int(first[q]), float(dist[q])])
            r = stored.get(sid)
            if r is None:
                continue
            n_rel = max(n_rel, _rel(float(joint[q]), float(r["rel_l2_joint"])))
            h_rel = max(h_rel, max(_rel(float(hor[q, h]), float(r["h%d" % (h + 1)])) for h in range(3)))
            d_rel = max(d_rel, _rel(float(dist[q]), float(r["first_distance"])))
            first_diff += int(int(first[q]) != int(r["first_bank_row"]))
        res = {"selection": {"mine": dict(p.selection), "stored": {k: stored_sel[k] for k in ("mode", "k", "weight")}, "identical": sel_same,
                             "dev_score_rel": dev_rel, "table_max_rel": table_rel},
               "records": len(ids), "missing_or_extra": missing, "nonfinite_failures": int((~ok).sum()), "max_rel_joint": n_rel,
               "max_rel_horizon": h_rel, "first_bank_row_differences": first_diff, "max_rel_first_distance": d_rel}
        res["pass"] = bool(all(sel_same.values()) and dev_rel <= tol and table_rel <= tol and not missing and n_rel <= tol and h_rel <= tol
                           and first_diff == 0 and d_rel <= tol and int((~ok).sum()) == 0)
        out["arms"][key] = res
    if workdir is not None:
        wd = Path(workdir)
        if wd.exists() and any(wd.iterdir()):
            raise FileExistsError("%s is not empty; receipts write into a new directory" % wd)
        C.write_csv_gz_once(wd / ("retrieval_per_record__%s__%s.csv.gz" % (d["family"], view)), RETRIEVAL_HEAD, rows_out)
    gated = [a for a in out["arms"].values() if "pass" in a]
    out["pass"] = bool(gated) and all(a["pass"] for a in gated) and all("pass" in a for a in out["arms"].values() if a.get("status") != "not_found")
    return out


def describe() -> dict[str, Any]:
    return {"keys": {k: dict(method_card(k), permissions=list(METHODS[k]["permissions"])) for k in METHODS}, "families": list(FAMILIES),
            "views": list(VIEWS), "selection_rule": dict(SELECTION_RULE), "sources": dict(SOURCES)}


__all__ = ["ARMS", "COHORT", "FAMILIES", "KEY", "KEY_EXT", "METHODS", "RETRIEVAL_HEAD", "RetrievalPredictor", "SELECTION_KEYS", "SELECTION_RULE",
           "SOURCES", "VIEWS", "check_selection", "describe", "from_arrays", "method_card", "predict", "read_stored_rows", "replay_rev_overlap",
           "retrieval_obs", "retrieve_predictions"]
