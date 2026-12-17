"""Regional exclusion layouts and region-partition scoring on measured fields (component O12): the XW256 near-wake
exclusion of the expansion study REAL-5 (decision E-0007; rule of scouting/real5_info.md section 1.5), ported from the
campaign module rex/real5.py (read only; <workspace>/PDE-OBS/experiments/expansion-20261110/code/rex/real5.py) with the same
arithmetic. The REV-REAL layout generator, support and grid constants are those of :mod:`pdeobs.measurements.realpdebench`
(verified by c147).

The frozen rule (rex/real5.py:58-65, 229-252, 414-428; frozen_xw256.json):

    E = { cells with  0.75 D < x - x_c <= 5 D  and  |y - y_c| <= 1.5 D }
        offsets from the cell centre of the cylinder (x_c, y_c) = (column, row) of support.json (row 33, column 37 in the
        REV-REAL store of 2026-11-06), in metres on the anisotropic grid (DX, DY), D = 0.030 m
        -> columns 46-96 x rows 17-49 = 1,683 cells, all inside the support V (6,909 cells), |V \\ E| = 5,226
    XW256(record) = the first 256 cells, outside E, of the record's U permutation of V (the REV-REAL generator
        rng("rev_real_layout", "U", "<run>/<frame>", 0).permutation(flatnonzero(V))), sorted. XW256 keeps every U256 sensor
        outside E; the U256 sensors inside E are replaced by the next cells outside E.
    Label: a synthetic acquisition intervention on measured fields (no sensor may be placed in the near wake); not an
        observed device failure. The scoring support stays V; the hidden error is also split into the hidden cells inside
        E (all of E for XW256) and outside E (rel_E_hidden / rel_outE_hidden), a predeclared partition of the same support.

Arithmetic of the partition. :func:`partition_errors` computes the measurement scorer's float64 vector relative L2
(``pdeobs.measurements.scoring``) on the two regions; ``arithmetic="torch_float32"`` uses the campaign's torch float32
``rel_on`` (reb/real_study.py:248-256, the network rows of rex/real5.py:465-499); :func:`vector_scores` is the campaign's
float64 arithmetic of the classical rows on the (u, v) vector restricted to V (rex/real5.py:696-708). The classical
references on any view (training mean, covariance, gappy POD by the normal equations, linear interpolation with nearest
fallback) and their validation selection are :func:`classical_selection` / :func:`classical_predictions`
(rex/real5.py:666-743, 774-808; reb/real_study.py:476-527).

Licence: the rule and code are PDE-OBS own code (MIT); they are applied to CC BY-NC 4.0 data that PDE-OBS never
redistributes. ``python -m pdeobs.measurements.regions check --store <REV-REAL prepared store> [--frozen frozen_xw256.json]``
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .contract import EvaluationReference, MeasurementContractError, MeasurementInputs, MeasurementPrediction, RecordTable, Validity
from .layouts import availability
from .realpdebench import (CASE_ID, CHANNELS, D, DX, DY, FRAMES, GRID, H, OFFSET, REFERENCE_TYPE, SOURCE, STRIDE, VALIDITY_NOTE, W,
                           layout_cells, layout_rng)

REGION_CONTRACT = "pdeobs.measurements.regions/1 (XW256 near-wake exclusion, port of rex/real5.py, decision E-0007)"
# rex/real5.py:62-65
E_RULE = {"x_lower_D": 0.75, "x_upper_D": 5.0, "y_half_D": 1.5}
EXPECTED = {"E_cells": 1683, "E_rows": [17, 49], "E_cols": [46, 96], "V_cells": 6909, "V_minus_E": 5226}
FROZEN_CENTRE = {"row": 33, "col": 37}
K = 256
XW = "XW256"
U256X = "U256@x5"
VIEWS5 = ("U256", "C256", "G256", "U1024", XW)
LABEL = ("synthetic acquisition intervention on measured fields (no sensor may be placed in the near wake); not an observed "
         "device failure")
# rex/real5.py:75-80 (classical references of REAL-5 and their validation grids)
COV_RANK = 2048
COV_REGS = (1e-8, 1e-6, 1e-4, 1e-2, 1e-1)
GAPPY_RANKS = (16, 32, 64, 128, 256, 512)
GAPPY_REGS = (1e-8, 1e-4, 1e-2)
CLASSICAL = ("train_mean", "covariance", "gappy_pod", "interp_linear_nearest")
PARTITION = {"rel_E_hidden": "hidden cells inside E: (E & V) \\ M (= E for XW256)", "rel_outE_hidden": "hidden cells outside E: (V \\ E) \\ M"}


# ---------------------------------------------------------------------------------------------------------------- the region
def near_wake_region(centre_row: int, centre_col: int, *, shape: Sequence[int] = (H, W), dx: float = DX, dy: float = DY, d: float = D,
                     rule: Mapping[str, float] = E_RULE) -> np.ndarray:
    """(H, W) bool: the near-wake box E (rex/real5.py:229-234). Offsets from the cell centre of the cylinder in physical
    units of the anisotropic grid; x along the columns (downstream), y along the rows."""
    yy, xx = np.mgrid[0:int(shape[0]), 0:int(shape[1])]
    ddx = (xx - int(centre_col)) * dx
    ddy = (yy - int(centre_row)) * dy
    return (ddx > rule["x_lower_D"] * d) & (ddx <= rule["x_upper_D"] * d) & (np.abs(ddy) <= rule["y_half_D"] * d)


def region_from_support(support_info: Mapping[str, Any]) -> np.ndarray:
    """E from the train-frozen cylinder centre of the store's support.json (``centre_row`` / ``centre_col`` of its
    ``support`` record, as returned by :func:`pdeobs.measurements.realpdebench.load_support`)."""
    if "centre_row" not in support_info or "centre_col" not in support_info:
        raise MeasurementContractError("support.json carries no cylinder centre (centre_row / centre_col)")
    return near_wake_region(int(support_info["centre_row"]), int(support_info["centre_col"]))


def region_cells_sha256(region: np.ndarray) -> str:
    """The frozen digest of E (rex/real5.py:423): sha256 of the comma-joined flat cell indices."""
    return hashlib.sha256(",".join(map(str, np.flatnonzero(np.asarray(region, dtype=bool).ravel()))).encode("utf-8")).hexdigest()


def check_region(region: np.ndarray, support: np.ndarray, *, k: int = K, expected: Mapping[str, Any] | None = EXPECTED) -> dict:
    """The freeze checks of rex/real5.py:353-366: cell count, row / column span, |V|, |V \\ E|, E inside V, at least k cells
    outside E. Returns the checks and the list of problems (empty when every check holds)."""
    E = np.asarray(region, dtype=bool)
    V = np.asarray(support, dtype=bool)
    rows, cols = np.flatnonzero(E.any(1)), np.flatnonzero(E.any(0))
    checks = {"E_cells": int(E.sum()), "E_rows": [int(rows.min()), int(rows.max())] if rows.size else None,
              "E_cols": [int(cols.min()), int(cols.max())] if cols.size else None, "V_cells": int(V.sum()), "V_minus_E": int((V & ~E).sum())}
    problems = [key for key, v in (expected or {}).items() if checks.get(key) != v]
    if (E & ~V).any():
        problems.append("E is not inside V (%d cells outside)" % int((E & ~V).sum()))
    if int((V & ~E).sum()) < int(k):
        problems.append("fewer than %d cells outside E" % int(k))
    return {"checks": checks, "expected": dict(expected or {}), "problems": problems, "ok": not problems,
            "cells_sha256": region_cells_sha256(E), "fraction_of_V": float(E.sum() / max(V.sum(), 1))}


def check_frozen(frozen: Mapping[str, Any], region: np.ndarray, support: np.ndarray | None = None) -> dict:
    """Compare a stored frozen_xw256.json (rex real5 freeze) with the region recomputed here: E digest, flat indices,
    centre and the counts. T0: everything must be identical."""
    E = np.asarray(region, dtype=bool)
    fe = frozen.get("E") or {}
    rule = frozen.get("rule") or {}
    out = {"cells_sha256_equal": fe.get("cells_sha256") == region_cells_sha256(E),
           "flat_indices_equal": list(map(int, fe.get("flat_indices") or [])) == np.flatnonzero(E.ravel()).tolist(),
           "cells_equal": int(fe.get("cells", -1)) == int(E.sum()),
           "rule_constants_equal": all(float(rule.get(key, float("nan"))) == float(v) for key, v in E_RULE.items()),
           "D_DX_DY_equal": (rule.get("D_m"), rule.get("DX_m"), rule.get("DY_m")) == (D, DX, DY),
           "K_equal": int(rule.get("K", -1)) == K}
    if support is not None:
        out["V_minus_E_equal"] = int(fe.get("V_minus_E", -1)) == int((np.asarray(support, dtype=bool) & ~E).sum())
    out["pass"] = all(out.values())
    return out


# ---------------------------------------------------------------------------------------------------------------- layouts
def xw_cells(key: str, support: np.ndarray, region: np.ndarray, *, k: int = K, rep: int = 0) -> np.ndarray:
    """XW<k> of one record (rex/real5.py:243-252): the record's U permutation of V's cells (the REV-REAL generator),
    cells in E dropped, first k, sorted."""
    rng = layout_rng("U", str(key), int(rep))
    idx = np.flatnonzero(np.asarray(support, dtype=bool).ravel())
    perm = rng.permutation(idx)
    keep = perm[~np.asarray(region, dtype=bool).ravel()[perm]]
    if len(keep) < int(k):
        raise MeasurementContractError("only %d cells outside E for record %s" % (len(keep), key))
    return np.sort(keep[:int(k)])


def view_cells(view: str, key: str, support: np.ndarray, region: np.ndarray | None = None, *, rep: int = 0) -> np.ndarray:
    """rex/real5.py:255-260 layout_for: XW256 from the region, U256@x5 = U256, the REV-REAL views U / C / G <K>."""
    if view == XW:
        if region is None:
            raise MeasurementContractError("XW256 needs the near-wake region E")
        return xw_cells(key, support, region, rep=rep)
    v = "U256" if view == U256X else view
    return layout_cells(v, str(key), np.asarray(support, dtype=bool), int(rep))


def xw_inputs(frames: Mapping[str, np.ndarray], part: str, support: np.ndarray, support_info: Mapping[str, Any], region: np.ndarray, *,
              rep: int = 0, index: Sequence[int] | None = None, store: str | None = None) -> tuple[MeasurementInputs, EvaluationReference]:
    """Prediction inputs at the XW256 locations and, separately, the evaluation reference (scoring support V unchanged):
    the measurement-interface path B of scouting/real5_info.md section 1.6 (``to_measurements`` with the XW256 layout)."""
    idx = list(range(len(frames["u"]))) if index is None else list(index)
    runs = [str(frames["run"][i]) for i in idx]
    frs = [int(frames["frame"][i]) for i in idx]
    keys = [f"{r}/{f}" for r, f in zip(runs, frs)]
    full = np.stack([frames["u"][idx], frames["v"][idx]], axis=-1).astype(np.float32)
    cells = [xw_cells(k_, support, region, rep=rep) for k_ in keys]
    avail = availability(cells, (H, W))
    records = RecordTable(record_id=keys, run_id=runs, frame_id=frs, split=[part] * len(keys))
    provenance = {"case_id": CASE_ID, "source": SOURCE, "measurement_type": "planar PIV velocity (u, v), processed by the source",
                  "preprocessing": [f"frames {FRAMES[0]}, {FRAMES[1]}, ..., {FRAMES[-1]} of every run (stride {STRIDE}, offset {OFFSET}; "
                                    f"{len(FRAMES)} per run)", "values: unchanged float32 copies of the source arrays"],
                  "split_rule": "official in_dist / out_dist test runs; remain runs: validation every seventh in Re order from position 3",
                  "prepared_store": store, "region_contract": REGION_CONTRACT}
    observation = {"layout": XW, "kind": "uniform outside the near-wake region E (prefix of the record's U permutation)", "locations_per_record": K,
                   "scalar_readings_per_record": 2 * K, "inside": "scoring support V minus E", "repetition": int(rep),
                   "rule": "XW256 = first 256 cells outside E of rng('rev_real_layout', 'U', '<run>/<frame>', rep).permutation(flatnonzero(V)); sorted",
                   "region": {"rule": dict(E_RULE), "cells": int(np.asarray(region, dtype=bool).sum()), "cells_sha256": region_cells_sha256(region)},
                   "label": LABEL}
    inputs = MeasurementInputs(values=np.where(avail[..., None], full, np.nan), available=avail, channels=CHANNELS, grid=GRID, records=records,
                               domain=support, validity=Validity("unknown", note=VALIDITY_NOTE), provenance=provenance, observation=observation)
    reference = EvaluationReference(values=full, channels=CHANNELS, grid=GRID, records=records, scoring_support=support,
                                    support_provenance=dict(support_info), validity=Validity("unknown", note=VALIDITY_NOTE),
                                    reference_type=REFERENCE_TYPE, provenance=provenance)
    return inputs, reference


# ---------------------------------------------------------------------------------------------------------------- scoring
def rel_on_torch(pred, target, sel):
    """reb/real_study.py:248-256: per-record vector relative L2 on a boolean selection (B, H, W) or (H, W), torch."""
    if sel.dim() == 2:
        sel = sel[None].expand(pred.shape[0], -1, -1)
    w = sel[:, None].to(pred.dtype)
    num = (((pred - target) ** 2) * w).flatten(1).sum(1).sqrt()
    den = ((target ** 2) * w).flatten(1).sum(1).sqrt().clamp_min(1e-12)
    return num / den


def partition_errors(prediction: MeasurementPrediction, reference: EvaluationReference, region: np.ndarray, *,
                     arithmetic: str = "float64", batch: int = 32) -> dict:
    """Per record (in the prediction's order): rel_E_hidden and rel_outE_hidden (the hidden cells of the scoring support
    inside / outside E), with the hidden cell counts. ``float64`` is the measurement scorer's arithmetic; ``torch_float32``
    the campaign's network arithmetic (batches of ``batch`` records). A region without hidden cells is NaN (rex rule); a
    non-finite prediction on a scored region is a counted failure (NaN), never dropped."""
    from .scoring import _align
    E = np.asarray(region, dtype=bool)
    order = _align(prediction, reference)
    n = len(order)
    out = {"rel_E_hidden": np.full(n, np.nan), "rel_outE_hidden": np.full(n, np.nan), "hidden_cells": np.zeros(n, dtype=np.int64),
           "E_hidden_cells": np.zeros(n, dtype=np.int64), "outE_hidden_cells": np.zeros(n, dtype=np.int64)}
    failures = []
    if arithmetic == "float64":
        for k in range(n):
            rk = order[k]
            sup = np.asarray(reference.support_for(rk), dtype=bool)
            hidden = sup & ~prediction.available[k]
            p = np.asarray(prediction.values[k], dtype=np.float64)
            r = np.asarray(reference.values[rk], dtype=np.float64)
            out["hidden_cells"][k] = int(hidden.sum())
            for name, m in (("E", hidden & E), ("outE", hidden & ~E)):
                out[f"{name}_hidden_cells"][k] = int(m.sum())
                if not m.any():
                    continue
                e = p[m] - r[m]
                if not np.isfinite(e).all():
                    failures.append({"record": prediction.records.record_id[k], "region": name, "reason": "non-finite prediction"})
                    continue
                out[f"rel_{name}_hidden"][k] = float(np.sqrt(np.sum(e * e)) / max(float(np.sqrt(np.sum(r[m] * r[m]))), 1e-12))
    elif arithmetic == "torch_float32":
        import torch
        Et = torch.as_tensor(E)
        for s in range(0, n, int(batch)):
            ks = list(range(s, min(n, s + int(batch))))
            rks = [order[k] for k in ks]
            pr = torch.as_tensor(np.ascontiguousarray(np.moveaxis(np.asarray(prediction.values[ks], dtype=np.float32), -1, 1)))
            tg = torch.as_tensor(np.ascontiguousarray(np.moveaxis(np.asarray(reference.values[rks], dtype=np.float32), -1, 1)))
            bad = ~torch.isfinite(pr).flatten(1).all(1)
            if bool(bad.any()):
                pr = pr.clone()
                pr[bad] = float("nan")
            sup = torch.as_tensor(np.stack([np.asarray(reference.support_for(rk), dtype=bool) for rk in rks]))
            hidden = sup & ~torch.as_tensor(np.asarray(prediction.available[ks], dtype=bool))
            he, ho = hidden & Et[None], hidden & ~Et[None]
            re_, ro = rel_on_torch(pr, tg, he).numpy(), rel_on_torch(pr, tg, ho).numpy()
            for j, k in enumerate(ks):
                out["hidden_cells"][k] = int(hidden[j].sum())
                out["E_hidden_cells"][k] = int(he[j].sum())
                out["outE_hidden_cells"][k] = int(ho[j].sum())
                out["rel_E_hidden"][k] = float(re_[j]) if out["E_hidden_cells"][k] else float("nan")
                out["rel_outE_hidden"][k] = float(ro[j]) if out["outE_hidden_cells"][k] else float("nan")
                if bool(bad[j]):
                    failures.append({"record": prediction.records.record_id[k], "region": "E / outE", "reason": "non-finite prediction"})
    else:
        raise ValueError("arithmetic must be float64 or torch_float32")
    out["failures"] = failures
    out["record_id"] = list(prediction.records.record_id)
    out["arithmetic"] = arithmetic
    out["partition"] = dict(PARTITION)
    return out


def partition_score(prediction: MeasurementPrediction, reference: EvaluationReference, region: np.ndarray, **score_options: Any) -> dict:
    """The measurement-interface report (:func:`pdeobs.measurements.score`, support V unchanged) with the predeclared
    partition of its hidden region added per record and aggregated with the same rule (run means, then the mean over runs)."""
    from .scoring import aggregate, score
    rep = score(prediction, reference, **score_options)
    if rep.get("status") != "valid":
        return rep
    part = partition_errors(prediction, reference, region)
    group_by = score_options.get("group_by", "run_id")
    groups = prediction.records.groups(group_by) if group_by else None
    for m in ("rel_E_hidden", "rel_outE_hidden"):
        rep["per_record"][m] = [None if not np.isfinite(x) else float(x) for x in part[m]]
        rep["aggregate"][m] = aggregate(part[m], groups)
    rep["per_record"]["E_hidden_cells"] = part["E_hidden_cells"].tolist()
    rep["per_record"]["outE_hidden_cells"] = part["outE_hidden_cells"].tolist()
    rep["region_partition"] = {"contract": REGION_CONTRACT, "partition": dict(PARTITION), "region_cells": int(np.asarray(region, dtype=bool).sum()),
                               "region_cells_sha256": region_cells_sha256(region), "failures": part["failures"], "label": LABEL}
    return rep


# ---------------------------------------------------------------------------------------------------------------- classical (vector form)
def v_index(support: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(flat indices of V, position of every grid cell in the V vector or -1) (rex/real5.py:633-636)."""
    vidx = np.flatnonzero(np.asarray(support, dtype=bool).ravel())
    pos = -np.ones(H * W, dtype=np.int64)
    pos[vidx] = np.arange(len(vidx))
    return vidx, pos


def v_vectors(u: np.ndarray, v: np.ndarray, support: np.ndarray) -> np.ndarray:
    """(N, 2d) float64 vectors (u on V, then v on V) of records (reb/real_study.py:447-449)."""
    vidx, _ = v_index(support)
    n = len(u)
    return np.concatenate([np.asarray(u).reshape(n, -1)[:, vidx], np.asarray(v).reshape(n, -1)[:, vidx]], axis=1).astype(np.float64)


def flat_mask(cells: np.ndarray, support: np.ndarray) -> np.ndarray:
    """(2d,) bool mask of the V vector: both components at the layout cells (rex/real5.py:655-663)."""
    vidx, pos = v_index(support)
    d = len(vidx)
    m = np.zeros(2 * d, dtype=bool)
    q = pos[np.asarray(cells, dtype=np.int64)]
    if (q < 0).any():
        raise MeasurementContractError("a layout cell outside V")
    m[q] = True
    m[q + d] = True
    return m


def region_vector(region: np.ndarray, support: np.ndarray) -> np.ndarray:
    """(2d,) bool: the cells of E & V in the V vector, both components (rex/real5.py:637-640)."""
    vidx, pos = v_index(support)
    d = len(vidx)
    evec = np.zeros(2 * d, dtype=bool)
    qE = pos[np.flatnonzero((np.asarray(region, dtype=bool) & np.asarray(support, dtype=bool)).ravel())]
    evec[qE] = True
    evec[qE + d] = True
    return evec


def training_sd(u: np.ndarray, v: np.ndarray) -> tuple:
    """The fixed per-channel scales of the NRMSE columns (rex/real5.py:767, 642): float32 standard deviations of the training
    u and v values, kept as numpy float32."""
    return (np.float32(float(np.float32(np.asarray(u).std()))), np.float32(float(np.float32(np.asarray(v).std()))))


def gappy_normal(mu: np.ndarray, U: np.ndarray, z: np.ndarray, m: np.ndarray, rank: int, reg: float) -> np.ndarray:
    """The study's gappy POD (reb/real_study.py:482-490; rex/real5.py:666-671): normal equations with ridge
    reg * trace(A^T A) / r."""
    Ur = U[:, :rank]
    A = Ur[m]
    c = np.linalg.solve(A.T @ A + reg * np.trace(A.T @ A) / rank * np.eye(rank), A.T @ (z - mu[m]))
    return mu + Ur @ c


def vector_scores(pred: np.ndarray, x: np.ndarray, m: np.ndarray, evec: np.ndarray, tr_std: Sequence) -> tuple:
    """rex/real5.py:696-708: (rel_hidden, rel_V, nrmse_u_hidden, nrmse_v_hidden, rel_E_hidden, rel_outE_hidden, hidden cells,
    E hidden cells, outE hidden cells) of one classical prediction on the V vector."""
    d = len(x) // 2
    hid = ~m
    e = pred - x
    rel_hidden = np.linalg.norm(e[hid]) / max(np.linalg.norm(x[hid]), 1e-12)
    rel_v = np.linalg.norm(e) / max(np.linalg.norm(x), 1e-12)
    hu, hv = hid[:d], hid[d:]
    nu = float(np.sqrt(np.mean(e[:d][hu] ** 2)) / tr_std[0])
    nv = float(np.sqrt(np.mean(e[d:][hv] ** 2)) / tr_std[1])
    he, ho = hid & evec, hid & ~evec
    rel_e = np.linalg.norm(e[he]) / max(np.linalg.norm(x[he]), 1e-12) if he.any() else float("nan")
    rel_o = np.linalg.norm(e[ho]) / max(np.linalg.norm(x[ho]), 1e-12) if ho.any() else float("nan")
    return float(rel_hidden), float(rel_v), nu, nv, float(rel_e), float(rel_o), int(hid[:d].sum()), int(he[:d].sum()), int(ho[:d].sum())


def fit_classical(train_u: np.ndarray, train_v: np.ndarray, support: np.ndarray, *, rank: int = COV_RANK) -> dict:
    """The covariance fit of the classical step (rex/real5.py:760-767): CovarianceReconstructor(rank).fit on the training V
    vectors (float64), the training mean vector and the fixed NRMSE scales. Training records only."""
    from ..revision.covariance import CovarianceReconstructor
    Xtr = v_vectors(train_u, train_v, support)
    cov = CovarianceReconstructor(rank=int(rank)).fit(Xtr)
    tail = 1.0 - float(cov.lam.sum()) / float(((Xtr - cov.mu) ** 2).sum() / (len(Xtr) - 1))
    return {"cov": cov, "mean": Xtr.mean(0), "tr_std": training_sd(train_u, train_v), "tail": tail, "train_records": int(len(Xtr)),
            "rank": int(cov.U.shape[1])}


def selection_records(n_validation: int) -> list[int]:
    """Validation records of the selection: 0, s, 2s, ... with s = max(1, n // 300) (rex/real5.py:776-778)."""
    step = max(1, int(n_validation) // 300)
    return list(range(0, int(n_validation), step))


def classical_selection(fitted: Mapping[str, Any], X_val: np.ndarray, keys_val: Sequence[str], view: str, support: np.ndarray,
                        region: np.ndarray | None = None, *, cov_regs: Sequence[float] = COV_REGS, gappy_ranks: Sequence[int] = GAPPY_RANKS,
                        gappy_regs: Sequence[float] = GAPPY_REGS) -> dict:
    """The REAL-5 rule (rex/real5.py:674-693, 776-803): on the selection records of the VALIDATION part with the layouts of
    ``view``, the covariance reg by the mean relative L2 over the whole V vector (CovarianceReconstructor.coefficients,
    np.argmin), and the gappy POD (rank, reg) by the first strict minimum over ranks then regs. Written before any test
    record is read."""
    cov = fitted["cov"]
    sel_idx = selection_records(len(X_val))
    ce, ge = [], []
    for n in sel_idx:
        cells = view_cells(view, keys_val[n], support, region)
        m = flat_mask(cells, support)
        t = X_val[n]
        ce.append([float(np.linalg.norm(cov.mu + cov.U @ c - t) / max(np.linalg.norm(t), 1e-300)) for c in cov.coefficients(t[m], m, list(cov_regs))])
        g = []
        for r in gappy_ranks:
            for reg in gappy_regs:
                pr = gappy_normal(cov.mu, cov.U, t[m], m, r, reg)
                g.append(float(np.linalg.norm(pr - t) / np.linalg.norm(t)))
        ge.append(g)
    ce_a, ge_a = np.array(ce), np.array(ge)
    cov_scores = ce_a.mean(0)
    cov_reg = float(cov_regs[int(np.argmin(cov_scores))])
    best = None
    k = 0
    for r in gappy_ranks:
        for reg in gappy_regs:
            sc = float(ge_a[:, k].mean())
            k += 1
            if best is None or sc < best[0]:
                best = (sc, r, reg)
    return {"view": view, "cov": {"reg": cov_reg, "scores": dict(zip(map(str, cov_regs), cov_scores.tolist())), "records": len(sel_idx)},
            "gappy": {"rank": best[1], "reg": best[2], "val": best[0],
                      "scores": {"%d|%g" % (r, g): float(ge_a[:, i].mean()) for i, (r, g) in enumerate((r, g) for r in gappy_ranks for g in gappy_regs)}},
            "selection": {"cov_reg": cov_reg, "gappy_rank": best[1], "gappy_reg": best[2]}, "population": "validation",
            "rule": "validation records 0, s, 2s, ... (s = max(1, n // 300)); covariance: mean relative L2 over V (argmin); gappy: first "
                    "strict minimum over ranks then regs (reb/real_study.py:476-494; rex/real5.py:774-803)"}


def classical_predictions(fitted: Mapping[str, Any], x: np.ndarray, cells: np.ndarray, support: np.ndarray, selection: Mapping[str, Any]) -> dict:
    """The four classical predictions of one record on the V vector (rex/real5.py:711-739): training mean, covariance
    (latent solve at the selected reg), gappy POD (normal equations at the selected rank / reg), per-channel linear
    interpolation in physical coordinates with nearest fallback."""
    from scipy.interpolate import griddata
    cov = fitted["cov"]
    vidx, pos = v_index(support)
    d = len(vidx)
    vy, vx = np.unravel_index(vidx, (H, W))
    q = np.stack([vy * DY, vx * DX], 1)
    cells = np.asarray(cells, dtype=np.int64)
    m = flat_mask(cells, support)
    z = x[m]
    preds = {"train_mean": fitted["mean"], "covariance": cov.predict(z, m, reg=selection["cov_reg"]),
             "gappy_pod": gappy_normal(cov.mu, cov.U, z, m, int(selection["gappy_rank"]), float(selection["gappy_reg"]))}
    yy, xx = np.unravel_index(cells, (H, W))
    pts = np.stack([yy * DY, xx * DX], 1)
    ipred = []
    for off in (0, d):
        zc = x[pos[cells] + off]
        lin = griddata(pts, zc, q, method="linear")
        bad = ~np.isfinite(lin)
        if bad.any():
            lin[bad] = griddata(pts, zc, q[bad], method="nearest")
        ipred.append(lin)
    preds["interp_linear_nearest"] = np.concatenate(ipred)
    return preds


def classical_rows(fitted: Mapping[str, Any], X: np.ndarray, keys: Sequence[str], view: str, support: np.ndarray, region: np.ndarray,
                   selection: Mapping[str, Any]) -> list[list]:
    """Per record and method: [method, view, key, rel_hidden, rel_V, nrmse_u_hidden, nrmse_v_hidden, rel_E_hidden,
    rel_outE_hidden, hidden_cells, E_hidden_cells, outE_hidden_cells]: the columns of rex real5 classical/per_record.csv.gz
    without part / population / phys_run (join on method, part, view, key; rex/real5.py:92-93, 711-743)."""
    evec = region_vector(region, support)
    rows = []
    for n, key in enumerate(keys):
        cells = view_cells(view, key, support, region)
        m = flat_mask(cells, support)
        preds = classical_predictions(fitted, X[n], cells, support, selection)
        for name in CLASSICAL:
            rows.append([name, view, key, *vector_scores(preds[name], X[n], m, evec, fitted["tr_std"])])
    return rows


# ---------------------------------------------------------------------------------------------------------------- command line
def main(argv: Sequence[str] | None = None) -> int:
    from .realpdebench import load_prepared, load_support
    ap = argparse.ArgumentParser(prog="python -m pdeobs.measurements.regions", description="XW256 near-wake exclusion (REAL-5, E-0007)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="recompute E from the store's support.json and run the freeze checks (optionally against frozen_xw256.json)")
    c.add_argument("--store", required=True)
    c.add_argument("--frozen", default=None)
    v = sub.add_parser("convert", help="write XW256 inputs.npz and reference.npz for one part (compute storage only; not redistributed)")
    v.add_argument("--store", required=True)
    v.add_argument("--part", required=True, choices=("train", "validation", "test_in", "test_out"))
    v.add_argument("--runs", default=None)
    v.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    support, info = load_support(a.store)
    E = region_from_support(info)
    if a.cmd == "check":
        rep = check_region(E, support)
        if a.frozen:
            rep["frozen"] = check_frozen(json.loads(Path(a.frozen).read_text(encoding="utf-8")), E, support)
        print(json.dumps(rep, indent=1))
        return 0 if rep["ok"] and (not a.frozen or rep["frozen"]["pass"]) else 1
    frames = load_prepared(a.store, a.part)
    runs = None if a.runs is None else {r.strip() for r in a.runs.split(",") if r.strip()}
    index = None if runs is None else [i for i, r in enumerate(frames["run"]) if str(r) in runs]
    inputs, reference = xw_inputs(frames, a.part, support, info, E, index=index, store=str(a.store))
    out = Path(a.out)
    inputs.save(out / "inputs.npz")
    reference.save(out / "reference.npz")
    print(json.dumps({"inputs": str(out / "inputs.npz"), "reference": str(out / "reference.npz"), "summary": inputs.summary()}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["CLASSICAL", "COV_REGS", "COV_RANK", "EXPECTED", "E_RULE", "FROZEN_CENTRE", "GAPPY_RANKS", "GAPPY_REGS", "K", "LABEL", "PARTITION",
           "REGION_CONTRACT", "U256X", "VIEWS5", "XW", "check_frozen", "check_region", "classical_predictions", "classical_rows",
           "classical_selection", "fit_classical", "flat_mask", "gappy_normal", "near_wake_region", "partition_errors", "partition_score",
           "region_cells_sha256", "region_from_support", "region_vector", "rel_on_torch", "selection_records", "training_sd", "v_index",
           "v_vectors", "vector_scores", "view_cells", "xw_cells", "xw_inputs"]
