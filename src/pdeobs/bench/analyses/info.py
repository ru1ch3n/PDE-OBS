"""Coverage and Gaussian information measures of observation layouts (component A01, REV-INFO) over
:mod:`pdeobs.revision.information` (the module of the information-measure change 75f3de3, included byte-identical).

Per layout, with the training covariance on the retained modes (C = U diag(lam) U^T, rank 2,048 in REV-INFO) as prior and
a fixed diagnostic noise sigma (REV-INFO: 0.01 x s_train, independent of the layout):
    prior risk                tr(W C) on the retained modes (W = indicator of the evaluation region)
    posterior risk            tr(W C_post), C_post = C - C S^T (S C S^T + sigma^2 I)^-1 S C
    information share         1 - tr(W C_post) / tr(W C)
    noiseless posterior risk  the pseudoinverse limit with the declared tolerance (a separate diagnostic)
    coverage                  Q2 (mean squared distance to the nearest sensor), fill distance, nearest-distance percentiles
Nothing here reads a test field: inputs are masks and the training basis.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from ..catalog import Unavailable

NOISE_REL = 0.01
RANK = 2048


def _module():
    try:
        from ...revision import information as F
    except ImportError as exc:  # pragma: no cover - present on this branch
        raise Unavailable("analysis 'info' needs pdeobs.revision.information (the information-measure change 75f3de3); it is not in this tree") from exc
    return F


def basis(train_fields: np.ndarray, rank: int = RANK) -> dict[str, np.ndarray]:
    """(mu, U, lam) of the training covariance: pdeobs.revision.covariance.CovarianceReconstructor(rank).fit (training split only)."""
    from ...revision.covariance import CovarianceReconstructor
    X = np.asarray(train_fields, dtype=np.float64).reshape(len(train_fields), -1)
    rec = CovarianceReconstructor(rank=rank).fit(X)
    return {"mu": rec.mu, "U": rec.U, "lam": rec.lam}


def layout_information(mask: np.ndarray, U: np.ndarray, lam: np.ndarray, *, sigma: float, region: np.ndarray | None = None,
                       periodic: bool = False, boundary: bool = True) -> dict[str, Any]:
    """The REV-INFO quantities of one (H, W) mask (table A of reproduce/october/analyze_information.py at 75f3de3)."""
    F = _module()
    m = np.asarray(mask, dtype=bool)
    region2d = np.ones_like(m) if region is None else np.asarray(region, dtype=bool)
    g, energy = F.weight_diag(U, lam, region2d.ravel())
    scored = "region"
    if energy > 1e-12:  # the diagonal form of F^T W F needs modes that vanish outside the region; otherwise score every cell
        g, region2d, scored = np.asarray(lam, dtype=np.float64), np.ones_like(region2d), "all cells (modes do not vanish outside the region)"
    L = F.Layout(U, lam, np.flatnonzero(m.ravel()), g=g)
    geo = F.geometry(m, periodic, region2d, boundary=boundary)
    prior = L.prior_risk()
    post = L.posterior_risk(float(sigma))
    post0 = L.posterior_risk_noiseless()
    return {**geo, "modes": int(L.r), "sigma": float(sigma), "prior_risk": prior, "posterior_risk": post, "information_share": 1.0 - post / prior,
            "posterior_risk_noiseless": post0, "information_share_noiseless": 1.0 - post0 / prior, "numerical_rank": L.numerical_rank(),
            "outside_energy": float(energy), "scored": scored}


def run(config: Mapping[str, Any]) -> dict[str, Any]:
    """Analysis entry: config = {"basis": <npz with U, lam (and s_train)>, "pde": ..., "layouts": ["U256", ...], "parents": [...],
    "grid": 128, "sigma": <value> | "sigma_rel": 0.01 with "s_train"}. Layout masks come from bench.observe (identities only)."""
    from ..observe import masks, observation
    from ...revision.v2masks import eligible
    b = np.load(config["basis"], allow_pickle=False)
    U, lam = b["U"], b["lam"]
    s_train = float(config.get("s_train", b["s_train"] if "s_train" in b.files else np.nan))
    sigma = float(config["sigma"]) if "sigma" in config else float(config.get("sigma_rel", NOISE_REL)) * s_train
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("info needs a positive sigma (sigma, or sigma_rel with the slice's s_train)")
    pde, n = config["pde"], int(config.get("grid", 128))
    region = eligible(pde, n)
    periodic = pde not in ("poisson", "darcy")
    rows = []
    for lay in config["layouts"]:
        spec = observation(f"v2:{lay}")
        blk = masks(spec, pde=pde, parents=list(config["parents"]), n=n)
        for pid, m in zip(blk.parent_ids, blk.masks):
            rows.append({"parent_id": pid, "layout": spec.name, **layout_information(m, U, lam, sigma=sigma, region=region, periodic=periodic)})
    return {"analysis": "info", "pde": pde, "grid": n, "sigma": sigma, "noise_rel": config.get("sigma_rel", NOISE_REL), "modes": int(U.shape[1]),
            "rows": rows}


__all__ = ["NOISE_REL", "RANK", "basis", "layout_information", "run"]
