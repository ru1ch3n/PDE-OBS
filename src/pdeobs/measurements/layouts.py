"""Observation layouts inside a declared domain, and the explicit adapter from physical coordinates to grid cells.

Layout kinds (flat row-major cell indices, sorted, all inside ``domain``; the definitions of the REV-REAL study, which
use the V2 family rules on the rectangle):

    uniform    K cells drawn without replacement, uniformly among the domain cells
    clustered  K cells by Gumbel-top-K on log weights of a mixture of ``clusters`` isotropic Gaussians whose centres are
               uniform on the bounding box of the domain; scale = ``sigma`` x (H, W)
    lattice    a side x side lattice (side = round(sqrt(K))) of cell centres, each snapped to the nearest unused domain
               cell; deterministic (the generator is not used)

The generator is supplied by the caller, so a study can reproduce its own seeding exactly (see
``pdeobs.measurements.realpdebench.layout_rng``). Measured data usually arrive with their own sensor positions; then
build ``available`` directly, or map coordinates with :func:`cells_from_coordinates`.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .contract import GridSpec, MeasurementContractError

KINDS = {"U": "uniform", "C": "clustered", "G": "lattice", "uniform": "uniform", "clustered": "clustered", "lattice": "lattice"}


def _domain_index(domain: np.ndarray) -> np.ndarray:
    dom = np.asarray(domain, dtype=bool)
    if dom.ndim != 2:
        raise MeasurementContractError("domain must be (H, W)")
    return np.flatnonzero(dom.ravel())


def uniform_cells(domain: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    idx = _domain_index(domain)
    _check_count(idx, count)
    return np.sort(rng.permutation(idx)[:count])


def clustered_cells(domain: np.ndarray, count: int, rng: np.random.Generator, *, clusters: int = 4, sigma: float = 0.08) -> np.ndarray:
    dom = np.asarray(domain, dtype=bool)
    h, w = dom.shape
    idx = _domain_index(dom)
    _check_count(idx, count)
    coords = np.stack(np.unravel_index(idx, (h, w)), axis=1).astype(np.float64)
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    centres = rng.uniform(lo, hi, size=(clusters, 2))
    scale = sigma * np.array([h, w], dtype=np.float64)
    ex = -0.5 * np.sum(((coords[:, None, :] - centres[None, :, :]) / scale) ** 2, axis=-1)
    m = ex.max(axis=1)
    logw = m + np.log(np.exp(ex - m[:, None]).mean(axis=1))
    u = np.clip(rng.random(len(idx)), np.finfo(float).tiny, 1 - np.finfo(float).eps)
    k = logw - np.log(-np.log(u))
    return np.sort(idx[np.lexsort((idx, -k))][:count])


def lattice_cells(domain: np.ndarray, count: int) -> np.ndarray:
    dom = np.asarray(domain, dtype=bool)
    h, w = dom.shape
    idx = _domain_index(dom)
    side = int(round(count ** 0.5))
    if side * side != count:
        raise MeasurementContractError(f"a lattice layout needs a square count, got {count}")
    _check_count(idx, count)
    rows = np.floor((np.arange(side) + 0.5) * h / side).astype(int)
    cols = np.floor((np.arange(side) + 0.5) * w / side).astype(int)
    vr, vc = np.unravel_index(idx, (h, w))
    chosen = []
    taken = np.zeros(len(idx), dtype=bool)
    for r in rows:
        for c in cols:
            d = (vr - r) ** 2 + (vc - c) ** 2 + 1e12 * taken
            j = int(np.argmin(d))
            taken[j] = True
            chosen.append(idx[j])
    return np.sort(np.asarray(chosen))


def _check_count(idx: np.ndarray, count: int) -> None:
    if int(count) < 1 or int(count) > len(idx):
        raise MeasurementContractError(f"cannot place {count} locations in a domain of {len(idx)} cells")


def sample_cells(kind: str, count: int, domain: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    name = KINDS.get(kind)
    if name == "uniform":
        return uniform_cells(domain, count, rng)
    if name == "clustered":
        return clustered_cells(domain, count, rng)
    if name == "lattice":
        return lattice_cells(domain, count)
    raise MeasurementContractError(f"unknown layout kind {kind!r}; known: {sorted(set(KINDS.values()))}")


def availability(cells: Sequence[np.ndarray], grid_shape: Sequence[int]) -> np.ndarray:
    """List of flat cell-index arrays (one per record) -> (N, H, W) bool availability."""
    h, w = (int(v) for v in grid_shape)
    out = np.zeros((len(cells), h * w), dtype=bool)
    for k, c in enumerate(cells):
        c = np.asarray(c, dtype=np.int64)
        if c.size and (c.min() < 0 or c.max() >= h * w):
            raise MeasurementContractError(f"record {k}: cell index outside the {h}x{w} grid")
        if len(np.unique(c)) != len(c):
            raise MeasurementContractError(f"record {k}: repeated cell index")
        out[k, c] = True
    return out.reshape(len(cells), h, w)


def cells_from_coordinates(points: np.ndarray, grid: GridSpec, *, tolerance: float = 0.25) -> np.ndarray:
    """Map physical sensor coordinates (K, 2), in the grid's axis order, onto grid cells.

    A point is accepted only if it lies within ``tolerance`` x spacing of a cell centre along both axes and inside the
    grid; anything else raises (no silent interpolation or re-gridding). Two points on one cell also raise."""
    if grid.spacing is None or grid.origin is None:
        raise MeasurementContractError("mapping coordinates needs a grid with spacing and origin")
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
        raise MeasurementContractError("points must be a finite (K, 2) array in the grid's axis order")
    f = (p - np.asarray(grid.origin)) / np.asarray(grid.spacing)
    ij = np.rint(f).astype(np.int64)
    off = np.abs(f - ij)
    bad = (off > tolerance).any(axis=1)
    if bad.any():
        raise MeasurementContractError(f"{int(bad.sum())} point(s) are not on a cell centre (largest offset {float(off.max()):.3g} "
                                       f"cell(s) > tolerance {tolerance}); interpolate onto the grid with an explicit, documented "
                                       "method before using this interface")
    h, w = grid.shape
    inside = (ij[:, 0] >= 0) & (ij[:, 0] < h) & (ij[:, 1] >= 0) & (ij[:, 1] < w)
    if not inside.all():
        raise MeasurementContractError(f"{int((~inside).sum())} point(s) fall outside the grid")
    flat = ij[:, 0] * w + ij[:, 1]
    if len(np.unique(flat)) != len(flat):
        raise MeasurementContractError("two or more points map to the same grid cell")
    return flat


__all__ = ["KINDS", "availability", "cells_from_coordinates", "clustered_cells", "lattice_cells", "sample_cells", "uniform_cells"]
