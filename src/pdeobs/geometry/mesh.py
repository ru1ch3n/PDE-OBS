"""Solid parts described by tetrahedral finite-element meshes, and planar sections of their nodal fields.

PDE-OBS records are fields on a regular 2-D grid. This module turns a 3-D finite-element solution into such a grid: a
plane cuts the part, every grid cell centre on the plane is located in a tetrahedron, and the nodal field is evaluated
there with the element's own shape functions (linear for 4-node, quadratic for 10-node tetrahedra). Cells whose centre
lies in no tetrahedron are outside the part.

Contents
- :class:`MeshCase`: one part (nodes, linear or quadratic tetrahedra, nodal fields, units, provenance).
- :func:`tet_shape_functions`: shape functions of the 4- and 10-node tetrahedron from barycentric coordinates.
- :func:`sample_plane`: grid sampling of nodal fields on an axis-aligned plane.

NumPy / SciPy only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Mapping, Sequence

import numpy as np

# mid-side nodes 4..9 of a quadratic tetrahedron and the corner pair of their edge (VTK / Nastran CTETRA order)
TET10_EDGES = ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))
AXES = ("x", "y", "z")
# in-plane axes (columns, rows) of a section normal to each axis
IN_PLANE = {"x": ("y", "z"), "y": ("x", "z"), "z": ("x", "y")}
BARY_TOL = 1e-7


class GeometryContractError(ValueError):
    """Inputs that do not satisfy the mesh-case contract."""


@dataclass(frozen=True, eq=False)
class MeshCase:
    """One solid part: ``vertices`` (N, 3), ``cells`` (E, 4) or (E, 10) node ids, nodal ``fields`` name -> (N,)."""

    case_id: str
    vertices: np.ndarray
    cells: np.ndarray
    fields: Mapping[str, np.ndarray]
    surface_faces: np.ndarray | None = None
    units: Mapping[str, str] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        v, c = np.asarray(self.vertices), np.asarray(self.cells)
        if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
            raise GeometryContractError(f"{self.case_id}: vertices must be a finite (N, 3) array, got {v.shape}")
        if c.ndim != 2 or c.shape[1] not in (4, 10) or c.size == 0:
            raise GeometryContractError(f"{self.case_id}: cells must be (E, 4) or (E, 10), got {c.shape}")
        if c.min() < 0 or c.max() >= len(v):
            raise GeometryContractError(f"{self.case_id}: cell node ids out of range")
        for k, a in self.fields.items():
            a = np.asarray(a)
            if a.shape != (len(v),):
                raise GeometryContractError(f"{self.case_id}: field {k!r} has shape {a.shape}, expected ({len(v)},)")
            if not np.isfinite(a).all():
                raise GeometryContractError(f"{self.case_id}: field {k!r} has non-finite values")

    @property
    def n_nodes(self) -> int:
        return int(len(self.vertices))

    @cached_property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        v = np.asarray(self.vertices, dtype=np.float64)
        return v.min(0), v.max(0)

    @cached_property
    def corner_nodes(self) -> np.ndarray:
        return np.unique(np.asarray(self.cells)[:, :4])

    @cached_property
    def midnode_map(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(mid-side node ids, first corner, second corner) of quadratic tetrahedra; empty for linear ones."""
        c = np.asarray(self.cells)
        if c.shape[1] == 4:
            e = np.zeros(0, dtype=np.int64)
            return e, e, e
        mid = np.concatenate([c[:, 4 + i] for i in range(6)])
        a = np.concatenate([c[:, p] for p, _ in TET10_EDGES])
        b = np.concatenate([c[:, q] for _, q in TET10_EDGES])
        mid, first = np.unique(mid, return_index=True)
        return mid, a[first], b[first]

    def midpoint_check(self) -> dict[str, float]:
        """How far mid-side nodes sit from the midpoint of their edge, relative to the median edge length (a check of the
        assumed node order; curved boundary edges give small non-zero values)."""
        mid, a, b = self.midnode_map
        if not len(mid):
            return {"midnodes": 0}
        v = np.asarray(self.vertices, dtype=np.float64)
        dev = np.linalg.norm(v[mid] - 0.5 * (v[a] + v[b]), axis=1)
        edge = np.linalg.norm(v[a] - v[b], axis=1)
        med = float(np.median(edge))
        return {"midnodes": int(len(mid)), "median_edge": med, "median_dev_rel": float(np.median(dev) / med),
                "p99_dev_rel": float(np.quantile(dev, 0.99) / med), "max_dev_rel": float(dev.max() / med)}

    def describe(self) -> dict[str, Any]:
        lo, hi = self.bounds
        return {"case_id": self.case_id, "nodes": self.n_nodes, "cells": int(len(self.cells)), "cell_nodes": int(self.cells.shape[1]),
                "corner_nodes": int(len(self.corner_nodes)), "bounds_lo": lo.tolist(), "bounds_hi": hi.tolist(),
                "fields": sorted(self.fields), "units": dict(self.units)}


def tet_shape_functions(bary: np.ndarray, nodes: int) -> np.ndarray:
    """Shape functions (P, nodes) of the 4- or 10-node tetrahedron at barycentric coordinates ``bary`` (P, 4)."""
    L = np.asarray(bary, dtype=np.float64)
    if nodes == 4:
        return L
    if nodes != 10:
        raise GeometryContractError(f"tetrahedra have 4 or 10 nodes, not {nodes}")
    corner = L * (2.0 * L - 1.0)
    edge = np.stack([4.0 * L[:, a] * L[:, b] for a, b in TET10_EDGES], axis=1)
    return np.concatenate([corner, edge], axis=1)


def cell_centres(lo: float, hi: float, n: int) -> np.ndarray:
    """Centres of ``n`` equal cells covering [lo, hi]."""
    if not hi > lo or n < 1:
        raise GeometryContractError(f"invalid grid axis [{lo}, {hi}] with {n} cells")
    return lo + (np.arange(n) + 0.5) * ((hi - lo) / n)


def sample_plane(case: MeshCase, axis: str, offset: float, u_centres: np.ndarray, v_centres: np.ndarray,
                 names: Sequence[str]) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Evaluate nodal fields at the grid points of the plane ``<axis> = offset``.

    The grid has rows along the second in-plane axis (``v_centres``) and columns along the first (``u_centres``), see
    :data:`IN_PLANE`. Returns ``inside`` (H, W) bool, a dict ``name -> (H, W)`` of field values (0 outside the part) and a
    small info dict. A grid point belongs to the first tetrahedron whose straight-edged corner tetrahedron contains it
    (barycentric coordinates >= -1e-7, the most interior one when several do); the value is the element interpolation with
    the barycentric coordinates of that corner tetrahedron, which is exact for straight-edged elements.
    """
    if axis not in IN_PLANE:
        raise GeometryContractError(f"axis must be one of {AXES}, not {axis!r}")
    missing = [n for n in names if n not in case.fields]
    if missing:
        raise GeometryContractError(f"{case.case_id}: fields {missing} not available")
    a = AXES.index(axis)
    ua, va = (AXES.index(n) for n in IN_PLANE[axis])
    u_c, v_c = np.asarray(u_centres, dtype=np.float64), np.asarray(v_centres, dtype=np.float64)
    H, W = len(v_c), len(u_c)
    du, dv = (u_c[1] - u_c[0] if W > 1 else 1.0), (v_c[1] - v_c[0] if H > 1 else 1.0)
    vert = np.asarray(case.vertices, dtype=np.float64)
    cells = np.asarray(case.cells)
    P = vert[cells[:, :4]]                                   # (E, 4, 3)
    span = np.ptp(vert[:, a]) or 1.0
    eps = 1e-9 * span
    cand = np.flatnonzero((P[:, :, a].min(1) <= offset + eps) & (P[:, :, a].max(1) >= offset - eps))
    inside = np.zeros((H, W), dtype=bool)
    values = {n: np.zeros((H, W), dtype=np.float64) for n in names}
    info = {"axis": axis, "offset": float(offset), "cut_cells": int(len(cand)), "grid_points_tested": 0}
    if not len(cand):
        info["inside_cells"] = 0
        return inside, values, info
    Pc = P[cand]
    j0 = np.clip(np.ceil((Pc[:, :, ua].min(1) - u_c[0]) / du - 1e-9).astype(np.int64), 0, W)
    j1 = np.clip(np.floor((Pc[:, :, ua].max(1) - u_c[0]) / du + 1e-9).astype(np.int64), -1, W - 1)
    i0 = np.clip(np.ceil((Pc[:, :, va].min(1) - v_c[0]) / dv - 1e-9).astype(np.int64), 0, H)
    i1 = np.clip(np.floor((Pc[:, :, va].max(1) - v_c[0]) / dv + 1e-9).astype(np.int64), -1, H - 1)
    nj, ni = np.maximum(j1 - j0 + 1, 0), np.maximum(i1 - i0 + 1, 0)
    count = nj * ni
    keep = count > 0
    cand, Pc, j0, i0, nj, count = cand[keep], Pc[keep], j0[keep], i0[keep], nj[keep], count[keep]
    total = int(count.sum())
    info["grid_points_tested"] = total
    if not total:
        info["inside_cells"] = 0
        return inside, values, info
    t = np.repeat(np.arange(len(cand)), count)
    local = np.arange(total) - np.repeat(np.cumsum(count) - count, count)
    jj = j0[t] + local % nj[t]
    ii = i0[t] + local // nj[t]
    point = np.empty((total, 3))
    point[:, a] = offset
    point[:, ua] = u_c[jj]
    point[:, va] = v_c[ii]
    A = Pc[:, 0, :]
    M = np.stack([Pc[:, 1] - A, Pc[:, 2] - A, Pc[:, 3] - A], axis=2)     # columns: edges from corner 0
    det = np.linalg.det(M)
    ok = np.abs(det) > 1e-14 * span ** 3
    Minv = np.zeros_like(M)
    Minv[ok] = np.linalg.inv(M[ok])
    lam = np.einsum("pij,pj->pi", Minv[t], point - A[t])
    L = np.concatenate([1.0 - lam.sum(1, keepdims=True), lam], axis=1)
    good = ok[t] & (L.min(1) >= -BARY_TOL)
    if not good.any():
        info["inside_cells"] = 0
        return inside, values, info
    idx = np.flatnonzero(good)
    flat = ii[idx] * W + jj[idx]
    order = np.lexsort((-L[idx].min(1), flat))               # per grid cell, the most interior containing element first
    flat_sorted = flat[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = flat_sorted[1:] != flat_sorted[:-1]
    pick = idx[order[first]]
    cell_flat = flat_sorted[first]
    N = tet_shape_functions(L[pick], cells.shape[1])
    nodes = cells[cand[t[pick]]]                             # (Q, 4|10)
    inside.ravel()[cell_flat] = True
    for n in names:
        f = np.asarray(case.fields[n], dtype=np.float64)
        values[n].ravel()[cell_flat] = (N * f[nodes]).sum(1)
    info["inside_cells"] = int(len(cell_flat))
    info["degenerate_cells_skipped"] = int((~ok).sum())
    return inside, values, info
