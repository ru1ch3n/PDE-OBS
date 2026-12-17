"""Grid kinds of :mod:`pdeobs.bench` behind one registry, so a kind can be renamed without touching its users.

Kinds (registry ``grids``, keys ``grid:<label>``):
  grid:regular_2d    bounded 2-D grid (the V2 / RPB Dirichlet slices; the measured-data rectangle); the only kind that
                     :class:`pdeobs.measurements.GridSpec` accepts
  grid:periodic_2d   the unit periodic square of the paper temporal families (Heat, Burgers, reaction-diffusion,
                     Navier-Stokes): 128^2 cell-centred nodes (j + 0.5) / n, spectral derivatives
  grid:periodic_1d   the periodic interval [0, L) of the native 1-D Kuramoto-Sivashinsky extension (pf5_ks_v1): 128 nodes
                     x_j = L j / N with L = 22, spectral derivatives. One-dimensional data are never duplicated into 2-D.

The label ``periodic_1d`` is PROVISIONAL: the PI decision on the KS grid kind is open (design section 5, item 6). Every KS
object reads its kind from :data:`KS_GRID_KIND`, never from a literal. A rename is one change here: register the new
canonical key and put the old key into :data:`GRID_ALIASES` (one-directional; resolving an alias warns with
:class:`pdeobs.bench.keys.AliasNotice`, as the method alias ``senseiver`` -> ``senseiver_v2`` does).

The registry is a :class:`pdeobs.bench.keys.KeyedRegistry` owned by this module; the global ``pdeobs.registry.REGISTRIES``
stays unchanged.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from ..keys import AliasNotice, BenchKeyError, KeyedRegistry, canonical

GRID_CONTRACT = "pdeobs-bench-grid/1"


@dataclass(frozen=True)
class GridKind:
    key: str
    dim: int
    periodic: bool
    domain: str
    nodes: str
    derivatives: str
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "dim": self.dim, "periodic": self.periodic, "domain": self.domain, "nodes": self.nodes,
                "derivatives": self.derivatives, "note": self.note, "contract": GRID_CONTRACT}


GRID_KINDS: KeyedRegistry[GridKind] = KeyedRegistry("grids")
for _k in (
    GridKind("grid:regular_2d", 2, False, "bounded rectangle (V2 / RPB Dirichlet slices, measured-data rectangle)",
             "regular cells; V2: 128^2 or 64^2 with the Dirichlet ring never observed", "finite differences / none (method-specific)",
             "the kind accepted by pdeobs.measurements.GridSpec"),
    GridKind("grid:periodic_2d", 2, True, "unit periodic square [0, 1)^2 of the paper temporal families",
             "cell-centred (j + 0.5) / n, rows = y, columns = x (pdeobs.pdes.common.grid)", "spectral (rfft2), 2/3 dealiasing in the solvers"),
    GridKind("grid:periodic_1d", 1, True, "periodic interval [0, L), L = 22 (pf5_ks_v1)", "x_j = L j / N, N = 128",
             "spectral (rfft), 2/3 dealiasing in the ETDRK4 solver",
             "PROVISIONAL label (PI decision on the KS grid kind open); 1-D records are never duplicated into 2-D"),
):
    GRID_KINDS.add(_k.key, _k)

# One-directional aliases old key -> canonical key (empty until the PI renames a kind).
GRID_ALIASES: dict[str, str] = {}

KS_GRID_KIND = "grid:periodic_1d"       # the only place the KS kind is named
PAPER_GRID_KIND = "grid:periodic_2d"


def grid_kind(key: str) -> GridKind:
    """The kind of ``key`` (``grid:periodic_1d``, ``periodic_1d`` ...). An alias resolves with an :class:`AliasNotice`."""
    k = canonical(key if ":" in str(key) else "grid:%s" % key)
    if k in GRID_ALIASES:
        warnings.warn("grid kind alias %r resolved to %r (one-directional)" % (k, GRID_ALIASES[k]), AliasNotice, stacklevel=2)
        k = GRID_ALIASES[k]
    return GRID_KINDS.get(k)


@dataclass(frozen=True)
class Grid:
    """A concrete grid: kind key, shape (one entry per axis), physical extent per axis and the node rule."""

    kind: str
    shape: tuple[int, ...]
    length: tuple[float, ...]
    nodes: str
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        gk = grid_kind(self.kind)
        object.__setattr__(self, "kind", gk.key)
        shape = tuple(int(s) for s in self.shape)
        if len(shape) != gk.dim or min(shape) < 1:
            raise BenchKeyError("%s is %d-dimensional; shape %r does not fit" % (gk.key, gk.dim, self.shape))
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "length", tuple(float(v) for v in self.length))

    @property
    def dim(self) -> int:
        return len(self.shape)

    @property
    def periodic(self) -> bool:
        return grid_kind(self.kind).periodic

    def coordinates(self) -> tuple[np.ndarray, ...]:
        """Node coordinates per axis (1-D: x_j = L j / N; periodic 2-D: (j + 0.5) / n per axis, rows = y, columns = x)."""
        if self.kind == KS_GRID_KIND or self.dim == 1:
            n, length = self.shape[0], self.length[0]
            return (np.arange(n) * length / n,)
        return tuple((np.arange(n) + 0.5) / n * length for n, length in zip(self.shape, self.length))

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "shape": list(self.shape), "length": list(self.length), "nodes": self.nodes,
                "params": dict(self.params), "contract": GRID_CONTRACT}


def ks_grid(n: int = 128, length: float = 22.0) -> Grid:
    """The pf5_ks_v1 grid (pf5/ks.py:26-27: N = 128, LENGTH = 22.0)."""
    return Grid(KS_GRID_KIND, (n,), (length,), "x_j = L j / N")


def paper_grid(n: int = 128) -> Grid:
    """The unit periodic square of the paper temporal families (cell-centred nodes)."""
    return Grid(PAPER_GRID_KIND, (n, n), (1.0, 1.0), "(j + 0.5) / n, rows = y, columns = x")


def to_measurements_gridspec(grid: Grid):
    """The :class:`pdeobs.measurements.GridSpec` of a 2-D grid; refused for 1-D kinds (the measurement contract is 2-D only)."""
    from ...measurements.contract import GridSpec
    if grid.dim != 2:
        raise BenchKeyError("%s is not a 2-D grid: pdeobs.measurements.GridSpec supports regular_2d only" % grid.kind)
    spacing = tuple(length / n for n, length in zip(grid.shape, grid.length))
    origin = tuple(0.5 * s for s in spacing) if grid.kind == PAPER_GRID_KIND else None     # cell-centred nodes (j + 0.5) / n
    return GridSpec(shape=grid.shape, spacing=spacing, origin=origin, kind="regular_2d")


__all__ = ["GRID_ALIASES", "GRID_CONTRACT", "GRID_KINDS", "Grid", "GridKind", "KS_GRID_KIND", "PAPER_GRID_KIND", "grid_kind", "ks_grid",
           "paper_grid", "to_measurements_gridspec"]
