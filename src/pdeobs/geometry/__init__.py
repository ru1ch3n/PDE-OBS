"""Complex geometry: 3-D finite-element meshes (:mod:`pdeobs.geometry.mesh`) and the DeepJEB jet-engine bracket source
(:mod:`pdeobs.geometry.deepjeb`), converted to canonical PDE-OBS records by ``pdeobs.api.create_deepjeb_dataset``.
Guide: ``docs/geometry.md``."""
from __future__ import annotations

from .mesh import GeometryContractError, MeshCase, sample_plane, tet_shape_functions

__all__ = ["GeometryContractError", "MeshCase", "sample_plane", "tet_shape_functions"]
