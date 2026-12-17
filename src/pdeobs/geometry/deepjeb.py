"""DeepJEB jet-engine brackets as PDE-OBS records: planar sections of 3-D finite-element solutions on complex geometry.

Source: Hong, Kwon, Shin, Park and Kang, "DeepJEB: 3D Deep Learning-Based Synthetic Jet Engine Bracket Dataset", Journal of
Mechanical Design 147(4), 041703 (2025); Hugging Face dataset ``KAIST-SmartDesignLab/DeepJEB`` (v1.0), licence ODC-By
(attribution required). PDE-OBS does not ship the data; this module reads the source files where the user put them and
writes derived records to a directory the user chooses.

The source (as read here): 2,138 bracket designs in one common coordinate frame (mm). Mesh: ``FieldMesh/<design>.h5``
with ``vertices`` (N, 3) and ``cells`` (E, 10) quadratic tetrahedra. Fields: ``Field/<design>.csv`` with one row per node
(``nodeID``, ``coord_x/y/z(mm)``) and, for each of four linear static load cases (``ver`` vertical, ``hor`` horizontal,
``dia`` diagonal, ``tor`` torsional), the displacement components x/y/z and the resultant in mm and the signed von Mises
stress in MPa. Material Ti-6Al-4V; bolted interfaces fixed, loads applied at the loading interface (source paper). The
source also provides train/test design lists (``Metadata/{train,test}_split_{random,latent,performance}.json``).

Node order (checked on the files used here): the H5 ``nodal_variables`` are stored in the CSV row order, NOT in the order of
the H5 ``vertices``, and the H5 lacks the vertical-case x displacement. Every field is therefore taken from the CSV and
placed on the H5 vertices by a one-to-one coordinate match within :data:`MATCH_TOL_MM` (otherwise the design is refused).

Records. One record is one design, one load case, one field component and one section plane ``<axis> = offset`` (default:
five horizontal planes ``z`` = 11, 22, 33, 44, 55 mm). The plane is sampled on a fixed grid over :data:`FRAME_MM` (default
128 x 128; the same window for every design, so cells have the same physical size everywhere) with the elements' own
quadratic shape functions (:func:`pdeobs.geometry.mesh.sample_plane`). In the canonical record:

- ``trajectory`` (1, H, W, 1): the field on the section, 0 outside the part;
- ``geometry`` (H, W, 1): 1 outside the part (cells that are not part of the domain, like the solid cells of the grid
  PDEs), 0 on the material;
- ``condition`` (H, W, 1): 1 on the material (the section shape), 0 outside. The ``forward`` task maps this shape to the
  field and is well posed only for a dataset with a single load case.

The records are scalar fields on a 128 x 128 grid, so every PDE-OBS observation protocol, including the nine paper views,
the API (``pdeobs.api``) and the learned models apply unchanged. A section with less than :data:`MIN_MATERIAL_FRACTION` of
material cells is not written and is listed in the receipt.

Command line::

    python -m pdeobs.geometry.deepjeb describe --raw <dir with FieldMesh/ and Field/>
    python -m pdeobs.geometry.deepjeb build --raw <dir> --out <new dir> [--component stress] [--split holdout:6]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .mesh import AXES, IN_PLANE, GeometryContractError, MeshCase, cell_centres, sample_plane

PDE_NAME = "deepjeb"
BOUNDARY = "bolted_interfaces_fixed"
SOURCE = {"dataset": "KAIST-SmartDesignLab/DeepJEB (Hugging Face), v1.0",
          "files": "FieldMesh/<design>.h5 (FieldMesh.tar.gz) and Field/<design>.csv (Field.tar.gz)",
          "licence": "ODC-By (Open Data Commons Attribution)",
          "citation": "Hong S., Kwon Y., Shin D., Park J., Kang N. DeepJEB: 3D Deep Learning-Based Synthetic Jet Engine Bracket Dataset. "
                      "Journal of Mechanical Design 147(4):041703, 2025.",
          "redistribution": "PDE-OBS ships no DeepJEB data; derived records written by this module keep the ODC-By attribution duty"}
LOAD_CASES = ("ver", "hor", "dia", "tor")
LOAD_CASE_NAMES = {"ver": "vertical", "hor": "horizontal", "dia": "diagonal", "tor": "torsional"}
COMPONENTS = ("x_disp", "y_disp", "z_disp", "resultant_disp", "stress")
UNITS = {"x_disp": "mm", "y_disp": "mm", "z_disp": "mm", "resultant_disp": "mm", "stress": "MPa"}
DISPLACEMENT_UNITS = {"mm": 1.0, "um": 1000.0}
OFFICIAL_SPLITS = ("random", "latent", "performance")

MATCH_TOL_MM = 1e-3
COORD_COLUMNS = ("coord_x(mm)", "coord_y(mm)", "coord_z(mm)")
# common design frame of the source (mm); every design checked so far lies inside it
FRAME_MM = {"x": (-40.0, 72.0), "y": (-166.0, 22.0), "z": (0.0, 66.0)}
DEFAULT_AXIS = "z"
DEFAULT_OFFSETS_MM = (11.0, 22.0, 33.0, 44.0, 55.0)
DEFAULT_RESOLUTION = 128
DEFAULT_SPLIT = "holdout:6"
MIN_MATERIAL_FRACTION = 0.01
RECEIPT_NAME = "deepjeb_receipt.json"
RECORD_SCHEMA = "pdeobs-deepjeb-sections/v1"


def source_key(load_case: str, component: str) -> str:
    return "%s_stress(MPa)" % load_case if component == "stress" else "%s_%s(mm)" % (load_case, component)


def channel(load_case: str, component: str) -> str:
    return "%s/%s" % (load_case, component)


# ----------------------------------------------------------------------------------------------------------------------
# reading the source
# ----------------------------------------------------------------------------------------------------------------------


def design_ids(raw_root: str | Path) -> list[str]:
    """Design ids with both a mesh (``FieldMesh/<id>.h5``) and a field table (``Field/<id>.csv``), sorted as strings."""
    root = Path(raw_root)
    if not (root / "FieldMesh").is_dir() or not (root / "Field").is_dir():
        raise GeometryContractError(f"{raw_root} needs both FieldMesh/ (meshes) and Field/ (nodal fields)")
    return sorted(p.stem for p in (root / "FieldMesh").glob("*.h5") if (root / "Field" / f"{p.stem}.csv").exists())


def read_field_table(path: str | Path) -> tuple[list[str], np.ndarray]:
    path = Path(path)
    with open(path) as f:
        header = [h.strip() for h in f.readline().strip().split(",")]
    for c in ("nodeID",) + COORD_COLUMNS:
        if c not in header:
            raise GeometryContractError(f"{path.name}: column {c!r} missing")
    return header, np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)


def place_on_vertices(vertices: np.ndarray, coords: np.ndarray, tol: float = MATCH_TOL_MM) -> tuple[np.ndarray, float]:
    """Vertex index of every table row by coordinates; must be one-to-one within ``tol``."""
    from scipy.spatial import cKDTree

    if len(coords) != len(vertices):
        raise GeometryContractError(f"field table has {len(coords)} rows, mesh has {len(vertices)} vertices")
    d, j = cKDTree(vertices).query(coords, k=1)
    if float(d.max()) > tol or len(np.unique(j)) != len(j):
        raise GeometryContractError(f"field rows do not match the mesh vertices one-to-one (max distance {float(d.max()):.3g} mm, "
                                    f"{len(np.unique(j))} distinct of {len(j)})")
    return j, float(d.max())


def load_design(raw_root: str | Path, design: str, components: Sequence[str] = COMPONENTS,
                load_cases: Sequence[str] = LOAD_CASES) -> MeshCase:
    """Mesh from the H5 file, fields from the CSV placed on the vertices by coordinates (``<case>/<component>`` keys)."""
    import h5py

    root = Path(raw_root)
    mpath, fpath = root / "FieldMesh" / f"{design}.h5", root / "Field" / f"{design}.csv"
    with h5py.File(mpath, "r") as f:
        vertices = np.asarray(f["vertices"][()], dtype=np.float64)
        cells = np.asarray(f["cells"][()], dtype=np.int64)
        faces = np.asarray(f["faces"][()], dtype=np.int64)
    header, table = read_field_table(fpath)
    j, dmax = place_on_vertices(vertices, table[:, [header.index(c) for c in COORD_COLUMNS]])
    fields = {}
    for lc in load_cases:
        for comp in components:
            k = source_key(lc, comp)
            if k in header:
                a = np.empty(len(vertices))
                a[j] = table[:, header.index(k)]
                fields[channel(lc, comp)] = a
    return MeshCase(case_id=f"{PDE_NAME}/{design}", vertices=vertices, cells=cells, fields=fields, surface_faces=faces,
                    units={channel(lc, c): UNITS[c] for lc in load_cases for c in components} | {"coordinates": "mm"},
                    provenance={"source": SOURCE, "file": mpath.name, "field_file": fpath.name,
                                "file_bytes": mpath.stat().st_size, "field_file_bytes": fpath.stat().st_size,
                                "field_placement": "CSV rows placed on the H5 vertices by coordinates (one-to-one)",
                                "placement_max_distance_mm": dmax})


def official_split(raw_root: str | Path, kind: str) -> tuple[set[str], set[str]]:
    """The source's own (train, test) design lists of one kind: random, latent or performance."""
    if kind not in OFFICIAL_SPLITS:
        raise GeometryContractError(f"DeepJEB split kind must be one of {OFFICIAL_SPLITS}, not {kind!r}")
    meta = Path(raw_root) / "Metadata"
    paths = [meta / f"{part}_split_{kind}.json" for part in ("train", "test")]
    for p in paths:
        if not p.is_file():
            raise GeometryContractError(f"official split file {p} not found (Metadata.tar.gz of the source)")
    train, test = (set(json.loads(p.read_text())) for p in paths)
    if train & test:
        raise GeometryContractError(f"official {kind} split lists overlap")
    return train, test


def assign_split(designs: Sequence[str], split: Any, raw_root: str | Path | None = None) -> tuple[dict[str, str], dict[str, Any]]:
    """Design -> "train" / "test". All records of one design share its split (no design is in both).

    ``split``: ``"all"`` (every design trains), ``"holdout:<n>"`` (n test designs, or a fraction in (0, 1), chosen by the
    SHA-256 rank of the design id), ``"deepjeb:<random|latent|performance>"`` (the source's own lists) or a mapping
    ``{"train": [...], "test": [...]}`` that covers the designs exactly.
    """
    ids = list(designs)
    if len(set(ids)) != len(ids):
        raise GeometryContractError("duplicate design ids")
    if isinstance(split, Mapping):
        train, test = [str(s) for s in split.get("train", [])], [str(s) for s in split.get("test", [])]
        if set(train) & set(test) or set(train) | set(test) != set(ids) or len(train) + len(test) != len(ids):
            raise GeometryContractError("explicit design split must assign every design exactly once")
        return {d: ("test" if d in set(test) else "train") for d in ids}, {"algorithm": "explicit_design_lists"}
    text = str(split).strip().lower()
    if text == "all":
        return {d: "train" for d in ids}, {"algorithm": "all_designs_train"}
    if text.startswith("holdout:"):
        value = float(text.split(":", 1)[1])
        n_test = int(round(value * len(ids))) if 0.0 < value < 1.0 else int(value)
        if value != int(value) and not 0.0 < value < 1.0:
            raise GeometryContractError("holdout takes a design count or a fraction in (0, 1)")
        if not 1 <= n_test < len(ids):
            raise GeometryContractError(f"holdout of {n_test} test designs leaves no training design among {len(ids)}")
        ranked = sorted(ids, key=lambda d: hashlib.sha256(f"{PDE_NAME}|holdout|{d}".encode()).hexdigest())
        test = set(ranked[:n_test])
        return {d: ("test" if d in test else "train") for d in ids}, {"algorithm": "sha256_rank_design_holdout", "test_designs": n_test}
    if text.startswith("deepjeb:"):
        if raw_root is None:
            raise GeometryContractError("the official split needs the source directory")
        kind = text.split(":", 1)[1]
        train, test = official_split(raw_root, kind)
        unknown = [d for d in ids if d not in train and d not in test]
        if unknown:
            raise GeometryContractError(f"designs {unknown[:5]} are in neither official {kind} list")
        assign = {d: ("test" if d in test else "train") for d in ids}
        if "train" not in assign.values():
            raise GeometryContractError(f"no selected design is in the official {kind} training list")
        return assign, {"algorithm": f"deepjeb_official_{kind}", "official_train": len(train), "official_test": len(test)}
    raise GeometryContractError(f"unknown split {split!r}; use all, holdout:<n>, deepjeb:<kind> or explicit lists")


# ----------------------------------------------------------------------------------------------------------------------
# sections -> canonical records
# ----------------------------------------------------------------------------------------------------------------------


def _resolution(resolution: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(resolution, (int, np.integer)):
        h = w = int(resolution)
    else:
        h, w = (int(r) for r in resolution)
    if min(h, w) < 2:
        raise GeometryContractError("section resolution must be at least 2 x 2")
    return h, w


def section_grid(axis: str = DEFAULT_AXIS, resolution: int | Sequence[int] = DEFAULT_RESOLUTION,
                 frame: Mapping[str, Sequence[float]] | None = None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Cell centres (columns along the first in-plane axis, rows along the second) and the grid description."""
    if axis not in IN_PLANE:
        raise GeometryContractError(f"axis must be one of {AXES}, not {axis!r}")
    fr = {k: (float(v[0]), float(v[1])) for k, v in (frame or FRAME_MM).items()}
    h, w = _resolution(resolution)
    u_ax, v_ax = IN_PLANE[axis]
    u_c, v_c = cell_centres(*fr[u_ax], w), cell_centres(*fr[v_ax], h)
    info = {"axis": axis, "columns_axis": u_ax, "rows_axis": v_ax, "resolution": [h, w], "frame_mm": fr,
            "cell_mm": [(fr[v_ax][1] - fr[v_ax][0]) / h, (fr[u_ax][1] - fr[u_ax][0]) / w],
            "orientation": f"row i increases {v_ax}, column j increases {u_ax}; cell centres"}
    return u_c, v_c, info


def _check_in_frame(case: MeshCase, frame: Mapping[str, Sequence[float]]) -> None:
    lo, hi = case.bounds
    for i, ax in enumerate(AXES):
        a, b = frame[ax]
        if lo[i] < a or hi[i] > b:
            raise GeometryContractError(f"{case.case_id} spans {ax} [{lo[i]:.2f}, {hi[i]:.2f}] mm, outside the frame [{a}, {b}] mm; "
                                        "pass a wider frame")


def write_records(raw_root: str | Path, out: str | Path, *, component: str = "stress", designs: Sequence[str] | None = None,
                  max_designs: int | None = None, load_cases: Sequence[str] = LOAD_CASES, axis: str = DEFAULT_AXIS,
                  offsets_mm: Sequence[float] = DEFAULT_OFFSETS_MM, resolution: int | Sequence[int] = DEFAULT_RESOLUTION,
                  frame: Mapping[str, Sequence[float]] | None = None, split: Any = DEFAULT_SPLIT, dtype: str = "float32",
                  displacement_unit: str = "mm", overwrite: bool = False,
                  progress: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """Write DeepJEB sections as one canonical PDE-OBS HDF5 shard plus a receipt; returns the receipt.

    Record metadata carries ``split`` ("train"/"test", per design), so ``pdeobs.api.train(..., split="stored")`` keeps
    every design entirely on one side. ``displacement_unit`` ("mm" as in the source, or "um") sets the stored unit of the
    displacement components; stress stays in MPa.
    """
    from .. import __version__
    from ..schema import Sample
    from ..storage import AtomicHDF5ShardWriter

    if component not in COMPONENTS:
        raise GeometryContractError(f"component must be one of {COMPONENTS}, not {component!r}")
    if displacement_unit not in DISPLACEMENT_UNITS:
        raise GeometryContractError(f"displacement_unit must be one of {sorted(DISPLACEMENT_UNITS)}, not {displacement_unit!r}")
    scale = DISPLACEMENT_UNITS[displacement_unit] if component != "stress" else 1.0
    unit = displacement_unit if component != "stress" else UNITS[component]
    bad = [lc for lc in load_cases if lc not in LOAD_CASES]
    if bad or not load_cases or len(set(load_cases)) != len(load_cases):
        raise GeometryContractError(f"load cases must be distinct entries of {LOAD_CASES}")
    if not offsets_mm or len(set(float(o) for o in offsets_mm)) != len(offsets_mm):
        raise GeometryContractError("give at least one distinct section offset")
    fr = {k: (float(v[0]), float(v[1])) for k, v in (frame or FRAME_MM).items()}
    if set(fr) != set(AXES):
        raise GeometryContractError("frame needs x, y and z ranges")
    out_dir = Path(out)
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"output directory {out_dir} is not empty; choose a new directory or overwrite=True")
    available = design_ids(raw_root)
    if designs is None:
        chosen = available[: max_designs] if max_designs else available
    else:
        chosen = [str(d) for d in designs]
        missing = [d for d in chosen if d not in available]
        if missing:
            raise GeometryContractError(f"designs {missing[:5]} lack FieldMesh/<id>.h5 or Field/<id>.csv under {raw_root}")
    if not chosen:
        raise GeometryContractError(f"no design with both a mesh and a field table under {raw_root}")
    assignment, split_receipt = assign_split(chosen, split, raw_root)
    u_c, v_c, grid = section_grid(axis, resolution, fr)
    h, w = grid["resolution"]
    samples, skipped, per_design = [], [], []
    started = time.time()
    for d in chosen:
        t0 = time.time()
        case = load_design(raw_root, d, components=(component,), load_cases=load_cases)
        _check_in_frame(case, fr)
        names = [channel(lc, component) for lc in load_cases]
        lost = [n for n in names if n not in case.fields]
        if lost:
            raise GeometryContractError(f"{d}: field columns {lost} missing from Field/{d}.csv")
        mid = case.midpoint_check()
        written = 0
        for off in offsets_mm:
            inside, values, info = sample_plane(case, axis, float(off), u_c, v_c, names)
            frac = float(inside.mean())
            if frac < MIN_MATERIAL_FRACTION:
                skipped.append({"design": d, "offset_mm": float(off), "material_fraction": frac, "reason": "too little material"})
                continue
            for lc, name in zip(load_cases, names):
                meta = {"sample_id": f"{PDE_NAME}/{d}/{lc}/{component}/{axis}{float(off):g}", "pde": PDE_NAME, "boundary": BOUNDARY,
                        "setting": f"section_{axis}", "regime": component, "split": assignment[d], "seed": 0, "T": 1,
                        "resolution": [h, w], "state_representation": "scalar", "solver_version": None,
                        "pdeobs_version": __version__, "solver_fidelity": "external_fe_deepjeb", "stored_frame_indices": [0],
                        "record_schema": RECORD_SCHEMA, "design": d, "load_case": lc, "load_case_name": LOAD_CASE_NAMES[lc],
                        "component": component, "units": unit,
                        "section": {"axis": axis, "offset_mm": float(off), "columns_axis": grid["columns_axis"],
                                    "rows_axis": grid["rows_axis"], "cell_mm": grid["cell_mm"], "material_fraction": frac,
                                    "cut_elements": info["cut_cells"]},
                        "parameters": {"dx": grid["cell_mm"][1], "dy": grid["cell_mm"][0], "units": "mm"},
                        "diagnostics": {"placement_max_distance_mm": case.provenance["placement_max_distance_mm"],
                                        "midnode_max_dev_rel": mid.get("max_dev_rel")},
                        "source": SOURCE["dataset"], "licence": SOURCE["licence"]}
                mat = inside.astype(dtype)
                samples.append(Sample(condition=mat[..., None], trajectory=(scale * values[name]).astype(dtype)[None, ..., None],
                                      geometry=(1 - mat)[..., None], metadata=meta))
                written += 1
        row = {"design": d, "split": assignment[d], "nodes": case.n_nodes, "elements": int(len(case.cells)), "records": written,
               "placement_max_distance_mm": case.provenance["placement_max_distance_mm"], "midpoint_check": mid,
               "seconds": round(time.time() - t0, 1)}
        per_design.append(row)
        if progress:
            progress(row)
    if not samples:
        raise GeometryContractError("no section had enough material; nothing written")
    if "train" not in {s.metadata["split"] for s in samples}:
        raise GeometryContractError("no training record was written")
    out_dir.mkdir(parents=True, exist_ok=True)
    shard = out_dir / "shard_00000.h5"
    spec = {"pde": PDE_NAME, "boundary": BOUNDARY, "source": "deepjeb_sections", "record_schema": RECORD_SCHEMA}
    with AtomicHDF5ShardWriter(shard, expected_count=len(samples), spec=spec, resume=False, overwrite=overwrite) as writer:
        for s in samples:
            writer.append(s)
    ids = [s.metadata["sample_id"] for s in samples]
    receipt = {"schema_version": RECORD_SCHEMA, "source": SOURCE, "raw_root": str(raw_root), "component": component,
               "units": unit, "scale_from_source": scale, "load_cases": list(load_cases), "offsets_mm": [float(o) for o in offsets_mm],
               "grid": grid, "split": {"rule": split if isinstance(split, str) else "explicit", "receipt": split_receipt,
                                       "designs": assignment,
                                       "records": {k: sum(s.metadata["split"] == k for s in samples) for k in ("train", "test")}},
               "designs": per_design, "skipped_sections": skipped, "records": len(samples), "shards": [str(shard)],
               "sample_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
               "channels": {"trajectory": f"{component} [{unit}], 0 outside the part",
                            "geometry": "1 outside the part, 0 on the material", "condition": "1 on the material (section shape)"},
               "min_material_fraction": MIN_MATERIAL_FRACTION, "seconds": round(time.time() - started, 1),
               "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out_dir / RECEIPT_NAME).write_text(json.dumps(receipt, indent=1), encoding="utf-8")
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pdeobs.geometry.deepjeb", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("describe", help="list the designs found and describe the first one")
    d.add_argument("--raw", required=True)
    b = sub.add_parser("build", help="write section records (canonical HDF5) for the PDE-OBS API")
    b.add_argument("--raw", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--component", default="stress", choices=COMPONENTS)
    b.add_argument("--designs", default="", help="comma-separated design ids (default: all with mesh and fields)")
    b.add_argument("--max-designs", type=int, default=0)
    b.add_argument("--load-cases", default=",".join(LOAD_CASES))
    b.add_argument("--axis", default=DEFAULT_AXIS, choices=AXES)
    b.add_argument("--offsets", default=",".join("%g" % o for o in DEFAULT_OFFSETS_MM), help="section offsets in mm")
    b.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION)
    b.add_argument("--split", default=DEFAULT_SPLIT)
    b.add_argument("--displacement-unit", default="mm", choices=sorted(DISPLACEMENT_UNITS))
    a = ap.parse_args(argv)
    if a.cmd == "describe":
        ids = design_ids(a.raw)
        case = load_design(a.raw, ids[0])
        print(json.dumps({"designs": len(ids), "first": ids[:10], "case": case.describe(), "midpoint_check": case.midpoint_check(),
                          "placement_max_distance_mm": case.provenance["placement_max_distance_mm"], "source": SOURCE}, indent=1))
        return 0
    from ..api import create_deepjeb_dataset

    handle = create_deepjeb_dataset(a.raw, a.out, component=a.component, designs=[x for x in a.designs.split(",") if x] or None,
                                    max_designs=a.max_designs or None, load_cases=[x for x in a.load_cases.split(",") if x],
                                    axis=a.axis, offsets_mm=[float(x) for x in a.offsets.split(",") if x], resolution=a.resolution,
                                    split=a.split, displacement_unit=a.displacement_unit,
                                    progress=lambda r: print(json.dumps(r), flush=True))
    print(json.dumps({"out": handle.path, "records": handle.sample_count, "resolution": handle.resolution}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
