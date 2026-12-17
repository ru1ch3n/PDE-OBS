"""DeepJEB section records and the API route, on a synthetic quadratic-tetrahedron box (no source data needed)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from pdeobs import api
from pdeobs.geometry import deepjeb as J
from pdeobs.geometry import mesh as G


def _box(n=(6, 4, 3), size=(3.0, 2.0, 1.5)):
    """Structured box split into 6 tetrahedra per hexahedron, with mid-side nodes (TET10, VTK order)."""
    nx, ny, nz = n
    xs, ys, zs = (np.linspace(0, s, k + 1) for s, k in zip(size, n))
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)

    def vid(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    tets = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                c = [vid(i + a, j + b, k + d) for a, b, d in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))]
                for t in ((0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)):
                    tets.append([c[q] for q in t])
    tets = np.asarray(tets)
    verts = [p for p in pts]
    mids: dict[tuple[int, int], int] = {}
    cells = []
    for t in tets:
        row = list(t)
        for a, b in G.TET10_EDGES:
            key = (min(t[a], t[b]), max(t[a], t[b]))
            if key not in mids:
                mids[key] = len(verts)
                verts.append(0.5 * (pts[t[a]] + pts[t[b]]))
            row.append(mids[key])
        cells.append(row)
    return np.asarray(verts), np.asarray(cells)


def _quad(v, k=0.0):
    x, y, z = v.T
    return x * x - 0.5 * z + y * z + k * x * y + 0.3


def test_shape_functions():
    rng = np.random.default_rng(0)
    L = rng.dirichlet(np.ones(4), size=50)
    for nodes in (4, 10):
        N = G.tet_shape_functions(L, nodes)
        assert N.shape == (50, nodes) and np.allclose(N.sum(1), 1.0)
    corners = np.eye(4)
    N = G.tet_shape_functions(corners, 10)
    assert np.allclose(N[:, :4], np.eye(4)) and np.allclose(N[:, 4:], 0.0)
    with pytest.raises(G.GeometryContractError):
        G.tet_shape_functions(L, 8)


def test_sample_plane_is_exact_for_quadratics_and_marks_outside():
    v, c = _box()
    case = G.MeshCase("box", v, c, {"f": _quad(v)})
    u_c, w_c = G.cell_centres(-0.55, 3.45, 20), G.cell_centres(-0.45, 2.55, 15)   # no centre on the box faces
    inside, values, info = G.sample_plane(case, "z", 0.37, u_c, w_c, ["f"])
    U, W = np.meshgrid(u_c, w_c)                                      # rows: y, columns: x
    expect_in = (U > 0) & (U < 3.0) & (W > 0) & (W < 2.0)
    assert np.array_equal(inside, expect_in) and info["inside_cells"] == expect_in.sum()
    pts = np.stack([U[inside], W[inside], np.full(inside.sum(), 0.37)], 1)
    assert np.allclose(values["f"][inside], _quad(pts), atol=1e-10)
    assert np.all(values["f"][~inside] == 0.0)
    # a plane through a node layer and an x-normal plane
    inside, values, _ = G.sample_plane(case, "z", 0.5, u_c, w_c, ["f"])
    pts = np.stack([U[inside], W[inside], np.full(inside.sum(), 0.5)], 1)
    assert inside.sum() == expect_in.sum() and np.allclose(values["f"][inside], _quad(pts), atol=1e-10)
    y_c, z_c = G.cell_centres(0, 2, 8), G.cell_centres(0, 1.5, 6)
    inside, values, _ = G.sample_plane(case, "x", 1.23, y_c, z_c, ["f"])
    Y, Z = np.meshgrid(y_c, z_c)
    assert inside.all() and np.allclose(values["f"], _quad(np.stack([np.full(Y.size, 1.23), Y.ravel(), Z.ravel()], 1)).reshape(Y.shape))
    inside, _, info = G.sample_plane(case, "z", 9.0, u_c, w_c, ["f"])
    assert not inside.any() and info["cut_cells"] == 0
    with pytest.raises(G.GeometryContractError):
        G.sample_plane(case, "q", 0.1, u_c, w_c, ["f"])


def test_assign_split(tmp_path):
    ids = [f"{i}_{j}" for i in range(3) for j in range(4)]
    a, r = J.assign_split(ids, "holdout:3")
    assert sum(v == "test" for v in a.values()) == 3 and r["algorithm"] == "sha256_rank_design_holdout"
    assert J.assign_split(ids, "holdout:3")[0] == a
    assert sum(v == "test" for v in J.assign_split(ids, "holdout:0.25")[0].values()) == 3
    assert set(J.assign_split(ids, "all")[0].values()) == {"train"}
    ex = J.assign_split(ids, {"train": ids[:10], "test": ids[10:]})[0]
    assert [d for d, s in ex.items() if s == "test"] == ids[10:]
    (tmp_path / "Metadata").mkdir()
    (tmp_path / "Metadata" / "train_split_random.json").write_text(json.dumps(ids[:9]))
    (tmp_path / "Metadata" / "test_split_random.json").write_text(json.dumps(ids[9:]))
    off, rec = J.assign_split(ids, "deepjeb:random", tmp_path)
    assert [d for d, s in off.items() if s == "test"] == ids[9:] and rec["official_test"] == 3
    for bad in ("holdout:12", "holdout:0", "holdout:2.5", "deepjeb:latent", "half"):
        with pytest.raises(G.GeometryContractError):
            J.assign_split(ids, bad, tmp_path)
    with pytest.raises(G.GeometryContractError):
        J.assign_split(ids, {"train": ids[:5], "test": ids[6:]})


def _write_design(raw, d, v, c, fields, rng, shift=0.0):
    """Source layout: H5 mesh (vertices in mesh order, nodal_variables in table order) + CSV table rows in another order."""
    import h5py

    perm = rng.permutation(len(v))           # table row r describes vertex perm[r]
    keys = list(fields)
    with h5py.File(raw / "FieldMesh" / f"{d}.h5", "w") as f:
        f["vertices"] = v.astype(np.float32)
        f["cells"] = c
        f["faces"] = np.zeros((1, 3), dtype=np.int64)
        g = f.create_group("nodal_variables")
        for k in keys:
            g[k] = fields[k][perm].astype(np.float32)
    coords = v[perm].copy()
    coords[0, 0] += shift
    cols = ["nodeID", *J.COORD_COLUMNS, *keys]
    table = np.column_stack([np.arange(1, len(v) + 1), coords] + [fields[k][perm] for k in keys])
    np.savetxt(raw / "Field" / f"{d}.csv", table, delimiter=",", header=",".join(cols), comments="", fmt="%.12g")


FRAME = {"x": (-0.5, 3.5), "y": (-0.5, 2.5), "z": (0.0, 1.5)}


def _raw(tmp_path, designs=("1_1", "1_2", "2_7")):
    pytest.importorskip("h5py")
    v, c = _box()
    raw = tmp_path / "raw"
    (raw / "FieldMesh").mkdir(parents=True)
    (raw / "Field").mkdir()
    rng = np.random.default_rng(0)
    for n, d in enumerate(designs):
        fields = {}
        for m, lc in enumerate(J.LOAD_CASES):
            for comp in J.COMPONENTS:
                fields[J.source_key(lc, comp)] = _quad(v, k=n + 0.1 * m) * (1 + J.COMPONENTS.index(comp))
        fields["1st_mode_shape_x"] = v[:, 0]
        _write_design(raw, d, v, c, fields, rng)
    (raw / "FieldMesh" / "9_9.h5").write_bytes(b"")          # mesh without a field table: not listed
    return raw, v, c, rng


def test_loader_places_fields_by_coordinates(tmp_path):
    raw, v, c, rng = _raw(tmp_path)
    assert J.design_ids(raw) == ["1_1", "1_2", "2_7"]
    case = J.load_design(raw, "1_2")
    assert case.provenance["placement_max_distance_mm"] < 1e-6
    assert np.allclose(case.fields["dia/stress"], _quad(v, k=1.2) * 5, atol=1e-8)
    assert "1st_mode_shape_x" not in str(sorted(case.fields))
    only = J.load_design(raw, "1_1", components=("stress",), load_cases=("tor",))
    assert sorted(only.fields) == ["tor/stress"]
    bad = tmp_path / "bad"
    (bad / "FieldMesh").mkdir(parents=True)
    (bad / "Field").mkdir()
    _write_design(bad, "1_1", v, c, {J.source_key("ver", "stress"): v[:, 0]}, rng, shift=0.1)
    with pytest.raises(G.GeometryContractError):
        J.load_design(bad, "1_1")


def test_create_deepjeb_dataset_records(tmp_path):
    raw, v, c, _ = _raw(tmp_path)
    out = tmp_path / "stress"
    handle = api.create_deepjeb_dataset(raw, out, component="stress", resolution=16, offsets_mm=(0.37, 0.9, 1.6),
                                        frame=FRAME, split="holdout:1")
    # z = 1.6 lies above the part: skipped and recorded, not written
    receipt = json.loads((out / J.RECEIPT_NAME).read_text())
    assert handle.sample_count == 3 * 4 * 2 == receipt["records"] and handle.source == "deepjeb"
    assert [s["offset_mm"] for s in receipt["skipped_sections"]] == [1.6] * 3
    assert handle.pde == "deepjeb" and handle.resolution == [16, 16] and handle.supported_tasks[0] == "recovery"
    assert receipt["split"]["records"] == {"train": 16, "test": 8} and sum(s == "test" for s in receipt["split"]["designs"].values()) == 1
    from pdeobs.storage import LazyHDF5Dataset
    reader = LazyHDF5Dataset(handle.shards, verify=False)
    try:
        u_c, w_c, _ = J.section_grid("z", 16, FRAME)
        U, W = np.meshgrid(u_c, w_c)
        for i in range(handle.sample_count):
            s = reader[i]
            m = s.metadata
            design_index = ["1_1", "1_2", "2_7"].index(m["design"])
            k = design_index + 0.1 * J.LOAD_CASES.index(m["load_case"])
            inside = np.asarray(s.condition)[..., 0] > 0.5
            assert np.array_equal(np.asarray(s.geometry)[..., 0], (~inside).astype(np.float32))
            pts = np.stack([U[inside], W[inside], np.full(inside.sum(), m["section"]["offset_mm"])], 1)
            field = np.asarray(s.trajectory)[0, ..., 0]
            assert np.allclose(field[inside], 5 * _quad(pts, k=k), rtol=1e-5, atol=1e-5)
            assert np.all(field[~inside] == 0) and m["split"] == receipt["split"]["designs"][m["design"]]
    finally:
        reader.close()
    assert api.load_dataset(out).sample_ids_sha256 == handle.sample_ids_sha256
    with pytest.raises(FileExistsError):
        api.create_deepjeb_dataset(raw, out, component="stress", resolution=16, frame=FRAME)
    with pytest.raises(G.GeometryContractError):              # the part does not fit the frame
        api.create_deepjeb_dataset(raw, tmp_path / "narrow", component="stress", resolution=16,
                                   frame={"x": (0.5, 2.0), "y": (-0.5, 2.5), "z": (0.0, 1.5)})
    with pytest.raises(G.GeometryContractError):
        api.create_deepjeb_dataset(raw, tmp_path / "comp", component="strain", resolution=16, frame=FRAME)
    with pytest.raises(ValueError):
        api.create_dataset(pde="deepjeb", out=tmp_path / "gen")
    um = api.create_deepjeb_dataset(raw, tmp_path / "um", component="x_disp", resolution=16, offsets_mm=(0.37,), frame=FRAME,
                                    split="holdout:1", displacement_unit="um", designs=["1_1", "1_2"])
    mm = api.create_deepjeb_dataset(raw, tmp_path / "mm", component="x_disp", resolution=16, offsets_mm=(0.37,), frame=FRAME,
                                    split="holdout:1", designs=["1_1", "1_2"])
    ru, rm = LazyHDF5Dataset(um.shards, verify=False), LazyHDF5Dataset(mm.shards, verify=False)
    try:
        assert ru[0].metadata["units"] == "um" and rm[0].metadata["units"] == "mm"
        assert np.allclose(np.asarray(ru[0].trajectory), 1000 * np.asarray(rm[0].trajectory), rtol=1e-6)
    finally:
        ru.close()
        rm.close()
    with pytest.raises(G.GeometryContractError):
        api.create_deepjeb_dataset(raw, tmp_path / "nm", component="x_disp", resolution=16, frame=FRAME, displacement_unit="nm")


def test_deepjeb_api_train_predict_evaluate(tmp_path):
    pytest.importorskip("torch")
    raw, *_ = _raw(tmp_path)
    data = api.create_deepjeb_dataset(raw, tmp_path / "disp", component="resultant_disp", resolution=16, offsets_mm=(0.37, 0.9),
                                      frame=FRAME, split="holdout:1")
    obs = api.make_observation("random", ratio=0.5)
    run = api.train(data, task="recovery", model="fno", preset="smoke", observation=obs, out=tmp_path / "run",
                    budget={"max_steps": 2}, split="stored", batch_size=2, device="cpu")
    assert run.split.name == "stored" and len(run.split.test_ids) == 8 and len(run.split.train_ids) == 16
    assert {i.split("/")[1] for i in run.split.train_ids}.isdisjoint({i.split("/")[1] for i in run.split.test_ids})
    predictor = api.load_predictor(run.artifact.path)
    package, targets = api.inference_input_from_dataset(data, obs, task="recovery", sample_ids=run.split.test_ids)
    assert package.geometry is not None and package.geometry.shape == (8, 16, 16, 1)
    bundle = api.predict(predictor, package)
    report = api.evaluate(bundle, targets)
    assert report["status"] == "valid" and report["summary"]["identity_count"] == 8
