"""pdeobs.measurements.regions: the XW256 near-wake exclusion of REAL-5 (E-0007) and its region-partition scoring (synthetic).

Campaign fixture: with PDEOBS_REX_CODE (the rex bundle dir holding rex/) and PDEOBS_REB_CODE (the follow-up bundle holding
reb/) the frozen rule (rex.real5.e_mask, xw_cells, _gappy, _cls_scores) runs in a separate process on the same inputs
(bitwise). Data tests: PDEOBS_BENCH_PIV_STORE (the REV-REAL prepared store: support.npy, support.json, <part>.npz) and
PDEOBS_REAL5_FROZEN (results/real5/frozen_xw256.json of the expansion root)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from pdeobs.measurements import regions as RG
from pdeobs.measurements.contract import Channel, EvaluationReference, GridSpec, MeasurementPrediction, RecordTable
from pdeobs.measurements.realpdebench import H, W, layout_cells

STORE = os.environ.get("PDEOBS_BENCH_PIV_STORE")
FROZEN = os.environ.get("PDEOBS_REAL5_FROZEN")
REX = os.environ.get("PDEOBS_REX_CODE")
REB = os.environ.get("PDEOBS_REB_CODE")


def _support():
    """A support with the structure of V: the two outermost rows / columns, the disc of radius 0.75 D around the cylinder
    centre (33, 37) in physical units, and an upstream band removed."""
    V = np.ones((H, W), dtype=bool)
    V[:2, :] = V[-2:, :] = False
    V[:, :2] = V[:, -2:] = False
    yy, xx = np.mgrid[0:H, 0:W]
    V[((yy - 33) * RG.DY) ** 2 + ((xx - 37) * RG.DX) ** 2 <= (0.75 * RG.D) ** 2] = False
    V[20:26, 5:30] = False
    return V


def test_the_frozen_region_is_the_rule_on_the_frozen_centre():
    E = RG.near_wake_region(RG.FROZEN_CENTRE["row"], RG.FROZEN_CENTRE["col"])
    rows, cols = np.flatnonzero(E.any(1)), np.flatnonzero(E.any(0))
    assert int(E.sum()) == 1683 and [rows.min(), rows.max()] == [17, 49] and [cols.min(), cols.max()] == [46, 96]
    assert int(E.sum()) == 51 * 33 and E[17:50, 46:97].all()                    # a full box of 51 columns x 33 rows
    want = hashlib.sha256(",".join(map(str, np.flatnonzero(E.ravel()))).encode()).hexdigest()
    assert RG.region_cells_sha256(E) == want
    V = _support()
    chk = RG.check_region(E, V, expected={"E_cells": 1683, "E_rows": [17, 49], "E_cols": [46, 96]})
    assert chk["ok"] and chk["checks"]["V_minus_E"] == int((V & ~E).sum())
    bad = RG.check_region(E, V & ~E | np.zeros_like(V), expected=None)
    assert not bad["ok"] and "E is not inside V" in bad["problems"][0]


def test_xw256_keeps_every_u256_sensor_outside_the_region():
    V = _support()
    E = RG.near_wake_region(33, 37)
    for key in ("3093/20", "3656/1980", "11062/3980"):
        xw = RG.xw_cells(key, V, E)
        u = layout_cells("U256", key, V, 0)
        assert len(xw) == 256 and np.all(np.diff(xw) > 0) and not E.ravel()[xw].any() and V.ravel()[xw].all()
        assert set(u[~E.ravel()[u]]).issubset(set(xw.tolist()))
        replaced = int(E.ravel()[u].sum())
        assert len(set(xw.tolist()) - set(u.tolist())) == replaced
        assert np.array_equal(RG.view_cells("XW256", key, V, E), xw) and np.array_equal(RG.view_cells("U256@x5", key, V, E), u)
    with pytest.raises(Exception):
        RG.xw_cells("3093/20", V, np.ones_like(V))


def _pred_ref(V, E, seed=0, n=4):
    rng = np.random.default_rng(seed)
    keys = [f"3093/{20 + 40 * k}" for k in range(n)]
    truth = rng.standard_normal((n, H, W, 2)).astype(np.float32)
    cells = [RG.xw_cells(k, V, E) for k in keys]
    from pdeobs.measurements.layouts import availability
    avail = availability(cells, (H, W))
    pred = (truth + 0.1 * rng.standard_normal(truth.shape)).astype(np.float32)
    rec = RecordTable(record_id=keys, run_id=["3093"] * n, frame_id=[20 + 40 * k for k in range(n)], split=["test_in"] * n)
    grid = GridSpec(shape=(H, W))
    ch = (Channel("u", "unspecified"), Channel("v", "unspecified"))
    p = MeasurementPrediction(values=pred, defined=np.ones((H, W), dtype=bool), available=avail, channels=ch, grid=grid, records=rec)
    r = EvaluationReference(values=truth, channels=ch, grid=grid, records=rec, scoring_support=V)
    return p, r, keys, cells


def test_partition_adds_up_to_the_hidden_error_and_matches_the_vector_arithmetic():
    from pdeobs.measurements.scoring import per_record_errors
    V = _support()
    E = RG.near_wake_region(33, 37)
    p, r, keys, cells = _pred_ref(V, E)
    part = RG.partition_errors(p, r, E)
    hid = per_record_errors(p, r, validity="ignore")["hidden"]
    for k in range(len(keys)):
        h = V & ~p.available[k]
        he, ho = h & E, h & ~E
        assert part["E_hidden_cells"][k] == int(he.sum()) == int((E & V).sum()) and part["outE_hidden_cells"][k] == int(ho.sum())
        nx = lambda m: float(np.sum(r.values[k].astype(np.float64)[m] ** 2))   # noqa: E731
        lhs = hid[k] ** 2 * nx(h)
        rhs = part["rel_E_hidden"][k] ** 2 * nx(he) + part["rel_outE_hidden"][k] ** 2 * nx(ho)
        assert abs(lhs - rhs) <= 1e-9 * lhs
        vidx, _ = RG.v_index(V)
        x = RG.v_vectors(r.values[k:k + 1, ..., 0], r.values[k:k + 1, ..., 1], V)[0]
        pv = RG.v_vectors(p.values[k:k + 1, ..., 0], p.values[k:k + 1, ..., 1], V)[0]
        m = RG.flat_mask(cells[k], V)
        sc = RG.vector_scores(pv, x, m, RG.region_vector(E, V), (np.float32(1.0), np.float32(1.0)))
        assert abs(sc[4] - part["rel_E_hidden"][k]) <= 1e-12 * sc[4] and abs(sc[5] - part["rel_outE_hidden"][k]) <= 1e-12 * sc[5]
        assert abs(sc[0] - hid[k]) <= 1e-12 * hid[k] and sc[6] == int(h.sum())
    torch = pytest.importorskip("torch")
    assert torch is not None
    t32 = RG.partition_errors(p, r, E, arithmetic="torch_float32")
    assert np.allclose(t32["rel_E_hidden"], part["rel_E_hidden"], rtol=1e-5) and np.array_equal(t32["E_hidden_cells"], part["E_hidden_cells"])
    rep = RG.partition_score(p, r, E, validity="ignore")
    assert rep["status"] == "valid" and rep["per_record"]["rel_E_hidden"] == [float(x) for x in part["rel_E_hidden"]]
    assert rep["region_partition"]["region_cells"] == 1683


def test_classical_selection_and_predictions_on_v_vectors():
    from pdeobs.revision.covariance import CovarianceReconstructor
    V = _support()
    E = RG.near_wake_region(33, 37)
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:H, 0:W] / 64.0

    def fields(n):
        a = rng.standard_normal((n, 4))
        u = np.stack([a[i, 0] * np.sin(xx * 3) + a[i, 1] * np.cos(yy * 2) for i in range(n)]).astype(np.float32)
        v = np.stack([a[i, 2] * np.cos(xx * 2) + a[i, 3] * np.sin(yy * 3) for i in range(n)]).astype(np.float32)
        return u, v
    tu, tv = fields(30)
    fit = RG.fit_classical(tu, tv, V)
    assert isinstance(fit["cov"], CovarianceReconstructor) and fit["train_records"] == 30
    assert fit["tr_std"][0] == np.float32(float(np.float32(tu.std()))) and fit["tr_std"][0].dtype == np.float32
    vu, vv = fields(7)
    Xv = RG.v_vectors(vu, vv, V)
    keys = [f"3093/{20 + 40 * k}" for k in range(7)]
    sel = RG.classical_selection(fit, Xv, keys, "XW256", V, E, gappy_ranks=(2, 4), gappy_regs=(1e-8, 1e-2))
    assert sel["cov"]["records"] == 7 and sel["cov"]["reg"] in RG.COV_REGS and sel["gappy"]["rank"] in (2, 4)
    assert RG.selection_records(1000)[:3] == [0, 3, 6] and len(RG.selection_records(1000)) == 334
    rows = RG.classical_rows(fit, Xv, keys, "XW256", V, E, sel["selection"])
    assert len(rows) == 7 * 4 and {r[0] for r in rows} == set(RG.CLASSICAL)
    cov = [r for r in rows if r[0] == "covariance"]
    assert all(r[3] < 1e-3 for r in cov)                                     # 4 latent modes, exactly representable fields
    with pytest.raises(ValueError):
        RG.classical_selection(fit, Xv, keys, "XW256", V, E, gappy_ranks=(64,))   # more modes than the fit has


def test_frozen_file_check_and_inputs_package():
    V = _support()
    E = RG.near_wake_region(33, 37)
    e_flat = np.flatnonzero(E.ravel())
    frozen = {"rule": {**RG.E_RULE, "D_m": RG.D, "DX_m": RG.DX, "DY_m": RG.DY, "K": 256, "centre": {"row": 33, "col": 37}},
              "E": {"cells": int(len(e_flat)), "cells_sha256": RG.region_cells_sha256(E), "flat_indices": e_flat.tolist(),
                    "V_minus_E": int((V & ~E).sum())}}
    assert RG.check_frozen(frozen, E, V)["pass"]
    frozen["E"]["flat_indices"] = e_flat[1:].tolist()
    assert not RG.check_frozen(frozen, E, V)["pass"]
    rng = np.random.default_rng(5)
    frames = {"u": rng.standard_normal((3, H, W)).astype(np.float32), "v": rng.standard_normal((3, H, W)).astype(np.float32),
              "run": np.array(["3093"] * 3), "frame": np.array([20, 60, 100])}
    inp, ref = RG.xw_inputs(frames, "test_in", V, {"centre_row": 33, "centre_col": 37}, E)
    assert inp.locations_per_record.tolist() == [256] * 3 and not (inp.available & E[None]).any()
    assert inp.observation["layout"] == "XW256" and np.array_equal(ref.scoring_support, V)
    assert np.array_equal(inp.available[1].ravel().nonzero()[0], RG.xw_cells("3093/60", V, E))


@pytest.mark.skipif(not (REX and REB and os.path.isdir(os.path.join(REX or "", "rex"))),
                    reason="PDEOBS_REX_CODE and PDEOBS_REB_CODE not set: REAL-5 campaign fixture skipped")
def test_region_and_layout_equal_rex_real5_bitwise(tmp_path):
    V = _support()
    keys = [f"{r}/{f}" for r in ("3093", "5062", "11062") for f in (20, 1980, 3980)]
    rng = np.random.default_rng(9)
    d = int(V.sum())
    U = np.linalg.qr(rng.standard_normal((2 * d, 12)))[0]
    mu = rng.standard_normal(2 * d)
    x = rng.standard_normal(2 * d)
    pred = x + 0.1 * rng.standard_normal(2 * d)
    np.savez(tmp_path / "in.npz", V=V, U=U, mu=mu, x=x, pred=pred)
    prog = r"""
import json, sys
import numpy as np
from types import SimpleNamespace
from rex import real5 as R5
z = np.load(sys.argv[1]); V, U, mu, x, pred = z["V"], z["U"], z["mu"], z["x"], z["pred"]
keys = json.loads(sys.argv[2])
E = R5.e_mask(33, 37)
cells = [R5.xw_cells(k, V, E).tolist() for k in keys]
d = int(V.sum()); vidx = np.flatnonzero(V.ravel()); pos = -np.ones(V.size, dtype=np.int64); pos[vidx] = np.arange(d)
m = np.zeros(2 * d, dtype=bool); q = pos[np.asarray(cells[0])]; m[q] = True; m[q + d] = True
evec = np.zeros(2 * d, dtype=bool); qE = pos[np.flatnonzero((E & V).ravel())]; evec[qE] = True; evec[qE + d] = True
g = R5._gappy(SimpleNamespace(mu=mu, U=U), x[m], m, 8, 1e-4)
sc = R5._cls_scores(pred, x, m, evec, (np.float32(0.7), np.float32(1.3)))
np.savez(sys.argv[3], E=E, g=g, sc=np.asarray(sc[:6]), cnt=np.asarray(sc[6:]))
print(json.dumps(cells))
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (REX, REB, os.environ.get("PYTHONPATH", "")) if p))
    res = subprocess.run([sys.executable, "-c", prog, str(tmp_path / "in.npz"), json.dumps(keys), str(tmp_path / "out.npz")],
                         capture_output=True, text=True, env=env, timeout=600)
    assert res.returncode == 0, res.stderr[-2000:]
    cells = json.loads(res.stdout.strip().splitlines()[-1])
    o = np.load(tmp_path / "out.npz")
    E = RG.near_wake_region(33, 37)
    assert np.array_equal(E, o["E"])
    assert [RG.xw_cells(k, V, E).tolist() for k in keys] == cells
    m = RG.flat_mask(np.asarray(cells[0]), V)
    assert np.array_equal(RG.gappy_normal(mu, U, x[m], m, 8, 1e-4), o["g"])
    sc = RG.vector_scores(pred, x, m, RG.region_vector(E, V), (np.float32(0.7), np.float32(1.3)))
    assert np.array_equal(np.asarray(sc[:6]), o["sc"]) and list(sc[6:]) == o["cnt"].tolist()


@pytest.mark.skipif(not STORE or not os.path.isdir(STORE or ""), reason="PDEOBS_BENCH_PIV_STORE not set: no REV-REAL store")
def test_region_from_the_store_meets_the_frozen_counts():
    from pdeobs.measurements.realpdebench import load_prepared, load_support
    V, info = load_support(STORE)
    E = RG.region_from_support(info)
    chk = RG.check_region(E, V)
    assert chk["ok"], chk
    if FROZEN and os.path.exists(FROZEN):
        assert RG.check_frozen(json.loads(open(FROZEN, encoding="utf-8").read()), E, V)["pass"]
    frames = load_prepared(STORE, "test_in")
    idx = [i for i, r in enumerate(frames["run"]) if str(r) == "3093"][:5]
    inp, ref = RG.xw_inputs(frames, "test_in", V, info, E, index=idx)
    assert inp.locations_per_record.tolist() == [256] * len(idx) and not (inp.available & E[None]).any()
