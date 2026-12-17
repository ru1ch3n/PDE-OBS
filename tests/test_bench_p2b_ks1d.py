"""pdeobs.bench.forecast, part B: grid kinds, the KS 1-D data contract, layouts, mixture and 1-D numerics (synthetic; no
data needed). The seed function and the layout rules are re-derived here independently of the port."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

from pdeobs import bench as B
from pdeobs.bench.forecast import grids as G
from pdeobs.bench.forecast import ks1d as KS
from pdeobs.bench.forecast import solvers1d as L1
from pdeobs.bench.keys import AliasNotice, BenchKeyError


def _seed64(*parts) -> int:
    """Independent copy of reb.common.seed64 (U+001F-joined labels, sha256, first 8 bytes little-endian, >> 1)."""
    txt = "\x1f".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(txt.encode("utf-8")).digest()[:8], "little") >> 1


def _store(tmp_path, n=(6, 3, 3)):
    rng = np.random.default_rng(0)
    ids, split = [], []
    for s, k in zip(("train", "validation", "test"), n):
        ids += ["ks_v1/%s/%05d" % (s, i) for i in range(k)]
        split += [s] * k
    u = rng.standard_normal((len(ids), 15, 128))
    np.savez_compressed(tmp_path / "pf5_ks_v1.npz", u=u, ids=np.array(ids), split=np.array(split), frame_dt=1.0, length=22.0)
    return u, ids


def test_grid_kinds_and_the_provisional_ks_label(monkeypatch):
    k = G.grid_kind(G.KS_GRID_KIND)
    assert k.dim == 1 and k.periodic and k.key == "grid:periodic_1d" and "PROVISIONAL" in k.note
    assert G.grid_kind("periodic_1d") is k
    assert G.grid_kind("grid:periodic_2d").dim == 2 and not G.grid_kind("grid:regular_2d").periodic
    monkeypatch.setitem(G.GRID_ALIASES, "grid:ks_old_name", "grid:periodic_1d")     # how a PI rename is carried
    with pytest.warns(AliasNotice):
        assert G.grid_kind("grid:ks_old_name").key == "grid:periodic_1d"
    g = G.ks_grid()
    assert g.shape == (128,) and g.kind == G.KS_GRID_KIND and np.allclose(g.coordinates()[0], np.arange(128) * 22.0 / 128)
    with pytest.raises(BenchKeyError):
        G.to_measurements_gridspec(g)                    # the measurement contract is 2-D only: refused, never reshaped
    with pytest.raises(BenchKeyError):
        G.Grid(G.KS_GRID_KIND, (128, 128), (22.0, 22.0), "x")
    assert G.to_measurements_gridspec(G.paper_grid()).shape == (128, 128)
    assert KS.Inputs1D(values=np.ones((1, 128)), available=np.ones((1, 128), dtype=bool), ids=["a"]).grid["kind"] == G.KS_GRID_KIND


def test_initial_field_is_the_campaign_rule():
    pid = "ks_v1/train/00007"
    u = KS.initial_field(pid)
    rng = np.random.default_rng(_seed64("pf5-ks-v1", pid))
    x = np.arange(128) * 22.0 / 128
    ref = np.zeros(128)
    for m in range(1, 9):
        k = 2.0 * np.pi * m / 22.0
        w = np.exp(-(m / 4.0) ** 2)
        ref += w * (rng.normal() * np.cos(k * x) + rng.normal() * np.sin(k * x))
    ref = ref / np.sqrt(np.mean(ref ** 2))
    assert np.array_equal(u, ref)
    assert abs(np.sqrt(np.mean(u ** 2)) - 1.0) < 1e-12
    assert not np.array_equal(u, KS.initial_field("ks_v1/train/00008"))
    assert KS.parent_ids("test")[:2] == ["ks_v1/test/00000", "ks_v1/test/00001"] and sum(KS.SPLITS.values()) == 2400


@pytest.mark.parametrize("layout", sorted(KS.LAYOUTS))
def test_layout_counts_and_determinism(layout):
    kind, m = KS.LAYOUTS[layout]
    pids = KS.parent_ids("test")[:6]
    blk = KS.masks(layout, pids, 0)
    assert blk.shape == (6, 128) and blk.dtype == bool and (blk.sum(1) == m).all()
    assert np.array_equal(blk, KS.masks(layout, pids, 0))
    if kind != "lattice":
        assert not np.array_equal(blk, KS.masks(layout, pids, 1))          # draw e >= 1: the training epochs


def test_layout_rules_re_derived():
    pid = "ks_v1/test/00003"
    lat = KS.mask("KL64", pid)
    assert lat[::2].all() != lat[1::2].all() and (lat[::2].all() or lat[1::2].all())
    rng = np.random.default_rng(_seed64("pf5-ks-mask-v1", pid, "KC64", 0))
    seg = rng.choice(16, 8, replace=False)
    shift = int(rng.integers(0, 8))
    ref = np.zeros(128, dtype=bool)
    ref[((seg[:, None] * 8 + np.arange(8)[None, :] + shift) % 128).ravel()] = True
    assert np.array_equal(KS.mask("KC64", pid), ref)
    rng = np.random.default_rng(_seed64("pf5-ks-mask-v1", pid, "KU64", 0))
    ref = np.zeros(128, dtype=bool)
    ref[rng.choice(128, 64, replace=False)] = True
    assert np.array_equal(KS.mask("KU64", pid), ref)


def test_mixture_follows_j_plus_epoch_mod_3():
    pids = KS.parent_ids("train")[:12]
    order = np.random.default_rng(_seed64("pf5-ks-mixture-v1")).permutation(12)
    pos = np.empty(12, dtype=int)
    pos[order] = np.arange(12)
    for epoch in (0, 1, 2, 5):
        mx = KS.mixture_masks(pids, epoch)
        for i, p in enumerate(pids):
            assert np.array_equal(mx[i], KS.mask(KS.PRIMARY[(pos[i] + epoch) % 3], p, epoch))
    blk = KS.mask_block("mix:ks_MXR3", pids, epoch=2)
    assert np.array_equal(blk.masks, KS.mixture_masks(pids, 2)) and len(blk.digests) == 12
    test_blk = KS.mask_block("ks1d:KC64", pids)
    assert np.array_equal(test_blk.masks, KS.masks("KC64", pids, 0)) and test_blk.summary()["grid"] == G.KS_GRID_KIND


def test_observation_keys_and_suites():
    op = KS.observation("ks1d:ku64")
    assert op.namespace == "ks1d" and op.name == "KU64" and op.params["draw"] == 0 and op.key == "ks1d:KU64"
    assert KS.observation("mix:ks_mxr3").training_only
    with pytest.raises(BenchKeyError):
        KS.observation("ks1d:KU48")
    with pytest.raises(BenchKeyError):
        KS.observation("v2:U256")
    assert KS.suite("ks_primary").labels() == ["KU64", "KL64", "KC64"]
    assert KS.suite("suite:ks_supplementary").labels() == ["KU32", "KU96"]
    assert KS.suite("ks_primary").views[0].observation == "ks1d:KU64"


def test_records_inputs_and_targets_are_target_free(tmp_path):
    u, ids = _store(tmp_path)
    recs = KS.dataset(tmp_path, "test")
    assert recs.ids == ids[-3:] and recs.grid.kind == G.KS_GRID_KIND and recs.task == "forecast"
    inp = KS.inputs(recs, "ks1d:KU64")
    m = KS.masks("KU64", recs.ids, 0)
    assert np.array_equal(inp.available, m)
    assert np.isnan(inp.values[..., 0][~m]).all() and np.array_equal(inp.values[..., 0][m], u[-3:, 0][m])
    assert inp.values.dtype == np.float64                   # the stored KS states are float64: never rounded to float32
    assert np.array_equal(inp.zero_filled()[~m], np.zeros(int((~m).sum())))
    tg = KS.targets(recs)
    assert tg.values.shape == (3, 3, 128, 1) and tg.task == "forecast" and np.array_equal(tg.values[..., 0], u[-3:, 1:4])
    inp.save(tmp_path / "in.npz")
    back = KS.Inputs1D.load(tmp_path / "in.npz")
    assert back.sha256() == inp.sha256() and back.grid["kind"] == G.KS_GRID_KIND
    with pytest.raises(B.BenchContractError):
        KS.inputs(recs, "mix:ks_MXR3")                      # the mixture is training-only
    with pytest.raises(B.PopulationError):
        KS.dataset(tmp_path, "confirm")
    assert KS.dataset(tmp_path, "dev_val").ids == ids[6:9] and KS.dataset(tmp_path, "dev_train").ids == ids[:6]
    full = KS.full_inputs(recs)
    assert full.available.all() and "privileged" in full.provenance
    data = KS.load_data(tmp_path)
    assert data.receipt["state_sha256"] == hashlib.sha256(np.ascontiguousarray(u).tobytes()).hexdigest()


def test_cli_describe_gate_and_masks(tmp_path, capsys):
    from pdeobs.bench.forecast.cli import main
    assert main(["describe"]) == 0
    assert '"grid:periodic_1d"' in capsys.readouterr().out
    assert main(["gate"]) == 3                                  # the CNO1d gate failed (E-0010): reported with exit 3
    assert "unqualified" in capsys.readouterr().out
    _store(tmp_path)
    assert main(["ks-masks", "--ks-root", str(tmp_path), "--layout", "ks1d:KC64", "--out", str(tmp_path / "m.npz")]) == 0
    with np.load(tmp_path / "m.npz") as z:
        assert np.array_equal(z["masks"], KS.masks("KC64", KS.dataset(tmp_path, "test").ids, 0))
    with pytest.raises(SystemExit):
        main(["ks-masks", "--ks-root", str(tmp_path), "--layout", "ks1d:KC64", "--out", str(tmp_path / "m.npz")])     # never overwritten


def test_upsample_keeps_the_nodes_of_a_band_limited_signal():
    x = np.arange(128) * 22.0 / 128
    u = np.sin(2 * np.pi * 5 * x / 22.0) + 0.3 * np.cos(2 * np.pi * 11 * x / 22.0)
    assert np.allclose(KS.upsample(u[None], 256)[0, ::2], u, atol=1e-12)


def test_1d_library_columns():
    x = np.arange(128) * 22.0 / 128
    k = 2 * np.pi / 22.0
    u = np.stack([np.sin(k * x), np.cos(2 * k * x)])
    R = L1.library(u)
    assert R.shape == (256, 20) and L1.NAMES[:5] == ["1", "u_x", "u_xx", "u_xxx", "u_xxxx"] and L1.NAMES[19] == "uuu*u_xxxx"
    ux = np.stack([k * np.cos(k * x), -2 * k * np.sin(2 * k * x)])
    assert np.allclose(R[:, L1.NAMES.index("u*u_x")], (u * ux).ravel(), atol=1e-12)
    assert L1.true_support()[0] == ["u*u_x", "u_xx", "u_xxxx"]


def test_etdrk4_is_exact_for_a_linear_support():
    pytest.importorskip("torch")
    x = np.arange(128) * 22.0 / 128
    k = 2 * np.pi * 3 / 22.0
    u0 = np.stack([np.sin(k * x), np.cos(2 * k * x)])
    out = L1.rollout_np(L1.Solver(128, 22.0, "cpu"), u0, ["u_xx"], np.array([0.1]), 0.5, n_frames=3)
    for f in range(3):
        t = 0.5 * (f + 1)
        assert np.allclose(out[0, f], np.exp(-0.1 * k ** 2 * t) * u0[0], atol=1e-12)
        assert np.allclose(out[1, f], np.exp(-0.1 * (2 * k) ** 2 * t) * u0[1], atol=1e-12)


def test_true_ks_integration_conserves_the_mean_and_stays_finite():
    pytest.importorskip("torch")
    u0 = np.stack([KS.initial_field(p) for p in KS.parent_ids("validation")[:3]])
    tr = KS.integrate(u0, 0.5, 2)
    assert tr.shape == (3, 2, 128) and np.isfinite(tr).all()
    assert np.abs(tr.mean(-1)).max() < 1e-12
