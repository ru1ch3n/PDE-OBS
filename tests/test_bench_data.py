"""pdeobs.bench on stored data. Every test needs a data root and skips cleanly without it:

  PDEOBS_BENCH_V2_ROOT    the V2 store (views <dataset_id>[__t4]/ from ru1ch3n/PDE-OBS october2026/v2/)
  PDEOBS_BENCH_RPB_ROOT   the converted RPB store (python -m pdeobs.revision.external.rpb)
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from pdeobs import bench as B

V2 = os.environ.get("PDEOBS_BENCH_V2_ROOT")
RPB = os.environ.get("PDEOBS_BENCH_RPB_ROOT")
needs_v2 = pytest.mark.skipif(not V2 or not os.path.isdir(V2), reason="PDEOBS_BENCH_V2_ROOT not set: no V2 store")
needs_rpb = pytest.mark.skipif(not RPB or not os.path.isdir(RPB), reason="PDEOBS_BENCH_RPB_ROOT not set: no converted RPB store")


def test_dataset_keys_are_checked_before_any_data_is_read(tmp_path):
    with pytest.raises(B.BenchKeyError):
        B.dataset("rpb:poisson_rpb_ref128", root=tmp_path, grid=128)          # the RPB grid is 64^2 whatever the id says
    with pytest.raises(B.Unavailable):
        B.dataset("v2:burgers_ell009_ref128", root=tmp_path)                 # failed the numerical gate (status card)
    with pytest.raises(FileNotFoundError):
        B.dataset("pf5:ks_v1", root=tmp_path)                                # routed to bench.forecast.ks1d: no pf5_ks_v1.npz here
    with pytest.raises(B.PopulationError):
        B.dataset("pf5:ks_v1", root=tmp_path, part="confirm")               # KS has no confirmation population (refused first)
    with pytest.raises(B.BenchKeyError):
        B.dataset("pf5:ks_v1", root=tmp_path, grid=64)                      # 128 periodic sites only
    with pytest.raises(B.PopulationError):
        B.dataset("v2:poisson_ell009_ref128", root=tmp_path, part="holdout")
    with pytest.raises(B.BenchKeyError):
        B.dataset("v2:poisson_ell009_ref128", root=tmp_path, grid=256)       # resolution views: rough Poisson / NS only


@needs_v2
def test_v2_records_inputs_targets_and_score_follow_the_october_harness():
    from pdeobs.revision.data import apply_layout
    from pdeobs.revision.v2masks import protocol_mask
    ds = B.dataset("v2:poisson_ell0025_ref128", root=V2, part="test")
    assert len(ds) == 1800 and sorted(ds.ids) == ds.ids
    assert ds.receipt["sample_ids_sha256"] and set(ds.regimes) == {"low", "medium", "high"}
    op = B.observation("v2:C256")
    blk = B.masks(op, pde=ds.pde, parents=ds.parent_ids[:20], record_ids=ds.ids[:20])
    apply_layout(ds.handle, "C256", pde=ds.pde, rep=0)
    for k in range(20):
        item_mask = np.asarray(ds.handle[k]["mask"]).reshape(128, 128) > 0.5
        assert np.array_equal(item_mask, blk.masks[k])
        assert np.array_equal(blk.masks[k], protocol_mask("C256", ds.pde, ds.parent_ids[k], rep=0, n=128))
    inp = B.inputs(ds, op)
    assert inp.available.reshape(len(ds), -1).sum(1).tolist() == [256] * len(ds)
    tg = B.targets(ds)
    pred = B.predict(B.nearest_fill(), inp)
    rep = B.score(pred, tg)
    assert rep.valid and rep.n == 1800 and np.isfinite(rep.summaries["error"]["mean"])
    assert "target" not in inp.context[0] and "regime" not in inp.context[0]


@needs_v2
def test_noisy_inputs_change_only_visible_values():
    ds = B.dataset("v2:poisson_ell009_ref128", root=V2, part="test")
    op, pert = B.perturb(B.observation("v2:U256"), noise=B.NoiseSpec(0.01, 1, "n2", s_train=0.5))
    clean = B.inputs(ds, op)
    noisy = B.inputs(ds, op, perturbation=pert)
    assert np.array_equal(clean.available, noisy.available)
    d = noisy.values[noisy.available] - clean.values[clean.available]
    assert np.all(np.isfinite(d)) and 0 < np.std(d) < 0.02


@needs_rpb
def test_rpb_records_are_on_64():
    ds = B.dataset("rpb:poisson_rpb_ref128", root=RPB, part="test")
    assert ds.grid == 64 and len(ds) == 256
    assert B.suite("v2eval7", grid=64).labels() == ["U256__rep0", "C256__rep0", "U1024__rep0", "C1024__rep0", "G256__rep0"]
