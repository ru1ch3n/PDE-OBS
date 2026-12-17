"""pdeobs.bench phase 3, part A: gated checks of ``pdeobs.bench.load`` with campaign code, stored checkpoints and data.
Every test skips cleanly without its variables; skips are not passes.

  bridge fixtures (campaign code in a separate process, CPU; criterion <= 1e-6 absolute, T2):
    PDEOBS_CAMPAIGN_CODE     directory holding supp/ and rev8k/ (the October campaign code): rev8k.adapters.VoronoiCNN and
                             supp.v4norm.NormWrap against bench.load predictions of the same weights
    PDEOBS_CAMPAIGN_STACK    additionally: the campaign pdeobs stack (directory holding pdeobs/): its CompactFNO2d inside
                             supp.v4norm.NormWrap against bench.load (native CPU FFT on both sides)
  stored checkpoints (R05 quick check; a subset of records, never the receipt):
    PDEOBS_BENCH_V2_ROOT     the V2 store (views <dataset_id>[__grid<N>][__t4]/)
    PDEOBS_P3A_CHECKPOINTS   JSON file: [{"run_id", "checkpoint", "sha256" | "models_manifest", "stored", "trust" (optional),
                             "trained_device" (optional)}]; "stored" = the October per-record export v2eval7.csv.gz of the
                             run's part, or <October root>/runs/<run id>/eval/v2eval7
    PDEOBS_P3A_MAX_RECORDS   records per block (default 32); PDEOBS_P3A_DEVICE (default cpu)
  campaign run directories:
    PDEOBS_P3A_RUN_DIRS      JSON file: [{"run_dir": "<root>/runs/<run id>", "stats_root": optional}] (completion record,
                             identity task, receipt, the V4 root record); with PDEOBS_BENCH_V2_ROOT also a 16-record forward
  REV-REAL 2-channel case:
    PDEOBS_BENCH_PIV_STORE   the prepared REV-REAL store (pdeobs.measurements.realpdebench)
    PDEOBS_P3A_REAL_RUNS     JSON file: [{"checkpoint", "sha256", "completion" (optional path)}]
"""
from __future__ import annotations

import json
import os
import textwrap
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pdeobs import bench as B  # noqa: E402
from pdeobs.bench import load as L  # noqa: E402
from pdeobs.bench.adapters import campaign as CB  # noqa: E402

CODE = os.environ.get("PDEOBS_CAMPAIGN_CODE")
STACK = os.environ.get("PDEOBS_CAMPAIGN_STACK")
V2 = os.environ.get("PDEOBS_BENCH_V2_ROOT")
CKPTS = os.environ.get("PDEOBS_P3A_CHECKPOINTS")
RUNDIRS = os.environ.get("PDEOBS_P3A_RUN_DIRS")
PIV = os.environ.get("PDEOBS_BENCH_PIV_STORE")
REAL = os.environ.get("PDEOBS_P3A_REAL_RUNS")
DEVICE = os.environ.get("PDEOBS_P3A_DEVICE", "cpu")

HELPER = textwrap.dedent('''
    import numpy as np


    def _model(net, mu, sigma, filled):
        from supp.v4norm import NormWrap
        return net if mu is None else NormWrap(net, float(mu), float(sigma), filled=bool(filled))


    def _run(model, state, x, m, g):
        import torch
        model.load_state_dict({k: torch.as_tensor(np.asarray(v)) for k, v in state.items()}, strict=True)
        model.eval()

        def t(a):                       # the October evaluation passes 4-D tensors in channels_last (training._to_tensor)
            a = torch.as_tensor(np.ascontiguousarray(a))
            return a.contiguous(memory_format=torch.channels_last) if a.dim() == 4 else a
        with torch.no_grad():
            return model(t(x), mask=t(m), geometry=t(g)).contiguous().numpy()


    def voronoi_forward(state, x, m, g, mu=None, sigma=None, filled=False):
        from rev8k.adapters import VoronoiCNN
        return _run(_model(VoronoiCNN(geometry_channels=1), mu, sigma, filled), state, x, m, g)


    def fno_forward(state, x, m, g, kwargs, mu=None, sigma=None):
        import pdeobs
        from pdeobs.methods.neural import CompactFNO2d
        y = _run(_model(CompactFNO2d(**kwargs), mu, sigma, False), state, x, m, g)
        return y, pdeobs.__file__
''')


def _bundle(tmp_path):
    try:
        oct_ = CB.from_env("oct")
    except CB.BundleMissing as exc:
        pytest.skip(str(exc))
    code = tmp_path / "fixture_code"
    (code / "p3a_fixture").mkdir(parents=True)
    (code / "p3a_fixture" / "__init__.py").write_text(HELPER, encoding="utf-8")
    return CB.bundle("p3a_fixture", code, packages=("p3a_fixture",), extra=(oct_,))


def _inputs(n=2, grid=128, pde="poisson", seed=0, k=256):
    from pdeobs.bench.inputs import FieldInputs
    rng = np.random.default_rng(seed)
    vals = rng.uniform(-1.0, 1.0, size=(n, grid, grid, 1)).astype(np.float32)
    avail = np.zeros((n, grid, grid), dtype=bool)
    for i in range(n):
        avail[i].flat[rng.choice(grid * grid, k, replace=False)] = True
    return FieldInputs(values=vals, available=avail, ids=[f"r{i}" for i in range(n)], pde=pde, task="recovery", periodic=False,
                       observation={"namespace": "v2", "name": "U256"}, context=[{"sample_id": f"r{i}", "pde": pde} for i in range(n)])


def _bchw(inp, fill):
    from pdeobs.bench.adapters.external import ring_geometry
    x = inp.nearest_filled() if fill == "nearest" else inp.zero_filled()
    n, h, w, _ = x.shape
    g = np.ascontiguousarray(np.broadcast_to(ring_geometry(h, inp.pde), (n, h, w))[:, None]).astype(np.float32)
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2)), np.ascontiguousarray(inp.available.astype(np.float32)[:, None]), g


@pytest.mark.skipif(not CODE, reason="PDEOBS_CAMPAIGN_CODE not set: campaign fixture skipped")
@pytest.mark.parametrize("run,mu,sigma", [("P4__poisson__ell009__voronoi_cnn__U256__s1101", None, None),
                                          ("RPBn__poisson__rpb__voronoi_cnn__U256__s1101", 0.3, 1.7)])
def test_voronoi_and_normwrap_equal_the_campaign_classes(tmp_path, run, mu, sigma):
    b = _bundle(tmp_path)
    torch.manual_seed(21)
    model = L.build(run)
    if mu is not None:
        model.v4_mu.fill_(mu)
        model.v4_sigma.fill_(sigma)
    p = tmp_path / "w.pt"
    torch.save(model.state_dict(), p)
    pred = L.load("method:voronoi_cnn", p, recipe=run, expected_sha256=L.sha256_file(p))
    arch = L.architecture(run)
    inp = _inputs(grid=arch.grid, k=64 if arch.grid == 64 else 256)
    mine = L.predict(pred, inp).values
    x, m, g = _bchw(inp, arch.fill)
    state = {k: v.numpy() for k, v in model.state_dict().items()}
    theirs = CB.call(b, "p3a_fixture:voronoi_forward", state, x, m, g, mu, sigma, arch.normwrap_filled, workdir=tmp_path / "w").value
    assert np.abs(mine - theirs.transpose(0, 2, 3, 1)).max() <= 1e-6


@pytest.mark.skipif(not (CODE and STACK), reason="PDEOBS_CAMPAIGN_CODE / PDEOBS_CAMPAIGN_STACK not set: campaign FNO fixture skipped")
def test_fno_and_normwrap_equal_the_campaign_stack(tmp_path):
    b = _bundle(tmp_path)
    run = "V4C__poisson__ell009__fno__U256__s1101"
    torch.manual_seed(22)
    model = L.build(run)
    model.v4_mu.fill_(0.2)
    model.v4_sigma.fill_(1.5)
    p = tmp_path / "w.pt"
    torch.save(model.state_dict(), p)
    pred = L.load("method:fno_v2", p, recipe=run, expected_sha256=L.sha256_file(p), fft="native")
    inp = _inputs()
    mine = L.predict(pred, inp).values
    x, m, g = _bchw(inp, "zero")
    kwargs = dict(L.architecture(run).network["kwargs"])
    state = {k: v.numpy() for k, v in model.state_dict().items()}
    theirs, used = CB.call(b, "p3a_fixture:fno_forward", state, x, m, g, kwargs, 0.2, 1.5, workdir=tmp_path / "w").value
    assert Path(used).resolve().is_relative_to(Path(STACK).resolve())          # the campaign stack's pdeobs, never this tree
    assert np.abs(mine - theirs.transpose(0, 2, 3, 1)).max() <= 1e-6


def _entries(var):
    if not var or not os.path.isfile(var):
        pytest.skip("variable not set or not a file")
    return json.loads(Path(var).read_text(encoding="utf-8"))


@pytest.mark.skipif(not (V2 and CKPTS), reason="PDEOBS_BENCH_V2_ROOT / PDEOBS_P3A_CHECKPOINTS not set: stored-checkpoint check skipped")
def test_stored_checkpoints_replay_v2eval7_on_a_subset(tmp_path):
    from pdeobs.bench.load_receipts import replay
    k = int(os.environ.get("PDEOBS_P3A_MAX_RECORDS", "32"))
    for e in _entries(CKPTS):
        arch = L.architecture(e["run_id"])
        pred = L.load(arch.method_key, e["checkpoint"], recipe=e["run_id"], expected_sha256=e.get("sha256"),
                      models_manifest=e.get("models_manifest"), trust_checkpoint=bool(e.get("trust")), device=DEVICE)
        rec = replay(pred, e["run_id"], "v2eval7", data_root=V2, stored=e["stored"], max_records=k, trained_device=e.get("trained_device"))
        s = rec["summary"]
        assert s["complete"] and s["controls_ok"], (e["run_id"], s)
        if rec["class"]["gated"]:
            assert s["all_T2_OCT"], (e["run_id"], s)
        assert rec["geometry"]["checked_records"] >= 1 and rec["replayed_n"] == k


@pytest.mark.skipif(not RUNDIRS, reason="PDEOBS_P3A_RUN_DIRS not set: campaign run directories skipped")
def test_campaign_run_directories_load_with_their_records():
    for e in _entries(RUNDIRS):
        e = {"run_dir": e} if isinstance(e, str) else e
        p = L.load_run(e["run_dir"], stats_root=e.get("stats_root"), trust_checkpoint=True, device=DEVICE)
        comp = json.loads((Path(e["run_dir"]) / "completion.json").read_text(encoding="utf-8"))
        assert p.card["checkpoint"]["sha256"] == comp["checkpoint_sha256"]
        if p.card["architecture"]["normwrap"]:
            assert p.card["normaliser"]["checked_against"], e
        if V2:
            arch = p.card["architecture"]
            key = "rpb:poisson_rpb_ref128" if arch["dataset_id"] == "v2_poisson_rpb_ref128" else "v2:" + arch["dataset_id"][3:]
            native = 64 if key.startswith("rpb:") else 128
            ds = B.dataset(key, root=V2, part="test", grid=None if arch["grid"] == native else arch["grid"])
            inp = B.inputs(ds, B.observation("v2:U256"))
            from pdeobs.bench.load_receipts import _subset_inputs
            out = L.predict(p, _subset_inputs(inp, list(range(16))))
            assert np.isfinite(out.values).all()


@pytest.mark.skipif(not (PIV and REAL), reason="PDEOBS_BENCH_PIV_STORE / PDEOBS_P3A_REAL_RUNS not set: REV-REAL check skipped")
def test_rev_real_two_channel_checkpoints():
    from pdeobs import measurements as M
    from pdeobs.measurements import realpdebench as RP
    support, _ = RP.load_support(PIV)
    frames = RP.load_prepared(PIV, "test_in")
    first_run = str(frames["run"][0])
    inp, _ref = B.measured(PIV, part="test_in", view="U256", runs=[first_run])
    for e in _entries(REAL):
        p = L.load_rev_real(e["checkpoint"], support, expected_sha256=e["sha256"], trust_checkpoint=True, device=DEVICE,
                            completion=e.get("completion"))
        out = M.predict(p, inp)
        v = np.asarray(out.values)
        assert p.provenance["bench_load"]["checkpoint_sha256"] == e["sha256"] and v.shape[-1] == 2
        assert np.isfinite(v[:, np.asarray(out.defined, dtype=bool)] if np.asarray(out.defined).ndim == 2 else v).all()
        with pytest.raises(L.DigestMismatch):
            L.load_rev_real(e["checkpoint"], support, expected_sha256="0" * 64, trust_checkpoint=True)
