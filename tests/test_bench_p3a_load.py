"""pdeobs.bench phase 3, part A: the October checkpoint loader ``pdeobs.bench.load`` (components M03 October FNO, M04
Voronoi-CNN). Synthetic, CPU, no data: the checkpoints are built and saved by the tests themselves (random or hand-set
weights), the recipes come from configs/paper/october/recipes.yaml of this checkout.

What is shown:
  architecture   the run identity -> recipe -> network mapping (FNO / Voronoi-CNN, NormWrap, rollout wrapper, fill, grid);
                 the derived parameter counts (1,186,497 for the October FNO, 685,201 for the Voronoi-CNN)
  contract       no target argument anywhere; refusal of a wrong grid, channel count, PDE, task, fill topology, namespace
  digests        fail closed on a mismatch, a malformed or a missing expected digest; models manifests; run directories
                 (completion status, checkpoint digest, identity task, receipt parameter count / architecture)
  V4 guard       buffers present, finite, not (0, 1), equal to every frozen record; the campaign root rule
  arithmetic     predictions equal the October network call (pdeobs.training._to_tensor / _forward layout) bit for bit;
                 the cuFFT-compatible CPU option; rollouts of three frames; determinism; golden values of the Voronoi-CNN
                 input construction (nearest fill against the brute-force reference, mask and boundary-ring channels)
"""
from __future__ import annotations

import contextlib
import inspect
import json
import types
import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pdeobs import bench as B  # noqa: E402
from pdeobs.bench import load as L  # noqa: E402
from pdeobs.bench.inputs import FieldInputs  # noqa: E402

RUN_V4C = "V4C__poisson__ell009__fno__U256__s1101"            # FNO + NormWrap, zero fill (static)
RUN_P4F = "P4__poisson__ell009__fno__U256__s1101"             # FNO, zero fill, frozen V2 recipe
RUN_P4V = "P4__poisson__ell009__voronoi_cnn__U256__s1101"     # Voronoi-CNN, nearest fill
RUN_NS = "P4__ns__ell009__fno__U256__s1101"                   # rollout FNO (frames 1-3)
RUN_NSV4 = "V4C__ns__ell0025__fno__U256__s1101"               # rollout FNO inside NormWrap
RUN_RPBN = "RPBn__poisson__rpb__voronoi_cnn__U256__s1101"     # Voronoi-CNN + NormWrap(filled), 64^2
RUN_E6 = "E6__poisson__ell0025__fno__G256__nearest__s1101"    # nearest-fill FNO + NormWrap
FNO_PARAMETERS = 1186497
VORONOI_PARAMETERS = 685201
FORBIDDEN = {"target", "targets", "reference", "references", "truth", "y_true", "ground_truth", "solution"}


def _fno_count(width=32, modes=12, layers=4, cin=1, gch=1, cout=1):
    lift = (cin + 1 + gch + 2) * width + width
    spectral = 2 * width * width * modes * modes
    local = width * width + width
    norm = 2 * width
    project = width * 2 * width + 2 * width + 2 * width * cout + cout
    return lift + layers * (spectral + local + norm) + project


def _voronoi_count(gch=1, filters=48, hidden=7, kernel=7, out_kernel=3):
    first = (2 + gch) * filters * kernel * kernel + filters
    mid = (hidden - 1) * (filters * filters * kernel * kernel + filters)
    return first + mid + filters * out_kernel * out_kernel + 1


def _model(run, seed=0, mu=None, sigma=None):
    torch.manual_seed(seed)
    m = L.build(run)
    if mu is not None:
        m.v4_mu.fill_(float(mu))
        m.v4_sigma.fill_(float(sigma))
    return m


def _save(tmp_path, model, name="weights.pt", payload=False):
    state = model.state_dict()
    p = tmp_path / name
    torch.save({"model_state": state, "epoch": 250} if payload else state, p)
    return p, L.sha256_file(p)


def _inputs(n=2, grid=128, pde="poisson", k=256, seed=0, channels=1, task=None, horizon=None, context_pde=None, periodic=None,
            namespace="v2", dyadic=False, context=None):
    rng = np.random.default_rng(seed)
    if dyadic:
        vals = (rng.integers(4, 13, size=(n, grid, grid, channels)) / 8.0).astype(np.float32)
    else:
        vals = rng.uniform(0.5, 1.5, size=(n, grid, grid, channels)).astype(np.float32)
    avail = np.zeros((n, grid, grid), dtype=bool)
    for i in range(n):
        avail[i].flat[rng.choice(grid * grid, k, replace=False)] = True
    static = pde in ("poisson", "darcy", "helmholtz")
    task = task or ("recovery" if static else "forecast")
    horizon = horizon if horizon is not None else (0 if task == "recovery" else 3)
    ctx = context if context is not None else [{"sample_id": f"r{i}", "pde": context_pde or pde} for i in range(n)]
    return FieldInputs(values=vals, available=avail, ids=[f"r{i}" for i in range(n)], pde=pde, task=task, horizon=horizon,
                       periodic=(not static) if periodic is None else periodic, observation={"namespace": namespace, "name": "U256"},
                       context=ctx)


def _direct(model, x, avail, pde, *, rollout=False, cufft=True):
    """The October network call written out: BCHW float32, (m > 0) mask, boundary-ring geometry; rollouts with a
    (B, 1, C, H, W) history and horizon 3."""
    from pdeobs.bench.adapters.external import evaluation_arithmetic, ring_geometry
    from pdeobs.revision.fftcompat import cufft_c2r_on_cpu
    n, h, w, _ = x.shape
    obs = torch.as_tensor(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))
    m = torch.as_tensor(np.ascontiguousarray(avail.astype(np.float32)[:, None]))
    g = torch.as_tensor(np.ascontiguousarray(np.broadcast_to(ring_geometry(h, pde), (n, h, w))[:, None]))
    model.eval()
    with torch.no_grad(), evaluation_arithmetic(), (cufft_c2r_on_cpu() if cufft else contextlib.nullcontext()):
        if rollout:
            return model(obs[:, None], mask=m[:, None], horizon=3, geometry=g).numpy().transpose(0, 1, 3, 4, 2)
        return model(obs, mask=m, geometry=g).numpy().transpose(0, 2, 3, 1)


# ---------------------------------------------------------------------------------------------------------------- architecture
def test_architecture_mapping_of_the_frozen_recipes():
    a = L.architecture(RUN_V4C)
    assert (a.method_key, a.component, a.task, a.rollout, a.horizon, a.fill, a.grid) == ("method:fno_v2", "M03", "recovery", False, 0, "zero", 128)
    assert a.normwrap and not a.normwrap_filled and a.spectral and a.permissions == ("P-STAT",) and a.cohort == "oct_v4"
    assert a.network["one_step"] == "CompactFNO2d" and a.network["normaliser_wrapper"] == "NormWrap"
    assert {k: a.network["kwargs"][k] for k in ("width", "modes", "layers", "geometry_channels", "in_channels")} == \
        {"width": 32, "modes": 12, "layers": 4, "geometry_channels": 1, "in_channels": 1}
    assert a.geometry == "outer_wall_v1" and not a.periodic
    v = L.architecture(RUN_P4V)
    assert (v.method_key, v.component, v.fill, v.normwrap, v.spectral, v.cohort) == ("method:voronoi_cnn", "M04", "nearest", False, False, "oct_v2")
    assert v.network["one_step"] == "VoronoiCNN" and v.network["kwargs"]["filters"] == 48
    ns = L.architecture(RUN_NS)
    assert (ns.task, ns.rollout, ns.horizon, ns.periodic, ns.geometry, ns.fill, ns.permissions) == \
        ("forecast", True, 3, True, "zeros", "zero", ("P-FCST",))
    assert ns.network["rollout_wrapper"] == "AutoregressiveModel" and L.architecture(RUN_NSV4).normwrap
    r = L.architecture(RUN_RPBN)
    assert (r.grid, r.normwrap, r.normwrap_filled, r.fill, r.dataset_id) == (64, True, True, "nearest", "v2_poisson_rpb_ref128")
    e = L.architecture(RUN_E6)
    assert (e.fill, e.normwrap, e.normwrap_filled, e.method) == ("nearest", True, True, "fno")
    n3 = L.architecture("N3GJ2__poisson__ell0025__fno__s1101")     # a five-token run id: the cohort fixes the protocol
    assert n3.recipe["protocol"] == "GJ2_K256" and n3.normwrap
    assert L.architecture("P4__poisson__ell009__fno__U256__s1104").cohort == "oct_posthoc"


def test_unsupported_runs_and_keys_are_refused_with_the_reason():
    with pytest.raises(B.Unavailable, match="adapter"):
        L.architecture("V4C__poisson__ell009__cno_classic__U256__s1101")
    with pytest.raises(B.Unavailable):                               # V4-E groups hold cells (parameter channel), no recipe
        L.architecture("V4E__ns__ell0025__fno__full_nuhidden__s1101")
    task = dict(L.recipe_for(RUN_V4C), param_channel="hidden")
    with pytest.raises(B.Unavailable, match="parameter channel"):
        L.architecture(task)
    with pytest.raises(L.LoadError, match="does not belong"):
        L.architecture(dict(L.recipe_for(RUN_V4C), dataset_id="v2_darcy_ell009_ref128"))
    assert L.method_of_key("method:fno_v2") == "fno" and L.method_of_key("voronoi_cnn") == "voronoi_cnn"
    with pytest.raises(L.LoadError, match="not an October network"):
        L.method_of_key("grid:fno")
    with pytest.raises(B.Unavailable, match="adapter"):
        L.method_of_key("method:cno_classic")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(B.Unavailable, match="adapter"):
            L.method_of_key("method:senseiver")                         # the announced alias to senseiver_v2
    with pytest.raises(L.LoadError):
        L.recipe_for()
    with pytest.raises(L.LoadError, match="different runs"):
        L.recipe_for(RUN_V4C, recipe=RUN_P4F)


def test_parameter_counts_are_the_derived_values():
    from pdeobs.bench.adapters.external import parameter_count
    assert _fno_count() == FNO_PARAMETERS and _voronoi_count() == VORONOI_PARAMETERS
    assert parameter_count(_model(RUN_V4C)) == FNO_PARAMETERS          # NormWrap adds buffers, no parameters
    assert parameter_count(_model(RUN_NS)) == FNO_PARAMETERS           # the rollout wrapper adds nothing
    assert parameter_count(_model(RUN_P4V)) == VORONOI_PARAMETERS
    assert parameter_count(_model(RUN_RPBN)) == VORONOI_PARAMETERS
    assert sorted(k for k in _model(RUN_V4C).state_dict() if k.startswith("v4_")) == ["v4_mu", "v4_sigma"]


# ---------------------------------------------------------------------------------------------------------------- contract
def test_no_target_argument_anywhere(tmp_path):
    p, sha = _save(tmp_path, _model(RUN_P4F))
    pred = L.load("method:fno_v2", p, recipe=RUN_P4F, expected_sha256=sha)
    for fn in (L.load, L.load_run, L.load_rev_real, L.predict, L.check_inputs, L.check_arrays, L.network_fn, L.build, L.architecture,
               pred.fn, B.predict):
        assert not FORBIDDEN & set(inspect.signature(fn).parameters), fn
    assert callable(L) and type(L).__name__ == "_CallableModule"
    import pdeobs.bench.load as L2
    assert L2 is L
    again = L("method:fno_v2", p, recipe=RUN_P4F, expected_sha256=sha)   # the module call is load(...)
    assert again.card["checkpoint"]["sha256"] == sha and again.card["schema"] == L.LOAD_SCHEMA


def test_wrong_grid_channels_pde_task_and_namespace_are_refused(tmp_path):
    p, sha = _save(tmp_path, _model(RUN_P4F))
    pred = L.load("method:fno_v2", p, recipe=RUN_P4F, expected_sha256=sha)
    with pytest.raises(L.IncompatibleInputs, match="grid"):
        B.predict(pred, _inputs(grid=64, k=64))                       # the plain bench path refuses too (fn-level check)
    with pytest.raises(L.IncompatibleInputs, match="channels"):
        B.predict(pred, _inputs(channels=2))
    with pytest.raises(L.IncompatibleInputs, match="parent's PDE"):
        B.predict(pred, _inputs(context_pde="darcy"))
    with pytest.raises(L.IncompatibleInputs, match="task"):
        L.predict(pred, _inputs(task="forecast", horizon=3))
    with pytest.raises(L.IncompatibleInputs, match="periodic"):
        L.predict(pred, _inputs(periodic=True))
    with pytest.raises(L.IncompatibleInputs, match="namespace"):
        L.predict(pred, _inputs(namespace="piv"))
    with pytest.raises(L.IncompatibleInputs, match="belongs to poisson"):
        L.predict(pred, _inputs(pde="darcy", context_pde="poisson"))
    shift = _inputs(context=[{"sample_id": f"r{i}", "dataset_id": "v2_poisson_ell0025_ref128"} for i in range(2)])
    out = L.predict(pred, shift)                                      # a construction shift of the same PDE is allowed
    assert out.values.shape == (2, 128, 128, 1) and out.provenance["reference_used"] is False
    ns = L.load("method:fno_v2", _save(tmp_path, _model(RUN_NS), "ns.pt")[0], recipe=RUN_NS, allow_unverified=True)
    with pytest.raises(L.IncompatibleInputs, match="horizon"):
        L.predict(ns, _inputs(pde="navier_stokes", horizon=2))
    with pytest.raises(B.BenchContractError):
        L.check_inputs(B.zero_fill(), _inputs())                      # not a bench.load predictor


# ---------------------------------------------------------------------------------------------------------------- digests
def test_digest_verification_fails_closed(tmp_path):
    p, sha = _save(tmp_path, _model(RUN_P4F), payload=True)
    ok = L.load("method:fno_v2", p, recipe=RUN_P4F, expected_sha256=sha.upper())
    assert ok.card["checkpoint"]["verified"] and ok.card["checkpoint"]["verified_against"] == "expected_sha256"
    assert not any("unverified" in s for s in ok.card["labels"])
    with pytest.raises(L.DigestMismatch):
        L.load("method:fno_v2", p, recipe=RUN_P4F, expected_sha256="0" * 64)
    with pytest.raises(L.LoadError, match="not a SHA-256"):
        L.load("method:fno_v2", p, recipe=RUN_P4F, expected_sha256="abc")
    with pytest.raises(L.LoadError, match="no expected checkpoint SHA-256"):
        L.load("method:fno_v2", p, recipe=RUN_P4F)
    un = L.load("method:fno_v2", p, recipe=RUN_P4F, allow_unverified=True)
    assert not un.card["checkpoint"]["verified"] and any("unverified" in x for x in un.card["labels"])
    man = {"format": "pdeobs-october2026-models-manifest/1", "n_models": 1, "not_in_this_part": ["P4__poisson__ell009__fno__U256__s1102"],
           "models": [{"run_id": RUN_P4F, "cohort": "P4", "weights_sha256": sha, "files": ["weights.pt"]}]}
    via = L.load("method:fno_v2", p, recipe=RUN_P4F, models_manifest=man)
    assert via.card["checkpoint"]["verified_against"] == "models manifest weights_sha256"
    mp = tmp_path / "models_manifest.part-1.json"
    mp.write_text(json.dumps(dict(man, models=[dict(man["models"][0], weights_sha256="1" * 64)])), encoding="utf-8")
    with pytest.raises(L.DigestMismatch):
        L.load("method:fno_v2", p, recipe=RUN_P4F, models_manifest=mp)
    with pytest.raises(L.LoadError, match="not_in_this_part"):
        L.models_manifest_digest(man, "P4__poisson__ell009__fno__U256__s1102")
    with pytest.raises(L.LoadError, match="not both"):
        L.load("method:fno_v2", p, recipe=RUN_P4F, models_manifest=man, expected_sha256=sha)
    with pytest.raises(L.LoadError, match="names method:voronoi_cnn"):
        L.load("method:voronoi_cnn", p, recipe=RUN_P4F, expected_sha256=sha)


def test_strict_architecture_gate(tmp_path):
    p, sha = _save(tmp_path, _model(RUN_P4V))
    with pytest.raises(L.LoadError, match="strict load"):
        L.load("method:fno_v2", p, recipe=RUN_P4F, expected_sha256=sha)   # a Voronoi-CNN state under the FNO recipe
    pickled = tmp_path / "pickled.pt"
    torch.save({"model_state": _model(RUN_P4F).state_dict(), "rng": {"numpy": np.random.get_state(), "meta": types.SimpleNamespace(a=1)}},
               pickled)                                                   # a full training state: not weights-only loadable
    with pytest.raises(L.LoadError, match="trust_checkpoint"):
        L.load("method:fno_v2", pickled, recipe=RUN_P4F, expected_sha256=L.sha256_file(pickled))
    assert L.load("method:fno_v2", pickled, recipe=RUN_P4F, expected_sha256=L.sha256_file(pickled), trust_checkpoint=True)
    with pytest.raises(L.LoadError, match="receipt"):
        L.load("method:fno_v2", pickled, recipe=RUN_P4F, expected_sha256=L.sha256_file(pickled), trust_checkpoint=True,
               expected_parameters=FNO_PARAMETERS + 1)


# ---------------------------------------------------------------------------------------------------------------- V4 guard
def test_v4_normaliser_guard(tmp_path):
    default, sd = _save(tmp_path, _model(RUN_V4C), "default.pt")
    with pytest.raises(L.NormaliserGuardError, match="construction defaults"):
        L.load("method:fno_v2", default, recipe=RUN_V4C, expected_sha256=sd)
    p, sha = _save(tmp_path, _model(RUN_V4C, mu=0.25, sigma=2.0))
    ok = L.load("method:fno_v2", p, recipe=RUN_V4C, expected_sha256=sha)
    assert ok.card["normaliser"]["applies"] and ok.card["normaliser"]["mu"] == 0.25 and ok.card["normaliser"]["recomputed"] is False
    rec = {"dataset_id": "v2_poisson_ell009_ref128", "mu": 0.25, "sigma": 2.0, "records": 9000, "version": "v4norm/1"}
    assert L.load("method:fno_v2", p, recipe=RUN_V4C, expected_sha256=sha, v4_record=rec).card["normaliser"]["checked_against"][0]["source"] == "given record"
    with pytest.raises(L.NormaliserGuardError, match="differ"):
        L.load("method:fno_v2", p, recipe=RUN_V4C, expected_sha256=sha, v4_record=dict(rec, mu=0.2500001))
    with pytest.raises(L.NormaliserGuardError, match="belongs to"):
        L.load("method:fno_v2", p, recipe=RUN_V4C, expected_sha256=sha, v4_record=dict(rec, dataset_id="v2_poisson_ell0025_ref128"))
    root = tmp_path / "root"
    with pytest.raises(L.NormaliserGuardError, match="missing in this root"):
        L.load("method:fno_v2", p, recipe=RUN_V4C, expected_sha256=sha, v4_stats_root=root)
    L.stats_path(root, "v2_poisson_ell009_ref128").parent.mkdir(parents=True)
    L.stats_path(root, "v2_poisson_ell009_ref128").write_text(json.dumps(rec), encoding="utf-8")
    g = L.load("method:fno_v2", p, recipe=RUN_V4C, expected_sha256=sha, v4_stats_root=root).card["normaliser"]
    assert g["checked_against"][0]["source"].startswith("root record")
    with pytest.raises(L.NormaliserGuardError, match="no frozen statistics record"):
        L.load("method:fno_v2", p, recipe=RUN_V4C, expected_sha256=sha, require_v4_record=True)
    plain = _model(RUN_P4F).state_dict()
    plain["v4_mu"], plain["v4_sigma"] = torch.tensor(0.25), torch.tensor(2.0)
    bad = tmp_path / "bad.pt"
    torch.save(plain, bad)
    with pytest.raises(L.NormaliserGuardError, match="no v4_norm"):
        L.load("method:fno_v2", bad, recipe=RUN_P4F, expected_sha256=L.sha256_file(bad))
    bare = tmp_path / "bare.pt"
    torch.save({k[len("base."):]: v for k, v in _model(RUN_V4C).state_dict().items() if k.startswith("base.")}, bare)
    with pytest.raises(L.NormaliserGuardError, match="no frozen normaliser buffer"):
        L.load("method:fno_v2", bare, recipe=RUN_V4C, expected_sha256=L.sha256_file(bare))


# ---------------------------------------------------------------------------------------------------------------- arithmetic
@pytest.mark.parametrize("run,mu,sigma", [(RUN_V4C, 0.25, 2.0), (RUN_P4F, None, None), (RUN_E6, -0.5, 3.0)])
def test_predictions_equal_the_october_network_call(tmp_path, run, mu, sigma):
    model = _model(run, seed=3, mu=mu, sigma=sigma)
    p, sha = _save(tmp_path, model)
    pred = L.load("method:fno_v2", p, recipe=run, expected_sha256=sha)
    inp = _inputs(n=3, pde="poisson", seed=5)
    out = L.predict(pred, inp)
    x = inp.nearest_filled() if pred.fill == "nearest" else inp.zero_filled()
    ref = _direct(model, x, inp.available, "poisson", cufft=True)       # auto on a CPU = cuFFT-compatible
    assert out.values.dtype == np.float32 and out.values.shape == (3, 128, 128, 1)
    assert np.array_equal(out.values, ref)
    assert pred.card["fft"]["applied"] == "cufft_compat" and any("T3 cross kernel" in s for s in pred.card["labels"])
    assert out.predictor["method_status"] == "qualified" and out.predictor["component"] == "M03"


def test_cufft_compatible_cpu_option(tmp_path):
    from pdeobs.revision import fftcompat
    model = _model(RUN_P4F, seed=11)
    p, sha = _save(tmp_path, model)
    inp = _inputs(n=2, seed=7)
    auto = L.predict(L.load("method:fno_v2", p, recipe=RUN_P4F, expected_sha256=sha), inp).values
    cu = L.predict(L.load("method:fno_v2", p, recipe=RUN_P4F, expected_sha256=sha, fft="cufft_compat"), inp).values
    nat_p = L.load("method:fno_v2", p, recipe=RUN_P4F, expected_sha256=sha, fft="native")
    nat = L.predict(nat_p, inp).values
    assert np.array_equal(auto, cu) and not np.array_equal(cu, nat)    # independent +ky / -ky weights: the kernels differ
    assert np.array_equal(cu, _direct(model, inp.zero_filled(), inp.available, "poisson", cufft=True))
    assert np.array_equal(nat, _direct(model, inp.zero_filled(), inp.available, "poisson", cufft=False))
    assert nat_p.card["fft"]["applied"] == "native" and any("native CPU inverse FFT" in s for s in nat_p.card["labels"])
    assert torch.fft.irfft2 is fftcompat._NATIVE_IRFFT2                                     # the patch never leaks out of a call
    v = L.load("method:voronoi_cnn", _save(tmp_path, _model(RUN_P4V), "v.pt")[0], recipe=RUN_P4V, allow_unverified=True)
    assert v.card["fft"]["applied"] == "not_applicable"
    with pytest.raises(ValueError):
        L.load("method:fno_v2", p, recipe=RUN_P4F, expected_sha256=sha, fft="drop")


@pytest.mark.parametrize("run,mu,sigma", [(RUN_NS, None, None), (RUN_NSV4, 0.1, 4.0)])
def test_rollouts_predict_three_frames_as_the_october_call(tmp_path, run, mu, sigma):
    model = _model(run, seed=2, mu=mu, sigma=sigma)
    p, sha = _save(tmp_path, model)
    pred = L.load("method:fno_v2", p, recipe=run, expected_sha256=sha)
    inp = _inputs(n=2, pde="navier_stokes", seed=9)
    out = L.predict(pred, inp)
    assert out.values.shape == (2, 3, 128, 128, 1) and out.task == "forecast"
    assert np.array_equal(out.values, _direct(model, inp.zero_filled(), inp.available, "navier_stokes", rollout=True, cufft=True))
    assert not np.array_equal(out.values[:, 0], out.values[:, 1])      # three autoregressive steps, not one frame held


def test_determinism_of_loads_and_predictions(tmp_path):
    p, sha = _save(tmp_path, _model(RUN_P4V, seed=4))
    a = L.load("method:voronoi_cnn", p, recipe=RUN_P4V, expected_sha256=sha)
    b = L.load("method:voronoi_cnn", p, recipe=RUN_P4V, expected_sha256=sha)
    inp = _inputs(n=3, seed=1)
    pa, pa2, pb = L.predict(a, inp).values, L.predict(a, inp).values, L.predict(b, inp).values
    assert np.array_equal(pa, pa2) and np.array_equal(pa, pb)
    small = L.load("method:voronoi_cnn", p, recipe=RUN_P4V, expected_sha256=sha, batch=1)
    assert np.allclose(L.predict(small, inp).values, pa, rtol=1e-5, atol=1e-6)   # batch composition: the same values per record


def _golden_voronoi(model, *, scale=(1.0, 10.0, 100.0)):
    """Weights that make the Voronoi-CNN return obs + 10 mask + 100 geometry (centre taps only, ReLU-safe inputs)."""
    with torch.no_grad():
        net = model.base.net if hasattr(model, "base") else model.net
        for m in net:
            if isinstance(m, torch.nn.Conv2d):
                m.weight.zero_()
                m.bias.zero_()
        c = net[0].kernel_size[0] // 2
        for ch, s in enumerate(scale):
            net[0].weight[0, ch, c, c] = s
        for i in range(2, 13, 2):
            net[i].weight[0, 0, c, c] = 1.0
        net[14].weight[0, 0, 1, 1] = 1.0
    return model


def test_golden_voronoi_input_construction(tmp_path):
    from pdeobs.bench.adapters.external import ring_geometry
    from pdeobs.revision.fill import brute_force_index
    model = _golden_voronoi(_model(RUN_P4V))
    p, sha = _save(tmp_path, model)
    pred = L.load("method:voronoi_cnn", p, recipe=RUN_P4V, expected_sha256=sha)
    inp = _inputs(n=2, seed=13, k=200, dyadic=True)
    out = L.predict(pred, inp).values[..., 0]
    ring = ring_geometry(128, "poisson")
    for i in range(2):
        idx = brute_force_index(inp.available[i], False)                 # Euclidean, ties to the smallest flat index
        filled = inp.zero_filled()[i, ..., 0].reshape(-1)[idx.reshape(-1)].reshape(128, 128)
        want = filled + 10.0 * inp.available[i] + 100.0 * ring          # filled values differ by >= 1/8: atol 1e-3 separates them
        np.testing.assert_allclose(out[i], want, rtol=0, atol=1e-3)
    assert pred.card["licence"].startswith("port of kfukami/Voronoi-CNN") and "academic research use only" in pred.card["licence"]


def test_golden_normwrap_filled_voronoi_on_the_rpb_grid(tmp_path):
    from pdeobs.bench.adapters.external import ring_geometry
    from pdeobs.revision.fill import brute_force_index
    model = _golden_voronoi(_model(RUN_RPBN, mu=0.5, sigma=2.0))
    p, sha = _save(tmp_path, model)
    pred = L.load("method:voronoi_cnn", p, recipe=RUN_RPBN, expected_sha256=sha)
    inp = _inputs(n=2, grid=64, seed=17, k=64, dyadic=True)
    out = L.predict(pred, inp).values[..., 0]
    ring = ring_geometry(64, "poisson")
    for i in range(2):
        idx = brute_force_index(inp.available[i], False)
        filled = inp.zero_filled()[i, ..., 0].reshape(-1)[idx.reshape(-1)].reshape(64, 64)
        # mu + sigma * ((x - mu) / sigma + 10 m + 100 g) with the filled values kept (NormWrap filled: no re-masking)
        np.testing.assert_allclose(out[i], filled + 20.0 * inp.available[i] + 200.0 * ring, rtol=0, atol=1e-3)
    with pytest.raises(L.IncompatibleInputs, match="grid"):
        L.predict(pred, _inputs(n=1, grid=128))


# ---------------------------------------------------------------------------------------------------------------- run dirs
def _run_dir(tmp_path, run=RUN_V4C, *, status="completed", mu=0.25, sigma=2.0, root_record=True, receipt=None, data="v2"):
    root = tmp_path / "root"
    rd = root / "runs" / run
    (rd / "checkpoints").mkdir(parents=True)
    model = _model(run, seed=1, mu=mu, sigma=sigma) if L.architecture(run).normwrap else _model(run, seed=1)
    torch.save({"model_state": model.state_dict(), "optimizer_state": {}, "epoch": 250, "optimizer_steps": 1}, rd / "checkpoints" / "last.pt")
    sha = L.sha256_file(rd / "checkpoints" / "last.pt")
    (rd / "completion.json").write_text(json.dumps({"status": status, "task": run, "epochs": 250, "final_train_loss": 0.01,
                                                    "checkpoint_sha256": sha, "slices": 1, "utc": "2026-10-10T00:00:00Z"}), encoding="utf-8")
    task = dict(L.recipe_for(run), data=data)
    arch = L.architecture(run)
    if arch.normwrap:
        task["_v4_norm_stats"] = {"mu": mu, "sigma": sigma, "records": 9000, "field": "solution", "version": "v4norm/1"}
        if root_record:
            L.stats_path(root, arch.dataset_id).parent.mkdir(parents=True, exist_ok=True)
            L.stats_path(root, arch.dataset_id).write_text(json.dumps({"dataset_id": arch.dataset_id, "mu": mu, "sigma": sigma}), encoding="utf-8")
    (rd / "identity.json").write_text(json.dumps({"task": task, "recipe_sha256": "x"}), encoding="utf-8")
    (rd / "slices.json").write_text(json.dumps([{"device": "NVIDIA H200", "status": "completed"}]), encoding="utf-8")
    if receipt is not None:
        (rd / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
    return rd, sha, arch


def test_load_run_follows_the_campaign_parent_rule(tmp_path):
    arch = L.architecture(RUN_V4C)
    rd, sha, _ = _run_dir(tmp_path, receipt={"parameter_count": FNO_PARAMETERS, "architecture": arch.method_config, "devices": ["NVIDIA H200"]})
    p = L.load_run(rd)
    assert p.card["checkpoint"]["sha256"] == sha and "completion.json" in p.card["checkpoint"]["verified_against"]
    assert [c["source"].split(" ")[0] for c in p.card["normaliser"]["checked_against"]] == ["root", "identity"]
    assert p.card["trained_on"] == ["NVIDIA H200"] and p.card["receipt_architecture"]["core_equal"]
    assert p.card["parameters"] == {"count": FNO_PARAMETERS, "expected": FNO_PARAMETERS}
    out = L.predict(p, _inputs(n=1))
    assert out.values.shape == (1, 128, 128, 1)


def test_load_run_refusals(tmp_path):
    rd, _, _ = _run_dir(tmp_path / "a", status="failed_gate")
    with pytest.raises(L.LoadError, match="PARENT_INVALID"):
        L.load_run(rd)
    rd, _, _ = _run_dir(tmp_path / "b")
    comp = json.loads((rd / "completion.json").read_text(encoding="utf-8"))
    (rd / "completion.json").write_text(json.dumps(dict(comp, checkpoint_sha256="2" * 64)), encoding="utf-8")
    with pytest.raises(L.DigestMismatch):
        L.load_run(rd)
    rd, _, _ = _run_dir(tmp_path / "c", root_record=False)
    with pytest.raises(L.NormaliserGuardError, match="missing in this root"):
        L.load_run(rd)
    assert L.load_run(rd, stats_root=False).card["normaliser"]["checked_against"][0]["source"] == "identity task _v4_norm_stats"
    rd, _, _ = _run_dir(tmp_path / "d", receipt={"parameter_count": FNO_PARAMETERS + 3})
    with pytest.raises(L.LoadError, match="receipt"):
        L.load_run(rd)
    arch = L.architecture(RUN_V4C)
    wide = json.loads(json.dumps(arch.method_config))
    wide["kwargs"]["width"] = 64
    rd, _, _ = _run_dir(tmp_path / "e", receipt={"parameter_count": FNO_PARAMETERS, "architecture": wide})
    with pytest.raises(L.LoadError, match="architecture of receipt.json"):
        L.load_run(rd)
    rd, _, _ = _run_dir(tmp_path / "f", data="paper")
    with pytest.raises(B.Unavailable, match="T02"):
        L.load_run(rd)
    rd, _, _ = _run_dir(tmp_path / "g", run=RUN_P4V)
    v = L.load_run(rd)
    assert v.card["normaliser"]["applies"] is False and v.fill == "nearest"


# ---------------------------------------------------------------------------------------------------------------- command line
def test_command_line_load(tmp_path, capsys):
    from pdeobs.bench import cli_p3a
    p, sha = _save(tmp_path, _model(RUN_P4F))
    assert cli_p3a.main(["load", "--recipe", RUN_P4F, "--checkpoint", str(p), "--sha256", sha]) == 0
    card = json.loads(capsys.readouterr().out)
    assert card["component"] == "M03" and card["checkpoint"]["sha256"] == sha and card["name"] == "fno_v2"
    assert cli_p3a.main(["load", "--recipe", RUN_P4F, "--checkpoint", str(p), "--sha256", "3" * 64]) == 2
    assert cli_p3a.main(["load", "--recipe", "V4C__poisson__ell009__cno_classic__U256__s1101", "--checkpoint", str(p), "--sha256", sha]) == 3
    capsys.readouterr()
    rd, _, _ = _run_dir(tmp_path / "r")
    assert cli_p3a.main(["load", "--run-dir", str(rd)]) == 0
    card = json.loads(capsys.readouterr().out)
    assert card["run_id"] == RUN_V4C and "completion.json" in card["checkpoint"]["verified_against"] and card["normaliser"]["applies"]
    assert cli_p3a.main(["load", "--run-dir", str(rd), "--no-stats-root"]) == 0
    assert set(cli_p3a.COMMANDS) == {"load", "load-replay", "r05-sample"}
