"""pdeobs.bench phase 2 part C: the campaign bridge, the pinned-checkout verifier and the cno_classic / senseiver_v2 adapters.

Synthetic tests need no data and no third-party code: the bridge runs a tiny package written into tmp_path in a subprocess,
the verifier runs on a temporary git repository, and the adapter wiring is exercised with FAKE upstream modules written by
the test itself (never the real upstream code) behind a monkeypatched attestation.

Gated tests (skipped cleanly without their variables; skips are not passes):
  forward checks (receipt R06 sample, phase-2 GPU job)
    PDEOBS_ADAPTER_RUNS        JSON file: [{"method": "cno_classic" | "senseiver_v2", "run_id": ..., "checkpoint": ..., "sha256": optional}]
    PDEOBS_BENCH_V2_ROOT       the V2 store
    PDEOBS_BENCH_OCT_RUNS      <October root>/runs (stored eval/v2eval7/<view>.score.json), and / or
    PDEOBS_BENCH_OCT_PER_RECORD  the October per-record export v2eval7.csv.gz (part-A or part-B)
    PDEOBS_CNO_CHECKOUT, PDEOBS_CNO_LOCK, PDEOBS_CNO_TOOLCHAIN       cno_classic (CUDA only)
    PDEOBS_SENSEIVER_CHECKOUT, PDEOBS_SENSEIVER_LOCK                 senseiver_v2
    PDEOBS_ADAPTER_EXTRA_SITE  optional site directory (einops / requests / ninja), PDEOBS_ADAPTER_DEVICE (default cuda)
    PDEOBS_ADAPTER_MAX_RECORDS optional record limit per view
  lock check: the checkouts verify against their locks (PDEOBS_CNO_CHECKOUT + PDEOBS_CNO_LOCK; PDEOBS_SENSEIVER_*)
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pytest

from pdeobs import bench as B
from pdeobs.bench.adapters import campaign as CB
from pdeobs.bench.adapters import external as X
from pdeobs.bench.adapters import upstream as U


# ---------------------------------------------------------------------------------------------------------------- bridge
def test_codec_round_trip_is_exact():
    arrays: dict = {}
    obj = {"a": np.arange(6, dtype=np.float32).reshape(2, 3) / 7, "b": (1, 2.5, "x", None, True), "c": {("k", 1): [np.float32(0.1), np.int64(3)]},
           "d": {1, 2}, "e": [float("nan"), float("inf"), -float("inf")], "f": np.array([1e-300, -0.0])}
    enc = CB.encode(obj, arrays)
    json.dumps(enc)                                            # JSON-able
    back = CB.decode(json.loads(json.dumps(enc)), arrays)
    assert np.array_equal(back["a"], obj["a"]) and back["a"].dtype == np.float32
    assert back["b"] == obj["b"] and isinstance(back["b"], tuple)
    v = back["c"][("k", 1)]
    assert type(v[0]) is np.float32 and v[0] == np.float32(0.1) and type(v[1]) is np.int64
    assert back["d"] == {1, 2}
    assert math.isnan(back["e"][0]) and back["e"][1] == float("inf") and back["e"][2] == -float("inf")
    assert np.array_equal(back["f"], obj["f"]) and np.signbit(back["f"][1])
    with pytest.raises(TypeError):
        CB.encode(np.array([object()], dtype=object), {})


def test_tree_digest_detects_any_change(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "pkg" / "__pycache__").mkdir()
    (tmp_path / "pkg" / "__pycache__" / "a.cpython.pyc").write_bytes(b"ignored")
    d1 = CB.tree_digest(tmp_path / "pkg")
    assert d1["n_files"] == 1 and list(d1["files"]) == ["a.py"]
    (tmp_path / "pkg" / "a.py").write_text("x = 2\n", encoding="utf-8")
    assert CB.tree_digest(tmp_path / "pkg")["tree_sha256"] != d1["tree_sha256"]


def _demo_bundle(tmp_path, **kw):
    pkg = tmp_path / "code" / "demo_pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(textwrap.dedent('''
        import os, sys
        import numpy as np
        def stats(a, *, scale=1.0):
            a = np.asarray(a, dtype=np.float64) * scale
            return {"sum": a.sum(), "rows": a.sum(1), "shape": a.shape, "f32": np.float32(a[0, 0])}
        def environment():
            return {"pdeobs_imported": "pdeobs" in sys.modules, "rex_root": os.environ.get("REX_ROOT"), "path0": sys.path[0]}
        def fail():
            raise ValueError("planted failure")
        '''), encoding="utf-8")
    (pkg / "cli.py").write_text("import sys\nif __name__ == '__main__':\n    sys.exit(int(sys.argv[1]))\n", encoding="utf-8")
    return CB.bundle("demo", tmp_path / "code", packages=["demo_pkg"], **kw)


def test_bridge_call_runs_in_a_separate_isolated_process(tmp_path):
    b = _demo_bundle(tmp_path)
    a = np.random.default_rng(0).standard_normal((4, 5))
    res = CB.call(b, "demo_pkg:stats", a, scale=2.0, workdir=tmp_path / "w1")
    want = np.asarray(a, dtype=np.float64) * 2.0
    assert res.ok and res.value["sum"] == want.sum() and np.array_equal(res.value["rows"], want.sum(1))
    assert res.value["shape"] == (4, 5) and type(res.value["f32"]) is np.float32
    rec = res.receipt
    assert rec["schema"] == CB.BRIDGE_SCHEMA and rec["code"]["packages"]["demo_pkg"]["n_files"] == 2 and rec["rc"] == 0
    assert json.loads((tmp_path / "w1" / "receipt.json").read_text(encoding="utf-8"))["module"] == "demo_pkg"
    env = CB.call(b, "demo_pkg:environment", workdir=tmp_path / "w2").value
    assert env["pdeobs_imported"] is False                      # the tree under test is not on the subprocess path
    assert env["rex_root"].startswith(str(tmp_path / "w2"))     # rex writers are redirected into the work directory
    assert env["path0"] == str(tmp_path / "code")
    with pytest.raises(FileExistsError):
        CB.call(b, "demo_pkg:environment", workdir=tmp_path / "w2")   # every call uses a new work directory


def test_bridge_failures_and_digest_gate(tmp_path):
    b = _demo_bundle(tmp_path)
    with pytest.raises(CB.BridgeError, match="planted failure"):
        CB.call(b, "demo_pkg:fail", workdir=tmp_path / "w1")
    soft = CB.call(b, "demo_pkg:fail", workdir=tmp_path / "w2", check=False)
    assert not soft.ok and "planted failure" in soft.receipt["error"]
    with pytest.raises(CB.BridgeMismatch):
        CB.call(b, "demo_pkg:stats", np.ones((2, 2)), expect={"demo_pkg": "0" * 64}, workdir=tmp_path / "w3")
    good = b.hashes()["packages"]["demo_pkg"]["tree_sha256"]
    assert CB.call(b, "demo_pkg:stats", np.ones((2, 2)), expect={"demo_pkg": good}, workdir=tmp_path / "w4").ok
    assert CB.run_module(b, "demo_pkg.cli", ["0"], workdir=tmp_path / "w5").ok
    r3 = CB.run_module(b, "demo_pkg.cli", ["3"], workdir=tmp_path / "w6", check=False)
    assert r3.receipt["rc"] == 3 and not r3.ok


def test_bundles_from_the_environment_fail_closed(monkeypatch, tmp_path):
    for var in ("PDEOBS_REBUTTAL_CODE", "PDEOBS_REX_CODE"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(CB.BundleMissing, match="PDEOBS_REBUTTAL_CODE"):
        CB.from_env("reb")
    (tmp_path / "rex").mkdir()
    monkeypatch.setenv("PDEOBS_REX_CODE", str(tmp_path))
    with pytest.raises(CB.BundleMissing, match="PDEOBS_REBUTTAL_CODE"):
        CB.from_env("rex")                                      # rex imports reb: both are required
    monkeypatch.setenv("PDEOBS_REBUTTAL_CODE", str(tmp_path))
    with pytest.raises(CB.BundleMissing, match="reb"):
        CB.from_env("rex")                                      # the directory holds no reb/ package
    assert set(CB.describe()["bundles"]) == {"oct", "reb", "pf5", "rex"}


# ---------------------------------------------------------------------------------------------------------------- upstream
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not available")


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def _repo(tmp_path):
    repo = tmp_path / "up"
    (repo / "sub").mkdir(parents=True)
    (repo / "sub" / "a.py").write_text("A = 1\n", encoding="utf-8")
    (repo / "sub" / "k.cu").write_text("// kernel\n", encoding="utf-8")
    (repo / "sub" / "notes.md").write_text("not pinned\n", encoding="utf-8")
    (repo / "LICENSE").write_text("licence text\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    head = _git(repo, "rev-parse", "HEAD")
    return repo, U.UpstreamPin(key="demo", repository="local", commit=head, paths=("sub",), extra_files=("LICENSE",))


@needs_git
def test_lock_and_verification_of_a_clean_pinned_checkout(tmp_path):
    repo, pin = _repo(tmp_path)
    lock = U.record_lock(repo, pin, tmp_path / "lock.json")
    assert sorted(lock["files"]) == ["LICENSE", "sub/a.py", "sub/k.cu"]          # code files + the licence text, not notes.md
    att = U.verify_checkout(repo, pin, lock=tmp_path / "lock.json")
    assert att["status"] == "attested" and att["tree_sha256"] == lock["tree_sha256"]
    with pytest.raises(FileExistsError):
        U.record_lock(repo, pin, tmp_path / "lock.json")                          # write-once
    with pytest.raises(U.UpstreamUnpinned):
        U.verify_checkout(repo, pin)                                              # no lock, no digests in code: refused
    (repo / "sub" / "__pycache__").mkdir()
    (repo / "sub" / "__pycache__" / "a.cpython.pyc").write_bytes(b"x")
    assert U.verify_checkout(repo, pin, lock=tmp_path / "lock.json")["status"] == "attested"   # bytecode is ignored


@needs_git
def test_verification_refuses_edits_untracked_code_other_commits_and_forged_locks(tmp_path):
    repo, pin = _repo(tmp_path)
    U.record_lock(repo, pin, tmp_path / "lock.json")
    (repo / "sub" / "a.py").write_text("A = 2\n", encoding="utf-8")
    with pytest.raises(U.UpstreamError, match="not clean"):
        U.verify_checkout(repo, pin, lock=tmp_path / "lock.json")
    _git(repo, "checkout", "-q", "--", "sub/a.py")
    (repo / "sub" / "b.py").write_text("B = 1\n", encoding="utf-8")
    with pytest.raises(U.UpstreamError, match="not clean"):
        U.verify_checkout(repo, pin, lock=tmp_path / "lock.json")
    (repo / "sub" / "b.py").unlink()
    _git(repo, "commit", "-q", "--allow-empty", "-m", "later")
    with pytest.raises(U.UpstreamError, match="not the pinned commit"):
        U.verify_checkout(repo, pin, lock=tmp_path / "lock.json")
    _git(repo, "checkout", "-q", pin.commit)
    forged = json.loads((tmp_path / "lock.json").read_text(encoding="utf-8"))
    forged["files"]["sub/a.py"] = "0" * 64
    (tmp_path / "forged.json").write_text(json.dumps(forged), encoding="utf-8")
    with pytest.raises(U.UpstreamError, match="tree digest"):
        U.verify_checkout(repo, pin, lock=tmp_path / "forged.json")
    forged["tree_sha256"] = U.tree_sha256(forged["files"])
    (tmp_path / "forged2.json").write_text(json.dumps(forged), encoding="utf-8")
    with pytest.raises(U.UpstreamError, match="differs from the recorded digests"):
        U.verify_checkout(repo, pin, lock=tmp_path / "forged2.json")
    other = U.UpstreamPin(key="other", repository="local", commit=pin.commit, paths=("sub",))
    with pytest.raises(U.UpstreamError, match="lock of"):
        U.verify_checkout(repo, other, lock=tmp_path / "lock.json")


def test_pins_name_the_campaign_commits_and_licences():
    assert U.CNO_PIN.commit == "6e765198aa02b56352e0a3437104b9d9e337176e" and U.CNO_PIN.paths == ("CNO2d_classic",)
    assert U.SENSEIVER_PIN.commit == "e443eb0ca188b5e83a0e6ce5afb8db7d90393de1" and "model.py" in U.SENSEIVER_PIN.paths
    assert "NVIDIA" in U.CNO_PIN.licence and "non-commercial" in U.CNO_PIN.licence and "never" in U.CNO_PIN.redistribution
    assert "BSD-3-Clause" in U.SENSEIVER_PIN.licence
    with pytest.raises(U.UpstreamUnpinned):
        U.expected_digests(U.CNO_PIN, None)                    # digests are recorded from the campaign clone on the cluster


# ---------------------------------------------------------------------------------------------------------------- external
def test_run_ids_recipes_and_the_senseiver_alias():
    info = X.parse_run("V4C__poisson__ell009__cno_classic__U256__s1101")
    assert (info["cohort"], info["pde"], info["method"], info["protocol"], info["seed"]) == ("V4C", "poisson", "cno_classic", "U256", 1101)
    with pytest.warns(B.AliasNotice, match="senseiver_v2"):
        s = X.parse_run("V4C__darcy__ell0025__senseiver__MXR3_K256__s1102")
    assert s["method"] == "senseiver_v2" and s["token"] == "senseiver" and s["protocol"] == "MXR3_K256"
    with pytest.raises(ValueError):
        X.parse_run("not_a_run")
    rec = X.recipe_for("V4C__poisson__ell009__cno_classic__U256__s1101")
    assert rec["v4_norm"] == "train_scalar" and X.wrapper_of(rec) == "normwrap" and rec["adapter"] == "rev8k"
    assert X.wrapper_of(X.recipe_for("P5__darcy__ell009__cno_classic__C256__s1101")) is None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", B.AliasNotice)
        srec = X.recipe_for("V4C__poisson__ell009__senseiver__U256__s1101")
    assert srec["method"] == "senseiver_v2" and srec["v4_norm"] == "train_scalar" and X.wrapper_of(srec) is None
    with pytest.raises(LookupError):
        X.recipe_for("V4C__poisson__ell009__cno_classic__L256__s1101")    # not a frozen protocol of the group


def test_ring_geometry_and_the_comparison_verdicts():
    g = X.ring_geometry(8, "poisson")
    assert g.sum() == 28 and g[1:-1, 1:-1].sum() == 0 and X.ring_geometry(8, "navier_stokes").sum() == 0
    s = {f"r{k}": 0.1 + 0.01 * k for k in range(10)}
    same = X.compare(dict(s), s)
    assert same["bitwise"] and same["T2"] and same["T2_OCT"] and same["max_abs_diff"] == 0.0
    near = X.compare({k: v * (1 + 5e-5) for k, v in s.items()}, s)
    assert near["T2_OCT"] and not near["T2"]
    far = X.compare({k: v * 1.01 for k, v in s.items()}, s)
    assert not far["T2_OCT"]
    miss = X.compare({k: v for k, v in list(s.items())[:-1]}, s)
    assert miss["missing"] == 1 and not miss["T2_OCT"]


def test_cno_toolchain_gate_decisions(monkeypatch, tmp_path):
    from pdeobs.bench.adapters import cno
    good = {"torch": "2.7.1", "torch_cuda": "12.8", "cuda_available": True, "nvcc": "/x/nvcc",
            "nvcc_version": ["Cuda compilation tools, release 12.8, V12.8.93", "Build cuda_12.8"], "ninja": "/x/ninja",
            "torch_extensions_dir": "/tmp/pdeobs_ext"}
    cno.require_toolchain(good)
    for change, word in (({"cuda_available": False}, "CUDA only"), ({"nvcc": None}, "nvcc not found"),
                         ({"torch_cuda": "13.0"}, "major version"), ({"ninja": None}, "ninja"),
                         ({"torch_extensions_dir": "/lustre/cluster/scratch/u/ext"}, "shared filesystem"),
                         ({"torch_extensions_dir": None}, "not set")):
        with pytest.raises(cno.ToolchainError, match=word):
            cno.require_toolchain(dict(good, **change))
    assert cno.node_local("/tmp/x") and not cno.node_local("/lustre/x") and not cno.node_local("/a/scratch/b")
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.delenv("CUDA_HOME", raising=False)
    applied = cno.apply_toolchain({"path_prepend": ["/opt/cuda/bin"], "env": {"CUDA_HOME": "/opt/cuda", "LD_LIBRARY_PATH": ["/opt/cuda/lib64"]}})
    assert os.environ["PATH"].startswith("/opt/cuda/bin") and os.environ["CUDA_HOME"] == "/opt/cuda" and applied["env_keys"] == ["CUDA_HOME", "LD_LIBRARY_PATH"]
    assert cno.PAPER_DARCY["channel_multiplier"] == 48 and cno.PAPER_DARCY["activation"] == "cno_lrelu"


# ---------------------------------------------------------------------------------------------------------------- adapters with FAKE upstream modules
FAKE_CNO = '''
import torch
from torch import nn
class CNO(nn.Module):                      # test double with the upstream constructor signature (not the upstream code)
    def __init__(self, in_dim, in_size, **kw):
        super().__init__()
        self.kw = kw
        self.conv = nn.Conv2d(in_dim, 1, 3, padding=1)
    def forward(self, x):
        assert x.dtype == torch.float32
        return self.conv(x)
'''
FAKE_MODEL = '''
import torch
from torch import nn
class Encoder(nn.Module):                  # test doubles with the upstream signatures (not the upstream code)
    def __init__(self, input_ch, preproc_ch, num_latents, num_latent_channels, **kw):
        super().__init__()
        self.lin = nn.Linear(input_ch, num_latent_channels)
    def forward(self, tokens):
        return self.lin(tokens).mean(1, keepdim=True)
class Decoder(nn.Module):
    def __init__(self, ff_channels, preproc_ch, num_latent_channels, latent_size, num_output_channels, **kw):
        super().__init__()
        self.q = nn.Linear(ff_channels, num_latent_channels)
        self.out = nn.Linear(num_latent_channels, num_output_channels)
    def forward(self, latents, queries):
        return self.out(torch.tanh(self.q(queries) + latents))
'''
FAKE_POS = '''
import torch
def PositionalEncoder(image_shape, num_frequency_bands):
    h, w = image_shape[0], image_shape[1]
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    f = torch.linspace(1.0, 2.0, num_frequency_bands)
    pos = torch.stack([ys.reshape(-1), xs.reshape(-1)], -1)[..., None] * f
    return torch.cat([torch.sin(pos).reshape(h * w, -1), torch.cos(pos).reshape(h * w, -1)], -1)
'''


def _fake_inputs(n=5, h=16, k=12, seed=0):
    rng = np.random.default_rng(seed)
    field = rng.standard_normal((n, h, h, 1)).astype(np.float32)
    avail = np.zeros((n, h, h), dtype=bool)
    for i in range(n):
        idx = rng.choice((h - 2) * (h - 2), size=k, replace=False)
        avail[i, 1 + idx // (h - 2), 1 + idx % (h - 2)] = True
    ids = [f"rev8k-v2/poisson/low/{3300 + i:05d}/ell009" for i in range(n)]
    return B.FieldInputs(values=np.where(avail[..., None], field, np.nan), available=avail, ids=ids, pde="poisson"), field, ids


def test_cno_adapter_wiring_normwrap_and_checkpoint_round_trip(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from pdeobs.bench.adapters import cno
    up = tmp_path / "ConvolutionalNeuralOperator" / "CNO2d_classic"
    up.mkdir(parents=True)
    (up / "CNOModule.py").write_text(FAKE_CNO, encoding="utf-8")
    monkeypatch.setattr(sys, "path", list(sys.path))
    if "CNOModule" in sys.modules:
        pytest.skip("a CNOModule is already imported in this process")
    try:
        _cno_wiring(torch, cno, monkeypatch, tmp_path)
    finally:
        sys.modules.pop("CNOModule", None)                     # never leave the test double importable


def _cno_wiring(torch, cno, monkeypatch, tmp_path):
    monkeypatch.setattr(cno, "verify_checkout", lambda checkout, pin, lock=None: {"checkout": str(tmp_path / "ConvolutionalNeuralOperator"), "status": "test double"})
    monkeypatch.setattr(cno, "require_toolchain", lambda rep, need_cuda=True: None)
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "ext"))
    torch.manual_seed(0)
    model, info = cno.build("unused", grid=16, normwrap=True, need_cuda=False)
    assert info["normwrap"] and type(model).__name__ == "NormWrap"
    sd = model.state_dict()
    sd["v4_mu"] = torch.tensor(0.25)
    sd["v4_sigma"] = torch.tensor(2.0)
    # a full training state as the campaign saved it (RNG states, references): weights_only=True refuses it
    torch.save({"model_state": sd, "rng": np.random.get_state(), "callable": len}, tmp_path / "ck.pt")
    rec = {"method": "cno_classic", "pde": "poisson", "v4_norm": "train_scalar", "grid": 16}
    with pytest.raises(B.Unavailable, match="CUDA only"):
        cno.load(tmp_path / "ck.pt", checkout="unused", recipe=rec, device="cpu")
    with pytest.raises(ValueError, match="not loadable with weights_only"):
        cno.load(tmp_path / "ck.pt", checkout="unused", recipe=rec, device="cpu", allow_reference_activation=True)
    pred = cno.load(tmp_path / "ck.pt", checkout="unused", recipe=rec, device="cpu", allow_reference_activation=True, trust_checkpoint=True, batch=2)
    labels = " | ".join(pred.card["labels"])
    assert "not the campaign arithmetic" in labels and "new, not evaluated" in labels
    assert pred.card["checkpoint_sha256"] == X.sha256_file(tmp_path / "ck.pt") and pred.card["normwrap"]
    inp, field, ids = _fake_inputs(h=16)
    out = B.predict(pred, inp)
    assert out.provenance["reference_used"] is False and out.values.shape == (5, 16, 16, 1)
    ref_model, _ = cno.build("unused", grid=16, normwrap=True, need_cuda=False)
    ref_model.load_state_dict(sd)
    ref_model.eval()
    obs, m, geo = X.to_bchw(inp.zero_filled(), inp.available, X.ring_geometry(16, "poisson"), torch.device("cpu"))
    with torch.no_grad():
        want = ref_model(obs, mask=m, geometry=geo).numpy().transpose(0, 2, 3, 1)
    assert np.allclose(out.values, want, rtol=0, atol=1e-6)    # batch 2 vs 5: CPU kernels may round differently
    z = (obs - 0.25) / 2.0 * m                                 # NormWrap arithmetic (supp/v4norm.py:89-99)
    with torch.no_grad():
        inner = ref_model.base(z, mask=m, geometry=geo)
    assert np.allclose(want, (0.25 + 2.0 * inner).numpy().transpose(0, 2, 3, 1), rtol=0, atol=1e-6)


def test_senseiver_adapter_wiring_tokens_and_standardisation(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from pdeobs.bench.adapters import senseiver as S
    up = tmp_path / "Senseiver"
    up.mkdir()
    (up / "model.py").write_text(FAKE_MODEL, encoding="utf-8")
    (up / "positional.py").write_text(FAKE_POS, encoding="utf-8")
    monkeypatch.setattr(S, "verify_checkout", lambda checkout, pin, lock=None: {"checkout": str(up), "status": "test double"})
    monkeypatch.setattr(S, "require_einops", lambda extra_site=None: {"einops": "not needed by the test double"})
    torch.manual_seed(1)
    model, info = S.build("unused", grid=16)
    sd = model.state_dict()
    assert "pos" not in sd and "value_mean" in sd                  # pos is a non-persistent buffer; the v2 buffers persist
    sd["value_mean"] = torch.tensor(0.5)
    sd["value_std"] = torch.tensor(3.0)
    torch.save({"model_state": sd}, tmp_path / "s.pt")
    rec = {"method": "senseiver_v2", "pde": "poisson", "v4_norm": "train_scalar", "grid": 16}
    pred = S.load(tmp_path / "s.pt", checkout="unused", recipe=rec, device="cpu", trust_checkpoint=True)
    inp, field, ids = _fake_inputs(h=16)
    out = B.predict(pred, inp)
    assert out.values.shape == (5, 16, 16, 1) and pred.card["standardisation"]["value_std"] == 3.0
    obs, m, geo = X.to_bchw(inp.zero_filled(), inp.available, X.ring_geometry(16, "poisson"), torch.device("cpu"))
    m_model, _ = S.build("unused", grid=16)
    m_model.load_state_dict(sd)
    m_model.eval()
    with torch.no_grad():
        y1 = m_model(obs, mask=m, geometry=geo)
        y2 = m_model(obs + 1e3 * (1 - m) * torch.randn_like(obs), mask=m, geometry=geo)   # rev8k/adapter_tests.py:45-50
        tok = m_model.sensor_tokens(obs, m, geo)
        perm = torch.randperm(tok.shape[1])
        a = m_model.decoder(m_model.encoder(tok), m_model.pos[None].expand(tok.shape[0], -1, -1))
        b = m_model.decoder(m_model.encoder(tok[:, perm]), m_model.pos[None].expand(tok.shape[0], -1, -1))
    assert torch.equal(y1, y2)                                  # hidden values never reach a set model
    assert np.allclose(out.values, y1.numpy().transpose(0, 2, 3, 1), rtol=0, atol=1e-6)
    assert tok.shape[1] == 12 and float((a - b).abs().max()) < 1e-5     # a token set: permutation-invariant
    with pytest.raises(ValueError, match="is not senseiver_v2"):
        S.load(tmp_path / "s.pt", checkout="unused", recipe=dict(rec, method="cno_classic"), device="cpu")


# ---------------------------------------------------------------------------------------------------------------- gated: real checkouts and checkpoints
def _env_runs():
    p = os.environ.get("PDEOBS_ADAPTER_RUNS")
    v2 = os.environ.get("PDEOBS_BENCH_V2_ROOT")
    if not p or not os.path.isfile(p) or not v2 or not os.path.isdir(v2):
        return []
    return json.loads(open(p, encoding="utf-8").read())


@pytest.mark.parametrize("key,checkout_var,lock_var", [("cno_classic", "PDEOBS_CNO_CHECKOUT", "PDEOBS_CNO_LOCK"),
                                                       ("senseiver", "PDEOBS_SENSEIVER_CHECKOUT", "PDEOBS_SENSEIVER_LOCK")])
def test_real_checkout_verifies_against_its_lock(key, checkout_var, lock_var):
    co, lk = os.environ.get(checkout_var), os.environ.get(lock_var)
    if not co or not lk:
        pytest.skip(f"{checkout_var} / {lock_var} not set")
    att = U.verify_checkout(co, key, lock=lk)
    assert att["status"] == "attested" and att["commit"] == U.PINS[key].commit


@pytest.mark.parametrize("idx", range(6))
def test_forward_check_against_stored_v2eval7(idx, tmp_path):
    runs = _env_runs()
    if idx >= len(runs):
        pytest.skip("PDEOBS_ADAPTER_RUNS / PDEOBS_BENCH_V2_ROOT not set (or fewer runs listed)")
    r = runs[idx]
    device = os.environ.get("PDEOBS_ADAPTER_DEVICE", "cuda")
    site = os.environ.get("PDEOBS_ADAPTER_EXTRA_SITE")
    if r["method"] == "cno_classic":
        from pdeobs.bench.adapters import cno as M
        if not os.environ.get("PDEOBS_CNO_CHECKOUT"):
            pytest.skip("PDEOBS_CNO_CHECKOUT not set")
        pred = M.load(r["checkpoint"], checkout=os.environ["PDEOBS_CNO_CHECKOUT"], lock=os.environ.get("PDEOBS_CNO_LOCK"), run_id=r["run_id"],
                      device=device, toolchain=os.environ.get("PDEOBS_CNO_TOOLCHAIN"), trust_checkpoint=True,
                      expected_sha256=r.get("sha256"), extra_site=site)
    else:
        from pdeobs.bench.adapters import senseiver as M
        if not os.environ.get("PDEOBS_SENSEIVER_CHECKOUT"):
            pytest.skip("PDEOBS_SENSEIVER_CHECKOUT not set")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", B.AliasNotice)
            pred = M.load(r["checkpoint"], checkout=os.environ["PDEOBS_SENSEIVER_CHECKOUT"], lock=os.environ.get("PDEOBS_SENSEIVER_LOCK"),
                          run_id=r["run_id"], device=device, trust_checkpoint=True, expected_sha256=r.get("sha256"), extra_site=site)
    mr = os.environ.get("PDEOBS_ADAPTER_MAX_RECORDS")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", B.AliasNotice)
        rep = X.forward_check(pred, r["run_id"], data_root=os.environ["PDEOBS_BENCH_V2_ROOT"], run_root=os.environ.get("PDEOBS_BENCH_OCT_RUNS"),
                              per_record=os.environ.get("PDEOBS_BENCH_OCT_PER_RECORD"), max_records=int(mr) if mr else None)
    (tmp_path / "forward_check.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    assert rep["summary"]["compared_views"] == rep["summary"]["views"] > 0, rep["views"]
    assert rep["summary"]["all_T2_OCT"], rep["summary"]
