"""Fail-closed adapter of CNO classic (component M05, ``method:cno_classic``; tier A).

The network is camlab-ethz/ConvolutionalNeuralOperator @6e765198 ``CNO2d_classic/CNOModule.py`` class ``CNO`` (MIT,
(c) 2024 CAMLab ETH Zurich). Its activation ``cno_lrelu`` is the NVIDIA StyleGAN3 ``filtered_lrelu`` CUDA plugin (NVIDIA
Source Code License: non-commercial research / evaluation use only). PDE-OBS never vendors or redistributes either: this
module imports them, unchanged, from the user's own clone, after :func:`pdeobs.bench.adapters.upstream.verify_checkout`
has attested the pinned commit, a clean tree and every pinned file digest.

Ported from the October campaign (own code; rev8k/cno_up.py, rev8k/adapters.py):
  PAPER_DARCY            cno_up.py:20-23   decision D-0016: the paper's best Darcy configuration (Table 12: N_layers 3,
                                           channel_multiplier 48, N_res 4, N_res_neck 4, kernel 3, cutoff s/2.0001, 6 taps,
                                           lrelu_upsampling 2, half_width_mult 0.8, batch norm except lift / projection)
  CNOClassicAdapter      cno_up.py:26-37   input channels (z, M, G) concatenated and cast to float32
  in_size                cno_up.py:70      in_size 128 for the October V2 runs; the ST5 root of the expansion changed it to
                                           the task grid (in_size 64 on RPB 64^2): ``grid=`` here, labelled when not 128
  toolchain              cno_up.py:40-58   the CUDA toolkit record (<root>/config/cno_toolchain.json: path_prepend, env,
                                           site_bin) applied to PATH / the environment before the JIT build
  TORCH_EXTENSIONS_DIR   cno_up.py:67      a node-local directory (the build of one job is shared by its processes)
  wrappers               supp/train.py:144-159 + revision/models.py NormWrap (identical arithmetic to supp/v4norm.py:80-99):
                         V4 recipes (v4_norm) wrap the adapter in the training-set scalar normaliser (buffers in the checkpoint)

Gates (each refusal names what is missing; nothing runs half-verified):
  * checkout attested (pinned commit, clean, digests equal to the recorded lock);
  * CUDA only: on a CPU tensor StyleGAN3's filtered_lrelu takes its reference implementation, a different arithmetic
    from the campaign's CUDA plugin (``allow_reference_activation=True`` runs it anyway, labelled ``not the campaign
    arithmetic``);
  * toolchain: nvcc present and of the CUDA major version torch was built with (torch's extension builder refuses a major
    mismatch), ninja present, TORCH_EXTENSIONS_DIR node-local (never on /lustre, /home or a shared scratch path);
  * after the first forward the filtered_lrelu CUDA plugin must be loaded (``_plugin`` set), else the run is refused;
  * strict state-dict loading; optional expected checkpoint SHA-256 and parameter count (the campaign receipt records
    5,279,993 parameters for cno_classic at in_size 128 with (z, M, G) input).
"""
from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..catalog import Unavailable
from . import external as X
from .upstream import CNO_PIN, verify_checkout

PAPER_DARCY = {"N_layers": 3, "channel_multiplier": 48, "N_res": 4, "N_res_neck": 4, "conv_kernel": 3, "cutoff_den": 2.0001,
               "filter_size": 6, "lrelu_upsampling": 2, "half_width_mult": 0.8, "radial": False, "batch_norm": True,
               "out_dim": 1, "out_size": 1, "expand_input": False, "latent_lift_proj_dim": 64, "add_inv": True,
               "activation": "cno_lrelu"}                                  # rev8k/cno_up.py:20-23
EXPECTED_PARAMETERS_128 = 5279993      # campaign run receipt (P5n__poisson__ell009__cno_classic__C256__s1102, parameter_count)
SHARED_FS_PREFIXES = ("/lustre", "/home", "/gpfs", "/nfs")
METHOD = "cno_classic"
LABELS = {"method": "cno_classic", "component": "M05", "method_status": "qualified", "permissions": ("P-STAT",),
          "licence": CNO_PIN.licence, "redistribution": CNO_PIN.redistribution}


class ToolchainError(Unavailable):
    """The CUDA build toolchain of the filtered_lrelu plugin is missing or inconsistent."""


def _adapter_class():
    """rev8k/cno_up.py:26-37: the upstream CNO on the concatenated (z, M, G) input, cast to float32."""
    import torch
    from torch import nn

    def _mask_channel(x, mask):                                             # rev8k/adapters.py:56-63
        if mask is None:
            return torch.ones((x.shape[0], 1, *x.shape[-2:]), dtype=x.dtype, device=x.device)
        if mask.ndim == 3:
            mask = mask[:, None]
        if mask.shape[1] != 1:
            mask = mask.amax(dim=1, keepdim=True)
        return mask.to(dtype=x.dtype, device=x.device)

    def _geometry(x, geometry, channels):                                   # rev8k/adapters.py:66-75
        if channels == 0:
            return None
        if geometry is None:
            raise ValueError("geometry is required when geometry_channels > 0")
        if geometry.ndim == 3:
            geometry = geometry[:, None]
        if geometry.shape[1] != channels or geometry.shape[-2:] != x.shape[-2:]:
            raise ValueError(f"geometry shape {tuple(geometry.shape)} does not match {channels} channels on {tuple(x.shape)}")
        return geometry.to(dtype=x.dtype, device=x.device)

    class _CNOClassicAdapter(nn.Module):
        def __init__(self, cno, geometry_channels: int):
            super().__init__()
            self.cno, self.geometry_channels = cno, int(geometry_channels)

        def forward(self, observations, mask=None, geometry=None):
            parts = [observations, _mask_channel(observations, mask)]
            g = _geometry(observations, geometry, self.geometry_channels)
            if g is not None:
                parts.append(g)
            return self.cno(torch.cat(parts, dim=1).float())

    _CNOClassicAdapter.__name__ = "CNOClassicAdapter"
    return _CNOClassicAdapter


# ---------------------------------------------------------------------------------------------------------------- toolchain
def node_local(path: str | Path) -> bool:
    p = str(Path(path).expanduser().resolve())
    home = os.path.expanduser("~")
    return not (p.startswith(SHARED_FS_PREFIXES) or "/scratch/" in p or (home not in ("", "/") and p.startswith(home)))


def extensions_dir(default_base: str | None = None) -> str:
    """TORCH_EXTENSIONS_DIR: the given value, else <SLURM_TMPDIR | TMPDIR | /tmp>/pdeobs_torch_extensions_<uid> (cno_up.py:67
    used <SUPP_LOCAL or /tmp>/torch_extensions). It must be node-local."""
    cur = os.environ.get("TORCH_EXTENSIONS_DIR")
    if cur:
        return cur
    base = default_base or os.environ.get("SLURM_TMPDIR") or os.environ.get("TMPDIR") or "/tmp"
    uid = os.getuid() if hasattr(os, "getuid") else 0
    return str(Path(base) / f"pdeobs_torch_extensions_{uid}")


def apply_toolchain(record: str | Path | Mapping[str, Any] | None) -> dict[str, Any]:
    """rev8k/cno_up.py:40-58: prepend the record's PATH entries (and its site bin with the ninja script), set its env
    variables (list values are prepended to the existing variable). Returns what was applied."""
    if record is None:
        return {"record": None}
    tool = dict(record) if isinstance(record, Mapping) else json.loads(Path(record).read_text(encoding="utf-8"))
    paths = list(tool.get("path_prepend", []))
    site_bin = tool.get("site_bin")
    if site_bin and Path(site_bin).exists():
        paths.append(str(site_bin))
    os.environ["PATH"] = os.pathsep.join(paths + [os.environ.get("PATH", "")])
    for key, value in tool.get("env", {}).items():
        if isinstance(value, list):
            os.environ[key] = os.pathsep.join(value + [os.environ.get(key, "")])
        else:
            os.environ[key] = str(value)
    return {"record": None if isinstance(record, Mapping) else str(record), "module": tool.get("module"), "path_prepend": paths,
            "env_keys": sorted(tool.get("env", {})), "nvcc_recorded": tool.get("nvcc"), "nvcc_version_recorded": tool.get("nvcc_version")}


def _cuda_major(text: str | None) -> int | None:
    import re
    m = re.search(r"release (\d+)\.(\d+)", text or "") or re.search(r"^(\d+)\.(\d+)", text or "")
    return int(m.group(1)) if m else None


def toolchain_report() -> dict[str, Any]:
    """Facts the gate decides on (no build is attempted here)."""
    rep: dict[str, Any] = {}
    try:
        import torch
        rep.update(torch=torch.__version__, torch_cuda=torch.version.cuda, cuda_available=bool(torch.cuda.is_available()))
        if torch.cuda.is_available():
            rep.update(device=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)))
    except ImportError as exc:
        rep["torch_error"] = str(exc)
    nvcc = shutil.which("nvcc") or (str(Path(os.environ["CUDA_HOME"]) / "bin" / "nvcc") if os.environ.get("CUDA_HOME") else None)
    rep["nvcc"] = nvcc if nvcc and Path(nvcc).exists() else None
    if rep["nvcc"]:
        try:
            rep["nvcc_version"] = subprocess.run([rep["nvcc"], "--version"], capture_output=True, text=True, timeout=60).stdout.strip().splitlines()[-2:]
        except (OSError, subprocess.SubprocessError) as exc:
            rep["nvcc_version_error"] = str(exc)
    ninja = shutil.which("ninja")
    if ninja is None:
        try:
            import ninja as _ninja  # noqa: F401
            ninja = "python package ninja"
        except ImportError:
            ninja = None
    rep["ninja"] = ninja
    rep["torch_extensions_dir"] = os.environ.get("TORCH_EXTENSIONS_DIR")
    rep["cuda_home"] = os.environ.get("CUDA_HOME")
    return rep


def require_toolchain(rep: Mapping[str, Any], *, need_cuda: bool = True) -> None:
    problems = []
    if "torch" not in rep:
        problems.append("torch is not importable")
    if need_cuda and not rep.get("cuda_available"):
        problems.append("no CUDA device: cno_classic runs on CUDA only (the CPU path of filtered_lrelu is a different arithmetic)")
    if not rep.get("nvcc"):
        problems.append("nvcc not found (apply the toolkit record: toolchain=<root>/config/cno_toolchain.json, or load the CUDA module)")
    else:
        nv = _cuda_major(" ".join(rep.get("nvcc_version") or []))
        tc = _cuda_major(rep.get("torch_cuda"))
        if nv is None or tc is None or nv != tc:
            problems.append(f"nvcc CUDA {rep.get('nvcc_version')} and torch CUDA {rep.get('torch_cuda')} differ in their major version: "
                            "torch's extension builder refuses the build (use the toolkit of the torch build)")
    if not rep.get("ninja"):
        problems.append("ninja not found (the JIT build needs it)")
    ext = rep.get("torch_extensions_dir")
    if not ext:
        problems.append("TORCH_EXTENSIONS_DIR is not set")
    elif not node_local(ext):
        problems.append(f"TORCH_EXTENSIONS_DIR={ext} is on a shared filesystem; use a node-local directory")
    if problems:
        raise ToolchainError("cno_classic toolchain gate: " + "; ".join(problems))


def plugin_loaded() -> bool | None:
    """True when the StyleGAN3 filtered_lrelu module of the checkout has built and loaded its CUDA plugin."""
    mods = [m for name, m in list(sys.modules.items()) if name.endswith("filtered_lrelu") and m is not None and hasattr(m, "_plugin")]
    if not mods:
        return None
    return any(getattr(m, "_plugin", None) is not None for m in mods)


# ---------------------------------------------------------------------------------------------------------------- build
def add_site(extra_site: str | Path | None) -> str | None:
    """Append a site directory (e.g. the campaign's ``<root>/env/site`` with requests / ninja / einops) to ``sys.path``;
    nothing is installed. Appended, so the interpreter's own packages keep precedence."""
    if extra_site is None:
        return None
    d = str(Path(extra_site).resolve())
    if not Path(d).is_dir():
        raise FileNotFoundError(f"extra site directory {d} does not exist")
    if d not in sys.path:
        sys.path.append(d)
    return d


def _import_cno(checkout: Path):
    classic = checkout / "CNO2d_classic"
    if not (classic / "CNOModule.py").is_file():
        raise FileNotFoundError(f"CNO2d_classic/CNOModule.py not found under {checkout}")
    loaded = sys.modules.get("CNOModule")
    if loaded is not None and Path(getattr(loaded, "__file__", "")).resolve() != (classic / "CNOModule.py").resolve():
        raise RuntimeError(f"another CNOModule is already imported from {loaded.__file__}; use a fresh process")
    if str(classic) not in sys.path:
        sys.path.insert(0, str(classic))             # cno_up.py:65-66: the module imports training/, torch_utils/, dnnlib/ top-level
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True                   # keep the attested checkout clean
    try:
        return importlib.import_module("CNOModule")
    finally:
        sys.dont_write_bytecode = prev


def build(checkout: str | Path, *, lock: str | Path | Mapping[str, Any] | None = None, grid: int = 128, geometry_channels: int = 1,
          normwrap: bool = False, toolchain: str | Path | Mapping[str, Any] | None = None, need_cuda: bool = True,
          extra_site: str | Path | None = None) -> tuple[Any, dict[str, Any]]:
    """An untrained cno_classic network (optionally inside NormWrap) from the attested checkout, and the attestation."""
    att = verify_checkout(checkout, CNO_PIN, lock=lock)
    applied = apply_toolchain(toolchain)
    site = add_site(extra_site)
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", extensions_dir())
    rep = toolchain_report()
    require_toolchain(rep, need_cuda=need_cuda)
    Path(os.environ["TORCH_EXTENSIONS_DIR"]).mkdir(parents=True, exist_ok=True)
    applied["extra_site"] = site
    mod = _import_cno(Path(att["checkout"]))
    cno = mod.CNO(in_dim=2 + int(geometry_channels), in_size=int(grid), **PAPER_DARCY)      # cno_up.py:70
    model = _adapter_class()(cno, geometry_channels)
    if normwrap:
        from ...revision.models import NormWrap
        model = NormWrap(model, filled=False)        # mu / sigma buffers come with the checkpoint
    return model, {"upstream": att, "toolchain": rep, "toolchain_applied": applied, "grid": int(grid), "geometry_channels": int(geometry_channels),
                   "normwrap": bool(normwrap), "in_size_label": None if int(grid) == 128 else "x5 ST5 adapter patch (in_size = grid): new on this grid"}


def load(checkpoint: str | Path, *, checkout: str | Path, lock: str | Path | Mapping[str, Any] | None = None, run_id: str | None = None,
         recipe: Mapping[str, Any] | None = None, device: str = "cuda", grid: int | None = None, toolchain: str | Path | Mapping[str, Any] | None = None,
         trust_checkpoint: bool = False, expected_sha256: str | None = None, expected_parameters: int | None = None, batch: int = X.EVAL_BATCH,
         allow_reference_activation: bool = False, cohort: str | None = None, repo_root: str | Path | None = None,
         extra_site: str | Path | None = None):
    """A target-free bench Predictor of a trained cno_classic checkpoint (``bench.predict(predictor, inputs)``).

    ``run_id`` (e.g. ``V4C__poisson__ell009__cno_classic__U256__s1101``) selects the frozen recipe (NormWrap for V4 recipes);
    ``recipe`` may be given instead. The checkpoint's grid defaults to the run's (128 for October V2). ``expected_parameters``
    turns the parameter count into a gate; otherwise it is compared with the campaign receipt value and recorded."""
    import torch
    from ..methods import Predictor
    rec = dict(recipe) if recipe is not None else (X.recipe_for(run_id, repo_root=repo_root) if run_id else None)
    if rec is None:
        raise ValueError("give run_id (frozen recipe) or recipe")
    if rec.get("method") != METHOD:
        raise ValueError(f"recipe method {rec.get('method')!r} is not {METHOD}")
    n = int(grid or rec.get("grid") or 128)
    dev = torch.device(device)
    if dev.type != "cuda" and not allow_reference_activation:
        raise Unavailable("cno_classic: CUDA only (the campaign ran the filtered_lrelu CUDA plugin; the CPU reference "
                          "implementation is a different arithmetic). allow_reference_activation=True runs it, labelled.")
    model, info = build(checkout, lock=lock, grid=n, geometry_channels=X.geometry_channels(rec), normwrap=X.wrapper_of(rec) == "normwrap",
                        toolchain=toolchain, need_cuda=dev.type == "cuda", extra_site=extra_site)
    state, digest = X.load_state(checkpoint, trust_checkpoint=trust_checkpoint, expected_sha256=expected_sha256)
    model.load_state_dict(state, strict=True)                  # the architecture gate: every key and shape must match
    count = X.parameter_count(model)
    if expected_parameters is not None and count != int(expected_parameters):
        raise ValueError(f"cno_classic: {count} parameters, expected {expected_parameters}")
    params = {"count": count, "campaign_receipt_value": EXPECTED_PARAMETERS_128 if n == 128 else None,
              "equal_to_receipt_value": (count == EXPECTED_PARAMETERS_128) if n == 128 else None}
    model.to(dev).eval()
    status: dict[str, Any] = {"plugin_loaded": None}

    def after_first():
        status["plugin_loaded"] = plugin_loaded()
        if dev.type == "cuda" and status["plugin_loaded"] is not True:
            raise Unavailable("cno_classic: the filtered_lrelu CUDA plugin did not load (the reference fallback is a different "
                              "arithmetic); check the toolchain gate output")

    geometry = X.ring_geometry(n, rec["pde"])
    fn = X.network_fn(model, device=dev, geometry=geometry, batch=batch, after_first=after_first)
    labels = dict(LABELS, cohort=cohort or (run_id.split("__", 1)[0] if run_id else None))
    card = {"component": "M05", "run_id": run_id, "recipe": rec, "checkpoint_sha256": digest, "parameters": params, "device": str(dev),
            "batch": int(batch), "arithmetic": "float32 network on the device; TF32 off; deterministic cuDNN (the October evaluation state)",
            "plugin": status, **info, "licence": LABELS["licence"], "redistribution": LABELS["redistribution"]}
    card["labels"] = ([] if dev.type == "cuda" else ["not the campaign arithmetic: filtered_lrelu reference implementation on CPU"]) + \
        ([] if n == 128 else ["new, not evaluated: in_size = grid (the x5 ST5 adapter patch)"])
    return Predictor(name=METHOD, fn=fn, fill="zero", method_status="qualified", permissions=("P-STAT",), cohort=labels["cohort"], card=card)


__all__ = ["EXPECTED_PARAMETERS_128", "LABELS", "METHOD", "PAPER_DARCY", "ToolchainError", "add_site", "apply_toolchain", "build",
           "extensions_dir", "load", "node_local", "plugin_loaded", "require_toolchain", "toolchain_report"]
