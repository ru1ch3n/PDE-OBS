"""Fail-closed adapter of Senseiver (component M06, ``method:senseiver_v2``; tier A, the default of the open PI decision on
vendoring: no upstream file is vendored or redistributed).

The networks are OrchardLANL/Senseiver @e443eb0c ``model.py`` (Encoder, Decoder) and ``positional.py`` (PositionalEncoder),
BSD-3-Clause (c) 2020 Triad National Security, LLC; ``model.py`` is derived from krasserm/perceiver-io (Apache-2.0). They
are loaded by file path, unchanged, from the user's own clone after
:func:`pdeobs.bench.adapters.upstream.verify_checkout` has attested the pinned commit, a clean tree and the file digests.

Ported from the October campaign (own code):
  _fairscale_stub        rev8k/adapters.py:112-125   ``model.py`` imports fairscale.nn.checkpoint_wrapper unconditionally;
                                                     it is only used with activation_checkpoint=True (never set), so an
                                                     identity stub keeps the upstream file unchanged
  CANDIDATE_CONFIG       rev8k/adapters.py:47-51     128 latents x 64 channels, 3 layers, 3 self-attention layers per block,
                                                     4 / 4 / 1 heads, 32 space bands, dropout 0
  SenseiverAdapter       rev8k/senseiver_up.py:25-78 network_light.Senseiver wiring: pos_ch = 2 K D, encoder input = value
                                                     (+ geometry) + positional encoding, decoder ff_channels = pos_ch,
                                                     latent_size 1; every grid cell decoded in one pass
  SenseiverV2Adapter     rev8k/senseiver_v2.py:23-36 decision D-0024: tokens carry z = (u - mu) / sigma, the prediction is
                                                     mu + sigma * net(z); mu, sigma are persistent buffers (in the checkpoint)
  image_size             senseiver_up.py:26          (128, 128) in October; the ST5 root set it to the task grid (64 on RPB):
                                                     ``grid=`` here, labelled "new, not evaluated" when not 128
The run-id token is ``senseiver`` while the method is ``senseiver_v2`` (the P2-2 alias); run ids are resolved through the
bench alias table, which announces the substitution. senseiver_v2 is never wrapped in the V4 NormWrap (supp/train.py:156).

Dependencies: ``einops`` (imported by ``model.py``). Nothing is installed: pass ``extra_site=`` (e.g. the campaign's
``<root>/env/site``, which holds einops 0.8.1) when the interpreter lacks it; the adapter refuses otherwise.
Senseiver is plain PyTorch, so it also runs on CPU; a CPU replay of a GPU-trained checkpoint is class T3 (design 3.8).
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any, Mapping

from ..catalog import Unavailable
from . import external as X
from .upstream import SENSEIVER_PIN, verify_checkout

CANDIDATE_CONFIG = {"num_latents": 128, "enc_num_latent_channels": 64, "dec_num_latent_channels": 64, "enc_preproc_ch": 64,
                    "dec_preproc_ch": 64, "num_layers": 3, "num_self_attention_layers_per_block": 3, "num_cross_attention_heads": 4,
                    "enc_num_self_attention_heads": 4, "dec_num_cross_attention_heads": 1, "space_bands": 32,
                    "dropout": 0.0}                                           # rev8k/adapters.py:47-51
VERSION_V2 = "senseiver_v2/1"                                                  # rev8k/senseiver_v2.py:20
METHOD = "senseiver_v2"
LABELS = {"method": "senseiver_v2", "component": "M06", "method_status": "qualified", "permissions": ("P-STAT",),
          "run_id_token": "senseiver", "licence": SENSEIVER_PIN.licence, "redistribution": SENSEIVER_PIN.redistribution}


def _fairscale_stub() -> str:
    """rev8k/adapters.py:112-125 (identity checkpoint_wrapper; returns what was used)."""
    if "fairscale" in sys.modules:
        return "fairscale already imported"
    try:
        import fairscale  # noqa: F401
        return "fairscale installed"
    except ImportError:
        pass
    fs, fsn = types.ModuleType("fairscale"), types.ModuleType("fairscale.nn")
    fsn.checkpoint_wrapper = lambda module, *a, **k: module
    fs.nn = fsn
    sys.modules["fairscale"], sys.modules["fairscale.nn"] = fs, fsn
    return "identity stub (activation_checkpoint is never set)"


def _load(path: Path, name: str):
    """rev8k/senseiver_up.py:18-22: load an upstream file by path (bytecode writing off: the attested checkout stays clean)."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = prev
    return module


def _classes():
    """The adapter classes (rev8k/senseiver_up.py:25-78, rev8k/senseiver_v2.py:23-36), built once torch is importable."""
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

    class SenseiverAdapter(nn.Module):
        def __init__(self, upstream, image_size=(128, 128), im_ch: int = 1, geometry_channels: int = 1, num_latents: int = 128,
                     enc_num_latent_channels: int = 64, dec_num_latent_channels: int = 64, enc_preproc_ch: int = 64,
                     dec_preproc_ch: int = 64, num_layers: int = 3, num_self_attention_layers_per_block: int = 3,
                     num_cross_attention_heads: int = 4, enc_num_self_attention_heads: int = 4,
                     dec_num_cross_attention_heads: int = 1, space_bands: int = 32, dropout: float = 0.0):
            super().__init__()
            if enc_num_latent_channels != dec_num_latent_channels:
                raise ValueError("upstream requires dec_num_latent_channels == enc_num_latent_channels")
            _fairscale_stub()
            upstream = Path(upstream)
            model_mod = _load(upstream / "model.py", "pdeobs_bench_senseiver_upstream_model")
            pos_mod = _load(upstream / "positional.py", "pdeobs_bench_senseiver_upstream_positional")
            # PositionalEncoder drops the last entry of image_shape as the channel axis -> pass (H, W, C)
            pos = pos_mod.PositionalEncoder((int(image_size[0]), int(image_size[1]), int(im_ch)), int(space_bands))
            self.register_buffer("pos", pos.float(), persistent=False)          # (H*W, 2*K*D), row-major cells
            pos_ch = int(pos.shape[1])
            self.image_size, self.im_ch, self.geometry_channels = tuple(image_size), int(im_ch), int(geometry_channels)
            self.encoder = model_mod.Encoder(input_ch=self.im_ch + self.geometry_channels + pos_ch, preproc_ch=enc_preproc_ch,
                                             num_latents=num_latents, num_latent_channels=enc_num_latent_channels,
                                             num_layers=num_layers, num_cross_attention_heads=num_cross_attention_heads,
                                             num_self_attention_heads=enc_num_self_attention_heads,
                                             num_self_attention_layers_per_block=num_self_attention_layers_per_block,
                                             dropout=dropout)
            self.decoder = model_mod.Decoder(ff_channels=pos_ch, preproc_ch=dec_preproc_ch, num_latent_channels=dec_num_latent_channels,
                                             latent_size=1, num_output_channels=self.im_ch,
                                             num_cross_attention_heads=dec_num_cross_attention_heads, dropout=dropout)
            self.upstream_files = {p: str(upstream / p) for p in ("model.py", "positional.py")}

        def sensor_tokens(self, observations, mask, geometry):
            """(B, K, C [+G] + P) tokens of the observed cells of each sample (K must be equal within the batch)."""
            b, c, h, w = observations.shape
            flat = (_mask_channel(observations, mask)[:, 0] > 0.5).reshape(b, -1)
            counts = flat.sum(1)
            if not bool(torch.all(counts == counts[0])) or int(counts[0]) == 0:
                raise ValueError("Senseiver adapter: every sample of a batch must have the same, non-zero number of sensors")
            idx = flat.nonzero()[:, 1].reshape(b, -1)                          # (B, K) row-major flat cell indices
            values = observations.reshape(b, c, -1).transpose(1, 2)           # (B, H*W, C)
            parts = [torch.gather(values, 1, idx[..., None].expand(-1, -1, c))]
            g = _geometry(observations, geometry, self.geometry_channels)
            if g is not None:
                gv = g.reshape(b, g.shape[1], -1).transpose(1, 2)
                parts.append(torch.gather(gv, 1, idx[..., None].expand(-1, -1, g.shape[1])))
            parts.append(self.pos[idx])                                        # (B, K, P)
            return torch.cat(parts, dim=-1)

        def forward(self, observations, mask=None, geometry=None):
            b, _, h, w = observations.shape
            if (h, w) != self.image_size:
                raise ValueError(f"grid {(h, w)} != {self.image_size}")
            latents = self.encoder(self.sensor_tokens(observations, mask, geometry))
            queries = self.pos[None].expand(b, -1, -1)                         # every cell, (B, H*W, P)
            out = self.decoder(latents, queries)                               # (B, H*W, C)
            return out.transpose(1, 2).reshape(b, self.im_ch, h, w)

    class SenseiverV2Adapter(SenseiverAdapter):
        def __init__(self, upstream, *, value_mean: float, value_std: float, **kwargs):
            super().__init__(upstream, **kwargs)
            if not value_std > 0:
                raise ValueError("value_std must be positive")
            self.register_buffer("value_mean", torch.tensor(float(value_mean), dtype=torch.float32))
            self.register_buffer("value_std", torch.tensor(float(value_std), dtype=torch.float32))

        def sensor_tokens(self, observations, mask, geometry):
            z = (observations - self.value_mean) / self.value_std      # only observed cells become tokens (parent class)
            return super().sensor_tokens(z, mask, geometry)

        def forward(self, observations, mask=None, geometry=None):
            return self.value_mean + self.value_std * super().forward(observations, mask, geometry)

    return SenseiverAdapter, SenseiverV2Adapter


def require_einops(extra_site: str | Path | None = None) -> dict[str, Any]:
    from .cno import add_site
    site = add_site(extra_site)
    if importlib.util.find_spec("einops") is None:
        raise Unavailable("senseiver: the upstream model.py imports einops, which this interpreter lacks; nothing is installed by "
                          "PDE-OBS: pass extra_site=<a directory holding einops> (the campaign's <root>/env/site has einops 0.8.1)")
    import einops
    return {"einops": getattr(einops, "__version__", None), "extra_site": site}


def build(checkout: str | Path, *, lock: str | Path | Mapping[str, Any] | None = None, version: str = "v2", grid: int = 128,
          geometry_channels: int = 1, extra_site: str | Path | None = None) -> tuple[Any, dict[str, Any]]:
    """An untrained Senseiver adapter (``version`` v2 = senseiver_v2, the October V4C method; v1 = the original H3 wiring)
    from the attested checkout. The v2 standardisation buffers are placeholders until a checkpoint is loaded."""
    att = verify_checkout(checkout, SENSEIVER_PIN, lock=lock)
    deps = require_einops(extra_site)
    deps["fairscale"] = _fairscale_stub()
    v1, v2 = _classes()
    kw = dict(CANDIDATE_CONFIG, image_size=(int(grid), int(grid)), geometry_channels=int(geometry_channels))
    if version == "v2":
        model = v2(att["checkout"], value_mean=0.0, value_std=1.0, **kw)
    elif version == "v1":
        model = v1(att["checkout"], **kw)
    else:
        raise ValueError("version is v1 or v2")
    return model, {"upstream": att, "dependencies": deps, "grid": int(grid), "geometry_channels": int(geometry_channels), "version": version,
                   "image_size_label": None if int(grid) == 128 else "x5 ST5 adapter patch (image_size = grid): new on this grid"}


def load(checkpoint: str | Path, *, checkout: str | Path, lock: str | Path | Mapping[str, Any] | None = None, run_id: str | None = None,
         recipe: Mapping[str, Any] | None = None, device: str = "cpu", grid: int | None = None, trust_checkpoint: bool = False,
         expected_sha256: str | None = None, batch: int = X.EVAL_BATCH, cohort: str | None = None, repo_root: str | Path | None = None,
         extra_site: str | Path | None = None):
    """A target-free bench Predictor of a trained senseiver_v2 checkpoint. ``run_id`` uses the run token ``senseiver``
    (e.g. ``V4C__poisson__ell009__senseiver__U256__s1101``); the alias to senseiver_v2 is announced."""
    import torch
    from ..methods import Predictor
    rec = dict(recipe) if recipe is not None else (X.recipe_for(run_id, repo_root=repo_root) if run_id else None)
    if rec is None:
        raise ValueError("give run_id (frozen recipe) or recipe")
    if rec.get("method") != METHOD:
        raise ValueError(f"recipe method {rec.get('method')!r} is not {METHOD} (senseiver v1 checkpoints: build(version='v1'))")
    if X.wrapper_of(rec) is not None:
        raise ValueError("senseiver_v2 is never wrapped in NormWrap (supp/train.py:156)")
    n = int(grid or rec.get("grid") or 128)
    model, info = build(checkout, lock=lock, version="v2", grid=n, geometry_channels=X.geometry_channels(rec), extra_site=extra_site)
    state, digest = X.load_state(checkpoint, trust_checkpoint=trust_checkpoint, expected_sha256=expected_sha256)
    model.load_state_dict(state, strict=True)                  # value_mean / value_std come with the checkpoint
    dev = torch.device(device)
    model.to(dev).eval()
    geometry = X.ring_geometry(n, rec["pde"])
    fn = X.network_fn(model, device=dev, geometry=geometry, batch=batch)
    card = {"component": "M06", "run_id": run_id, "recipe": rec, "checkpoint_sha256": digest, "parameters": X.parameter_count(model),
            "standardisation": {"value_mean": float(model.value_mean), "value_std": float(model.value_std), "version": VERSION_V2},
            "device": str(dev), "batch": int(batch), "arithmetic": "float32 network; TF32 off; deterministic cuDNN (the October evaluation state)",
            **info, "licence": LABELS["licence"], "redistribution": LABELS["redistribution"]}
    if dev.type == "cpu":
        card["replay_class"] = "T3 when the checkpoint was trained and scored on a GPU (cross-device)"
    card["labels"] = [] if n == 128 else ["new, not evaluated: image_size = grid (the x5 ST5 adapter patch)"]
    return Predictor(name=METHOD, fn=fn, fill="zero", method_status="qualified", permissions=("P-STAT",),
                     cohort=cohort or (run_id.split("__", 1)[0] if run_id else None), card=card)


__all__ = ["CANDIDATE_CONFIG", "LABELS", "METHOD", "VERSION_V2", "build", "load", "require_einops"]
