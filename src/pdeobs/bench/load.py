"""Loader of the October checkpoints: ``pdeobs.bench.load`` (components M03 October FNO and M04 Voronoi-CNN; API
``pdeobs-bench/1``, phase 3, part A).

    from pdeobs import bench as B
    p = B.load("method:fno_v2", "weights.pt", recipe="V4C__poisson__ell009__fno__U256__s1101",
               expected_sha256=SHA, device="cpu")                    # the module is callable: B.load(...) == B.load.load(...)
    p = B.load.load_run("<October root>/runs/<run id>", trust_checkpoint=True)   # completion record + identity task
    pred = B.load.predict(p, B.inputs(ds, B.observation("v2:C256")))  # target-free; checks grid, channels, PDE, task, fill
    rep = B.score(pred, B.targets(ds), scorer="rev8k_strict_v1")
    q = B.load.load_rev_real(last_pt, support, expected_sha256=SHA, trust_checkpoint=True)  # REV-REAL 2-channel (pdeobs.measurements)

What a loaded predictor does (nothing here trains, selects or reads a target):
  architecture  run identity -> frozen recipe (configs/paper/october/recipes.yaml through bench.policies.recipe_of, or the
                run's identity task) -> the experiment configuration -> pdeobs.revision.models.build_model: CompactFNO2d (zero
                fill + mask + geometry channels; width 32, 12 modes, 4 layers) or the Voronoi-CNN port (nearest-observation
                fill + mask + geometry), inside the rollout wrapper (AutoregressiveModel, frames 1-3) for NS, inside the V4
                NormWrap (training-set scalar normaliser) for v4_norm recipes. CNO classic / Senseiver are refused here: they
                run through their fail-closed adapters (bench.adapters.cno / senseiver).
  digest        the checkpoint file's SHA-256 must equal the expected value (given, from a models manifest, or from the
                run's completion record); a mismatch is refused. Without an expected value the load is refused unless
                ``allow_unverified=True``, which labels every prediction "unverified checkpoint".
  normaliser    the V4 guard (rev8k/evalsuite.py:132-135): a v4_norm checkpoint carries its frozen statistics as the
                NormWrap buffers v4_mu / v4_sigma; they must be present, finite, sigma > 0, not the construction defaults
                (0, 1), and equal (float32, bitwise) to every frozen record supplied (the root record
                config/v4_norm_stats/<dataset_id>.json that the campaign guard requires, the identity task's
                _v4_norm_stats, an explicit record). Statistics are never recomputed, never from the evaluated records.
  inputs        exactly what the October harness gave the network (pdeobs.training._to_tensor / _forward, as
                reproduce/october/replay_inference.py and rev8k/evalblock.py:44-59): float32 BCHW observations (zero filled,
                or nearest filled by bench.predict for Voronoi-CNN / fill_input nearest), the (m > 0) mask, the stored
                boundary-ring geometry (zeros on periodic data); rollouts as (B, 1, C, H, W) history with horizon 3;
                batches of 32 under TF32 off and deterministic cuDNN (bench.adapters.external.evaluation_arithmetic);
                float32 predictions to the host.
  fft           FNO checkpoints were trained and scored with cuFFT. ``fft="auto"`` uses the cuFFT-compatible inverse real
                FFT on a CPU (pdeobs.revision.fftcompat.cufft_c2r_on_cpu, as replay_inference.py --fft auto and
                pdeobs.measurements TorchFieldPredictor(fft="cufft_compat")) and the native transform on CUDA;
                ``"native"`` / ``"cufft_compat"`` force one. Voronoi-CNN has no FFT.
  refusals      wrong grid (no resampling), wrong channel count, a record of another PDE (rev8k/evalsuite.py:136-138; a
                construction shift of the same PDE is allowed: source-trained weights and normaliser), the wrong task or
                horizon, the wrong fill topology (Dirichlet slices use the Euclidean fill, periodic slices the torus).

Sources (sha256 of each file as read; line ranges; reused code is imported, never copied):
  public tree (base ba7517a):
    src/pdeobs/revision/models.py          a57a5f7580abfab7561aeeac88e336f62850a13e9d5be29462a84aac5a848ea7
        27-62 VoronoiCNN (the kfukami/Voronoi-CNN port), 75-95 NormWrap, 98-118 build_model                (imported)
    src/pdeobs/revision/data.py            77947d714c965757889b5e2d6a9ef5bbd179d15f5ab0982e29c05aa34db1285b
        47-67 experiment_config (architecture of a recipe), 181-187 input_setup (the fill rule)            (imported)
    src/pdeobs/revision/fill.py            247fa653f2bdbda0db9b103dfb34734a8e35f99a4374984bb3585535cf7cb53c
        24-62 nearest_index (through bench.inputs.FieldInputs.nearest_filled)                              (imported)
    src/pdeobs/revision/fftcompat.py       47df834bfc0fea2d42583698163ff99557d5f05107523095a8f5ca54ff8b1879
        32-63 irfft2_cufft, cufft_c2r_on_cpu                                                               (imported)
    reproduce/october/replay_inference.py  9af1d28b857f1dbc9f4c3f87470c9730e4ba6740298893b15c563e0afcf92a10
        62-71 recipe_of; 219-220 TF32 off; 228-233 build_model + payload["model_state"] + load_state_dict;
        250 the fft auto rule; 255-265 the forward loop (_forward, float32 predictions)
    configs/paper/october/recipes.yaml     304bc8268d66b7ac5c32d0eb2d6e28fc7b395e02a6d2cc60cfda78e430327340   (read)
    src/pdeobs/training.py                 48d421a1729852261b0992db5cbaab764926b862d77e61a8f6bfe249e9a3400d
        286-311 _to_tensor, 509-555 _forward                                                               (imported)
    src/pdeobs/measurements/predictors.py  9fd9a7c792b8468979b8b776f57f99b8646756d7df73ad2be92a0a3f7d35a71d
        138-264 TorchFieldPredictor, load_torch_predictor (the cuFFT-compatible CPU option)                (imported)
    src/pdeobs/measurements/realpdebench.py 5dbe97b3f740384f858c1543107c90b1efe8c56f1fc009426befa24e36ad08b5
        230-277 the REV-REAL 2-channel FNO / Voronoi-CNN, predictor_from_checkpoint                        (imported)
    src/pdeobs/bench/policies.py           b89393a0962a90d9df37fc3e85640dd500577688ffb8086b0a4c6b8f34239b38
        269-316 parse_run / recipe_of (run id grammar incl. N3GJ2 / N5MXR6 / E6 tokens), 324-330 cohort_of  (imported)
    src/pdeobs/bench/adapters/external.py  48e22f24dbcfbc2b8eff8234aa13be43e6bfd823df6dc23900beaff280395650
        95-114 ring_geometry / check_stored_geometry, 132-150 evaluation_arithmetic, 154-184 sha256_file /
        load_state / parameter_count                                                                       (imported)
  October campaign code (read only; supp/ and rev8k/ of the campaign code bundle):
    rev8k/evalsuite.py   b4398d35df1df54e32f088c554a771ec22a6f4e9fcb86873510d1fb6489550b3
        120-130 parent loading: completion.json status "completed", checkpoints/last.pt digest == checkpoint_sha256
        (PARENT_INVALID); 131 identity.json["task"]; 132-135 the V4 normaliser guard (V4NORM); 136-138 the evaluated
        slice belongs to the parent's PDE; 155-157 make_model + payload["model_state"]                       (ported)
    supp/train.py        208cb43198e4c7905464e41d8426c3330d111cd63934ab575b63c7346261d744
        36-41 the same parent rule; 132-141 input_setup; 144-159 make_model (rev8k adapter, then NormWrap unless
        senseiver_v2); 359 receipt.json architecture / parameter_count; 428-442 identity.json; 495-498 completion.json (ported)
    supp/v4norm.py       e4bd84813daf7828f951beb0c931c5eddc0db94d5eed429d3205eb959609ec36
        29-30 stats_path; 80-99 NormWrap (identical arithmetic to revision.models.NormWrap); 102-106 wrap (the filled
        rule, task["_v4_norm_stats"])                                                                      (ported: the guard)
    supp/data.py         5d78a37ac7407c43fda592996d051bcaa03565c0ee2521f9d3e556c647a0f208
        47-70 experiment_config (same recipe key rule as revision.data.experiment_config); 339-343 v2_view
    rev8k/adapters.py    024fa0263e910f0de473bf628aef76b79742a514be264dfbcbbc202b897d8752
        7-9 licence of the Voronoi-CNN source; 22-35 its adaptations; 56-101 _mask_channel / _geometry / VoronoiCNN (the
        H3 port: same layers, init and arithmetic as revision.models.VoronoiCNN); 128-140 build_model (rollout ->
        AutoregressiveModel)
    rev8k/evalblock.py   8442612d8adada985520dc7cb434465a561f1735612c9f2118e03ae713217983
        44-59 predict_arrays (batch 32, _forward, float32 predictions)
  follow-up code (read only):
    reb/real_study.py    7de03fd4fe7a0c9d6a058c43b8b65dc23068d44328ea12649527b7fec703758c
        355 the REV-REAL checkpoint payload (model, norm, method); 359-360 its completion record (no checkpoint digest)

Licences: the loader is PDE-OBS own code (MIT). Voronoi-CNN is a port of kfukami/Voronoi-CNN @99f043dc (Apache-2.0
LICENSE); the upstream README asks for academic research use only (no commercial use without the authors' permission),
and that condition is repeated on every Voronoi-CNN predictor card. Weights trained on CC BY-NC data (REV-REAL) need a
licence decision before any redistribution.
"""
from __future__ import annotations

import contextlib
import json
import math
import sys
import types
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .catalog import Unavailable
from .inputs import BenchContractError, FieldInputs

LOAD_SCHEMA = "pdeobs-bench-load/1"
EVAL_BATCH = 32                                 # rev8k/evalblock.py:44 predict_arrays(batch=32)
ROLLOUT_HORIZON = 3                             # V2 t4 view: frame 0 -> frames 1-3 (block contract target_frames [1, 2, 3])
FFT_MODES = ("auto", "native", "cufft_compat")
STATIC = ("poisson", "darcy", "helmholtz")
NATIVE_GRID = {"rpb": 64}                       # every other V2 slice: 128 (N8 runs carry their grid in the recipe)
METHODS = {"fno": ("method:fno_v2", "M03"), "voronoi_cnn": ("method:voronoi_cnn", "M04")}
ADAPTER_METHODS = {"cno_classic": "pdeobs.bench.adapters.cno.load", "senseiver_v2": "pdeobs.bench.adapters.senseiver.load",
                   "senseiver": "pdeobs.bench.adapters.senseiver.load"}
OWN_LICENCE = "PDE-OBS own code, MIT (LICENSE)"
VORONOI_LICENCE = ("port of kfukami/Voronoi-CNN @99f043dc (Fukami et al., Nature Machine Intelligence 2021): upstream Apache-2.0 "
                   "LICENSE; the upstream README asks for academic research use only (no commercial use without the authors' "
                   "permission) - condition repeated here; the PyTorch port is PDE-OBS own code (MIT)")
SOURCES = {
    "src/pdeobs/revision/models.py": {"sha256": "a57a5f7580abfab7561aeeac88e336f62850a13e9d5be29462a84aac5a848ea7", "lines": "27-62, 75-95, 98-118"},
    "src/pdeobs/revision/data.py": {"sha256": "77947d714c965757889b5e2d6a9ef5bbd179d15f5ab0982e29c05aa34db1285b", "lines": "47-67, 181-187"},
    "src/pdeobs/revision/fill.py": {"sha256": "247fa653f2bdbda0db9b103dfb34734a8e35f99a4374984bb3585535cf7cb53c", "lines": "24-62"},
    "src/pdeobs/revision/fftcompat.py": {"sha256": "47df834bfc0fea2d42583698163ff99557d5f05107523095a8f5ca54ff8b1879", "lines": "32-63"},
    "reproduce/october/replay_inference.py": {"sha256": "9af1d28b857f1dbc9f4c3f87470c9730e4ba6740298893b15c563e0afcf92a10",
                                              "lines": "62-71, 219-220, 228-233, 250, 255-265"},
    "configs/paper/october/recipes.yaml": {"sha256": "304bc8268d66b7ac5c32d0eb2d6e28fc7b395e02a6d2cc60cfda78e430327340", "lines": "all"},
    "src/pdeobs/training.py": {"sha256": "48d421a1729852261b0992db5cbaab764926b862d77e61a8f6bfe249e9a3400d", "lines": "286-311, 509-555"},
    "src/pdeobs/measurements/predictors.py": {"sha256": "9fd9a7c792b8468979b8b776f57f99b8646756d7df73ad2be92a0a3f7d35a71d", "lines": "138-264"},
    "src/pdeobs/measurements/realpdebench.py": {"sha256": "5dbe97b3f740384f858c1543107c90b1efe8c56f1fc009426befa24e36ad08b5", "lines": "230-277"},
    "src/pdeobs/bench/policies.py": {"sha256": "b89393a0962a90d9df37fc3e85640dd500577688ffb8086b0a4c6b8f34239b38", "lines": "269-316, 324-330"},
    "src/pdeobs/bench/adapters/external.py": {"sha256": "48e22f24dbcfbc2b8eff8234aa13be43e6bfd823df6dc23900beaff280395650",
                                              "lines": "95-114, 132-150, 154-184"},
    "rev8k/evalsuite.py": {"sha256": "b4398d35df1df54e32f088c554a771ec22a6f4e9fcb86873510d1fb6489550b3", "lines": "120-138, 155-157"},
    "supp/train.py": {"sha256": "208cb43198e4c7905464e41d8426c3330d111cd63934ab575b63c7346261d744", "lines": "36-41, 132-159, 359, 428-442, 495-498"},
    "supp/v4norm.py": {"sha256": "e4bd84813daf7828f951beb0c931c5eddc0db94d5eed429d3205eb959609ec36", "lines": "29-30, 80-106"},
    "supp/data.py": {"sha256": "5d78a37ac7407c43fda592996d051bcaa03565c0ee2521f9d3e556c647a0f208", "lines": "47-70, 339-343"},
    "rev8k/adapters.py": {"sha256": "024fa0263e910f0de473bf628aef76b79742a514be264dfbcbbc202b897d8752", "lines": "7-9, 22-35, 56-101, 128-140"},
    "rev8k/evalblock.py": {"sha256": "8442612d8adada985520dc7cb434465a561f1735612c9f2118e03ae713217983", "lines": "44-59"},
    "reb/real_study.py": {"sha256": "7de03fd4fe7a0c9d6a058c43b8b65dc23068d44328ea12649527b7fec703758c", "lines": "355, 359-360"},
}


class LoadError(ValueError):
    """A checkpoint, recipe or run directory that bench.load refuses (the message says what is wrong or missing)."""


class DigestMismatch(LoadError):
    """The checkpoint file's SHA-256 differs from the expected value."""


class NormaliserGuardError(LoadError):
    """The V4 normaliser guard failed: missing, default or non-matching frozen statistics."""


class IncompatibleInputs(BenchContractError):
    """The inputs do not match what the loaded network was trained on (grid, channels, PDE, task, fill topology)."""


# ---------------------------------------------------------------------------------------------------------------- recipes
def method_of_key(key: str) -> str:
    """The run-id method token of a bench method key: ``method:fno_v2`` -> ``fno`` (M03), ``method:voronoi_cnn`` ->
    ``voronoi_cnn`` (M04). Adapter methods raise :class:`Unavailable` naming their adapter; other keys are refused."""
    from .catalog import REGISTRIES
    from .keys import BenchKeyError
    text = str(key).strip()
    for token, (full, _) in METHODS.items():
        if text.lower() in (full, full.split(":", 1)[1]):
            return token
    try:
        full = REGISTRIES["methods"].resolve(text)
    except BenchKeyError as exc:
        raise LoadError(f"{key!r}: not a bench method key ({exc})") from exc
    for token, (want, _) in METHODS.items():
        if full == want:
            return token
    label = full.split(":", 1)[1]
    if label in ADAPTER_METHODS:
        raise Unavailable(f"{full}: runs through its fail-closed adapter {ADAPTER_METHODS[label]} (pinned upstream checkout), not bench.load")
    comp = REGISTRIES["methods"].get(full).component
    raise LoadError(f"{full} ({comp}) is not an October network checkpoint method; bench.load serves method:fno_v2 (M03) and "
                    "method:voronoi_cnn (M04) (the September grid networks: pdeobs.api)")


def recipe_for(run_id: str | None = None, *, recipe: Mapping[str, Any] | str | None = None,
               recipes_path: str | Path | None = None) -> dict[str, Any]:
    """The frozen recipe of a run: ``recipe`` as a mapping (an explicit recipe or the run's identity task), or a run id
    (``recipe=`` or ``run_id=``) resolved through configs/paper/october/recipes.yaml (bench.policies.recipe_of: the run id
    grammar with the N3GJ2 / N5MXR6 protocols and the E6 ``nearest`` / N8 ``g<grid>`` tokens). Cohorts outside
    recipes.yaml (P6, P7, N8, V4P6, V4P7) need their identity task (:func:`load_run`)."""
    if recipe is not None and not isinstance(recipe, str):
        rec = dict(recipe)
        if run_id is not None and rec.get("id") not in (None, run_id):
            raise LoadError(f"the recipe is the one of {rec.get('id')!r}, not of {run_id!r}")
        if run_id is not None:
            rec.setdefault("id", run_id)
    else:
        rid = recipe if isinstance(recipe, str) else run_id
        if rid is None:
            raise LoadError("give the run id (recipe='<run id>' or run_id=) or a recipe mapping")
        if run_id is not None and isinstance(recipe, str) and recipe != run_id:
            raise LoadError(f"recipe {recipe!r} and run_id {run_id!r} name different runs")
        from .policies import recipe_of
        rec = recipe_of(str(rid), recipes_path)
    missing = [k for k in ("method", "pde", "dataset_id", "seed") if rec.get(k) in (None, "")]
    if missing:
        raise LoadError(f"recipe of {rec.get('id')!r} lacks {missing}")
    return rec


def _pde_of_dataset_id(dataset_id: str) -> str:
    parts = str(dataset_id).split("_")
    if len(parts) < 4 or parts[0] != "v2":
        raise LoadError(f"{dataset_id!r} is not a V2 / RPB dataset id v2_<key>_<ell>_ref128")
    return {"ns": "navier_stokes"}.get(parts[1], parts[1])


def _ell_of_dataset_id(dataset_id: str) -> str:
    return str(dataset_id).split("_")[2]


# ---------------------------------------------------------------------------------------------------------------- architecture
@dataclass(frozen=True)
class Architecture:
    """The network of a recipe and how it is fed (no weights)."""

    method: str
    method_key: str
    component: str
    run_id: str | None
    pde: str
    dataset_id: str
    grid: int
    task: str                       # recovery | forecast
    horizon: int                    # 0 (recovery) or 3 (frames 1-3)
    rollout: bool                   # AutoregressiveModel around the one-step network
    normwrap: bool                  # V4 training-set scalar normaliser
    normwrap_filled: bool           # NormWrap without re-masking (nearest-filled inputs)
    fill: str                       # zero | nearest (applied by bench.predict before the network)
    periodic: bool                  # torus distance for the nearest fill; zero geometry
    geometry_channels: int
    geometry: str                   # outer_wall_v1 (Dirichlet) | zeros (periodic)
    spectral: bool                  # FFT layers (FNO): the fft option applies
    cohort: str
    permissions: tuple[str, ...]
    network: Mapping[str, Any] = field(default_factory=dict)          # what is built (one-step network, wrappers)
    method_config: Mapping[str, Any] = field(default_factory=dict)    # the configuration's method entry (receipt.json "architecture")
    recipe: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["permissions"] = list(self.permissions)
        return json.loads(json.dumps(out, default=str))


def _config(rec: Mapping[str, Any], repo_root: str | Path | None) -> dict[str, Any]:
    """The experiment configuration of a recipe (revision.data.experiment_config = supp/data.py:47-70: the registry entry
    of ``recipe`` or ``method``, the seed / lr / batch overrides). Reads configs/ only, never data."""
    from ..revision.data import experiment_config
    from .data import repo_root_default
    rr = Path(repo_root) if repo_root is not None else repo_root_default()
    try:
        return experiment_config(rec, "<no data read>", rr)
    except (KeyError, ValueError) as exc:
        raise LoadError(f"no experiment configuration for the recipe of {rec.get('id')!r} (pde {rec.get('pde')!r}, registry entry "
                        f"{rec.get('recipe') or rec.get('method')!r}): {exc}") from exc


def architecture_core(method_config: Mapping[str, Any]) -> dict[str, Any]:
    """The architecture-defining part of a method configuration: wrapper and network names and the layer kwargs (the
    keys a strict state-dict load cannot see, such as the layer count of an empty layer, are in here too)."""
    mc = dict(method_config)
    base = dict(mc["base"]) if "base" in mc else mc
    kw = dict(base.get("kwargs") or {})
    keep = ("in_channels", "out_channels", "geometry_channels", "width", "modes", "layers")
    return {"wrapper": mc.get("name") if "base" in mc else None, "name": base.get("name"), "kwargs": {k: kw.get(k) for k in keep if k in kw}}


def architecture(recipe: Mapping[str, Any] | str, *, repo_root: str | Path | None = None,
                 recipes_path: str | Path | None = None) -> Architecture:
    """The network of a run (a run id or a recipe / identity task): the configuration of the frozen recipe through
    pdeobs.revision.data.experiment_config (no data is read; only configs/ of the repository), the fill rule of
    pdeobs.revision.data.input_setup, the NormWrap rule of pdeobs.revision.models.build_model."""
    from ..revision.data import input_setup
    from .policies import cohort_of
    rec = recipe_for(recipe=recipe, recipes_path=recipes_path)
    method = str(rec["method"])
    if method in ADAPTER_METHODS:
        raise Unavailable(f"{method}: runs through its fail-closed adapter {ADAPTER_METHODS[method]} (pinned upstream checkout), "
                          "not bench.load")
    if method not in METHODS:
        raise LoadError(f"method {method!r}: bench.load serves the October FNO (fno) and Voronoi-CNN (voronoi_cnn) runs")
    if rec.get("param_channel"):
        raise Unavailable("the V4-E parameter channel (viscosity slot, P-PARAM) is not part of bench.load: bench inputs carry the "
                          "observed field only (the V4-E runs stay results-only here)")
    if rec.get("extra_channel"):
        raise Unavailable("old-data H5 parameter channels are not part of bench.load (old-data H-blocks: bridge T02)")
    pde = str(rec["pde"])
    if _pde_of_dataset_id(rec["dataset_id"]) != pde:
        raise LoadError(f"dataset {rec['dataset_id']} does not belong to {pde}")
    cfg = _config(rec, repo_root)                                      # revision/data.py:47-67 (configs only)
    holder = types.SimpleNamespace(fill=None)
    input_setup(rec, holder)                                           # revision/data.py:181-187: euclid / torus or None
    rollout = cfg.get("task") == "rollout"
    base_cfg = cfg["method"]["base"] if "base" in cfg["method"] else cfg["method"]
    filled = (rec.get("input_representation") == "voronoi_mask_geometry" or rec.get("fill_input") == "nearest"
              or method == "voronoi_cnn")                              # revision/models.py:115-116 (= supp/v4norm.py:105)
    grid = int(rec.get("grid") or NATIVE_GRID.get(_ell_of_dataset_id(rec["dataset_id"]), 128))
    gch = int(base_cfg.get("kwargs", {}).get("geometry_channels", 1))
    token, (key, comp) = method, METHODS[method]
    perms = ("P-FCST",) if rollout else ("P-STAT",)
    if method == "fno":                                                # revision/models.py:113 (_method of the configuration)
        net = {"one_step": "CompactFNO2d", "kwargs": dict(base_cfg.get("kwargs", {}))}
    else:                                                              # revision/models.py:105-109 (= rev8k/adapters.py:132-140)
        net = {"one_step": "VoronoiCNN", "kwargs": {"geometry_channels": gch, "filters": 48, "hidden_layers": 7, "kernel": 7, "out_kernel": 3}}
    net["rollout_wrapper"] = "AutoregressiveModel" if rollout else None
    net["normaliser_wrapper"] = ("NormWrap(filled)" if filled else "NormWrap") if rec.get("v4_norm") else None
    return Architecture(method=token, method_key=key, component=comp, run_id=rec.get("id"), pde=pde, dataset_id=str(rec["dataset_id"]),
                        grid=grid, task="forecast" if rollout else "recovery", horizon=ROLLOUT_HORIZON if rollout else 0, rollout=rollout,
                        normwrap=bool(rec.get("v4_norm")), normwrap_filled=bool(rec.get("v4_norm")) and filled,
                        fill="nearest" if holder.fill else "zero", periodic=pde not in STATIC, geometry_channels=gch,
                        geometry="zeros" if pde not in STATIC else "outer_wall_v1", spectral=method == "fno",
                        cohort=cohort_of(rec), permissions=perms, network=net, method_config=json.loads(json.dumps(cfg["method"])),
                        recipe=json.loads(json.dumps(rec, default=str)))


def build(recipe: Mapping[str, Any] | str, *, repo_root: str | Path | None = None, recipes_path: str | Path | None = None):
    """The untrained network of a run (pdeobs.revision.models.build_model on the recipe's configuration). A V4 network is
    wrapped in NormWrap with the construction defaults (0, 1): the frozen statistics come with the checkpoint."""
    from ..revision.models import build_model
    rec = recipe_for(recipe=recipe, recipes_path=recipes_path)
    architecture(rec, repo_root=repo_root)                             # every refusal of the mapping, before torch work
    return build_model(rec, _config(rec, repo_root))


# ---------------------------------------------------------------------------------------------------------------- digests
def sha256_file(path: str | Path) -> str:
    from .adapters.external import sha256_file as _sha
    return _sha(path)


def verify_digest(path: str | Path, expected: str | None, *, source: str = "expected_sha256") -> str:
    """The file's SHA-256; :class:`DigestMismatch` when ``expected`` is given and differs (case-insensitive hex)."""
    actual = sha256_file(path)
    if expected is not None:
        want = str(expected).strip().lower()
        if len(want) != 64 or any(c not in "0123456789abcdef" for c in want):
            raise LoadError(f"{source}: {expected!r} is not a SHA-256 hex digest")
        if actual != want:
            raise DigestMismatch(f"{Path(path).name}: sha256 {actual} differs from {source} {want}")
    return actual


def models_manifest_digest(manifest: str | Path | Mapping[str, Any], run_id: str) -> str:
    """``weights_sha256`` of a run in a published models manifest (format pdeobs-october2026-models-manifest/1:
    models[] {cohort, run_id, weights_sha256, files}; the file is october2026/models/<cohort>/<run_id>/weights.pt)."""
    doc = dict(manifest) if isinstance(manifest, Mapping) else json.loads(Path(manifest).read_text(encoding="utf-8"))
    fmt = str(doc.get("format") or doc.get("schema") or "")
    if "models-manifest" not in fmt:
        raise LoadError(f"not an October models manifest (format {fmt!r})")
    rows = [m for m in doc.get("models") or [] if m.get("run_id") == run_id]
    if not rows:
        where = "listed under not_in_this_part (another part holds it)" if run_id in (doc.get("not_in_this_part") or []) else "absent"
        raise LoadError(f"{run_id}: not in this models manifest ({where})")
    if len(rows) > 1:
        raise LoadError(f"{run_id}: {len(rows)} rows in the models manifest")
    digest = rows[0].get("weights_sha256")
    if not digest:
        raise LoadError(f"{run_id}: the models manifest records no weights_sha256")
    return str(digest)


def completion_record(run_dir: str | Path) -> dict[str, Any]:
    """The completion record of a campaign run (supp/train.py:495-498), refused unless its status is ``completed`` and it
    carries the checkpoint digest (rev8k/evalsuite.py:122-124)."""
    run = Path(run_dir)
    p = run / "completion.json"
    if not p.is_file():
        raise LoadError(f"PARENT_INVALID: {run.name} has no completion record")
    comp = json.loads(p.read_text(encoding="utf-8"))
    if comp.get("status") != "completed":
        raise LoadError(f"PARENT_INVALID: {run.name} has not completed (status {comp.get('status')!r})")
    if comp.get("task") not in (None, run.name):
        raise LoadError(f"PARENT_INVALID: the completion record of {run.name} names the task {comp.get('task')!r}")
    if not comp.get("checkpoint_sha256"):
        raise LoadError(f"PARENT_INVALID: the completion record of {run.name} carries no checkpoint_sha256")
    return comp


# ---------------------------------------------------------------------------------------------------------------- V4 guard
def stats_path(root: str | Path, dataset_id: str) -> Path:
    """supp/v4norm.py:29-30: <root>/config/v4_norm_stats/<dataset_id>.json."""
    return Path(root) / "config" / "v4_norm_stats" / f"{dataset_id}.json"


def _scalar(v: Any) -> float:
    try:
        return float(v.item()) if hasattr(v, "item") else float(v)
    except (TypeError, ValueError) as exc:
        raise NormaliserGuardError(f"normaliser buffer {v!r} is not a scalar") from exc


def v4_normaliser_guard(arch: Architecture, state: Mapping[str, Any], *, record: Mapping[str, Any] | str | Path | None = None,
                        stats_root: str | Path | None = None, identity_stats: Mapping[str, Any] | None = None,
                        require_record: bool = False) -> dict[str, Any]:
    """The V4 normaliser guard (fail closed). For a v4_norm recipe: the checkpoint state must carry ``v4_mu`` /
    ``v4_sigma`` (finite, sigma > 0, not the construction defaults 0 / 1); with ``stats_root`` the campaign rule applies
    (rev8k/evalsuite.py:132-135: the frozen record <root>/config/v4_norm_stats/<dataset_id>.json of the TRAINING slice
    must exist; it is never recomputed); every record supplied (root record, the identity task's ``_v4_norm_stats``,
    ``record``) must equal the buffers in float32, bit for bit. Without v4_norm the state must carry no such buffer."""
    keys = [k for k in state if str(k).split(".")[-1] in ("v4_mu", "v4_sigma")]
    if not arch.normwrap:
        if keys:
            raise NormaliserGuardError(f"the recipe has no v4_norm, but the checkpoint carries normaliser buffers {sorted(keys)}")
        return {"applies": False, "rule": "no V4 normaliser (frozen V2 recipe or N6 normaliser-off control)"}
    for k in ("v4_mu", "v4_sigma"):
        if k not in state:
            raise NormaliserGuardError(f"V4NORM: the checkpoint carries no frozen normaliser buffer {k!r} (a v4_norm run stores "
                                       "v4_mu / v4_sigma in its state)")
    mu, sigma = _scalar(state["v4_mu"]), _scalar(state["v4_sigma"])
    if not (math.isfinite(mu) and math.isfinite(sigma)) or not sigma > 0:
        raise NormaliserGuardError(f"V4NORM: invalid frozen statistics mu={mu!r}, sigma={sigma!r}")
    if mu == 0.0 and sigma == 1.0:
        raise NormaliserGuardError("V4NORM: the normaliser buffers hold the construction defaults (0, 1), not frozen training statistics")
    sources: list[tuple[str, dict]] = []
    if stats_root is not None:
        p = stats_path(stats_root, arch.dataset_id)
        if not p.is_file():
            raise NormaliserGuardError(f"V4NORM: frozen statistics of {arch.dataset_id} missing in this root (never recomputed here)")
        sources.append((f"root record config/v4_norm_stats/{arch.dataset_id}.json", json.loads(p.read_text(encoding="utf-8"))))
    if identity_stats:
        sources.append(("identity task _v4_norm_stats", dict(identity_stats)))
    if record is not None:
        rec = dict(record) if isinstance(record, Mapping) else json.loads(Path(record).read_text(encoding="utf-8"))
        sources.append(("given record", rec))
    if require_record and not sources:
        raise NormaliserGuardError(f"V4NORM: no frozen statistics record of {arch.dataset_id} supplied (root record, identity task or "
                                   "record=)")
    checked = []
    f32 = np.float32
    for name, rec in sources:
        if rec.get("dataset_id") not in (None, arch.dataset_id):
            raise NormaliserGuardError(f"V4NORM: {name} belongs to {rec.get('dataset_id')}, the run trained on {arch.dataset_id} "
                                       "(the normaliser is the training slice's, also under a construction shift)")
        if "mu" not in rec or "sigma" not in rec:
            raise NormaliserGuardError(f"V4NORM: {name} has no mu / sigma")
        if f32(rec["mu"]) != f32(mu) or f32(rec["sigma"]) != f32(sigma):
            raise NormaliserGuardError(f"V4NORM: checkpoint buffers ({mu!r}, {sigma!r}) differ from {name} ({rec['mu']!r}, {rec['sigma']!r})")
        checked.append({"source": name, "mu": float(rec["mu"]), "sigma": float(rec["sigma"]), "records": rec.get("records"),
                        "version": rec.get("version")})
    return {"applies": True, "mu": mu, "sigma": sigma, "dataset_id": arch.dataset_id, "filled": arch.normwrap_filled,
            "checked_against": checked, "recomputed": False,
            "rule": "rev8k/evalsuite.py:132-135 (the frozen root record must exist when a root is given) + buffers equal every "
                    "supplied record in float32; never recomputed, never from the evaluated records"}


# ---------------------------------------------------------------------------------------------------------------- network fn
def resolve_fft(fft: str, device_type: str, spectral: bool) -> tuple[str, str]:
    """(mode applied, note). auto: cufft_compat on a CPU for FFT networks (replay_inference.py:250), native otherwise."""
    if fft not in FFT_MODES:
        raise ValueError(f"fft must be one of {FFT_MODES}")
    if not spectral:
        return "not_applicable", "no FFT layer (Voronoi-CNN)"
    if device_type != "cpu":
        return "native", "native cuFFT on the device" + ("" if fft != "cufft_compat" else " (cufft_compat applies to CPU tensors only)")
    if fft == "native":
        return "native", "the CPU library's inverse real FFT (drops Im X[0] / Im X[n/2]): not the campaign arithmetic"
    return "cufft_compat", "cuFFT-compatible inverse real FFT on the CPU (pdeobs.revision.fftcompat; large-batch cuFFT semantics)"


def _family(context_row: Mapping[str, Any]) -> str | None:
    if context_row.get("pde"):
        return str(context_row["pde"])
    if context_row.get("dataset_id"):
        try:
            return _pde_of_dataset_id(str(context_row["dataset_id"]))
        except LoadError:
            return None
    return None


def check_arrays(arch: Architecture | Mapping[str, Any], values: np.ndarray, available: np.ndarray, context: Sequence[Mapping[str, Any]]) -> None:
    """The refusals that need only what a predictor function receives: grid (no resampling), one state channel, the mask
    shape, and the PDE named by the per-record context (rev8k/evalsuite.py:136-138)."""
    a = arch.to_dict() if isinstance(arch, Architecture) else dict(arch)
    v = np.asarray(values)
    problems = []
    if v.ndim != 4:
        problems.append(f"inputs must be (N, H, W, C), got {v.shape}")
    else:
        if tuple(v.shape[1:3]) != (a["grid"], a["grid"]):
            problems.append(f"grid {tuple(v.shape[1:3])} differs from the run's {a['grid']}^2 (bench.load does not resample)")
        if v.shape[-1] != 1:
            problems.append(f"{v.shape[-1]} channels; the run takes one state channel (the REV-REAL 2-channel models: load_rev_real)")
        if np.asarray(available).shape != v.shape[:3]:
            problems.append(f"availability {np.asarray(available).shape} does not match the values {v.shape[:3]}")
    fams = {f for f in (_family(c) for c in context or []) if f}
    if fams and fams != {a["pde"]}:
        problems.append(f"records of {sorted(fams)}; the run belongs to {a['pde']} (the evaluated slice must belong to the parent's PDE)")
    if problems:
        raise IncompatibleInputs("; ".join(problems))


def network_fn(model, arch: Architecture, *, device, batch: int = EVAL_BATCH, fft_mode: str = "native"):
    """``fn(values, available, context)`` of a bench Predictor: the October network call on BCHW float32 batches."""
    import torch
    from ..training import _forward, _to_tensor
    from .adapters.external import evaluation_arithmetic, ring_geometry
    geometry = ring_geometry(arch.grid, arch.pde)                       # the stored geometry of the V2 / RPB records
    tconf = types.SimpleNamespace(task="rollout" if arch.rollout else "recovery", teacher_forcing_ratio=0.0)
    batch = int(batch)
    if batch < 1:
        raise ValueError("batch must be positive")

    def fn(values, available, context):
        check_arrays(arch, values, available, context)
        v_all = np.asarray(values, dtype=np.float32)
        a_all = np.asarray(available, dtype=bool)
        outs = []
        if fft_mode == "cufft_compat":
            from ..revision.fftcompat import cufft_c2r_on_cpu
            fft_ctx = cufft_c2r_on_cpu()
        else:
            fft_ctx = contextlib.nullcontext()
        with torch.no_grad(), evaluation_arithmetic(), fft_ctx:
            for s in range(0, len(v_all), batch):
                v = v_all[s:s + batch]
                m = a_all[s:s + batch].astype(np.float32)[..., None]
                g = np.ascontiguousarray(np.broadcast_to(geometry, (len(v),) + geometry.shape))
                if arch.rollout:                                        # dataset items: history (1, H, W, C), mask (1, H, W, 1)
                    obs = _to_tensor(np.ascontiguousarray(v[:, None]), device, "channels_last")
                    msk = _to_tensor(np.ascontiguousarray(m[:, None]), device, "channels_last", is_mask=True)
                else:
                    obs = _to_tensor(np.ascontiguousarray(v), device, "channels_last")
                    msk = _to_tensor(np.ascontiguousarray(m), device, "channels_last", is_mask=True)
                geo = _to_tensor(g, device, "channels_last")
                y = _forward(model, obs, msk, None, tconf, False, geo, None, horizon=arch.horizon if arch.rollout else None)
                outs.append(y.float().cpu().numpy())
        if outs:
            out = np.concatenate(outs)
        else:
            out = np.zeros((0, arch.horizon, 1, arch.grid, arch.grid) if arch.rollout else (0, 1, arch.grid, arch.grid), dtype=np.float32)
        return np.ascontiguousarray(np.moveaxis(out, -3, -1))           # (N, C, H, W) -> (N, H, W, C); (N, T, C, H, W) -> (N, T, H, W, C)
    return fn


# ---------------------------------------------------------------------------------------------------------------- load
def _labels(*, spectral: bool, verified: bool, fft_mode: str, device_type: str, seed: int | None) -> list[str]:
    out = []
    if not verified:
        out.append("unverified checkpoint: no expected SHA-256 was supplied")
    if spectral and device_type == "cpu":
        out.append("T3 cross kernel: a GPU-trained FNO on a CPU with the cuFFT-compatible inverse FFT" if fft_mode == "cufft_compat"
                   else "native CPU inverse FFT: not the campaign arithmetic (the October FNOs were trained and scored with cuFFT)")
    if seed in (1104, 1105):
        out.append("post-hoc seed: never enters a mean (cohort oct_posthoc)")
    return out


def load(key: str, checkpoint: str | Path, *, recipe: Mapping[str, Any] | str | None = None, run_id: str | None = None,
         expected_sha256: str | None = None, models_manifest: str | Path | Mapping[str, Any] | None = None,
         allow_unverified: bool = False, trust_checkpoint: bool = False, device: str = "cpu", fft: str = "auto",
         batch: int = EVAL_BATCH, v4_record: Mapping[str, Any] | str | Path | None = None, v4_stats_root: str | Path | None = None,
         v4_identity_stats: Mapping[str, Any] | None = None, require_v4_record: bool = False, expected_parameters: int | None = None,
         cohort: str | None = None, repo_root: str | Path | None = None, recipes_path: str | Path | None = None):
    """A target-free bench :class:`~pdeobs.bench.methods.Predictor` of an October FNO / Voronoi-CNN checkpoint.

    ``key`` is ``method:fno_v2`` or ``method:voronoi_cnn`` and must agree with the run's method. ``recipe`` is the run id
    (or a recipe / identity-task mapping; ``run_id`` may be given instead). The checkpoint is a plain state dict or a
    training payload with ``model_state`` (the public weights.pt or a campaign last.pt; the latter needs
    ``trust_checkpoint=True``, your own files only). Its SHA-256 must equal ``expected_sha256`` or the manifest's
    ``weights_sha256``; without either the load is refused unless ``allow_unverified=True``. ``fft``: auto | native |
    cufft_compat (module docstring)."""
    import torch
    from .adapters.external import load_state, parameter_count
    from .methods import Predictor
    token = method_of_key(key)
    rec = recipe_for(run_id, recipe=recipe, recipes_path=recipes_path)
    arch = architecture(rec, repo_root=repo_root)
    if arch.method != token:
        raise LoadError(f"key {key!r} names {METHODS[token][0]}, the run {rec.get('id')!r} is a {arch.method_key} run")
    if expected_sha256 is not None and models_manifest is not None:
        raise LoadError("give expected_sha256 or models_manifest, not both")
    want, source = expected_sha256, "expected_sha256"
    if models_manifest is not None:
        if not rec.get("id"):
            raise LoadError("models_manifest needs the run id")
        want, source = models_manifest_digest(models_manifest, str(rec["id"])), "models manifest weights_sha256"
    if want is None and not allow_unverified:
        raise LoadError("no expected checkpoint SHA-256 (expected_sha256=, models_manifest= or load_run's completion record); "
                        "allow_unverified=True loads it labelled 'unverified checkpoint'")
    digest = verify_digest(checkpoint, want, source=source)
    model = build(rec, repo_root=repo_root)
    try:
        state, _ = load_state(checkpoint, trust_checkpoint=trust_checkpoint, expected_sha256=digest)
    except ValueError as exc:                                         # weights-only refusal, no model state, changed file
        raise LoadError(str(exc)) from exc
    guard = v4_normaliser_guard(arch, state, record=v4_record, stats_root=v4_stats_root, identity_stats=v4_identity_stats,
                                require_record=require_v4_record)
    try:
        model.load_state_dict(state, strict=True)                      # the architecture gate: every key and shape must match
    except RuntimeError as exc:
        raise LoadError(f"the checkpoint does not fit the architecture of {rec.get('id')!r} (strict load): {str(exc)[:1500]}") from exc
    count = parameter_count(model)
    if expected_parameters is not None and count != int(expected_parameters):
        raise LoadError(f"{count} parameters, the run's receipt records {expected_parameters}")
    dev = torch.device(device)
    model.to(dev).eval()
    mode, note = resolve_fft(fft, dev.type, arch.spectral)
    fn = network_fn(model, arch, device=dev, batch=batch, fft_mode=mode)
    seed = int(rec["seed"]) if str(rec.get("seed", "")).lstrip("-").isdigit() else None
    card = {"schema": LOAD_SCHEMA, "component": arch.component, "method_key": arch.method_key, "run_id": rec.get("id"),
            "architecture": arch.to_dict(),
            "checkpoint": {"file": Path(checkpoint).name, "sha256": digest, "verified": want is not None, "verified_against": source if want else None},
            "normaliser": guard, "parameters": {"count": count, "expected": expected_parameters}, "device": str(dev), "batch": int(batch),
            "fft": {"requested": fft, "applied": mode, "note": note},
            "arithmetic": "float32 network; TF32 off; deterministic cuDNN; batches of %d; float32 predictions (rev8k/evalblock.py:44-59)" % int(batch),
            "labels": _labels(spectral=arch.spectral, verified=want is not None, fft_mode=mode, device_type=dev.type, seed=seed),
            "licence": VORONOI_LICENCE if arch.method == "voronoi_cnn" else OWN_LICENCE,
            "redistribution": "PDE-OBS code; weights as published with their own terms (nothing third-party is vendored)"}
    return Predictor(name=arch.method_key.split(":", 1)[1], fn=fn, fill=arch.fill, method_status="qualified", permissions=arch.permissions,
                     cohort=cohort or arch.cohort, card=card)


def load_run(run_dir: str | Path, *, stats_root: str | Path | bool | None = None, v4_record: Mapping[str, Any] | str | Path | None = None,
             trust_checkpoint: bool = False, device: str = "cpu", fft: str = "auto", batch: int = EVAL_BATCH,
             check_receipt: bool = True, repo_root: str | Path | None = None):
    """The predictor of a campaign run directory ``<root>/runs/<run id>`` loaded as the campaign loaded a parent
    (rev8k/evalsuite.py:120-138): completion status ``completed``; checkpoints/last.pt digest == the record's
    checkpoint_sha256; the architecture from identity.json["task"]; the V4 normaliser guard against the root record
    (``stats_root``, default the root holding ``runs/``; ``False`` skips the root rule for a copied run directory, then the
    identity task's statistics or ``v4_record`` must exist) and the identity task's statistics; with ``check_receipt`` the
    parameter count and the architecture core (:func:`architecture_core`) of receipt.json when it exists."""
    run = Path(run_dir)
    comp = completion_record(run)
    ckpt = run / "checkpoints" / "last.pt"
    if not ckpt.is_file():
        raise LoadError(f"PARENT_INVALID: {run.name} has no checkpoints/last.pt")
    ip = run / "identity.json"
    if not ip.is_file():
        raise LoadError(f"{run.name}: no identity.json (the identity task fixes the architecture)")
    task = dict(json.loads(ip.read_text(encoding="utf-8"))["task"])
    if task.get("id") not in (None, run.name):
        raise LoadError(f"{run.name}: identity task {task.get('id')!r} names another run")
    task.setdefault("id", run.name)
    if task.get("data") != "v2":
        raise Unavailable(f"{run.name}: data {task.get('data')!r}; bench.load serves V2 / RPB runs (old-data H-blocks: bridge T02)")
    if stats_root is False:
        root = None
    elif stats_root is not None and stats_root is not True:
        root = Path(stats_root)
    else:
        root = run.parent.parent if run.parent.name == "runs" else None
    receipt = None
    rp = run / "receipt.json"
    if check_receipt and rp.is_file():
        receipt = json.loads(rp.read_text(encoding="utf-8"))
    p = load(METHODS.get(str(task.get("method")), (str(task.get("method")), ""))[0], ckpt, recipe=task,
             expected_sha256=comp["checkpoint_sha256"], trust_checkpoint=trust_checkpoint, device=device, fft=fft, batch=batch,
             v4_record=v4_record, v4_stats_root=root if task.get("v4_norm") else None,
             v4_identity_stats=task.get("_v4_norm_stats"), require_v4_record=bool(task.get("v4_norm")),
             expected_parameters=(receipt or {}).get("parameter_count"), repo_root=repo_root)
    if receipt is not None and isinstance(receipt.get("architecture"), Mapping):
        mine = architecture_core(p.card["architecture"]["method_config"])
        theirs = architecture_core(receipt["architecture"])
        if mine != theirs:
            raise LoadError(f"{run.name}: the architecture of receipt.json {theirs} differs from the public recipe mapping {mine}")
        p.card["receipt_architecture"] = {"core_equal": True, "full_equal": json.dumps(p.card["architecture"]["method_config"], sort_keys=True)
                                          == json.dumps(receipt["architecture"], sort_keys=True, default=str)}
    p.card["checkpoint"]["verified_against"] = "completion.json checkpoint_sha256 (rev8k/evalsuite.py:122-130)"
    p.card["run_record"] = {"completion": {k: comp.get(k) for k in ("status", "epochs", "final_train_loss", "utc")},
                            "identity_task_keys": sorted(task), "receipt": None if receipt is None else
                            {k: receipt.get(k) for k in ("parameter_count", "torch", "cuda", "devices")}}
    slices = run / "slices.json"
    if slices.is_file():
        p.card["trained_on"] = sorted({str(s.get("device")) for s in json.loads(slices.read_text(encoding="utf-8")) if s.get("device")})
    elif receipt is not None and receipt.get("devices"):
        p.card["trained_on"] = sorted(str(d) for d in receipt["devices"])
    return p


def load_rev_real(checkpoint: str | Path, support: np.ndarray, *, expected_sha256: str | None = None, allow_unverified: bool = False,
                  trust_checkpoint: bool = False, device: str = "cpu", fft: str = "auto", batch: int = EVAL_BATCH,
                  completion: Mapping[str, Any] | str | Path | None = None):
    """The REV-REAL 2-channel case (measured cylinder PIV, u / v): pdeobs.measurements.realpdebench.predictor_from_checkpoint
    (a :class:`pdeobs.measurements.predictors.TorchFieldPredictor` for ``pdeobs.measurements.predict``; verified by c147)
    after the digest check. The REV-REAL completion record carries no checkpoint digest (reb/real_study.py:359-360), so
    ``expected_sha256`` is required (or ``allow_unverified=True``, labelled). The checkpoint is a pickled training payload:
    ``trust_checkpoint=True`` (your own files only). ``fft="auto"``: cufft_compat for an FNO on a CPU unless the completion
    record says the run trained on a CPU."""
    import torch
    from ..measurements.realpdebench import METHOD_ARCHITECTURE, predictor_from_checkpoint
    if not trust_checkpoint:
        raise LoadError("REV-REAL checkpoints are pickled training payloads: pass trust_checkpoint=True for your own files only")
    if expected_sha256 is None and not allow_unverified:
        raise LoadError("no expected checkpoint SHA-256 (the REV-REAL completion record has none); allow_unverified=True labels it")
    digest = verify_digest(checkpoint, expected_sha256)
    comp = (dict(completion) if isinstance(completion, Mapping) else json.loads(Path(completion).read_text(encoding="utf-8"))) \
        if completion is not None else {}
    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    method = payload.get("method") if isinstance(payload, Mapping) else None
    if method not in METHOD_ARCHITECTURE:
        raise LoadError(f"{Path(checkpoint).name}: REV-REAL method {method!r} unknown ({sorted(METHOD_ARCHITECTURE)})")
    del payload
    dev = torch.device(device)
    trained_cpu = str(comp.get("device", "")).lower() == "cpu"
    mode, note = resolve_fft(fft, dev.type, method == "fno" and not trained_cpu)
    pred = predictor_from_checkpoint(checkpoint, support, device=device, batch_size=int(batch),
                                     fft="cufft_compat" if mode == "cufft_compat" else "native")
    if sha256_file(checkpoint) != digest:
        raise DigestMismatch(f"{Path(checkpoint).name} changed while it was loaded")
    labels = _labels(spectral=method == "fno" and not trained_cpu, verified=expected_sha256 is not None, fft_mode=mode,
                     device_type=dev.type, seed=None)
    pred.provenance["bench_load"] = {"schema": LOAD_SCHEMA, "component": "M03" if method == "fno" else "M04", "case": "REV-REAL 2-channel",
                                     "checkpoint_sha256": digest, "verified": expected_sha256 is not None,
                                     "trained_on": comp.get("device"), "fft": {"requested": fft, "applied": mode, "note": note},
                                     "labels": labels, "licence": VORONOI_LICENCE if method != "fno" else OWN_LICENCE,
                                     "data_licence": "CC BY-NC 4.0 (RealPDEBench rev 0ae44260); weights trained on it need a licence decision"}
    return pred


# ---------------------------------------------------------------------------------------------------------------- predict
def _arch_of(predictor) -> dict[str, Any]:
    card = getattr(predictor, "card", None) or {}
    if card.get("schema") != LOAD_SCHEMA or "architecture" not in card:
        raise BenchContractError("not a bench.load predictor (no architecture card)")
    return dict(card["architecture"])


def check_inputs(predictor, inputs: FieldInputs) -> dict[str, Any]:
    """Every refusal before a forward pass: :func:`check_arrays` plus the task and horizon, the PDE of the inputs, the fill
    topology (``periodic``) and the observation namespace (V2 / RPB test layouts)."""
    a = _arch_of(predictor)
    if not isinstance(inputs, FieldInputs):
        raise BenchContractError("predict takes FieldInputs (prediction inputs only)")
    problems = []
    if inputs.task != a["task"]:
        problems.append(f"task {inputs.task!r}; the run is a {a['task']} network")
    elif a["task"] == "forecast" and int(inputs.horizon) != int(a["horizon"]):
        problems.append(f"horizon {inputs.horizon}; the run forecasts frames 1-{a['horizon']}")
    if inputs.pde and inputs.pde != a["pde"]:
        problems.append(f"inputs of {inputs.pde}; the run belongs to {a['pde']}")
    if bool(inputs.periodic) != bool(a["periodic"]):
        problems.append(f"periodic={inputs.periodic}; the run's fill uses the {'torus' if a['periodic'] else 'Euclidean'} distance")
    ns = (inputs.observation or {}).get("namespace")
    if ns not in (None, "v2"):
        problems.append(f"observation namespace {ns!r}; bench.load predictors take V2 / RPB test layouts (v2:)")
    if problems:
        raise IncompatibleInputs("; ".join(problems))
    check_arrays(a, inputs.values, inputs.available, inputs.context)
    return {"checked": True, "grid": a["grid"], "task": a["task"], "pde": a["pde"], "fill": a["fill"]}


def predict(predictor, inputs: FieldInputs):
    """:func:`check_inputs`, then :func:`pdeobs.bench.methods.predict` (target-free; no reference argument exists)."""
    from .methods import predict as _predict
    check_inputs(predictor, inputs)
    return _predict(predictor, inputs)


def describe(predictor) -> dict[str, Any]:
    """The predictor card (JSON-able)."""
    return json.loads(json.dumps(predictor.describe(), default=str))


class _CallableModule(types.ModuleType):
    """``pdeobs.bench.load`` is a module whose call is :func:`load`, so ``B.load(key, checkpoint, ...)`` (the design's
    signature) and ``B.load.load_run(...)`` both work, and ``import pdeobs.bench.load`` keeps returning the module."""

    def __call__(self, *args: Any, **kwargs: Any):
        return load(*args, **kwargs)


sys.modules[__name__].__class__ = _CallableModule

__all__ = ["ADAPTER_METHODS", "Architecture", "DigestMismatch", "EVAL_BATCH", "FFT_MODES", "IncompatibleInputs", "LOAD_SCHEMA", "LoadError",
           "METHODS", "NormaliserGuardError", "ROLLOUT_HORIZON", "SOURCES", "architecture", "architecture_core", "build", "check_arrays", "check_inputs",
           "completion_record", "describe", "load", "load_rev_real", "load_run", "method_of_key", "models_manifest_digest", "network_fn",
           "predict", "recipe_for", "resolve_fft", "sha256_file", "stats_path", "v4_normaliser_guard", "verify_digest"]
