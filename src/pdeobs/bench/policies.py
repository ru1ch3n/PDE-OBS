"""Training policies of the October, follow-up and expansion cohorts (components T04 specialists, T05 mixtures, T06
one-factor variants; the T02 H0 learning-rate rule and the T03 V2-development rule), as configuration objects with the
exact sampling rules, and :func:`train`, which generalises ``reproduce/october/train_run.py`` (specialists only) to every
V2 / RPB policy over the public trainer (:class:`pdeobs.training.Trainer`, :func:`pdeobs.revision.models.build_model`).

A :class:`PolicySpec` says what a model sees in training: the layout rule (``kind`` + ``observation``) and the
one-factor modifiers (input fill, training-set normaliser and loss, nested training size with the fixed optimizer
horizon, training noise, grid, parameter channel). Every rule is a pure function of identities (pde, parent / record id,
epoch, training seed), so it can be built and checked without data or a GPU:

  specialist    the parent's fixed rep-0 layout every epoch (U / C / L / G <K>; the old paper views)
  mixture       V2 MXR3_K256 / MXR6_K256_K1024 / MXR2_K256: component (j + epoch) mod q, the rep-0 layout at epoch 0 and
                re-drawn positions for epoch >= 1 (v2masks.mixture_mask); j = rank of the parent in its regime over the
                WHOLE training list (a nested subset keeps the positions of the full 9,000 list); old-data MXF3 / MXC3 /
                MXR3 on the paper view bank (MXR3 re-draws positions for epoch >= 1); PIV MXR2 (REV-REAL)
  augmentation  GJ2_K256: a fresh within-bin jitter of the G256 grid per (parent, epoch)
  full_state    every cell of the input state (U16384 on the 128^2 periodic grid; the old-data FULL protocol)
  modifiers     fill nearest (euclid / torus; H7, E6, X5F), train_scalar normaliser (NormWrap) and the nmse loss (V4),
                train_size + records_per_epoch + prefix_pass (P6: passes over N records with a fixed optimizer horizon),
                training noise (P7: a level per (record, epoch) from {0, 0.01, 0.05} x s_train), grid 64 / 256 (N8),
                parameter channel hidden / supplied (H5, V4-E)

Sources (own code; read only; file:line of <workspace>/PDE-OBS/experiments/supp-20261001/code unless stated):
  supp/data.py:73-131 EpochPairSampler, _h64, PassSampler; :133-153 P7 noise; :171-245 SuppDataset (noise first, then the
  nearest fill, then the extra geometry channel); :270-320 apply_v2_protocol; :375-413 v2_split (nested subsets keep the
  full-list mixture positions); :416-484 apply_protocol (old data); :487-515 parameter_channel; supp/masks.py:24-48
  PAPER_VIEWS / paper_mask; supp/train.py:70-160 build, :175-247 fit_slice (sampler.set_epoch, the P6 prefix checkpoint),
  :483-500 the completion gate; supp/v4norm.py:33-124; plan8k/freeze_recipes.py (D-0005); plan8k/v2_freeze.py (D-0025);
  .../followup_2026/code/reb/real_study.py:318-327 (PIV MXR2); reproduce/october/train_run.py and replay_inference.py
  (recipes.yaml, run ids) of this repository.
Training is not bit-identical across hardware or library versions: a retrained model is a reproduction (path D, receipt
class T4), never an equivalence receipt; the stored scores of the original run stay the reference.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .catalog import Unavailable

POLICY_CONTRACT = "pdeobs.bench.policies/1"
KINDS = ("specialist", "mixture", "augmentation", "full_state")
STATIC = ("poisson", "darcy", "helmholtz")
CAMPAIGN_SEED = 20260804
# supp/data.py:270-271
V2_MIXTURES = ("MXR3_K256", "MXR6_K256_K1024", "MXR2_K256")
V2_EPOCH_PROTOCOLS = V2_MIXTURES + ("GJ2_K256",)
OLD_MIXTURES = ("MXF3", "MXC3", "MXR3")
NEVER_EXECUTED = {"MXC2": "declared in rev8k/contracts.py MIX_COMPONENTS but no task ran it (supp.data.apply_protocol has no mask rule for it)"}
# supp/masks.py:24-34 (the nine frozen paper views of campaign v7)
PAPER_VIEWS = {
    "R50": ("random_50pct", {"protocol": "random_3pct", "ratio": 0.5}),
    "R65": ("random_65pct", {"protocol": "random_3pct", "ratio": 0.65}),
    "R80": ("random_80pct", {"protocol": "random_3pct", "ratio": 0.8}),
    "BL": ("block_observed_50pct", {"protocol": "block_missing", "missing_fraction": 0.49}),
    "LI": ("line_sensors_50pct", {"protocol": "line_sensors", "num_lines": 76, "orientation": "both"}),
    "H": ("horizontal_lines_50pct", {"protocol": "line_sensors", "num_lines": 64, "orientation": "horizontal"}),
    "V": ("vertical_lines_50pct", {"protocol": "line_sensors", "num_lines": 64, "orientation": "vertical"}),
    "BD": ("boundary_band_50pct", {"protocol": "boundary_sensors", "width": 19}),
    "CL": ("clustered_50pct", {"protocol": "clustered_sensors", "ratio": 0.5}),
}
# supp/data.py:133 (P7 training levels, sd / s_train)
P7_TRAIN_LEVELS = (0.0, 0.01, 0.05)
# supp/data.py:487-489 (H5 / V4-E parameter slot)
H5_PARAMETER = {"heat": (("diffusivity",), (0.005, 0.02, 0.08)), "burgers": (("viscosity", "nu"), (0.04, 0.015, 0.004)),
                "navier_stokes": (("viscosity", "nu"), (0.02, 0.008, 0.0025))}
REGIME_PARAMETER = {"navier_stokes": {"low": 0.02, "medium": 0.008, "high": 0.0025}}
# plan8k/freeze_recipes.py (D-0005) and plan8k/v2_freeze.py (D-0025)
H0_LR_CANDIDATES = (3e-4, 1e-3)
V2_DEV_LR_CANDIDATES = (1e-3, 3e-4, 1e-4)
# reb/real_study.py:33 and :318-327
PIV_MXR2 = ("U256", "C256")


# ---------------------------------------------------------------------------------------------------------------- spec
@dataclass(frozen=True)
class TrainNoise:
    """P7 training noise: per (record, epoch) a level drawn from ``levels`` (sd / s_train) by identity (supp/data.py:137-146)."""

    levels: tuple = P7_TRAIN_LEVELS
    relative_to: str = "s_train"

    def to_task(self) -> dict[str, Any]:
        return {"levels": [float(x) for x in self.levels], "relative_to": self.relative_to}


@dataclass(frozen=True)
class PolicySpec:
    """A training policy. ``observation`` is a bench observation key (v2:U256, mix:MXR3_K256, v2aug:GJ2_K256, v2:U16384,
    mix:old_MXR3, paper:R50, general:full, piv:U256, mix:piv_MXR2); the modifiers are the one-factor variants."""

    kind: str
    observation: str
    fill: str = "zero"
    normaliser: str | None = None
    loss: str = "relative_l2"
    train_size: int | None = None
    records_per_epoch: int | None = None
    prefix_pass: int | None = None
    noise: TrainNoise | None = None
    grid: int | None = None
    param_channel: str | None = None
    split: str = "train"

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"policy kind must be one of {KINDS}, got {self.kind!r}")
        ns, proto = self.namespace, self.protocol
        want = {"specialist": ("v2", "paper", "piv"), "mixture": ("mix",), "augmentation": ("v2aug",), "full_state": ("v2", "general")}[self.kind]
        if ns not in want:
            raise ValueError(f"a {self.kind} policy takes {want} observations, not {self.observation!r}")
        if self.kind == "full_state" and proto not in ("U16384", "full"):
            raise ValueError("full_state means every cell of the input state: v2:U16384 (128^2 periodic) or general:full (old data)")
        if self.kind == "specialist" and ns == "v2" and proto.startswith("GJ") and "_r" not in proto:
            raise ValueError(f"{proto} changes with the epoch: it is the augmentation v2aug:{proto}")
        label = self.observation.split(":", 1)[1].strip().upper()
        if ns == "mix" and label.startswith("OLD_") and label[4:] in NEVER_EXECUTED:
            raise Unavailable(f"{self.observation}: {NEVER_EXECUTED[label[4:]]}")
        if self.fill not in ("zero", "nearest"):
            raise ValueError("fill must be zero or nearest")
        if self.normaliser not in (None, "train_scalar"):
            raise ValueError("normaliser must be None or train_scalar (the V4 NormWrap statistics)")
        if self.loss not in ("relative_l2", "nmse"):
            raise ValueError("loss must be relative_l2 (the frozen recipe loss) or nmse (V4, needs the train_scalar normaliser)")
        if self.loss == "nmse" and self.normaliser is None:
            raise ValueError("INVALID_CONTRACT: v4_loss needs the slice normaliser (v4_norm)")
        if self.records_per_epoch is not None and self.train_size is None:
            raise ValueError("records_per_epoch (P6 fixed optimizer horizon) needs train_size")
        if self.prefix_pass is not None and self.records_per_epoch is None:
            raise ValueError("prefix_pass needs records_per_epoch")
        if self.param_channel not in (None, "hidden", "supplied"):
            raise ValueError("param_channel must be None, hidden or supplied")
        if self.grid not in (None, 64, 128, 256):
            raise ValueError("grid must be 64, 128 or 256")
        if self.split not in ("train", "dev"):
            raise ValueError("split must be train (the training split) or dev (the 1,500 H0 development-training records)")

    @property
    def namespace(self) -> str:
        return self.observation.split(":", 1)[0].strip().lower()

    @property
    def protocol(self) -> str:
        """The campaign spelling of the training protocol (task field ``protocol``)."""
        label = self.observation.split(":", 1)[1].strip()
        ns = self.namespace
        if ns == "mix":
            up = label.upper()
            return up[4:] if up.startswith("OLD_") else ("MXR2" if up == "PIV_MXR2" else up)
        if ns == "general" and label.lower() == "full":
            return "full"
        if ns in ("v2", "v2aug"):
            from .observe import _v2_name
            return _v2_name(label)
        return label.upper()

    @property
    def data(self) -> str:
        ns = self.namespace
        if ns in ("v2", "v2aug") or (ns == "mix" and self.protocol in V2_MIXTURES):
            return "v2"
        if ns == "piv" or (ns == "mix" and self.observation.lower().endswith("piv_mxr2")):
            return "piv"
        return "paper"

    @property
    def epoch_dependent(self) -> bool:
        return self.kind in ("mixture", "augmentation")

    def to_dict(self) -> dict[str, Any]:
        return {"contract": POLICY_CONTRACT, "kind": self.kind, "observation": self.observation, "protocol": self.protocol, "data": self.data,
                "fill": self.fill, "normaliser": self.normaliser, "loss": self.loss, "train_size": self.train_size,
                "records_per_epoch": self.records_per_epoch, "prefix_pass": self.prefix_pass,
                "noise": None if self.noise is None else self.noise.to_task(), "grid": self.grid, "param_channel": self.param_channel,
                "split": self.split}

    def to_task(self) -> dict[str, Any]:
        """The campaign task fields this policy sets (supp/train.py TASK_IDENTITY / TASK_IDENTITY_EXTRA)."""
        out: dict[str, Any] = {"protocol": "FULL" if self.protocol == "full" else self.protocol}
        if self.fill == "nearest":
            out["fill_input"] = "nearest"
        if self.normaliser:
            out["v4_norm"] = self.normaliser
        if self.loss == "nmse":
            out["v4_loss"] = "nmse"
        if self.train_size is not None:
            out["n_train"] = int(self.train_size)
        if self.records_per_epoch is not None:
            out["records_per_epoch"] = int(self.records_per_epoch)
        if self.prefix_pass is not None:
            out["prefix_pass"] = int(self.prefix_pass)
        if self.noise is not None:
            out["train_noise"] = self.noise.to_task()
        if self.grid not in (None, 128):
            out["grid"] = int(self.grid)
        if self.param_channel:
            out["param_channel"] = self.param_channel
        if self.split == "dev":
            out["split"] = "dev"
        return out


def policy(kind: str, observation: str | None = None, **modifiers: Any) -> PolicySpec:
    """``policy("specialist", "v2:U256")``, ``policy("mixture", "mix:MXR3_K256", fill="nearest")``,
    ``policy("augmentation", "v2aug:GJ2_K256", normaliser="train_scalar")``, ``policy("full_state", "v2:U16384",
    param_channel="supplied")``. A bare observation key infers the kind."""
    if observation is None:
        observation = kind
        ns = observation.split(":", 1)[0].strip().lower()
        kind = {"mix": "mixture", "v2aug": "augmentation"}.get(ns, "specialist")
        if observation.lower().endswith(("u16384", "general:full")):
            kind = "full_state"
    if isinstance(modifiers.get("noise"), (list, tuple)):
        modifiers["noise"] = TrainNoise(levels=tuple(float(x) for x in modifiers["noise"]))
    return PolicySpec(kind=kind, observation=observation, **modifiers)


def from_task(task: Mapping[str, Any]) -> PolicySpec:
    """The policy of a campaign training task (supp.train task fields: protocol, data, fill_input, v4_norm, v4_loss,
    n_train, records_per_epoch, prefix_pass, train_noise, grid, param_channel, split)."""
    proto = str(task["protocol"])
    data = task.get("data", "v2")
    if data == "v2":
        if proto in V2_MIXTURES:
            kind, obs = "mixture", f"mix:{proto}"
        elif proto == "GJ2_K256" or (proto.startswith("GJ") and "_r" not in proto):
            kind, obs = "augmentation", f"v2aug:{proto}"
        elif proto == "U16384":
            kind, obs = "full_state", "v2:U16384"
        else:
            kind, obs = "specialist", f"v2:{proto}"
    elif data == "paper":
        if proto in OLD_MIXTURES or proto in NEVER_EXECUTED:
            kind, obs = "mixture", f"mix:old_{proto}"
        elif proto == "FULL":
            kind, obs = "full_state", "general:full"
        elif proto in PAPER_VIEWS:
            kind, obs = "specialist", f"paper:{proto}"
        else:
            raise Unavailable(f"protocol {proto!r} of the paper data (supp U<K> / C<K> / NEST / MIX3 / MIX2 protocols): bridge only")
    else:
        raise Unavailable(f"data {data!r}: the policy objects cover the V2 / RPB and paper data (E3 / SUPP-1001 are status cards)")
    full = 1024 if str(task.get("dataset_id", "")).split("_")[2:3] == ["rpb"] else 9000
    n_train = task.get("n_train")
    noise = task.get("train_noise")
    grid = task.get("grid")
    return PolicySpec(kind=kind, observation=obs, fill="nearest" if task.get("fill_input") == "nearest" else "zero",
                      normaliser=task.get("v4_norm") or None, loss="nmse" if task.get("v4_loss") == "nmse" else "relative_l2",
                      train_size=int(n_train) if n_train is not None and int(n_train) < full else None,
                      records_per_epoch=int(task["records_per_epoch"]) if task.get("records_per_epoch") else None,
                      prefix_pass=int(task["prefix_pass"]) if task.get("prefix_pass") else None,
                      noise=None if not noise else TrainNoise(levels=tuple(float(x) for x in noise.get("levels", P7_TRAIN_LEVELS)),
                                                              relative_to=noise.get("relative_to", "s_train")),
                      grid=int(grid) if grid and int(grid) != 128 else None, param_channel=task.get("param_channel") or None,
                      split="dev" if task.get("split") == "dev" else "train")


# ---------------------------------------------------------------------------------------------------------------- run ids
RUN_PROTO_ALIASES = {"MXR6": "MXR6_K256_K1024", "GJ2": "GJ2_K256", "MXR3": "MXR3_K256", "MXR2": "MXR2_K256"}
COHORT_PROTOCOL = {"N3GJ2": "GJ2_K256", "N5MXR6": "MXR6_K256_K1024"}


def parse_run(run_id: str) -> dict[str, Any]:
    """Identity fields of an October run id <cohort>__<key>__<ell>__<method>[__<protocol tokens>]__s<seed>, with the policy
    tokens of the one-factor cohorts: ``__N<size>`` (P6), ``__noise`` (P7), ``__g<grid>`` (N8), ``__nearest`` (E6),
    ``full_nu*`` / ``partial_nu*`` (V4-E). reproduce/october/replay_inference.py:50-59 extended by the task files."""
    p = str(run_id).split("__")
    if len(p) < 5 or not p[-1].startswith("s") or not p[-1][1:].isdigit():
        raise ValueError(f"{run_id!r} is not an October run id")
    toks = p[4:-1]
    out: dict[str, Any] = {"cohort": p[0], "key": p[1], "ell": p[2], "method": p[3], "seed": int(p[-1][1:]), "grid": 128,
                           "pde": {"ns": "navier_stokes"}.get(p[1], p[1]), "modifiers": {}}
    proto = None
    for t in toks:
        if t.startswith("g") and t[1:].isdigit():
            out["grid"] = int(t[1:])
        elif t.startswith("N") and t[1:].isdigit():
            out["modifiers"]["n_train"] = int(t[1:])
        elif t == "noise":
            out["modifiers"]["train_noise"] = {"levels": list(P7_TRAIN_LEVELS), "relative_to": "s_train"}
        elif t == "nearest":
            out["modifiers"]["fill_input"] = "nearest"
        elif t.startswith(("full_nu", "partial_nu")):
            out["modifiers"]["param_channel"] = "hidden" if t.endswith("hidden") else "supplied"
            proto = "U16384" if t.startswith("full") else "MXR3_K256"
        else:
            proto = RUN_PROTO_ALIASES.get(t, t)
    out["protocol"] = proto or COHORT_PROTOCOL.get(p[0], "")
    out["dataset_id"] = f"v2_{p[1]}_{p[2]}_ref128"
    return out


def recipe_of(run_id: str, recipes_path: str | Path | None = None) -> dict[str, Any]:
    """The frozen recipe of a run (configs/paper/october/recipes.yaml) completed with the run's identity and its policy
    tokens. Cohorts outside recipes.yaml (P6, P7, V4P6, V4P7, N8, H-blocks) are refused: use :func:`from_task` with the
    run's task file."""
    import yaml
    from .data import repo_root_default
    info = parse_run(run_id)
    path = Path(recipes_path) if recipes_path else repo_root_default() / "configs/paper/october/recipes.yaml"
    groups = yaml.safe_load(path.read_text(encoding="utf-8"))["groups"]
    for g in groups:
        if g["cohort"] == info["cohort"] and g["dataset_id"] == info["dataset_id"] and g["method"] == info["method"] and "recipe" in g:
            rec = dict(g["recipe"])
            rec.update(id=run_id, pde=info["pde"], dataset_id=info["dataset_id"], protocol=info["protocol"], seed=info["seed"])
            if info["grid"] != 128:
                rec["grid"] = info["grid"]
            rec.update(info["modifiers"])
            return rec
    raise Unavailable(f"no public frozen recipe for {run_id} in {path} (cohort {info['cohort']}); build the policy from its task file")


def from_run_id(run_id: str, recipes_path: str | Path | None = None) -> PolicySpec:
    rec = recipe_of(run_id, recipes_path)
    return from_task(dict(rec, data="v2"))


def cohort_of(recipe: Mapping[str, Any], seed: int | None = None) -> str:
    """The bench cohort label of an October V2 run: oct_posthoc for the post-hoc seeds 1104 / 1105; oct_v4 for the
    method-tuned recipes (v4_norm / v4_variant set); oct_v2 for the frozen V2 recipes."""
    s = int(seed if seed is not None else recipe.get("seed", 0))
    if s in (1104, 1105):
        return "oct_posthoc"
    return "oct_v4" if (recipe.get("v4_norm") or recipe.get("v4_variant")) else "oct_v2"


# ---------------------------------------------------------------------------------------------------------------- layout rules
def mixture_positions(protocol: str, pde: str, parents_by_regime: Mapping[str, Sequence[str]], *, keep: Sequence[str] | None = None) -> dict:
    """V2 mixture ranks j of the training parents (supp/data.py:296-305): computed over ``parents_by_regime`` = the WHOLE
    training list (for a nested subset: the full 9,000 list), then restricted to ``keep`` (the parents trained on)."""
    from ..revision import v2masks as VM
    pos = VM.mixture_positions({str(g): [str(p) for p in ps] for g, ps in parents_by_regime.items()}, pde, len(VM.MIXTURES[protocol]))
    if keep is not None:
        mine = {str(p) for p in keep}
        pos = {p: j for p, j in pos.items() if p in mine}
    return pos


def mixture_receipt(positions: Mapping[str, int], protocol: str) -> dict:
    """The identity.json ``mixture`` receipt of a run (rev8k.contracts.mixture_receipt = pdeobs.revision.contracts)."""
    from ..revision.contracts import mixture_receipt as _r
    return _r(dict(positions), protocol)


def layout_function(spec: PolicySpec, pde: str, *, positions: Mapping[str, int] | None = None, rep: int = 0) -> Callable:
    """``fn(metadata, spatial, epoch) -> (mask, info)``: the per-(record, epoch) training layout of a V2 / RPB policy, the
    mask functions of supp/data.py:274-320 (specialists: the parent's rep-0 layout; mixtures: v2masks.mixture_mask with the
    given positions; GJ2: v2masks.n3_mask per (parent, epoch); full state: U16384)."""
    from ..revision import v2masks as VM
    proto = spec.protocol
    if spec.data != "v2":
        raise Unavailable(f"{spec.observation}: a V2 / RPB layout function; old-data and PIV policies use old_mixture_mask / piv_mixture_cells")
    if spec.kind == "mixture":
        if positions is None:
            raise ValueError("a mixture needs the positions of the whole training list (mixture_positions)")
        pos = dict(positions)

        def fn(md, spatial, epoch):
            m, info = VM.mixture_mask(proto, pde, str(md["parent_id"]), pos[str(md["parent_id"])], epoch, n=int(spatial[0]))
            return m, {"mask_id": f"v2:{proto}:{info['component']}:rep{info['rep']}", "mix_component": info["component"], "mix_epoch": info["epoch"],
                       "mix_j": info["j"], "mask_contract": VM.MASK_CONTRACT}
        return fn
    if spec.kind == "augmentation" or VM.N3_PROTO.match(proto):
        fixed = "_r" in proto or proto.startswith("GT")
        cache: dict = {}

        def fn(md, spatial, epoch):
            key = (int(spatial[0]),) if fixed else (str(md["parent_id"]), int(epoch), int(spatial[0]))
            if key not in cache:
                if not fixed and len(cache) > 20000:      # supp/data.py:288-289: clear BEFORE inserting
                    cache.clear()
                cache[key] = VM.n3_mask(proto, pde, "" if fixed else key[0], 0 if fixed else int(epoch), n=int(spatial[0]))
            m, info = cache[key]
            return m.copy(), {"mask_id": f"v2:{proto}" + ("" if fixed else f":e{int(epoch)}"), "mask_parent_id": str(md["parent_id"]),
                              "mask_contract": VM.MASK_CONTRACT, "n3_max_disp": info["max_disp"]}
        return fn
    VM.describe(proto, pde)
    cache2: dict = {}

    def fn(md, spatial, epoch):
        key = (str(md["parent_id"]), int(spatial[0]))
        if key not in cache2:
            cache2[key] = VM.protocol_mask(proto, pde, key[0], rep=int(rep), n=key[1])
        return cache2[key], {"mask_id": f"v2:{proto}:rep{int(rep)}", "mask_parent_id": key[0], "mask_contract": VM.MASK_CONTRACT}
    return fn


def epoch_masks(spec: PolicySpec, pde: str, parents: Sequence[str], epoch: int, *, n: int = 128, positions: Mapping[str, int] | None = None) -> np.ndarray:
    """(N, n, n) bool training masks of the given parents at one epoch (the layout_function applied to identities only)."""
    fn = layout_function(spec, pde, positions=positions)
    out = [np.asarray(fn({"parent_id": str(p)}, (n, n), int(epoch))[0], dtype=bool) for p in parents]
    return np.stack(out) if out else np.zeros((0, n, n), dtype=bool)


def paper_mask(view: str, shape, *, sample_id: str, mask_seed: int = CAMPAIGN_SEED) -> np.ndarray:
    """supp/masks.py:42-48: the benchmark's fixed-view mask of a record (seed derive_seed(mask_seed, "mask", sample id, protocol))."""
    from ..masks import generate_mask
    from ..schema import derive_seed
    _, cfg = PAPER_VIEWS[view]
    options = dict(cfg)
    protocol = options.pop("protocol")
    seed = derive_seed(int(mask_seed), "mask", sample_id, protocol)
    return generate_mask(protocol, tuple(shape), seed=seed, **options)


def old_mixture_mask(protocol: str, pde: str, sample_id: str, j: int, epoch: int, shape=(128, 128)) -> tuple:
    """Old-data mixtures (supp/data.py:439-457): component = rev8k.contracts.mixture_component(protocol, j, epoch); MXR3 at
    epoch >= 1 re-draws the component's positions with seed mxr3_seed(pde, record, view, epoch); otherwise the record's
    paper-bank mask. Returns (mask, info)."""
    from ..masks import generate_mask
    from ..revision.contracts import mixture_component, mxr3_seed
    if protocol in NEVER_EXECUTED:
        raise Unavailable(f"{protocol}: {NEVER_EXECUTED[protocol]}")
    if protocol not in OLD_MIXTURES:
        raise ValueError(f"old-data mixtures are {OLD_MIXTURES}")
    view = mixture_component(protocol, j, epoch)
    if protocol == "MXR3" and int(epoch) >= 1:
        options = dict(PAPER_VIEWS[view][1])
        proto = options.pop("protocol")
        mask, src = generate_mask(proto, tuple(shape), seed=mxr3_seed(pde, sample_id, view, epoch), **options), "resampled"
    else:
        mask, src = paper_mask(view, shape, sample_id=sample_id), "bank"
    return mask, {"mask_id": f"{protocol}:{view}:{src}", "mix_component": view, "mix_epoch": int(epoch), "mix_j": int(j)}


def old_mixture_positions(records: Sequence[tuple[str, str]], pde: str) -> dict:
    """Old-data mixture ranks (supp/data.py:444): rev8k.contracts.mixture_positions over (sample id, regime), q = 3."""
    from ..revision.contracts import mixture_positions as _mp
    return _mp([(str(s), str(g)) for s, g in records], pde, 3)


def piv_mixture_cells(key: str, epoch: int, support: np.ndarray) -> tuple:
    """REV-REAL MXR2 (reb/real_study.py:319-327): component (seed64("rev_real_mix", key) + epoch) mod 2 of (U256, C256);
    layout replicate 0 at epoch 0, 1 + epoch afterwards (pdeobs.measurements.realpdebench.layout_cells)."""
    from ..measurements.realpdebench import layout_cells
    from .thin import rebuttal_seed64
    name = PIV_MXR2[(rebuttal_seed64("rev_real_mix", key) + int(epoch)) % 2]
    rep = 0 if int(epoch) == 0 else 1 + int(epoch)
    return layout_cells(name, key, np.asarray(support, dtype=bool), rep), {"component": name, "rep": rep, "epoch": int(epoch)}


# ---------------------------------------------------------------------------------------------------------------- other rules
def h64(*parts) -> int:
    from .noise import h64 as _h
    return _h(*parts)


def pass_schedule(n: int, per_epoch: int, seed: int, epoch: int) -> list[tuple[int, int]]:
    """supp/data.py:98-130 PassSampler: the (record index, pass) draws of one epoch. Pass p visits every record once in
    the order torch.randperm(n) under a generator seeded with _h64("p6_pass_order", seed, p); epoch e takes positions
    [e * per_epoch, (e + 1) * per_epoch) of the endless sequence of passes; the pass number is the mask epoch."""
    import torch

    def perm(p):
        g = torch.Generator()
        g.manual_seed(h64("p6_pass_order", int(seed), int(p)))
        return torch.randperm(int(n), generator=g).tolist()
    p, k = divmod(int(epoch) * int(per_epoch), int(n))
    order = perm(p)
    out = []
    for _ in range(int(per_epoch)):
        out.append((order[k], p))
        k += 1
        if k == int(n):
            p, k = p + 1, 0
            order = perm(p)
    return out


class PassSampler:
    """supp/data.py:98-130, unchanged: epochs of ``per_epoch`` draws over n records (fixed optimizer horizon)."""

    def __init__(self, n: int, per_epoch: int, seed: int):
        self.n, self.per, self.seed, self.epoch = int(n), int(per_epoch), int(seed), 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        return iter(pass_schedule(self.n, self.per, self.seed, self.epoch))

    def __len__(self) -> int:
        return self.per


class EpochPairSampler:
    """supp/data.py:73-89: a RandomSampler (the same global-RNG seeding as DataLoader(shuffle=True)) pairing every index
    with the epoch, so a mixture / augmentation mask can depend on it inside the loader workers."""

    def __init__(self, n: int, shuffle: bool = True):
        import torch.utils.data as tud
        self.base = tud.RandomSampler(range(n)) if shuffle else tud.SequentialSampler(range(n))
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        for i in self.base:
            yield (int(i), self.epoch)

    def __len__(self) -> int:
        return len(self.base)


def train_noise_draw(spec: PolicySpec, pde: str, sample_id: str, epoch: int, s_train: float) -> tuple[float, int]:
    """(sd, seed) of the P7 training noise of one record and epoch (supp/data.py:137-146; bench.noise.p7_train_draw)."""
    from .noise import p7_train_draw
    if spec.noise is None:
        return 0.0, 0
    return p7_train_draw(pde, str(sample_id), int(epoch), float(s_train), spec.noise.levels)


def parameter_channel(pde: str, supplied: bool) -> Callable[[Mapping[str, Any]], np.ndarray]:
    """supp/data.py:492-515: one extra input channel in every cell; supplied: (log p - mu) / s with mu, s the equal-weight
    mean and population standard deviation of the log of the three allowed regime values; hidden: zeros."""
    names, allowed = H5_PARAMETER[pde]
    logs = np.log(np.asarray(allowed, dtype=np.float64))
    mu, sd = float(logs.mean()), float(logs.std())

    def fn(md):
        h, w = md.get("resolution", [128, 128])[:2]
        if not supplied:
            return np.zeros((int(h), int(w)), dtype=np.float32)
        params = md.get("parameters") or {}
        name = next((n for n in names if n in params), None)
        if name is not None:
            value = float(params[name])
        elif pde in REGIME_PARAMETER and str(md.get("regime")) in REGIME_PARAMETER[pde]:
            value = REGIME_PARAMETER[pde][str(md["regime"])]
        else:
            raise KeyError(f"{pde}: none of {names} in the record parameters")
        if min(abs(value - a) / a for a in allowed) > 1e-6:
            raise ValueError(f"{pde}: parameter {value} is not one of the allowed regimes {allowed}")
        return np.full((int(h), int(w)), (math.log(value) - mu) / sd, dtype=np.float32)
    return fn


def input_fill(spec: PolicySpec, recipe: Mapping[str, Any], pde: str) -> str | None:
    """The nearest-observation input fill (supp/train.py:132-141): Voronoi-CNN input representation or the policy's fill
    nearest; euclid on the static Dirichlet families, torus on the periodic ones."""
    voronoi = recipe.get("input_representation") == "voronoi_mask_geometry" or (recipe.get("adapter") == "rev8k" and recipe.get("method") == "voronoi_cnn")
    if voronoi or spec.fill == "nearest":
        return "euclid" if pde in STATIC else "torus"
    return None


def nmse_loss(sigma: float) -> Callable:
    """supp/v4norm.py:118-121: mean(((y^ - y) / sigma)^2) = mean((y^ - y)^2) / sigma^2 on the physical prediction."""
    import torch
    s2 = float(sigma) ** 2

    def nmse(prediction, target):
        d = prediction.float() - target.float()
        return torch.mean(d * d) / s2
    return nmse


def h0_lr_rule(scores: Mapping[float, float]) -> dict:
    """D-0005 (plan8k/freeze_recipes.py): both candidates 3e-4 and 1e-3 required; the lower mean of the R50 / H / CL
    dev-view means wins; an exact tie keeps 1e-3. ``scores`` {lr: selection_score} from the 100-epoch dev trainings (seed
    9101, the 1,500 / 300 development partition): validation-type data only."""
    by = {float(k): float(v) for k, v in scores.items()}
    if set(by) != set(H0_LR_CANDIDATES):
        raise ValueError(f"both LR candidates are required, have {sorted(by)}")
    a, b = by[3e-4], by[1e-3]
    return {"learning_rate": 1e-3 if b <= a else 3e-4, "candidates": by,
            "rule": "D-0005: lower mean over the R50/H/CL dev-view means; exact tie keeps 1e-3", "population": "dev_val"}


def v2_dev_lr_rule(candidates: Mapping[str, Any]) -> dict:
    """D-0025 (plan8k/v2_freeze.py:30-56): LR in {1e-3, 3e-4, 1e-4} (MXR3_K256, 100 epochs, seed 9101; validation 900 records,
    rep-0 U256 / C256 / L256); a failed candidate is unsuitable; the lowest mean of the three view means wins; an exact
    tie keeps the larger LR; no completed candidate: BLOCKED. ``candidates`` {"1e-3": score | None (failed), ...}."""
    ok = {str(t): float(s) for t, s in candidates.items() if s is not None and math.isfinite(float(s))}
    chosen = min(ok, key=lambda t: (ok[t], -float(t))) if ok else None
    return {"chosen_lr": float(chosen) if chosen else None, "status": "FROZEN" if chosen else "BLOCKED (all candidates failed)",
            "candidates": {str(t): s for t, s in candidates.items()}, "population": "validation",
            "rule": "lowest mean of the three view means; failed candidate = unsuitable; exact tie -> larger LR"}


# ---------------------------------------------------------------------------------------------------------------- training
def _policy_dataset_class():
    """A V2Dataset whose items accept (index, epoch) (supp/data.py:171-245: the mask may change with the epoch; noise first,
    then the nearest fill, then the extra geometry channel)."""
    from ..dataset import BenchmarkDataset
    from ..revision.data import V2Dataset
    from ..revision.fill import nearest_index

    class PolicyDataset(V2Dataset):
        noise_fn = None
        extra_fn = None

        def __getitem__(self, key):
            index, epoch = key if isinstance(key, tuple) else (key, 0)
            index = int(index) + (len(self) if int(index) < 0 else 0)
            self.epoch = int(epoch)
            item = BenchmarkDataset.__getitem__(self, index)
            if self.noise_fn is not None:
                sd, seed = self.noise_fn(item["metadata"], self.epoch)
                if float(sd) > 0.0:
                    obs = np.array(item["observations"], dtype=np.float32, copy=True)
                    mask = np.asarray(item["mask"]) > 0.5
                    frame = obs.reshape(-1, *obs.shape[-3:])[0]
                    m2 = mask.reshape(-1, *mask.shape[-3:])[0][..., 0]
                    noise = np.random.default_rng(int(seed)).standard_normal((int(m2.sum()), frame.shape[-1]))
                    frame[m2] += (float(sd) * noise).astype(np.float32)
                    item["observations"] = obs
            if self.fill is not None:
                obs = np.asarray(item["observations"], dtype=np.float32)
                mask = np.asarray(item["mask"]) > 0.5
                frame = obs.reshape(-1, *obs.shape[-3:])[0]
                m2 = mask.reshape(-1, *mask.shape[-3:])[0][..., 0]
                idx = nearest_index(m2, self.fill == "torus")
                h, w = m2.shape
                filled = frame.reshape(h * w, -1)[idx.ravel()].reshape(frame.shape)
                item["observations"] = filled.reshape(obs.shape).astype(np.float32)
            if self.extra_fn is not None:
                extra = np.asarray(self.extra_fn(item["metadata"]), dtype=np.float32)
                item["geometry"] = np.concatenate([np.asarray(item["geometry"], dtype=np.float32), extra[..., None]], axis=-1)
            return item
    return PolicyDataset


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    recipe: Mapping[str, Any]
    policy: PolicySpec
    seed: int
    cohort: str

    def to_dict(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "recipe": dict(self.recipe), "policy": self.policy.to_dict(), "seed": int(self.seed), "cohort": self.cohort}


def run_spec(run_id: str | None = None, *, task: Mapping[str, Any] | None = None, recipes_path: str | Path | None = None,
             cohort: str | None = None) -> RunSpec:
    """A run from its id (public recipes.yaml) or from its campaign task file (every cohort)."""
    if task is not None:
        rec = {k: v for k, v in task.items() if k not in ("needs", "priority", "est_hours", "max_attempts", "min_release_seq", "kind", "module")}
        pol = from_task(task)
        rid = str(task["id"])
    else:
        rec = recipe_of(str(run_id), recipes_path)
        pol = from_task(dict(rec, data="v2"))
        rid = str(run_id)
    return RunSpec(run_id=rid, recipe=rec, policy=pol, seed=int(rec["seed"]), cohort=cohort or cohort_of(rec))


def train(run: RunSpec, *, data_root: str | Path, out: str | Path, device: str = "cuda", workers: int = 2, repo_root: str | Path = ".",
          s_train: float | None = None, max_train: int | None = None, epochs: int | None = None) -> dict:
    """Train one V2 / RPB run with its policy (reproduction path D generalised from reproduce/october/train_run.py):
    frozen recipe config (revision.data.v2_config); the training split, nested to ``train_size`` with the full list's
    mixture positions; the policy's layout / fill / noise / parameter channel installed on a (index, epoch) dataset; the
    pass sampler (P6), the epoch-pair sampler (mixtures, GJ2) or the shuffled loader (specialists); seed; the network with
    the training-set normaliser (revision.models.build_model) and the nmse loss when the policy asks; the campaign epoch
    loop (supp/train.py:175-247: sampler.set_epoch, last.pt every epoch, the P6 prefix checkpoint); the completion gate
    (epochs, optimizer steps = ceil(draws per epoch / batch) x epochs, no health event, finite losses).

    ``s_train`` is the frozen training scale of the slice (P7 noise). ``max_train`` / ``epochs`` are smoke-test options
    (recorded). A run whose ``<out>/checkpoints/last.pt`` exists resumes from it; a completed run is never retrained."""
    import torch
    import pdeobs.training as T
    from ..one_setting import subset_dataset
    from ..runner import _loader, _training_config
    from ..revision.data import apply_layout, train_scalar_stats, v2_config, v2_split
    from ..revision.models import build_model
    from .rules import write_once_json
    pol = run.policy
    if pol.data != "v2":
        raise Unavailable(f"{run.run_id}: {pol.data} policies train through their own campaign code (old data: bridge T02; PIV: reb.real_study)")
    if pol.split != "train":
        raise Unavailable("development-split trainings (H0 rule) use the paper data: bridge T02")
    if str(run.recipe.get("method")) in ("cno_classic", "senseiver", "senseiver_v2"):
        raise Unavailable(f"{run.recipe.get('method')}: the upstream code is reached through its fail-closed adapter (component M05 / M06)")
    t0 = time.time()
    outp = Path(out)
    if (outp / "completion.json").exists():
        raise FileExistsError(f"{outp} holds a completed run; a run is never retrained in place")
    (outp / "checkpoints").mkdir(parents=True, exist_ok=True)
    recipe = dict(run.recipe)
    recipe.update(pol.to_task())
    recipe["protocol"] = pol.protocol
    pde = str(recipe["pde"])
    cfg = v2_config(recipe, data_root, repo_root)
    tr = cfg["training"]
    tr["num_workers"] = int(workers)
    tr["persistent_workers"] = workers > 0
    if epochs is not None:
        tr["epochs"] = int(epochs)
    if device == "cpu":
        tr["device"] = "cpu"
    train_ds, receipt = v2_split(cfg, recipe, "train")
    norm = None
    if pol.normaliser == "train_scalar":
        norm = train_scalar_stats(train_ds, pde)                # all training records (supp/v4norm.py:33-51)
        npath = outp / "normaliser.json"
        if npath.exists():                                      # a resumed run: the frozen statistics must not change
            if json.loads(npath.read_text(encoding="utf-8")) != json.loads(json.dumps(norm)):
                raise RuntimeError("V4NORM: the training-set statistics differ from the run's normaliser.json")
        else:
            write_once_json(npath, norm)
    parents_by_regime: dict[str, list[str]] = {}
    for md in train_ds.metadata:
        parents_by_regime.setdefault(str(md["regime"]), []).append(str(md["parent_id"]))
    keep_idx = list(range(len(train_ds)))
    if pol.train_size is not None and pol.train_size < len(train_ds):
        from ..revision.v2spec import nested_train
        per = int(pol.train_size) // 3
        allowed = {g: set(nested_train(pde, g, per)) for g in parents_by_regime}
        keep_idx = [k for k, md in enumerate(train_ds.metadata) if int(md["regime_sample_index"]) in allowed[str(md["regime"])]]
    if max_train:
        keep_idx = keep_idx[:int(max_train)]
    ds = subset_dataset(train_ds, keep_idx)
    ds.__class__ = _policy_dataset_class()
    mix = None
    if pol.kind == "mixture":
        pos = mixture_positions(pol.protocol, pde, parents_by_regime, keep=[str(md["parent_id"]) for md in ds.metadata])
        ds.layout_fn = layout_function(pol, pde, positions=pos)
        mix = mixture_receipt(pos, pol.protocol)
    elif pol.kind == "augmentation":
        ds.layout_fn = layout_function(pol, pde)
    else:
        apply_layout(ds, pol.protocol, pde=pde, rep=0)
    ds.fill = input_fill(pol, recipe, pde)
    if pol.noise is not None:
        if s_train is None:
            raise ValueError("P7_NOISE_SCALE: training noise needs the frozen s_train of the slice (bench.noise.read_noise_scale)")
        st, levels = float(s_train), tuple(pol.noise.levels)
        from .noise import p7_train_draw
        ds.noise_fn = lambda md, epoch, st=st, levels=levels: p7_train_draw(pde, str(md["sample_id"]), int(epoch), st, levels)
    if pol.param_channel:
        ds.extra_fn = parameter_channel(pde, pol.param_channel == "supplied")
    from torch.utils.data import DataLoader
    from ..dataset import collate_benchmark
    sampler = None
    if pol.records_per_epoch:
        sampler = PassSampler(len(ds), int(pol.records_per_epoch), int(run.seed))
        loader = DataLoader(ds, batch_size=int(tr["batch_size"]), sampler=sampler, num_workers=int(workers),
                            pin_memory=bool(tr.get("pin_memory", True)), persistent_workers=workers > 0, collate_fn=collate_benchmark)
    elif pol.epoch_dependent:
        sampler = EpochPairSampler(len(ds), shuffle=True)
        loader = DataLoader(ds, batch_size=min(int(tr["batch_size"]), len(ds)), sampler=sampler, num_workers=int(workers),
                            pin_memory=bool(tr.get("pin_memory", True)), persistent_workers=workers > 0, collate_fn=collate_benchmark)
    else:
        loader = _loader(ds, cfg, shuffle=True)
    resume = outp / "checkpoints/last.pt"
    resume = resume if resume.exists() and resume.stat().st_size > 0 else None
    frozen_load = T.load_checkpoint_payload
    if resume is not None:                                       # load on the CPU: exact resume on a GPU device (train_run.py:95-97)
        T.load_checkpoint_payload = lambda path, *, map_location="cpu": frozen_load(path, map_location="cpu")
    try:
        T.seed_everything(int(run.seed), True)
        model = build_model(recipe, cfg, norm={"mu": norm["mu"], "sigma": norm["sigma"]} if norm else None)
        tconf = _training_config(cfg, outp, resume)
        trainer = T.Trainer(model, tconf)
    finally:
        T.load_checkpoint_payload = frozen_load
    loss_mode = "relative_l2 (frozen recipe loss)"
    if pol.loss == "nmse":
        trainer.loss_fn = nmse_loss(norm["sigma"])
        loss_mode = "nmse (v4norm/1, sigma=%.6g)" % norm["sigma"]
    prefix = None
    if pol.prefix_pass:
        pe, rem = divmod(int(pol.prefix_pass) * len(ds), int(pol.records_per_epoch))
        if rem:
            raise ValueError("INVALID_CONTRACT: prefix_pass x N is not a whole number of epochs")
        prefix = (pe, f"prefix_pass{int(pol.prefix_pass)}.pt")
    status, error = "failed", None
    try:
        fit_epochs(trainer, loader, sampler, prefix=prefix)
        bs = int(tr["batch_size"])
        per_epoch = int(pol.records_per_epoch or len(ds))
        expected = math.ceil(per_epoch / bs) * int(tr["epochs"])
        hist = trainer.history
        ok = (len(hist) == int(tr["epochs"]) and trainer._optimizer_steps == expected and not trainer.health_events
              and all(math.isfinite(float(r["train_loss"])) for r in hist))
        status = "completed" if ok else "failed_gate"
    except RuntimeError as exc:                                  # training pathology: kept as a failure
        error = f"{type(exc).__name__}: {exc}"
        expected = None
    hist = trainer.history
    last = outp / "checkpoints/last.pt"
    rec = {"run": run.run_id, "status": status, "error": error, "epochs_done": len(hist), "epochs": int(tr["epochs"]),
           "optimizer_steps": trainer._optimizer_steps, "expected_optimizer_steps": expected,
           "final_train_loss": float(hist[-1]["train_loss"]) if hist else None, "train_records": len(ds), "train_receipt": receipt,
           "policy": pol.to_dict(), "mixture": mix, "normaliser": norm, "loss": loss_mode, "resumed": resume is not None,
           "smoke": bool(max_train or epochs), "checkpoint_sha256": _sha256_file(last) if last.exists() else None, "recipe": recipe,
           "cohort": run.cohort, "torch": torch.__version__, "device": torch.cuda.get_device_name(0) if device != "cpu" and torch.cuda.is_available() else "cpu",
           "reproduction": "path D (T4): not bit-identical across hardware or library versions", "seconds": round(time.time() - t0, 1)}
    write_once_json(outp / "history.json", _finite({"history": hist, "health_events": trainer.health_events,
                                                    "health_warnings": trainer.health_warnings}))
    write_once_json(outp / "completion.json", _finite(rec))
    return rec


def _finite(x):
    """JSON-safe copy: non-finite floats become None (a failed loss is reported, never written as NaN)."""
    if isinstance(x, Mapping):
        return {str(k): _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, np.generic):
        return _finite(x.item())
    return x


def fit_epochs(trainer, loader, sampler, *, prefix: tuple | None = None) -> str:
    """The epoch loop of supp/train.py:175-247 without the deadline / sync machinery: sampler.set_epoch, the frozen
    trainer's run_epoch, the history row, the scheduler step, the P6 prefix checkpoint and last.pt after every epoch."""
    for epoch in range(trainer.start_epoch, trainer.config.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        t0 = time.time()
        learning_rate = float(trainer.optimizer.param_groups[0]["lr"])
        train_loss = trainer.run_epoch(loader, training=True)
        if trainer.config.loss_spike_scope == "epoch":
            trainer._check_loss_spike(train_loss, epoch=epoch + 1)
        h = dict(trainer.last_epoch_health)
        row = {"epoch": epoch + 1, "train_loss": train_loss, "val_loss": train_loss, "train_data_loss": h["data_loss"],
               "train_physics_loss": h["physics_loss"], "val_data_loss": h["data_loss"], "val_physics_loss": h["physics_loss"],
               "learning_rate": learning_rate, "learning_rate_end": float(trainer.optimizer.param_groups[0]["lr"]),
               "throughput_samples_per_second": h["throughput_samples_per_second"], "peak_gpu_memory_bytes": h["peak_gpu_memory_bytes"],
               "preclip_gradient_norm_max": h["preclip_gradient_norm_max"], "preclip_gradient_norm_mean": h["preclip_gradient_norm_mean"],
               "postclip_gradient_norm_max": h["postclip_gradient_norm_max"], "amp_scale_min": h["amp_scale_min"],
               "amp_scale_max": h["amp_scale_max"], "output_std_ratio_min": h["output_std_ratio_min"],
               "gradient_warning_steps": h["gradient_warning_steps"], "validation_throughput_samples_per_second": 0.0,
               "pathology_event_count": len(trainer.health_events), "wall_seconds": None}
        trainer.history.append(row)
        if train_loss < trainer.best_metric:
            trainer.best_metric, trainer.stale_epochs = train_loss, 0
        else:
            trainer.stale_epochs += 1
        if trainer.scheduler is not None and not trainer._scheduler_steps_per_batch:
            trainer.scheduler.step()
        if prefix is not None and epoch + 1 == prefix[0]:
            trainer.save_checkpoint(prefix[1], epoch + 1)
        row["wall_seconds"] = round(time.time() - t0, 3)
        trainer.save_checkpoint("last.pt", epoch + 1)
    return "completed"


def _sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def describe() -> dict[str, Any]:
    return {"contract": POLICY_CONTRACT, "kinds": list(KINDS), "v2_mixtures": list(V2_MIXTURES), "old_mixtures": list(OLD_MIXTURES),
            "never_executed": dict(NEVER_EXECUTED), "modifiers": ["fill", "normaliser", "loss", "train_size", "records_per_epoch", "prefix_pass",
                                                                  "noise", "grid", "param_channel", "split"],
            "rules": {"h0_lr": "D-0005", "v2_dev_lr": "D-0025"}, "training": "reproduction path D over pdeobs.training.Trainer (T4)"}


__all__ = ["CAMPAIGN_SEED", "EpochPairSampler", "H0_LR_CANDIDATES", "H5_PARAMETER", "KINDS", "NEVER_EXECUTED", "OLD_MIXTURES", "P7_TRAIN_LEVELS",
           "PAPER_VIEWS", "PIV_MXR2", "POLICY_CONTRACT", "PassSampler", "PolicySpec", "RunSpec", "TrainNoise", "V2_DEV_LR_CANDIDATES",
           "V2_EPOCH_PROTOCOLS", "V2_MIXTURES", "cohort_of", "describe", "epoch_masks", "fit_epochs", "from_run_id", "from_task", "h0_lr_rule",
           "input_fill", "layout_function", "mixture_positions", "mixture_receipt", "nmse_loss", "old_mixture_mask", "old_mixture_positions",
           "paper_mask", "parameter_channel", "parse_run", "pass_schedule", "piv_mixture_cells", "policy", "recipe_of", "run_spec", "train",
           "train_noise_draw", "v2_dev_lr_rule"]
