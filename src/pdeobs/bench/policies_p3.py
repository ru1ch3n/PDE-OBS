"""The S-MIX5 nine-view training mixture ``mix:mixed_nine_views`` (component O03; cohort ``s_mix5``; study id
mixed-nine-views-20260925; the matched-budget mixed-pattern control of the paper, Appendix G), as a training-only policy
like the other ``mix:`` entries of :mod:`pdeobs.bench.policies`.

The rule (the study's own code path, ``pdeobs.dataset.BenchmarkDataset._spec_mask`` of release v0.2.1, byte-identical to
this repository's ``dataset.py`` / ``mask_specs.py``):
  spec       random_3pct(ratio=0.5) + random_3pct(ratio=0.65) + random_3pct(ratio=0.8) + block_missing(missing_fraction=0.49)
             + line_sensors(num_lines=76, orientation=both) + line_sensors(num_lines=64, orientation=horizontal)
             + line_sensors(num_lines=64, orientation=vertical) + boundary_sensors(width=19) + clustered_sensors(ratio=0.5):
             the nine frozen paper views, each exactly one component with the campaign arguments, weight 1
  component  per training record, fixed over the epochs: cycle position (regime_sample_index + offset) mod 9 with
             offset = derive_seed(20260804, "mask_mixture", <spec text>, pde, boundary, setting, regime)
  sensors    the mask of the chosen component with seed derive_seed(20260804, "mask", sample id, protocol): exactly the sensors
             the record has under that view's per-pattern row
  budget     the per-pattern row's recipe unchanged (only ``name`` and ``data.mask`` differ from the frozen base view
             random_50pct): fixed 500 epochs (pdeobs.fixed500-last-checkpoint/v7) or, for the poisson / ufno_2d row, the
             settings-v3 200-epoch budget adapter with its recorded training patch
  training   only: a mixture is never a test layout (the study scored the nine frozen views and extra views)
Training itself is not ported: the study ran the pinned one-setting v7 runner through tools/mixed_pattern_study (SCR); a
retrained row would be a reproduction (class T4), never an equivalence receipt.

Sources (read only; sha256 of the files read, line ranges):
  tools/mixed_pattern_study/mixed_builder.py  sha256 d5f0f06441bb6e83f4fe1aff5102242e295ace96d9990ba7968971b86a62d365 (CRLF,
      as committed; the study bundle pinned its deployed copy at 1a89248d4c127c1d94377107baa39897db57e7e8606d27ec744dccb1f67ce888,
      plan.json bundle_pins)  study fields 17-23, mixture assertions 28-32, accepts 41-42, components_match_views 45-52,
      build_experiment_config (mixture branch) 58-68
  tools/mixed_pattern_study/mixed_train.py  sha256 3b374d5ba5cb7da0e9bc6085d0f1841f58654ba5854b51a457c6fc86d6866fd0 (CRLF)
      protocols 1-11, 18-19; assignment 95-126; audit diff and allowed keys 142-156
  src/pdeobs/mask_specs.py  sha256 5b32812b8c542fd2a32c5eca3b65fe804f96a019a69105445b5a404c850dd46b (= release_mask_specs_sha256 of
      study-authorization.json)  MaskComponent 198-286, MaskSpec.cycle 300-305, canonical_text 311-312, select 323-329,
      parse_mask_spec 428-456
  src/pdeobs/dataset.py  sha256 2bdae0ae7977a19a980831318bacecb923ddc91da0fe1c4ba9d790693ebd88ed (= release_dataset_sha256)
      _mask spec dispatch 215-216, _spec_mask 233-296
  results/mixed_pattern_study/receipts/<row>/study-authorization.json, study-protocol.json, stage-audit.json (the stored
      spec, mask seed, base view, protocols, rows, per-regime component counts, the study config and its diff)
The selection, the seeds and the masks are computed by the package functions above (reused, not copied).
"""
from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

KEY = "mix:mixed_nine_views"
COMPONENT = "O03"
COHORT = "s_mix5"
STUDY_ID = "mixed-nine-views-20260925"
TRAINING_VIEW = "mixed_nine_views"
BASE_VIEW = "random_50pct"
MASK_SEED = 20260804
MASK_SPEC = ("random_3pct(ratio=0.5) + random_3pct(ratio=0.65) + random_3pct(ratio=0.8) + block_missing(missing_fraction=0.49) + "
             "line_sensors(num_lines=76, orientation=both) + line_sensors(num_lines=64, orientation=horizontal) + "
             "line_sensors(num_lines=64, orientation=vertical) + boundary_sensors(width=19) + clustered_sensors(ratio=0.5)")
BASE_VIEW_MASK = {"protocol": "random_3pct", "ratio": 0.5}                   # campaign views.random_50pct.mask
CONTRACT = "pdeobs.mask-spec mixture (release v0.2.1 dataset.py / mask_specs.py)"
FIXED500 = "pdeobs.fixed500-last-checkpoint/v7"                              # mixed_train.py:18
SETTINGS_V3 = "pdeobs.max200-min120-then-train-data-patience10/20260920"     # mixed_train.py:19 (budget200.PROTOCOL)
PROTOCOLS = {FIXED500: {"adapter": "mixed_train.py", "early_stopping": False, "epochs": 500, "trainer": "production"},
             SETTINGS_V3: {"adapter": "mixed_train.py over budget200.py", "early_stopping": "train_data_loss patience 10 after epoch 120",
                           "epochs": 200, "trainer": "budget200 BudgetTrainer (T2, byte-identical)"}}   # study-authorization.json "protocols"
# the study rows (study-authorization.json of the two waves; helmholtz/gnot was still running when the study summary was written)
ROWS = (
    {"identity": "navier_stokes/ufno_2d/mixed_nine_views", "protocol": FIXED500, "epochs": 500, "training_patch": {}},
    {"identity": "poisson/ufno_2d/mixed_nine_views", "protocol": SETTINGS_V3, "epochs": 200,
     "training_patch": {"learning_rate": {"from": 0.001, "to": 0.0005}, "scheduler": {"from": "step", "to": "one_cycle"}}},
    {"identity": "helmholtz/deeponet/mixed_nine_views", "protocol": FIXED500, "epochs": 500, "training_patch": {}},
    {"identity": "heat/deeponet/mixed_nine_views", "protocol": FIXED500, "epochs": 500, "training_patch": {}},
    {"identity": "helmholtz/fno/mixed_nine_views", "protocol": FIXED500, "epochs": 500, "training_patch": {}},
    {"identity": "helmholtz/gnot/mixed_nine_views", "protocol": FIXED500, "epochs": 500, "training_patch": {}, "state": "pending in the study summary"},
)
SOURCES = {
    "tools/mixed_pattern_study/mixed_builder.py": {"sha256": "d5f0f06441bb6e83f4fe1aff5102242e295ace96d9990ba7968971b86a62d365",
                                                   "bundle_pin_sha256": "1a89248d4c127c1d94377107baa39897db57e7e8606d27ec744dccb1f67ce888",
                                                   "lines": "17-23, 28-32, 41-42, 45-52, 58-68"},
    "tools/mixed_pattern_study/mixed_train.py": {"sha256": "3b374d5ba5cb7da0e9bc6085d0f1841f58654ba5854b51a457c6fc86d6866fd0",
                                                 "bundle_pin_sha256": "ebd4bc8e900fed7db84a6e259260da2e2b9ee2eebe233a7e2aabc1ed37f7dc35",
                                                 "lines": "1-11, 18-19, 95-126, 142-156"},
    "src/pdeobs/mask_specs.py": {"sha256": "5b32812b8c542fd2a32c5eca3b65fe804f96a019a69105445b5a404c850dd46b", "lines": "198-286, 300-312, 323-329, 428-456"},
    "src/pdeobs/dataset.py": {"sha256": "2bdae0ae7977a19a980831318bacecb923ddc91da0fe1c4ba9d790693ebd88ed", "lines": "215-216, 233-296"},
}


# ---------------------------------------------------------------------------------------------------------------- the spec
def spec():
    """The parsed nine-view mixture (pdeobs.mask_specs.parse_mask_spec) with the study's assertions (mixed_builder.py:28-32):
    the canonical text equals the stored spec, it is a mixture of nine components, every weight is 1."""
    from ..mask_specs import parse_mask_spec
    parsed = parse_mask_spec(MASK_SPEC)
    if parsed.canonical_text() != MASK_SPEC or not parsed.is_mixture or len(parsed.components) != 9:
        raise RuntimeError("the nine-view mixture spec does not parse back to the stored text (mask_specs changed?)")
    if not all(c.weight == 1 for c in parsed.components):
        raise RuntimeError("every component of the nine-view mixture has weight 1")
    return parsed


def components_match_views(campaign_views: Mapping[str, Any] | None = None) -> dict[str, str]:
    """mixed_builder.py:45-52: each of the nine frozen views is exactly one mixture component (same protocol, same
    arguments). ``campaign_views``: the ``views`` section of a campaign config (default: this repository's
    configs/campaign/all_pde_one_setting_10method_9x9.yaml). Returns {component base id: view name}."""
    from ..one_setting import VIEW_ORDER
    if campaign_views is None:
        import yaml
        from .data import repo_root_default
        path = repo_root_default() / "configs/campaign/all_pde_one_setting_10method_9x9.yaml"
        campaign_views = yaml.safe_load(path.read_text(encoding="utf-8"))["views"]
    parsed = spec()
    wanted = {name: dict(campaign_views[name]["mask"]) for name in VIEW_ORDER}
    have = [dict(protocol=c.protocol, **dict(c.kwargs)) for c in parsed.components]
    out = {}
    for name, mask in wanted.items():
        if have.count(mask) != 1:
            raise RuntimeError("view %s (%s) is not exactly one mixture component" % (name, mask))
        out[parsed.components[have.index(mask)].base_id] = name
    if len(have) != len(wanted):
        raise RuntimeError("the mixture has %d components for %d views" % (len(have), len(wanted)))
    return out


def select_component(stratum: Sequence[Any], position: int, *, mask_seed: int = MASK_SEED) -> dict[str, Any]:
    """The component of one training record (pdeobs.mask_specs.MaskSpec.select, mask_specs.py:323-329): cycle position
    (position + offset) mod 9, offset = derive_seed(mask_seed, "mask_mixture", spec text, *stratum)."""
    parsed = spec()
    index, selection_seed, cycle_position = parsed.select(mask_seed=int(mask_seed), stratum=tuple(stratum), position=int(position))
    comp = parsed.components[index]
    return {"index": int(index), "selection_seed": int(selection_seed), "cycle_position": int(cycle_position), "component_id": comp.base_id,
            "component": comp.canonical_text(), "protocol": comp.protocol}


def _position(metadata: Mapping[str, Any], dataset_index: int | None) -> int:
    """dataset.py:254-257: regime_sample_index, else the record's index in the dataset."""
    try:
        return int(metadata.get("regime_sample_index", dataset_index))
    except (TypeError, ValueError):
        if dataset_index is None:
            raise ValueError("a record without regime_sample_index needs its dataset index")
        return int(dataset_index)


def stratum_of(metadata: Mapping[str, Any]) -> tuple:
    """dataset.py:258-263: (pde, boundary, setting, regime) of the record metadata."""
    return (metadata.get("pde", ""), metadata.get("boundary", ""), metadata.get("setting", ""), metadata.get("regime", ""))


def training_mask(metadata: Mapping[str, Any], *, shape: Sequence[int] = (128, 128), dataset_index: int | None = None,
                  mask_seed: int = MASK_SEED) -> tuple[np.ndarray, dict[str, Any]]:
    """The mask of one training record under the mixture (dataset.py:233-296, the ``_spec_mask`` path of a mixture spec),
    with the metadata entries the dataset sets (mask_policy, mask_spec, mask_view_id, mask_component_id, ...). The epoch
    plays no part: the mixture is fixed per record."""
    from ..schema import derive_seed
    parsed = spec()
    position = _position(metadata, dataset_index)
    stratum = stratum_of(metadata)
    index, selection_seed, cycle_position = parsed.select(mask_seed=int(mask_seed), stratum=stratum, position=position)
    component = parsed.components[index]
    spatial = tuple(int(x) for x in shape)
    info: dict[str, Any] = {"mask_policy": "mixture", "mask_spec": parsed.canonical_text(), "mask_view_id": parsed.view_id,
                            "mask_component_id": component.base_id, "mask_component": component.canonical_text(),
                            "mask_mixture_selection_seed": int(selection_seed), "mask_mixture_stratum_position": int(position),
                            "mask_mixture_selection_index": int(cycle_position),
                            "mask_mixture_candidates": [parsed.components[i].base_id for i in parsed.cycle]}
    if component.protocol == "full":
        mask = np.ones(spatial, dtype=bool)
        info.update(mask_id="full", mask_seed=None)
    else:
        seed = derive_seed(int(mask_seed), "mask", metadata.get("sample_id", metadata.get("seed", 0)), component.protocol)
        mask = component.generate(spatial, seed)
        info.update(mask_id=component.protocol, mask_seed=int(seed))
    info["observation_count"] = int(np.count_nonzero(mask))
    info["observation_ratio"] = float(np.mean(mask))
    return np.asarray(mask, dtype=bool), info


def epoch_masks(metadata: Sequence[Mapping[str, Any]], epoch: int = 0, *, shape: Sequence[int] = (128, 128),
                dataset_indices: Sequence[int] | None = None, mask_seed: int = MASK_SEED) -> np.ndarray:
    """(N, H, W) bool training masks of the records at an epoch (the same at every epoch)."""
    idx = list(dataset_indices) if dataset_indices is not None else list(range(len(metadata)))
    out = [training_mask(md, shape=shape, dataset_index=i, mask_seed=mask_seed)[0] for md, i in zip(metadata, idx)]
    return np.stack(out) if out else np.zeros((0,) + tuple(int(x) for x in shape), dtype=bool)


def mask_block(metadata: Sequence[Mapping[str, Any]], *, shape: Sequence[int] = (128, 128), epoch: int = 0,
               dataset_indices: Sequence[int] | None = None, mask_seed: int = MASK_SEED):
    """The masks as a :class:`pdeobs.bench.MaskBlock` (records are their own parents: paper data)."""
    from .observe import MaskBlock, ObservationSpec
    idx = list(dataset_indices) if dataset_indices is not None else list(range(len(metadata)))
    masks, info = [], []
    for md, i in zip(metadata, idx):
        m, inf = training_mask(md, shape=shape, dataset_index=i, mask_seed=mask_seed)
        masks.append(m)
        info.append(inf)
    ids = [str(md.get("sample_id")) for md in metadata]
    arr = np.stack(masks) if masks else np.zeros((0,) + tuple(int(x) for x in shape), dtype=bool)
    return MaskBlock(masks=arr, record_ids=ids, parent_ids=list(ids), info=info,
                     spec=ObservationSpec("mix", TRAINING_VIEW, {"mask_seed": int(mask_seed)}, CONTRACT), epoch=int(epoch))


def assignment(metadata: Sequence[Mapping[str, Any]], train: Sequence[int], *, mask_seed: int = MASK_SEED) -> dict[str, Any]:
    """mixed_train.py:95-126 (the mixture branch; metadata only, no field, no test record): the component counts of the
    training records per regime and in total, keyed by component base id, as the stored stage-audit.json
    ``mask_assignment`` (per_regime, total, training_records, records_without_regime_sample_index). ``train`` = the
    positions of the training records in ``metadata`` (stable_split); a record without regime_sample_index takes its rank in
    ``train``, as the study audit did."""
    parsed = spec()
    counts: dict[str, dict[str, int]] = {}
    without_key = 0
    for k, pos in enumerate(train):
        md = metadata[int(pos)]
        if "regime_sample_index" not in md:
            without_key += 1
        try:
            position = int(md.get("regime_sample_index", k))
        except (TypeError, ValueError):
            position = int(k)
        stratum = (md.get("pde", ""), md.get("boundary", ""), md.get("setting", ""), md.get("regime", ""))
        index, _seed, _cycle = parsed.select(mask_seed=int(mask_seed), stratum=stratum, position=position)
        regime = counts.setdefault(str(md.get("regime")), {})
        regime[parsed.components[index].base_id] = regime.get(parsed.components[index].base_id, 0) + 1
    total: dict[str, int] = {}
    for regime in counts.values():
        for cid, n in regime.items():
            total[cid] = total.get(cid, 0) + n
    return {"per_regime": counts, "total": total, "training_records": len(train), "records_without_regime_sample_index": without_key,
            "field_records_touched": 0, "test_records_touched": 0}


# ---------------------------------------------------------------------------------------------------------------- the study config
def study_config(base_config: Mapping[str, Any], *, pde: str, method: str, epochs: int,
                 base_mask: Mapping[str, Any] = BASE_VIEW_MASK) -> dict[str, Any]:
    """mixed_builder.py:61-68: the study row's config from the frozen builder's config of the base view random_50pct: only
    ``name`` and ``data.mask`` change (the mask to {"protocol": <spec>}). The base is checked as the study checked it (its
    name and its mask). Returns a new dict (the base is not modified)."""
    config = copy.deepcopy(dict(base_config))
    want = "v7-%s-%s-%s-%depoch" % (pde, method, BASE_VIEW, int(epochs))
    if config.get("name") != want:
        raise ValueError("the base config is not the frozen %s row (name %r, expected %r)" % (BASE_VIEW, config.get("name"), want))
    if dict(config["data"]["mask"]) != dict(base_mask):
        raise ValueError("the base config's mask %r is not the %s mask %r" % (config["data"]["mask"], BASE_VIEW, dict(base_mask)))
    config["name"] = "v7-%s-%s-%s-%depoch" % (pde, method, TRAINING_VIEW, int(epochs))
    config["data"]["mask"] = {"protocol": MASK_SPEC}
    return config


def config_diff(study: Mapping[str, Any], base: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """mixed_train.py:142-151: the keys where the study config differs from the frozen base-view config (data.mask compared
    as a whole), as {dotted key: {"frozen": base value, "study": study value}}."""
    diff: dict[str, dict[str, Any]] = {}

    def walk(a, b, prefix):
        for key in sorted(set(a) | set(b)):
            x, y = a.get(key), b.get(key)
            if isinstance(x, dict) and isinstance(y, dict) and prefix + key != "data.mask":
                walk(x, y, prefix + key + ".")
            elif x != y:
                diff[prefix + key] = dict(frozen=y, study=x)
    walk(dict(study), dict(base), "")
    return diff


def check_study_config(study: Mapping[str, Any], base: Mapping[str, Any], *, training_patch: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """mixed_train.py:152-156: the study config may differ from the frozen base config only in name, data.mask,
    training.epochs and the row's recorded training patch (each patch entry exactly {from, to})."""
    diff = config_diff(study, base)
    patch = dict(training_patch or {})
    allowed = {"name", "data.mask", "training.epochs"} | {"training." + k for k in patch}
    extra = sorted(set(diff) - allowed)
    patch_ok = {k: diff.get("training." + k) == dict(frozen=v["from"], study=v["to"]) for k, v in patch.items()}
    return {"diff": diff, "unexpected_keys": extra, "patch_matches": patch_ok, "pass": not extra and all(patch_ok.values())}


# ---------------------------------------------------------------------------------------------------------------- the policy object
@dataclass(frozen=True)
class NineViewMixture:
    """The training policy ``mix:mixed_nine_views`` (training only): its spec, seed rule, base view, protocols and rows."""

    key: str = KEY
    kind: str = "mixture"
    spec_text: str = MASK_SPEC
    mask_seed: int = MASK_SEED
    base_view: str = BASE_VIEW
    study_id: str = STUDY_ID
    cohort: str = COHORT
    component: str = COMPONENT
    protocols: Mapping[str, Any] = field(default_factory=lambda: dict(PROTOCOLS))
    rows: tuple = ROWS

    @property
    def training_only(self) -> bool:
        return True

    @property
    def epoch_dependent(self) -> bool:
        return False

    def masks(self, metadata: Sequence[Mapping[str, Any]], epoch: int = 0, **kw: Any) -> np.ndarray:
        return epoch_masks(metadata, epoch, mask_seed=self.mask_seed, **kw)

    def as_test_input(self, *_: Any, **__: Any):
        from .inputs import BenchContractError
        raise BenchContractError("%s is a training mixture; test inputs use the nine frozen views (paper:R50 ...) or other test layouts" % self.key)

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "kind": self.kind, "component": self.component, "cohort": self.cohort, "study_id": self.study_id,
                "spec": self.spec_text, "mask_seed": int(self.mask_seed), "base_view": self.base_view, "training_only": True,
                "epoch_dependent": False, "protocols": dict(self.protocols), "rows": [dict(r) for r in self.rows],
                "rule": {"component": "(regime_sample_index + derive_seed(mask_seed, 'mask_mixture', spec, pde, boundary, setting, regime)) mod 9",
                         "sensors": "derive_seed(mask_seed, 'mask', sample id, protocol): the record's per-pattern sensors",
                         "budget": "the per-pattern row's recipe; only name and data.mask differ from the frozen random_50pct row"},
                "training": "tools/mixed_pattern_study (pinned one-setting v7 runner): not ported; a retrained row is class T4",
                "contract": CONTRACT, "sources": dict(SOURCES)}


def policy() -> NineViewMixture:
    return NineViewMixture()


def describe() -> dict[str, Any]:
    return policy().to_dict()


__all__ = ["BASE_VIEW", "BASE_VIEW_MASK", "COHORT", "COMPONENT", "CONTRACT", "FIXED500", "KEY", "MASK_SEED", "MASK_SPEC", "NineViewMixture",
           "PROTOCOLS", "ROWS", "SETTINGS_V3", "SOURCES", "STUDY_ID", "TRAINING_VIEW", "assignment", "check_study_config", "components_match_views",
           "config_diff", "describe", "epoch_masks", "mask_block", "policy", "select_component", "spec", "stratum_of", "study_config",
           "training_mask"]
