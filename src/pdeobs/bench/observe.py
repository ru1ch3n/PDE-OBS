"""Observation operators of :mod:`pdeobs.bench`: one ``ObservationSpec`` for every namespace, masks and perturbations.

Namespaces
  paper, general, custom, stored   the existing :mod:`pdeobs.api` namespaces, wrapped losslessly (``from_api`` / ``to_api``
                                   keep the api ``observation_id``); their masks come from the dataset's mask bank, so they
                                   are drawn through :func:`pdeobs.bench.inputs.inputs` on a record set
  v2                               V2 layouts of :mod:`pdeobs.revision.v2masks` (contract ``pdeobs.rev8k.v2.masks/1``):
                                   U<K> / C<K> / L<K> / G<K> per parent and replicate, coherent shifts GT<d><x|y>_K<K>,
                                   within-bin jitter GJ<r>_K<K>_r<q> (fixed realization, shared by every parent)
  v2aug                            GJ<r>_K<K> training augmentation (a fresh jitter per parent and epoch)
  mix                              V2 mixtures MXR3_K256 / MXR6_K256_K1024 / MXR2_K256 (one component per record and epoch);
                                   old_MXR3 / old_MXF3 / old_MXC3 / old_MXC2 (positions and component here; the masks are
                                   :func:`pdeobs.bench.policies.old_mixture_mask`); ks_MXR3 (the KS training mixture, phase 2);
                                   mixed_nine_views (the S-MIX5 nine-view training mixture, phase 3: the masks are
                                   :func:`pdeobs.bench.policies_p3.mask_block` of the record metadata)
  piv                              RealPDEBench PIV layouts U<K> / C<K> / G<K> inside the frozen support
                                   (:func:`pdeobs.measurements.realpdebench.layout_cells`); XW256: :mod:`pdeobs.measurements.regions`
  ks1d                             KS 1-D layouts KU64 / KL64 / KC64 / KU32 / KU96 (phase 2: :mod:`pdeobs.bench.forecast.ks1d`;
                                   masks are (N, 128) on the grid kind grid:periodic_1d)

Masks are computed from identities only (pde, parent id, replicate, epoch, grid): no field value is read here.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .catalog import Unavailable
from .keys import BenchKeyError

V2_NAMESPACES = ("v2", "v2aug", "mix")
API_NAMESPACES = ("paper", "general", "custom", "stored")
NAMESPACES = API_NAMESPACES + V2_NAMESPACES + ("piv", "ks1d")
_SINGLE = re.compile(r"^([UCLG])(\d+)$")
_GT = re.compile(r"^GT(\d)([XY])_K(\d+)$")
_GJ = re.compile(r"^GJ(\d)_K(\d+)(?:_R(\d+))?$")
OLD_MIXTURES = ("MXR3", "MXF3", "MXC3", "MXC2")


@dataclass(frozen=True)
class NoiseSpec:
    """Gaussian noise on the visible input values: sd = level x s_train (see :mod:`pdeobs.bench.noise`)."""

    level: float
    realization: int = 0
    rule: str = "n2"                  # n2: h64("n2_test_noise", ...); p7: h64("p7_test_noise", ...)
    s_train: float | None = None
    scale_record: str | None = None   # file sha256 / path of the frozen s_train record
    where: str = "visible_inputs_only"

    def to_dict(self) -> dict[str, Any]:
        return {"level": float(self.level), "realization": int(self.realization), "rule": self.rule, "s_train": self.s_train,
                "scale_record": self.scale_record, "where": self.where}


@dataclass(frozen=True)
class ThinSpec:
    """Thinning of the acquired layout ``source_view`` to ``count`` sites, draw ``draw`` (reb.thin rule)."""

    source_view: str
    count: int
    draw: int
    dataset: str

    def to_dict(self) -> dict[str, Any]:
        return {"source_view": self.source_view, "count": int(self.count), "draw": int(self.draw), "dataset": self.dataset}


@dataclass(frozen=True)
class PerturbationSpec:
    noise: NoiseSpec | None = None
    thinning: ThinSpec | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"noise": None if self.noise is None else self.noise.to_dict(),
                "thinning": None if self.thinning is None else self.thinning.to_dict()}


@dataclass(frozen=True)
class ObservationSpec:
    """A bench observation operator. ``name`` is the label as the stored campaign files spell it (``C256``,
    ``GJ2_K256_r1``, ``MXR3_K256``, ``R50``); ``params`` holds the replicate and other options."""

    namespace: str
    name: str
    params: Mapping[str, Any] = field(default_factory=dict)
    contract: str = ""
    api_spec: Any = None

    @property
    def key(self) -> str:
        return f"{self.namespace}:{self.name}"

    @property
    def observation_id(self) -> str:
        if self.api_spec is not None:
            return self.api_spec.observation_id
        payload = json.dumps({"namespace": self.namespace, "name": self.name, "params": dict(self.params), "contract": self.contract},
                             sort_keys=True, default=str)
        return f"{self.namespace}:{self.name}:{hashlib.sha256(payload.encode()).hexdigest()[:12]}"

    @property
    def training_only(self) -> bool:
        return self.namespace in ("v2aug", "mix")

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "namespace": self.namespace, "name": self.name, "params": dict(self.params), "contract": self.contract,
                "observation_id": self.observation_id}

    def to_api(self):
        """The :class:`pdeobs.api.ObservationSpec` of a paper / general / custom / stored operator (lossless)."""
        if self.api_spec is None:
            raise ValueError(f"{self.key} has no pdeobs.api equivalent (bench namespace {self.namespace!r})")
        return self.api_spec

    @classmethod
    def from_api(cls, spec) -> "ObservationSpec":
        from ..api.observation import ObservationSpec as ApiSpec
        if not isinstance(spec, ApiSpec):
            raise TypeError("from_api takes a pdeobs.api.ObservationSpec")
        return cls(namespace=spec.namespace, name=spec.label or spec.name, params=dict(spec.params), contract=spec.version, api_spec=spec)


def _v2_name(label: str) -> str:
    """Campaign spelling of a V2 / N3 label from any case: c256 -> C256, gt1x_k256 -> GT1x_K256, gj2_k256_r1 -> GJ2_K256_r1."""
    up = label.strip().upper()
    m = _SINGLE.match(up)
    if m:
        return f"{m.group(1)}{int(m.group(2))}"
    m = _GT.match(up)
    if m:
        return f"GT{m.group(1)}{m.group(2).lower()}_K{int(m.group(3))}"
    m = _GJ.match(up)
    if m:
        return f"GJ{m.group(1)}_K{int(m.group(2))}" + ("" if m.group(3) is None else f"_r{int(m.group(3))}")
    raise BenchKeyError(f"{label!r} is not a V2 layout (U<K>, C<K>, L<K>, G<K>, GT<d><x|y>_K<K>, GJ<r>_K<K>_r<q>)")


def observation(key: str, **params: Any) -> ObservationSpec:
    """Build an observation operator from a ``namespace:label`` key, e.g. ``observation("v2:C256", rep=0)``,
    ``observation("paper:R50")``, ``observation("mix:MXR3_K256")``, ``observation("piv:U256")``."""
    from ..revision import v2masks as VM
    if isinstance(key, ObservationSpec):
        if params:
            raise ValueError("cannot modify a resolved ObservationSpec; build a new one")
        return key
    text = str(key).strip()
    if ":" not in text:
        raise BenchKeyError(f"{key!r}: an observation key is 'namespace:label' (namespaces: {', '.join(NAMESPACES)})")
    ns, label = text.split(":", 1)
    ns = ns.strip().lower()
    if ns in API_NAMESPACES:
        from ..api.observation import make_observation
        from ..api import specs as S
        if ns == "paper":
            lab = {k.lower(): k for k in S.PAPER_VIEW_LABELS}.get(label.strip().lower(), label.strip())
            return ObservationSpec.from_api(make_observation(lab, namespace="paper", **params))
        if ns == "stored":
            return ObservationSpec.from_api(make_observation("stored", **params))
        return ObservationSpec.from_api(make_observation(label.strip(), namespace=ns, **params))
    if ns == "ks1d":
        # phase 2, part B (component O13): the KS layouts of bench.forecast.ks1d (draw 0 = the evaluation masks)
        from .forecast import ks1d
        draw = int(params.pop("draw", 0))
        if params:
            raise ValueError(f"KS layouts take only draw, not {sorted(params)}")
        return ks1d.observation(text, draw=draw)
    if ns == "piv":
        name = label.strip().upper()
        if name == "XW256":
            raise Unavailable(f"{key}: the XW256 near-wake layout needs the exclusion region E: use pdeobs.measurements.regions "
                              "(xw_cells / xw_inputs / view_cells; component O12)")
        from ..measurements.realpdebench import parse_view
        parse_view(name)
        rep = int(params.pop("rep", 0))
        if params:
            raise ValueError(f"piv layouts take only rep, not {sorted(params)}")
        return ObservationSpec("piv", name, {"rep": rep}, "REV-REAL layout rule (pdeobs.measurements.realpdebench.layout_cells)")
    if ns == "mix":
        up = label.strip().upper()
        if up == "KS_MXR3":
            # phase 2, part B (component O13): the KS training mixture of bench.forecast.ks1d (training only)
            from .forecast import ks1d
            if params:
                raise ValueError("a mixture takes no parameters; its epoch is given to masks()")
            return ks1d.observation(text)
        if up == "MIXED_NINE_VIEWS":
            # phase 3, part B (component O03): the S-MIX5 nine-view training mixture of bench.policies_p3 (training only)
            from . import policies_p3
            if params:
                raise ValueError("a mixture takes no parameters; the component of a record is fixed by its metadata")
            return ObservationSpec("mix", "mixed_nine_views", {}, policies_p3.CONTRACT)
        if up.startswith("OLD_"):
            proto = up[4:]
            if proto not in OLD_MIXTURES:
                raise BenchKeyError(f"{key!r}: old-data mixtures are {['old_' + p for p in OLD_MIXTURES]}")
            return ObservationSpec("mix", f"old_{proto}", {"protocol": proto}, "rev8k-contracts-D0001-v1")
        if up not in VM.MIXTURES:
            raise BenchKeyError(f"{key!r}: V2 mixtures are {sorted(VM.MIXTURES)} (old-data mixtures: mix:old_MXR3 ...)")
        if params:
            raise ValueError("a mixture takes no parameters; its epoch and positions are given to masks()")
        return ObservationSpec("mix", up, {}, VM.MASK_CONTRACT)
    if ns in ("v2", "v2aug"):
        name = _v2_name(label)
        rep = int(params.pop("rep", 0))
        if params:
            raise ValueError(f"V2 layouts take only rep, not {sorted(params)}")
        if VM.N3_PROTO.match(name):
            fixed = "_r" in name or name.startswith("GT")
            if ns == "v2" and not fixed:
                raise BenchKeyError(f"{key!r}: GJ<r>_K<K> without a realization is a training augmentation; use v2aug:{name}")
            if ns == "v2aug" and fixed:
                raise BenchKeyError(f"{key!r}: v2aug holds the per-epoch jitter only (GJ<r>_K<K>); fixed layouts are v2:")
            if rep:
                raise ValueError(f"{name}: grid layouts have no per-parent replicate")
            return ObservationSpec(ns, name, {"rep": 0}, VM.MASK_CONTRACT)
        if ns == "v2aug":
            raise BenchKeyError(f"{key!r}: v2aug holds the per-epoch jitter only")
        return ObservationSpec("v2", name, {"rep": rep}, VM.MASK_CONTRACT)
    raise BenchKeyError(f"unknown observation namespace {ns!r}; namespaces: {', '.join(NAMESPACES)}")


def perturb(spec: ObservationSpec, *, noise: NoiseSpec | None = None, thinning: ThinSpec | None = None) -> tuple[ObservationSpec, PerturbationSpec]:
    if spec.training_only and noise is not None:
        raise ValueError("test noise applies to evaluation layouts, not to a training mixture or augmentation")
    return spec, PerturbationSpec(noise=noise, thinning=thinning)


@dataclass
class MaskBlock:
    """Masks of N records: ``masks`` (N, H, W) bool, the record and parent ids, per-record info and digests."""

    masks: np.ndarray
    record_ids: list[str]
    parent_ids: list[str]
    info: list[dict[str, Any]]
    spec: ObservationSpec
    epoch: int = 0

    @property
    def digests(self) -> list[str]:
        from ..revision.v2masks import mask_digest
        return [mask_digest(m) for m in self.masks]

    @property
    def block_digest(self) -> str:
        h = hashlib.sha256()
        for rid, d in sorted(zip(self.record_ids, self.digests)):
            h.update(f"{rid}:{d}\n".encode())
        return h.hexdigest()

    @property
    def counts(self) -> np.ndarray:
        return self.masks.reshape(len(self.masks), -1).sum(1)

    def summary(self) -> dict[str, Any]:
        k = self.counts
        return {"observation": self.spec.to_dict(), "records": len(self.record_ids), "grid": list(self.masks.shape[1:]),
                "epoch": int(self.epoch), "count": {"min": int(k.min()), "max": int(k.max())} if len(k) else None,
                "block_digest": self.block_digest}

    def save(self, path) -> None:
        from pathlib import Path
        target = Path(path)
        if target.exists():
            raise FileExistsError(f"refusing to overwrite {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, masks=self.masks, record_id=np.asarray(self.record_ids, dtype=str),
                            parent_id=np.asarray(self.parent_ids, dtype=str), digests=np.asarray(self.digests, dtype=str),
                            schema=np.asarray(json.dumps({"schema_version": "pdeobs-bench-masks/1", **self.summary()}, default=str)))


def masks(spec: ObservationSpec | str, *, pde: str, parents: Sequence[str], record_ids: Sequence[str] | None = None, n: int = 128,
          epoch: int = 0, regimes: Mapping[str, str] | None = None, positions: Mapping[str, int] | None = None,
          support: np.ndarray | None = None) -> MaskBlock:
    """Masks of the given records from identities only.

    ``parents``      parent id of every record (V2: the layout belongs to the parent, shared by its three ell records)
    ``record_ids``   record ids (default: the parent ids); PIV: the record key ``<run>/<frame>``
    ``regimes``      mixtures: {parent id: regime} of the WHOLE current training list (the mixture rank is computed over it)
    ``positions``    mixtures: an explicit {parent id: j} (e.g. the positions a nested subset keeps from the full list)
    ``support``      PIV: the frozen (H, W) scoring support V
    """
    from ..revision import v2masks as VM
    spec = observation(spec) if isinstance(spec, str) else spec
    parents = [str(p) for p in parents]
    rids = parents if record_ids is None else [str(r) for r in record_ids]
    if len(rids) != len(parents):
        raise ValueError("record_ids and parents must have the same length")
    out, info = [], []
    if spec.namespace in API_NAMESPACES:
        raise ValueError(f"{spec.key}: paper / general / custom / stored masks come from the dataset's mask bank; "
                         "use pdeobs.bench.inputs.inputs(records, spec) on a record set")
    if spec.namespace == "ks1d" or (spec.namespace == "mix" and spec.name == "ks_MXR3"):
        # phase 2, part B: 1-D masks (N, 128) of bench.forecast.ks1d; a KS record is its own parent (the mixture rank is taken
        # over the given list, which must be the whole training list)
        from .forecast import ks1d
        if record_ids is not None and [str(r) for r in record_ids] != parents:
            raise ValueError("KS records are their own parents: record_ids must equal parents")
        return ks1d.mask_block(spec, parents, epoch=int(epoch))
    if spec.namespace == "piv":
        from ..measurements.layouts import availability
        from ..measurements.realpdebench import layout_cells
        if support is None:
            raise ValueError("PIV layouts need the frozen scoring support (H, W)")
        sup = np.asarray(support, dtype=bool)
        cells = [layout_cells(spec.name, k, sup, int(spec.params.get("rep", 0))) for k in rids]
        arr = availability(cells, sup.shape)
        return MaskBlock(np.asarray(arr, dtype=bool), rids, parents, [{"mask_id": f"piv:{spec.name}:rep{spec.params.get('rep', 0)}"}] * len(rids),
                         spec, int(epoch))
    if spec.namespace == "mix" and spec.name == "mixed_nine_views":
        raise Unavailable(f"{spec.key}: the S-MIX5 component of a record needs its pde / boundary / setting / regime / "
                          "regime_sample_index, not a parent id: use pdeobs.bench.policies_p3.mask_block(metadata) (training only; "
                          "component O03)")
    if spec.namespace == "mix" and spec.name.startswith("old_"):
        raise Unavailable(f"{spec.key}: old-data mixture masks are drawn by the paper mask factories per record id (not per parent): "
                          "use pdeobs.bench.policies.old_mixture_mask (MXR3 / MXF3 / MXC3; MXC2 was never executed); positions and "
                          "components: old_mixture_positions / old_mixture_component")
    if spec.namespace == "mix":
        if positions is None:
            if regimes is None:
                raise ValueError(f"{spec.key}: a mixture needs regimes of the whole training list (or explicit positions)")
            by: dict[str, list[str]] = {}
            for p, g in regimes.items():
                by.setdefault(str(g), []).append(str(p))
            positions = VM.mixture_positions(by, pde, len(VM.MIXTURES[spec.name]))
        for p in parents:
            m, inf = VM.mixture_mask(spec.name, pde, p, int(positions[p]), int(epoch), n=int(n))
            out.append(m)
            info.append(dict(inf, mask_id=f"v2:{spec.name}:{inf['component']}:rep{inf['rep']}"))
    elif VM.N3_PROTO.match(spec.name):
        fixed = spec.namespace == "v2"
        cache = None
        for p in parents:
            if fixed:
                if cache is None:
                    cache = VM.n3_mask(spec.name, pde, "", 0, n=int(n))
                m, inf = cache
                m = m.copy()
            else:
                m, inf = VM.n3_mask(spec.name, pde, p, int(epoch), n=int(n))
            out.append(m)
            info.append({"mask_id": f"v2:{spec.name}" + ("" if fixed else f":e{int(epoch)}"), "max_disp": inf["max_disp"]})
    else:
        rep = int(spec.params.get("rep", 0))
        for p in parents:
            out.append(VM.protocol_mask(spec.name, pde, p, rep=rep, n=int(n)))
            info.append({"mask_id": f"v2:{spec.name}:rep{rep}", "mask_parent_id": p})
    arr = np.stack(out).astype(bool) if out else np.zeros((0, int(n), int(n)), dtype=bool)
    return MaskBlock(arr, rids, parents, info, spec, int(epoch))


def old_mixture_positions(records: Sequence[tuple[str, str]], family: str, protocol: str) -> dict[str, int]:
    """Old-data mixture rank j of every (record id, regime) of the current training list (revision.contracts)."""
    from ..revision.contracts import MIX_COMPONENTS, mixture_positions
    return mixture_positions(records, family, len(MIX_COMPONENTS[protocol]))


def old_mixture_component(protocol: str, j: int, epoch: int) -> str:
    """Component of an old-data mixture for rank j at an epoch: MXF3 fixed (j mod 3); MXC3 / MXR3 / MXC2 (j + epoch) mod q."""
    from ..revision.contracts import mixture_component
    return mixture_component(protocol, j, epoch)


__all__ = ["API_NAMESPACES", "MaskBlock", "NAMESPACES", "NoiseSpec", "ObservationSpec", "OLD_MIXTURES", "PerturbationSpec", "ThinSpec",
           "masks", "observation", "old_mixture_component", "old_mixture_positions", "perturb"]
