"""Paired statistics of :mod:`pdeobs.bench` (component E06) with named presets, seed handling (E07) and label
enforcement (E10).

Engine: :class:`pdeobs.revision.stats.ParentResamples` (regime-stratified parent bootstrap; one resample matrix shared by
every arm, view and seed of a population) and :func:`~pdeobs.revision.stats.paired_difference` (d = a - b per parent;
positive: b better). The campaign aggregates call the same engine (rex.static5, rex.real5, reb.sub_aggregate,
reb.aggregate_rest, pdeobs.measurements.run_bootstrap; rev8k.n7stats.Slice and tools/revision/bootstrap.py draw the same
index matrix). The PF5 / FC5 tables use their own loop (pf5.aggregate.paired, rex.fc5.paired): :func:`pf5_paired` is a
verbatim port and keeps their convention delta = mean(b - a).

Presets (inventory 2.6 E06; values from the campaign code):
  oct_t7      parent, regime strata; B and seed are read from the T7 task file (no default)
  rpb_e4      parent, one regime ('rpb'); B 2000, seed from the E4 task file (code default 20261016)
  st5_frozen  parent, regime strata (V2) / plain (RPB); B 10000, seed 20261110 (rex.static5 BOOT / BOOT_SEED)
  pf5_fc5     record, regime strata (2D) / none (KS); B 10000, seed 20261109; >= 10 common finite records (pf5_paired)
  grid_tools  identity, regime strata; B 5000, seed 20260926 (tools/revision/bootstrap.py)
  sub         parent, regime strata; B 2000, seed 0 (reb.sub_aggregate, rex.stageF)
  real_runs   physical run, no strata; B 2000, seed 0 (REV-REAL / REAL-5 run bootstrap)
Seeds: formal training seeds 1101-1103; the development seed 9101 and the post-hoc seeds 1104 / 1105 never enter a mean.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .records import PerRecordTable, PoolingError

FORMAL_SEEDS = (1101, 1102, 1103)
DEV_SEED = 9101
POSTHOC_SEEDS = (1104, 1105)


@dataclass(frozen=True)
class Preset:
    key: str
    unit: str
    strata: str
    boot: int | None
    seed: int | None
    engine: str
    source: str
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "unit": self.unit, "strata": self.strata, "boot": self.boot, "seed": self.seed, "engine": self.engine,
                "source": self.source, "note": self.note}


PRESETS: dict[str, Preset] = {p.key: p for p in (
    Preset("oct_t7", "parent", "regime", None, None, "ParentResamples", "rev8k/n7stats.py::Slice", "B and seed from the T7 task file"),
    Preset("rpb_e4", "parent", "none (one regime 'rpb')", 2000, None, "ParentResamples", "rev8k/rpbstats.py",
           "seed from the E4 task file (code default 20261016)"),
    Preset("st5_frozen", "parent", "regime (V2) / none (RPB)", 10000, 20261110, "ParentResamples", "rex/static5.py (BOOT, BOOT_SEED)"),
    Preset("pf5_fc5", "record", "regime (2D) / none (KS)", 10000, 20261109, "pf5_paired", "pf5/aggregate.py::paired, rex/fc5.py::paired",
           "delta = mean(b - a); None below 10 common finite records"),
    Preset("grid_tools", "identity", "regime", 5000, 20260926, "ParentResamples", "tools/revision/bootstrap.py (resample_weights)"),
    Preset("sub", "parent", "regime", 2000, 0, "ParentResamples", "reb/sub_aggregate.py, rex/stageF.py"),
    Preset("real_runs", "physical run", "none", 2000, 0, "ParentResamples", "rex/real5.py, pdeobs.measurements.run_bootstrap"),
)}


def preset(key: str) -> Preset:
    k = key.split(":", 1)[1] if key.startswith("preset:") else key
    if k not in PRESETS:
        raise KeyError(f"unknown statistics preset {key!r}; presets: {', '.join(PRESETS)}")
    return PRESETS[k]


def resamples(ids: Sequence[str], regimes: Mapping[str, str] | None = None, *, preset_key: str | None = None, boot: int | None = None,
              seed: int | None = None, stratified: bool = True):
    """The shared resample matrix of a population (``ParentResamples``). With a preset, B and seed come from it; a preset
    whose B or seed lives in a task file (oct_t7, rpb_e4) requires them explicitly."""
    from ..revision.stats import ParentResamples
    if preset_key is not None:
        p = preset(preset_key)
        if p.engine != "ParentResamples":
            raise ValueError(f"preset {p.key} uses its own engine ({p.engine}); call pf5_paired")
        boot = p.boot if boot is None else boot
        seed = p.seed if seed is None else seed
        if p.strata.startswith("none"):
            stratified = False
    if boot is None or seed is None:
        raise ValueError("B and seed are required (read them from the study's task file for oct_t7 / rpb_e4)")
    return ParentResamples(list(ids), dict(regimes) if (stratified and regimes) else None, boot=int(boot), seed=int(seed))


def _labels_compatible(a: PerRecordTable, b: PerRecordTable) -> dict[str, Any]:
    ca, cb = a.distinct("cohort"), b.distinct("cohort")
    if len(ca) > 1 or len(cb) > 1:
        raise PoolingError(f"a comparison side pools cohorts ({ca} / {cb}); means, seed spreads and win counts are never pooled")
    if ca != cb:
        raise PoolingError(f"cohorts differ ({ca[0]} vs {cb[0]}); pass allow_cross_cohort=True for a labelled cross-cohort comparison")
    pa, pb = a.distinct("part"), b.distinct("part")
    if pa != pb:
        raise PoolingError(f"populations differ ({pa} vs {pb})")
    return {"cohort": ca[0] if ca else None, "part": pa[0] if pa else None}


def paired(a: PerRecordTable | Mapping[str, float], b: PerRecordTable | Mapping[str, float], res, *, allow_cross_cohort: bool = False,
           label_a: str = "a", label_b: str = "b") -> dict[str, Any]:
    """d = a - b per parent on the shared resamples (positive: b better), as revision.stats.paired_difference, with the
    labels of both sides. Records missing on either side are reported, never imputed."""
    from ..revision.contracts import ids_sha256
    from ..revision.stats import paired_difference
    labels: dict[str, Any] = {}
    if isinstance(a, PerRecordTable) and isinstance(b, PerRecordTable):
        if not allow_cross_cohort:
            labels = _labels_compatible(a, b)
        labels["a"], labels["b"] = a.labels(), b.labels()
        for side in (a, b):
            if any(str(s or "") == "privileged_diagnostic" for s in side.distinct("method_status")):
                labels["privileged_diagnostic_side"] = True
    va = a.values() if isinstance(a, PerRecordTable) else {str(k): float(v) for k, v in a.items()}
    vb = b.values() if isinstance(b, PerRecordTable) else {str(k): float(v) for k, v in b.items()}
    out = paired_difference(res, res.vector(va), res.vector(vb))
    pop = set(res.ids)
    out.update({"schema": "pdeobs-bench-comparison/1", "a": label_a, "b": label_b, "direction": "d = a - b (positive: b better)",
                "population": {"n": len(res.ids), "ids_sha256": ids_sha256(res.ids), "regimes": res.regimes},
                "missing_a": len(pop - set(va)), "missing_b": len(pop - set(vb)),
                "nonfinite_a": int(sum(1 for i in pop if i in va and not math.isfinite(va[i]))),
                "nonfinite_b": int(sum(1 for i in pop if i in vb and not math.isfinite(vb[i]))),
                "resamples": {"B": int(res.R.shape[0])}, "labels": labels})
    return out


def matched_offpattern(errors: Mapping[tuple[str, str], np.ndarray], layouts: Sequence[str], res) -> dict[str, Any]:
    """D, C, C/D and C - D of layout specialists of ONE seed (revision.stats.matched_offpattern, unchanged)."""
    from ..revision.stats import matched_offpattern as _mo
    return _mo(errors, layouts, res)


def seed_summary(per_seed: Mapping[int, float]) -> dict[str, Any]:
    """Mean and SD (ddof 1) over the formal seeds; the development and post-hoc seeds are refused, not averaged."""
    bad = [s for s in per_seed if int(s) not in FORMAL_SEEDS]
    if bad:
        raise PoolingError(f"seeds {bad} are outside the formal seeds {FORMAL_SEEDS}: development / post-hoc seeds never enter a mean")
    vals = [float(per_seed[s]) for s in sorted(per_seed)]
    fin = [v for v in vals if math.isfinite(v)]
    return {"seeds": sorted(int(s) for s in per_seed), "n": len(vals), "n_finite": len(fin),
            "mean": float(np.mean(fin)) if fin else None, "sd": float(np.std(fin, ddof=1)) if len(fin) >= 2 else None,
            "note": "seed spread is reported apart from parent intervals"}


def sign_agreement(per_seed_diff: Mapping[int, float]) -> dict[str, Any]:
    vals = [float(v) for v in per_seed_diff.values() if math.isfinite(float(v))]
    pos = sum(1 for v in vals if v > 0)
    neg = sum(1 for v in vals if v < 0)
    return {"seeds": len(vals), "positive": pos, "negative": neg, "agree": bool(vals) and (pos == len(vals) or neg == len(vals))}


def pf5_paired(a: Mapping[str, float], b: Mapping[str, float], regimes: Mapping[str, str] | None = None, *, ks: bool = False,
               boot: int = 10000, seed: int = 20261109) -> dict[str, Any] | None:
    """pf5.aggregate.paired / rex.fc5.paired: mean(b - a) over the records finite in both, 95 % bootstrap interval
    (fresh rng per comparison; strata = regime in 2D, one stratum for KS); None below 10 common records."""
    common = sorted(r for r in set(a) & set(b) if math.isfinite(a[r]) and math.isfinite(b[r]))
    if len(common) < 10:
        return None
    x = np.array([b[r] - a[r] for r in common])
    strata = np.array([(regimes or {}).get(r, "all") for r in common]) if not ks else np.array(["all"] * len(common))
    rng = np.random.default_rng(seed)
    tot = np.zeros(boot)
    for s in np.unique(strata):
        xs = x[strata == s]
        tot += xs[rng.integers(0, len(xs), size=(boot, len(xs)))].sum(1)
    bt = tot / len(x)
    return {"n": len(common), "delta": float(x.mean()), "lo": float(np.percentile(bt, 2.5)), "hi": float(np.percentile(bt, 97.5)),
            "direction": "delta = mean(b - a)"}


def rank(entries: Mapping[str, tuple[float, Mapping[str, Any]]]) -> list[tuple[str, float]]:
    """Order arms by a score (ascending error), refusing privileged diagnostics (``diag:`` keys or method status
    privileged_diagnostic), withheld arms and arms of different cohorts. Unqualified arms keep their label in the caller's
    report. ``entries``: {arm key: (score, labels)}."""
    cohorts = {str(lab.get("cohort")) for _, lab in entries.values()}
    if len(cohorts) > 1:
        raise PoolingError(f"ranking across cohorts {sorted(cohorts)} is refused")
    for k, (_, lab) in entries.items():
        if k.startswith("diag:") or lab.get("method_status") == "privileged_diagnostic":
            raise PoolingError(f"{k} is a privileged diagnostic; diagnostics are never ranked")
        if lab.get("method_status") in ("withheld",):
            raise PoolingError(f"{k} is withheld")
    return sorted(((k, float(v)) for k, (v, _) in entries.items()), key=lambda kv: (kv[1], kv[0]))


__all__ = ["DEV_SEED", "FORMAL_SEEDS", "POSTHOC_SEEDS", "PRESETS", "Preset", "matched_offpattern", "paired", "pf5_paired", "preset", "rank",
           "resamples", "seed_summary", "sign_agreement"]
