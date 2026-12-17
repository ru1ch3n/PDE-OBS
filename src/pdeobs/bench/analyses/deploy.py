"""Deployment risk (component A03), the numpy core of the expansion campaign's ``rex/stageF.py deploy`` step, ported
verbatim (``deploy_risk``, ``matrix_stats``; weightings and rules of ``frozen_deploy.json``).

R(v) per record = sum_w pi_w E(v, w) over the destination layouts w, on one population common to every policy, seed and
destination (the intersection; its size and ids sha256 are reported). Fixed policies are the training protocols of a
matrix; the collection of specialists (each destination served by its own specialist) is a separate row, never counted
as a fixed policy; a validation-selected policy is chosen on validation risks only; no policy is ever selected on test.
Intervals: paired parent bootstrap of R(v) - R(mixed), regime-stratified (V2) / plain (RPB), B 2000, seed 0.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

BOOT = 2000
SEEDS = (1101, 1102, 1103)
WEIGHTINGS = {"equal": {"v2": {"U256": 1 / 3, "C256": 1 / 3, "L256": 1 / 3}, "rpb": {"U256": 0.5, "C256": 0.5}},
              "skew_U256": {"v2": {"U256": 0.5, "C256": 0.25, "L256": 0.25}, "rpb": {"U256": 2 / 3, "C256": 1 / 3}}}
DESTINATIONS = {"v2": ["U256", "C256", "L256"], "rpb": ["U256", "C256"]}
MIXED = {"v2": "MXR3_K256", "rpb": "MXR2_K256"}


def deploy_risk(per_dest: Mapping[str, Mapping[str, float]], weights: Mapping[str, float]) -> dict:
    """R per record = sum_w pi_w E(w), over the records present in every weighted destination; weights must sum to one."""
    if abs(sum(weights.values()) - 1.0) > 1e-12:
        raise ValueError("weights must sum to one")
    ids = set.intersection(*[set(per_dest[w]) for w in weights])
    return {s: float(sum(weights[w] * per_dest[w][s] for w in weights)) for s in ids}


def matrix_stats(per: Mapping, protocols: Sequence[str], mixed: str, weights: Mapping[str, float], regimes: Mapping[str, str],
                 seeds: Sequence[int] = SEEDS, specialists: Mapping[str, str] | None = None, boot: int = BOOT) -> dict:
    """per[(protocol, seed)] = {dest: {sample: error}}. Fixed-policy risks, the collection of specialists (separate) and paired
    differences against the mixed policy, on one population common to every policy, seed and destination."""
    from ...revision.contracts import ids_sha256
    from ...revision.stats import ParentResamples, paired_difference
    dests = list(weights)
    pols = [p for p in protocols if all((p, s) in per for s in seeds)]
    pop = set.intersection(*[set(per[(p, s)][w]) for p in pols for s in seeds for w in dests]) if pols else set()
    ids = sorted(pop)
    risks, seedrec = {}, {}
    for p in pols:
        rs = [deploy_risk({w: per[(p, s)][w] for w in dests}, weights) for s in seeds]
        rs = [{i: r[i] for i in ids} for r in rs]
        risks[p] = {"per_seed": [float(np.mean(list(r.values()))) if r else None for r in rs],
                    "per_destination_mean": {w: (float(np.mean([np.mean([per[(p, s)][w][i] for i in ids]) for s in seeds])) if ids else None)
                                             for w in dests}}
        risks[p]["seed_mean"] = float(np.mean(risks[p]["per_seed"])) if ids else None
        risks[p]["seed_sd"] = float(np.std(risks[p]["per_seed"], ddof=1)) if ids and len(seeds) > 1 else None
        seedrec[p] = rs
    coll = None
    if specialists and ids and all(specialists.get(w) in pols for w in dests):
        rs = [{i: float(sum(weights[w] * per[(specialists[w], s)][w][i] for w in dests)) for i in ids} for s in seeds]
        coll = {"per_seed": [float(np.mean(list(r.values()))) for r in rs], "specialists": dict(specialists),
                "note": "each destination served by its own specialist (layout known at deployment; one training per destination)"}
        coll["seed_mean"] = float(np.mean(coll["per_seed"]))
        seedrec["__collection__"] = rs
    paired = {}
    if mixed in seedrec and ids:
        res = ParentResamples(ids, {i: regimes.get(i, "all") for i in ids}, boot=boot, seed=0)
        mean_of = {p: {i: float(np.mean([r[i] for r in rs])) for i in ids} for p, rs in seedrec.items()}
        for p in seedrec:
            if p == mixed:
                continue
            paired["%s minus %s" % (p, mixed)] = {
                "seed_mean": paired_difference(res, res.vector(mean_of[p]), res.vector(mean_of[mixed])),
                "per_seed": [paired_difference(res, res.vector(seedrec[p][k]), res.vector(seedrec[mixed][k])) for k in range(len(seeds))]}
    others = [p for p in pols if p != mixed]
    summary = {}
    if mixed in risks and others and ids:
        summary["mixed_lowest_seed_mean"] = all(risks[mixed]["seed_mean"] < risks[p]["seed_mean"] for p in others)
        summary["mixed_resolved_lower_than_every_fixed"] = all(((paired["%s minus %s" % (p, mixed)]["seed_mean"].get("ci95")) or [0, 0])[0] > 0
                                                               for p in others)
        summary["seeds_where_mixed_lowest"] = sum(1 for k in range(len(seeds)) if all(risks[mixed]["per_seed"][k] < risks[p]["per_seed"][k] for p in others))
        if coll:
            pc = paired["__collection__ minus %s" % mixed]["seed_mean"]
            summary["collection_minus_mixed"] = {"mean": pc.get("mean_diff"), "ci95": pc.get("ci95")}
    return {"policies": pols, "population": {"n": len(ids), "ids_sha256": ids_sha256(ids)}, "risks": risks, "collection": coll,
            "paired_vs_mixed": paired, "summary": summary}


def validation_selected(val_per: Mapping[str, Sequence[Mapping[str, Mapping[str, float]]]], weights: Mapping[str, float]) -> dict | None:
    """The fixed policy with the lowest equal-weight validation risk: val_per[protocol] = one {dest: {sample: error}} per
    seed on the VALIDATION population (never test). Ties: the sorted-name first (min over sorted names)."""
    vr = {}
    for proto, vals in val_per.items():
        if vals and all(vals):
            vr[proto] = float(np.mean([np.mean(list(deploy_risk(v, weights).values())) for v in vals]))
    if not vr:
        return None
    pick = min(sorted(vr), key=vr.get)
    return {"validation_risk_equal": vr, "selected": pick, "rule": "lowest equal-weight validation risk; deployable"}


def run(config: Mapping[str, Any]) -> dict:
    """Analysis entry: config = {"kind": "v2" | "rpb", "protocols": [...], "per": {"<protocol>|<seed>": {dest: {sample: error}}},
    "regimes": {sample: regime}, "seeds": [...], "weighting": "equal" | "skew_U256" | {dest: weight}, "specialists": bool}."""
    kind = config.get("kind", "v2")
    seeds = tuple(int(s) for s in config.get("seeds", SEEDS))
    per = {}
    for k, v in config["per"].items():
        proto, seed = k.rsplit("|", 1)
        per[(proto, int(seed))] = {w: {str(i): float(e) for i, e in d.items()} for w, d in v.items()}
    regimes = {str(k): str(v) for k, v in (config.get("regimes") or {}).items()} if kind == "v2" else {}
    out = {}
    wsel = config.get("weighting")
    names = [wsel] if isinstance(wsel, str) else (["custom"] if isinstance(wsel, Mapping) else list(WEIGHTINGS))
    for name in names:
        w = dict(wsel) if name == "custom" else WEIGHTINGS[name][kind]
        dests = list(w)
        spec = {d: d for d in dests} if config.get("specialists", True) and all(d in config["protocols"] for d in dests) else None
        out[name] = matrix_stats(per, list(config["protocols"]), config.get("mixed", MIXED[kind]), w, regimes, seeds, spec,
                                 int(config.get("boot", BOOT)))
    return {"analysis": "deploy", "kind": kind, "seeds": list(seeds), "results": out,
            "rules": {"population": "intersection over policies, seeds and destinations", "test_oracle": "never",
                      "intervals": "paired parent bootstrap of R(v) - R(mixed), regime-stratified (V2) / plain (RPB), seed 0"}}


__all__ = ["BOOT", "DESTINATIONS", "MIXED", "SEEDS", "WEIGHTINGS", "deploy_risk", "matrix_stats", "run", "validation_selected"]
