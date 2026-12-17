"""Transfer cost D / C of layout specialists (component A11) over :func:`pdeobs.revision.stats.matched_offpattern`.

D = mean matched error of the layout specialists (trained and tested on the same layout), C = mean of their off-pattern
errors; C / D and C - D with intervals from the shared parent resamples. One training seed per call: seeds are
summarised separately (bench.stats.seed_summary), never pooled into the parent interval.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def transfer_dc(errors: Mapping[tuple[str, str], Mapping[str, float]], layouts: Sequence[str], regimes: Mapping[str, str] | None = None, *,
                boot: int = 2000, seed: int = 0, ids: Sequence[str] | None = None) -> dict[str, Any]:
    """errors[(train layout, test layout)] = {sample id: error} of ONE seed. The population is the intersection of every
    cell's records (reported); a record missing in a cell is never imputed."""
    from ...revision.contracts import ids_sha256
    from ...revision.stats import ParentResamples
    from ...revision.stats import matched_offpattern
    need = [(p, q) for p in layouts for q in layouts]
    missing = [c for c in need if c not in errors]
    if missing:
        raise ValueError(f"transfer cells missing: {missing[:5]}")
    pop = sorted(set.intersection(*[set(map(str, errors[c])) for c in need])) if ids is None else sorted(map(str, ids))
    res = ParentResamples(pop, {i: (regimes or {}).get(i, "all") for i in pop} if regimes else None, boot=boot, seed=seed)
    vec = {c: res.vector({str(k): float(v) for k, v in errors[c].items()}) for c in need}
    out = matched_offpattern(vec, list(layouts), res)
    out.update({"layouts": list(layouts), "population": {"n": len(pop), "ids_sha256": ids_sha256(pop)}, "boot": int(boot), "seed": int(seed),
                "cells": {f"{p}->{q}": float(np.nanmean(vec[(p, q)])) for p, q in need}})
    return out


def run(config: Mapping[str, Any]) -> dict[str, Any]:
    """Analysis entry: config = {"layouts": [...], "errors": {"<train>-><test>": {sample: error}}, "regimes": {...}, "boot", "seed"}."""
    errors = {}
    for k, v in config["errors"].items():
        p, q = k.split("->")
        errors[(p, q)] = v
    return {"analysis": "transfer_dc", **transfer_dc(errors, list(config["layouts"]), config.get("regimes"), boot=int(config.get("boot", 2000)),
                                                    seed=int(config.get("seed", 0)))}


__all__ = ["run", "transfer_dc"]
