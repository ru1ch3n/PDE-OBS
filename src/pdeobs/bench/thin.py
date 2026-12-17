"""Thinning of acquired observation locations (component O10), ported verbatim from the follow-up code ``reb/thin.py``
(REV-SUB, contract ``pdeobs.rebuttal.thin/1``; seed function ``reb/common.py::seed64`` / ``rng_of``).

A thinned mask is a uniform fixed-count subset of the actually acquired locations, drawn without replacement and
deterministic per (dataset, parent, source view, count, draw); 8 draws per cell (:data:`N_DRAWS`).

Distribution statement: if B is a uniform b-subset of N eligible sites and A a uniform a-subset of B, then for any fixed
a-set A0, P(A = A0) = C(N-a, b-a) / [C(N, b) C(b, a)] = 1 / C(N, a). So A has the marginal distribution of direct a-site
sampling; it is not the identical historical mask (:func:`uniformity_check` verifies the statement on a small domain).

The thinned mask depends only on the acquired mask and the seed labels. No target value is read; the values of retained
sites are the acquired values, and every observation-derived input (zero fill, nearest fill, mask channel) must be rebuilt
from the retained mask only.
"""
from __future__ import annotations

import hashlib

import numpy as np

THIN_CONTRACT = "pdeobs.rebuttal.thin/1"
N_DRAWS = 8


def rebuttal_seed64(*parts) -> int:
    """reb.common.seed64: SHA-256 of the labels joined by U+001F, first 8 bytes little-endian, shifted right by one bit."""
    txt = "\x1f".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(txt.encode("utf-8")).digest()[:8], "little") >> 1


def rng_of(*parts) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(rebuttal_seed64(*parts)))


def thin_mask(acquired: np.ndarray, count: int, *, dataset: str, parent: str, source_view: str, draw: int) -> np.ndarray:
    """Uniform ``count``-subset of the True cells of ``acquired`` (H, W bool). Deterministic in its labels, shared across models."""
    acquired = np.asarray(acquired, dtype=bool)
    if acquired.ndim != 2:
        raise ValueError("acquired mask must be (H, W)")
    idx = np.flatnonzero(acquired.ravel())
    if int(count) > idx.size:
        raise ValueError("cannot thin %d acquired sites to %d" % (idx.size, count))
    rng = rng_of(THIN_CONTRACT, dataset, parent, source_view, int(count), int(draw))
    chosen = rng.choice(idx, size=int(count), replace=False)
    out = np.zeros(acquired.size, dtype=bool)
    out[chosen] = True
    return out.reshape(acquired.shape)


def mask_hash(mask: np.ndarray) -> str:
    return hashlib.sha256(np.packbits(np.asarray(mask, dtype=bool).ravel()).tobytes()).hexdigest()


def uniformity_check(n_sites: int = 6, b: int = 4, a: int = 2, trials: int = 200000, seed: int = 7) -> dict:
    """Exact small-domain check of the distribution statement: two-stage sampling against 1 / C(N, a), by Monte Carlo with a chi-square statistic."""
    from itertools import combinations
    from math import comb
    rng = np.random.default_rng(seed)
    sets = {s: i for i, s in enumerate(combinations(range(n_sites), a))}
    counts = np.zeros(len(sets), dtype=np.int64)
    for _ in range(trials):
        B = rng.choice(n_sites, size=b, replace=False)
        A = rng.choice(B, size=a, replace=False)
        counts[sets[tuple(sorted(int(x) for x in A))]] += 1
    expected = trials / comb(n_sites, a)
    chi2 = float(((counts - expected) ** 2 / expected).sum())
    return {"cells": len(sets), "dof": len(sets) - 1, "chi2": chi2, "expected_per_cell": expected, "min": int(counts.min()), "max": int(counts.max())}


__all__ = ["N_DRAWS", "THIN_CONTRACT", "mask_hash", "rebuttal_seed64", "rng_of", "thin_mask", "uniformity_check"]
