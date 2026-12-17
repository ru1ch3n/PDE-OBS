"""Sensor noise of the October, follow-up and expansion studies (component O08), ported verbatim from the campaign code.

Sources (own code; same arithmetic, seeds and constants):
  supp/data.py         _h64, train_noise_fn, test_noise_fn, read_noise_scale, SuppDataset._noisy   (October campaign)
  rev8k/evalsuite.py   n2_noise_fn, N2_LEVELS                                                       (October N2 suite)
  rev8k/v2noise.py     scale_of (s_train: population SD, Chan pairwise merge, float64)
  reb/rino.py          noise_draws (the same P7 draws, used by REV-RINO)

Rules
  * Gaussian noise of absolute standard deviation sd = level x s_train on the VISIBLE input values only (hidden cells
    stay as they are; target, mask and geometry untouched). The noise is added before any fill, so a nearest fill then
    spreads the noisy visible values.
  * s_train is the population standard deviation of the observed field over every value of the slice's training records
    (static families: the solution; temporal families: the initial state u0), frozen once in
    ``<root>/config/v2_noise_scale/<dataset_id>.json``. Validation and test records are never read.
  * Seeds are identity hashes, independent of the model and the training seed, so every method sees the same draw:
      N2 (n2noise, x5noise):  h64("n2_test_noise", pde, sample_id, view, float(level), int(rep))
      P7 test (v2noise14):    h64("p7_test_noise", pde, sample_id, view, float(level))
      P7 training:            level = levels[h64("p7_train_level", pde, sample_id, epoch) % len(levels)],
                              seed  = h64("p7_train_noise", pde, sample_id, epoch)
    ``pde`` is the family name of the campaign task ("poisson", "darcy", "navier_stokes"); ``sample_id`` the record id.
  * The draw is ``np.random.default_rng(seed).standard_normal((K, C))`` over the K visible cells in row-major order and
    the C channels, scaled by sd and cast to float32 before it is added to the float32 values.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

NOISE_CONTRACT = "pdeobs.bench.noise/1 (port of the rev8k P7 / N2 noise rules)"
N2_LEVELS = (0.001, 0.01, 0.05)
P7_TRAIN_LEVELS = (0.0, 0.01, 0.05)
P7_TEST_LEVELS = (0.01, 0.05)
NOISE_REPS = (0, 1, 2)
RULES = ("n2", "p7")


def h64(*parts: Any) -> int:
    """Stable 63-bit hash of the parts (sha256 of the parts joined by '|'), the October seed function of the noise draws."""
    return int.from_bytes(hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()[:8], "big") % (2 ** 63)


def n2_seed(pde: str, sample_id: str, view: str, level: float, rep: int) -> int:
    """N2 test noise (n2noise, x5noise): one draw per (record, view, level, realization), shared by every method."""
    return h64("n2_test_noise", pde, str(sample_id), view, float(level), int(rep))


def p7_test_seed(pde: str, sample_id: str, view: str, level: float) -> int:
    """P7 test noise (v2noise14, REV-RINO noise blocks): one draw per (record, view, level), shared by every method."""
    return h64("p7_test_noise", pde, str(sample_id), view, float(level))


def p7_train_draw(pde: str, sample_id: str, epoch: int, s_train: float, levels: Sequence[float] = P7_TRAIN_LEVELS) -> tuple[float, int]:
    """(sd, seed) of the P7 training noise of one record and epoch (a level drawn from ``levels`` by identity)."""
    levels = tuple(float(x) for x in levels)
    sid = str(sample_id)
    lev = levels[h64("p7_train_level", pde, sid, int(epoch)) % len(levels)]
    return lev * float(s_train), h64("p7_train_noise", pde, sid, int(epoch))


def seed_of(rule: str, pde: str, sample_id: str, view: str, level: float, rep: int = 0) -> int:
    if rule == "n2":
        return n2_seed(pde, sample_id, view, level, rep)
    if rule == "p7":
        if int(rep) != 0:
            raise ValueError("the P7 test rule has one realization per (record, view, level); rep must be 0")
        return p7_test_seed(pde, sample_id, view, level)
    raise ValueError(f"unknown noise rule {rule!r}; rules: {RULES}")


def add_visible_noise(observations: np.ndarray, mask: np.ndarray, sd: float, seed: int) -> np.ndarray:
    """Noisy copy of the input state: ``observations`` (H, W, C) or (T, H, W, C) float values, ``mask`` (H, W) bool (True =
    visible). Only the first state carries observations (rollout inputs hold one state); sd <= 0 returns the input."""
    if float(sd) <= 0.0:
        return np.asarray(observations)
    flat2d = np.asarray(observations).ndim == 2
    obs = np.array(observations, dtype=np.float32, copy=True)
    if flat2d:
        obs = obs[..., None]
    m2 = np.asarray(mask)
    if m2.ndim != 2:
        raise ValueError(f"mask must be (H, W), got {m2.shape}")
    m2 = m2 if m2.dtype == bool else m2 > 0.5
    frame = obs.reshape(-1, *obs.shape[-3:])[0]
    if frame.shape[:2] != m2.shape:
        raise ValueError(f"mask {m2.shape} does not match the state grid {frame.shape[:2]}")
    noise = np.random.default_rng(int(seed)).standard_normal((int(m2.sum()), frame.shape[-1]))
    frame[m2] += (float(sd) * noise).astype(np.float32)
    return obs[..., 0] if flat2d else obs


def rino_noise_draws(pde: str, ids: Sequence[str], view: str, level: float, s_train: float, counts: Sequence[int]) -> list:
    """reb.rino.noise_draws: sd = level x s_train on the supplied values, seed by (PDE, record, view, level) (the P7 draws)."""
    return [(level * s_train) * np.random.default_rng(h64("p7_test_noise", pde, sid, view, float(level))).standard_normal((int(k), 1))[:, 0]
            for sid, k in zip(ids, counts)]


def s_train_merge(fields: Iterable[np.ndarray]) -> dict[str, Any]:
    """(n_values, mean, s_train) over every value of the given training fields: Chan pairwise merge per record, float64
    (rev8k.v2noise.scale_of). Pass the solution field (static families) or the initial state u0 (temporal families)."""
    n, mean, m2 = 0, 0.0, 0.0
    records = 0
    for f in fields:
        x = np.asarray(f, dtype=np.float64).reshape(-1)
        nb, mb = x.size, float(x.mean())
        m2b = float(np.sum((x - mb) ** 2))
        d = mb - mean
        tot = n + nb
        mean += d * nb / tot
        m2 += m2b + d * d * n * nb / tot
        n = tot
        records += 1
    if n == 0:
        raise ValueError("no training values")
    return {"n_values": int(n), "mean": mean, "s_train": float(np.sqrt(m2 / n)), "n_records": records}


def noise_scale_path(store: str | Path, dataset_id: str) -> Path:
    return Path(store) / "config" / "v2_noise_scale" / f"{dataset_id}.json"


def read_noise_scale(path_or_store: str | Path, dataset_id: str | None = None) -> dict[str, Any]:
    """The frozen s_train record (written once by the P7scale / N2scale task). Refuses a missing or invalid record; the
    returned dict carries ``file_sha256`` so a result can name the record it used."""
    p = noise_scale_path(path_or_store, dataset_id) if dataset_id is not None else Path(path_or_store)
    if not p.exists():
        raise FileNotFoundError(f"P7_NOISE_SCALE: {p} missing (the slice's scale task has not run)")
    raw = p.read_bytes()
    rec = json.loads(raw.decode("utf-8"))
    s = rec.get("s_train", 0)
    if not (isinstance(s, (int, float)) and s > 0 and math.isfinite(s)):
        raise ValueError(f"P7_NOISE_SCALE: invalid s_train in {p.name}")
    rec = dict(rec)
    rec["file_sha256"] = hashlib.sha256(raw).hexdigest()
    rec["file"] = p.name
    return rec


def describe() -> dict[str, Any]:
    return {"contract": NOISE_CONTRACT, "n2_levels": list(N2_LEVELS), "p7_test_levels": list(P7_TEST_LEVELS),
            "p7_train_levels": list(P7_TRAIN_LEVELS), "realizations": list(NOISE_REPS), "where": "visible input values only, before any fill",
            "seed": "sha256('|'.join(parts))[:8] big-endian mod 2^63", "draw": "default_rng(seed).standard_normal((K, C)), row-major visible cells"}


__all__ = ["N2_LEVELS", "NOISE_CONTRACT", "NOISE_REPS", "P7_TEST_LEVELS", "P7_TRAIN_LEVELS", "RULES", "add_visible_noise", "describe",
           "h64", "n2_seed", "noise_scale_path", "p7_test_seed", "p7_train_draw", "read_noise_scale", "rino_noise_draws", "s_train_merge",
           "seed_of"]
