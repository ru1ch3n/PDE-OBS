"""OVERLAP nearest-state audit (component A05; analysis key ``overlap``) and, from the same follow-up module, the numpy core of
the observation-only retrieval predictor (component M12: the training state nearest on the OBSERVED cells of the test
initial state; neighbour count, distance normalisation and weighting chosen on the development partition). Ported
verbatim from REV-OVERLAP (``reb/overlap.py``, ``reb/provenance.py``; cohort ``rev``, stored root
``results/rev_overlap_v1``) and the pre-registered expansion audit (``rex/stageF.py`` step ``overlap``; cohort ``x5``,
stored ``rex/results/stageF/overlap/<family>/{summary.json, distances.csv.gz}``). The M12 method key
(``method:retrieval_obs``) is registered elsewhere: this module provides the functions only.

Sources (read-only campaign copies; reb = followup_2026/code/reb, rex = expansion-20261110/code/rex; file:line):
  reb/overlap.py     KS / MODES / WEIGHTS / EXPOSED / TOL_EXACT / QS 27-32, quant 35-36, load_family 39-66, dev_split 69-73,
                     frame_hash 76-77, exact_audit 80-98, near_blocked 101-127, view_masks 130-141, Bank 144-171, flat_masks
                     174-175, combine 178-187, nearest_rows 190-191, select_on_dev 194-215, retrieve 218-229, time_offsets
                     232-242, finite_or_none 257-259, by_group 262-266, run_pde 279-391 (partition 279-280, extended-bank rule
                     286-288, lineage 289-291, development bands and edges 295-302, near states 304-319, KS 320-322, near
                     report 323-326, controls 336-355, retrieval per view 356-384), v2_ns_near 397-425
  reb/provenance.py  _metadata 20-26, content_hash_original 29-47, original_slice 50-69, v2_lineage 72-101, normaliser_check
                     104-120, field_sized_buffers 123-141, content_hashes_v2 144-169
  reb/common.py      EPS 16 (via pdeobs.bench.analyses.sub), per_record_rel_l2 114-134 (sub.per_record_rel_l2)
  rex/stageF.py      BOOT 39, EXPOSED 40, OVERLAP_FAMILIES / NS_FORCING_AMPLITUDE 542-543, frozen_overlap_def 546-584, _d4
                     587-596, ns_forcing 599-603, allowed_shifts 606-622, family_elements 625-648, _best_corr 651-663,
                     overlap_search 666-750, exact_distance 753-763, cliffs_delta 766-773, two_sample 776-804,
                     load_overlap_family 807-848, step_overlap 851-933 (distance rows, statistics, frame histograms 873-908;
                     historical replay 910-921)

Audit (A05). Exact: canonical float32 little-endian tensor hash of every stored frame, every hit verified numerically.
Near: exhaustive float64 distances ||q - s g(v)|| / ||q|| over every bank frame, every allowed periodic shift (float64 FFT
cross-correlation through torch.fft) and the declared symmetry group of the family (heat / RD: D4 x {+u, -u}; Burgers: id,
transpose, rot180 (-u), anti-transpose (-u); NS: D4 on the vorticity as a pseudoscalar, each element only with the shifts
that map the forcing 0.1 (sin + cos) 2 pi (x + y) onto itself; KS: parity (-u)); Heat also with a free amplitude. Every winner
is recomputed directly in original coordinates (float64). Banks: train1800 (every stored frame of the 1,800 training
trajectories; a development query's own trajectory excluded), devtrain1500 (2D: the 1,500 development-training
trajectories), each also restricted to the exposed frames 0-3. Statistics, test vs development queries: medians, median
difference (percentile interval of separate regime-stratified bootstraps, B 2000, seeds 0 / 1), Cliff's delta (interval
from 500 of the same resamples), two-sample KS (scipy.stats.ks_2samp), quantiles, shares below the development 1 % / 5 %
quantiles, medians by regime, matched-frame histograms. Provenance: split / generator-seed / identity disjointness, V2
parent-split lineage, content hashes across splits, training-only normaliser buffers, checkpoint cache scan.

Rules. Development bands are frozen (written) before any test distance is computed; retrieval settings are chosen on the
development partition (dev_train bank, dev_val queries) before a test record is read; the oracle arms (nearest by the full
hidden u0) and the train-mean future are audit diagnostics (privileged_diagnostic / reference), never deployable selectors;
a saved-frame audit says nothing about continuous-time orbit intersections; labels (cohort rev | x5, query split, bank,
variant) travel with every distance; nothing is selected on test.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..records import PerRecordTable
from .sub import BOUNDARY, CAMPAIGN_SEED, EPS, paper_view_masks, per_record_rel_l2

BOOT = 2000                                    # rex/stageF.py:39
EXPOSED = 4                                    # reb/overlap.py:30; rex/stageF.py:40 (stored frames 0-3: the trained-on frames)
KS = (1, 2, 4, 8, 16, 32)                      # reb/overlap.py:27
MODES = ("raw", "scaled")                      # reb/overlap.py:28
WEIGHTS = ("uniform", "inverse")               # reb/overlap.py:29
TOL_EXACT = 1e-6                               # reb/overlap.py:31 (relative; float32 storage carries ~1.2e-7 per value)
QS = (0, 0.01, 0.05, 0.25, 0.5, 0.75, 1)       # reb/overlap.py:32
OVERLAP_FAMILIES = ("heat", "reaction_diffusion", "burgers", "navier_stokes", "kuramoto_sivashinsky")   # rex/stageF.py:542
NS_FORCING_AMPLITUDE = 0.1                     # rex/stageF.py:543
DISTANCES_HEAD = ["family", "query_split", "sample_id", "regime", "bank", "variant", "distance", "search_distance", "match_trajectory_id",
                  "match_frame", "element", "sign", "shift_flat"]                       # rex/stageF.py:875-876
NEAR_STATES_HEAD = ["pde", "sample_id", "regime", "raw_all", "sym_all", "cos_all", "amp_all", "cos_best_all", "match_train_id", "match_frame",
                    "match_regime", "raw_exposed", "match_frame_exposed", "raw_t0", "band"]   # reb/overlap.py:319
RETRIEVAL_HEAD = ["pde", "view", "arm", "sample_id", "regime", "rel_l2_joint", "h1", "h2", "h3", "first_bank_row", "first_distance"]   # :389
ARM_LABELS = {"retrieval_t0": ("retrieval_obs", "reference", ("P-FCST",)),
              "retrieval_ext": ("retrieval_obs_extended_bank", "reference", ("P-FCST",)),
              "oracle_full_t0": ("diag:oracle_full_u0", "privileged_diagnostic", ("P-ORACLE",)),
              "oracle_full_ext": ("diag:oracle_full_u0_extended_bank", "privileged_diagnostic", ("P-ORACLE",)),
              "train_mean_future": ("train_mean_future", "reference", ("P-FCST",))}
GROUPS = {"heat": "translations x D4 x {+u, -u} (pdeobs.pdes.heat: u_t = D Lap u; linear, isotropic, periodic square)",
          "reaction_diffusion": "translations x D4 x {+u, -u} (pdeobs.pdes.reaction_diffusion: u_t = D Lap u + r (u - u^3); isotropic, odd reaction)",
          "burgers": "translations x {identity, transpose, rot180 with -u, anti-transpose with -u} (pdeobs.pdes.burgers: u_t + u (u_x + u_y) = "
                     "nu Lap u; single-axis reflections and quarter turns are not symmetries)",
          "navier_stokes": "D4 acting on the vorticity as a pseudoscalar (rotations +w, reflections -w), each element with the translations that "
                           "map the forcing 0.1 (sin 2 pi (x + y) + cos 2 pi (x + y)) on the generator's cell-centred grid (pdeobs.pdes.common.grid) "
                           "onto itself; computed numerically, elements without such a translation are dropped",
          "kuramoto_sivashinsky": "translations x {identity, parity (x, u) -> (-x, -u)} (pf5.ks: u_t + u u_x + u_xx + u_xxxx = 0, "
                                  "periodic)"}                                          # rex/stageF.py:566-574
RULES = {"bands": "development bands (quantiles of the nearest raw distance of the development parents) are frozen before any test distance",
         "search": "exhaustive and exact: every bank frame, every allowed shift, float64 FFT cross-correlation; winners recomputed directly",
         "self_match": "a development query's own trajectory is excluded from every bank",
         "statistics": "test vs development: median difference (separate regime-stratified bootstraps, B %d, seeds 0 / 1), Cliff's delta "
                       "(500 of the same resamples), two-sample KS, quantiles, shares below the development 1 %% / 5 %% quantiles" % BOOT,
         "retrieval": "settings (mode, k, weight) chosen on the development partition only; oracle arms are diagnostics, never selectors",
         "limit": "saved frames only; continuous-time orbit intersections are not excluded by a saved-frame audit",
         "test_selection": "none"}


# ---------------------------------------------------------------------------------------------------------------- small helpers
def quant(x) -> dict[str, float]:
    """reb/overlap.py:35-36."""
    return {str(q): float(np.quantile(np.asarray(x, dtype=np.float64), q)) for q in QS}


def finite_or_none(x):
    """reb/overlap.py:257-259."""
    x = float(x)
    return x if np.isfinite(x) else None


def by_group(errs: Mapping[str, float], group: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """reb/overlap.py:262-266: n and mean of the errors per group label."""
    g: dict[str, list] = {}
    for s, e in errs.items():
        g.setdefault(str(group[s]), []).append(e)
    return {k: {"n": len(v), "mean": float(np.mean(v))} for k, v in sorted(g.items())}


def _file_ref(p) -> dict[str, Any]:
    from ..rules import sha256_file
    p = Path(p)
    return {"path": str(p), "sha256": sha256_file(p) if p.exists() else None}


# ---------------------------------------------------------------------------------------------------------------- data (2D paper slice)
def load_family(pde: str, data_root: str | Path):
    """reb/overlap.py:39-66: all 2,000 records of the macrodomain through the dataset's own state view (NS vorticity, others
    native): trajectories (N, T, H, W, C) float32, metadata, the exact split (stable_split, seed 20260804) and its receipt."""
    from ...dataset import BenchmarkDataset
    from ...one_setting import stable_split
    base = Path(data_root) / pde / BOUNDARY[pde] / "smooth_grf"
    shards = sorted(base.glob("*/shard_*.h5"))
    if len(shards) != 12:
        raise FileNotFoundError("expected 12 shards under %s" % base)
    rep = "vorticity" if pde == "navier_stokes" else "native"
    ds = BenchmarkDataset(shards, task="rollout", horizon=3, history_steps=1, seed=CAMPAIGN_SEED, mask={"protocol": "random_3pct", "ratio": 0.5},
                          state_representation=rep)
    if len(ds) != 2000:
        raise RuntimeError("expected 2,000 records, found %d" % len(ds))
    trajs, metas = [], []
    for i in range(len(ds)):
        s = ds.base[ds.indices[i]]
        md = dict(s.metadata)
        _, tr = ds._state_view(np.asarray(s.condition), np.asarray(s.trajectory), md)
        trajs.append(np.asarray(tr, dtype=np.float32))
        metas.append(md)
    ids = [str(m["sample_id"]) for m in metas]
    if len(set(ids)) != 2000:
        raise RuntimeError("identities are not 2,000 distinct")
    identity = "%s|%s|smooth_grf" % (pde, BOUNDARY[pde])
    train, test, receipt = stable_split(ds.metadata, CAMPAIGN_SEED, identity)
    traj = np.stack(trajs)
    if traj.ndim != 5:
        raise RuntimeError("expected (N, T, H, W, C), got %s" % (traj.shape,))
    return traj, metas, np.asarray(train), np.asarray(test), receipt


def dev_split(pde: str, metas: Sequence[Mapping[str, Any]], train: Sequence[int]):
    """reb/overlap.py:69-73: the executed development partition (1,500 / 300 of the 1,800 training records, seed 9101)."""
    from ...revision.contracts import dev_partition
    records = [(int(i), metas[int(i)]["sample_id"], metas[int(i)]["regime"]) for i in train]
    dev_train, dev_val, receipt = dev_partition(records, pde, any_count=False)
    return np.asarray(dev_train), np.asarray(dev_val), receipt


def check_partition(train, dev_train, dev_val, test) -> None:
    """reb/overlap.py:279-280: dev_train + dev_val = train, and train and test are disjoint."""
    if set(map(int, dev_train)) | set(map(int, dev_val)) != set(map(int, train)) or set(map(int, train)) & set(map(int, test)):
        raise RuntimeError("partition violated")


def time_offsets(metas: Sequence[Mapping[str, Any]], rows: Sequence[int]) -> dict[str, Any]:
    """reb/overlap.py:232-242: stored physical times; the extended bank needs equal offsets across frames and records."""
    offs, grids = set(), set()
    for i in rows:
        tv = metas[int(i)].get("stored_time_values")
        if tv is None:
            return {"distinct_time_grids": None, "distinct_offset_patterns": None, "uniform_within_record": None,
                    "note": "stored_time_values missing"}
        tv = np.asarray(tv, dtype=np.float64)
        offs.add(tuple(np.round(np.diff(tv), 9).tolist()))
        grids.add(tuple(np.round(tv, 9).tolist()))
    return {"distinct_time_grids": len(grids), "distinct_offset_patterns": len(offs), "uniform_within_record": all(len(set(o)) == 1 for o in offs),
            "first_grid": list(next(iter(grids)))[:6]}


def extended_bank_allowed(times_train: Mapping[str, Any], times_test: Mapping[str, Any], frames: int) -> bool:
    """reb/overlap.py:286: the extended bank needs one offset pattern (train and test), uniform within a record, T >= 5."""
    return (times_train["distinct_offset_patterns"] == 1 and bool(times_train["uniform_within_record"])
            and times_test["distinct_offset_patterns"] == 1 and frames >= 5)


def split_lineage(metas: Sequence[Mapping[str, Any]], train: Sequence[int], test: Sequence[int]) -> dict[str, int]:
    """reb/overlap.py:289-291: generator-seed and identity overlap between the training and test records."""
    seeds_train = {metas[int(i)].get("seed") for i in train}
    seeds_test = {metas[int(i)].get("seed") for i in test}
    return {"generator_seed_overlap_train_test": len(seeds_train & seeds_test), "distinct_seeds_train": len(seeds_train),
            "distinct_seeds_test": len(seeds_test),
            "sample_id_overlap": len({metas[int(i)]["sample_id"] for i in train} & {metas[int(i)]["sample_id"] for i in test})}


# ---------------------------------------------------------------------------------------------------------------- exact hashes
def frame_hash(a: np.ndarray) -> str:
    """reb/overlap.py:76-77: SHA-256 of the canonical float32 little-endian bytes of a frame."""
    return hashlib.sha256(np.asarray(a, dtype="<f4").tobytes()).hexdigest()


def exact_audit(traj: np.ndarray, train: Sequence[int], test: Sequence[int]) -> dict[str, Any]:
    """reb/overlap.py:80-98 (verbatim): hash table of every saved training frame; the test initial states and (separately)
    every saved test frame are looked up; hits of the initial states are verified numerically."""
    n_frames = traj.shape[1]
    table: dict[str, list] = {}
    for i in train:
        for t in range(n_frames):
            table.setdefault(frame_hash(traj[i, t]), []).append((int(i), t))
    hits, other = [], 0
    for j in test:
        for t in range(n_frames):
            for (i, tt) in table.get(frame_hash(traj[j, t]), []):
                if t == 0:
                    hits.append({"test_index": int(j), "train_index": i, "train_frame": tt,
                                 "numerically_equal": bool(np.array_equal(traj[j, 0], traj[i, tt]))})
                else:
                    other += 1
    dup_bank = sum(len(v) - 1 for v in table.values() if len(v) > 1)
    test_hashes = [frame_hash(traj[j, 0]) for j in test]
    return {"bank_frames": int(len(train) * n_frames), "distinct_bank_hashes": len(table), "duplicate_bank_frames": dup_bank,
            "test_states": int(len(test)),
            "test_duplicates_among_themselves": len(test_hashes) - len(set(test_hashes)), "hash_hits_u0": len(hits),
            "numerically_equal_hits_u0": sum(h["numerically_equal"] for h in hits), "hits": hits[:50], "hash_hits_later_test_frames": other,
            "scan": "complete: every saved frame of every training and test record"}


# ---------------------------------------------------------------------------------------------------------------- raw near states (rev)
def near_blocked(queries: np.ndarray, bank: np.ndarray, block: int = 2000) -> dict[str, np.ndarray]:
    """reb/overlap.py:101-127 (verbatim): exhaustive nearest bank row of every query in relative L2 ||q - v|| / ||q|| and the
    most cosine-similar row; queries (Q, d), bank (B, d), float64, blocked; winners recomputed in original coordinates."""
    q = np.asarray(queries, dtype=np.float64)
    qn2 = (q * q).sum(1)
    qn = np.sqrt(qn2)
    best, arg = np.full(len(q), np.inf), np.full(len(q), -1, dtype=np.int64)
    cbest, carg = np.full(len(q), -np.inf), np.full(len(q), -1, dtype=np.int64)
    for s in range(0, len(bank), block):
        b = np.asarray(bank[s:s + block], dtype=np.float64)
        bn2 = (b * b).sum(1)
        ip = q @ b.T
        d2 = np.maximum(qn2[:, None] + bn2[None, :] - 2.0 * ip, 0.0)
        k = d2.argmin(1)
        v = d2[np.arange(len(q)), k]
        better = v < best
        best[better] = v[better]
        arg[better] = k[better] + s
        c = ip / np.maximum(qn[:, None] * np.sqrt(bn2)[None, :], EPS)
        k = c.argmax(1)
        v = c[np.arange(len(q)), k]
        better = v > cbest
        cbest[better] = v[better]
        carg[better] = k[better] + s
    v = np.asarray(bank[arg], dtype=np.float64)
    diff = np.sqrt(((q - v) ** 2).sum(1))
    vn = np.sqrt((v * v).sum(1))
    return {"arg": arg, "raw": diff / np.maximum(qn, EPS), "sym": diff / np.maximum(0.5 * (qn + vn), EPS),
            "cos": (q * v).sum(1) / np.maximum(qn * vn, EPS), "amp": vn / np.maximum(qn, EPS), "cos_best": cbest, "cos_arg": carg}


def development_bands(dev_all_raw: np.ndarray, dev_exp_raw: np.ndarray, regime_dev: Sequence[str]) -> dict[str, Any]:
    """reb/overlap.py:299-300: proximity bands from the development partition (written before any test distance)."""
    regime_dev = np.asarray(regime_dev)
    return {"numeric_exact_tolerance": TOL_EXACT,
            "quantiles_of": "nearest raw relative distance of the 300 development parents to the 1,500 development-training trajectories, "
                            "all stored frames",
            "q": {str(q): float(np.quantile(dev_all_raw, q)) for q in (0.01, 0.05, 0.25, 0.5)}, "dev_min": float(dev_all_raw.min()),
            "dev_median_exposed": float(np.median(dev_exp_raw)),
            "dev_by_regime": {r: quant(dev_all_raw[regime_dev == r]) for r in sorted(set(regime_dev.tolist()))}}


def band_edges(bands: Mapping[str, Any]) -> list[float]:
    """reb/overlap.py:302."""
    return sorted({0.0, TOL_EXACT, bands["q"]["0.01"], bands["q"]["0.05"], bands["q"]["0.25"], bands["q"]["0.5"]}) + [float("inf")]


def band_index(raw: float, edges: Sequence[float]) -> int:
    """reb/overlap.py:311."""
    return int(np.searchsorted(edges, float(raw), side="right") - 1)


def near_state_audit(traj: np.ndarray, metas: Sequence[Mapping[str, Any]], train, dev_train, dev_val, test, *, pde: str,
                     bands_out: str | Path | None = None) -> dict[str, Any]:
    """Stages B / C of reb/overlap.py:run_pde (295-326, verbatim): development bands (written to ``bands_out`` once, BEFORE
    any test distance), the nearest training states of the test initial states (all stored frames, exposed frames 0-3,
    frame 0), the near_states rows (NEAR_STATES_HEAD) and the near report (counts per band, quantiles, cross-bank and
    same-bank KS)."""
    from scipy.stats import ks_2samp
    from ..rules import utc, write_once_json
    T = traj.shape[1]
    d_state = int(np.prod(traj.shape[2:]))
    q_dev = traj[dev_val, 0].reshape(len(dev_val), d_state)
    dev_all = near_blocked(q_dev, traj[dev_train].reshape(len(dev_train) * T, d_state))
    dev_exp = near_blocked(q_dev, traj[dev_train][:, :EXPOSED].reshape(len(dev_train) * EXPOSED, d_state))
    regime_dev = np.asarray([metas[int(j)]["regime"] for j in dev_val])
    bands = development_bands(dev_all["raw"], dev_exp["raw"], regime_dev)
    bands["frozen_utc"] = utc()
    if bands_out is not None:
        write_once_json(bands_out, bands)
    edges = band_edges(bands)
    q_test = traj[test, 0].reshape(len(test), d_state)
    near_all = near_blocked(q_test, traj[train].reshape(len(train) * T, d_state))
    near_exp = near_blocked(q_test, traj[train][:, :EXPOSED].reshape(len(train) * EXPOSED, d_state))
    near_t0 = near_blocked(q_test, traj[train][:, 0].reshape(len(train), d_state))
    test_ids = [str(metas[int(j)]["sample_id"]) for j in test]
    regimes = {s: metas[int(j)]["regime"] for s, j in zip(test_ids, test)}
    reg_arr = np.asarray([regimes[s] for s in test_ids])
    band_of = {s: band_index(near_all["raw"][k], edges) for k, s in enumerate(test_ids)}
    rows = []
    for k, sid in enumerate(test_ids):
        arg = int(near_all["arg"][k])
        i, tt = arg // T, arg % T
        arge = int(near_exp["arg"][k])
        rows.append([pde, sid, regimes[sid], float(near_all["raw"][k]), float(near_all["sym"][k]), float(near_all["cos"][k]),
                     float(near_all["amp"][k]), float(near_all["cos_best"][k]), str(metas[int(train[i])]["sample_id"]), tt,
                     metas[int(train[i])]["regime"], float(near_exp["raw"][k]), arge % EXPOSED, float(near_t0["raw"][k]), band_of[sid]])
    ks = ks_2samp(near_all["raw"], dev_all["raw"])
    near_same_bank = near_blocked(q_test, traj[dev_train].reshape(len(dev_train) * T, d_state))  # like for like: the 1,500-trajectory bank
    ks_same = ks_2samp(near_same_bank["raw"], dev_all["raw"])
    near = {"edges": [e if np.isfinite(e) else "inf" for e in edges], "counts_all_frames": np.histogram(near_all["raw"], bins=edges)[0].tolist(),
            "counts_exposed": np.histogram(near_exp["raw"], bins=edges)[0].tolist(), "quantiles_all": quant(near_all["raw"]),
            "quantiles_exposed": quant(near_exp["raw"]), "quantiles_t0": quant(near_t0["raw"]), "quantiles_amp_all": quant(near_all["amp"]),
            "quantiles_cos_all": quant(near_all["cos"]), "quantiles_cos_best_all": quant(near_all["cos_best"]),
            "match_frame_hist_all": np.bincount(near_all["arg"] % T, minlength=T).tolist(),
            "same_regime_share": float(np.mean([metas[int(train[int(near_all["arg"][k]) // T])]["regime"] == regimes[s]
                                                for k, s in enumerate(test_ids)])),
            "by_regime_all": {r: quant(near_all["raw"][reg_arr == r]) for r in sorted(set(regimes.values()))},
            "dev_control_quantiles_all": quant(dev_all["raw"]),
            "ks_test_vs_dev_control": {"statistic": float(ks.statistic), "p": float(ks.pvalue),
                                       "note": "test states see the larger 1,800-trajectory bank"},
            "ks_same_bank": {"statistic": float(ks_same.statistic), "p": float(ks_same.pvalue),
                             "quantiles_test_same_bank": quant(near_same_bank["raw"])},
            "search": "exhaustive blocked, float64; winners recomputed in original coordinates",
            "limit": "saved frames only; continuous-time orbit intersections are not excluded by a saved-frame audit"}
    return {"bands": bands, "edges": edges, "rows": rows, "head": list(NEAR_STATES_HEAD), "near": near, "band_of": band_of, "test_ids": test_ids,
            "regimes": regimes, "near_all": near_all}


def v2_ns_near(view_dir: str | Path) -> dict[str, Any]:
    """reb/overlap.py:397-425 (without the writer): V2 NS (t4 view, frames 0-3): test initial states against every frame of the
    training parents, validation parents as the control; exact hash hits of the test initial states."""
    import h5py
    view = Path(view_dir)
    trajs = {"train": [], "validation": [], "test": []}
    for p in sorted(view.rglob("*.h5")):
        with h5py.File(p, "r") as f:
            md = [json.loads(x.decode() if isinstance(x, bytes) else x) for x in f["metadata"][()]]
            t = f["trajectory"][()]
        for k, m in enumerate(md):
            s = m.get("split")
            if s in trajs:
                trajs[s].append(np.asarray(t[k], dtype=np.float32))
    if not trajs["test"]:
        raise RuntimeError("no test records under %s" % view)
    tr = np.stack(trajs["train"])
    n, T = tr.shape[:2]
    bank = tr.reshape(n * T, -1)
    out = {}
    for part in ("validation", "test"):
        q = np.stack([x[0] for x in trajs[part]]).reshape(len(trajs[part]), -1)
        nb = near_blocked(q, bank, block=1000)
        out[part] = {"n": len(q), "quantiles": quant(nb["raw"]), "match_frame_hist": np.bincount(nb["arg"] % T, minlength=T).tolist(),
                     "max_cos": float(nb["cos_best"].max())}
    hashes = {frame_hash(tr[i, tt]) for i in range(n) for tt in range(T)}
    test_hits = sum(1 for x in trajs["test"] if frame_hash(x[0]) in hashes)
    return {"view": str(view), "train_parents": n, "frames": T, "exact_hash_hits_test_u0": test_hits, "near": out}


# ---------------------------------------------------------------------------------------------------------------- symmetry groups (x5)
def d4_elements(dim: int):
    """rex/stageF.py:587-596 (_d4): [(name, fn, det)] point-group elements on the last ``dim`` axes (1D: identity and the
    node-grid parity j -> -j)."""
    if dim == 1:
        return [("id", lambda x: x, 1), ("flip", lambda x: np.roll(x[..., ::-1], 1, axis=-1), -1)]
    ax = (-2, -1)
    return [("id", lambda x: x, 1), ("rot90", lambda x: np.rot90(x, 1, axes=ax), 1), ("rot180", lambda x: np.rot90(x, 2, axes=ax), 1),
            ("rot270", lambda x: np.rot90(x, 3, axes=ax), 1), ("flip_x", lambda x: x[..., ::-1], -1), ("flip_y", lambda x: x[..., ::-1, :], -1),
            ("transpose", lambda x: np.swapaxes(x, -2, -1), -1),
            ("antitranspose", lambda x: np.rot90(np.swapaxes(x, -2, -1), 2, axes=ax), -1)]


def ns_forcing(h: int, w: int) -> np.ndarray:
    """rex/stageF.py:599-603: the NS generator's forcing on its cell-centred grid (rows y, columns x)."""
    y, x = np.meshgrid((np.arange(h) + 0.5) / h, (np.arange(w) + 0.5) / w, indexing="ij")
    return NS_FORCING_AMPLITUDE * (np.sin(2 * np.pi * (x + y)) + np.cos(2 * np.pi * (x + y)))


def allowed_shifts(field: np.ndarray, transformed: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """rex/stageF.py:606-622 (verbatim): flat shifts t (np.roll by np.unravel_index(t, shape)) with roll(transformed, t) == field
    (max abs difference <= tol * max |field|): candidates from the FFT cross-correlation, each verified directly."""
    field = np.asarray(field, dtype=np.float64)
    transformed = np.asarray(transformed, dtype=np.float64)
    shape = field.shape
    c = np.fft.irfftn(np.fft.rfftn(field) * np.conj(np.fft.rfftn(transformed)), s=shape)
    n2 = float((field ** 2).sum())
    d2 = (n2 + float((transformed ** 2).sum()) - 2.0 * c).reshape(-1)
    scale = float(np.abs(field).max()) or 1.0
    out = []
    for t in np.flatnonzero(d2 <= 1e-6 * max(n2, 1e-300)):
        w = np.roll(transformed, shift=np.unravel_index(int(t), shape), axis=tuple(range(len(shape))))
        if float(np.abs(w - field).max()) <= tol * scale:
            out.append(int(t))
    return np.asarray(out, dtype=np.int64)


def family_elements(family: str, shape: Sequence[int]):
    """rex/stageF.py:625-648 (verbatim): [(name, fn, signs, shifts)] of the declared group; shifts None = every periodic shift."""
    els = d4_elements(len(shape))
    by = {n: fn for n, fn, _ in els}
    if family in ("heat", "reaction_diffusion"):
        return [(n, fn, (1, -1), None) for n, fn, _ in els]
    if family == "burgers":
        return [("id", by["id"], (1,), None), ("transpose", by["transpose"], (1,), None),
                ("rot180", by["rot180"], (-1,), None), ("antitranspose", by["antitranspose"], (-1,), None)]
    if family == "kuramoto_sivashinsky":
        return [("id", by["id"], (1,), None), ("flip", by["flip"], (-1,), None)]
    if family == "navier_stokes":
        f = ns_forcing(*shape)
        out = []
        for n, fn, det in els:
            sign = 1 if det > 0 else -1
            sh = allowed_shifts(f, sign * fn(f))
            if len(sh):
                out.append((n, fn, (sign,), np.asarray(sh)))
        if not out or out[0][0] != "id":
            raise RuntimeError("NS forcing: the identity element has no allowed shift (forcing definition wrong)")
        return out
    raise ValueError(family)


def _best_corr(C, signs):
    """rex/stageF.py:651-663: per (query, frame) the max over shifts (last axis) and signs of sign * C: (value, index, sign)."""
    import torch
    if tuple(signs) == (1,):
        v, a = C.max(2)
        return v, a, torch.ones_like(a)
    if tuple(signs) == (-1,):
        v, a = (-C).max(2)
        return v, a, -torch.ones_like(a)
    vmax, amax = C.max(2)
    vmin, amin = C.min(2)
    use = vmax >= -vmin
    return torch.where(use, vmax, -vmin), torch.where(use, amax, amin), torch.where(use, torch.ones_like(amax), -torch.ones_like(amax))


def overlap_search(Q: np.ndarray, B: np.ndarray, bank_traj: np.ndarray, q_traj: np.ndarray, subsets: Mapping[str, np.ndarray], family: str,
                   device: str = "cpu", q_chunk: int = 8, b_chunk: int = 256, raw_chunk: int = 2048) -> dict:
    """rex/stageF.py:666-750 (verbatim): exhaustive nearest bank frame of every query for every (variant, subset).

    Q (nq, *S) and B (nb, *S) float arrays; bank_traj (nb,) trajectory index of each bank frame; q_traj (nq,) the trajectory
    index of each query (a bank frame of the same trajectory is never a match: self-match exclusion); subsets {name: bool (nb,)}.
    Variants raw, translations, group (+ group_scale for heat). Returns {(variant, subset): {"d2": (nq,) search value, "frame",
    "element" (-1 = raw identity), "sign", "shift"}} with d2 = ||q - s g(v)||^2 (l2 variants) or 1 - rho^2 (group_scale), and
    "_elements" (name, signs, allowed shift count) of the group."""
    import torch
    dev = torch.device(device)
    Q = np.ascontiguousarray(Q, dtype=np.float64)
    shape = tuple(Q.shape[1:])
    nd = len(shape)
    nq, nb = len(Q), len(B)
    els = family_elements(family, shape)
    variants = ["raw", "translations", "group"] + (["group_scale"] if family == "heat" else [])
    names = list(subsets)
    smask = {s: torch.as_tensor(np.asarray(subsets[s], dtype=bool), device=dev) for s in names}
    btraj = torch.as_tensor(np.asarray(bank_traj, dtype=np.int64), device=dev)
    qtraj = torch.as_tensor(np.asarray(q_traj, dtype=np.int64), device=dev)
    inf = float("inf")
    best = {(v, s): {"d2": torch.full((nq,), inf, dtype=torch.float64, device=dev), "frame": torch.full((nq,), -1, dtype=torch.int64, device=dev),
                     "element": torch.full((nq,), -1, dtype=torch.int64, device=dev), "sign": torch.ones(nq, dtype=torch.int64, device=dev),
                     "shift": torch.zeros(nq, dtype=torch.int64, device=dev)} for v in variants for s in names}
    Qt = torch.as_tensor(Q, device=dev)
    qn2 = (Qt * Qt).reshape(nq, -1).sum(1)

    def update(variant, val, q0, q1, b0, b1, el, sign, shift):
        for s in names:
            valid = smask[s][b0:b1][None, :] & (btraj[b0:b1][None, :] != qtraj[q0:q1][:, None])
            vv = torch.where(valid, val, torch.full_like(val, inf))
            m, j = vv.min(1)
            cur = best[(variant, s)]
            better = m < cur["d2"][q0:q1]
            if bool(better.any()):
                idx = torch.nonzero(better).flatten()
                jj = j[idx]
                cur["d2"][q0 + idx] = m[idx]
                cur["frame"][q0 + idx] = b0 + jj
                cur["element"][q0 + idx] = el
                cur["sign"][q0 + idx] = sign[idx, jj] if torch.is_tensor(sign) else int(sign)
                cur["shift"][q0 + idx] = shift[idx, jj] if torch.is_tensor(shift) else int(shift)

    Qf = Qt.reshape(nq, -1)
    for b0 in range(0, nb, raw_chunk):
        b1 = min(nb, b0 + raw_chunk)
        Bt = torch.as_tensor(np.ascontiguousarray(B[b0:b1], dtype=np.float64).reshape(b1 - b0, -1), device=dev)
        d2 = qn2[:, None] + (Bt * Bt).sum(1)[None, :] - 2.0 * (Qf @ Bt.T)
        update("raw", d2, 0, nq, b0, b1, -1, 1, 0)
    dims = tuple(range(1, 1 + nd))
    cdims = tuple(range(2, 2 + nd))
    QF = torch.fft.rfftn(Qt, dim=dims)
    for ei, (name, fn, signs, shifts) in enumerate(els):
        sh = None if shifts is None else torch.as_tensor(np.asarray(shifts, dtype=np.int64), device=dev)
        for b0 in range(0, nb, b_chunk):
            b1 = min(nb, b0 + b_chunk)
            Bt = torch.as_tensor(np.ascontiguousarray(fn(np.asarray(B[b0:b1], dtype=np.float64))), device=dev)
            bn2 = (Bt * Bt).reshape(b1 - b0, -1).sum(1)
            BFc = torch.fft.rfftn(Bt, dim=dims).conj()
            for q0 in range(0, nq, q_chunk):
                q1 = min(nq, q0 + q_chunk)
                C = torch.fft.irfftn(QF[q0:q1, None] * BFc[None], s=shape, dim=cdims).reshape(q1 - q0, b1 - b0, -1)
                if sh is not None:
                    C = C[:, :, sh]
                base = qn2[q0:q1, None] + bn2[None, :]
                val, arg, sgn = _best_corr(C, signs)
                update("group", base - 2.0 * val, q0, q1, b0, b1, ei, sgn, arg if sh is None else sh[arg])
                if name == "id":
                    if tuple(signs) == (1,):
                        update("translations", base - 2.0 * val, q0, q1, b0, b1, ei, sgn, arg if sh is None else sh[arg])
                    else:
                        v1, a1, s1 = _best_corr(C, (1,))
                        update("translations", base - 2.0 * v1, q0, q1, b0, b1, ei, s1, a1 if sh is None else sh[a1])
                if "group_scale" in variants:
                    amax, aA = C.abs().max(2)
                    cA = torch.gather(C, 2, aA.unsqueeze(2)).squeeze(2)
                    rho2 = (amax * amax) / torch.clamp(qn2[q0:q1, None] * bn2[None, :], min=1e-300)
                    update("group_scale", torch.clamp(1.0 - rho2, min=0.0), q0, q1, b0, b1, ei,
                           torch.where(cA >= 0, torch.ones_like(aA), -torch.ones_like(aA)), aA if sh is None else sh[aA])
            del Bt, BFc
    out = {k: {kk: vv.cpu().numpy() for kk, vv in v.items()} for k, v in best.items()}
    out["_elements"] = [(n, list(s), "all" if sh is None else int(len(sh))) for n, _fn, s, sh in els]
    return out


def exact_distance(q: np.ndarray, v: np.ndarray, fn, sign: int, t: int, metric: str = "l2") -> float:
    """rex/stageF.py:753-763 (verbatim): ||q - sign * roll(fn(v), t)|| / ||q|| (metric l2) or min_a ||q - a roll(fn(v), t)|| /
    ||q|| (metric scale), float64."""
    q = np.asarray(q, dtype=np.float64)
    w = np.asarray(fn(np.asarray(v, dtype=np.float64)), dtype=np.float64)
    w = np.roll(w, shift=np.unravel_index(int(t), w.shape), axis=tuple(range(w.ndim)))
    if metric == "l2":
        r = q - float(sign) * w
    else:
        r = q - float((q * w).sum() / max(float((w * w).sum()), 1e-300)) * w
    return float(np.sqrt((r * r).sum()) / max(float(np.sqrt((q * q).sum())), 1e-300))


# ---------------------------------------------------------------------------------------------------------------- statistics (x5)
def cliffs_delta(x, y) -> float:
    """rex/stageF.py:766-773 (verbatim): P(x > y) - P(x < y) over all pairs (ties count zero), O(n log n)."""
    x = np.asarray(x, dtype=np.float64)
    ys = np.sort(np.asarray(y, dtype=np.float64))
    gt = np.searchsorted(ys, x, side="left").sum()
    lt = (len(ys) - np.searchsorted(ys, x, side="right")).sum()
    return float((gt - lt) / (len(x) * len(ys)))


def two_sample(dev, test, dev_reg=None, test_reg=None, boot: int = BOOT) -> dict[str, Any]:
    """rex/stageF.py:776-804 (verbatim): test vs development distances: medians, median difference with the percentile interval
    of separate regime-stratified bootstraps (ParentResamples over positions, seeds 0 / 1), Cliff's delta with an interval
    from the first min(B, 500) resamples, two-sample KS (scipy.stats.ks_2samp), quantiles, shares below the development 1 %
    / 5 % quantiles and medians by regime."""
    from scipy.stats import ks_2samp
    from ...revision.stats import ParentResamples
    dev, test = np.asarray(dev, dtype=np.float64), np.asarray(test, dtype=np.float64)
    dreg = list(dev_reg) if dev_reg is not None else ["all"] * len(dev)
    treg = list(test_reg) if test_reg is not None else ["all"] * len(test)
    rd = ParentResamples([str(i) for i in range(len(dev))], {str(i): dreg[i] for i in range(len(dev))}, boot=boot, seed=0)
    rt = ParentResamples([str(i) for i in range(len(test))], {str(i): treg[i] for i in range(len(test))}, boot=boot, seed=1)
    dv = dev[[int(x) for x in rd.ids]]
    tv = test[[int(x) for x in rt.ids]]
    bm = np.median(tv[rt.R], axis=1) - np.median(dv[rd.R], axis=1)
    nb = min(boot, 500)
    bc = np.array([cliffs_delta(tv[rt.R[b]], dv[rd.R[b]]) for b in range(nb)])
    ks = ks_2samp(test, dev)
    qs = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 1.0)
    by = {}
    for r in sorted(set(dreg) | set(treg)):
        x = dev[[i for i, g in enumerate(dreg) if g == r]]
        y = test[[i for i, g in enumerate(treg) if g == r]]
        by[r] = {"n_dev": int(len(x)), "n_test": int(len(y)), "median_dev": float(np.median(x)) if len(x) else None,
                 "median_test": float(np.median(y)) if len(y) else None}
    return {"n_dev": int(len(dev)), "n_test": int(len(test)), "median_dev": float(np.median(dev)), "median_test": float(np.median(test)),
            "median_diff": float(np.median(test) - np.median(dev)), "median_diff_ci95": [float(x) for x in np.quantile(bm, [0.025, 0.975])],
            "cliffs_delta": cliffs_delta(test, dev), "cliffs_delta_ci95": [float(x) for x in np.quantile(bc, [0.025, 0.975])],
            "cliffs_delta_boot": int(nb), "ks_statistic": float(ks.statistic), "ks_p": float(ks.pvalue),
            "quantiles_dev": {str(q): float(np.quantile(dev, q)) for q in qs}, "quantiles_test": {str(q): float(np.quantile(test, q)) for q in qs},
            "share_test_below_dev_q01": float((test < np.quantile(dev, 0.01)).mean()),
            "share_test_below_dev_q05": float((test < np.quantile(dev, 0.05)).mean()), "by_regime": by}


# ---------------------------------------------------------------------------------------------------------------- queries and banks (x5)
def family_data_2d(traj: np.ndarray, metas: Sequence[Mapping[str, Any]], train, dev_train, dev_val, test, *, receipt: Mapping | None = None,
                   dev_receipt: Mapping | None = None) -> dict[str, Any]:
    """rex/stageF.py:827-848 (verbatim, arrays in): queries (development then test initial states, float64), bank frames of
    the 1,800 training trajectories with trajectory / frame indices, the four bank subsets and the receipt."""
    if traj.shape[-1] != 1:
        raise RuntimeError("expected a scalar state, got %s" % (traj.shape,))
    tr, dt, dv, te = (np.asarray(x, dtype=np.int64) for x in (train, dev_train, dev_val, test))
    if set(dt.tolist()) | set(dv.tolist()) != set(tr.tolist()) or set(dt.tolist()) & set(dv.tolist()) or set(tr.tolist()) & set(te.tolist()):
        raise RuntimeError("partition violated")
    T = traj.shape[1]
    q_idx = np.concatenate([dv, te])
    bank_traj = np.repeat(tr, T)
    bank_frame = np.tile(np.arange(T), len(tr))
    in_dt = np.isin(bank_traj, dt)
    return {"Q": traj[q_idx, 0, ..., 0].astype(np.float64), "q_ids": [str(metas[int(j)]["sample_id"]) for j in q_idx],
            "q_part": ["dev"] * len(dv) + ["test"] * len(te), "q_reg": [str(metas[int(j)]["regime"]) for j in q_idx], "q_traj": q_idx,
            "B": traj[tr][..., 0].reshape(len(tr) * T, *traj.shape[2:4]), "bank_traj": bank_traj, "bank_frame": bank_frame,
            "traj_ids": [str(m["sample_id"]) for m in metas], "frames": T,
            "subsets": {"train1800_all": np.ones(len(bank_traj), dtype=bool), "train1800_exposed": bank_frame < EXPOSED,
                        "devtrain1500_all": in_dt, "devtrain1500_exposed": in_dt & (bank_frame < EXPOSED)},
            "receipt": {"split": {k: (receipt or {}).get(k) for k in ("test_sample_ids_sha256", "train_sample_ids_sha256", "seed")},
                        "dev_receipt": dev_receipt, "train": int(len(tr)), "dev_train": int(len(dt)), "dev": int(len(dv)), "test": int(len(te))}}


def family_data_ks(u: np.ndarray, ids: Sequence[str], split: Sequence[str], *, frame_dt: float | None = None,
                   source: Mapping | None = None) -> dict[str, Any]:
    """rex/stageF.py:810-826 (verbatim, arrays in): the KS queries (300 validation then 300 test initial states) and the bank of
    the 1,800 training parents (no self-match possible)."""
    u = np.asarray(u, dtype=np.float64)
    ids = [str(x) for x in ids]
    split = np.array([str(x) for x in split])
    tr, va, te = (np.flatnonzero(split == s) for s in ("train", "validation", "test"))
    if set(tr.tolist()) & (set(va.tolist()) | set(te.tolist())) or not (len(tr) and len(va) and len(te)):
        raise RuntimeError("KS splits overlap or are empty")
    T = u.shape[1]
    q_idx = np.concatenate([va, te])
    bank_traj = np.repeat(tr, T)
    bank_frame = np.tile(np.arange(T), len(tr))
    return {"Q": u[q_idx, 0], "q_ids": [ids[i] for i in q_idx], "q_part": ["dev"] * len(va) + ["test"] * len(te),
            "q_reg": ["ks"] * len(q_idx), "q_traj": q_idx, "B": u[tr].reshape(len(tr) * T, *u.shape[2:]), "bank_traj": bank_traj,
            "bank_frame": bank_frame, "traj_ids": ids, "frames": T,
            "subsets": {"train1800_all": np.ones(len(bank_traj), dtype=bool), "train1800_exposed": bank_frame < EXPOSED},
            "receipt": {"source": dict(source or {}), "frame_dt": None if frame_dt is None else float(frame_dt), "train": int(len(tr)),
                        "dev": int(len(va)), "test": int(len(te))}}


def load_overlap_family(family: str, *, data_root: str | Path | None = None, ks_npz: str | Path | None = None) -> dict[str, Any]:
    """rex/stageF.py:807-848: the queries and banks of one family from the paper data root (2D; load_family + dev_split) or the
    PF5 KS store (pf5_ks_v1.npz: u, ids, split, frame_dt)."""
    if family == "kuramoto_sivashinsky":
        if ks_npz is None:
            raise ValueError("the KS family needs ks_npz (pf5_ks_v1.npz)")
        z = np.load(ks_npz)
        return family_data_ks(z["u"], [str(x) for x in z["ids"]], [str(x) for x in z["split"]], frame_dt=float(z["frame_dt"]),
                              source=_file_ref(ks_npz))
    if data_root is None:
        raise ValueError("2D families need the paper data root (<root>/<pde>/<boundary>/smooth_grf/*/shard_*.h5)")
    traj, metas, train, test, receipt = load_family(family, data_root)
    dev_train, dev_val, dev_receipt = dev_split(family, metas, train)
    return family_data_2d(traj, metas, train, dev_train, dev_val, test, receipt=receipt, dev_receipt=dev_receipt)


def overlap_statistics(data: Mapping[str, Any], res: Mapping, family: str, *, boot: int = BOOT) -> dict[str, Any]:
    """rex/stageF.py:867-909 (verbatim, without the writer): every winner of :func:`overlap_search` recomputed by
    :func:`exact_distance`, the distances rows (DISTANCES_HEAD, in result-key then query order; unmatched queries have no
    row), :func:`two_sample` per (bank, variant), the matched-frame histograms of the all-frame banks and the largest
    |search - exact| distance."""
    Q, B = data["Q"], data["B"]
    parts = np.asarray(data["q_part"])
    els = family_elements(family, Q.shape[1:])

    def ident(x):
        return x
    rows: list[list[Any]] = []
    stats, frames_hist, max_dev = {}, {}, 0.0
    qn = np.sqrt((Q.reshape(len(Q), -1) ** 2).sum(1))
    for key, r in res.items():
        if key == "_elements":
            continue
        variant, subset = key
        metric = "scale" if variant == "group_scale" else "l2"
        exact = np.full(len(Q), np.nan)
        search = np.sqrt(np.maximum(r["d2"], 0.0)) / (np.maximum(qn, 1e-300) if metric == "l2" else 1.0)
        for i in range(len(Q)):
            f = int(r["frame"][i])
            if f < 0:
                continue
            el = int(r["element"][i])
            fn = ident if el < 0 else els[el][1]
            exact[i] = exact_distance(Q[i], B[f], fn, int(r["sign"][i]), int(r["shift"][i]), metric)
            rows.append([family, parts[i], data["q_ids"][i], data["q_reg"][i], subset, variant, float(exact[i]), float(search[i]),
                         data["traj_ids"][int(data["bank_traj"][f])], int(data["bank_frame"][f]), "id" if el < 0 else els[el][0],
                         int(r["sign"][i]), int(r["shift"][i])])
        ok = np.isfinite(exact)
        if ok.any():
            max_dev = max(max_dev, float(np.max(np.abs(exact[ok] - search[ok]))))
        dm, tm = (parts == "dev") & ok, (parts == "test") & ok
        st = two_sample(exact[dm], exact[tm], [data["q_reg"][i] for i in np.flatnonzero(dm)], [data["q_reg"][i] for i in np.flatnonzero(tm)],
                        boot=boot)
        st["unmatched_queries"] = int((~ok).sum())
        stats["%s|%s" % (subset, variant)] = st
        if subset.endswith("_all"):
            for part in ("dev", "test"):
                sel = (parts == part) & (r["frame"] >= 0)
                fr = data["bank_frame"][r["frame"][sel]]
                frames_hist["%s|%s|%s" % (subset, variant, part)] = {
                    "hist": np.bincount(fr, minlength=data["frames"]).tolist(),
                    "share_frames_0_%d" % (EXPOSED - 1): float(np.mean(fr < EXPOSED)) if len(fr) else None}
    return {"rows": rows, "head": list(DISTANCES_HEAD), "statistics": stats, "nearest_frame_index": frames_hist,
            "max_abs_search_minus_exact_distance": max_dev}


def statistics_from_distances(rows: Sequence[Mapping[str, Any]], *, frames: int | None = None, boot: int = BOOT,
                              keys: Sequence[str] | None = None) -> dict[str, Any]:
    """The statistics of :func:`overlap_statistics` recomputed from stored distance rows (:func:`read_distance_rows` of a
    stored distances.csv.gz): rows grouped by (bank, variant) in file order (the query order of the search), development
    and test distances with their regimes into :func:`two_sample`; with ``frames`` also the matched-frame histograms.
    ``unmatched_queries`` is not recoverable from the rows (an unmatched query has no row) and is left out."""
    groups: dict[tuple[str, str], list] = {}
    for r in rows:
        groups.setdefault((r["bank"], r["variant"]), []).append(r)
    stats, frames_hist = {}, {}
    for (subset, variant), rr in groups.items():
        k = "%s|%s" % (subset, variant)
        if keys is not None and k not in keys:
            continue
        dev = [x for x in rr if x["query_split"] == "dev"]
        test = [x for x in rr if x["query_split"] == "test"]
        stats[k] = two_sample(np.asarray([x["distance"] for x in dev], dtype=np.float64), np.asarray([x["distance"] for x in test], dtype=np.float64),
                              [x["regime"] for x in dev], [x["regime"] for x in test], boot=boot)
        if frames is not None and subset.endswith("_all"):
            for part, sel in (("dev", dev), ("test", test)):
                fr = np.asarray([int(x["match_frame"]) for x in sel], dtype=np.int64)
                frames_hist["%s|%s|%s" % (subset, variant, part)] = {
                    "hist": np.bincount(fr, minlength=int(frames)).tolist(),
                    "share_frames_0_%d" % (EXPOSED - 1): float(np.mean(fr < EXPOSED)) if len(fr) else None}
    return {"statistics": stats, "nearest_frame_index": frames_hist}


def historical_replay(stats: Mapping[str, Any], report: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """rex/stageF.py:911-921: the devtrain1500 raw cell of this audit against the post-hoc same-bank rerun stored in
    rev_overlap_v1/<pde>/report.json (near.ks_same_bank) and the cross-bank KS of the first run."""
    src = None
    if isinstance(report, (str, Path)):
        src = _file_ref(report)
        report = json.loads(Path(report).read_text(encoding="utf-8"))
    near = report.get("near", {})
    sb = near.get("ks_same_bank") or {}
    mine = stats.get("devtrain1500_all|raw", {})
    return {"report": src, "ks_same_bank": sb, "ks_cross_bank": near.get("ks_test_vs_dev_control"),
            "replay": {"median_test_same_bank": [mine.get("median_test"), (sb.get("quantiles_test_same_bank") or {}).get("0.5")],
                       "median_dev_control": [mine.get("median_dev"), (near.get("dev_control_quantiles_all") or {}).get("0.5")],
                       "ks_statistic": [mine.get("ks_statistic"), sb.get("statistic")], "ks_p": [mine.get("ks_p"), sb.get("p")],
                       "note": "[this run, rev_overlap_v1]: the 1,500-bank raw cell recomputes the post-hoc same-bank rerun"}}


def frozen_definition() -> dict[str, Any]:
    """The definitions and statistics of rex/stageF.py:546-584 (frozen_overlap_def) without the code receipt: freeze them with
    pdeobs.bench.freeze before any distance of a run is computed."""
    return {
        "kind": "frozen_overlap", "cohort": "x5-20261110",
        "population": {"2d": "the 200 original test initial states of each family (stable_split, seed 20260804) and, as the development control, "
                             "the 300 dev-validation initial states (pdeobs.revision.contracts.dev_partition); state view of reb.overlap.load_family "
                             "(NS vorticity, others native), float64",
                       "ks": "PF5 ks_v1 (pf5_ks_v1.npz): the 300 test and 300 validation initial states (independent parents)"},
        "banks": {"train1800": "every stored frame (15) of all 1,800 training trajectories, for BOTH query sets; a development query's own "
                               "trajectory is excluded (self-match exclusion); test queries are not in the bank",
                  "devtrain1500": "2D only: every stored frame of the 1,500 dev-training trajectories, for both query sets (the bank of the "
                                  "same-bank rerun of job 9175372; its raw cell is a replay)",
                  "exposed": "each bank restricted to stored frames 0-%d (the frames the predictors were trained on)" % (EXPOSED - 1),
                  "ks": "train1800 = the 1,800 training parents of ks_v1 (no self-matches possible)"},
        "distances": {"raw": "min over bank frames of ||q - v|| / ||q||",
                      "translations": "min over bank frames and allowed periodic grid shifts of ||q - roll(v, t)|| / ||q|| (all shifts; NS: only the "
                                      "shifts that map the forcing onto itself)",
                      "group": "min over bank frames and the declared symmetry group of the family (below) of ||q - g(v)|| / ||q||",
                      "group_scale": "Heat only (linear equation): min over the group and a scalar amplitude a of ||q - a g(v)|| / ||q|| = "
                                     "sqrt(1 - rho^2)",
                      "method": "exhaustive and exact: every bank frame, every allowed shift, through float64 FFT cross-correlation (torch.fft); "
                                "each winner is recomputed directly in original coordinates (float64)"},
        "groups": dict(GROUPS),
        "statistics": {"per_bank_and_distance": ["median test and development distance", "median difference test - dev, percentile interval of a "
                                                 "bootstrap of each sample separately (regime-stratified, B %d, seeds 0 / 1)" % BOOT,
                                                 "Cliff's delta P(test > dev) - P(test < dev), interval from 500 of the same resamples",
                                                 "two-sample KS statistic and p (scipy.stats.ks_2samp)", "quantiles 0 / 1 / 5 / 25 / 50 / 75 / 100 %",
                                                 "share of test distances below the development 1 % and 5 % quantiles", "medians by regime"],
                       "frames": "stored-frame index of every nearest match (all-frame banks): histogram and share in frames 0-%d" % (EXPOSED - 1)},
        "history": {"first_run": "test vs the 1,800-trajectory bank, development control vs the 1,500 bank (cross-bank KS)",
                    "rerun_job_9175372": "same-bank KS (1,500 bank) added after the first test distances were seen: POST HOC (audit P2-12 / O3)",
                    "this_run": "pre-registered: this file is written before any distance of this run; the 1,500-bank raw cell is a replay"}}


# ---------------------------------------------------------------------------------------------------------------- retrieval (M12)
def view_masks(metas: Sequence[Mapping[str, Any]], indices: Sequence[int], mask_cfg: Mapping[str, Any], shape=(128, 128)) -> np.ndarray:
    """reb/overlap.py:130-141: masks (N, H, W) of a frozen paper view from the benchmark's seed chain (sample identity +
    protocol); field values play no part (pdeobs.bench.analyses.sub.paper_view_masks)."""
    return paper_view_masks([metas[int(i)].get("sample_id") for i in indices], mask_cfg, tuple(shape))


class Bank:
    """reb/overlap.py:144-171 (verbatim). Retrieval bank. t0: frame 0 of the given trajectories, continuation frames 1-3.
    Extended: every frame t <= T - 4, continuation frames t+1..t+3 of the same trajectory."""

    def __init__(self, traj: np.ndarray, rows: Sequence[int], ext: bool):
        self.traj = traj
        self.rows = np.asarray(rows)
        self.T = traj.shape[1]
        self.tmax = self.T - 4 if ext else 0
        self.x = traj[self.rows][:, :self.tmax + 1].reshape(len(self.rows) * (self.tmax + 1), -1).astype(np.float64)
        self.x2 = self.x * self.x

    def future(self, sel) -> np.ndarray:
        sel = np.asarray(sel)
        i, t = sel // (self.tmax + 1), sel % (self.tmax + 1)
        return np.stack([self.traj[self.rows[a], b + 1:b + 4] for a, b in zip(i, t)]).astype(np.float64)

    def discrepancy(self, states: np.ndarray, masks: np.ndarray):
        """states (Q, d) float, masks (Q, d) bool (channels of one cell share the mask). Only observed values enter: Z is zero
        at every hidden value. Returns raw (B, Q), scaled (B, Q) (residual after the best amplitude), amp (B, Q)."""
        M = masks.astype(np.float64)
        Z = np.asarray(states, dtype=np.float64) * M
        vv = self.x2 @ M.T
        vz = self.x @ Z.T
        zz = (Z * Z).sum(1)
        n = M.sum(1)
        raw = np.maximum(vv - 2.0 * vz + zz[None, :], 0.0) / n[None, :]
        amp = vz / np.maximum(vv, 1e-300)
        scaled = np.maximum(zz[None, :] - vz * amp, 0.0) / n[None, :]
        return raw, scaled, amp


def flat_masks(masks: np.ndarray, channels: int) -> np.ndarray:
    """reb/overlap.py:174-175."""
    return np.repeat(masks.reshape(len(masks), -1), channels, axis=1)


def combine(fut: np.ndarray, d: np.ndarray, a: np.ndarray, mode: str, k: int, weight: str) -> np.ndarray:
    """reb/overlap.py:178-187 (verbatim): mean of the k selected continuations (R, 3, H, W, C) in increasing distance; 'scaled'
    multiplies by the fitted amplitude; 'inverse' weights by 1 / distance."""
    f = fut[:k]
    if mode == "scaled":
        f = f * a[:k][:, None, None, None, None]
    if weight == "uniform" or k == 1:
        return f.mean(0)
    w = 1.0 / np.maximum(d[:k], 1e-300)
    w = w / w.sum()
    return (w[:, None, None, None, None] * f).sum(0)


def nearest_rows(d_col: np.ndarray, r: int) -> np.ndarray:
    """reb/overlap.py:190-191."""
    return np.argsort(d_col, kind="stable")[:r]


def select_on_dev(traj: np.ndarray, dev_train, dev_val, masks: np.ndarray, ext: bool) -> dict[str, Any]:
    """reb/overlap.py:194-215 (verbatim): mean joint error of every candidate (mode x k x weight) on the development validation
    parents with the development-training trajectories as the bank; the lowest wins (ties: sorted-name first). Test rows are
    never read."""
    bank = Bank(traj, dev_train, ext)
    states = traj[dev_val, 0].reshape(len(dev_val), -1)
    raw, scaled, amp = bank.discrepancy(states, flat_masks(masks, traj.shape[-1]))
    scores: dict[str, list] = {}
    rmax = max(KS)
    for q, j in enumerate(dev_val):
        tgt = traj[j, 1:4][None]
        for mode, dmat in (("raw", raw), ("scaled", scaled)):
            sel = nearest_rows(dmat[:, q], rmax)
            fut = bank.future(sel)
            for k in KS:
                for w in WEIGHTS:
                    if k == 1 and w == "inverse":
                        continue
                    pred = combine(fut, dmat[sel, q], amp[sel, q], mode, k, w)
                    scores.setdefault("%s|%d|%s" % (mode, k, w), []).append(float(per_record_rel_l2(pred[None], tgt)[0][0]))
    table = {key: float(np.mean(v)) for key, v in scores.items()}
    best = min(sorted(table), key=table.get)
    mode, k, w = best.split("|")
    return {"mode": mode, "k": int(k), "weight": w, "dev_score": table[best], "table": table, "dev_parents": int(len(dev_val)),
            "bank_rows": int(bank.x.shape[0])}


def retrieve(traj: np.ndarray, bank: Bank, test, masks: np.ndarray, sel: Mapping[str, Any]) -> list[tuple]:
    """reb/overlap.py:218-229 (verbatim): fixed settings on the test records: (index, joint error, per-horizon errors, first
    selected bank row, its distance)."""
    states = traj[test, 0].reshape(len(test), -1)
    raw, scaled, amp = bank.discrepancy(states, flat_masks(masks, traj.shape[-1]))
    dmat = raw if sel["mode"] == "raw" else scaled
    out = []
    for q, j in enumerate(test):
        rows = nearest_rows(dmat[:, q], sel["k"])
        pred = combine(bank.future(rows), dmat[rows, q], amp[rows, q], sel["mode"], sel["k"], sel["weight"])
        joint, hor = per_record_rel_l2(pred[None], traj[j, 1:4][None])
        out.append((int(j), float(joint[0]), [float(x) for x in hor[0]], int(rows[0]), float(dmat[rows[0], q])))
    return out


def retrieval_view(traj: np.ndarray, dev_train, dev_val, test, dev_masks: np.ndarray, test_masks: np.ndarray, bank_t0: Bank,
                   bank_ext: Bank | None = None, *, selection_out: str | Path | None = None) -> dict[str, Any]:
    """One view of reb/overlap.py:356-373: the settings chosen on the development partition (t0 bank and, where allowed, the
    extended bank; written to ``selection_out`` once BEFORE the test records are read), then :func:`retrieve` on the test
    records with the 1,800-trajectory banks ``bank_t0`` / ``bank_ext``. The extended bank is an extra-training-information arm."""
    from ..rules import write_once_json
    selection = {"t0": select_on_dev(traj, dev_train, dev_val, dev_masks, False)}
    if bank_ext is not None:
        selection["ext"] = select_on_dev(traj, dev_train, dev_val, dev_masks, True)
    if selection_out is not None:
        write_once_json(selection_out, selection)
    per_arm = {}
    for arm, bank, key in (("retrieval_t0", bank_t0, "t0"), ("retrieval_ext", bank_ext, "ext")):
        if bank is None:
            continue
        per_arm[arm] = retrieve(traj, bank, test, test_masks, selection[key])
    return {"selection": selection, "per_arm": per_arm, "selection_population": "dev_val (bank: dev_train)"}


def oracle_arm(traj: np.ndarray, bank: Bank, test) -> list[tuple]:
    """reb/overlap.py:337-347: AUDIT DIAGNOSTIC (P-ORACLE, privileged_diagnostic): the continuation of the bank row nearest to the
    FULL hidden u0 of the test record; never a deployable selector."""
    q_test = traj[test, 0].reshape(len(test), -1)
    nb = near_blocked(q_test, bank.x)
    out = []
    for q, j in enumerate(test):
        joint, hor = per_record_rel_l2(bank.future(np.asarray([nb["arg"][q]])), traj[j, 1:4][None])
        out.append((int(j), float(joint[0]), [float(x) for x in hor[0]], int(nb["arg"][q]), float(nb["raw"][q])))
    return out


def train_mean_future(traj: np.ndarray, train, test) -> list[tuple]:
    """reb/overlap.py:348-354: the mean of the training frames 1-3 as a forecast of every test record (a reference control)."""
    train_mean = traj[train, 1:4].astype(np.float64).mean(0)
    out = []
    for j in test:
        joint, hor = per_record_rel_l2(train_mean[None], traj[j, 1:4][None])
        out.append((int(j), float(joint[0]), [float(x) for x in hor[0]]))
    return out


def compare_with_method(res, retrieval_errs: Mapping[str, float], method_errs: Mapping[str, float], test_ids: Sequence[str],
                        regimes: Mapping[str, str], band_of: Mapping[str, int], near_raw: np.ndarray) -> dict[str, Any]:
    """reb/overlap.py:380-384: a trained method on the same records and masks against the retrieval arm (paired difference on
    the shared resamples, d = retrieval - method) and the Spearman correlation of its error with the nearest distance."""
    from scipy.stats import spearmanr
    from ...revision.stats import paired_difference
    nv = {str(k): float(v) for k, v in method_errs.items()}
    if set(nv) != set(test_ids):
        raise RuntimeError("method population differs from the test population")
    y = np.array([nv[s] for s in test_ids])
    return {"matched_mean": float(y.mean()), "by_regime": by_group(nv, regimes), "by_band": by_group(nv, band_of),
            "retrieval_t0_minus_method": paired_difference(res, res.vector(retrieval_errs), res.vector(nv)),
            "spearman_error_vs_nearest_distance": finite_or_none(spearmanr(near_raw, y)[0])}


# ---------------------------------------------------------------------------------------------------------------- provenance (rev)
def _metadata(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    """reb/provenance.py:20-26."""
    import h5py
    out = []
    for p in paths:
        with h5py.File(p, "r") as f:
            out += [json.loads(x.decode() if isinstance(x, bytes) else x) for x in f["metadata"][()]]
    return out


def content_hash_original(shards: Sequence[str | Path], train_positions) -> dict[str, int]:
    """reb/provenance.py:29-47 (verbatim): exact duplicates between training and test records of the original slice over every
    stored frame and over the stored condition field (shard order = the order stable_split indexes)."""
    import h5py
    tr, te = set(), set()
    trc, tec = set(), set()
    pos = 0
    for p in shards:
        with h5py.File(p, "r") as f:
            t = f["trajectory"]
            c = f["condition"]
            for k in range(len(t)):
                arr = np.asarray(t[k], dtype="<f4")
                dst, dstc = (tr, trc) if pos in train_positions else (te, tec)
                for fr in range(arr.shape[0]):
                    dst.add(hashlib.sha256(arr[fr].tobytes()).digest())
                dstc.add(hashlib.sha256(np.asarray(c[k], dtype="<f4").tobytes()).digest())
                pos += 1
    return {"train_frames_distinct": len(tr), "test_frames_distinct": len(te), "frames_shared_train_test": len(tr & te),
            "conditions_shared_train_test": len(trc & tec), "conditions_distinct_train": len(trc), "conditions_distinct_test": len(tec)}


def original_slice(repo: str | Path, data_root: str | Path, pdes: Sequence[str] | None = None) -> dict[str, Any]:
    """reb/provenance.py:50-69: per PDE of the original slice, identities, the reconstructed split against the archived split
    receipts (results/archived_campaign/index.json of the repository), generator-seed disjointness and content hashes."""
    from ...one_setting import stable_split
    from .sub import PDES_STATIC, PDES_TEMPORAL
    index = json.loads((Path(repo) / "results/archived_campaign/index.json").read_text())["records"]
    rep = {}
    for pde in (pdes or (PDES_STATIC + PDES_TEMPORAL)):
        base = Path(data_root) / pde / BOUNDARY[pde] / "smooth_grf"
        shards = sorted(base.glob("*/shard_*.h5"))
        md = _metadata(shards)
        ids = [str(m["sample_id"]) for m in md]
        identity = "%s|%s|smooth_grf" % (pde, BOUNDARY[pde])
        train, test, receipt = stable_split(md, CAMPAIGN_SEED, identity)
        arch = index["%s/fno/random_50pct" % pde]["split"]
        same = all(receipt.get(k) == arch.get(k) for k in ("train_sample_ids_sha256", "test_sample_ids_sha256", "seed", "macrodomain_identity"))
        seeds = [m.get("seed") for m in md]
        s_tr = {md[i].get("seed") for i in train}
        s_te = {md[i].get("seed") for i in test}
        cross = content_hash_original(shards, set(train))
        rep[pde] = {"records": len(md), "content_hash": cross, "distinct_ids": len(set(ids)), "split_equals_archive_receipt": bool(same),
                    "distinct_generator_seeds": len(set(seeds)), "generator_seed_overlap_train_test": len(s_tr & s_te),
                    "regimes": dict(Counter(m["regime"] for m in md)), "split_label_in_shard": dict(Counter(str(m.get("split")) for m in md)),
                    "metadata_keys": sorted(md[0].keys())[:40]}
    return rep


def v2_lineage(store: str | Path, confirm: str | Path) -> dict[str, Any]:
    """reb/provenance.py:72-101 (verbatim): one parent keeps one split across the V2 views of a PDE (construction scales,
    resolution views, t4); repeated parents per view; parents per (PDE, split). RPB views are skipped."""
    store, confirm = Path(store), Path(confirm)
    views = {}
    for d in sorted(store.iterdir()):
        if d.is_dir() and d.name.startswith("v2_"):
            views[d.name] = sorted(d.rglob("*.h5"))
    for d in sorted(confirm.iterdir()) if confirm.exists() else []:
        if d.is_dir() and d.name.startswith("v2_"):
            views["confirm:" + d.name] = sorted(d.rglob("*.h5"))
    split_of: dict[tuple, str] = {}
    conflicts = []
    report = {}
    for name, paths in views.items():
        if "rpb" in name:
            continue
        md = _metadata(paths)
        parents = [str(m["parent_id"]) for m in md]
        c = Counter(str(m.get("split")) for m in md)
        dup = len(parents) - len(set(parents))
        pde = name.split("_")[1]
        for m in md:
            key = (pde, str(m["parent_id"]))
            s = str(m.get("split"))
            if key in split_of and split_of[key] != s:
                conflicts.append([name, key[1], split_of[key], s])
            split_of.setdefault(key, s)
        report[name] = {"records": len(md), "splits": dict(c), "repeated_parent_ids_in_view": dup}
    by_pde: dict[str, Counter] = {}
    for (pde, _), s in split_of.items():
        by_pde.setdefault(pde, Counter())[s] += 1
    return {"views": report, "conflicting_parent_splits": len(conflicts), "conflict_examples": conflicts[:10],
            "parents_per_pde_split": {k: dict(v) for k, v in by_pde.items()}}


def content_hashes_v2(store: str | Path) -> dict[str, Any]:
    """reb/provenance.py:144-169 (verbatim): exact state duplicates across splits inside each V2 view (every stored frame), by
    canonical tensor hash; RPB and grid256 views skipped; streams shard by shard."""
    import h5py
    out = {}
    for d in sorted(Path(store).iterdir()):
        if not (d.is_dir() and d.name.startswith("v2_")) or "rpb" in d.name or "grid256" in d.name:
            continue
        table: dict[bytes, str] = {}
        cross = 0
        rec = 0
        for p in sorted(d.rglob("*.h5")):
            with h5py.File(p, "r") as f:
                md = [json.loads(x.decode() if isinstance(x, bytes) else x) for x in f["metadata"][()]]
                t = f["trajectory"]
                for k, m in enumerate(md):
                    arr = np.asarray(t[k], dtype="<f4")
                    rec += 1
                    for fr in range(arr.shape[0]):
                        h = hashlib.sha256(arr[fr].tobytes()).digest()
                        prev = table.get(h)
                        if prev is not None and prev != str(m.get("split")):
                            cross += 1
                        table.setdefault(h, str(m.get("split")))
        out[d.name] = {"records": rec, "distinct_frames": len(table), "frames_shared_across_splits": cross}
    return out


def normaliser_check(repo: str | Path, v2_store: str | Path, weights: str | Path,
                     run: str = "V4C__poisson__ell0025__fno__U256__s1101") -> dict[str, Any]:
    """reb/provenance.py:104-120: the scalar normaliser buffers stored in a V4 checkpoint against the statistic of the training
    split alone (and of train + test, which must differ if the fit really excluded the test records)."""
    import torch
    from ...revision.data import train_scalar_stats, v2_config, v2_split
    from .sub import recipe_of
    recipe = recipe_of(run, Path(repo) / "configs/paper/october/recipes.yaml")
    cfg = v2_config(recipe, str(v2_store), str(repo))
    tr, _ = v2_split(cfg, recipe, "train")
    te, _ = v2_split(cfg, recipe, "test")
    s = train_scalar_stats(tr, recipe["pde"])
    s_te = train_scalar_stats(te, recipe["pde"])
    n_all = s["values"] + s_te["values"]
    mu_all = (s["mu"] * s["values"] + s_te["mu"] * s_te["values"]) / n_all
    p = torch.load(weights, map_location="cpu", weights_only=True)["model_state"]
    keys = {k: float(v) for k, v in p.items() if k.split(".")[-1] in ("v4_mu", "v4_sigma") and v.numel() == 1}
    return {"run": run, "checkpoint_buffers": keys, "train_mu": s["mu"], "train_sigma": s["sigma"], "train_records": s["records"],
            "mu_if_test_were_included": mu_all, "note": "the buffers are float32"}


def field_sized_buffers(models_root: str | Path, limit: int = 400) -> dict[str, Any]:
    """reb/provenance.py:123-141 (verbatim): training caches inside checkpoints: every state-dict entry with an axis of 128 or more
    that is not an ordinary weight of a network layer would be a cached field (names reported for review)."""
    import torch
    models_root = Path(models_root)
    seen, flagged = 0, {}
    for p in sorted(models_root.rglob("*.pt"))[:limit]:
        try:
            sd = torch.load(p, map_location="cpu", weights_only=True)
        except Exception as e:  # noqa: BLE001 - recorded, not skipped silently
            flagged[str(p.relative_to(models_root))] = {"load_error": repr(e)[:200]}
            continue
        seen += 1
        if isinstance(sd, dict) and "model_state" in sd:
            sd = sd["model_state"]
        if not isinstance(sd, dict):
            continue
        hit = {k: list(v.shape) for k, v in sd.items() if hasattr(v, "shape") and len(v.shape) >= 2 and max(v.shape[-2:]) >= 128
               and min(v.shape[-2:]) >= 64 and not k.split(".")[-1].startswith(("weight", "bias", "kernel"))}
        if hit:
            flagged[str(p.relative_to(models_root))] = hit
    return {"checkpoints_scanned": seen, "entries_with_field_like_shape": flagged}


# ---------------------------------------------------------------------------------------------------------------- readers
def _open_text(path: str | Path):
    p = str(path)
    return gzip.open(p, "rt", encoding="utf-8", newline="") if p.endswith(".gz") else open(p, "r", encoding="utf-8", newline="")


def read_distance_rows(path: str | Path) -> list[dict[str, Any]]:
    """A stored rex stageF overlap distances.csv.gz (DISTANCES_HEAD) as typed rows, in file order."""
    out = []
    with _open_text(path) as fh:
        rd = csv.DictReader(fh)
        missing = set(DISTANCES_HEAD) - set(rd.fieldnames or ())
        if missing:
            raise ValueError("%s: not a stage F distances file (missing %s)" % (path, sorted(missing)))
        for r in rd:
            out.append({"family": r["family"], "query_split": r["query_split"], "sample_id": r["sample_id"], "regime": r["regime"], "bank": r["bank"],
                        "variant": r["variant"], "distance": float(r["distance"]), "search_distance": float(r["search_distance"]),
                        "match_trajectory_id": r["match_trajectory_id"], "match_frame": int(r["match_frame"]), "element": r["element"],
                        "sign": int(r["sign"]), "shift_flat": int(r["shift_flat"])})
    return out


def read_distances(path: str | Path, *, cohort: str = "x5", search: bool = False) -> PerRecordTable:
    """Stored stage F distances as a PerRecordTable: run_id overlap:<family>, view <bank>|<variant>, part dev_val | test,
    metric 'distance' (exact) and, with ``search``, 'search_distance'."""
    rows = read_distance_rows(path)
    t = PerRecordTable(source={"path": str(path), "layout": "rex stageF overlap distances.csv.gz"})
    for r in rows:
        base = dict(run_id="overlap:%s" % r["family"], cohort=cohort, method="nearest_state_audit", dataset=r["family"],
                    part="dev_val" if r["query_split"] == "dev" else "test", view="%s|%s" % (r["bank"], r["variant"]), sample_id=r["sample_id"],
                    regime=r["regime"])
        t.add(metric="distance", value=r["distance"], **base)
        if search:
            t.add(metric="search_distance", value=r["search_distance"], **base)
    return t


def read_near_states(path: str | Path, *, cohort: str = "rev") -> PerRecordTable:
    """A stored rev_overlap_v1/<pde>/near_states.csv.gz (NEAR_STATES_HEAD) as a PerRecordTable (test queries; one row per metric
    raw_all, sym_all, cos_all, amp_all, cos_best_all, raw_exposed, raw_t0, band)."""
    t = PerRecordTable(source={"path": str(path), "layout": "rev_overlap_v1 near_states.csv.gz"})
    with _open_text(path) as fh:
        for r in csv.DictReader(fh):
            base = dict(run_id="rev_overlap_v1/%s" % r["pde"], cohort=cohort, method="nearest_state_audit", dataset="paper:%s" % r["pde"],
                        part="test", view="train1800", sample_id=r["sample_id"], regime=r["regime"])
            for m in ("raw_all", "sym_all", "cos_all", "amp_all", "cos_best_all", "raw_exposed", "raw_t0", "band"):
                t.add(metric=m, value=float(r[m]), **base)
    return t


def read_retrieval(path: str | Path, *, cohort: str = "rev", horizons: bool = False) -> PerRecordTable:
    """A stored rev_overlap_v1/<pde>/retrieval_per_record.csv.gz (RETRIEVAL_HEAD) as a PerRecordTable with the arm labels:
    retrieval_t0 = M12 (reference, P-FCST), retrieval_ext = the extended-bank arm (extra training information), oracle_full_*
    = privileged diagnostics (P-ORACLE), train_mean_future = reference."""
    t = PerRecordTable(source={"path": str(path), "layout": "rev_overlap_v1 retrieval_per_record.csv.gz"})
    with _open_text(path) as fh:
        for r in csv.DictReader(fh):
            method, status, perms = ARM_LABELS.get(r["arm"], (r["arm"], None, ()))
            base = dict(run_id="rev_overlap_v1/%s/%s" % (r["pde"], r["arm"]), cohort=cohort, method=method, method_status=status,
                        permissions=perms, dataset="paper:%s" % r["pde"], part="test", view=r["view"], sample_id=r["sample_id"], regime=r["regime"])
            t.add(metric="rel_l2_joint", value=float(r["rel_l2_joint"]) if r["rel_l2_joint"] != "" else float("nan"), **base)
            if horizons:
                for h in (1, 2, 3):
                    t.add(metric="rel_l2_h%d" % h, value=float(r["h%d" % h]) if r["h%d" % h] != "" else float("nan"), **base)
    return t


# ---------------------------------------------------------------------------------------------------------------- analysis entry
def _json_safe(obj: Any, counter: list) -> Any:
    if isinstance(obj, float):
        if not np.isfinite(obj):
            counter.append(1)
            return None
        return obj
    if isinstance(obj, np.floating):
        return _json_safe(float(obj), counter)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist(), counter)
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v, counter) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v, counter) for v in obj]
    return obj


def _subset_queries(data: dict[str, Any], query_ids: Sequence[str]) -> dict[str, Any]:
    want = [str(q) for q in query_ids]
    pos = {s: i for i, s in enumerate(data["q_ids"])}
    missing = [q for q in want if q not in pos]
    if missing:
        raise KeyError("query ids not in the family: %s" % missing[:5])
    idx = np.asarray([pos[q] for q in want], dtype=np.int64)
    out = dict(data)
    out.update(Q=data["Q"][idx], q_ids=[data["q_ids"][i] for i in idx], q_part=[data["q_part"][i] for i in idx],
               q_reg=[data["q_reg"][i] for i in idx], q_traj=np.asarray(data["q_traj"])[idx])
    return out


def run(config: Mapping[str, Any]) -> dict[str, Any]:
    """Analysis entry (key ``overlap``). Modes:
      {"distances": <stored distances.csv.gz>, "frames": 15}: the statistics recomputed from stored per-query distances
          (cohort x5; a replay of summary.json "statistics" / "nearest_frame_index");
      {"family": <family>, "data_root": <paper data root> | "ks_npz": <pf5_ks_v1.npz>, "device": "cpu", "threads": 16,
       "q_chunk": 8, "b_chunk": 256, "query_ids": [...] (optional replay subset; then no two-sample statistics),
       "rev_overlap_report": <rev_overlap_v1/<pde>/report.json> (optional historical replay), "include_rows": false}:
          the exhaustive audit of rex/stageF.py step overlap;
      {"family": <family>, "arrays": <npz with Q, B, bank_traj, bank_frame, q_traj, q_part, q_ids, q_reg, traj_ids,
       subset_<name> ...>}: the same audit on arrays you supply.
    "frozen": <frozen rule file> (optional) is checked first. Non-finite outputs are written as null and counted."""
    from ..rules import require_frozen
    frozen = None
    if config.get("frozen"):
        fr = require_frozen(config["frozen"])
        frozen = {"path": fr.path, "rule_sha256": fr.sha256, "file_sha256": fr.file_sha256, "kind": fr.kind}
    boot = int(config.get("boot", BOOT))
    labels = {"cohort": config.get("cohort", "x5"), "method": "nearest_state_audit", "method_status": None,
              "query_parts": {"dev": "dev_val (development control)", "test": "test"}}
    if config.get("distances"):
        rows = read_distance_rows(config["distances"])
        out = statistics_from_distances(rows, frames=config.get("frames"), boot=boot)
        fams = sorted({r["family"] for r in rows})
        report = {"analysis": "overlap", "component": "A05", "mode": "distances", "family": fams[0] if len(fams) == 1 else fams,
                  "inputs": {"distances": _file_ref(config["distances"])}, "rows": len(rows), "frozen": frozen, **out,
                  "rules": dict(RULES), "labels": labels}
    else:
        fam = config["family"]
        if fam not in OVERLAP_FAMILIES:
            raise ValueError("family must be one of %s" % (OVERLAP_FAMILIES,))
        if config.get("arrays"):
            z = np.load(config["arrays"], allow_pickle=False)
            data = {"Q": np.asarray(z["Q"], dtype=np.float64), "B": z["B"], "bank_traj": z["bank_traj"], "bank_frame": z["bank_frame"],
                    "q_traj": z["q_traj"], "q_part": [str(x) for x in z["q_part"]], "q_ids": [str(x) for x in z["q_ids"]],
                    "q_reg": [str(x) for x in z["q_reg"]], "traj_ids": [str(x) for x in z["traj_ids"]], "frames": int(z["bank_frame"].max()) + 1,
                    "subsets": {k[len("subset_"):]: np.asarray(z[k], dtype=bool) for k in z.files if k.startswith("subset_")},
                    "receipt": {"arrays": _file_ref(config["arrays"])}}
        else:
            data = load_overlap_family(fam, data_root=config.get("data_root"), ks_npz=config.get("ks_npz"))
        replay_subset = bool(config.get("query_ids"))
        if replay_subset:
            data = _subset_queries(data, config["query_ids"])
        device = str(config.get("device", "cpu"))
        if device.startswith("cuda"):
            qc, bc = int(config.get("q_chunk") or 32), int(config.get("b_chunk") or 1024)
        else:
            if config.get("threads"):
                import torch
                torch.set_num_threads(int(config["threads"]))
            qc, bc = int(config.get("q_chunk") or 8), int(config.get("b_chunk") or 256)
        res = overlap_search(data["Q"], data["B"], data["bank_traj"], data["q_traj"], data["subsets"], fam, device=device, q_chunk=qc, b_chunk=bc)
        parts = np.asarray(data["q_part"])
        if replay_subset:
            st = {"rows": [], "statistics": {}, "nearest_frame_index": {}, "max_abs_search_minus_exact_distance": None}
            els = family_elements(fam, data["Q"].shape[1:])
            qn = np.sqrt((data["Q"].reshape(len(data["Q"]), -1) ** 2).sum(1))
            max_dev = 0.0
            for key, r in res.items():
                if key == "_elements":
                    continue
                variant, subset = key
                metric = "scale" if variant == "group_scale" else "l2"
                for i in range(len(data["Q"])):
                    f = int(r["frame"][i])
                    if f < 0:
                        continue
                    el = int(r["element"][i])
                    exact = exact_distance(data["Q"][i], data["B"][f], (lambda x: x) if el < 0 else els[el][1], int(r["sign"][i]),
                                           int(r["shift"][i]), metric)
                    search = float(np.sqrt(max(float(r["d2"][i]), 0.0)) / (max(float(qn[i]), 1e-300) if metric == "l2" else 1.0))
                    max_dev = max(max_dev, abs(exact - search))
                    st["rows"].append([fam, parts[i], data["q_ids"][i], data["q_reg"][i], subset, variant, exact, search,
                                       data["traj_ids"][int(data["bank_traj"][f])], int(data["bank_frame"][f]), "id" if el < 0 else els[el][0],
                                       int(r["sign"][i]), int(r["shift"][i])])
            st["max_abs_search_minus_exact_distance"] = max_dev
        else:
            st = overlap_statistics(data, res, fam, boot=boot)
        report = {"analysis": "overlap", "component": "A05", "mode": "replay_subset" if replay_subset else "audit", "family": fam,
                  "group": GROUPS[fam], "elements_used": res["_elements"], "data": data.get("receipt"),
                  "banks": {k: int(np.sum(v)) for k, v in data["subsets"].items()},
                  "queries": {"dev": int(np.sum(parts == "dev")), "test": int(np.sum(parts == "test"))},
                  "statistics": st["statistics"], "nearest_frame_index": st["nearest_frame_index"],
                  "numerics": {"max_abs_search_minus_exact_distance": st["max_abs_search_minus_exact_distance"], "device": device, "q_chunk": qc,
                               "b_chunk": bc},
                  "population": {"n": len(data["Q"]), "ids_sha256": _ids_sha256(data["q_ids"])}, "rows": len(st["rows"]), "frozen": frozen,
                  "rules": dict(RULES), "labels": labels}
        if config.get("include_rows") or replay_subset:
            report["distances"] = {"head": list(DISTANCES_HEAD), "rows": st["rows"]}
        if config.get("rev_overlap_report") and not replay_subset:
            report["historical"] = historical_replay(st["statistics"], config["rev_overlap_report"])
    counter: list = []
    out = _json_safe(report, counter)
    out["nonfinite_outputs"] = len(counter)
    return out


def _ids_sha256(ids: Sequence[str]) -> str:
    from ...revision.contracts import ids_sha256
    return ids_sha256(ids)


__all__ = ["ARM_LABELS", "BOOT", "Bank", "DISTANCES_HEAD", "EXPOSED", "GROUPS", "KS", "MODES", "NEAR_STATES_HEAD", "NS_FORCING_AMPLITUDE",
           "OVERLAP_FAMILIES", "QS", "RETRIEVAL_HEAD", "RULES", "TOL_EXACT", "WEIGHTS", "allowed_shifts", "band_edges", "band_index", "by_group",
           "check_partition", "cliffs_delta", "combine", "compare_with_method", "content_hash_original", "content_hashes_v2", "d4_elements",
           "dev_split", "development_bands", "exact_audit", "exact_distance", "extended_bank_allowed", "family_data_2d", "family_data_ks",
           "family_elements", "field_sized_buffers", "finite_or_none", "flat_masks", "frame_hash", "frozen_definition", "historical_replay",
           "load_family", "load_overlap_family", "near_blocked", "near_state_audit", "nearest_rows", "normaliser_check", "ns_forcing",
           "oracle_arm", "original_slice", "overlap_search", "overlap_statistics", "quant", "read_distance_rows", "read_distances",
           "read_near_states", "read_retrieval", "retrieval_view", "retrieve", "run", "select_on_dev", "split_lineage",
           "statistics_from_distances", "time_offsets", "train_mean_future", "two_sample", "v2_lineage", "v2_ns_near", "view_masks"]
