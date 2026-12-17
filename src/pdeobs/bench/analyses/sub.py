"""Thinning study SUB (component A04, with the thinning arms of component O10; ``diag:static_projection`` is a labelled
secondary diagnostic), ported verbatim from the follow-up study REV-SUB (``reb``; cohort ``rev``, stored root
``results/rev_sub_v1``) and its expansion re-aggregation (``rex/stageF.py`` steps ``sub`` and ``sub-thin``; cohort ``x5`` =
x5-20261110). Analysis key ``sub`` (:func:`run`); the arm lists of ``suite:sub_grid`` / ``suite:sub_v2`` are :func:`suite`.

Sources (read-only campaign copies; reb = followup_2026/code/reb, rex = expansion-20261110/code/rex; file:line):
  reb/common.py         EPS 16, CAMPAIGN_SEED 27, FORMAL_SEEDS 28, PDES_STATIC / PDES_TEMPORAL 29-30, METHODS 31, BOUNDARY
                        32-33, VIEW_LABEL / LABEL_VIEW / VIEW_COUNT 34-37, sha256_array 52-58, write_csv_gz 99-111,
                        per_record_rel_l2 114-134, align_by_id 137-148
  reb/thin.py           thin_mask, mask_hash, N_DRAWS: already ported as pdeobs.bench.thin and REUSED here (never duplicated)
  reb/sub_old.py        DENSE 30, the paper-view mask chain of acquired_masks 92-101 (the same chain as reb/overlap.py
                        view_masks 130-141), task_list 150-167, run_task 217-296 (views 217, score 222-232, specialists
                        234-241, direct / thinned / projection / ensemble arms 242-284, agreement 285-296), FFT choice 321-330
  reb/sub_v2.py         NS / PO / THIN_MODELS / REF_MODELS / SOURCES / K 26-38, all_runs 41-47, parse_run 50-54, recipe_of
                        57-69, run_task 126-177 (score 126-136, acquired 138-142, arms 149-177), FFT choice 213-218
  reb/sub_status.py     tids 14-17 (the 246-task denominator), status 20-25
  reb/sub_aggregate.py  read_rows 20-30, single_draw_mean 33-40, verdict 43-62, analyse 65-105, run 115-144 (specialists,
                        summary rows, header, tally)
  reb/fftsem.py         irfft2_drop 13-26, dropping_semantics 29-36;   reb/fft_diag.py compare 28-31 (replay statistics)
  rex/stageF.py         BOOT 39, SUB_MISSING_NS / SUB_FLAGS 81-82, frozen_sub_def 85-133, _boot_ratio 136-147, sub_cell
                        150-212, parse_sub_task 215-234, dense_trained_ref 237-251, SUB_HEAD 254-258, step_sub 261-365,
                        thin_one 435-498 (new-cohort arms), step_sub_thin 527-532 (FFT choice);   rex/paths.py COHORT 35

Four error kinds, kept apart and never pooled: single draw = per-record mean of the 8 thinned-draw errors (arms
``thin_<dense>_to_<train>__d0..d7``); ensemble of 8 = error of the mean of the 8 thinned predictions (``ens8_<dense>_to_<train>``;
8 passes + 8 input rebuilds); dense input = the checkpoint on the acquired dense view (``direct_<dense>``); dense-trained = a
model trained at the dense view, scored on its own view (a separate checkpoint). The static projection ``proj_<dense>__d<k>``
(every acquired dense value written back after the thinned prediction; static PDEs only) is a full-field diagnostic: label
``diag:static_projection``, method status privileged_diagnostic, never a thinning result, never ranked.

Rules (frozen_sub.json, :func:`frozen_definition`): one regime-stratified parent resample matrix per model
(pdeobs.revision.stats.ParentResamples, B 2000, seed 0 = preset ``sub``) shared by every arm; repair fraction
(E_dense - E_thin) / (E_dense - E_train) and unrepaired share (E_thin - E_train) / (E_dense - E_train), each with the 95 %
percentile interval of the ratio of bootstrap means, only where the historical verdict is not no_gap; verdicts full /
partial / none / no_gap (reb.sub_aggregate.verdict, band 1e-4); 'full' is NOT equivalence and is read with the upper bound of
the unrepaired share; flags thinning_hurts, thin_worse_than_train_density, dense_worse_point_not_resolved,
specialist_better_than_thin. Labels travel with every number (cohort rev | x5, panel, method status, permissions); tallies
are keyed by cohort (never pooled); a non-finite prediction fails its task (counted in the coverage, never a poor finite
score); finite poor values stay; missing cells are rows with a reason; nothing is selected on test.

Forward passes are not part of this module. :func:`evaluate_model` takes a ``predict(layout, arm)`` callable (any model, any
device) and the targets, and reproduces the campaign's arms, per-record rows and blocks from arrays; :func:`fft_context`
gives the FFT semantics of the stored scores (grid panel: dropping semantics; October / x5 checkpoints on CPU:
cuFFT-compatible). Deviations from the sources are listed where they occur (file writers refuse to overwrite; nothing is
written into a campaign root).
"""
from __future__ import annotations

import contextlib
import csv
import gzip
import hashlib
import json
import math
import os
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from ..records import COLUMNS, PerRecordTable
from ..thin import N_DRAWS, THIN_CONTRACT, mask_hash, thin_mask

BOOT = 2000                                   # rex/stageF.py:39; reb/sub_aggregate.py:69 (B = 2,000)
SEED = 0                                      # reb/sub_aggregate.py:69; rex/stageF.py:167
BAND = 1e-4                                   # reb/sub_aggregate.py:43 (verdict band); rex/stageF.py:150
EPS = 1e-12                                   # reb/common.py:16
CAMPAIGN_SEED = 20260804                      # reb/common.py:27
FORMAL_SEEDS = (1101, 1102, 1103)             # reb/common.py:28; rex/stageD.py SEEDS
PDES_STATIC = ("poisson", "darcy", "helmholtz")                                           # reb/common.py:29
PDES_TEMPORAL = ("heat", "reaction_diffusion", "burgers", "navier_stokes")                # reb/common.py:30
METHODS = ("ufno_2d", "fno", "cno", "deeponet", "gnot", "transolver", "pino")             # reb/common.py:31
BOUNDARY = {"darcy": "dirichlet", "poisson": "dirichlet", "helmholtz": "dirichlet", "heat": "periodic", "reaction_diffusion": "periodic",
            "burgers": "periodic", "navier_stokes": "periodic"}                           # reb/common.py:32-33
VIEW_LABEL = {"random_50pct": "R50", "random_65pct": "R65", "random_80pct": "R80", "block_observed_50pct": "BL", "line_sensors_50pct": "LI",
              "horizontal_lines_50pct": "H", "vertical_lines_50pct": "V", "boundary_band_50pct": "BD", "clustered_50pct": "CL"}   # :34-35
LABEL_VIEW = {v: k for k, v in VIEW_LABEL.items()}                                        # reb/common.py:36
VIEW_COUNT = {"R50": 8192, "R65": 10650, "R80": 13107, "BL": 8284, "LI": 8284, "H": 8192, "V": 8192, "BD": 8284, "CL": 8192}   # :37
DENSE = {"R65": "random_65pct", "R80": "random_80pct"}                                    # reb/sub_old.py:30
CAMPAIGN_VIEWS = {"R50": {"protocol": "random_3pct", "ratio": 0.5}, "R65": {"protocol": "random_3pct", "ratio": 0.65},
                  "R80": {"protocol": "random_3pct", "ratio": 0.8}}                       # reb/sub_old.py:217
NS = "v2_ns_ell009_ref128"                                                                # reb/sub_v2.py:26
PO = "v2_poisson_ell0025_ref128"                                                          # reb/sub_v2.py:27
THIN_MODELS = {
    NS: ["P4__ns__ell009__fno__U256", "P4__ns__ell009__voronoi_cnn__U256", "E6__ns__ell009__fno__U256__nearest"],
    PO: ["V4C__poisson__ell0025__fno__U256", "P4__poisson__ell0025__voronoi_cnn__U256"],
}                                                                                         # reb/sub_v2.py:28-31
REF_MODELS = {
    NS: ["P4__ns__ell009__fno__MXR3_K256", "P4__ns__ell009__voronoi_cnn__MXR3_K256", "N5MXR6__ns__ell009__fno", "E6__ns__ell009__fno__MXR6__nearest",
         "P4__ns__ell009__fno__U1024"],
    PO: ["V4C__poisson__ell0025__fno__MXR3_K256", "P4__poisson__ell0025__voronoi_cnn__MXR3_K256",
         "P7__poisson__ell0025__voronoi_cnn__MXR6_K256_K1024", "V4D__poisson__ell0025__fno__U1024", "P4__poisson__ell0025__voronoi_cnn__U1024"],
}                                                                                         # reb/sub_v2.py:32-36
SOURCES = (1024, 4096)                                                                    # reb/sub_v2.py:37
K = 256                                                                                   # reb/sub_v2.py:38
HISTORICAL = "rev_sub_v1"                     # rex/stageF.py:280 (cohort id of the REV-SUB per-record files)
X5_COHORT = "x5-20261110"                     # rex/paths.py:35
COHORT_KEY = {HISTORICAL: "rev", X5_COHORT: "x5"}       # bench cohort keys (catalog COHORTS)
SUB_MISSING_NS = [("seed__navier_stokes__%s__R50__s%d" % (m, s), v) for m in ("fno", "deeponet") for s in FORMAL_SEEDS
                  for v in ("R65", "R80")]                                                # rex/stageF.py:81
SUB_FLAGS = ("thinning_hurts", "thin_worse_than_train_density", "dense_worse_point_not_resolved", "specialist_better_than_thin")   # :82
NEVER_TRAINED = ["v2__X5F__V4C__poisson__ell0025__fno__U256__s%d__nearest|%s" % (s, v) for s in FORMAL_SEEDS
                 for v in ("U1024", "U4096")]                                             # rex/stageF.py:126-127
MISSING_REASON = {
    "old_ns_seed_subgroup": "never in the REV-SUB task list (reb/sub_old.py loops Poisson / Darcy / Heat); the old NS three-seed checkpoints were "
                            "purged; not recoverable",
    "never_trained": "the U256 nearest-fill FNO of Poisson rough did not exist in REV-SUB; trained as the Stage D 2x2 arm, its thinning is a NEW "
                     "cohort",
}                                                                                         # rex/stageF.py:122-123, 128-129
SUB_HEAD = ["task", "cohort", "panel", "pde_or_slice", "method", "fill", "seed", "train_view", "dense_view", "n_parents", "draws",
            "E_train", "E_dense", "E_thin_single", "draw_sd", "E_ens8", "E_proj_secondary", "dense_trained_ref", "E_dense_trained",
            "dense_minus_train", "dm_lo", "dm_hi", "thin_minus_train", "tm_lo", "tm_hi", "dense_minus_thin", "dt_lo", "dt_hi",
            "ens8_minus_thin", "et_lo", "et_hi", "thin_minus_dense_trained", "ts_lo", "ts_hi", "repair_fraction", "rf_lo", "rf_hi",
            "unrepaired_share", "us_lo", "us_hi", "historical_verdict", "reading"] + list(SUB_FLAGS) + ["check_rf_vs_analysis",
                                                                                                         "check_verdict_vs_analysis"]   # :254-258
SUMMARY_HEAD = ["task", "dense_view", "direct_train_density", "direct_dense", "thin_single_mean", "thin_draw_sd", "ens8", "proj_secondary",
                "thin_minus_sparse", "lo", "hi", "dense_minus_thin", "lo2", "hi2", "repair_fraction", "verdict"]   # reb/sub_aggregate.py:134
PER_RECORD_HEAD = ["model", "arm", "source_view", "draw", "sample_id", "regime", "rel_l2_joint", "h1", "h2", "h3"]   # reb/sub_old.py:298
FFT_SEMANTICS = {"grid": "dropping: Im X[kx = 0] and Im X[kx = n/2] dropped after the y transform, any device (reb/fftsem.py)",
                 "seed": "cuFFT-compatible on CPU (pdeobs.revision.fftcompat.cufft_c2r_on_cpu); native on GPU",
                 "v2": "cuFFT-compatible on CPU (pdeobs.revision.fftcompat.cufft_c2r_on_cpu); native on GPU",
                 "new": "cuFFT-compatible on CPU (pdeobs.revision.fftcompat.cufft_c2r_on_cpu); native on GPU"}   # sub_old 321-330, sub_v2 213-218
RULES = {"bootstrap": "pdeobs.revision.stats.ParentResamples, regime-stratified, B = %d, seed 0, shared by every arm of a model" % BOOT,
         "verdict": "reb.sub_aggregate.verdict: no_gap if dense - train <= 1e-4 or its 95 % lower bound <= 0; full if the lower bound of "
                    "thin - train <= 0; partial if the lower bound of dense - thin > 0; else none",
         "repair_fraction": "(E_dense - E_thin) / (E_dense - E_train); interval = percentiles of the ratio of the bootstrap means; only "
                            "cells with a resolved gap (verdict not no_gap)",
         "unrepaired_share": "(E_thin - E_train) / (E_dense - E_train) = 1 - repair fraction; same interval rule; read every 'full' cell "
                             "with its upper bound; no equivalence is inferred from a non-significant difference",
         "static_projection": "diag:static_projection (privileged diagnostic, secondary, never a thinning result, never ranked)",
         "cohorts": "rev (rev_sub_v1) and x5 (x5-20261110) are never pooled: tallies are keyed by cohort",
         "failures": "a non-finite prediction fails the task (counted in the coverage); finite poor values stay; missing cells are "
                     "listed with a reason, never imputed",
         "test_selection": "none: nothing is selected; every statistic is computed on the full stored test population"}


# ---------------------------------------------------------------------------------------------------------------- scorer
def sha256_array(a: np.ndarray) -> str:
    """reb/common.py:52-58: SHA-256 of dtype string, shape string and raw bytes."""
    a = np.asarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype.str).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def per_record_rel_l2(pred: np.ndarray, target: np.ndarray):
    """reb/common.py:114-134 (verbatim): float64 per-record relative L2 ||p - t|| / max(||t||, 1e-12) over all target values of
    the record; per horizon for (N, T, ...) 5-D arrays. Shape mismatch and non-finite predictions raise: a failed prediction is
    never a poor finite score. Returns (joint, per_horizon or None)."""
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if p.shape != t.shape:
        raise ValueError("shape mismatch %s vs %s" % (p.shape, t.shape))
    if not np.isfinite(p).all():
        raise ValueError("non-finite prediction values in %d records" % int((~np.isfinite(p.reshape(len(p), -1))).any(1).sum()))
    if not np.isfinite(t).all():
        raise ValueError("non-finite target values")
    n = len(p)
    num = np.sqrt(((p - t) ** 2).reshape(n, -1).sum(1))
    den = np.maximum(np.sqrt((t ** 2).reshape(n, -1).sum(1)), EPS)
    joint = num / den
    hor = None
    if p.ndim == 5:  # N T H W C (or N T C H W): the second axis is the horizon
        hn = np.sqrt(((p - t) ** 2).reshape(n, p.shape[1], -1).sum(2))
        hd = np.maximum(np.sqrt((t ** 2).reshape(n, t.shape[1], -1).sum(2)), EPS)
        hor = hn / hd
    return joint, hor


def align_by_id(expected_ids: Sequence[str], ids: Sequence[str], values: np.ndarray) -> np.ndarray:
    """reb/common.py:137-148 (verbatim): align per-record arrays by identity; refuses missing, extra or repeated ids."""
    ids = [str(i) for i in ids]
    expected_ids = [str(i) for i in expected_ids]
    if len(set(ids)) != len(ids):
        raise ValueError("repeated identities in a block")
    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError("repeated identities in the expected population")
    if set(ids) != set(expected_ids):
        raise ValueError("identity mismatch: %d missing, %d extra" % (len(set(expected_ids) - set(ids)), len(set(ids) - set(expected_ids))))
    pos = {i: k for k, i in enumerate(ids)}
    return np.asarray(values)[[pos[i] for i in expected_ids]]


# ---------------------------------------------------------------------------------------------------------------- arms
@dataclass(frozen=True)
class SubArm:
    """One arm of a SUB model as the stored per-record files spell it."""

    label: str
    kind: str                     # direct | thin | proj | ens8
    source_view: str
    draw: int | None = None
    count: int | None = None      # retained sites of a thinned arm
    secondary: bool = False       # the static projection (diag:static_projection)

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "kind": self.kind, "source_view": self.source_view, "draw": self.draw, "count": self.count,
                "method_status": "privileged_diagnostic" if self.secondary else None,
                "diag": "diag:static_projection" if self.secondary else None}


def arm_names(kind: str, dense: str) -> dict[str, str]:
    """Arm names of a (panel, dense view) cell (reb/sub_aggregate.py:71-80, rex/stageF.py:156-160): kind v2 / new -> the
    sparse V2 names (train U256, '_to_256'), any other kind (old, grid, seed) -> the original-panel names (R50)."""
    v2 = kind in ("v2", "new")
    return {"sparse": "direct_U256" if v2 else "direct_R50", "dense": "direct_%s" % dense,
            "thin": ("thin_%s_to_256" if v2 else "thin_%s_to_R50") % dense, "ens8": ("ens8_%s_to_256" if v2 else "ens8_%s_to_R50") % dense,
            "proj": "proj_%s" % dense, "single": "thin_single_%s" % dense}


def panel_views(panel: str, *, grid: int = 128) -> dict[str, Any]:
    """Training view, direct views, dense sources and thinned count of a panel: grid / seed (reb/sub_old.py:242-258), v2
    (reb/sub_v2.py:37-38, 149-158), new (rex/stageF.py:435-436: sources (1024, 4096) on 128^2, else (1024, 2048))."""
    if panel in ("grid", "seed", "old"):
        return {"train": "R50", "direct": ("R50", "R65", "R80"), "sources": ("R65", "R80"), "count": VIEW_COUNT["R50"], "layout": "grid"}
    if panel in ("v2", "new"):
        src = SOURCES if panel == "v2" else ((1024, 4096) if int(grid) == 128 else (1024, 2048))
        return {"train": "U%d" % K, "direct": tuple("U%d" % s for s in (K,) + tuple(src)), "sources": tuple("U%d" % s for s in src),
                "count": K, "layout": "channels_first"}
    raise ValueError("panel must be grid, seed, v2 or new, not %r" % panel)


def plan_arms(panel: str, *, static: bool, train_view: str | None = None, thin: bool = True, grid: int = 128) -> list[SubArm]:
    """The arms of one model in the order the campaign wrote them (reb/sub_old.py:234-284, reb/sub_v2.py:149-177,
    rex/stageF.py:472-498). Grid / seed specialists (train view R65 / R80) have their own view only; V2 references
    (``thin=False``) have the direct arms only."""
    pv = panel_views(panel, grid=grid)
    tv = train_view or pv["train"]
    if panel in ("grid", "seed", "old") and tv != pv["train"]:
        return [SubArm("direct_%s" % tv, "direct", tv)]
    arms = [SubArm("direct_%s" % v, "direct", v) for v in pv["direct"]]
    if not thin:
        return arms
    for v in pv["sources"]:
        names = arm_names(panel, v)
        for d in range(N_DRAWS):
            arms.append(SubArm("%s__d%d" % (names["thin"], d), "thin", v, d, pv["count"]))
            if static:
                arms.append(SubArm("proj_%s__d%d" % (v, d), "proj", v, d, None, True))
        arms.append(SubArm(names["ens8"], "ens8", v, None, pv["count"]))
    return arms


def suite(key: str, *, static: bool = True, grid: int = 128) -> dict[str, Any]:
    """Arms of ``suite:sub_grid`` (original grid and three-seed panels: the 200 original test identities per PDE, R50-trained
    checkpoints on R50 / R65 / R80 and the thinned R65 / R80 -> 8,192 arms) and ``suite:sub_v2`` (sparse V2 panel: the 1,800
    test parents, U256-trained checkpoints on U256 / U1024 / U4096 and the thinned U1024 / U4096 -> 256 arms)."""
    k = key.split(":", 1)[1] if key.startswith("suite:") else key
    k = k.strip().lower()
    if k == "sub_grid":
        panel, pop, src = "grid", "test: the 200 original test identities of the PDE (stable_split, seed 20260804)", "reb/sub_old.py::run_task"
    elif k == "sub_v2":
        panel, pop, src = "v2", "test: the 1,800 V2 test parents of the slice (v2_split)", "reb/sub_v2.py::run_task"
    else:
        raise KeyError("SUB suites are sub_grid and sub_v2, not %r" % key)
    pv = panel_views(panel, grid=grid)
    return {"key": k, "panel": panel, "population": pop, "contract": THIN_CONTRACT, "source": src, "draws": N_DRAWS, "count": pv["count"],
            "train_view": pv["train"], "direct_views": list(pv["direct"]), "dense_sources": list(pv["sources"]),
            "arms": [a.to_dict() for a in plan_arms(panel, static=static, grid=grid)],
            "note": "a thinned mask is a uniform count-subset of the acquired dense cells (pdeobs.bench.thin); every observation-derived "
                    "input is rebuilt from the retained mask; the static projection arms exist for static PDEs only"}


# ---------------------------------------------------------------------------------------------------------------- layouts
def paper_view_masks(sample_ids: Sequence[str], mask_cfg: Mapping[str, Any], shape: Sequence[int] = (128, 128), *,
                     seed: int = CAMPAIGN_SEED) -> np.ndarray:
    """Masks (N, H, W) of a frozen paper view from the benchmark's seed chain (sample identity + protocol), field values
    play no part: reb/overlap.py:130-141 (view_masks), the chain BenchmarkDataset._mask applies in reb/sub_old.py:92-101
    (acquired_masks; the probe (128, 128, 1) gives the spatial shape)."""
    from ...masks import generate_mask
    from ...registry import MASK_REGISTRY
    from ...schema import derive_seed
    options = dict(mask_cfg)
    protocol = MASK_REGISTRY.resolve_name(str(options.pop("protocol")))
    out = []
    for sid in sample_ids:
        s = derive_seed(int(seed), "mask", sid, protocol)
        out.append(generate_mask(protocol, tuple(shape), seed=s, **options))
    return np.asarray(out, dtype=bool)


def grid_layouts(sample_ids: Sequence[str], views: Sequence[str] = ("R50", "R65", "R80"), shape: Sequence[int] = (128, 128)) -> dict:
    """{view: {sample id: (H, W) mask}} of the original-panel views R50 / R65 / R80 (CAMPAIGN_VIEWS, reb/sub_old.py:217)."""
    ids = [str(s) for s in sample_ids]
    out = {}
    for v in views:
        arr = paper_view_masks(ids, CAMPAIGN_VIEWS[v], shape)
        out[v] = {s: arr[k] for k, s in enumerate(ids)}
    return out


def thin_dataset_label(panel: str, *, pde: str | None = None, dataset_id: str | None = None) -> str:
    """The ``dataset`` label of the thinning seed: 'old_<pde>' for the grid / seed panels (reb/sub_old.py:258), the V2 dataset
    id for the v2 / new panels (reb/sub_v2.py:158, rex/stageF.py:479)."""
    if panel in ("grid", "seed", "old"):
        if not pde:
            raise ValueError("the grid / seed panels label their thinning by the PDE ('old_<pde>')")
        return "old_" + str(pde)
    if not dataset_id:
        raise ValueError("the v2 / new panels label their thinning by the V2 dataset id")
    return str(dataset_id)


def thinned_masks(acquired: Mapping[str, np.ndarray], count: int, *, dataset: str, source_view: str, draw: int,
                  parents: Mapping[str, str] | None = None) -> dict[str, np.ndarray]:
    """{sample: thinned mask} of one draw, with bench.thin.thin_mask (the port of reb.thin). ``parents`` maps a sample to its
    parent (V2, reb/sub_v2.py:158); without it the sample id is the parent (grid: one record per parent, reb/sub_old.py:258).
    Count and inclusion are checked (reb/sub_old.py:259-261, reb/sub_v2.py:159-161)."""
    thin = {s: thin_mask(m, int(count), dataset=dataset, parent=(s if parents is None else parents[s]), source_view=source_view, draw=int(draw))
            for s, m in acquired.items()}
    for s, m in thin.items():
        if int(m.sum()) != int(count) or (m & ~np.asarray(acquired[s], dtype=bool)).any():
            raise RuntimeError("thinned mask violates count or inclusion")
    return thin


def masks_digest(table: Mapping[str, np.ndarray], expected: Sequence[str]) -> str:
    """Block mask digest: SHA-256 of the concatenated per-record mask hashes in the expected order (reb/sub_old.py:265,
    reb/sub_v2.py:165, rex/stageF.py:486); stored as blocks[arm]['mask_digest']."""
    return hashlib.sha256("".join(mask_hash(table[s]) for s in expected).encode()).hexdigest()


def check_acquired(layout: Mapping[str, np.ndarray], view: str, panel: str) -> None:
    """The acquired count of every record equals the frozen count (reb/sub_old.py:251-253; reb/sub_v2.py:141-142)."""
    want = VIEW_COUNT[view] if panel in ("grid", "seed", "old") else int(view[1:])
    for sid, m in layout.items():
        if int(np.asarray(m).sum()) != want:
            if panel in ("grid", "seed", "old"):
                raise RuntimeError("acquired count %d of %s differs from the frozen count" % (int(np.asarray(m).sum()), view))
            raise RuntimeError("acquired count differs from %s" % view)


def static_projection(acquired_stack: np.ndarray, pa: np.ndarray, ta: np.ndarray, *, layout: str) -> np.ndarray:
    """Secondary arm (diag:static_projection): every acquired dense value written back after the thinned prediction.
    layout 'grid' (channels last, reb/sub_old.py:274-276) or 'channels_first' (V2 / x5, reb/sub_v2.py:171-172,
    rex/stageF.py:492-493)."""
    arr = np.asarray(acquired_stack)
    if layout == "grid":
        shape = (arr.shape[0],) + (1,) * 0 + arr.shape[1:] + (1,) * (pa.ndim - 3)
        return np.where(arr.reshape(shape), ta, pa)
    return np.where(arr[:, None], ta, pa)


def ensemble_prediction(predictions: Sequence[np.ndarray]) -> np.ndarray:
    """Mean of the thinned predictions, accumulated in float64 in draw order and divided by N_DRAWS, cast to float32
    (reb/sub_old.py:268-282, reb/sub_v2.py:167-177)."""
    acc = None
    for pa in predictions:
        if acc is None:
            acc = np.zeros_like(pa, dtype=np.float64)
        acc += pa
    return (acc / N_DRAWS).astype(np.float32)


def evaluate_model(predict: Callable[[Mapping[str, np.ndarray], str], tuple], targets: tuple[Sequence[str], np.ndarray] | None = None, *,
                   expected: Sequence[str], regime: Mapping[str, str], panel: str, model_id: str, layouts: Mapping[str, Mapping[str, np.ndarray]],
                   static: bool, dataset: str, parents: Mapping[str, str] | None = None, train_view: str | None = None, thin: bool = True,
                   grid: int = 128) -> dict[str, Any]:
    """The arms of one checkpoint (reb/sub_old.py:222-284, reb/sub_v2.py:126-177, rex/stageF.py:451-498) from a forward pass.

    ``predict(layout, arm)`` -> ``(ids, pred)`` or ``(ids, pred, target)``: the model on the layout {sample id: (H, W) bool}
    (inputs rebuilt from that mask only); ``targets`` = (ids, values) when ``predict`` returns no target. ``layouts`` holds
    the acquired masks {view: {sample: mask}} (grid: R50 / R65 / R80, :func:`grid_layouts`; V2: U256 / U1024 / U4096,
    bench.masks). ``dataset`` is the thinning label (:func:`thin_dataset_label`); ``parents`` the V2 parent ids.
    Returns the per-record rows (PER_RECORD_HEAD) and the blocks, exactly as the campaign wrote them. A non-finite prediction
    raises (the task fails; never a poor finite score)."""
    expected = [str(s) for s in expected]
    pv = panel_views(panel, grid=grid)
    tv = train_view or pv["train"]
    if thin and panel in ("v2", "new") and parents is None:
        raise ValueError("the V2 / x5 thinning seeds are labelled by the parent id (reb/sub_v2.py:158): pass parents")
    rows: list[list[Any]] = []
    blocks: dict[str, dict[str, Any]] = {}
    tgt = None if targets is None else ([str(i) for i in targets[0]], np.asarray(targets[1]))

    def call(table, arm):
        t1 = time.time()
        out = predict(table, arm)
        if len(out) == 3:
            ids, p, t = out
        else:
            if tgt is None:
                raise ValueError("predict returned no target: pass targets=(ids, values)")
            ids, p = out
            t = align_by_id(ids, tgt[0], tgt[1])          # the targets in the prediction's id order (values unchanged)
        return [str(i) for i in ids], p, t, time.time() - t1

    def score(arm, source, draw, ids, pred, target, *, seconds, mhash=None):
        pa = align_by_id(expected, ids, pred)
        ta = align_by_id(expected, ids, target)
        joint, hor = per_record_rel_l2(pa, ta)
        for k, sid in enumerate(expected):
            h = [float(x) for x in hor[k]] if hor is not None else ["", "", ""]
            rows.append([model_id, arm, source, draw, sid, regime[sid], float(joint[k]), *h])
        blocks[arm] = {"mean": float(joint.mean()), "n": int(len(joint)), "seconds": round(seconds, 3), "prediction_sha256": sha256_array(pa),
                       "mask_digest": mhash}
        if hor is not None and panel != "new":           # rex/stageF.py thin_one keeps no per-horizon block mean
            blocks[arm]["mean_per_horizon"] = [float(x) for x in hor.mean(0)]
        return pa, ta

    if panel in ("grid", "seed", "old") and tv != pv["train"]:   # matched-dense specialists: their own view only
        ids, p, t, sec = call(layouts[tv], "direct_%s" % tv)
        score("direct_%s" % tv, tv, "", ids, p, t, seconds=sec)
        return _model_result(model_id, panel, expected, rows, blocks, tv)
    for v in pv["direct"]:
        ids, p, t, sec = call(layouts[v], "direct_%s" % v)
        score("direct_%s" % v, v, "", ids, p, t, seconds=sec)
    if thin:
        for v in pv["sources"]:
            acquired = layouts[v]
            check_acquired(acquired, v, panel)
            names = arm_names(panel, v)
            acc, acc_t = None, None
            for d in range(N_DRAWS):
                tm = thinned_masks(acquired, pv["count"], dataset=dataset, source_view=v, draw=d,
                                   parents=None if panel in ("grid", "seed", "old") else parents)
                arm = "%s__d%d" % (names["thin"], d)
                ids, p, t, sec = call(tm, arm)
                digest = masks_digest(tm, expected)
                pa, ta = score(arm, v, d, ids, p, t, seconds=sec, mhash=digest)
                if acc is None:
                    acc = np.zeros_like(pa, dtype=np.float64)
                    acc_t = ta
                acc += pa
                if static:
                    proj = static_projection(np.stack([np.asarray(acquired[s], dtype=bool) for s in expected]), pa, ta, layout=pv["layout"])
                    pj, _ = per_record_rel_l2(proj, ta)
                    for k, sid in enumerate(expected):
                        rows.append([model_id, "proj_%s__d%d" % (v, d), v, d, sid, regime[sid], float(pj[k]), "", "", ""])
                    blocks["proj_%s__d%d" % (v, d)] = {"mean": float(pj.mean()), "n": int(len(pj))}
                    if panel == "new":
                        blocks["proj_%s__d%d" % (v, d)]["label"] = "secondary full-field diagnostic"
            mean_pred = (acc / N_DRAWS).astype(np.float32)
            score(names["ens8"], v, "ens8", expected, mean_pred, acc_t, seconds=0.0)
            del acc, acc_t, mean_pred
    return _model_result(model_id, panel, expected, rows, blocks, tv)


def _model_result(model_id, panel, expected, rows, blocks, train_view) -> dict[str, Any]:
    from ...revision.contracts import ids_sha256
    return {"model_id": model_id, "panel": panel, "train_view": train_view, "rows": rows, "blocks": blocks, "head": list(PER_RECORD_HEAD),
            "population": {"n": len(expected), "ids_sha256": ids_sha256(expected)}, "contract": THIN_CONTRACT,
            "fft_semantics": FFT_SEMANTICS.get(panel)}


def write_per_record(path: str | Path, rows: Iterable[Sequence[Any]]) -> int:
    """reb/common.py:99-111 (write_csv_gz, header PER_RECORD_HEAD, gzip level 5, atomic rename). Deviation: refuses an existing
    file (bench results are written once)."""
    path = Path(path)
    if path.exists():
        raise FileExistsError("%s exists; results are never overwritten" % path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-%d" % os.getpid())
    n = 0
    with gzip.open(tmp, "wt", encoding="utf-8", newline="", compresslevel=5) as f:
        w = csv.writer(f)
        w.writerow(PER_RECORD_HEAD)
        for r in rows:
            w.writerow(r)
            n += 1
    os.replace(tmp, path)
    return n


def agreement(mine: Mapping[str, float], verified: Mapping[str, float]) -> dict[str, Any]:
    """Per-record check of a direct arm against the 2026-09-25 verification (reb/sub_old.py:295-296); ``verified`` holds
    the joint errors {sample id: rel_l2_joint}."""
    rel = [abs(mine[s] - verified[s]) / max(abs(verified[s]), 1e-12) for s in mine if s in verified]
    return {"compared": len(rel), "max_rel_diff": float(max(rel)) if rel else None, "mean_rel_diff": float(np.mean(rel)) if rel else None,
            "missing": len(mine) - len(rel)}


def replay_statistics(ids: Sequence[str], errors: Sequence[float], verified: Mapping[str, float]) -> dict[str, Any]:
    """The replay statistics of reb/fft_diag.py:28-31 (errors now vs the verified joint errors of the same ids)."""
    rel = np.array([abs(float(x) - verified[i]) / max(verified[i], 1e-12) for i, x in zip(ids, errors)])
    signed = float(np.mean([float(x) - verified[i] for i, x in zip(ids, errors)]))
    return {"records": len(ids), "mean_error_now": float(np.mean(errors)), "mean_error_verified": float(np.mean([verified[i] for i in ids])),
            "max_rel_diff": float(rel.max()), "mean_rel_diff": float(rel.mean()), "mean_signed_diff": signed}


# ---------------------------------------------------------------------------------------------------------------- FFT semantics
def _native_irfft2():
    from ...revision.fftcompat import _NATIVE_IRFFT2   # torch's own irfft2, recorded when fftcompat was first imported
    return _NATIVE_IRFFT2


def irfft2_drop(input, s=None, dim=(-2, -1), norm=None, *, out=None):
    """reb/fftsem.py:13-26 (verbatim): irfft2 with Im X[..., 0] and Im X[..., n/2] dropped after the y transform, on any
    device; other calls go to the native routine. The semantics that replay the 2026-09-25 grid verification."""
    import torch
    native = _native_irfft2()
    if out is not None or tuple(dim) not in ((-2, -1), (input.ndim - 2, input.ndim - 1)) or norm != "ortho":
        return native(input, s=s, dim=dim, norm=norm, out=out)
    h = int(input.shape[-2] if s is None else s[0])
    w = int(2 * (input.shape[-1] - 1) if s is None else s[1])
    if w % 2:
        return native(input, s=s, dim=dim, norm=norm, out=out)
    y = torch.fft.ifft(input, n=h, dim=-2, norm="ortho")
    im = y.imag.clone()
    im[..., 0] = 0.0
    if y.shape[-1] > w // 2:
        im[..., w // 2] = 0.0
    return torch.fft.irfft(torch.complex(y.real, im), n=w, dim=-1, norm="ortho")


@contextlib.contextmanager
def dropping_semantics():
    """reb/fftsem.py:29-36: within the block torch.fft.irfft2 follows :func:`irfft2_drop`."""
    import torch
    _native_irfft2()
    previous = torch.fft.irfft2
    torch.fft.irfft2 = irfft2_drop
    try:
        yield
    finally:
        torch.fft.irfft2 = previous


def fft_context(panel: str, device: str = "cpu"):
    """The FFT semantics of the stored scores: grid -> dropping semantics (any device, reb/sub_old.py:321-324); October and
    x5 checkpoints (seed, v2, new) on CPU -> cuFFT-compatible C2R (reb/sub_old.py:325-328, reb/sub_v2.py:213-216,
    rex/stageF.py:527-530); on GPU the native transform."""
    if panel == "grid":
        return dropping_semantics()
    if str(device) == "cpu":
        from ...revision.fftcompat import cufft_c2r_on_cpu
        return cufft_c2r_on_cpu()
    return contextlib.nullcontext()


# ---------------------------------------------------------------------------------------------------------------- task lists
def task_list(kind: str) -> list[dict[str, Any]]:
    """reb/sub_old.py:150-167 (verbatim): the original-grid (49 R50 + 98 R65 / R80 specialists) and three-seed (18 + 36) tasks."""
    if kind == "grid":
        out = []
        for pde in PDES_STATIC + PDES_TEMPORAL:
            for m in METHODS:
                out.append({"tid": "grid__%s__%s__R50" % (pde, m), "kind": "grid", "identity": "%s/%s/random_50pct" % (pde, m), "pde": pde,
                            "method": m, "train_view": "R50", "panel": "original_grid"})
                for v in ("R65", "R80"):
                    out.append({"tid": "grid__%s__%s__%s" % (pde, m, v), "kind": "grid", "identity": "%s/%s/%s" % (pde, m, LABEL_VIEW[v]), "pde": pde,
                                "method": m, "train_view": v, "panel": "original_grid_specialist"})
        return out
    if kind == "seeds":
        out = []
        for pde in ("poisson", "darcy", "heat"):
            for m in ("fno", "deeponet"):
                for s in FORMAL_SEEDS:
                    for v, fam in (("R50", "H2"), ("R65", None), ("R80", None)):
                        out.append({"tid": "seed__%s__%s__%s__s%d" % (pde, m, v, s), "kind": "seed", "pde": pde, "method": m, "train_view": v,
                                    "seed": s, "family": fam,
                                    "panel": "three_seed_old_data" if v == "R50" else "three_seed_old_data_specialist"})
        return out
    raise ValueError(kind)


def all_runs() -> list[tuple[str, str, str]]:
    """reb/sub_v2.py:41-47 (verbatim): (run, dataset id, 'thin' | 'ref') of the sparse V2 panel (15 thinned + 30 references)."""
    out = []
    for ds, names in THIN_MODELS.items():
        out += [("%s__s%d" % (n, s), ds, "thin") for n in names for s in FORMAL_SEEDS]
    for ds, names in REF_MODELS.items():
        out += [("%s__s%d" % (n, s), ds, "ref") for n in names for s in FORMAL_SEEDS]
    return out


def task_ids() -> list[str]:
    """reb/sub_status.py:14-17: every REV-SUB task id (the 246-task denominator of the coverage)."""
    return [t["tid"] for k in ("grid", "seeds") for t in task_list(k)] + ["v2__" + r for r, _, _ in all_runs()]


def coverage(root: str | Path) -> dict[str, Any]:
    """reb/sub_status.py:20-25 (read only: the done / failed markers of the claim ledger; nothing is created)."""
    root = Path(root)
    ids = task_ids()
    done = [t for t in ids if (root / "done" / (t + ".json")).exists()]
    failed = [t for t in ids if (root / "failed" / (t + ".json")).exists()]
    return {"total": len(ids), "done": len(done), "failed": len(failed), "left": len(ids) - len(done) - len(failed), "failed_ids": failed,
            "per_record_files": sum(1 for t in ids if (root / "per_record" / (t + ".csv.gz")).exists())}


def parse_run(run: str) -> dict[str, Any]:
    """reb/sub_v2.py:50-54 (verbatim): labels of a V2 run id."""
    p = run.split("__")
    proto = "__".join(p[4:-1]) or {"N3GJ2": "GJ2_K256", "N5MXR6": "MXR6_K256_K1024"}.get(p[0], "")
    pde = {"ns": "navier_stokes"}.get(p[1], p[1])
    return {"cohort": p[0], "key": p[1], "pde": pde, "ell": p[2], "method": p[3], "protocol": proto, "seed": int(p[-1][1:]), "grid": 128,
            "dataset_id": "v2_%s_%s_ref128" % (p[1], p[2])}


def recipe_of(run: str, recipes_path: str | Path) -> dict[str, Any]:
    """reb/sub_v2.py:57-69: the frozen recipe of a V2 run (configs/paper/october/recipes.yaml); P7 reuses the frozen P4 recipe
    of its slice. Deviation: raises LookupError where the source raised SystemExit."""
    import yaml
    info = parse_run(run)
    with open(recipes_path, encoding="utf-8") as fh:
        groups = yaml.safe_load(fh)["groups"]
    cohort = {"P7": "P4"}.get(info["cohort"], info["cohort"])
    for g in groups:
        if g["cohort"] == cohort and g["dataset_id"] == info["dataset_id"] and g["method"] == info["method"] and "recipe" in g:
            rec = dict(g["recipe"])
            proto = info["protocol"].replace("__nearest", "")
            rec.update(id=run, pde=info["pde"], dataset_id=info["dataset_id"], protocol=proto, seed=info["seed"], grid=rec.get("grid"))
            return rec
    raise LookupError("no frozen recipe for %s" % run)


# ---------------------------------------------------------------------------------------------------------------- aggregation (reb)
def read_rows(path: str | Path):
    """reb/sub_aggregate.py:20-30 (verbatim): {arm: {sample_id: joint}}, {arm: {sample_id: (h1, h2, h3)}}, regimes."""
    arms, hor, reg = defaultdict(dict), defaultdict(dict), {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s = r["sample_id"]
            arms[r["arm"]][s] = float(r["rel_l2_joint"])
            reg[s] = r["regime"]
            if r.get("h1"):
                hor[r["arm"]][s] = (float(r["h1"]), float(r["h2"]), float(r["h3"]))
    return arms, hor, reg


def single_draw_mean(arms: Mapping[str, Mapping[str, float]], prefix: str, ids: Sequence[str]):
    """reb/sub_aggregate.py:33-40 (verbatim): per-record mean over the draws of an arm family, and the per-draw population means."""
    keys = sorted(k for k in arms if k.startswith(prefix + "__d"))
    if not keys:
        return None, []
    per_draw = [np.mean([arms[k][s] for s in ids]) for k in keys]
    per_rec = {s: float(np.mean([arms[k][s] for k in keys])) for s in ids}
    return per_rec, per_draw


def verdict(res, by_arm: Mapping[str, Mapping[str, float]], sparse_key: str, dense_key: str, thin_key: str, band: float = BAND) -> dict[str, Any]:
    """reb/sub_aggregate.py:43-62 (verbatim): the frozen verdict rule (full / partial / none / no_gap) and the repair fraction."""
    from ...revision.stats import paired_difference

    def v(k):
        return res.vector(by_arm[k])
    thin_vs_sparse = paired_difference(res, v(thin_key), v(sparse_key))
    dense_vs_thin = paired_difference(res, v(dense_key), v(thin_key))
    dense_vs_sparse = paired_difference(res, v(dense_key), v(sparse_key))
    gap = dense_vs_sparse["mean_diff"]
    rec = {"thin_minus_train_density": thin_vs_sparse, "dense_minus_thin": dense_vs_thin, "dense_minus_train_density": dense_vs_sparse}
    if gap <= band or dense_vs_sparse["ci95"][0] <= 0:
        rec["verdict"] = "no_gap"
        rec["repair_fraction"] = None
        return rec
    rec["repair_fraction"] = float(dense_vs_thin["mean_diff"] / gap)
    if thin_vs_sparse["ci95"][0] <= 0:
        rec["verdict"] = "full"
    elif dense_vs_thin["ci95"][0] > 0:
        rec["verdict"] = "partial"
    else:
        rec["verdict"] = "none"
    return rec


def analyse_arms(arms: Mapping[str, Mapping[str, float]], hor: Mapping[str, Mapping[str, tuple]], reg: Mapping[str, str], kind: str, *,
                 boot: int = BOOT) -> dict[str, Any]:
    """reb/sub_aggregate.py:65-105 (verbatim, arrays instead of a path): arm means, single-draw arm, draw spread, verdicts and
    the ensemble-minus-single difference of one model. ``kind`` 'old' (grid / seed) or 'v2'."""
    from ...revision.stats import ParentResamples, paired_difference
    ids = sorted(reg)
    res = ParentResamples(ids, reg, boot=int(boot), seed=SEED)
    out = {"records": len(ids), "arms": {}}
    if kind == "old":
        sparse, denses = "direct_R50", ("R65", "R80")

        def fam(v):
            return "thin_%s_to_R50" % v

        def ens(v):
            return "ens8_%s_to_R50" % v
    else:
        sparse, denses = "direct_U256", ("U1024", "U4096")

        def fam(v):
            return "thin_%s_to_256" % v

        def ens(v):
            return "ens8_%s_to_256" % v

    def proj(v):
        return "proj_%s" % v
    for a in arms:
        if "__d" not in a:
            out["arms"][a] = {"mean": float(np.mean(list(arms[a].values()))), "n": len(arms[a])}
            if a in hor:
                out["arms"][a]["mean_h"] = [float(x) for x in np.mean(list(hor[a].values()), axis=0)]
    by = dict(arms)
    for v in denses:
        per_rec, per_draw = single_draw_mean(arms, fam(v), ids)
        if per_rec is None:
            continue
        key = "thin_single_%s" % v
        by[key] = per_rec
        out["arms"][key] = {"mean": float(np.mean(list(per_rec.values()))), "per_draw_mean": [float(x) for x in per_draw],
                            "draw_sd": float(np.std(per_draw, ddof=1)), "n": len(per_rec)}
        hk = [k for k in hor if k.startswith(fam(v) + "__d")]
        if hk:
            out["arms"][key]["mean_h"] = [float(np.mean([np.mean([hor[k][s][h] for s in ids]) for k in hk])) for h in range(3)]
        per_p, _ = single_draw_mean(arms, proj(v), ids)
        if per_p is not None:
            out["arms"]["proj_single_%s" % v] = {"mean": float(np.mean(list(per_p.values()))), "n": len(per_p),
                                                 "label": "secondary arm: acquired dense values written back"}
        dk = "direct_%s" % v
        if dk in by and sparse in by:
            out["thin_%s" % v] = verdict(res, by, sparse, dk, key)
        if ens(v) in by:
            out["ens8_minus_single_%s" % v] = paired_difference(res, res.vector(by[ens(v)]), res.vector(per_rec))
    return out


def analyse(path: str | Path, kind: str, *, boot: int = BOOT) -> dict[str, Any]:
    """reb/sub_aggregate.py:65-105: :func:`analyse_arms` of one stored per-record file."""
    arms, hor, reg = read_rows(path)
    return analyse_arms(arms, hor, reg, kind, boot=boot)


def is_specialist(tid: str) -> bool:
    """reb/sub_aggregate.py:118: a grid / seed task trained at R65 / R80 (its own view only)."""
    return tid.startswith(("grid__", "seed__")) and not tid.split("__")[3].startswith("R50")


def summary_rows(tid: str, a: Mapping[str, Any]) -> list[list[Any]]:
    """reb/sub_aggregate.py:129-133 (verbatim): the summary.csv rows (SUMMARY_HEAD) of one analysed model."""
    rows = []
    for v in ("R65", "R80", "U1024", "U4096"):
        if "thin_%s" % v in a:
            t = a["thin_%s" % v]
            sp = a["arms"].get("direct_R50", a["arms"].get("direct_U256"))
            rows.append([tid, v, sp["mean"], a["arms"]["direct_%s" % v]["mean"], a["arms"]["thin_single_%s" % v]["mean"],
                         a["arms"]["thin_single_%s" % v]["draw_sd"],
                         a["arms"].get("ens8_%s_to_R50" % v, a["arms"].get("ens8_%s_to_256" % v, {})).get("mean"),
                         a["arms"].get("proj_single_%s" % v, {}).get("mean"), t["thin_minus_train_density"]["mean_diff"],
                         *t["thin_minus_train_density"]["ci95"], t["dense_minus_thin"]["mean_diff"], *t["dense_minus_thin"]["ci95"],
                         t.get("repair_fraction"), t["verdict"]])
    return rows


def tally(rows: Sequence[Sequence[Any]]) -> dict[str, dict[str, int]]:
    """reb/sub_aggregate.py:140-144 (verbatim): verdict counts per panel group (grid / seed / v2) and dense view."""
    t = defaultdict(lambda: defaultdict(int))
    for r in rows:
        group = "grid" if r[0].startswith("grid__") else ("seed" if r[0].startswith("seed__") else "v2")
        t["%s|%s" % (group, r[1])][r[-1]] += 1
    return {k: dict(v) for k, v in t.items()}


def aggregate_historical(root: str | Path, *, boot: int = BOOT) -> dict[str, Any]:
    """reb/sub_aggregate.py:108-147 without the writers (summary.csv, analysis.json, tally.json, LaTeX): per model
    :func:`analyse` (specialists: arm means only), the summary rows and the tally. Deviation: a missing or partial
    blocks/<task>.json leaves the timing / agreement fields empty instead of raising (they carry no statistic)."""
    root = Path(root)
    models: dict[str, Any] = {}
    rows: list[list[Any]] = []
    for p in sorted((root / "per_record").glob("*.csv.gz")):
        tid = p.name[:-7]
        kind = "v2" if tid.startswith("v2__") else "old"
        if is_specialist(tid):
            arms, _, _ = read_rows(p)
            models[tid] = {"specialist": True, "arms": {a: float(np.mean(list(v.values()))) for a, v in arms.items()}}
            continue
        a = analyse(p, kind, boot=boot)
        bp = root / "blocks" / (tid + ".json")
        if bp.exists():
            block = json.loads(bp.read_text())
            secs = {k: v.get("seconds") for k, v in (block.get("blocks") or {}).items() if "seconds" in v}
            a["seconds_total"] = block.get("seconds")
            a["seconds_direct_sparse"] = secs.get("direct_R50", secs.get("direct_U256"))
            a["agreement"] = block.get("agreement_with_20260925_verification")
        models[tid] = a
        rows += summary_rows(tid, a)
    return {"models": models, "rows": rows, "head": list(SUMMARY_HEAD), "tally": tally(rows)}


# ---------------------------------------------------------------------------------------------------------------- stage F (rex)
def boot_ratio(res, num_a: np.ndarray, num_b: np.ndarray, den_a: np.ndarray, den_b: np.ndarray) -> list:
    """rex/stageF.py:136-147 (verbatim): 95 % percentile interval of (mean(num_a) - mean(num_b)) / (mean(den_a) - mean(den_b))
    over the shared resamples (non-finite ratios dropped; [None, None] if none is finite)."""
    bn = res.boot_mean(num_a) - res.boot_mean(num_b)
    bd = res.boot_mean(den_a) - res.boot_mean(den_b)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = bn / bd
    r = r[np.isfinite(r)]
    if not len(r):
        return [None, None]
    lo, hi = np.quantile(r, [0.025, 0.975])
    return [float(lo), float(hi)]


def sub_cell(arms: Mapping[str, Mapping[str, float]], reg: Mapping[str, str], kind: str, dense: str, spec_arm: Mapping[str, float] | None,
             band: float = BAND, boot: int | None = None) -> dict[str, Any] | None:
    """rex/stageF.py:150-212 (verbatim): one (model, dense view) cell: the four error kinds, paired differences, repair
    fraction and unrepaired share with intervals, the historical verdict (:func:`verdict`) and the flags. None if arms are
    missing."""
    from ...revision.stats import ParentResamples, paired_difference
    v2 = kind in ("v2", "new")
    sparse = "direct_U256" if v2 else "direct_R50"
    fam = ("thin_%s_to_256" if v2 else "thin_%s_to_R50") % dense
    ens = ("ens8_%s_to_256" if v2 else "ens8_%s_to_R50") % dense
    dk = "direct_%s" % dense
    ids = sorted(reg)
    if dk not in arms or sparse not in arms:
        return None
    per_rec, per_draw = single_draw_mean(arms, fam, ids)
    if per_rec is None:
        return None
    res = ParentResamples(ids, reg, boot=int(boot or BOOT), seed=SEED)
    by = dict(arms)
    key = "thin_single_%s" % dense
    by[key] = per_rec
    hist = verdict(res, by, sparse, dk, key, band=band)
    A, D, T = res.vector(arms[sparse]), res.vector(arms[dk]), res.vector(per_rec)
    E = res.vector(arms[ens]) if ens in arms else None
    S = res.vector(spec_arm) if spec_arm else None

    def m(v):
        return float(np.nanmean(v))
    out = {"n_parents": len(ids), "draws": len(per_draw),
           "draw_sd": float(np.std(per_draw, ddof=1)) if len(per_draw) > 1 else None,
           "E_train": m(A), "E_dense": m(D), "E_thin_single": m(T), "E_ens8": m(E) if E is not None else None,
           "E_dense_trained": m(S) if S is not None else None,
           "historical_verdict": hist["verdict"], "historical_repair_fraction": hist.get("repair_fraction")}
    diffs = {"dense_minus_train": (D, A), "thin_minus_train": (T, A), "dense_minus_thin": (D, T)}
    if E is not None:
        diffs.update(ens8_minus_thin=(E, T), ens8_minus_train=(E, A))
    if S is not None:
        diffs.update(thin_minus_dense_trained=(T, S), dense_minus_dense_trained=(D, S))
        if E is not None:
            diffs["ens8_minus_dense_trained"] = (E, S)
    out["paired"] = {k: paired_difference(res, x, y) for k, (x, y) in diffs.items()}
    gap = out["E_dense"] - out["E_train"]
    if hist["verdict"] != "no_gap" and gap:
        out["repair_fraction"] = (out["E_dense"] - out["E_thin_single"]) / gap
        out["repair_fraction_ci95"] = boot_ratio(res, D, T, D, A)
        out["unrepaired_share"] = (out["E_thin_single"] - out["E_train"]) / gap
        out["unrepaired_share_ci95"] = boot_ratio(res, T, A, D, A)
    else:
        out["repair_fraction"] = out["unrepaired_share"] = None
        out["repair_fraction_ci95"] = [None, None]
        out["unrepaired_share_ci95"] = [None, None]
    p = out["paired"]

    def ci(k, i):
        return ((p.get(k) or {}).get("ci95") or [None, None])[i]
    out["flags"] = {"thinning_hurts": bool(ci("dense_minus_thin", 1) is not None and ci("dense_minus_thin", 1) < 0),
                    "thin_worse_than_train_density": bool(ci("thin_minus_train", 0) is not None and ci("thin_minus_train", 0) > 0),
                    "dense_worse_point_not_resolved": bool(hist["verdict"] == "no_gap" and gap > 0),
                    "specialist_better_than_thin": bool(ci("thin_minus_dense_trained", 0) is not None and ci("thin_minus_dense_trained", 0) > 0)}
    out["reading"] = {"full": "no remaining gap detected (upper 95 %% bound of the unrepaired share: %s); not equivalence"
                              % out["unrepaired_share_ci95"][1],
                      "partial": "resolved repair with a resolved remaining gap", "none": "no resolved repair",
                      "no_gap": "nothing to repair"}[hist["verdict"]]
    return out


def parse_sub_task(tid: str) -> dict[str, str]:
    """rex/stageF.py:215-234 (verbatim): labels of a REV-SUB / new-cohort task id (grid__, seed__, v2__ incl. v2__X5F__...__nearest)."""
    p = tid.split("__")
    if p[0] == "grid":
        return {"panel": "grid", "pde_or_slice": p[1], "method": p[2], "seed": "", "train_view": p[3], "fill": "", "protocol": p[3],
                "cohort": "grid", "key": "", "ell": ""}
    if p[0] == "seed":
        return {"panel": "seed", "pde_or_slice": p[1], "method": p[2], "seed": p[4] if len(p) > 4 else "", "train_view": p[3], "fill": "",
                "protocol": p[3], "cohort": "seed", "key": "", "ell": ""}
    q = p[1:] if p[0] == "v2" else list(p)
    x5 = ""
    if q and q[0] == "X5F":
        x5, q = "X5F", q[1:]
    fill = "nearest" if "nearest" in q else "zero"
    q = [x for x in q if x != "nearest"]
    seed = q[-1] if q and q[-1].startswith("s") and q[-1][1:].isdigit() else ""
    proto = "__".join(q[4:-1] if seed else q[4:])
    return {"panel": "new" if x5 else "v2", "pde_or_slice": "__".join(q[:3]), "method": q[3] if len(q) > 3 else "", "seed": seed,
            "train_view": proto, "fill": fill, "protocol": proto, "cohort": ("%s/%s" % (x5, q[0])) if x5 else q[0],
            "key": q[1] if len(q) > 1 else "", "ell": q[2] if len(q) > 2 else ""}


def dense_trained_ref(tid: str, kind: str, dense: str, spec: Mapping[str, Any], refs: Mapping[str, Any]):
    """rex/stageF.py:237-251 (verbatim): (reference task id, its own-view arm) or (None, reason)."""
    p = tid.split("__")
    if kind == "grid":
        sid = "grid__%s__%s__%s" % (p[1], p[2], dense)
        return (sid, spec[sid].get("direct_%s" % dense)) if sid in spec else (None, "specialist file missing")
    if kind == "seed":
        sid = "seed__%s__%s__%s__%s" % (p[1], p[2], dense, p[4])
        return (sid, spec[sid].get("direct_%s" % dense)) if sid in spec else (None, "specialist file missing")
    me = parse_sub_task(tid)
    for rid in sorted(refs):
        o = parse_sub_task(rid)
        if (o["key"], o["ell"], o["method"], o["seed"], o["fill"], o["protocol"]) == (me["key"], me["ell"], me["method"], me["seed"], me["fill"],
                                                                                    dense):
            return rid, refs[rid].get("direct_%s" % dense)
    return None, "no %s-trained model of this method, input fill and seed" % dense


def task_files(sub_root: str | Path | None = None, new_cohort_dirs: Sequence[str | Path] = ()) -> list[tuple[str, Path, str]]:
    """(task id, per-record file, cohort id) in the order of rex/stageF.py:272-288: the rev_sub_v1 files sorted, then each
    new-cohort directory sorted."""
    out: list[tuple[str, Path, str]] = []
    if sub_root is not None:
        per_dir = Path(sub_root) / "per_record"
        if not per_dir.is_dir():
            raise FileNotFoundError("%s missing" % per_dir)
        out += [(p.name[:-7], p, HISTORICAL) for p in sorted(per_dir.glob("*.csv.gz"))]
    for nd in new_cohort_dirs:
        out += [(p.name[:-7], p, X5_COHORT) for p in sorted((Path(nd) / "per_record").glob("*.csv.gz"))]
    return out


def classify_tasks(files: Sequence[tuple[str, str | Path, str]]):
    """rex/stageF.py:272-288 (verbatim): specialists (grid / seed R65 / R80), V2 references (no thinned arm) and thinned models
    (task id, kind, arms, regimes, cohort id). New-cohort files are always models of kind 'new'."""
    spec, refs, models = {}, {}, []
    for tid, p, cohort in files:
        arms, _hor, reg = read_rows(p)
        if cohort == X5_COHORT:
            models.append((tid, "new", arms, reg, X5_COHORT))
        elif tid.startswith(("grid__", "seed__")) and not tid.split("__")[3].startswith("R50"):
            spec[tid] = arms
        elif tid.startswith("v2__") and not any(k.startswith("thin_") for k in arms):
            refs[tid] = arms
        else:
            models.append((tid, "v2" if tid.startswith("v2__") else tid.split("__")[0], arms, reg, HISTORICAL))
    return spec, refs, models


def _nonfinite(arms: Mapping[str, Mapping[str, float]], keys: Iterable[str]) -> dict[str, int]:
    return {k: int(sum(1 for x in arms[k].values() if not math.isfinite(float(x)))) for k in keys if k in arms}


def stagef_cells(models: Sequence[tuple], spec: Mapping[str, Any], refs: Mapping[str, Any], analysis: Mapping[str, Any] | None = None, *,
                 boot: int | None = None, band: float = BAND) -> dict[str, Any]:
    """rex/stageF.py:289-356 (verbatim, without the writers): every (model, dense view) cell of :func:`sub_cell`, the
    sub_cells.csv rows (SUB_HEAD), the tally per cohort | kind | verdict, the flags, the 'full' cells with their unrepaired
    bounds, the seed-level repair fractions (separate from parent intervals), the missing cells with their reasons, and the
    checks against the stored analysis.json (repair fraction and verdict)."""
    from ...revision.contracts import ids_sha256
    analysis = analysis or {}
    rows, cells, rf_dev, verdict_mismatch = [], [], [], []
    populations: dict[str, set] = {}
    for tid, kind, arms, reg, cohort in models:
        lab = parse_sub_task(tid)
        populations.setdefault("%s|%s" % (cohort, kind), set()).add((len(reg), ids_sha256(reg)))
        for dense in (("U1024", "U4096") if kind in ("v2", "new") else ("R65", "R80")):
            ref_id, ref_arm = dense_trained_ref(tid, kind, dense, spec, refs)
            c = sub_cell(arms, reg, kind, dense, ref_arm if isinstance(ref_arm, dict) else None, band=band, boot=boot)
            if c is None:
                continue
            old = ((analysis.get("models") or {}).get(tid) or {}).get("thin_%s" % dense) or {}
            chk_rf = None
            if old.get("repair_fraction") is not None and c["historical_repair_fraction"] is not None:
                chk_rf = float(c["historical_repair_fraction"] - old["repair_fraction"])
                rf_dev.append(abs(chk_rf))
            chk_v = (old.get("verdict") == c["historical_verdict"]) if old else None
            if chk_v is False:
                verdict_mismatch.append("%s|%s" % (tid, dense))
            pd_keys = [k for k in arms if k.startswith("proj_%s__d" % dense)]
            proj = float(np.mean([np.mean(list(arms[k].values())) for k in pd_keys])) if pd_keys else None
            pp = c["paired"]

            def g(k, i=None, pp=pp):
                if k not in pp or "mean_diff" not in pp[k]:
                    return None
                return pp[k]["mean_diff"] if i is None else pp[k]["ci95"][i]
            rows.append([tid, cohort, kind, lab["pde_or_slice"], lab["method"], lab["fill"], lab["seed"], lab["train_view"], dense,
                         c["n_parents"], c["draws"], c["E_train"], c["E_dense"], c["E_thin_single"], c["draw_sd"], c["E_ens8"], proj,
                         ref_id or "", c["E_dense_trained"],
                         g("dense_minus_train"), g("dense_minus_train", 0), g("dense_minus_train", 1),
                         g("thin_minus_train"), g("thin_minus_train", 0), g("thin_minus_train", 1),
                         g("dense_minus_thin"), g("dense_minus_thin", 0), g("dense_minus_thin", 1),
                         g("ens8_minus_thin"), g("ens8_minus_thin", 0), g("ens8_minus_thin", 1),
                         g("thin_minus_dense_trained"), g("thin_minus_dense_trained", 0), g("thin_minus_dense_trained", 1),
                         c["repair_fraction"], *c["repair_fraction_ci95"], c["unrepaired_share"], *c["unrepaired_share_ci95"],
                         c["historical_verdict"], c["reading"], *[c["flags"][k] for k in SUB_FLAGS], chk_rf, chk_v])
            names = arm_names(kind, dense)
            cells.append({"task": tid, "kind": kind, "cohort": cohort, "dense": dense, "verdict": c["historical_verdict"], "flags": c["flags"],
                          "us_hi": c["unrepaired_share_ci95"][1], "rf": c["repair_fraction"], "seed": lab["seed"],
                          "group": "|".join((lab["pde_or_slice"], lab["method"], lab["fill"], dense)),
                          "cohort_key": COHORT_KEY.get(cohort, cohort), "panel": lab["panel"], "dense_trained_ref": ref_id,
                          "nonfinite": _nonfinite(arms, [names["sparse"], names["dense"], names["ens8"]] +
                                                  [k for k in arms if k.startswith(names["thin"] + "__d")])})
    tally_: dict[str, int] = {}
    for c in cells:
        k = "%s|%s|%s" % (c["cohort"], c["kind"], c["verdict"])
        tally_[k] = tally_.get(k, 0) + 1
    flags = {f: sorted("%s|%s" % (c["task"], c["dense"]) for c in cells if c["flags"][f]) for f in SUB_FLAGS}
    full = [c for c in cells if c["verdict"] == "full" and c["us_hi"] is not None]
    seeds: dict[str, list] = {}
    for c in cells:
        if c["kind"] in ("seed", "v2", "new") and c["rf"] is not None:
            seeds.setdefault(c["group"], []).append(c["rf"])
    seed_level = {k: {"seeds": len(v), "rf_min": min(v), "rf_median": statistics.median(v), "rf_max": max(v)} for k, v in seeds.items()}
    present = {(c["task"], c["dense"]) for c in cells}
    missing = [{"cell": "%s|%s" % x, "status": "missing", "reason": MISSING_REASON["old_ns_seed_subgroup"]} for x in SUB_MISSING_NS]
    for cell in NEVER_TRAINED:
        tid, dense = cell.split("|")
        if (tid, dense) not in present:
            missing.append({"cell": cell, "status": "missing (new cohort not run yet)", "reason": MISSING_REASON["never_trained"]})
    return {"cells": len(cells), "head": list(SUB_HEAD), "rows": rows, "cell_records": cells, "tally": tally_,
            "flags": {k: len(v) for k, v in flags.items()}, "flag_cells": flags, "full_cells_with_unrepaired_bound": len(full),
            "full_cells_bound_le_010": sum(1 for c in full if c["us_hi"] <= 0.10),
            "full_cells_max_bound": max((c["us_hi"] for c in full), default=None), "seed_level": seed_level, "missing": missing,
            "checks": {"max_abs_rf_vs_analysis": max(rf_dev) if rf_dev else None, "verdict_mismatches": verdict_mismatch},
            "population": {k: [{"n": n, "ids_sha256": h} for n, h in sorted(v)] for k, v in populations.items()}}


def replay_agreement(blocks_dir: str | Path) -> float | None:
    """rex/stageF.py:346-352: the largest max_rel_diff of the grid direct arms against the 2026-09-25 verification, over the
    stored blocks/<task>.json records."""
    replay = []
    for p in sorted(Path(blocks_dir).glob("*.json")):
        try:
            agr = json.loads(Path(p).read_text(encoding="utf-8")).get("agreement_with_20260925_verification") or {}
        except (OSError, ValueError):
            continue
        replay += [v["max_rel_diff"] for v in agr.values() if isinstance(v, dict) and v.get("max_rel_diff") is not None]
    return max(replay) if replay else None


def frozen_definition() -> dict[str, Any]:
    """The definitions, rules and statistics of rex/stageF.py:85-133 (frozen_sub_def) without the code receipt: freeze them
    with pdeobs.bench.freeze before the SUB step reads a result."""
    return {
        "kind": "frozen_sub", "cohort": X5_COHORT, "historical_cohort": "rev_sub_v1 (REV-SUB, 2026-11-06/07)",
        "panels": {"grid": "49 R50-trained checkpoints of the original grid on R65 / R80 (200 test ids); dense-trained reference = the grid R65 / "
                           "R80 specialist of the same PDE and method on its own view",
                   "seed": "18 three-seed old-data R50 models (Poisson, Darcy, Heat x FNO, DeepONet x 1101-1103); reference = the same-seed "
                           "R65 / R80 specialist",
                   "v2": "15 U256-trained V2 models (NS medium, Poisson rough) on U1024 / U4096 (1,800 test parents); reference = the "
                         "U1024-trained model of the same method, input fill and seed where one exists; no U4096-trained model exists",
                   "new": "new checkpoints thinned by sub-thin (cohort %s), reported separately, never pooled with rev_sub_v1" % X5_COHORT},
        "error_kinds": {"single_draw": "per-record mean of the 8 thinned-draw errors (arms thin_<dense>_to_<train>__d0..d7)",
                        "ensemble": "error of the mean of the 8 thinned predictions (arm ens8_<dense>_to_<train>): 8 passes + 8 input rebuilds",
                        "dense_input": "the checkpoint on the acquired dense view (arm direct_<dense>)",
                        "dense_trained": "a model trained at the dense view, on its own view (a separate checkpoint)",
                        "secondary": "static projection proj_<dense> (acquired dense values written back): a full-field diagnostic, never a "
                                     "thinning result"},
        "statistics": {"bootstrap": "pdeobs.revision.stats.ParentResamples, regime-stratified, B = %d, seed 0, shared by every arm of a model" % BOOT,
                       "paired_differences": ["dense - train", "thin - train", "dense - thin", "ens8 - thin", "ens8 - train",
                                              "thin - dense_trained", "ens8 - dense_trained", "dense - dense_trained"],
                       "repair_fraction": "(E_dense - E_thin) / (E_dense - E_train); interval = percentiles of the ratio of the bootstrap "
                                          "means; only cells with a resolved gap (historical verdict not no_gap)",
                       "unrepaired_share": "(E_thin - E_train) / (E_dense - E_train) = 1 - repair fraction; same interval rule; its upper 95 % "
                                           "bound is reported with every 'full' cell",
                       "seeds": "per-seed cells; min / median / max of the repair fraction over training seeds, separately from parent intervals"},
        "labels": {"historical_verdict": "the frozen rule of reb.sub_aggregate.verdict (full / partial / none / no_gap), recomputed and compared "
                                         "with analysis.json",
                   "reading": {"full": "no remaining gap detected; NOT equivalence; read with the unrepaired-share upper bound",
                               "partial": "thinned input resolved better than the dense input, with a resolved remaining gap to the training density",
                               "none": "no resolved repair",
                               "no_gap": "the dense input was not resolved worse than the training density: nothing to repair"}},
        "flags": {"thinning_hurts": "dense - thin 95 % interval entirely below 0 (the dense input is better than its thinned version)",
                  "thin_worse_than_train_density": "thin - train 95 % interval entirely above 0",
                  "dense_worse_point_not_resolved": "no_gap cell with a positive dense - train point estimate",
                  "specialist_better_than_thin": "thin - dense_trained 95 % interval entirely above 0"},
        "missing": {"old_ns_seed_subgroup": {"cells": ["%s|%s" % x for x in SUB_MISSING_NS], "reason": MISSING_REASON["old_ns_seed_subgroup"],
                                             "specialists": ["seed__navier_stokes__%s__%s__s%d" % (m, v, s) for m in ("fno", "deeponet")
                                                             for v in ("R65", "R80") for s in FORMAL_SEEDS]},
                    "never_trained": {"cells": list(NEVER_TRAINED), "reason": MISSING_REASON["never_trained"]}},
        "rules": ["no equivalence is inferred from a non-significant difference", "thinning-hurts cells are kept and listed",
                  "finite poor values stay; non-finite predictions fail the thinning task (as REV-SUB)",
                  "missing cells are rows with a reason, never imputed"]}


# ---------------------------------------------------------------------------------------------------------------- readers
def _f(x: Any) -> float:
    if x is None or x == "":
        return float("nan")
    return float(x)


def task_labels(tid: str) -> dict[str, Any]:
    """Bench labels of a SUB task id (from :func:`parse_sub_task`): cohort key, PDE, dataset key, seed, permissions."""
    lab = parse_sub_task(tid)
    old = lab["panel"] in ("grid", "seed")
    pde = lab["pde_or_slice"] if old else {"ns": "navier_stokes"}.get(lab["key"], lab["key"])
    return {"task": tid, "panel": lab["panel"], "cohort": "x5" if lab["panel"] == "new" else "rev", "pde": pde, "method": lab["method"],
            "dataset": ("paper:%s" % pde) if old else ("v2:%s_%s_ref128" % (lab["key"], lab["ell"])),
            "seed": int(lab["seed"][1:]) if lab["seed"] else None, "train_view": lab["train_view"], "fill": lab["fill"],
            "policy": (("train:%s" % lab["train_view"]) if lab["train_view"] else "train:?") + ("|fill:nearest" if lab["fill"] == "nearest" else ""),
            "permissions": ("P-STAT",) if pde in PDES_STATIC else ("P-FCST",)}


def read_sub_per_record(path: str | Path, *, cohort: str | None = None, labels: Mapping[str, Any] | None = None,
                        horizons: bool = False) -> PerRecordTable:
    """A stored SUB per-record file (rev_sub_v1/per_record/<task>.csv.gz, cohort rev; rex stageF/sub_thin/x5-20261110/per_record,
    cohort x5) as a PerRecordTable: run_id = task id, view = arm, metric rel_l2_joint (+ rel_l2_h1..h3 with ``horizons``).
    Static-projection arms carry method status privileged_diagnostic (diag:static_projection). Values are kept as stored
    (non-finite -> status failed); a repeated (arm, sample) is refused."""
    p = Path(path)
    tid = p.name[:-7] if p.name.endswith(".csv.gz") else p.stem
    lab = task_labels(tid)
    fixed = {k: v for k, v in dict(labels or {}).items() if k in COLUMNS and k not in ("run_id", "cohort", "view", "sample_id", "metric", "value",
                                                                                        "regime", "status", "part")}
    t = PerRecordTable(source={"path": str(p), "layout": "SUB per_record csv.gz (%s)" % ", ".join(PER_RECORD_HEAD), "task": tid,
                               "panel": lab["panel"]})
    seen = set()
    with gzip.open(p, "rt", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            key = (r["arm"], r["sample_id"])
            if key in seen:
                raise ValueError("%s: repeated (arm, sample) %s" % (p, key))
            seen.add(key)
            diag = r["arm"].startswith("proj_")
            base = dict(run_id=tid, cohort=cohort or lab["cohort"], method=fixed.get("method", lab["method"]),
                        method_status="privileged_diagnostic" if diag else fixed.get("method_status"), policy=fixed.get("policy", lab["policy"]),
                        seed=fixed.get("seed", lab["seed"]), dataset=fixed.get("dataset", lab["dataset"]), part="test", view=r["arm"],
                        sample_id=r["sample_id"], parent_id=fixed.get("parent_id"), regime=r.get("regime"),
                        permissions=fixed.get("permissions", lab["permissions"]))
            t.add(metric="rel_l2_joint", value=_f(r["rel_l2_joint"]), **base)
            if horizons and r.get("h1"):
                for h in (1, 2, 3):
                    t.add(metric="rel_l2_h%d" % h, value=_f(r["h%d" % h]), **base)
    return t


_INT_COLS = ("n_parents", "draws")
_STR_COLS = ("task", "cohort", "panel", "pde_or_slice", "method", "fill", "seed", "train_view", "dense_view", "dense_trained_ref",
             "historical_verdict", "reading")
_BOOL_COLS = tuple(SUB_FLAGS) + ("check_verdict_vs_analysis",)


def read_sub_cells(path: str | Path) -> list[dict[str, Any]]:
    """A stored rex stageF sub_cells.csv (SUB_HEAD) with typed values ('' -> None, 'True' / 'False' -> bool) and the bench
    cohort key (rev for rev_sub_v1 cells, x5 for x5-20261110 cells)."""
    out = []
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            row: dict[str, Any] = {}
            for k in SUB_HEAD:
                v = r.get(k, "")
                if k in _STR_COLS:
                    row[k] = v
                elif k in _INT_COLS:
                    row[k] = int(v) if v != "" else None
                elif k in _BOOL_COLS:
                    row[k] = {"True": True, "False": False}.get(v)
                else:
                    row[k] = float(v) if v != "" else None
            row["cohort_key"] = COHORT_KEY.get(row["cohort"], row["cohort"])
            out.append(row)
    return out


def read_summary_csv(path: str | Path) -> list[dict[str, Any]]:
    """A stored rev_sub_v1/summary.csv (SUMMARY_HEAD; reb.sub_aggregate) with typed values; cohort rev."""
    out = []
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            row = {k: (r.get(k, "") if k in ("task", "dense_view", "verdict") else (float(r[k]) if r.get(k, "") != "" else None))
                   for k in SUMMARY_HEAD}
            row["cohort_key"] = "rev"
            out.append(row)
    return out


# ---------------------------------------------------------------------------------------------------------------- analysis entry
def _json_safe(obj: Any, counter: list) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            counter.append(1)
            return None
        return obj
    if isinstance(obj, (np.floating,)):
        return _json_safe(float(obj), counter)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v, counter) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v, counter) for v in obj]
    return obj


def run(config: Mapping[str, Any]) -> dict[str, Any]:
    """Analysis entry (key ``sub``). config:
      {"rev_sub_root": <follow-up results/rev_sub_v1>, "new_cohort_dirs": [<rex results/stageF/sub_thin/x5-20261110>, ...],
       "per_record": {<task id>: <per-record csv.gz>, ...} (optional, instead of or with a root), "boot": 2000, "band": 1e-4,
       "historical": true (also recompute reb.sub_aggregate per model), "frozen": <frozen rule file> (optional; checked first)}.
    Returns the stage-F cells (rex/stageF.py step_sub without its writers), the historical summary and tally, the coverage
    and the labels. Non-finite outputs are written as null and counted (``nonfinite_outputs``)."""
    from ..rules import require_frozen, sha256_file
    frozen = None
    if config.get("frozen"):
        fr = require_frozen(config["frozen"])
        frozen = {"path": fr.path, "rule_sha256": fr.sha256, "file_sha256": fr.file_sha256, "kind": fr.kind}
    boot = int(config.get("boot", BOOT))
    band = float(config.get("band", BAND))
    root = Path(config["rev_sub_root"]) if config.get("rev_sub_root") else None
    files = task_files(root, [Path(x) for x in (config.get("new_cohort_dirs") or ())])
    for tid, p in sorted((config.get("per_record") or {}).items()):
        files.append((str(tid), Path(p), X5_COHORT if parse_sub_task(str(tid))["panel"] == "new" else HISTORICAL))
    if not files:
        raise ValueError("sub needs rev_sub_root, new_cohort_dirs or per_record files")
    spec, refs, models = classify_tasks(files)
    analysis = {}
    if root is not None and (root / "analysis.json").exists():
        analysis = json.loads((root / "analysis.json").read_text(encoding="utf-8"))
    cells = stagef_cells(models, spec, refs, analysis, boot=boot, band=band)
    cells["checks"]["grid_direct_arms_max_rel_diff_vs_20260925_verification"] = replay_agreement(root / "blocks") if root is not None else None
    report: dict[str, Any] = {"analysis": "sub", "component": "A04", "frozen": frozen, "rules": dict(RULES), **cells}
    if root is not None and bool(config.get("historical", True)):
        hist = aggregate_historical(root, boot=boot)
        report["historical"] = {"head": hist["head"], "rows": hist["rows"], "tally": hist["tally"],
                                "note": "reb.sub_aggregate.run recomputed (rev_sub_v1 summary.csv / tally.json); cohort rev only"}
        report["coverage"] = coverage(root)
    report["inputs"] = {"rev_sub_root": None if root is None else str(root), "per_record_files": len(files),
                        "new_cohort_dirs": [str(x) for x in (config.get("new_cohort_dirs") or ())],
                        "analysis": None if root is None or not (root / "analysis.json").exists() else
                        {"path": str(root / "analysis.json"), "sha256": sha256_file(root / "analysis.json")}}
    report["labels"] = {"cohorts": {"rev": HISTORICAL, "x5": X5_COHORT}, "secondary": "diag:static_projection (privileged_diagnostic)",
                        "permissions": {"static": ["P-STAT"], "temporal": ["P-FCST"]}, "preset": "sub"}
    counter: list = []
    out = _json_safe(report, counter)
    out["nonfinite_outputs"] = len(counter)
    return out


__all__ = ["BAND", "BOOT", "BOUNDARY", "CAMPAIGN_SEED", "CAMPAIGN_VIEWS", "COHORT_KEY", "DENSE", "EPS", "FFT_SEMANTICS", "FORMAL_SEEDS",
           "HISTORICAL", "K", "LABEL_VIEW", "METHODS", "MISSING_REASON", "NEVER_TRAINED", "NS", "PDES_STATIC", "PDES_TEMPORAL", "PER_RECORD_HEAD",
           "PO", "REF_MODELS", "RULES", "SEED", "SOURCES", "SUB_FLAGS", "SUB_HEAD", "SUB_MISSING_NS", "SUMMARY_HEAD", "SubArm", "THIN_MODELS",
           "VIEW_COUNT", "VIEW_LABEL", "X5_COHORT", "aggregate_historical", "agreement", "align_by_id", "all_runs", "analyse", "analyse_arms",
           "arm_names", "boot_ratio", "check_acquired", "classify_tasks", "coverage", "dense_trained_ref", "dropping_semantics",
           "ensemble_prediction", "evaluate_model", "fft_context", "frozen_definition", "grid_layouts", "irfft2_drop", "is_specialist",
           "masks_digest", "panel_views", "paper_view_masks", "parse_run", "parse_sub_task", "per_record_rel_l2", "plan_arms", "read_rows",
           "read_sub_cells", "read_sub_per_record", "read_summary_csv", "recipe_of", "replay_agreement", "replay_statistics", "run",
           "sha256_array", "single_draw_mean", "stagef_cells", "static_projection", "sub_cell", "suite", "summary_rows", "tally", "task_files",
           "task_ids", "task_labels", "task_list", "thin_dataset_label", "thinned_masks", "verdict", "write_per_record"]
