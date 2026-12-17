"""RINO, PDE-OBS task adaptation (component M07; keys ``method:rino_v1``, ``method:rino_v2``, ``diag:rino_projection_floor``).

An own reimplementation of Bahmani, Goswami, Kevrekidis and Shields, "A Resolution Independent Neural Operator" (CMAME 444,
118113, 2025; arXiv:2407.13010 v3). No official code exists (checked 2026-11-06); no third-party code is used or vendored. A
dictionary of SIREN atoms is grown one atom at a time on complete training fields (Algorithm 1); the coefficients of a point
cloud are the regularised least-squares projection alpha = (Psi Psi^T / K + lam I)^-1 Psi u / K (Eq. 15, K-normalised); an MLP
maps input to output coefficients (coefficient-consistency loss, Eq. 7); the field is decoded on the grid or at any point.

Ported verbatim from own campaign code (MIT, attribution: the PDE-OBS follow-up and expansion campaigns): same arithmetic, dtypes
(float32 atoms, maps and coefficients; float64 bases, projections, decoding and scores), seeds and RNG streams, constants, batch
sizes (projection 128, decoding 512, map targets 512), solver calls (torch.linalg.solve) and tie rules. Every function names its
source lines. Local copies hashed at the port (sha256):
  reb/rino.py       768a1afdb6b2400b3639d8439987a46e73658652c48343416ce39f6eb483f1b4  REV-RINO (follow-up repo commit daf89cf)
  reb/common.py     62a8342d388128f12ec38ba30198a6982142923514b94038684fc3ab0b93115e  (follow-up repo commit 3dc1077)
  rex/rino_qual.py  d98d6f9d9033ca6cd567b21b4309280569c4ab44dbf057114eadd9f1d8798a7f  x5-20261110: Stage A, v2 search, x5B
Stored artefacts, per-record readers and the replay of the evaluation loop: :mod:`pdeobs.bench.rino_store`.

Rules
  * Information permissions P-STAT + P-FULLFIELD-TRAIN. Test time: the supplied values and their coordinates only; every
    coefficient goes through :func:`observed_only` (unsupplied cells are NaN; a non-finite coefficient stops the call: the x5B
    leakage barrier, rex/rino_qual.py:1955-1958). Training: complete training fields for the dictionary and the map targets
    (disclosed). Diagnostics (``diag:rino_projection_floor``: full-field projections of validation fields, POD floors, F(gamma))
    are labelled privileged_diagnostic, are never a prediction input and refuse every population other than validation.
  * Choices (v1 recipe, v2 dictionary candidate, v2 rank / ridge) read training and validation data only.
  * Grid. The campaign hard-codes 128 x 128 (grid_coords(), layout_mask(), load_basis(), the masks of train_map). Here the grid
    size ``n`` is a parameter whose default 128 reproduces the campaign exactly. Any other grid (RPB 64^2, the V2 resolution
    views) is supported and labelled ``evaluation_status = "new, not evaluated"``: no campaign RINO number exists there, and
    such a result is never presented as evaluated or as equivalent.
  * Equivalence: receipt R08, class T2 (the stored dictionaries and maps, no regrowth, against the stored per-record files).
    Growing a dictionary or training a map again is class T4: a reproduction, never an equivalence receipt.

Labels (they travel with every output): method_status ``labelled_adaptation``; cohort ``rev`` for rino_v1 (rev_rino_v1, recipe
R1, Poisson / Darcy rough) and ``x5`` for rino_v2 (the x5B runs on the v2 dictionaries); v1 verdict
``adaptation_with_fidelity_gap``; v2 verdict pending; the RINO paper-data check stays open (R1, download not approved; no fetch
code anywhere); publication status "unpublished: PI decision 3 open".
"""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .inputs import BenchContractError
from .methods import Predictor
from .noise import rino_noise_draws
from .suites import RINO_JITTER_VIEWS, RINO_NOISE_LEVELS, RINO_TEST_VIEWS

COMPONENT = "M07"
CONTRACT = "pdeobs.bench.rino/1 (verbatim port of reb/rino.py REV-RINO and rex/rino_qual.py x5-20261110)"
SOURCES = MappingProxyType({
    "reb/rino.py": "768a1afdb6b2400b3639d8439987a46e73658652c48343416ce39f6eb483f1b4",
    "reb/common.py": "62a8342d388128f12ec38ba30198a6982142923514b94038684fc3ab0b93115e",
    "rex/rino_qual.py": "d98d6f9d9033ca6cd567b21b4309280569c4ab44dbf057114eadd9f1d8798a7f",
})

# ---------------------------------------------------------------------------------------------------------------- labels
METHOD_KEYS = MappingProxyType({"v1": "method:rino_v1", "v2": "method:rino_v2"})
DIAG_KEY = "diag:rino_projection_floor"
METHOD_STATUS = "labelled_adaptation"
PERMISSIONS = ("P-STAT", "P-FULLFIELD-TRAIN")
COHORTS = MappingProxyType({"v1": "rev", "v2": "x5"})
DISPLAY_NAME_V2 = "RINO, PDE-OBS task adaptation (v2 dictionary), fidelity limits stated"   # rex/rino_qual.py:1979, 2281; STATE.md E-0016
DISPLAY_NAME_V1 = "REV-RINO R1 (adaptation with a fidelity gap)"                             # rex/static5.py:364
DISPLAY_NAMES = MappingProxyType({"v1": DISPLAY_NAME_V1, "v2": DISPLAY_NAME_V2})
VERDICT_V1 = "adaptation_with_fidelity_gap"     # stageA_rino r7 v1 verdict.json (2026-11-10T11:11:35Z); STATE.md:283-290 (E-0012)
VERDICT_V2 = "pending"                           # r7v2 had not run at the port (STATE.md:628-629: r5v2 waits for the DR x5B maps)
VERDICTS = MappingProxyType({"v1": VERDICT_V1, "v2": VERDICT_V2})
VERDICT_V1_GATES = MappingProxyType({
    "R3_synthetic": "pass (q 16: floor 0.0053 <= 0.02; identity, map and cross checks pass)",
    "R4_floor_vs_pod": "fail (SIREN / uncentered POD validation floor at q 64: PR 1.384, DR 1.861; limit 1.25)",
    "R5_closure": "pass (12 / 12 configurations per slice)",
    "R6_choice": "pass (PR q064_lam1e-03, DR q064_lam1e-05 = R1)",
    "R2": "informational (antiderivative 55.9 x the published value; not like with like: E-0016)",
    "R1": "open (the paper's metric, scaling, settings and data file need a download that was not approved)"})
VERDICT_V2_NOTE = ("r7v2 (the v1 gates unchanged) had not written its verdict when this module was ported; per E-0016 (STATE.md:347-349) "
                   "the x5B runs enter STATIC-5 as '%s' whatever r7v2 says, unless an implementation error, leakage or wrong scoring "
                   "appears" % DISPLAY_NAME_V2)
FIDELITY_NOTE = ("RINO paper-data check open (R1): the paper's metric, scaling and settings and the public antiderivative file need a "
                 "download that was not approved; this API holds no fetch code. The 1D checks R2 / R2b are informational and exercise "
                 "neither the 2D dictionary nor the MLP map")
PUBLICATION_STATUS = "unpublished: PI decision 3 open"
NEW_NOT_EVALUATED = "new, not evaluated"
STORED_STATUS = "stored campaign artefact (replayed; receipt R08, class T2)"
RETRAINED_STATUS = "new training on the campaign grid: a reproduction (class T4), never an equivalence receipt"
INFORMATION_PERMISSIONS = MappingProxyType({             # rex/rino_qual.py:1333-1334
    "test_time": "supplied values and their coordinates only",
    "training": "complete training fields for the dictionary and the map targets (disclosed)",
    "diagnostics": "gamma, POD floors and F(gamma) use complete validation fields; never a prediction input"})
EVALUATED_GRID = 128
RECEIPT = "R08"
T2_TOLERANCE = 1e-6                                    # API design 3.8, class T2: <= 1e-6 absolute per record per metric

# ---------------------------------------------------------------------------------------------------------------- constants
DICT_MAX = 512                                         # reb/rino.py:25
ATOM_STEPS = 1500                                      # reb/rino.py:26
ATOM_LR = 5e-4                                         # reb/rino.py:27
PROJ_EVERY = 25                                        # reb/rino.py:28
BATCH_REAL = 2048                                      # reb/rino.py:29
MAP_EPOCHS = 400                                       # reb/rino.py:30
MAP_BATCH = 64                                         # reb/rino.py:31
MAP_LR = 1e-3                                          # reb/rino.py:32
TEST_VIEWS = RINO_TEST_VIEWS                           # reb/rino.py:33 (bench.suites)
TRAIN_PROTOCOLS = ("U256", "C256", "L256", "MXR3_K256")   # reb/rino.py:34
JITTER_VIEWS = RINO_JITTER_VIEWS                       # reb/rino.py:35 (bench.suites)
NOISE_LEVELS = RINO_NOISE_LEVELS                       # reb/rino.py:36 (bench.suites)
DATASETS_V1 = MappingProxyType({"poisson_rough": ("poisson", "ell0025"), "darcy_rough": ("darcy", "ell0025")})   # reb/rino.py:37; rex/rino_qual.py:67
DATASETS_V2 = MappingProxyType(dict(DATASETS_V1, poisson_medium=("poisson", "ell009"), darcy_medium=("darcy", "ell009")))   # rex/rino_qual.py:68
DATASET_KEYS = MappingProxyType({ds: "v2:%s_%s_ref128" % pe for ds, pe in DATASETS_V2.items()})
SETTING_KEY = MappingProxyType({"poisson_medium": "PM", "poisson_rough": "PR", "darcy_medium": "DM", "darcy_rough": "DR"})   # rex/rino_qual.py:1349
FORMAL_SEEDS = (1101, 1102, 1103)                      # reb/common.py:28; rex/rino_qual.py:69
EPS = 1e-12                                            # reb/common.py:16
GROW_LAM = 1e-5                                        # reb/rino.py:516; rex/rino_qual.py:74 (every dictionary group grown with lam 1e-5)
STORED_DICTIONARIES_V1 = ((1101, 20.0, 128), (1101, 35.0, 512), (1102, 20.0, 64), (1103, 20.0, 64))   # rex/rino_qual.py:75 (seed, omega0, atoms)
STATIC_COUNTS = MappingProxyType({"train": 9000, "validation": 900, "test": 1800})   # reb/rino.py:213; rex/rino_qual.py:307
DEV_VIEWS = ("U256", "C256", "L256")                   # rex/rino_qual.py:72
R4_Q = (16, 32, 48, 64, 96, 128, 256, 512)             # rex/rino_qual.py:203
COEF_BATCH = 128                                       # reb/rino.py:265, 280
DECODE_BATCH = 512                                     # reb/rino.py:378
TARGET_BATCH = 512                                     # reb/rino.py:308


def _quiet(msg: str) -> None:
    return None


# ---------------------------------------------------------------------------------------------------------------- recipes
@dataclass(frozen=True)
class RinoRecipe:
    """One frozen map recipe: rank (atoms), first-layer frequency, atom width / depth and the projection ridge."""

    name: str
    atoms: int
    omega0: float
    hidden: int
    layers: int
    lam: float
    version: str
    source: str
    dictionary: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """A new copy of the campaign's recipe dict (reb/rino.py:24 keys; x5B adds 'dictionary': 'x5v2:<candidate>',
        rex/rino_qual.py:1136, 1252)."""
        d = {"atoms": int(self.atoms), "omega0": float(self.omega0), "hidden": int(self.hidden), "layers": int(self.layers),
             "lam": float(self.lam)}
        if self.dictionary is not None:
            d["dictionary"] = self.dictionary
        return d


RECIPES_V1 = MappingProxyType({                       # reb/rino.py:24
    "R1": RinoRecipe("R1", 64, 20.0, 100, 2, 1e-5, "v1", "reb/rino.py:24"),
    "R2": RinoRecipe("R2", 128, 20.0, 100, 2, 1e-5, "v1", "reb/rino.py:24"),
    "R3": RinoRecipe("R3", 256, 35.0, 100, 2, 1e-4, "v1", "reb/rino.py:24"),
    "R4": RinoRecipe("R4", 512, 35.0, 100, 2, 1e-3, "v1", "reb/rino.py:24"),
})
CHOSEN_V1 = MappingProxyType({"poisson_rough": "R1", "darcy_rough": "R1"})
CHOSEN_V1_SOURCE = ("rev_rino_v1/<dataset>/choice.json (reb/rino.py:569-570, validation only); all 24 final maps hold R1: the r5 ledger "
                    "refuses any other recipe (rex/rino_qual.py:1036-1037) and passed 12 / 12 per slice (r7 v1)")


def growth_recipe(omega0: float) -> dict[str, Any]:
    """The dictionary-group recipe of step_dictionary (reb/rino.py:516): width 100, 2 sine layers, lam 1e-5 for every group."""
    return {"hidden": 100, "layers": 2, "omega0": float(omega0), "lam": GROW_LAM}


@dataclass(frozen=True)
class DictionaryCandidate:
    """One atom configuration of the frozen v2 dictionary search (rex/rino_qual.py:1355-1365); batch 0 = all training fields."""

    name: str
    hidden: int
    layers: int
    omega0: float
    steps: int
    lr: float
    schedule: str
    batch: int
    lr_min_ratio: float
    stored: str | None = None
    source: str = "rex/rino_qual.py:1355-1365"

    def cfg(self) -> dict[str, Any]:
        """A new copy of the d2_grow configuration (the D2_KEYS of rex/rino_qual.py:1369, 1380-1381)."""
        return {"hidden": int(self.hidden), "layers": int(self.layers), "omega0": float(self.omega0), "steps": int(self.steps),
                "lr": float(self.lr), "schedule": self.schedule, "batch": int(self.batch), "lr_min_ratio": float(self.lr_min_ratio)}


D2_CANDIDATES = (                                      # rex/rino_qual.py:1355-1365; tie-break order = this order
    DictionaryCandidate("v1_stored", 100, 2, 20.0, 1500, 5e-4, "constant", 2048, 1.0,
                        stored="rev_rino_v1 dictionary_s1101_w20.pt (stored; PR / DR only)"),
    DictionaryCandidate("c0_v1", 100, 2, 20.0, 1500, 5e-4, "constant", 2048, 1.0),
    DictionaryCandidate("c1_long", 100, 2, 20.0, 6000, 5e-4, "cosine", 2048, 0.01),
    DictionaryCandidate("c2_full", 100, 2, 20.0, 6000, 5e-4, "cosine", 0, 0.01),
    DictionaryCandidate("c3_wide", 256, 2, 20.0, 6000, 5e-4, "cosine", 0, 0.01),
    DictionaryCandidate("c4_deep", 256, 3, 20.0, 6000, 5e-4, "cosine", 0, 0.01),
    DictionaryCandidate("c5_deep_w30", 256, 3, 30.0, 6000, 5e-4, "cosine", 0, 0.01),
    DictionaryCandidate("c6_deep_w10", 256, 3, 10.0, 6000, 5e-4, "cosine", 0, 0.01),
)
D2_CAND = MappingProxyType({c.name: c for c in D2_CANDIDATES})          # rex/rino_qual.py:1366
D2_NAMES = tuple(c.name for c in D2_CANDIDATES)                         # rex/rino_qual.py:1367
D2_GROWN = tuple(n for n in D2_NAMES if n != "v1_stored")               # rex/rino_qual.py:1368
D2_KEYS = ("hidden", "layers", "omega0", "steps", "lr", "schedule", "batch", "lr_min_ratio")   # rex/rino_qual.py:1369
D2_SEED = 1101                                         # rex/rino_qual.py:1350
D2_Q_SEARCH = 64                                       # rex/rino_qual.py:1351 (the R4 rank)
R6_Q = (16, 32, 48, 64, 96, 128)                       # rex/rino_qual.py:204
R6_LAM = (1e-5, 1e-4, 1e-3)                            # rex/rino_qual.py:205
R6_SHORTLIST = 4                                       # rex/rino_qual.py:206
R6_INCUMBENT = (64, 1e-5)                              # rex/rino_qual.py:207
R6_SEED = 1101                                         # rex/rino_qual.py:208
R6_EPOCHS = 400                                        # rex/rino_qual.py:209
D2_Q_MAX = max(R6_Q)                                   # rex/rino_qual.py:1352 (128)
D2_LAM = GROW_LAM                                      # rex/rino_qual.py:1353
D2_PROJ_EVERY = 25                                     # rex/rino_qual.py:1354
X5B_PROTOCOLS = TRAIN_PROTOCOLS                        # rex/rino_qual.py:1370
X5B_RECIPE = "x5v2"                                    # rex/rino_qual.py:1371


@dataclass(frozen=True)
class R6Grid:
    """The bounded validation-only rank / ridge search (rex/rino_qual.py:204-209, 1150-1157)."""

    q: tuple[int, ...] = R6_Q
    lam: tuple[float, ...] = R6_LAM
    shortlist: int = R6_SHORTLIST
    incumbent: tuple[int, float] = R6_INCUMBENT
    seed: int = R6_SEED
    epochs: int = R6_EPOCHS
    stage1: str = "U256 map per cell; s1 = mean validation relative L2 of the U256 map on U256"
    shortlist_rule: str = "the 4 lowest s1 (ties: smaller q, then smaller lam), plus the incumbent R1 cell q64 lam 1e-05 if absent"
    stage2: str = "MXR3 map per shortlisted cell"
    final_score: str = "mean of [U256 map on U256, MXR3 map on U256, C256, L256] (rino.py:566)"
    choice: str = "lowest final score; ties by smaller q, then smaller lam"
    population: str = "the 900 validation parents; no test record"
    source: str = "rex/rino_qual.py:204-209, 1068-1095, 1150-1157"


@dataclass(frozen=True)
class SearchV2:
    """The frozen v2 dictionary search (d2freeze, rex/rino_qual.py:1610-1625) and the choices recorded at the port."""

    candidates: tuple[DictionaryCandidate, ...]
    seed: int
    q_search: int
    q_max: int
    lam: float
    selection: str
    r6: R6Grid
    chosen: Mapping[str, str | None]
    chosen_source: str
    source: str = "rex/rino_qual.py:1349-1372, 1602-1625; stageA.md section 2b"

    def candidates_for(self, dataset: str) -> tuple[str, ...]:
        return tuple(d2_candidates_for(dataset))


SEARCH_V2 = SearchV2(
    candidates=D2_CANDIDATES, seed=D2_SEED, q_search=D2_Q_SEARCH, q_max=D2_Q_MAX, lam=D2_LAM,
    selection=("per dataset: the candidate with the lowest mean VALIDATION projection floor at q 64, lam 1e-5 (full-field projection of the 900 "
               "validation fields; diagnostic data used for this dictionary choice only); ties by tie_order. No test record is read."),
    r6=R6Grid(),
    chosen=MappingProxyType({"poisson_medium": "c6_deep_w10", "poisson_rough": "c6_deep_w10", "darcy_medium": None, "darcy_rough": None}),
    chosen_source=("STATE.md:426-427 (15:2x): d2score PM / PR chose c6_deep_w10 (256 x 3, omega0 10); DM / DR not recorded at the port, and "
                   "the r6 v2 (q, lam) choices are not recorded locally: read choice_d2.json / choice_v2.json (rino_store.read_v2_choice) or "
                   "the recipe stored with each x5B map"))


def v2_recipe(candidate: str, atoms: int, lam: float) -> RinoRecipe:
    """The recipe of an x5B map: r6 choose's dict(base_recipe, atoms=q, lam=lam) with base_recipe = the candidate's omega0 /
    hidden / layers and dictionary 'x5v2:<candidate>' (rex/rino_qual.py:1136, 1251-1252)."""
    c = D2_CAND[candidate]
    return RinoRecipe("x5v2:%s:q%d:lam%g" % (candidate, int(atoms), float(lam)), int(atoms), c.omega0, c.hidden, c.layers, float(lam), "v2",
                      "rex/rino_qual.py:1136, 1251-1252", dictionary="%s:%s" % (X5B_RECIPE, candidate))


# ---------------------------------------------------------------------------------------------------------------- grid and labels
def grid_coords(n: int = 128) -> np.ndarray:
    """Cell centres on the unit square, rows (y, x), matching the raster order of the fields (reb/rino.py:218-222)."""
    x = (np.arange(n) + 0.5) / n
    yy, xx = np.meshgrid(x, x, indexing="ij")
    return np.stack([yy.ravel(), xx.ravel()], 1).astype(np.float32)


def grid_status(n: int) -> dict[str, Any]:
    """Evaluation status of a grid: 128 is the campaign grid; every other grid is new, not evaluated."""
    n = int(n)
    if n == EVALUATED_GRID:
        return {"grid": n, "new_not_evaluated": False, "evaluation_status": "campaign grid (128 x 128)"}
    return {"grid": n, "new_not_evaluated": True, "evaluation_status": NEW_NOT_EVALUATED,
            "note": "no campaign RINO number exists on a %d x %d grid; never present a result there as evaluated or equivalent" % (n, n)}


def labels(version: str = "v2", *, grid: int = EVALUATED_GRID, stored: bool = False, dataset: str | None = None,
           resampled: bool = False) -> dict[str, Any]:
    """The labels of a RINO result. ``stored``: a campaign artefact (cohort rev / x5). A grid other than 128, an RPB dataset or a
    resampled dictionary make the result ``new, not evaluated`` (no cohort)."""
    if version not in METHOD_KEYS:
        raise ValueError("RINO versions are v1 and v2, got %r" % (version,))
    new = grid_status(grid)["new_not_evaluated"] or bool(resampled) or (dataset is not None and str(dataset).startswith("rpb:"))
    status = NEW_NOT_EVALUATED if new else (STORED_STATUS if stored else RETRAINED_STATUS)
    return {"component": COMPONENT, "method": "rino_" + version, "method_key": METHOD_KEYS[version], "method_status": METHOD_STATUS,
            "permissions": PERMISSIONS, "cohort": COHORTS[version] if (stored and not new) else None, "display_name": DISPLAY_NAMES[version],
            "verdict": VERDICTS[version], "verdict_note": VERDICT_V2_NOTE if version == "v2" else dict(VERDICT_V1_GATES),
            "fidelity": FIDELITY_NOTE, "publication": PUBLICATION_STATUS, "grid": int(grid), "evaluation_status": status, "dataset": dataset,
            "information_permissions": dict(INFORMATION_PERMISSIONS)}


def rino_views(pde: str = "poisson", n: int = EVALUATED_GRID) -> dict[str, Any]:
    """The evaluation blocks. On 128: the 30 blocks of reb/rino.py:610-627 (7 clean, 9 jitter, 7 x 2 noise). On another grid: the
    clean views that exist there (bench.suites.feasible_views), the jitter realisations that exist and are not bin-capped
    duplicates (the frozen x5 RPB geometry rule, bench.suites.x5_views), noise on the existing clean views; new, not evaluated."""
    from . import suites as S
    from ..revision import v2masks as VM
    n = int(n)
    if n == EVALUATED_GRID:
        clean, jitter = list(TEST_VIEWS), list(JITTER_VIEWS)
    else:
        clean, _ = S.feasible_views(TEST_VIEWS, pde, n)
        jitter = []
        for r in (1, 2, 3):
            if r > 1 and S.jitter_candidates(pde, n, r) == S.jitter_candidates(pde, n, r - 1):
                continue
            for q in (0, 1, 2):
                v = "GJ%d_K256_r%d" % (r, q)
                try:
                    VM.n3_mask(v, pde, "", 0, n=n)
                except ValueError:
                    continue
                jitter.append(v)
    noise = [(v, lev) for v in clean if v in TEST_VIEWS for lev in NOISE_LEVELS]
    return {"clean": clean, "jitter": jitter, "noise": noise, "blocks": len(clean) + len(jitter) + len(noise), **grid_status(n)}


# ---------------------------------------------------------------------------------------------------------------- atoms and dictionary
def make_atom(dim: int, hidden: int, layers: int, omega0: float, seed: int):
    """One SIREN atom (paper Eq. 17): sine hidden layers, first-layer frequency omega0 and omega 1 elsewhere, zero biases,
    uniform weights +- omega0 sqrt(6 / dim) in the first layer; a linear output and a zero bias (reb/rino.py:45-74). nn.Linear's
    default initialisation draws from the global torch generator before the seeded weights replace it, as in the source."""
    import torch
    import torch.nn as nn

    class Atom(nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(int(seed))
            self.linears = nn.ModuleList()
            d = dim
            for k in range(layers):
                lin = nn.Linear(d, hidden)
                bound = omega0 * math.sqrt(6.0 / d) if k == 0 else math.sqrt(6.0 / d)
                with torch.no_grad():
                    lin.weight.copy_((torch.rand(lin.weight.shape, generator=g) * 2 - 1) * bound)
                    lin.bias.zero_()
                self.linears.append(lin)
                d = hidden
            self.out = nn.Linear(d, 1)
            with torch.no_grad():
                self.out.weight.copy_((torch.rand(self.out.weight.shape, generator=g) * 2 - 1) * math.sqrt(6.0 / d))
                self.out.bias.zero_()

        def forward(self, x):
            h = x
            for lin in self.linears:
                h = torch.sin(lin(h))
            return self.out(h).squeeze(-1)
    return Atom()


def normalised(psi):
    """Atom scaled to unit mean square over the evaluation points (paper L2-normalisation layer; reb/rino.py:77-79)."""
    return psi / psi.pow(2).mean().clamp_min(1e-30).sqrt()


class Dictionary:
    """Atoms evaluated on a grid (rows Q x d). ``basis`` holds the frozen float64 values; the modules are kept so that any other
    point can be queried with the scales of the growth grid (reb/rino.py:82-108)."""

    def __init__(self, coords, device):
        import torch
        self.coords = torch.as_tensor(coords, device=device, dtype=torch.float32)
        self.device = device
        self.atoms = []
        self.scales = []
        self.basis = torch.zeros((0, self.coords.shape[0]), device=device, dtype=torch.float64)

    def add(self, atom):
        import torch
        with torch.no_grad():
            psi = atom(self.coords).double()
            s = psi.pow(2).mean().sqrt().clamp_min(1e-30)
            self.atoms.append(atom.eval())
            self.scales.append(float(s))
            self.basis = torch.cat([self.basis, (psi / s)[None]], 0)

    def evaluate(self, points, q: int | None = None):
        """Reconstruction basis at arbitrary points (resolution independence; reb/rino.py:102-108)."""
        import torch
        pts = torch.as_tensor(points, device=self.device, dtype=torch.float32)
        q = len(self.atoms) if q is None else q
        with torch.no_grad():
            return torch.stack([a(pts).double() / s for a, s in zip(self.atoms[:q], self.scales[:q])])


def project(psi_s, u_s, lam: float):
    """alpha = (Psi Psi^T / K + lam I)^-1 Psi u / K for one point cloud or a batch; psi_s (..., Q, K), u_s (..., K). The
    normalisation by K makes lam dimensionless; the system size is Q; the order of the points does not matter
    (reb/rino.py:111-121)."""
    import torch
    K = psi_s.shape[-1]
    G = psi_s @ psi_s.transpose(-1, -2) / K
    Q = psi_s.shape[-2]
    G = G + lam * torch.eye(Q, device=psi_s.device, dtype=psi_s.dtype)
    b = (psi_s @ u_s.unsqueeze(-1)).squeeze(-1) / K
    if G.dim() == 2 and b.dim() == 2:  # one point set, many realisations
        return torch.linalg.solve(G, b.T).T
    return torch.linalg.solve(G, b)


def grow_dictionary(X, coords, q_max: int, recipe: Mapping[str, Any], seed: int, device: str = "cpu", log: Callable[[str], None] | None = None,
                    ckpt: str | Path | None = None, tol: float = 0.0, steps: int = ATOM_STEPS, batch: int = BATCH_REAL, lr: float = ATOM_LR,
                    weights_only: bool = True) -> dict:
    """Algorithm 1, batch-wise (reb/rino.py:124-180). X: training fields (N, d), float64 tensor on the device; coords (d, dim)
    (grid_coords(n): n-aware). Each atom takes ``steps`` Adam steps on the residual of a random batch of realisations with the
    closed-form coefficient of the atom; every PROJ_EVERY steps the batch is re-drawn and re-projected on the frozen basis. The
    reconstruction log every 8 atoms; stops at q_max or below tol. ckpt resumes exactly (atoms, history, global RNG). The unused
    float32 copy of X made by the source (reb/rino.py:142, never read) is not made."""
    import torch
    log = log or _quiet
    ckpt = None if ckpt is None else Path(ckpt)
    t0 = time.time()
    dic = Dictionary(coords, device)
    hist = []
    start = 0
    if ckpt is not None and ckpt.exists():
        p = torch.load(ckpt, map_location="cpu", weights_only=weights_only)
        for sd in p["atoms"]:
            a = make_atom(coords.shape[1], recipe["hidden"], recipe["layers"], recipe["omega0"], 0).to(device)
            a.load_state_dict(sd)
            dic.add(a)
        hist = p["hist"]
        start = len(p["atoms"])
        torch.set_rng_state(p["rng"])
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 1000003 + start)
    N = X.shape[0]
    for l in range(start, q_max):  # noqa: E741 - the source's name
        atom = make_atom(coords.shape[1], recipe["hidden"], recipe["layers"], recipe["omega0"], int(seed) * 7919 + l).to(device)
        opt = torch.optim.Adam(atom.parameters(), lr=lr)
        residual = None
        for it in range(steps):
            if it % PROJ_EVERY == 0:
                idx = torch.randperm(N, generator=gen)[:batch].to(device)
                u = X[idx]
                if dic.basis.shape[0]:
                    alpha = project(dic.basis, u, recipe["lam"])
                    residual = (u - alpha @ dic.basis).float()
                else:
                    residual = u.float()
            psi = normalised(atom(dic.coords))
            a = residual @ psi / residual.shape[1]
            a = a / (1.0 + recipe["lam"])
            loss = ((residual - a[:, None] * psi) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        dic.add(atom)
        if (l + 1) % 8 == 0 or l + 1 == q_max:  # the loss goes through float32 atoms; the projection and the reported error are float64
            with torch.no_grad():
                err = 0.0
                for s in range(0, N, 1024):
                    u = X[s:s + 1024]
                    alpha = project(dic.basis, u, recipe["lam"])
                    err += float((((u - alpha @ dic.basis) ** 2).sum(1).sqrt() / (u ** 2).sum(1).sqrt().clamp_min(1e-30)).sum())
                err /= N
            hist.append({"atoms": l + 1, "train_recon_rel_l2": err, "seconds": round(time.time() - t0, 1)})
            log("atoms %d train recon %.5f t %.0f" % (l + 1, err, time.time() - t0))
            if ckpt is not None:
                tmp = ckpt.with_name(ckpt.name + ".tmp")
                torch.save({"atoms": [{k: v.cpu() for k, v in a.state_dict().items()} for a in dic.atoms], "hist": hist, "rng": torch.get_rng_state(),
                            "recipe": dict(recipe), "seed": seed}, tmp)
                tmp.replace(ckpt)
            if err < tol:
                break
    return {"dictionary": dic, "hist": hist, "seconds": round(time.time() - t0, 1)}


class CoefficientMap:
    """F^ri: MLP q -> h -> h -> h -> q with Tanh hidden layers (the paper's solid-mechanics example), h = max(100, 2q); the
    coefficients are standardised with training statistics by train_map (reb/rino.py:183-189). Calling the class returns the
    nn.Sequential (state-dict keys 0, 2, 4, 6)."""

    def __new__(cls, q: int, hidden: int | None = None):
        import torch.nn as nn
        h = hidden or max(100, 2 * q)
        return nn.Sequential(nn.Linear(q, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, q))


# ---------------------------------------------------------------------------------------------------------------- layouts (n-aware)
def cells_of(mask: np.ndarray) -> np.ndarray:
    """Flat indices of the True cells in raster order (reb/rino.py:192-193)."""
    return np.flatnonzero(np.asarray(mask, dtype=bool).ravel())


def layout_mask(view: str, pde: str, parent: str, n: int = 128) -> np.ndarray:
    """The record's rep-0 layout of a V2 view: N3 grid layouts are shared by every parent (parent ''), U / C / L / G belong to
    the parent (reb/rino.py:225-229)."""
    from ..revision import v2masks as VM
    if VM.N3_PROTO.match(view):
        return VM.n3_mask(view, pde, "", 0, n=n)[0]
    return VM.protocol_mask(view, pde, parent, rep=0, n=n)


_POOL = None
_N3_CELLS: dict[tuple[str, str, int], np.ndarray] = {}


def start_pool(processes: int | None = None) -> None:
    """Mask workers, forked before any GPU use; numpy only (reb/rino.py:235-240). ``processes`` defaults to the REB_PROCS
    environment variable of the source; 1 keeps everything serial. Masks are identical either way."""
    global _POOL
    n = int(processes if processes is not None else os.environ.get("REB_PROCS", "1"))
    if _POOL is None and n > 1:
        _POOL = mp.get_context("fork").Pool(n)


def stop_pool() -> None:
    global _POOL
    if _POOL is not None:
        _POOL.close()
        _POOL.join()
        _POOL = None


def _cells_fixed(job):
    view, pde, parent, n = job                      # reb/rino.py:243-245 (+ the grid size)
    return cells_of(layout_mask(view, pde, parent, n=n))


def _cells_mix(job):
    from ..revision import v2masks as VM
    proto, pde, parent, j, epoch, n = job           # reb/rino.py:248-251 (+ the grid size)
    return cells_of(VM.mixture_mask(proto, pde, parent, j, epoch, n=n)[0])


def _pmap(fn, jobs):
    jobs = list(jobs)                               # reb/rino.py:254-258
    if _POOL is None or len(jobs) < 64:
        return [fn(x) for x in jobs]
    return _POOL.map(fn, jobs, chunksize=max(1, len(jobs) // (8 * _POOL._processes)))


def layout_cells(view: str, pde: str, parents: Sequence[str], n: int = 128) -> list:
    """Acquired cells of every parent for one view (reb/rino.py:261-262). An N3 grid layout ignores the parent in the source
    (layout_mask passes ''), so it is computed once per (view, pde, n) and copied to every parent: identical arrays."""
    from ..revision import v2masks as VM
    parents = list(parents)
    if VM.N3_PROTO.match(view):
        key = (view, pde, int(n))
        if key not in _N3_CELLS:
            _N3_CELLS[key] = _cells_fixed((view, pde, "", int(n)))
        return [_N3_CELLS[key].copy() for _ in parents]
    return _pmap(_cells_fixed, [(view, pde, p, int(n)) for p in parents])


def mixture_positions(proto: str, pde: str, parents: Sequence[str], regimes: Sequence[str]) -> dict:
    """{parent: j} of the V2 mixture contract for the training records (reb/rino.py:312-315)."""
    from ..revision import v2masks as VM
    regs: dict[str, list] = {}
    for p, r in zip(parents, regimes):
        regs.setdefault(r, []).append(p)
    return VM.mixture_positions(regs, pde, len(VM.MIXTURES[proto]))


def mixture_cells(proto: str, pde: str, parents: Sequence[str], positions: Mapping[str, int], epoch: int, n: int = 128) -> list:
    """One mixture component per record and epoch (reb/rino.py:317-319): epoch 0 the record's rep-0 layout, later epochs re-drawn."""
    return _pmap(_cells_mix, [(proto, pde, p, positions[p], epoch, int(n)) for p in parents])


def training_cells(proto: str, pde: str, parents: Sequence[str], regimes: Sequence[str], n: int = 128) -> list:
    """Acquired cells of the training records for a protocol: the fixed rep-0 layout, or for a mixture the epoch-0 component
    (rex/rino_qual.py:467-477)."""
    from ..revision import v2masks as VM
    if proto not in VM.MIXTURES:
        return layout_cells(proto, pde, parents, n=n)
    pos = mixture_positions(proto, pde, parents, regimes)
    return mixture_cells(proto, pde, parents, pos, 0, n=n)


# ---------------------------------------------------------------------------------------------------------------- coefficients and maps
def coefficients_any(basis, X, cells: list, lam: float, device: str = "cpu", batch: int = COEF_BATCH):
    """coefficients_fixed for lists with mixed point counts: groups by K, keeps the record order (reb/rino.py:265-277)."""
    import torch
    groups = {}
    for n, c in enumerate(cells):
        groups.setdefault(len(c), []).append(n)
    out = None
    for K, rows in groups.items():
        a = coefficients_fixed(basis, X[rows], [cells[r] for r in rows], lam, device, batch)
        if out is None:
            out = torch.zeros((len(cells), a.shape[1]), dtype=a.dtype)
        out[torch.as_tensor(rows)] = a
    return out


def coefficients_fixed(basis, X, masks, lam: float, device: str = "cpu", batch: int = COEF_BATCH, noise=None):
    """Input coefficients (float32) of a fixed layout per record; masks: list of index arrays with equal K inside a batch of 128;
    noise: optional per-record float64 noise added to the supplied values after the float64 upcast (reb/rino.py:280-296)."""
    import torch
    out = []
    for s in range(0, len(X), batch):
        idx = masks[s:s + batch]
        K = len(idx[0])
        if any(len(i) != K for i in idx):
            raise ValueError("unequal point counts inside a batch")
        I = torch.as_tensor(np.stack(idx), device=device)  # noqa: E741 - the source's name
        u = torch.as_tensor(X[s:s + batch], device=device, dtype=torch.float64).gather(1, I)
        if noise is not None:
            u = u + torch.as_tensor(np.stack(noise[s:s + batch]), device=device, dtype=torch.float64)
        psi = basis[:, I]  # Q, B, K
        psi = psi.permute(1, 0, 2)
        out.append(project(psi, u, lam).float().cpu())
    return torch.cat(out, 0)


def train_map(basis, tr: Mapping[str, Any], proto: str, pde: str, recipe: Mapping[str, Any], seed: int, device: str = "cpu",
              log: Callable[[str], None] | None = None, epochs: int = MAP_EPOCHS, val: Mapping[str, Any] | None = None,
              ckpt: str | Path | None = None, save_every: float = 300.0, n: int = 128, weights_only: bool = True) -> dict:
    """Coefficient-consistency training of F^ri for one protocol (reb/rino.py:299-375). Targets: the standardised full-field
    projections gamma of the training fields (float64 solve, float32 targets); inputs: the standardised coefficients of the
    protocol's layouts (U / C / L: fixed rep-0 layouts; a mixture: one component per record and epoch, recomputed every epoch).
    Adam 1e-3, OneCycle (pct 0.05), batch 64, fixed epochs, no early stopping; val only records a learning curve. ckpt continues
    exactly (model, optimiser, schedule, shuffling generator). ``n``: the grid of the layouts (128 reproduces the campaign)."""
    import torch
    from ..revision import v2masks as VM
    log = log or _quiet
    t0 = time.time()
    torch.manual_seed(seed)
    q = basis.shape[0]
    X = tr["X"]
    Xt = torch.as_tensor(X, device=device, dtype=torch.float64)
    gamma = torch.cat([project(basis, Xt[s:s + 512], recipe["lam"]) for s in range(0, len(X), 512)], 0).float()
    gm, gs = gamma.mean(0), gamma.std(0).clamp_min(1e-12)
    mix = proto in VM.MIXTURES
    if mix:
        pos = mixture_positions(proto, pde, tr["parents"], tr["regimes"])

        def epoch_alpha(e):
            cells = mixture_cells(proto, pde, tr["parents"], pos, e, n=n)
            return coefficients_any(basis, X, cells, recipe["lam"], device).to(device)
        alpha_all = epoch_alpha(0)
    else:
        alpha_all = coefficients_any(basis, X, layout_cells(proto, pde, tr["parents"], n=n), recipe["lam"], device).to(device)
    am, asd = alpha_all.mean(0), alpha_all.std(0).clamp_min(1e-12)
    model = CoefficientMap(q).to(device)
    params = sum(p.numel() for p in model.parameters())
    steps = math.ceil(len(X) / MAP_BATCH)
    opt = torch.optim.Adam(model.parameters(), lr=MAP_LR)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=MAP_LR, total_steps=epochs * steps, pct_start=0.05)
    hist, val_curve = [], []
    gen = torch.Generator(device="cpu").manual_seed(seed)
    start, spent = 0, 0.0
    if ckpt is not None and Path(ckpt).exists():
        p = torch.load(ckpt, map_location="cpu", weights_only=weights_only)
        model.load_state_dict(p["model"])
        opt.load_state_dict(p["opt"])
        sched.load_state_dict(p["sched"])
        gen.set_state(p["gen"])
        start, spent, hist, val_curve = int(p["epoch"]), float(p["seconds"]), list(p["hist"]), list(p["val_curve"])
        log("%s continues at epoch %d" % (proto, start))

    def save(done_epochs):
        tmp = Path(ckpt).with_name(Path(ckpt).name + ".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "gen": gen.get_state(), "epoch": done_epochs,
                    "seconds": spent + time.time() - t0, "hist": hist, "val_curve": val_curve}, tmp)
        tmp.replace(ckpt)

    last_save = time.time()
    for epoch in range(start, epochs):
        order = torch.randperm(len(X), generator=gen)
        tot = 0.0
        model.train()
        if mix and epoch > 0:  # one component per record and epoch, positions re-drawn: the input coefficients of this epoch
            alpha_all = epoch_alpha(epoch)
        for s in range(0, len(X), MAP_BATCH):
            idx = order[s:s + MAP_BATCH]
            x = alpha_all[idx.to(device)]
            pred = model((x - am) / asd)
            target = (gamma[idx.to(device)] - gm) / gs
            loss = ((pred - target) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(idx)
        hist.append(tot / len(X))
        if val is not None and (epoch % 20 == 0 or epoch == epochs - 1):
            model.eval()
            with torch.no_grad():
                pr = ((model((val["alpha"].to(device) - am) / asd) * gs + gm).double() @ basis)
                err = float((((pr - val["X"]) ** 2).sum(1).sqrt() / (val["X"] ** 2).sum(1).sqrt().clamp_min(EPS)).mean())
            val_curve.append({"epoch": epoch, "val_rel_l2": err})
            log("%s epoch %d loss %.4g val %.4f t %.0f" % (proto, epoch, hist[-1], err, time.time() - t0))
        if ckpt is not None and (time.time() - last_save > save_every or epoch == epochs - 1):
            save(epoch + 1)
            last_save = time.time()
    return {"model": model, "am": am.cpu(), "asd": asd.cpu(), "gm": gm.cpu(), "gs": gs.cpu(), "history": hist, "val_curve": val_curve,
            "params": params, "seconds": round(spent + time.time() - t0, 1)}


def predict(net: Mapping[str, Any], basis, alpha, device: str = "cpu", batch: int = DECODE_BATCH) -> np.ndarray:
    """Decoded fields (N, d) float64: ((F((alpha - am) / asd) * gs + gm).double() @ basis) in batches of 512 (reb/rino.py:378-386)."""
    import torch
    model = net["model"].eval()
    am, asd, gm, gs = (net[k].to(device) for k in ("am", "asd", "gm", "gs"))
    out = []
    with torch.no_grad():
        for s in range(0, len(alpha), batch):
            out.append(((model((alpha[s:s + batch].to(device) - am) / asd) * gs + gm).double() @ basis).cpu().numpy())
    return np.concatenate(out)


def conditioning(basis, masks, lam: float, every: int = 60) -> dict:
    """Condition number of the projection system on a deterministic subset of parents (reb/rino.py:389-399)."""
    import torch
    v, r = [], []
    for idx in masks[::every]:
        psi = basis[:, torch.as_tensor(idx, device=basis.device)]
        G = psi @ psi.T / psi.shape[1]
        s = torch.linalg.eigvalsh(G + lam * torch.eye(G.shape[0], device=G.device, dtype=G.dtype))
        v.append(float(s[-1] / s[0].clamp_min(1e-300)))
        r.append(int((torch.linalg.eigvalsh(G) > 1e-10 * float(s[-1])).sum()))
    return {"cond_mean": float(np.mean(v)), "cond_max": float(np.max(v)), "numerical_rank_mean": float(np.mean(r)), "parents": len(v)}


noise_draws = rino_noise_draws                         # reb/rino.py:402-404 (ported in bench.noise)


def per_record_rel_l2(pred: np.ndarray, target: np.ndarray):
    """float64 per-record relative L2 ||p - t|| / max(||t||, 1e-12) over all values of the record; rejects a shape mismatch and
    non-finite predictions or targets (a failed prediction is never a poor finite score). Returns (joint, per_horizon or None)
    (reb/common.py:114-134)."""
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


def observed_only(X, cells: list) -> np.ndarray:
    """A float32 copy of X in which every cell that is not supplied is NaN: a computation that touches anything but the supplied
    values turns non-finite (the leakage barrier of the x5B test stage; rex/rino_qual.py:1871-1879)."""
    Xm = np.full(X.shape, np.nan, dtype=np.float32)
    for i, c in enumerate(cells):
        c = np.asarray(c)
        Xm[i, c] = X[i, c]
    return Xm


# ---------------------------------------------------------------------------------------------------------------- choices (validation only)
def develop_score(u256_map_scores: Mapping[str, float], mxr3_map_scores: Mapping[str, float]) -> float:
    """reb/rino.py:566: the mean of the U256 specialist on U256 and the MXR3 map on U256, C256, L256 (validation)."""
    return float(np.mean([u256_map_scores["U256"], *[mxr3_map_scores[v] for v in ("U256", "C256", "L256")]]))


def choose_v1_recipe(scores: Mapping[str, float]) -> str:
    """reb/rino.py:569: the recipe with the lowest development score; ties by recipe name (min over the sorted names)."""
    return min(sorted(scores), key=lambda k: scores[k])


def cell_name(q: int, lam: float) -> str:
    """rex/rino_qual.py:1068-1069."""
    return "q%03d_lam%.0e" % (q, lam)


def r6_shortlist(table: Mapping[str, Mapping[str, Any]], k: int = R6_SHORTLIST, incumbent=R6_INCUMBENT) -> list:
    """The k cells with the lowest stage-1 score (ties by smaller q, then smaller lam; a non-finite score sorts last), plus the
    incumbent R1 cell (rex/rino_qual.py:1072-1080). table: {cell: {"q", "lam", "s1"}}."""
    order = sorted(table, key=lambda c: (table[c]["s1"] if table[c]["s1"] is not None and math.isfinite(table[c]["s1"]) else float("inf"),
                                         table[c]["q"], table[c]["lam"]))
    short = order[:k]
    inc = cell_name(*incumbent)
    if inc in table and inc not in short:
        short.append(inc)
    return short


def r6_final_score(s1_scores: Mapping[str, Any], s2_scores: Mapping[str, Any]) -> float | None:
    """The development rule of reb/rino.py:566 with Python's sum (rex/rino_qual.py:1083-1088); None if a score is missing."""
    vals = [s1_scores.get("U256")] + [s2_scores.get(v) for v in DEV_VIEWS]
    if any(v is None or not math.isfinite(v) for v in vals):
        return None
    return float(sum(vals) / len(vals))


def r6_choose(final: Mapping[str, Any], table: Mapping[str, Mapping[str, Any]]):
    """Lowest final score; ties by smaller q, then smaller lam; a failed cell (None) is skipped (rex/rino_qual.py:1091-1095)."""
    ok = [c for c, s in final.items() if s is not None]
    if not ok:
        return None
    return min(ok, key=lambda c: (final[c], table[c]["q"], table[c]["lam"]))


def d2_candidates_for(ds: str) -> list:
    """v1_stored exists for the two rev_rino_v1 slices only, decided by the dataset name (rex/rino_qual.py:1375-1377)."""
    return [n for n in D2_NAMES if n != "v1_stored" or ds in DATASETS_V1]


def d2_choose(floors: Mapping[str, Any], order=D2_NAMES):
    """Lowest mean validation floor at q 64 (lam 1e-5); ties by the candidate order (rex/rino_qual.py:1602-1607)."""
    ok = [c for c in order if c in floors and floors[c] is not None and math.isfinite(floors[c])]
    if not ok:
        return None
    return min(ok, key=lambda c: (floors[c], order.index(c)))


def selection_rules(dataset: str | None = None) -> dict[str, Any]:
    """The three RINO choices as declarative bench SelectionRule objects (population validation). The functions above are the
    authoritative implementations (they also skip failed candidates, which SelectionRule refuses)."""
    from .rules import SelectionRule
    out = {"rule:rino_v1_develop": SelectionRule(
        key="rule:rino_v1_develop", candidates=tuple(sorted(RECIPES_V1)), tie_break="first", population="validation",
        objective="mean validation relative L2 of [U256 map on U256, MXR3 map on U256, C256, L256], seed 1101, 900 validation parents",
        note="reb/rino.py:535-571 (develop_score, choose_v1_recipe); frozen to choice.json before any test evaluation"),
        "rule:rino_r6": SelectionRule(
        key="rule:rino_r6", candidates=tuple(cell_name(q, lam) for q in R6_Q for lam in R6_LAM), tie_break="first", population="validation",
        objective=R6Grid().final_score, note="rex/rino_qual.py:1107-1260 (r6_shortlist, r6_final_score, r6_choose); candidates in (q, lam) order")}
    if dataset is not None:
        out["rule:rino_v2_dictionary"] = SelectionRule(
            key="rule:rino_v2_dictionary", candidates=tuple(d2_candidates_for(dataset)), tie_break="first", population="validation",
            objective="lowest mean validation projection floor at q 64, lam 1e-5", note="rex/rino_qual.py:1602-1625 (d2_choose)")
    return out


# ---------------------------------------------------------------------------------------------------------------- v2 dictionary growth
def d2_cfg_key(cfg: Mapping[str, Any]) -> dict:
    """rex/rino_qual.py:1380-1381."""
    return {k: cfg[k] for k in D2_KEYS}


def d2_lr(cfg: Mapping[str, Any], it: int) -> float:
    """Constant, or cosine from lr to lr * lr_min_ratio over the atom's steps (rex/rino_qual.py:1384-1389)."""
    if cfg["schedule"] == "constant":
        return float(cfg["lr"])
    lo = float(cfg["lr"]) * float(cfg["lr_min_ratio"])
    return lo + 0.5 * (float(cfg["lr"]) - lo) * (1.0 + math.cos(math.pi * it / max(1, int(cfg["steps"]) - 1)))


def atom_values(atom, coords_t):
    """One atom on the grid, scaled to unit mean square: the arithmetic of Dictionary.add, float64 (rex/rino_qual.py:1392-1397)."""
    import torch
    with torch.no_grad():
        psi = atom(coords_t).double()
        return psi / psi.pow(2).mean().sqrt().clamp_min(1e-30)


def d2_residual(X, basis, lam: float, chunk: int = 1024):
    """float32 residual u - project(Psi, u) Psi of the float64 rows of X on the frozen basis (rex/rino_qual.py:1400-1410)."""
    import torch
    if basis.shape[0] == 0:
        return X.float()
    out = torch.empty(X.shape, dtype=torch.float32, device=X.device)
    for s in range(0, len(X), chunk):
        u = X[s:s + chunk]
        out[s:s + chunk] = (u - project(basis, u, lam) @ basis).float()
    return out


def d2_train_recon(X, basis, lam: float, chunk: int = 1024) -> float:
    """Mean relative L2 of the projection of the training fields, float64 (rex/rino_qual.py:1413-1421)."""
    err = 0.0
    for s in range(0, len(X), chunk):
        u = X[s:s + chunk]
        r = u - project(basis, u, lam) @ basis
        err += float((r.pow(2).sum(1).sqrt() / u.pow(2).sum(1).sqrt().clamp_min(1e-30)).sum())
    return err / len(X)


def d2_atom_loss(res, psi, e0, lam: float):
    """mean((res - a psi)^2) of grow_dictionary written as e0 - mean(2 a b - a^2), b = res psi / d (rex/rino_qual.py:1424-1430)."""
    d = res.shape[1]
    b = res @ psi / d
    a_ = b / (1.0 + lam)
    return e0 - (2.0 * a_ * b - a_ * a_).mean()


def d2_grow(X, coords, q_max: int, cfg, seed: int, device: str = "cpu", log: Callable[[str], None] | None = None, ckpt: str | Path | None = None,
            lam: float = D2_LAM, init: str | Path | None = None, weights_only: bool = True) -> dict:
    """Algorithm 1 with the v2 atom configurations (rex/rino_qual.py:1433-1527): the atom of make_atom(dim, hidden, layers, omega0,
    seed * 7919 + l); Adam with a constant or cosine lr; a 'batch'-field subset re-drawn every 25 steps, or all training fields
    (batch 0: residual computed once per atom); per-atom batch generator seed * 1000003 + l, so a run resumed at any atom boundary
    (ckpt, or init = another run's file) is the same computation. TF32 off on CUDA. Returns {"basis" (q, d) float64, "atoms",
    "hist", "atom_log", "seconds"}. ``cfg``: a dict with D2_KEYS or a DictionaryCandidate."""
    import torch
    log = log or _quiet
    cfg = cfg.cfg() if isinstance(cfg, DictionaryCandidate) else cfg
    if str(device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    X = torch.as_tensor(X, dtype=torch.float64).to(device)
    N, d = X.shape
    ct = torch.as_tensor(coords, dtype=torch.float32, device=device)
    dim = int(ct.shape[1])
    key = d2_cfg_key(cfg)
    atoms, atom_log, hist, spent = [], [], [], 0.0
    src = ckpt if (ckpt is not None and Path(ckpt).exists()) else init
    if src is not None and Path(src).exists():
        p = torch.load(str(src), map_location="cpu", weights_only=weights_only)
        if p.get("cfg") != key or int(p.get("seed")) != int(seed) or float(p.get("lam")) != float(lam) or int(p.get("N", N)) != N:
            raise RuntimeError("%s was grown with another configuration / seed / lambda / training set; refusing to continue it" % src)
        atoms = list(p["atoms"][:q_max])
        atom_log = list(p["atom_log"][:len(atoms)])
        hist = [h for h in p["hist"] if h["atoms"] <= len(atoms)]
        spent = float(p.get("seconds", 0.0))
        log("d2_grow continues at atom %d (%s)" % (len(atoms), src))
    basis = torch.zeros((0, d), dtype=torch.float64, device=device)
    for sd in atoms:
        at = make_atom(dim, cfg["hidden"], cfg["layers"], cfg["omega0"], 0).to(device)
        at.load_state_dict(sd)
        basis = torch.cat([basis, atom_values(at, ct)[None]], 0)
    full = int(cfg["batch"]) <= 0 or int(cfg["batch"]) >= N
    steps = int(cfg["steps"])
    t0 = time.time()
    last = time.time()

    def save():
        if ckpt is None:
            return
        tmp = Path(ckpt).with_name(Path(ckpt).name + ".tmp")
        torch.save({"atoms": atoms, "atom_log": atom_log, "hist": hist, "cfg": key, "seed": int(seed), "lam": float(lam), "N": int(N), "d": int(d),
                    "seconds": spent + time.time() - t0}, tmp)
        tmp.replace(ckpt)
    for l in range(len(atoms), q_max):  # noqa: E741 - the source's name
        t1 = time.time()
        atom = make_atom(dim, cfg["hidden"], cfg["layers"], cfg["omega0"], int(seed) * 7919 + l).to(device)
        opt = torch.optim.Adam(atom.parameters(), lr=d2_lr(cfg, 0))
        gen = torch.Generator(device="cpu").manual_seed(int(seed) * 1000003 + l)
        res = e0 = None
        if full:
            res = d2_residual(X, basis, lam)
            e0 = res.pow(2).sum(1).mean() / d
        tenth = torch.zeros(10, dtype=torch.float64, device=device)
        rel = torch.zeros(10, dtype=torch.float64, device=device)
        cnt = [0] * 10
        for it in range(steps):
            if cfg["schedule"] != "constant":
                for gr in opt.param_groups:
                    gr["lr"] = d2_lr(cfg, it)
            if not full and it % D2_PROJ_EVERY == 0:
                idx = torch.randperm(N, generator=gen)[: int(cfg["batch"])].to(device)
                res = d2_residual(X[idx], basis, lam)
                e0 = res.pow(2).sum(1).mean() / d
            psi = normalised(atom(ct))
            loss = d2_atom_loss(res, psi, e0, lam)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            k = min(9, it * 10 // steps)
            tenth[k] += loss.detach().double()
            rel[k] += (loss.detach() / e0.clamp_min(1e-30)).double()
            cnt[k] += 1
        atom.eval()
        basis = torch.cat([basis, atom_values(atom, ct)[None]], 0)
        atoms.append({kk: v.detach().cpu() for kk, v in atom.state_dict().items()})
        tl = [float(tenth[k]) / max(1, cnt[k]) for k in range(10)]
        rl = [float(rel[k]) / max(1, cnt[k]) for k in range(10)]
        atom_log.append({"atom": l + 1, "loss_by_tenth": tl, "loss_over_residual_energy_by_tenth": rl,
                         "late_rel_drop": (tl[8] - tl[9]) / max(abs(tl[9]), 1e-300), "captured_share_last_tenth": 1.0 - rl[9],
                         "seconds": round(time.time() - t1, 2)})
        if (l + 1) % 8 == 0 or l + 1 == q_max:
            with torch.no_grad():
                err = d2_train_recon(X, basis, lam)
            hist.append({"atoms": l + 1, "train_recon_rel_l2": err, "seconds": round(spent + time.time() - t0, 1)})
            log("d2 atoms %d train recon %.5f late drop %.2e t %.0f" % (l + 1, err, atom_log[-1]["late_rel_drop"], spent + time.time() - t0))
        if time.time() - last > 120 or (l + 1) % 8 == 0 or l + 1 == q_max:
            save()
            last = time.time()
    return {"basis": basis, "atoms": atoms, "hist": hist, "atom_log": atom_log, "seconds": round(spent + time.time() - t0, 1)}


# ---------------------------------------------------------------------------------------------------------------- diagnostics (validation)
def projection_errors(basis, X, lam: float, batch: int = 512) -> np.ndarray:
    """Per-record relative L2 of the full-field projection gamma Psi: the dictionary floor (rex/rino_qual.py:346-356). DIAGNOSTIC."""
    import torch
    out = []
    for s in range(0, len(X), batch):
        Xt = torch.as_tensor(X[s:s + batch], dtype=torch.float64)
        rec = project(basis, Xt, lam) @ basis
        out.append(((rec - Xt).norm(dim=1) / Xt.norm(dim=1).clamp_min(1e-12)).numpy())
    return np.concatenate(out)


def randomized_svd(X, q: int, oversample: int = 64, iters: int = 4, seed: int = 0):
    """Top-q singular values and right singular vectors (d, q) by a randomized range finder with power iterations
    (rex/rino_qual.py:359-370)."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    k = min(q + oversample, n, d)
    Q, _ = np.linalg.qr(X @ rng.standard_normal((d, k)))
    for _ in range(iters):
        Z, _ = np.linalg.qr(X.T @ Q)
        Q, _ = np.linalg.qr(X @ Z)
    _, s, Vt = np.linalg.svd(Q.T @ X, full_matrices=False)
    return s[:q], Vt[:q].T


def subspace_errors(V, X, mu=None, batch: int = 1024) -> np.ndarray:
    """Per-record relative L2 of the orthogonal projection on span(V); with mu, of mu + V V^T (u - mu) (rex/rino_qual.py:373-382)."""
    out = []
    for s in range(0, len(X), batch):
        U = np.asarray(X[s:s + batch], dtype=np.float64)
        Z = U - mu[None] if mu is not None else U
        rec = (Z @ V) @ V.T
        out.append(np.linalg.norm(rec - Z, axis=1) / np.maximum(np.linalg.norm(U, axis=1), 1e-12))
    return np.concatenate(out)


def mean_augmented(mu, U, q: int):
    """Orthonormal basis of span(mu, U_1 .. U_{q-1}) (rex/rino_qual.py:385-390)."""
    B = np.concatenate([mu[:, None] / max(float(np.linalg.norm(mu)), 1e-300), U[:, : q - 1]], 1)
    Q, _ = np.linalg.qr(B)
    return Q


def _require_population(population: str, allowed: tuple[str, ...], what: str) -> str:
    from .data import PopulationError, check_selection_population
    check_selection_population(population)
    if population not in allowed:
        raise PopulationError("%s reads %s only, got %r" % (what, " / ".join(allowed), population))
    return population


def projection_floor(basis, X, lam: float, *, population: str = "validation", batch: int = 512) -> dict[str, Any]:
    """``diag:rino_projection_floor``: the dictionary floor of complete VALIDATION fields (projection_errors). A privileged
    diagnostic: never a prediction input, never ranked; any population other than validation is refused."""
    _require_population(population, ("validation",), DIAG_KEY)
    e = projection_errors(basis, X, lam, batch=batch)
    fin = e[np.isfinite(e)]
    return {"key": DIAG_KEY, "method_status": "privileged_diagnostic", "population": population, "lam": float(lam), "q": int(basis.shape[0]),
            "errors": e, "n": int(len(e)), "n_nonfinite": int(len(e) - len(fin)), "mean": float(fin.mean()) if len(fin) else float("nan"),
            "label": "DIAGNOSTIC (full-field projections of validation fields); never a prediction input"}


def pod_floor(X_train, X_val, *, q_list: Sequence[int] = R4_Q, seed: int = 0, population: str = "validation") -> dict[str, Any]:
    """The uncentered POD reference of r4 / d2score (rex/rino_qual.py:917-939, 1719-1725): randomized SVD of the training split at
    q = max(R4_Q) (seed 0), then the validation floor of the first q vectors. DIAGNOSTIC (``diag:rino_projection_floor``)."""
    _require_population(population, ("validation",), DIAG_KEY)
    s_u, V_u = randomized_svd(np.asarray(X_train, dtype=np.float64), max(R4_Q), seed=seed)
    Xv = np.asarray(X_val, dtype=np.float64)
    errs = {int(q): subspace_errors(V_u[:, :q], Xv) for q in q_list}
    return {"key": DIAG_KEY, "method_status": "privileged_diagnostic", "population": population, "errors": errs,
            "means": {q: float(np.mean(e)) for q, e in errs.items()}, "singular_values_top": s_u[:128],
            "label": "DIAGNOSTIC (uncentered POD of the training split; validation floors)"}


def map_coefficients(net: Mapping[str, Any], alpha, batch: int = 4096):
    """Output coefficients F(alpha) of a standardised coefficient map: predict without the decoding (rex/rino_qual.py:408-417)."""
    import torch
    model = net["model"].eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(alpha), batch):
            a = alpha[s:s + batch].float()
            out.append((model((a - net["am"]) / net["asd"]) * net["gs"] + net["gm"]).double())
    return torch.cat(out)


def ledger_components(basis, X, alpha, gamma, coef, coef_lin=None, coef_oracle=None, gs=None) -> dict:
    """The error components of a RINO prediction per record, float64 (rex/rino_qual.py:420-451): e_proj (floor), e_coef
    (coefficient estimation), e_ident (identity map), e_map, map_loss (with gs), e_final, cross, e_lin, e_oracle (DIAGNOSTIC)."""
    import torch
    X = torch.as_tensor(X, dtype=torch.float64)
    basis = torch.as_tensor(basis, dtype=torch.float64)
    alpha = torch.as_tensor(alpha, dtype=torch.float64)
    gamma = torch.as_tensor(gamma, dtype=torch.float64)
    coef = torch.as_tensor(coef, dtype=torch.float64)
    nu = X.norm(dim=1).clamp_min(1e-12)

    def rel(c, target=None):
        z = c @ basis if target is None else c @ basis - target
        return z.norm(dim=1) / nu
    out = {"e_proj": rel(gamma, X), "e_coef": rel(alpha - gamma), "e_ident": rel(alpha, X), "e_map": rel(coef - gamma), "e_final": rel(coef, X)}
    out["cross"] = (out["e_final"] ** 2 - out["e_map"] ** 2 - out["e_proj"] ** 2) / (out["e_final"] ** 2).clamp_min(1e-300)
    if gs is not None:
        out["map_loss"] = (((coef - gamma) / torch.as_tensor(gs, dtype=torch.float64)) ** 2).mean(1)
    if coef_lin is not None:
        out["e_lin"] = rel(torch.as_tensor(coef_lin, dtype=torch.float64), X)
    if coef_oracle is not None:
        out["e_oracle"] = rel(torch.as_tensor(coef_oracle, dtype=torch.float64), X)
    return {k: v.numpy() for k, v in out.items()}


def linear_map(alpha_tr, gamma_tr):
    """Least-squares affine map [alpha, 1] -> gamma on the training records, float64 (rex/rino_qual.py:454-458)."""
    import torch
    A = torch.cat([torch.as_tensor(alpha_tr, dtype=torch.float64), torch.ones((len(alpha_tr), 1), dtype=torch.float64)], 1)
    return torch.linalg.lstsq(A, torch.as_tensor(gamma_tr, dtype=torch.float64)).solution


def apply_linear(W, alpha):
    """rex/rino_qual.py:461-464."""
    import torch
    a = torch.as_tensor(alpha, dtype=torch.float64)
    return torch.cat([a, torch.ones((len(a), 1), dtype=torch.float64)], 1) @ W


def mean_rel(errors) -> float:
    """rex/rino_qual.py:480-483."""
    e = np.asarray(errors, dtype=np.float64)
    return float(np.nanmean(e)) if np.isfinite(e).any() else float("nan")


def solve_wellposedness(basis, cells: list, lam: float, every: int = 30) -> dict:
    """Well-posedness of the coefficient solve on every `every`-th parent: K vs q, eigenvalues of G, cond(G + lam I), numerical
    rank and lam / lambda_min(G) (rex/rino_qual.py:1797-1820)."""
    import torch
    q = int(basis.shape[0])
    lmin, lmax, cond, rank, ridge, ks = [], [], [], [], [], []
    for idx in cells[::every]:
        psi = basis[:, torch.as_tensor(np.asarray(idx), device=basis.device)]
        K = int(psi.shape[1])
        G = psi @ psi.T / K
        ev = torch.linalg.eigvalsh(G)
        e_min, e_max = float(ev[0].clamp_min(0.0)), float(ev[-1])
        lmin.append(e_min)
        lmax.append(e_max)
        cond.append((e_max + lam) / (e_min + lam))
        rank.append(int((ev > 1e-10 * e_max).sum()))
        ridge.append(lam / max(e_min, 1e-300))
        ks.append(K)

    def f(v):
        return {"median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v))}
    return {"q": q, "K": f(ks), "overdetermined_share": float(np.mean(np.asarray(ks) >= q)), "lambda_min_G": f(lmin), "lambda_max_G": f(lmax),
            "cond_G_plus_lam": f(cond), "numerical_rank": f(rank), "full_rank_share": float(np.mean(np.asarray(rank) == q)),
            "lam_over_lambda_min": f(ridge), "ridge_dominated_share": float(np.mean(np.asarray(ridge) > 1.0)), "parents": len(ks), "lam": lam}


def limiting_term(comp_means: Mapping[str, Any]) -> dict:
    """Which separated quantity limits the end-to-end error of one (map, view) (rex/rino_qual.py:1823-1834)."""
    ef, ep, em, ec = (comp_means.get(k) for k in ("e_final", "e_proj", "e_map", "e_coef"))
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (ef, ep, em, ec)) or ef <= 0:
        return {"limit": None}
    sf, sm = ep ** 2 / ef ** 2, em ** 2 / ef ** 2
    lim = "dictionary floor" if sf >= 0.5 else ("coefficient estimation" if ec >= em else "map")
    return {"share_floor": sf, "share_map": sm, "map_gain": em / max(ec, 1e-300), "limit": lim}


def v1_tid(ds: str, proto: str, seed: int) -> str:
    """rev_rino_v1 configuration id (reb/rino.py:600)."""
    return "%s__RINO__%s__s%d" % (ds, proto, seed)


def x5b_tid(ds: str, proto: str, seed: int) -> str:
    """x5B configuration id (rex/rino_qual.py:1839-1841)."""
    pde, ell = DATASETS_V2[ds]
    return "%s__%s__%s__RINO__%s__s%d" % (X5B_RECIPE, pde, ell, proto, seed)


# ---------------------------------------------------------------------------------------------------------------- fitting (class T4)
def _require_training(population: str) -> None:
    _require_population(population, ("train",), "a RINO dictionary or map fit (P-FULLFIELD-TRAIN: complete training fields)")


def fit_dictionary(X, candidate: str | DictionaryCandidate = "c6_deep_w10", *, n: int = EVALUATED_GRID, q_max: int = D2_Q_SEARCH,
                   seed: int = D2_SEED, device: str = "cpu", population: str = "train", ckpt: str | Path | None = None,
                   init: str | Path | None = None, log: Callable[[str], None] | None = None) -> dict:
    """A v2 dictionary grown with d2_grow on complete training fields X (N, n * n) of the given grid. Refuses every population but
    train. A regrowth is class T4 (a reproduction, never an equivalence receipt); n != 128 is new, not evaluated."""
    _require_training(population)
    cand = D2_CAND[candidate] if isinstance(candidate, str) else candidate
    if cand.stored:
        raise ValueError("v1_stored is the stored rev_rino_v1 dictionary: load it (rino_store.load_dictionary); it is never regrown")
    g = d2_grow(X, grid_coords(n), q_max, cand.cfg(), seed, device, log, ckpt=ckpt, init=init)
    return dict(g, candidate=cand.name, grid=int(n), labels=labels("v2", grid=n), reproduction_class="T4")


def fit_dictionary_v1(X, omega0: float = 20.0, *, q_max: int = 64, n: int = EVALUATED_GRID, seed: int = 1101, device: str = "cpu",
                      population: str = "train", ckpt: str | Path | None = None, log: Callable[[str], None] | None = None) -> dict:
    """A v1 dictionary group (step_dictionary, reb/rino.py:497-520: growth recipe of reb/rino.py:516) grown on float64 training
    fields. Refuses every population but train. Class T4; n != 128 is new, not evaluated."""
    import torch
    _require_training(population)
    Xt = torch.as_tensor(X, device=device, dtype=torch.float64)
    res = grow_dictionary(Xt, grid_coords(n), q_max, growth_recipe(omega0), seed, device, log, ckpt=ckpt)
    return dict(res, grid=int(n), labels=labels("v1", grid=n), reproduction_class="T4")


def fit_map(basis, train: Mapping[str, Any], protocol: str, pde: str, recipe: RinoRecipe | Mapping[str, Any], seed: int, *, n: int | None = None,
            epochs: int = MAP_EPOCHS, device: str = "cpu", population: str = "train", val: Mapping[str, Any] | None = None,
            ckpt: str | Path | None = None, log: Callable[[str], None] | None = None) -> dict:
    """train_map on the training split (``train``: {"X" (N, n * n) float32, "parents", "regimes"}); refuses every other
    population. ``n`` defaults to the grid of the basis. Class T4; n != 128 is new, not evaluated."""
    _require_training(population)
    rec = recipe.to_dict() if isinstance(recipe, RinoRecipe) else dict(recipe)
    n = _grid_of(basis) if n is None else int(n)
    out = train_map(basis, train, protocol, pde, rec, seed, device, log, epochs, val=val, ckpt=ckpt, n=n)
    return dict(out, recipe=rec, protocol=protocol, grid=n, reproduction_class="T4")


def _grid_of(basis) -> int:
    d = int(basis.shape[1])
    n = int(round(math.sqrt(d)))
    if n * n != d:
        raise BenchContractError("the basis has %d columns, not an n x n grid" % d)
    return n


# ---------------------------------------------------------------------------------------------------------------- model and predictor
@dataclass
class RinoModel:
    """One RINO configuration ready for target-free prediction: the dictionary basis on its grid (float64 (q, n * n)), the
    coefficient map with its standardisation (net: model, am, asd, gm, gs), the recipe, and the labels of every output.
    Built by rino_store.stored_v1 / stored_x5b (stored campaign artefacts) or by :func:`model_from_fit` (a new training)."""

    basis: Any
    net: Mapping[str, Any]
    recipe: Mapping[str, Any]
    version: str = "v2"
    pde: str = ""
    dataset: str | None = None
    protocol: str | None = None
    seed: int | None = None
    run_id: str | None = None
    dictionary: Any = None
    stored: bool = False
    provenance: dict = field(default_factory=dict)

    @property
    def q(self) -> int:
        return int(self.basis.shape[0])

    @property
    def lam(self) -> float:
        return float(self.recipe["lam"])

    @property
    def grid(self) -> int:
        return _grid_of(self.basis)

    @property
    def dataset_key(self) -> str | None:
        if self.dataset is None:
            return None
        return DATASET_KEYS.get(self.dataset, self.dataset)

    def labels(self) -> dict[str, Any]:
        return labels(self.version, grid=self.grid, stored=self.stored, dataset=self.dataset_key, resampled=bool(self.provenance.get("resampled")))

    def coefficients(self, X, cells: Sequence[Any], *, noise=None, batch: int = COEF_BATCH):
        """Input coefficients from the supplied values only: observed_only (rex/rino_qual.py:1955), then coefficients_any (clean,
        reb/rino.py:614) or coefficients_fixed with the float64 noise draws (reb/rino.py:622-623); a non-finite coefficient is the
        leakage barrier (rex/rino_qual.py:1957-1958)."""
        import torch
        cells = list(cells)
        Xm = observed_only(np.asarray(X), cells)
        if noise is None:
            alpha = coefficients_any(self.basis, Xm, cells, self.lam, "cpu", batch=batch)
        else:
            alpha = coefficients_fixed(self.basis, Xm, cells, self.lam, "cpu", batch=batch, noise=noise)
        if not torch.isfinite(alpha).all():
            raise BenchContractError("%s: the coefficients touched an unsupplied cell (leakage barrier)" % (self.run_id or "RINO"))
        return alpha

    def decode(self, alpha, batch: int = DECODE_BATCH) -> np.ndarray:
        """Decoded fields (N, n * n) float64 (predict, reb/rino.py:378-386)."""
        return predict(self.net, self.basis, alpha, "cpu", batch=batch)

    def predict_cells(self, X, cells: Sequence[Any], *, noise=None) -> np.ndarray:
        """Target-free prediction (N, n * n) float64 from the values of X at ``cells`` (one flat index array per record)."""
        return self.decode(self.coefficients(X, cells, noise=noise))

    def predict_view(self, X, parents: Sequence[str], view: str, *, ids: Sequence[str] | None = None, noise_level: float | None = None,
                     s_train: float | None = None, pde: str | None = None) -> np.ndarray:
        """The prediction of one evaluation block: the parents' rep-0 layouts of ``view`` on the model grid, and for a noise block
        the shared P7 draws sd = level x s_train by (pde, record, view, level) (reb/rino.py:402-404, 619-623)."""
        pde = pde or self.pde
        cells = layout_cells(view, pde, list(parents), n=self.grid)
        nz = None
        if noise_level is not None:
            if ids is None or s_train is None:
                raise ValueError("a noise block needs the record ids and the frozen s_train of the slice")
            nz = rino_noise_draws(pde, [str(i) for i in ids], view, float(noise_level), float(s_train), [len(c) for c in cells])
        return self.predict_cells(X, cells, noise=nz)

    def on_grid(self, n: int) -> "RinoModel":
        """The same continuous atoms sampled on an n x n grid with the scales of the growth grid (Dictionary.evaluate,
        reb/rino.py:102-108: resolution independence); labelled new, not evaluated."""
        n = int(n)
        if n == self.grid:
            return self
        if self.dictionary is None:
            raise BenchContractError("this model holds no atom modules; it cannot be sampled on another grid")
        b = self.dictionary.evaluate(grid_coords(n), q=self.q)
        return replace(self, basis=b, provenance=dict(self.provenance, resampled={"from_grid": self.grid, "to_grid": n,
                                                                                  "rule": "Dictionary.evaluate (reb/rino.py:102-108)"}))

    def predictor(self, *, grid: int | None = None, name: str | None = None) -> Predictor:
        return predictor(self, grid=grid, name=name)

    def describe(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "version": self.version, "dataset": self.dataset_key, "protocol": self.protocol, "seed": self.seed,
                "q": self.q, "lam": self.lam, "grid": self.grid, "recipe": dict(self.recipe), "labels": self.labels(), "provenance": self.provenance}


def model_from_fit(dictionary, fit: Mapping[str, Any], *, version: str = "v2", pde: str = "", dataset: str | None = None,
                   protocol: str | None = None, seed: int | None = None, run_id: str | None = None) -> RinoModel:
    """A RinoModel from a new training: ``dictionary`` a Dictionary (fit_dictionary_v1, rino_store.load_dictionary) or a basis
    tensor; ``fit`` the result of fit_map. Not a stored artefact: labelled class T4 (or new, not evaluated off the 128 grid)."""
    basis = dictionary.basis if hasattr(dictionary, "basis") else dictionary
    atoms = dictionary if hasattr(dictionary, "evaluate") else None
    q = int(fit["recipe"]["atoms"]) if "atoms" in fit["recipe"] else int(basis.shape[0])
    return RinoModel(basis=basis[:q], net={k: fit[k] for k in ("model", "am", "asd", "gm", "gs")}, recipe=dict(fit["recipe"]), version=version,
                     pde=pde, dataset=dataset, protocol=protocol, seed=seed, run_id=run_id, dictionary=atoms, stored=False,
                     provenance={"training": "fit_map (class T4)", "params": fit.get("params"), "seconds": fit.get("seconds")})


def predictor(model: RinoModel, *, grid: int | None = None, name: str | None = None) -> Predictor:
    """A bench Predictor (``bench.predict(p, FieldInputs)``): the coefficients of each record come from its available cells only
    (zero-filled values, hidden cells set to NaN before the solve), decoded on the model grid. ``grid``: sample the atoms on
    another grid first (on_grid; labelled new, not evaluated); inputs on any other grid are refused. bench.predict stores float32
    values (Prediction contract), the campaign scored the float64 decoding: per record the difference is float32 rounding (T2)."""
    m = model if grid is None else model.on_grid(int(grid))
    lab = m.labels()

    def fn(values, available, context):
        v = np.asarray(values)
        a = np.asarray(available, dtype=bool)
        if v.ndim != 4 or v.shape[-1] != 1 or a.shape != v.shape[:3]:
            raise BenchContractError("RINO reconstructs one static scalar field: inputs (N, H, W, 1), got %s" % (v.shape,))
        n_rec, h, w = a.shape
        if h != w or h != m.grid:
            raise BenchContractError("inputs on a %d x %d grid, model on %d x %d: build the predictor with grid=%d (the same atoms sampled on "
                                     "that grid; labelled %r)" % (h, w, m.grid, m.grid, h, NEW_NOT_EVALUATED))
        X = np.where(a, v[..., 0], np.nan).reshape(n_rec, h * w).astype(np.float32)
        cells = [np.flatnonzero(a[i].ravel()) for i in range(n_rec)]
        return m.predict_cells(X, cells).reshape(n_rec, h, w, 1)

    card = dict(lab, run_id=m.run_id, recipe=dict(m.recipe), q=m.q, lam=m.lam,
                noise_arithmetic=("bench.inputs adds the float32-cast P7 draw to the float32 values; rev_rino_v1 / x5B added the float64 draw "
                                  "after the float64 upcast (RinoModel.predict_view / rino_store.replay_config); the two differ at float32 rounding"),
                precision="decoded in float64 (reb/rino.py:385); bench.predict stores float32", receipt="R08 (class T2) for stored configurations")
    return Predictor(name or lab["method"], fn, fill="zero", method_status=METHOD_STATUS, permissions=PERMISSIONS, cohort=lab["cohort"], card=card)


def describe() -> dict[str, Any]:
    return {"component": COMPONENT, "contract": CONTRACT, "sources": dict(SOURCES), "method_keys": dict(METHOD_KEYS), "diagnostic": DIAG_KEY,
            "method_status": METHOD_STATUS, "permissions": list(PERMISSIONS), "cohorts": dict(COHORTS), "display_names": dict(DISPLAY_NAMES),
            "verdicts": dict(VERDICTS), "verdict_v1_gates": dict(VERDICT_V1_GATES), "verdict_v2_note": VERDICT_V2_NOTE, "fidelity": FIDELITY_NOTE,
            "publication": PUBLICATION_STATUS, "recipes_v1": {k: r.to_dict() for k, r in RECIPES_V1.items()}, "chosen_v1": dict(CHOSEN_V1),
            "search_v2": {"candidates": {c.name: c.cfg() for c in D2_CANDIDATES}, "chosen": dict(SEARCH_V2.chosen),
                          "chosen_source": SEARCH_V2.chosen_source, "selection": SEARCH_V2.selection},
            "grid": {"evaluated": EVALUATED_GRID, "other": NEW_NOT_EVALUATED}, "receipt": RECEIPT, "t2_tolerance": T2_TOLERANCE}


__all__ = ["ATOM_LR", "ATOM_STEPS", "BATCH_REAL", "CHOSEN_V1", "COEF_BATCH", "COHORTS", "COMPONENT", "CONTRACT", "CoefficientMap", "D2_CAND",
           "D2_CANDIDATES", "D2_GROWN", "D2_KEYS", "D2_LAM", "D2_NAMES", "D2_PROJ_EVERY", "D2_Q_MAX", "D2_Q_SEARCH", "D2_SEED", "DATASETS_V1",
           "DATASETS_V2", "DATASET_KEYS", "DECODE_BATCH", "DEV_VIEWS", "DIAG_KEY", "DICT_MAX", "DISPLAY_NAMES", "DISPLAY_NAME_V1",
           "DISPLAY_NAME_V2", "Dictionary", "DictionaryCandidate", "EPS", "EVALUATED_GRID", "FIDELITY_NOTE", "FORMAL_SEEDS", "GROW_LAM",
           "INFORMATION_PERMISSIONS", "JITTER_VIEWS", "MAP_BATCH", "MAP_EPOCHS", "MAP_LR", "METHOD_KEYS", "METHOD_STATUS", "NEW_NOT_EVALUATED",
           "NOISE_LEVELS", "PERMISSIONS", "PROJ_EVERY", "PUBLICATION_STATUS", "R4_Q", "R6Grid", "R6_EPOCHS", "R6_INCUMBENT", "R6_LAM", "R6_Q",
           "R6_SEED", "R6_SHORTLIST", "RECEIPT", "RECIPES_V1", "RETRAINED_STATUS", "RinoModel", "RinoRecipe", "SEARCH_V2", "SETTING_KEY", "SOURCES",
           "STATIC_COUNTS", "STORED_DICTIONARIES_V1", "STORED_STATUS", "SearchV2", "T2_TOLERANCE", "TARGET_BATCH", "TEST_VIEWS", "TRAIN_PROTOCOLS",
           "VERDICTS", "VERDICT_V1", "VERDICT_V1_GATES", "VERDICT_V2", "VERDICT_V2_NOTE", "X5B_PROTOCOLS", "X5B_RECIPE", "apply_linear",
           "atom_values", "cell_name", "cells_of", "choose_v1_recipe", "coefficients_any", "coefficients_fixed", "conditioning", "d2_atom_loss",
           "d2_candidates_for", "d2_cfg_key", "d2_choose", "d2_grow", "d2_lr", "d2_residual", "d2_train_recon", "describe", "develop_score",
           "fit_dictionary", "fit_dictionary_v1", "fit_map", "grid_coords", "grid_status", "grow_dictionary", "growth_recipe", "labels",
           "layout_cells", "layout_mask", "ledger_components", "limiting_term", "linear_map", "make_atom", "map_coefficients", "mean_augmented",
           "mean_rel", "mixture_cells", "mixture_positions", "model_from_fit", "noise_draws", "normalised", "observed_only", "per_record_rel_l2",
           "pod_floor", "predict", "predictor", "project", "projection_errors", "projection_floor", "r6_choose", "r6_final_score", "r6_shortlist",
           "randomized_svd", "rino_views", "selection_rules", "solve_wellposedness", "start_pool", "stop_pool", "subspace_errors", "train_map",
           "training_cells", "v1_tid", "v2_recipe", "x5b_tid"]
