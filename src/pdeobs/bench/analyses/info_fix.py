"""INFO-fix (component A02, part 2 of 2): the corrected information analyses I1-I10 of the expansion campaign (cohort x5-20261110),
a verbatim port of the pure functions of rex/info_fix.py over the INFO-EXT port (:mod:`pdeobs.bench.analyses.info_ext`) and
:mod:`pdeobs.revision.information` (== reb.information, the module rex imports, but for the seed helper of the same construction).

Source: rex/info_fix.py (2,145 lines; sha256 in :data:`SOURCES`; ``rex:<line>`` below). The rex step drivers (argparse, staged
folders, receipts, LaTeX) are not ported; their numerics are, as functions on rows and arrays, with readers of the stored inputs.

Fixes (rex:6-17): F1 the exact 128 x 128 classical task (no resolution task wins a join); F2 formal seeds 1101-1103 only; F3 rank
correlations over all 7 layouts with n and the exact permutation p; F4 omitted methods restored (P4 FNO, CNO, Senseiver, RINO,
interpolation); F5-F7 the Senseiver run token; F8 counting over all complete matrices (partial ones apart); F9 both noise
normalisations named; F10 target domains (<method>@eligible = the region of the risk; neural / RINO all-cell, flagged); F11 clean
inputs paired with the noiseless risk; F12 validation targets.

Steps:
  I1   corrected REV-INFO join                         :func:`i1_join` (REV-INFO proxy records + public October CSVs + RINO)
  I2   INFO-TRAIN with run tokens, corrected counting  :func:`i2_matrices`, :func:`count_matrices`
  I3   RINO comparators with Senseiver restored        :func:`i3_dataset`
  I4   noise / units / target-domain ledger            :func:`noise_ledger_row`, :func:`geometry_physical_rows`, :func:`ring_max_abs`
  I5   test panels with the restored methods           :func:`i5_slice`
  I6 / I7 validation replays                           NOT ported (October checkpoints / reb.rino maps: campaign bridge only);
                                                       :func:`i6_runs` / :func:`i7_configs` list them
  I8   validation-frozen calibration                   :func:`i8_freeze` (validation panels only; frozen with bench.rules.freeze
                                                       before the score phase) -> :func:`i8_score` / :func:`i8_score_file`
  I10  RPB OOD as prior misspecification               :func:`rpb_prior`, :func:`rpb_rows`, :func:`i10_freeze`, :func:`i10_score`

Rules and labels. Selection reads validation only: the fits and calibration constants refuse a panel of an evaluation population
(test, ood); the score phase needs the frozen file and records its sha256. Means over training seeds use the formal seeds only:
learned_means drops other seeds and reports them; the REV-RINO reader refuses them. The Senseiver run-id token 'senseiver' is the
bench alias method:senseiver -> method:senseiver_v2 (:func:`method_of_token` resolves it through the method registry, which warns
with :class:`pdeobs.bench.keys.AliasNotice`; :func:`run_token` announces the reverse spelling). Non-finite values are kept and
counted (Panel.nonfinite, failures per method). The audit values (AUDIT_*) are checks only, never inputs. :data:`LABELS` travel
with every result (cohort x5, study X5-INFO, fix ids, target domains).
"""
from __future__ import annotations

import csv
import glob
import gzip
import hashlib
import json
import math
from collections import defaultdict
from itertools import permutations
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import info_ext as IE
from ..catalog import Unavailable
from .info_ext import FORMAL_SEEDS, HEADER_A, HEADER_B, Panel, _F, _selection_panel

SOURCES = {"rex/info_fix.py": "69a7562b939f5daef5b68e9b1b65e0667c0a006077e8cacc1cd07422f614a40e",
           "rex/paths.py": "ed61b3c415f2a4b40d2a2da287bd9217686ad392fd7b1e5f6167f117f43e074f", **IE.SOURCES}

STUDY = "info_fix"                                                                                     # rex:54
COHORT = "x5-20261110"                                                                                 # rex:55 (rex/paths.py:35)
SLICES = IE.SLICES                                                                                     # rex:56
LAYOUTS = IE.LAYOUTS                                                                                   # rex:57
FAMILY_IDX = IE.FAMILY_IDX                                                                             # rex:58
K_SETS = IE.K_SETS                                                                                     # rex:59
PROTOCOLS = IE.PROTOCOLS                                                                               # rex:60
DESTINATIONS = IE.DESTINATIONS                                                                         # rex:61
SOURCE_PROTOCOLS = ("U256", "C256", "L256", "G256", "MXR3_K256")                                       # rex:62 (named SOURCES there)
MODELS = IE.MODELS                                                                                     # rex:64
GRID, RANK, NOISE_REL, EPS = IE.GRID, IE.RANK, IE.NOISE_REL, IE.EPS                                    # rex:65-68
BOOT, BOOT_SEED = 2000, 0                                                                              # rex:69
RUN_TOKEN = {"senseiver_v2": "senseiver"}                                                              # rex:70
METHOD_OF_TOKEN = {v: k for k, v in RUN_TOKEN.items()}                                                 # rex:71
FAMILIES = (("V4C", "fno", "FNO (V4-C)"), ("P4", "fno", "FNO (P4 frozen recipe)"), ("P4", "voronoi_cnn", "Voronoi-CNN (P4)"),
            ("V4C", "cno_classic", "CNO (V4-C)"), ("V4C", "senseiver_v2", "Senseiver (V4-C)"))          # rex:72-73
MAIN_PAIR = (("V4C", "fno"), ("P4", "voronoi_cnn"))                                                    # rex:74
RINO_DATASETS = {"poisson_rough": ("poisson", "ell0025"), "darcy_rough": ("darcy", "ell0025")}         # rex:75
RINO_PROTOCOLS = PROTOCOLS                                                                             # rex:76
I3_FAMILIES = (("V4C", "fno", False), ("P4", "voronoi_cnn", False), ("V4C", "cno_classic", False), ("V4C", "senseiver_v2", True),
               ("P4", "fno", True))                                                                    # rex:77
LINEAR = ("cov_oct", "cov_pinv", "cov_fixed_noise")                                                    # rex:78
OCT_V2EVAL7 = ("part-A/update_20261021/per_record/v2eval7.csv.gz", "part-B/update_20261021/per_record/v2eval7.csv.gz")   # rex:83
OCT_RPBOOD = ("part-A/update_20261021/per_record/rpbood.csv.gz",)                                      # rex:84
RPB_VIEW_ID = "v2_poisson_rpb_ref128__grid64"                                                          # rex:95
RPB_DS = "v2_poisson_rpb_ref128"                                                                       # rex:96
RPB_VIEWS = ("U256", "C256", "G256", "U1024", "C1024")                                                 # rex:97
RPB_FAMILY_IDX = {"U": [0, 3], "C": [1, 4], "G": [2]}                                                  # rex:98
RPB_K_SETS = (("K256", [0, 1, 2]), ("K1024", [3, 4]))                                                  # rex:99
RPB_COUNTS = {"train": 1024, "validation": 128, "test": 256, "ood": 256}                               # rex:100
RPB_SPLITS = (("train", "PoissonData_64x64_IN.h5", 0, 1024), ("validation", "PoissonData_64x64_IN.h5", 1024, 128),
              ("test", "PoissonData_64x64_IN.h5", 1152, 256), ("ood", "PoissonData_64x64_OUT.h5", 0, 256))   # rex:101-102
RPB_N = 64                                                                                             # rex:103
RPB_PROTOCOLS = ("U256", "C256", "MXR2_K256")                                                          # rex:106
RPB_FAMILIES = (("RPB", "fno", "FNO (RPB)"), ("RPBn", "voronoi_cnn", "Voronoi-CNN + training normaliser (RPBn)"))   # rex:107
# audit expectations (rex:108-120): checks only, never inputs
AUDIT_PR = {("U256", "cov"): 0.05954355466582462, ("U256", "gappy"): 0.2053819589467602, ("C256", "cov"): 0.3846543153431906,
            ("C256", "gappy"): 0.6534115149405268, ("L256", "cov"): 0.4362416755315618, ("L256", "gappy"): 0.7341091915540927,
            ("G256", "cov"): 0.02888056410161799, ("G256", "gappy"): 0.18999268256358384, ("U1024", "cov"): 0.003600714893716392,
            ("U1024", "gappy"): 0.19296795350042031, ("C1024", "cov"): 0.31077949627018975, ("C1024", "gappy"): 0.5912164325215201,
            ("L1024", "cov"): 0.08770305572227217, ("L1024", "gappy"): 0.23347285697448134}
AUDIT_RHO = {"V4C fno": {"Poisson medium": 0.3571, "Poisson rough": 0.5714, "Darcy medium": 0.1786, "Darcy rough": 0.0714},
             "P4 voronoi_cnn": {"Poisson medium": 0.9286, "Poisson rough": 0.9286, "Darcy medium": 0.9286, "Darcy rough": 0.8571}}
AUDIT_COUNTS = {"all_complete_matrices": {"matrices": 10, "mxr3_lowest_resolved": 8, "seed_pairs_mxr3_lower": 78, "seed_pairs": 90, "skew_mxr3_best": 27,
                                          "skew_cases": 30, "specialist_beats_mxr3_own_view": 19, "specialist_cases": 30},
                "subset_V4C_FNO_and_P4_Voronoi": {"matrices": 8, "mxr3_lowest_resolved": 8, "seed_pairs_mxr3_lower": 72, "seed_pairs": 72, "skew_mxr3_best": 24,
                                                  "skew_cases": 24, "specialist_beats_mxr3_own_view": 17, "specialist_cases": 24}}
AUDIT_NOISE_RATIO = {"Poisson medium": 1.000, "Poisson rough": 1.000, "Darcy medium": 3.25, "Darcy rough": 7.237}
FIXES = {"I1": ["F1", "F2", "F3", "F4", "F11"], "I2": ["F5", "F8"], "I3": ["F6"], "I4": ["F9", "F10"], "I5": ["F4", "F5", "F10"],
         "I6": ["F7", "F10", "F12"], "I7": ["F10", "F12"], "I8": ["F10", "F11", "F12"], "I10": ["F9", "F10"]}             # rex:121-122
FIX_TEXT = {"F1": "exact 128 x 128 classical task", "F2": "formal seeds 1101-1103 only", "F3": "rank correlations over all 7 layouts with n and exact p",
            "F4": "omitted methods restored (P4 FNO, CNO, Senseiver, RINO, interpolation)", "F5": "run-token map senseiver_v2 -> senseiver in INFO-TRAIN",
            "F6": "the same map in the RINO comparators", "F7": "the same map for replays", "F8": "counting over all complete matrices",
            "F9": "both noise normalisations recorded and named", "F10": "target domains declared (<method>@eligible)",
            "F11": "clean-input estimators paired with the noiseless proxy", "F12": "validation targets extended"}   # rex:6-17
I8_KIND = "info_fix_i8_calibration"
I10_KIND = "info_fix_i10_rpb_calibration"
LABELS = {"component": "A02", "study": "X5-INFO", "cohort": "x5", "cohort_id": COHORT, "permissions": ["P-STAT"], "fixes": FIX_TEXT,
          "audit": "AUDIT_* values are checks only, never inputs",
          "methods": {"classical": "reference (cov_oct = method:cov_linear, cov_pinv, cov_fixed_noise, interp, nearest, gappy)",
                      "neural": "qualified (stored October per-record errors)", "rino": "labelled_adaptation (REV-RINO own reimplementation)",
                      "senseiver": "run-id token 'senseiver' = method:senseiver_v2 (bench alias, announced)"},
          "domains": {"<method>": "all cells", "<method>@eligible": "eligible region (the region of the risk)",
                      "neural / RINO": "all cells (stored full-field relative L2), flagged"},
          "selection": "fits and calibration constants: validation parents only (frozen before the score phase); never test"}


class InputAbsent(Unavailable):
    """rex:125-126: a required stored input is absent (the reason names it)."""


# ---------------------------------------------------------------------------------------------------------------- receipts and I/O
def population(ids: Iterable[str]) -> dict:
    """rex:146-148: n and the sha256 of the sorted ids joined by newlines."""
    ids = sorted(str(i) for i in ids)
    return {"n": len(ids), "ids_sha256": hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()}


def file_entry(path: str | Path) -> dict:
    """rex:151-155."""
    from ..rules import sha256_file
    p = Path(path)
    if not p.exists():
        return {"path": str(p), "absent": True}
    return {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)}


def finite(x):
    """rex:181-195: JSON-safe copy (numpy scalars to numbers, non-finite floats to None, arrays to lists)."""
    if isinstance(x, dict):
        return {str(k): finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return finite(x.tolist())
    return x


def read_csv(path: str | Path) -> list:
    """rex:273-279: csv or csv.gz rows as dicts."""
    p = Path(path)
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    with open(p, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def require(path: str | Path, what: str) -> Path:
    """rex:266-270."""
    p = Path(path)
    if not p.exists():
        raise InputAbsent("%s absent: %s" % (what, p))
    return p


def _cell(v):
    """rex:203-206: a non-finite float is written as an empty cell."""
    if isinstance(v, (float, np.floating)) and not np.isfinite(v):
        return ""
    return v


def _rows_as_dicts(header: Sequence[str], rows: Iterable[Sequence]) -> list:
    """Rows as the csv round trip of rex (rex:209-224 written, rex:273-279 read): every cell as its str() (floats: repr, exact)."""
    return [dict(zip(header, ("" if c == "" else str(c) for c in map(_cell, r)))) for r in rows]


def read_public(name: str, repo: str | Path | None = None) -> tuple:
    """rex:294-310: the public October CSVs ``<name>.part-{A,B}.csv`` (classical_long, runs_long). rex reads the follow-up's package
    tree (tree_14ebbec9b479 = public main 2416fd9); the default here is this repository's results/revision_october (the same files)."""
    from ..data import repo_root_default
    pub = (Path(repo) if repo is not None else repo_root_default()) / "results" / "revision_october"
    files = [pub / ("%s.part-%s.csv" % (name, part)) for part in ("A", "B")]
    absent = [str(x) for x in files if not x.exists()]
    if absent:
        raise InputAbsent("the public October results are absent: %s" % absent)
    rows = []
    for f in files:
        rows += read_csv(f)
    return rows, [file_entry(f) for f in files]


# ---------------------------------------------------------------------------------------------------------------- F5-F7: run tokens
def method_of_token(token: str) -> str:
    """rex:71 (METHOD_OF_TOKEN) through the bench alias mechanism: a run-id token that is an alias key resolves through the method
    registry to its target with an :class:`~pdeobs.bench.keys.AliasNotice` warning naming both keys ('senseiver' ->
    method:senseiver_v2); any other token is the method itself. A token mapped by rex but missing from the bench alias table raises."""
    from ..catalog import REGISTRIES
    from ..keys import ALIASES, BenchKeyError, canonical
    key = canonical("method:%s" % token)
    if key in ALIASES:
        return REGISTRIES["methods"].resolve(key).split(":", 1)[1]
    if token in METHOD_OF_TOKEN:
        raise BenchKeyError("run token %r maps to %r in rex:71 but has no bench alias (pdeobs.bench.keys.ALIASES)" % (token, METHOD_OF_TOKEN[token]))
    return token


def run_token(method: str) -> str:
    """rex:70 (RUN_TOKEN): the token a stored October run id carries for a method; senseiver_v2 runs carry 'senseiver' (F5-F7). The
    reverse spelling is checked against, and announced through, the bench alias of the token."""
    from ..keys import BenchKeyError
    token = RUN_TOKEN.get(method, method)
    if token != method and method_of_token(token) != method:
        raise BenchKeyError("run token %r of %r disagrees with the bench alias table" % (token, method))
    return token


def run_id(cohort: str, pde: str, ell: str, method: str, proto: str, seed: int) -> str:
    """rex:313-315: the exported id of an October run (Senseiver runs carry the token 'senseiver', F5-F7)."""
    return "%s__%s__%s__%s__%s__s%d" % (cohort, pde, ell, run_token(method), proto, int(seed))


def parse_run_fixed(run: str) -> dict:
    """rex:318-324: reb.sub_v2.parse_run with the method label of the recipes (F7): token 'senseiver' -> method 'senseiver_v2'."""
    p = run.split("__")
    proto = "__".join(p[4:-1]) or {"N3GJ2": "GJ2_K256", "N5MXR6": "MXR6_K256_K1024"}.get(p[0], "")
    pde = {"ns": "navier_stokes"}.get(p[1], p[1])
    return {"cohort": p[0], "key": p[1], "pde": pde, "ell": p[2], "method": method_of_token(p[3]), "run_token": p[3], "protocol": proto,
            "seed": int(p[-1][1:]), "grid": GRID, "dataset_id": "v2_%s_%s_ref128" % (p[1], p[2])}


def recipe_of_fixed(run: str, recipes_path: str | Path | None = None) -> dict:
    """rex:327-341: the frozen October recipe of a run through parse_run_fixed (F7); P7 reuses the P4 recipe of its slice. Default
    recipes file: configs/paper/october/recipes.yaml of this repository."""
    import yaml
    from ..data import repo_root_default
    info = parse_run_fixed(run)
    recipes_path = Path(recipes_path) if recipes_path is not None else repo_root_default() / "configs" / "paper" / "october" / "recipes.yaml"
    require(recipes_path, "October recipes file")
    with open(recipes_path, encoding="utf-8") as f:
        groups = yaml.safe_load(f)["groups"]
    cohort = {"P7": "P4"}.get(info["cohort"], info["cohort"])
    for g in groups:
        if g["cohort"] == cohort and g["dataset_id"] == info["dataset_id"] and g["method"] == info["method"] and "recipe" in g:
            rec = dict(g["recipe"])
            rec.update(id=run, pde=info["pde"], dataset_id=info["dataset_id"], protocol=info["protocol"].replace("__nearest", ""), seed=info["seed"],
                       grid=rec.get("grid"))
            return rec
    raise InputAbsent("no frozen recipe for %s (cohort %s, method %s) in %s" % (run, cohort, info["method"], recipes_path))


# ---------------------------------------------------------------------------------------------------------------- stored inputs
def read_oct(prefixes: Sequence[str], paths: Iterable[str | Path], *, skipped: dict | None = None) -> dict:
    """rex:356-366: {run: {view: {sample: error}}} for runs starting with a prefix; every listed file must exist (rex:352-353); rows
    with an empty error are skipped as in rex and counted per run in ``skipped``."""
    out = defaultdict(lambda: defaultdict(dict))
    prefixes = tuple(prefixes)
    for p in paths:
        require(p, "stored October per-record file")
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                run = r.get("run_id", "")
                if run.startswith(prefixes) and r.get("error") not in (None, ""):
                    out[run][r["view"]][r["sample_id"]] = float(r["error"])
                elif run.startswith(prefixes) and skipped is not None:
                    skipped[run] = skipped.get(run, 0) + 1
    return out


def classical_means(rows: Iterable[Mapping[str, str]], ds: str, task: str) -> dict:
    """rex:369-380 (F1): rows of exactly one task; a repeated (view, method) is an error, never 'last row wins'."""
    cls = {}
    for r in rows:
        if r["dataset_id"] == ds and r["task"] == task:
            k = (r["view"], r["method"])
            if k in cls:
                raise RuntimeError("duplicated classical row %s in task %s" % (k, task))
            cls[k] = float(r["mean"])
    if not cls:
        raise InputAbsent("no classical rows for task %s (dataset %s) in the public October table" % (task, ds))
    return cls


def classical_selection(rows: Iterable[Mapping[str, str]], ds: str, task: str) -> dict:
    """rex:383-391: the October validation selection per view ({'cov': {'reg': ...}, 'gappy': {'rank': ..., 'reg': ...}})."""
    sel = {}
    for r in rows:
        if r["dataset_id"] == ds and r["task"] == task and r.get("selection"):
            q = json.loads(r["selection"])
            if "cov" in q:
                sel[r["view"]] = q
    return sel


def learned_means(runs: Iterable[Mapping[str, str]], pde: str, ell: str, cohort: str, method: str, *, excluded: list | None = None) -> dict:
    """rex:394-401 (F2): {(training protocol, view): {seed: mean}} from runs_long (suite v2eval7), formal seeds 1101-1103 only; the
    rows of other seeds (post-hoc 1104 / 1105) are dropped and listed in ``excluded``."""
    err = defaultdict(dict)
    for r in runs:
        if r["pde"] == pde and r["suite"] == "v2eval7" and r["cohort"] == cohort and r["method"] == method and ("__%s__" % ell) in r["run_id"]:
            if str(r.get("seed", "")).isdigit() and int(r["seed"]) in FORMAL_SEEDS:
                err[(r["protocol"], r["view"].split("__")[0])][int(r["seed"])] = float(r["mean"])
            elif excluded is not None:
                excluded.append({"run_id": r["run_id"], "seed": r.get("seed"), "view": r["view"], "reason": "not a formal seed (F2): never in a mean"})
    return err


def seed_mean3(d: Mapping[int, float] | None):
    """rex:404-407: the mean over the three formal seeds, None unless all three are present."""
    if not d or any(s not in d for s in FORMAL_SEEDS):
        return None
    return float(np.mean([d[s] for s in FORMAL_SEEDS]))


def rino_ds(pde: str, ell: str):
    """rex:410-414."""
    for ds, pe in RINO_DATASETS.items():
        if pe == (pde, ell):
            return ds
    return None


def rino_files(root: str | Path, ds: str) -> list:
    """rex:419: the REV-RINO final per-record files of a dataset (sorted)."""
    return sorted(glob.glob(str(Path(root) / ds / "final" / "per_record_*.csv.gz")))


def rino_records(paths: Iterable[str | Path]) -> tuple:
    """rex:417-427: {(protocol, view, noise): {seed: {sample: rel_l2}}}, regimes and file receipts of REV-RINO per-record files
    (method status labelled_adaptation). A seed outside the formal seeds is refused (the stored files hold formal seeds only)."""
    from ..records import PoolingError
    err = defaultdict(lambda: defaultdict(dict))
    reg = {}
    paths = list(paths)
    for p in paths:
        for r in read_csv(p):
            proto, seed = r["task"].split("__")[2], int(r["task"].split("__s")[-1])
            if seed not in FORMAL_SEEDS:
                raise PoolingError("REV-RINO task %s: seed %d is not a formal seed (never in a mean)" % (r["task"], seed))
            err[(proto, r["view"], r["noise"])][seed][r["sample_id"]] = float(r["rel_l2"])
            reg[r["sample_id"]] = r["regime"]
    return err, reg, [file_entry(p) for p in paths]


# ---------------------------------------------------------------------------------------------------------------- F3: statistics
def rankdata(a) -> np.ndarray:
    """rex:435-441: average ranks (ties share the mean rank)."""
    a = np.asarray(a, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    ranks[order] = np.arange(1, len(a) + 1)
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=ranks) / cnt)[inv]


def spearman_exact(x, y, max_n: int = 8) -> dict:
    """rex:444-472 (F3): Spearman rho (average ranks) with the exact permutation distribution of the ranks (all n! orders, n <= max_n);
    n recorded; None values and non-finite pairs are left out."""
    x = np.asarray([np.nan if v is None else v for v in x], dtype=np.float64)
    y = np.asarray([np.nan if v is None else v for v in y], dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = int(len(x))
    out = {"n": n}
    if n < 3:
        out.update(rho=None, note="fewer than 3 paired values")
        return out
    rx, ry = rankdata(x), rankdata(y)
    xc, yc = rx - rx.mean(), ry - ry.mean()
    den = math.sqrt(float((xc * xc).sum()) * float((yc * yc).sum()))
    if den == 0:
        out.update(rho=None, note="constant ranks")
        return out
    rho = float((xc * yc).sum() / den)
    out["rho"] = rho
    if n <= max_n:
        perms = np.array(list(permutations(range(n))))
        ypc = ry[perms] - ry.mean()
        null = (ypc * xc).sum(1) / np.sqrt(float((xc * xc).sum()) * (ypc * ypc).sum(1))
        tol = 1e-12
        out.update(p_two_sided=float(np.mean(np.abs(null) >= abs(rho) - tol)), p_greater=float(np.mean(null >= rho - tol)),
                   p_less=float(np.mean(null <= rho + tol)), method="exact: all %d permutations of the ranks" % len(perms))
    else:
        out["method"] = "no exact p for n > %d" % max_n
    return out


def demean_by(x, groups) -> np.ndarray:
    """rex:475-481."""
    out = np.asarray(x, dtype=np.float64).copy()
    g = np.asarray(groups)
    for v in np.unique(g):
        sel = g == v
        out[sel] -= out[sel].mean()
    return out


# ---------------------------------------------------------------------------------------------------------------- panels (rex:485-850)
def build_panel(rowsA: Sequence[Mapping[str, str]], rowsB: Sequence[Mapping[str, str]], layouts: Sequence[str] = LAYOUTS, *,
                sources: Sequence[Mapping] = ()) -> Panel:
    """rex:525-542: table A (geometry, risks) and table B (classical errors; all-cell squared_error, eligible-region squared_error_eval
    when stored)."""
    Pn = Panel(rowsA, layouts)
    for r in rowsB:
        Pn.norm2[r["sample_id"]] = float(r["target_squared_norm"])
        if r["status"] != "ok":
            Pn.failed[r["method"]] += 1
            continue
        Pn.add(r["method"], r["sample_id"], r["protocol"], float(r["squared_error"]))
        Pn.domain[r["method"]] = "all cells"
        Pn.meta[r["method"]] = {"kind": "classical", "method": r["method"]}
        if r["protocol"] in Pn.lpos and r.get("squared_error_eval") not in ("", None):
            arr = Pn.classical_eval.setdefault(r["method"], np.full((len(Pn.ids), len(Pn.layouts)), np.nan))
            arr[Pn.pos[r["sample_id"]], Pn.lpos[r["protocol"]]] = float(r["squared_error_eval"])
    Pn.sources = list(sources)
    return Pn


def build_panel_files(pathA: str | Path, pathB: str | Path, layouts: Sequence[str] = LAYOUTS) -> Panel:
    """rex:525-542 reading two stored tables (both required)."""
    require(pathA, "table A")
    require(pathB, "table B")
    return build_panel(read_csv(pathA), read_csv(pathB), layouts, sources=[file_entry(pathA), file_entry(pathB)])


def info_ext_tables(root: str | Path, pde: str, ell: str, part: str) -> tuple:
    """rex:545-546: the INFO-EXT tables A / B of a slice and part under a rev_info_ext_v1 directory."""
    return IE.table_path(root, "A", pde, ell, part), IE.table_path(root, "B", pde, ell, part)


def add_region_variants(Pn: Panel) -> list:
    """rex:549-558 (F10): classical errors over the eligible region as separate targets '<method>@eligible'."""
    names = []
    for m, arr in sorted(Pn.classical_eval.items()):
        name = m + "@eligible"
        Pn.y[name] = arr
        Pn.domain[name] = "eligible region (squared_error_eval); relative errors use the all-cell norm, equal for zero-boundary targets"
        Pn.meta[name] = {"kind": "classical", "method": m, "domain": "eligible"}
        names.append(name)
    return names


def add_neural_test(Pn: Panel, oct_runs: Mapping, pde: str, ell: str, families: Sequence = FAMILIES, protocols: Sequence[str] = PROTOCOLS,
                    view_suffix: str = "__rep0", prefix: str = "") -> tuple:
    """rex:561-587: stored per-record test errors of October families, ALL formal seeds required (F2 / F8); SSE = e^2 max(||u||^2, EPS^2)
    over all cells (no region error stored: flagged, F10). Returns (names, missing targets with the seeds found)."""
    names, missing = [], []
    for fam in families:
        cohort, method = fam[0], fam[1]
        for proto in protocols:
            per_seed = []
            for s in FORMAL_SEEDS:
                t = oct_runs.get(prefix + run_id(cohort, pde, ell, method, proto, s))
                if not t:
                    continue
                arr = np.full((len(Pn.ids), len(Pn.layouts)), np.nan)
                for view in Pn.layouts:
                    for sid, e in t.get(view + view_suffix, {}).items():
                        if sid in Pn.pos and sid in Pn.norm2:
                            arr[Pn.pos[sid], Pn.lpos[view]] = e * e * max(Pn.norm2[sid], EPS ** 2)
                per_seed.append(arr)
            name = "%s_%s_%s" % (cohort, method, proto)
            if len(per_seed) == len(FORMAL_SEEDS):
                Pn.y[name] = np.nanmean(per_seed, axis=0)
                Pn.domain[name] = "all cells (stored full-field error; no region error stored)"
                Pn.meta[name] = {"kind": "neural", "cohort": cohort, "method": method, "protocol": proto, "run_token": RUN_TOKEN.get(method, method)}
                names.append(name)
            elif per_seed:
                missing.append({"target": name, "seeds_found": len(per_seed), "reason": "not all formal seeds stored"})
    return names, missing


def add_rino_test(Pn: Panel, pde: str, ell: str, rino: tuple | None = None) -> tuple:
    """rex:590-620: REV-RINO test errors (clean views), all formal seeds; ``rino`` = :func:`rino_records` output of the slice's dataset
    (None: no files). Returns (names, missing, file receipts)."""
    ds = rino_ds(pde, ell)
    if ds is None:
        return [], [], []
    err, _, files = rino if rino is not None else ({}, {}, [])
    names, missing = [], []
    for proto in RINO_PROTOCOLS:
        per_seed = []
        for s in FORMAL_SEEDS:
            arr = np.full((len(Pn.ids), len(Pn.layouts)), np.nan)
            got = False
            for view in Pn.layouts:
                d = err.get((proto, view, ""), {}).get(s)
                if not d:
                    continue
                got = True
                for sid, e in d.items():
                    if sid in Pn.pos and sid in Pn.norm2:
                        arr[Pn.pos[sid], Pn.lpos[view]] = e * e * max(Pn.norm2[sid], EPS ** 2)
            if got:
                per_seed.append(arr)
        name = "RINO_%s" % proto
        if len(per_seed) == len(FORMAL_SEEDS):
            Pn.y[name] = np.nanmean(per_seed, axis=0)
            Pn.domain[name] = "all cells (stored RINO relative L2)"
            Pn.meta[name] = {"kind": "rino", "dataset": ds, "protocol": proto}
            names.append(name)
        elif per_seed:
            missing.append({"target": name, "seeds_found": len(per_seed)})
    return names, missing, files


def risk_of(Pn: Panel, target: str) -> np.ndarray:
    """rex:623-626 (F11): clean inputs pair with the noiseless risk, the fixed-noise estimator with the risk at its noise; + tail."""
    base = target.split("@")[0]
    return (Pn.f["post"] if base == "cov_fixed_noise" else Pn.f["post0"]) + Pn.f["tail"]


def design(Pn: Panel, target: str) -> dict:
    """rex:629-633."""
    risk = risk_of(Pn, target)
    logk, logq, logr = np.log(Pn.f["K"]), np.log(Pn.f["q2"]), np.log(np.maximum(risk, 1e-300))
    return {"M0": [logk], "M1": [logk, logq], "M2": [logr], "M12": [logk, logq, logr], "M1_boundary": [logk, np.log(Pn.f["q2b"])],
            "M1_fill": [logk, np.log(Pn.f["h"])], "M1_p50": [logk, np.log(Pn.f["p50"])], "M1_p90": [logk, np.log(Pn.f["p90"])]}


def stack(cols: Sequence[np.ndarray], y: np.ndarray, sel_layouts: Sequence[int] | None = None) -> tuple:
    """rex:636-645: :func:`pdeobs.bench.analyses.info_ext.stack` (REB:636-644) with divide / invalid warnings of the log silenced."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return IE.stack(cols, y, sel_layouts)


def concordance_block(Pn: Panel, name: str, res, k_sets: Sequence = K_SETS) -> dict:
    """rex:648-658."""
    F = _F()
    out = {}
    y = Pn.y[name]
    risk = risk_of(Pn, name)
    for label, idx in k_sets:
        for mname, meas in (("q2", Pn.f["q2"]), ("h", Pn.f["h"]), ("p50", Pn.f["p50"]), ("p90", Pn.f["p90"]), ("risk", risk)):
            c = F.concordance(meas[:, idx], y[:, idx])
            lo, hi = np.nanquantile(res.boot_mean(c), [0.025, 0.975])
            out["%s|%s" % (label, mname)] = {"mean": float(np.nanmean(c)), "ci95": [float(lo), float(hi)]}
    return out


def layout_means(Pn: Panel, name: str) -> dict:
    """rex:661-668 (F3): layout means and between-layout Spearman with n and the exact p."""
    y = Pn.y[name]
    rel = np.sqrt(y / np.array([[max(Pn.norm2.get(s, 0.0), EPS ** 2)] for s in Pn.ids]))
    mean = np.nanmean(rel, axis=0)
    q = np.nanmean(Pn.f["q2"], axis=0)
    r = np.nanmean(risk_of(Pn, name), axis=0)
    return {"mean_relative_l2": dict(zip(Pn.layouts, mean.tolist())), "spearman_q2": spearman_exact(q, mean), "spearman_risk": spearman_exact(r, mean),
            "population": "layout means over the panel's parents (n = %d layouts): between-layout, descriptive" % len(Pn.layouts)}


def within_layout(Pn: Panel, name: str) -> dict:
    """rex:671-691: cross-parent (no fit), within one layout and regime; the risk of the target's noise (F11)."""
    from scipy.stats import spearmanr
    y = Pn.y[name]
    norm = np.array([max(Pn.norm2.get(s, 0.0), EPS ** 2) for s in Pn.ids])
    reg = np.array([Pn.regime[s] for s in Pn.ids])
    risk = risk_of(Pn, name)
    out = {}
    for j, v in enumerate(Pn.layouts):
        if v == "G256":
            continue
        a_, b_ = [], []
        for r in sorted(set(reg)):
            sel = reg == r
            e = y[sel, j] / norm[sel]
            ok = np.isfinite(e)
            if ok.sum() > 10:
                a_.append(spearmanr(Pn.f["q2"][sel, j][ok], e[ok])[0])
                b_.append(spearmanr(risk[sel, j][ok], e[ok])[0])
        out[v] = {"spearman_q2": float(np.nanmean(a_)) if a_ else None, "spearman_risk": float(np.nanmean(b_)) if b_ else None}
    return out


def calibration(Pn: Panel) -> dict:
    """rex:694-710: achieved eligible-region SSE of the linear estimators over posterior risk + tail, per layout."""
    out = {}
    for j, v in enumerate(Pn.layouts):
        tail = float(np.nanmean(Pn.f["tail"][:, j]))
        rec = {"K": float(np.nanmean(Pn.f["K"][:, j])), "q2": float(np.nanmean(Pn.f["q2"][:, j])), "fill_distance_max": float(np.nanmean(Pn.f["h"][:, j])),
               "prior_risk": float(np.nanmean(Pn.f["prior"][:, j])), "tail": tail, "posterior_risk_noise": float(np.nanmean(Pn.f["post"][:, j])),
               "posterior_risk_noiseless": float(np.nanmean(Pn.f["post0"][:, j]))}
        rec["information_fraction_noise"] = 1 - rec["posterior_risk_noise"] / rec["prior_risk"] if rec["prior_risk"] else None
        rec["information_fraction_noiseless"] = 1 - rec["posterior_risk_noiseless"] / rec["prior_risk"] if rec["prior_risk"] else None
        for name, risk in (("cov_fixed_noise", rec["posterior_risk_noise"]), ("cov_pinv", rec["posterior_risk_noiseless"]),
                           ("cov_oct", rec["posterior_risk_noiseless"])):
            if name in Pn.classical_eval:
                e = float(np.nanmean(Pn.classical_eval[name][:, j]))
                rec["sse_" + name] = e
                rec["sse_over_risk_" + name] = e / max(risk + tail, 1e-300)
        out[v] = rec
    return out


def fit_target(Pv: Panel, name: str, family_idx: Mapping = FAMILY_IDX, k_sets: Sequence = K_SETS) -> dict:
    """rex:713-752: validation-only fits of one target: within-parent slopes of M0-M12 (+ auxiliary), leave-one-family-out slopes, the
    density transfer (fit on the smaller K) and per-layout cross-parent regressions. A panel of an evaluation population is refused."""
    F = _F()
    _selection_panel(Pv, "fit_target")
    dv = design(Pv, name)
    L = len(Pv.layouts)
    fit = {"models": {}, "leave": {}, "k_transfer": {}, "cross_parent": {}, "validation_parents": len(Pv.ids), "domain": Pv.domain.get(name)}
    for m in MODELS:
        Xv, yv, gv = stack(dv[m], Pv.y[name])
        if len(yv) == 0:
            continue
        beta = F.fit_within_parent(Xv, yv, gv)
        r2v, _, _ = F.within_parent_r2(Xv, yv, gv, beta)
        fit["models"][m] = {"slopes": beta.tolist(), "validation_r2_in_sample": float(r2v), "observations": int(len(yv))}
    for f, idx in family_idx.items():
        rest = [j for j in range(L) if j not in idx]
        for m in ("M1", "M2"):
            Xv, yv, gv = stack(dv[m], Pv.y[name], rest)
            if len(yv):
                fit["leave"].setdefault(f, {})[m] = F.fit_within_parent(Xv, yv, gv).tolist()
    for feat, col in (("q2", dv["M1"][1]), ("risk", dv["M2"][0])):
        Xv, yv, gv = stack([col], Pv.y[name], k_sets[0][1])
        if len(yv):
            fit["k_transfer"][feat] = F.fit_within_parent(Xv, yv, gv).tolist()
    reg = np.array([Pv.regime[s] for s in Pv.ids])
    with np.errstate(divide="ignore", invalid="ignore"):
        ylog = np.log(np.maximum(Pv.y[name], 1e-300))
    for j, v in enumerate(Pv.layouts):
        for feat, col in (("q2", dv["M1"][1]), ("risk", dv["M2"][0])):
            x, y = col[:, j], ylog[:, j]
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 10 or float(np.std(x[ok])) == 0.0:
                fit["cross_parent"].setdefault(v, {})[feat] = {"note": "no cross-parent variation of the measure (fixed layout) or fewer than 10 parents"}
                continue
            A = np.stack([np.ones(int(ok.sum())), x[ok]], 1)
            coef = np.linalg.lstsq(A, y[ok], rcond=None)[0]
            xd, yd = demean_by(x[ok], reg[ok]), demean_by(y[ok], reg[ok])
            fit["cross_parent"].setdefault(v, {})[feat] = {"intercept": float(coef[0]), "slope": float(coef[1]),
                                                           "slope_regime_demeaned": float((xd * yd).sum() / max(float((xd * xd).sum()), 1e-300)),
                                                           "parents": int(ok.sum())}
    return fit


def score_target(Pt: Panel, name: str, fit: Mapping, res, family_idx: Mapping = FAMILY_IDX, k_sets: Sequence = K_SETS) -> dict:
    """rex:755-817: test scores of frozen fits: within-parent R^2 with parent-bootstrap intervals, held-out family, density transfer,
    cross-parent R^2 (plain and regime-demeaned)."""
    F = _F()
    dt = design(Pt, name)
    L = len(Pt.layouts)
    out = {"models": {}, "leave": {}, "k_transfer": {}, "cross_parent": {}, "test_parents": len(Pt.ids), "domain": Pt.domain.get(name)}
    parts = {}
    for m, fmod in fit["models"].items():
        Xt, yt, gt = stack(dt[m], Pt.y[name])
        if len(yt) == 0:
            continue
        r2, sr, st = F.within_parent_r2(Xt, yt, gt, np.asarray(fmod["slopes"]))
        full_sr, full_st = np.full(len(Pt.ids), np.nan), np.full(len(Pt.ids), np.nan)
        full_sr[:len(sr)], full_st[:len(st)] = sr, st
        parts[m] = (full_sr, full_st)
        bs = 1.0 - res.boot_mean(full_sr) / res.boot_mean(full_st)
        out["models"][m] = {"test_r2": float(r2), "ci95": [float(x) for x in np.nanquantile(bs, [0.025, 0.975])]}
    for a_, b_ in (("M1", "M0"), ("M2", "M1"), ("M12", "M2"), ("M12", "M1")):
        if a_ in parts and b_ in parts:
            d = (1.0 - res.boot_mean(parts[a_][0]) / res.boot_mean(parts[a_][1])) - (1.0 - res.boot_mean(parts[b_][0]) / res.boot_mean(parts[b_][1]))
            out["%s_minus_%s" % (a_, b_)] = {"diff": out["models"][a_]["test_r2"] - out["models"][b_]["test_r2"],
                                            "ci95": [float(x) for x in np.nanquantile(d, [0.025, 0.975])]}
    with np.errstate(divide="ignore", invalid="ignore"):
        yt_all = np.log(np.maximum(Pt.y[name], 1e-300))
    for f, idx in family_idx.items():
        rest = [j for j in range(L) if j not in idx]
        block = {}
        for m, beta in fit["leave"].get(f, {}).items():
            cols = np.stack(dt[m], 2)
            base_y = np.nanmean(yt_all[:, rest], axis=1, keepdims=True)
            base_x = np.nanmean(cols[:, rest], axis=1, keepdims=True)
            d = (yt_all - base_y)[:, idx].ravel()
            dh = ((cols - base_x)[:, idx] @ np.asarray(beta)).ravel()
            ok = np.isfinite(d) & np.isfinite(dh)
            block[m] = {"r2": 1.0 - float(((d[ok] - dh[ok]) ** 2).sum()) / max(float((d[ok] ** 2).sum()), 1e-300) if ok.any() else None,
                        "mean_error_log": float((d[ok] - dh[ok]).mean()) if ok.any() else None, "held_out_layouts": [Pt.layouts[j] for j in idx]}
        out["leave"][f] = block
    for feat, col in (("q2", dt["M1"][1]), ("risk", dt["M2"][0])):
        beta = fit["k_transfer"].get(feat)
        if beta is None:
            continue
        Xt, yt, gt = stack([col], Pt.y[name], k_sets[1][1])
        if len(yt):
            r2, _, _ = F.within_parent_r2(Xt, yt, gt, np.asarray(beta))
            out["k_transfer"][feat] = {"fit_layouts": [Pt.layouts[j] for j in k_sets[0][1]], "test_layouts": [Pt.layouts[j] for j in k_sets[1][1]],
                                       "test_r2_within_parent": float(r2)}
    reg = np.array([Pt.regime[s] for s in Pt.ids])
    for j, v in enumerate(Pt.layouts):
        for feat, col in (("q2", dt["M1"][1]), ("risk", dt["M2"][0])):
            fp = fit["cross_parent"].get(v, {}).get(feat)
            if not fp or "slope" not in fp:
                continue
            x, y = col[:, j], yt_all[:, j]
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 10:
                continue
            yh = fp["intercept"] + fp["slope"] * x[ok]
            sst = float(((y[ok] - y[ok].mean()) ** 2).sum())
            xd, yd = demean_by(x[ok], reg[ok]), demean_by(y[ok], reg[ok])
            out["cross_parent"].setdefault(v, {})[feat] = {
                "test_r2_plain": 1.0 - float(((y[ok] - yh) ** 2).sum()) / max(sst, 1e-300),
                "test_r2_regime_demeaned": 1.0 - float(((yd - fp["slope_regime_demeaned"] * xd) ** 2).sum()) / max(float((yd * yd).sum()), 1e-300),
                "parents": int(ok.sum())}
    return out


def calib_constants(Pv: Panel, name: str):
    """rex:820-832: validation constants c = mean SSE / (mean risk + mean tail) per layout of a linear estimator (eligible region)
    and their median; None for other targets. A panel of an evaluation population is refused."""
    base = name.split("@")[0]
    if name != base or base not in LINEAR or base not in Pv.classical_eval:
        return None
    _selection_panel(Pv, "calib_constants")
    risk = Pv.f["post"] if base == "cov_fixed_noise" else Pv.f["post0"]
    per = {}
    for j, v in enumerate(Pv.layouts):
        sse = float(np.nanmean(Pv.classical_eval[base][:, j]))
        rk = float(np.nanmean(risk[:, j])) + float(np.nanmean(Pv.f["tail"][:, j]))
        per[v] = {"sse": sse, "risk_plus_tail": rk, "c": sse / max(rk, 1e-300)}
    return {"per_layout": per, "pooled_median_c": float(np.median([p["c"] for p in per.values()])),
            "risk": "noise" if base == "cov_fixed_noise" else "noiseless", "domain": "eligible region (squared_error_eval)"}


def calib_score(Pt: Panel, name: str, cal: Mapping, family_idx: Mapping = FAMILY_IDX) -> dict:
    """rex:835-850: test ratio SSE / (risk + tail) per layout over the frozen per-layout and pooled constants, and for each held-out
    family over the median constant of the other layouts."""
    base = name.split("@")[0]
    risk = Pt.f["post"] if base == "cov_fixed_noise" else Pt.f["post0"]
    out = {"per_layout": {}, "held_out_family": {}}
    ratio = {}
    for j, v in enumerate(Pt.layouts):
        sse = float(np.nanmean(Pt.classical_eval[base][:, j]))
        rk = float(np.nanmean(risk[:, j])) + float(np.nanmean(Pt.f["tail"][:, j]))
        ratio[v] = sse / max(rk, 1e-300)
        out["per_layout"][v] = {"test_ratio": ratio[v], "over_layout_c": ratio[v] / max(cal["per_layout"][v]["c"], 1e-300),
                                "over_pooled_c": ratio[v] / max(cal["pooled_median_c"], 1e-300)}
    for f, idx in family_idx.items():
        rest = [Pt.layouts[j] for j in range(len(Pt.layouts)) if j not in idx]
        c_rest = float(np.median([cal["per_layout"][v]["c"] for v in rest]))
        out["held_out_family"][f] = {"c_from_other_layouts": c_rest, **{Pt.layouts[j]: ratio[Pt.layouts[j]] / max(c_rest, 1e-300) for j in idx}}
    return out


# ---------------------------------------------------------------------------------------------------------------- I1
CLASSICAL_VS_PROXY_HEADER = ["pde", "ell", "slice", "layout", "post@1e-2", "post_pinv", "cond32", "cov_linear", "gappy_pod_ridge",
                             "linear_interp_nearest_fallback", "task"]                                      # rex:965-966
DEFECT_HEADER = ["slice", "layout", "column", "value_in_rev_info_v1", "task_that_won", "corrected_128_value", "rel_diff"]   # rex:967


def i1_join(rows_cls: Sequence[Mapping[str, str]], runs: Sequence[Mapping[str, str]], rev_info: Mapping[tuple, Mapping],
            rino: Mapping[str, Mapping] | None = None, *, slices: Sequence = SLICES) -> dict:
    """rex:858-973 (I1) without files or LaTeX: the corrected REV-INFO join. ``rows_cls`` / ``runs``: the public classical_long /
    runs_long rows (:func:`read_public`); ``rev_info`` = {(pde, ell): REV-INFO proxy record rev_info_v1/<pde>_<ell>.json};
    ``rino`` = {dataset: :func:`rino_records` error dict}. Exact 128 x 128 task (F1), formal seeds (F2), exact Spearman p (F3),
    restored families (F4), the pinv proxy for clean inputs (F11); the defect rows show which task won the old join."""
    learned, classical_rows, defect, corr, missing = [], [], [], {}, []
    fam_all = list(FAMILIES) + [("REV-RINO", "rino", "RINO (REV-RINO, labelled own reimplementation)")]
    for pde, ell, label in slices:
        js = rev_info[(pde, ell)]
        ds, task = "v2_%s_%s_ref128" % (pde, ell), "V4cls__%s__%s" % (pde, ell)
        cls = classical_means(rows_cls, ds, task)
        prox = {v: js["layouts"][v]["mean"] for v in LAYOUTS}
        post = [prox[v].get("post_over_prior@0.01") for v in LAYOUTS]
        pinv = [prox[v].get("post_over_prior_pinv") for v in LAYOUTS]
        for v in LAYOUTS:
            classical_rows.append([pde, ell, label, v, prox[v].get("post_over_prior@0.01"), prox[v].get("post_over_prior_pinv"), prox[v].get("cond32"),
                                   cls.get((v, "cov_linear")), cls.get((v, "gappy_pod_ridge")), cls.get((v, "linear_interp_nearest_fallback")), task])
        old = {}
        for r in rows_cls:
            if r["dataset_id"] == ds and r["task"].startswith("V4cls"):
                old[(r["view"], r["method"])] = (float(r["mean"]), r["task"])  # the defect of reb/info.py:210: the last row wins
        for v in LAYOUTS:
            for mname, short in (("cov_linear", "cov"), ("gappy_pod_ridge", "gappy")):
                ov, otask = old[(v, mname)]
                nv = cls[(v, mname)]
                defect.append([label, v, short, ov, otask, nv, abs(ov - nv) / max(abs(nv), EPS)])
        block = {"classical": {}, "learned": {},
                 "proxy": "posterior trace / prior trace at sigma = 1e-2 sqrt(tr C_r / 16384) (REV-INFO definition, F9); pinv = noiseless limit"}
        for col in ("cov_linear", "gappy_pod_ridge", "linear_interp_nearest_fallback"):
            ys = [cls.get((v, col)) for v in LAYOUTS]
            block["classical"][col] = {"post@1e-2": spearman_exact(post, ys), "post_pinv (F11: clean inputs, noiseless proxy)": spearman_exact(pinv, ys)}
        for cohort, method, disp in fam_all:
            if method == "rino":
                dsr = rino_ds(pde, ell)
                if dsr is None:
                    continue
                rerr = (rino or {}).get(dsr) or {}
                err = defaultdict(dict)
                for (proto, view, noise), seeds in rerr.items():
                    if noise == "":
                        for s, d in seeds.items():
                            err[(proto, view)][s] = float(np.mean(list(d.values())))
            else:
                err = learned_means(runs, pde, ell, cohort, method)
            fam_key = "%s %s" % (cohort, method)
            if not err:
                missing.append({"slice": label, "family": fam_key, "reason": "no stored rows for this slice"})
                continue
            rows_f, own_x, own_y = [], [], []
            for v in LAYOUTS:
                own = err.get((v, v))
                own_mean = seed_mean3(own)
                row = {"pde": pde, "ell": ell, "slice": label, "layout": v, "cohort": cohort, "method": method, "family": disp,
                       "post@1e-3": prox[v].get("post_over_prior@0.001"), "post@1e-2": prox[v].get("post_over_prior@0.01"),
                       "post@1e-1": prox[v].get("post_over_prior@0.1"), "post_pinv": prox[v].get("post_over_prior_pinv"), "cond32": prox[v].get("cond32"),
                       "participation": prox[v].get("participation"), "information@1e-2": prox[v].get("information_nats@0.01"),
                       "cov": cls.get((v, "cov_linear")), "gappy": cls.get((v, "gappy_pod_ridge")), "interp": cls.get((v, "linear_interp_nearest_fallback")),
                       "own_view_mean": own_mean, "own_view_seeds": len(own) if own else 0}
                for src in SOURCE_PROTOCOLS:
                    e = err.get((src, v))
                    row["E(%s)" % src] = seed_mean3(e)
                    row["E_seeds(%s)" % src] = len(e) if e else 0
                    row["gap(%s)" % src] = (row["E(%s)" % src] - own_mean) if (row["E(%s)" % src] is not None and own_mean is not None) else None
                rows_f.append(row)
                if own_mean is not None:
                    own_x.append(prox[v].get("post_over_prior@0.01"))
                    own_y.append(own_mean)
            learned += rows_f
            fb = {}
            for src in SOURCE_PROTOCOLS:
                ys = [r["E(%s)" % src] for r in rows_f]
                if all(y is None for y in ys):
                    continue
                fb["E(%s)" % src] = {"post@1e-2": spearman_exact(post, ys), "post_pinv": spearman_exact(pinv, ys)}
            fb["own_view"] = dict(spearman_exact(own_x, own_y), note="own-view errors exist only on the method's training layouts: a different, smaller population")
            block["learned"][fam_key] = fb
        corr[label] = block
    checks = {"defect_values_changed": sum(1 for d in defect if d[6] > 0), "defect_values_changed_expected": 14, "rho_vs_audit": {}}
    diffs = []
    for r in classical_rows:
        if r[2] == "Poisson rough":
            for short, idx in (("cov", 7), ("gappy", 8)):
                exp = AUDIT_PR.get((r[3], short))
                diffs.append(abs(r[idx] - exp) / max(abs(exp), EPS))
    checks["poisson_rough_vs_audit_table"] = {"values": len(diffs), "max_rel_diff": max(diffs) if diffs else None, "pass": bool(diffs) and max(diffs) <= 1e-12}
    for fam_key, audit in AUDIT_RHO.items():
        for label, expv in audit.items():
            got = corr.get(label, {}).get("learned", {}).get(fam_key, {}).get("E(U256)", {}).get("post@1e-2", {}).get("rho")
            checks["rho_vs_audit"]["%s U256-trained|%s" % (fam_key, label)] = {"rex": got, "audit": expv, "pass": got is not None and abs(got - expv) < 1e-4}
        for label in audit:
            got = corr.get(label, {}).get("classical", {}).get("cov_linear", {}).get("post@1e-2", {}).get("rho")
            checks["rho_vs_audit"]["covariance|%s" % label] = {"rex": got, "audit": 1.0, "pass": got is not None and abs(got - 1.0) < 1e-12}
    return {"proxy_vs_achieved": learned, "classical_vs_proxy": classical_rows, "defect_reproduction": defect, "rank_correlations": corr,
            "checks": checks, "missing": missing}


# ---------------------------------------------------------------------------------------------------------------- I2
MATRICES_HEADER = ["matrix", "family", "complete", "protocols", "R_deploy_by_protocol", "best_single", "rank1", "best_single_minus_MXR3", "lo", "hi",
                   "n_records", "best_under_skewed_weights", "mxr3_lowest_resolved", "counting"]                     # rex:1099-1100


def count_matrices(rep: Mapping[str, Mapping]) -> tuple:
    """rex:989-1027 (F8): the deployment statements over all complete matrices; the old subset (V4C FNO + P4 Voronoi) for comparison;
    partial matrices apart. Labels: the crossed seed pairs are correlated and post hoc; the best single layout is chosen on test."""
    def blank():
        return {"matrices": 0, "mxr3_lowest_resolved": 0, "seed_pairs_mxr3_lower": 0, "seed_pairs": 0, "skew_mxr3_best": 0, "skew_cases": 0,
                "specialist_beats_mxr3_own_view": 0, "specialist_cases": 0, "best_single": {"U256": 0, "C256": 0, "L256": 0}, "u256_ranked_first": 0}
    allc, main = blank(), blank()
    partial, rows = [], []
    for key, b in sorted(rep.items()):
        _, cohort, method = key.split("|")
        P_ = b["by_protocol"]
        singles = [p for p in DESTINATIONS if p in P_]
        best_single = min(singles, key=lambda p: P_[p]["R_deploy_mean"]) if singles else None
        mx = b["paired"].get("%s minus MXR3_K256" % best_single) if (best_single and "MXR3_K256" in P_) else None
        resolved = bool(b["ranking"][0] == "MXR3_K256" and mx and mx.get("ci95") and mx["ci95"][0] > 0)
        ci = (mx or {}).get("ci95") or [None, None]
        rows.append([key, b["family"], b["complete_matrix"], "|".join(b["protocols"]), "|".join("%s:%.4f" % (p, P_[p]["R_deploy_mean"]) for p in b["protocols"]),
                     best_single, b["ranking"][0], (mx or {}).get("mean_diff"), ci[0], ci[1], b.get("n_records"), json.dumps(b["best_under_skewed_weights"]),
                     resolved, "complete: counted" if b["complete_matrix"] else "partial: reported separately, not counted"])
        if not b["complete_matrix"]:
            partial.append({"matrix": key, "family": b["family"], "protocols": b["protocols"], "lowest": b["ranking"][0], "best_single": best_single,
                            "best_single_minus_MXR3": mx})
            continue
        for cnt in ((allc, main) if (cohort, method) in MAIN_PAIR else (allc,)):
            mix = P_["MXR3_K256"]
            cnt["matrices"] += 1
            cnt["mxr3_lowest_resolved"] += int(resolved)
            cnt["seed_pairs_mxr3_lower"] += sum(1 for x in mix["R_deploy_per_seed"] for y in P_[best_single]["R_deploy_per_seed"] if x < y)
            cnt["seed_pairs"] += len(mix["R_deploy_per_seed"]) * len(P_[best_single]["R_deploy_per_seed"])
            for v_ in b["best_under_skewed_weights"].values():
                cnt["skew_cases"] += 1
                cnt["skew_mxr3_best"] += int(v_ == "MXR3_K256")
            for w in DESTINATIONS:
                cnt["specialist_cases"] += 1
                cnt["specialist_beats_mxr3_own_view"] += int(P_[w]["per_destination_mean"][w] < mix["per_destination_mean"][w])
            cnt["best_single"][best_single] += 1
            cnt["u256_ranked_first"] += int(b["ranking"][0] == "U256")
    labels = {"seed_pairs": "crossed (3 MXR3 seeds x 3 seeds of the best single layout), correlated, post hoc (audit P1-3): not independent evidence",
              "best_single": "chosen on the same test data: descriptive",
              "mxr3_lowest_resolved": "MXR3 ranked first and best single minus MXR3 with the 95 % interval above 0"}
    return {"all_complete_matrices": allc, "subset_V4C_FNO_and_P4_Voronoi": main, "partial_matrices": partial, "labels": labels}, rows


def i2_matrices(oct_runs: Mapping, tables_a: Mapping[tuple, Sequence[Mapping[str, str]]], *, slices: Sequence = SLICES) -> dict:
    """rex:1030-1103 (I2) without files: INFO-TRAIN with the run-token map (F5; Senseiver found under 'senseiver'), every family
    recorded (a matrix with fewer than two complete protocols is listed as missing, never silently dropped), the corrected counting
    (F8) and the audit checks. ``tables_a`` = {(pde, ell): INFO-EXT table A rows of the test part} (every slice required)."""
    rows, rep, missing = [], {}, []
    for pde, ell, label in slices:
        if (pde, ell) not in tables_a:
            raise InputAbsent("INFO-EXT table A (test) of %s %s absent" % (pde, ell))
        cover, regimes = defaultdict(list), {}
        for r in tables_a[(pde, ell)]:
            cover[r["protocol"]].append(float(r["q2"]))
            regimes[r["sample_id"]] = r["regime"]
        q2 = {k: float(np.mean(v)) for k, v in cover.items()}
        for cohort, method, disp in FAMILIES:
            per = {}
            for proto in PROTOCOLS:
                for s in FORMAL_SEEDS:
                    t = oct_runs.get(run_id(cohort, pde, ell, method, proto, s))
                    if t and all(("%s__rep0" % w) in t for w in DESTINATIONS):
                        per[(proto, s)] = {w: t["%s__rep0" % w] for w in DESTINATIONS}
            protos = [p for p in PROTOCOLS if all((p, s) in per for s in FORMAL_SEEDS)]
            key = "%s|%s|%s" % (label, cohort, method)
            if len(protos) < 2:
                missing.append({"matrix": key, "family": disp, "run_token": RUN_TOKEN.get(method, method), "runs_with_three_destinations": len(per),
                                "complete_protocols": protos,
                                "reason": "fewer than two training protocols with all formal seeds (recorded, never silently dropped)"})
                continue
            block = {"family": disp, "run_token": RUN_TOKEN.get(method, method), "protocols": protos, "complete_matrix": len(protos) == len(PROTOCOLS),
                     "mean_q2_of_training_layout": {p: q2.get(p) for p in protos if p in q2}}
            b, ids = IE.deploy_block(per, protos, regimes, seeds=FORMAL_SEEDS, rows=rows, head=[label, cohort, method])
            block.update(b)
            block["n_records"] = len(ids)
            rep[key] = block
    counts, matrix_rows = count_matrices(rep)
    checks = {}
    for group, exp in AUDIT_COUNTS.items():
        got = counts[group]
        checks[group] = {k: {"rex": got[k], "audit": v, "pass": got[k] == v} for k, v in exp.items()}
    return {"train_deploy": rep, "rows": rows, "counts": counts, "matrix_rows": matrix_rows, "checks": checks, "missing": missing,
            "weights": {w: 1.0 / 3 for w in DESTINATIONS}}


# ---------------------------------------------------------------------------------------------------------------- I3
def i3_dataset(ds: str, err: Mapping, reg: Mapping[str, str], oct_runs: Mapping, *, stored: Mapping | None = None) -> dict:
    """rex:1120-1186 (I3, one REV-RINO dataset): the RINO matrix, transfers (RINO src -> dst minus dst -> dst) and the comparators
    'RINO minus comparator' per parent (positive: the comparator is better) with Senseiver (F6) and P4 FNO restored (labelled);
    a comparator averages the formal seeds present (rule of reb/aggregate_rest.py:188) and records how many; ``stored`` = the stored
    rev_rino_v1/analysis.json for the self-check of the cells that existed before."""
    from ...revision.stats import ParentResamples, paired_difference
    pde, ell = RINO_DATASETS[ds]
    ids = sorted(reg)
    res = ParentResamples(ids, reg, boot=BOOT, seed=BOOT_SEED)
    rec = {"matrix": {}, "transfer": {}, "comparators": {}, "absent_comparators": [], "population": population(ids)}
    rows_csv, comp_rows = [], []
    for (proto, view, noise), seeds in sorted(err.items()):
        pm = {s: float(np.mean(list(v.values()))) for s, v in seeds.items()}
        name = "%s|%s%s" % (proto, view, "|noise%s" % noise if noise else "")
        rec["matrix"][name] = {"per_seed": pm, "mean": float(np.mean(list(pm.values()))), "sd": float(np.std(list(pm.values()), ddof=1)) if len(pm) > 1 else None}
        rows_csv.append([ds, proto, view, noise, len(pm), rec["matrix"][name]["mean"], rec["matrix"][name]["sd"]])

    def vec(proto, view):
        s = err.get((proto, view, ""))
        if not s:
            return None
        per = list(s.values())
        return {i: float(np.mean([d[i] for d in per])) for i in ids if all(i in d for d in per)}

    for src in RINO_PROTOCOLS:
        for dst in DESTINATIONS:
            if src == dst:
                continue
            aa, bb = vec(src, dst), vec(dst, dst)
            if aa is not None and bb is not None:
                rec["transfer"]["%s->%s" % (src, dst)] = paired_difference(res, res.vector(aa), res.vector(bb))

    def octvec(cohort, method, proto, view):
        per = []
        for s in FORMAL_SEEDS:
            t = oct_runs.get(run_id(cohort, pde, ell, method, proto, s), {}).get(view + "__rep0")
            if t:
                per.append(t)
        if per and all(set(ids) <= set(x) for x in per):  # the rule of reb/aggregate_rest.py:188
            return {i: float(np.mean([x[i] for x in per])) for i in ids}, len(per)
        return None, len(per)

    for cohort, method, restored in I3_FAMILIES:
        for proto in RINO_PROTOCOLS:
            for view in LAYOUTS:
                key = "%s %s|%s|%s" % (cohort, method, proto, view)
                v, n = octvec(cohort, method, proto, view)
                aa = vec(proto, view)
                if v is None or aa is None:
                    rec["absent_comparators"].append({"cell": key, "seeds_found": n, "restored_family": restored})
                    continue
                d = paired_difference(res, res.vector(aa), res.vector(v))
                rec["comparators"][key] = {"seeds": n, "all_formal_seeds": n == len(FORMAL_SEEDS), "their_mean": float(np.mean(list(v.values()))),
                                           "rino_mean": float(np.mean(list(aa.values()))), "rino_minus_them": d, "restored_by_rex": restored,
                                           "run_token": RUN_TOKEN.get(method, method)}
                comp_rows.append([ds, cohort, method, proto, view, n, rec["comparators"][key]["their_mean"], rec["comparators"][key]["rino_mean"],
                                  d.get("mean_diff"), (d.get("ci95") or [None, None])[0], (d.get("ci95") or [None, None])[1], d.get("share_b_better"), restored])
    st = ((stored or {}).get(ds) or {}).get("comparators", {})
    diffs = []
    for k, v in rec["comparators"].items():
        if k in st and "mean_diff" in v["rino_minus_them"] and "mean_diff" in (st[k].get("rino_minus_them") or {}):
            o = st[k]
            diffs.append(max([abs(v["their_mean"] - o["their_mean"]), abs(v["rino_mean"] - o["rino_mean"]),
                              abs(v["rino_minus_them"]["mean_diff"] - o["rino_minus_them"]["mean_diff"])]
                             + [abs(x - y) for x, y in zip(v["rino_minus_them"]["ci95"], o["rino_minus_them"]["ci95"])]))
    self_check = {"cells_in_both": len(diffs), "max_abs_diff_vs_stored": max(diffs) if diffs else None,
                  "new_cells": sorted(k for k in rec["comparators"] if k not in st),
                  "stored_cells_not_reproduced": sorted(k for k in st if k not in rec["comparators"])}
    return {"analysis": rec, "summary_rows": rows_csv, "comparator_rows": comp_rows, "self_check": self_check,
            "sign": "RINO minus comparator per parent; positive: the comparator is better"}


# ---------------------------------------------------------------------------------------------------------------- I4
NOISE_DEFINITIONS = {
    "REV-INFO": "sigma = rel x sqrt(tr C_r / d), d = 16,384 cells, tr C_r = trace of the rank-2048 retained prior; rel 1e-2 in the table (reb/info.py:121-124)",
    "INFO-EXT": "sigma = 0.01 x s_train, s_train = population SD of all training values about the global scalar mean (includes the spatial "
                "variation of the mean field) (reb/analyze_information.py:92-93)",
    "stage_D_recommendation": "one declared train-only scale for every new noise statement: s_train; levels 0, 0.001, 0.01, 0.05 x s_train",
    "mask_scaled_ridge": ("cov_oct (October rule): ridge = reg x tr(S C S^T) / K, reg validation-selected; a separate estimator, "
                          "not a noise model (F11)")}                                                       # rex:1305-1310
NOISE_HEADER = ["slice", "sigma_info_1pct", "sqrt_trC_over_d", "d_cells", "prior_trace_rank_r", "rank", "tail_fraction_info", "s_train", "sigma_ext_1pct",
                "s_train_config", "s_train_equals_config", "ratio_ext_over_info", "audit_ratio", "ratio_matches_audit", "retained_fraction_ext",
                "tail_variance_ext", "outside_region_energy"]                                                    # rex:1380-1382
GEOMETRY_HEADER = ["slice", "part", "layout", "q2_cells2", "q2_phys", "h_cells", "h_phys", "p50_cells", "p50_phys", "p90_cells", "p90_phys",
                   "q2b_cells2", "q2b_phys", "hb_cells", "hb_phys", "eligible_count"]                            # rex:1384-1385
DOMAINS = [
    ["REV-INFO", "posterior trace / prior trace", "all 16,384 cells (W = I) of the retained prior; hidden-only variant post_hidden_over_prior", "reb/info.py:58-65"],
    ["REV-INFO", "achieved reference errors", "October full-field mean relative L2 (unsquared), all cells", "classical_long / runs_long"],
    ["INFO-EXT", "posterior risk, information fraction", "eligible interior (W = indicator), 15,876 cells at 128^2 (eligible_count of table A)",
     "reb/analyze_information.py:198-207"],
    ["INFO-EXT", "classical errors (table B)", "squared_error over all 16,384 cells; squared_error_eval over the eligible interior",
     "reb/analyze_information.py:137-142"],
    ["INFO-EXT", "neural errors", "stored full-field relative L2 (all cells); no region error in the stored files", "reb/analyze_information.py:587-605"],
    ["INFO-MONO", "risk / errors", "as INFO-EXT", "reb/analyze_information.py:268-331"],
    ["INFO-TRAIN", "deployment risk", "stored full-field relative L2 per destination", "reb/analyze_information.py:449-509"],
    ["rex I5 / I8", "prediction targets", "classical: <method> (all cells) and <method>@eligible (region of the risk); neural / RINO: all cells, flagged",
     "rex.info_fix"],
    ["rex I6 / I7", "validation replays", "squared_error (all cells) and squared_error_eval (eligible) both written", "rex.info_fix"],
    ["rex I10", "RPB", "risk over the eligible interior (62^2 = 3,844 cells); errors all cells and eligible", "rex.info_fix"],
    ["REV-REAL", "scores", "train-frozen support V (6,909 of 8,192 cells) x 2 channels; hidden = V minus M", "reb/real_study.py:364-390"]]   # rex:1367-1378


def noise_ledger_row(label: str, rev_info: Mapping, info_ext_slice: Mapping, fit: Mapping | None = None) -> list:
    """rex:1315-1326 (F9): both noise normalisations of a slice side by side (sigma_INFO = 1e-2 sqrt(tr C_r / d) from the REV-INFO
    record, sigma_EXT = 0.01 s_train from the INFO-EXT slice record), their ratio against the audit and s_train against the October
    noise-scale config recorded in INFO-EXT fit.json. Columns: NOISE_HEADER."""
    js, sj = rev_info, info_ext_slice
    fit = fit or {}
    sigma0 = float(js["sigma0"])
    prior = float(js["prior_trace_rank_r"])
    s_info = NOISE_REL * sigma0
    s_ext = float(sj["sigma"])
    f = fit.get(label) if isinstance(fit.get(label), dict) else {}
    ratio = s_ext / s_info
    exp = AUDIT_NOISE_RATIO[label]
    cfg = f.get("s_train_config")
    return [label, s_info, sigma0, prior / sigma0 ** 2, prior, js.get("rank"), js.get("tail_fraction_beyond_rank"), sj.get("s_train"), s_ext, cfg,
            (abs(float(cfg) - float(sj["s_train"])) <= 1e-9 * abs(float(sj["s_train"]))) if cfg is not None else None, ratio, exp,
            abs(ratio - exp) <= 0.005 * exp + 0.005, sj.get("retained_variance_fraction"), sj.get("tail_variance"), sj.get("outside_region_energy")]


def geometry_physical_rows(label: str, part: str, rowsA: Sequence[Mapping[str, str]], h: float = 1.0 / (GRID - 1),
                           layouts: Sequence[str] = LAYOUTS) -> list:
    """rex:1328, 1336-1348: mean Q2, h, p50, p90 (with and without the ring) per layout in cells and in physical units (spacing
    h = 1/(N - 1) on the unit square: an assumption recorded by rex, valid when the boundary ring is exactly zero). GEOMETRY_HEADER."""
    acc = defaultdict(lambda: defaultdict(list))
    elig = set()
    for r in rowsA:
        for col in ("q2", "fill_distance_max", "nearest_distance_p50", "nearest_distance_p90", "q2_with_boundary", "fill_distance_max_with_boundary"):
            acc[r["protocol"]][col].append(float(r[col]))
        elig.add(r["eligible_count"])
    out = []
    for v in layouts:
        if v not in acc:
            continue
        m = {c: float(np.mean(x)) for c, x in acc[v].items()}
        out.append([label, part, v, m["q2"], m["q2"] * h * h, m["fill_distance_max"], m["fill_distance_max"] * h, m["nearest_distance_p50"],
                    m["nearest_distance_p50"] * h, m["nearest_distance_p90"], m["nearest_distance_p90"] * h, m["q2_with_boundary"],
                    m["q2_with_boundary"] * h * h, m["fill_distance_max_with_boundary"], m["fill_distance_max_with_boundary"] * h, "|".join(sorted(elig))])
    return out


def ring_max_abs(fields: np.ndarray) -> float:
    """rex:1224 / 1286: the largest |u| on the boundary ring of (N, H, W) fields (0.0 = boundary nodes on the grid, spacing 1/(N-1))."""
    X = np.asarray(fields)
    return float(max(np.abs(X[:, [0, -1], :]).max(), np.abs(X[:, :, [0, -1]]).max()))


# ---------------------------------------------------------------------------------------------------------------- I5
I5_SUMMARY_HEADER = ["slice", "target", "domain", "concord_K256_q2", "concord_K256_risk", "concord_K1024_q2", "concord_K1024_risk", "layout_rho_q2",
                     "layout_p_q2", "layout_rho_risk", "layout_p_risk", "validation_available"]                    # rex:1448-1449


def validation_status(Pn: Panel, name: str, pde: str, ell: str, *, info_ext_root: str | Path | None = None, i6_root: str | Path | None = None,
                      i7_root: str | Path | None = None) -> dict:
    """rex:1397-1412: are validation predictions available for a target (INFO-EXT neural/val7, rex I6 / I7 output folders)?"""
    meta = Pn.meta.get(name, {})
    if meta.get("kind") == "classical":
        return {"available": True, "source": "INFO-EXT table B (validation)"}
    if meta.get("kind") == "rino":
        ds = meta["dataset"]
        got = [s for s in FORMAL_SEEDS if i7_root is not None and (Path(i7_root) / ("%s__RINO__%s__s%d" % (ds, meta["protocol"], s))).exists()]
        return {"available": len(got) == len(FORMAL_SEEDS), "seeds": got, "source": "rex I7 (tag main)"}
    if meta.get("kind") == "neural":
        got = []
        for s in FORMAL_SEEDS:
            rid = run_id(meta["cohort"], pde, ell, meta["method"], meta["protocol"], s)
            if ((info_ext_root is not None and (Path(info_ext_root) / "neural" / ("val7__%s.csv.gz" % rid)).exists())
                    or (i6_root is not None and (Path(i6_root) / rid).exists())):
                got.append(s)
        return {"available": len(got) == len(FORMAL_SEEDS), "seeds": got, "source": "INFO-EXT neural/val7 or rex I6 (tag main)"}
    return {"available": None}


def evaluation_panel(rowsA, rowsB, pde: str, ell: str, *, oct_runs: Mapping | None = None, rino: tuple | None = None, sources: Sequence = ()) -> tuple:
    """rex:1425-1430 / 1788-1793: the test panel of a slice with the stored neural targets (all formal seeds), the REV-RINO targets and
    the eligible-region variants. Returns (panel, missing targets, RINO file receipts)."""
    Pt = build_panel(rowsA, rowsB, sources=sources)
    _, miss = add_neural_test(Pt, oct_runs or {}, pde, ell)
    _, rmiss, rfiles = add_rino_test(Pt, pde, ell, rino)
    add_region_variants(Pt)
    return Pt, miss + rmiss, rfiles


def i5_slice(Pt: Panel, pde: str, ell: str, label: str, *, missing: Sequence = (), roots: Mapping[str, Any] | None = None) -> tuple:
    """rex:1431-1445 (I5, one slice): test-only statistics of every target (no fit): fixed-K concordance, between-layout Spearman with
    exact p, within-layout cross-parent Spearman, calibration; ``roots`` = {"info_ext_root", "i6_root", "i7_root"} for the
    validation status. Returns (block, summary rows)."""
    from ...revision.stats import ParentResamples
    res = ParentResamples(Pt.ids, Pt.regime, boot=BOOT, seed=BOOT_SEED)
    block = {"population": population(Pt.ids), "targets": {}, "missing_targets": list(missing), "calibration_test": calibration(Pt),
             "classical_failures": dict(Pt.failed)}
    summ = []
    for name in sorted(Pt.y):
        vs = validation_status(Pt, name, pde, ell, **dict(roots or {}))
        b = {"domain": Pt.domain.get(name), "meta": Pt.meta.get(name), "concordance": concordance_block(Pt, name, res), "layout": layout_means(Pt, name),
             "within_layout_cross_parent": within_layout(Pt, name), "validation_predictions": vs,
             "prediction_models": "validation-fitted slopes in I8" if vs.get("available") else "absent: needs validation predictions (I6 / I7)"}
        block["targets"][name] = b
        c = b["concordance"]
        lm = b["layout"]
        summ.append([label, name, b["domain"], c["K256|q2"]["mean"], c["K256|risk"]["mean"], c["K1024|q2"]["mean"], c["K1024|risk"]["mean"],
                     lm["spearman_q2"].get("rho"), lm["spearman_q2"].get("p_two_sided"), lm["spearman_risk"].get("rho"), lm["spearman_risk"].get("p_two_sided"),
                     vs.get("available")])
    return block, summ


# ---------------------------------------------------------------------------------------------------------------- I6 / I7 (lists only)
def i6_runs() -> list:
    """rex:1459-1465: the 60 restored checkpoints without validation predictions (CNO and Senseiver V4-C on Poisson medium / Darcy rough;
    P4 FNO on Darcy medium / rough; formal seeds). Their val7 replay (rex I6) is not ported: campaign bridge only."""
    spec = (("V4C", "poisson", "ell009", "cno_classic", ("U256", "C256", "MXR3_K256")), ("V4C", "darcy", "ell0025", "cno_classic", ("U256", "C256", "MXR3_K256")),
            ("V4C", "poisson", "ell009", "senseiver_v2", ("U256", "C256", "MXR3_K256")), ("V4C", "darcy", "ell0025", "senseiver_v2", ("U256", "C256", "MXR3_K256")),
            ("P4", "darcy", "ell009", "fno", PROTOCOLS), ("P4", "darcy", "ell0025", "fno", PROTOCOLS))
    return [run_id(cohort, pde, ell, method, proto, s) for cohort, pde, ell, method, protos in spec for proto in protos for s in FORMAL_SEEDS]


def i7_configs() -> list:
    """rex:1591-1592: the 24 REV-RINO validation-prediction configurations (rex I7; not ported: needs reb.rino and the stored maps)."""
    return [(ds, proto, s) for ds in RINO_DATASETS for proto in RINO_PROTOCOLS for s in FORMAL_SEEDS]


# ---------------------------------------------------------------------------------------------------------------- I8
I8_RULES = {"within_parent": "least squares with one intercept per parent on the 900 validation parents (reb.information.fit_within_parent)",
            "held_out_family": "slopes without the family (validation), scored on that family's test layouts",
            "density_transfer": "single-feature slopes (log Q2; log risk) fitted on the K = 256 layouts, scored on the K = 1024 layouts",
            "cross_parent": "per layout across validation parents: intercept + slope, and the regime-demeaned slope (G256 has no variation)",
            "calibration": "linear estimators: c = mean SSE / (mean risk + mean tail) per layout and the median over layouts (eligible region)",
            "targets": "every target with validation errors for all formal seeds; test targets without such a fit are listed in the score phase"}  # rex:1741-1746
I8_SUMMARY_HEADER = (["slice", "target", "domain", "r2_M0", "r2_M1", "r2_M2", "r2_M12", "M1_minus_M0", "M2_minus_M1", "M12_minus_M1"]
                     + ["leave_%s_M1" % f for f in FAMILY_IDX] + ["leave_%s_M2" % f for f in FAMILY_IDX]
                     + ["ktransfer_q2_r2", "ktransfer_risk_r2", "cross_parent_risk_r2_regime_demeaned_median"])      # rex:1817-1819


def _val_array(Pv: Panel, rows: Iterable[Mapping[str, str]]) -> np.ndarray:
    """rex:1687-1692 (on rows): validation SSE (all cells) of one replay over the panel."""
    arr = np.full((len(Pv.ids), len(Pv.layouts)), np.nan)
    for r in rows:
        if r["status"] == "ok" and r["sample_id"] in Pv.pos and r["protocol"] in Pv.lpos:
            arr[Pv.pos[r["sample_id"]], Pv.lpos[r["protocol"]]] = float(r["squared_error"])
    return arr


def i8_validation_targets(Pv: Panel, pde: str, ell: str, *, info_ext_root: str | Path | None = None, i6_root: str | Path | None = None,
                          i7_root: str | Path | None = None) -> tuple:
    """rex:1695-1732: validation SSE (all cells, the domain of the stored test errors) of every learned target with all formal seeds,
    from INFO-EXT neural/val7 or the rex I6 / I7 folders (absent roots: no such targets). Returns (names, file receipts)."""
    names, sources = [], []
    _selection_panel(Pv, "I8 validation targets", required=True)
    for cohort, method, _ in FAMILIES:
        for proto in PROTOCOLS:
            per_seed, srcs = [], []
            for s in FORMAL_SEEDS:
                rid = run_id(cohort, pde, ell, method, proto, s)
                cands = ([Path(info_ext_root) / "neural" / ("val7__%s.csv.gz" % rid)] if info_ext_root is not None else []) + \
                        ([Path(i6_root) / rid / ("val7__%s.csv.gz" % rid)] if i6_root is not None else [])
                path = next((c for c in cands if c.exists()), None)
                if path is not None:
                    per_seed.append(_val_array(Pv, read_csv(path)))
                    srcs.append(file_entry(path))
            name = "%s_%s_%s" % (cohort, method, proto)
            if len(per_seed) == len(FORMAL_SEEDS):
                Pv.y[name] = np.mean(per_seed, axis=0)
                Pv.domain[name] = "all cells (the domain of the stored test errors)"
                Pv.meta[name] = {"kind": "neural", "cohort": cohort, "method": method, "protocol": proto}
                names.append(name)
                sources += srcs
    ds = rino_ds(pde, ell)
    if ds and i7_root is not None:
        for proto in RINO_PROTOCOLS:
            per_seed, srcs = [], []
            for s in FORMAL_SEEDS:
                tid = "%s__RINO__%s__s%d" % (ds, proto, s)
                path = Path(i7_root) / tid / ("val7__%s.csv.gz" % tid)
                if path.exists():
                    per_seed.append(_val_array(Pv, read_csv(path)))
                    srcs.append(file_entry(path))
            name = "RINO_%s" % proto
            if len(per_seed) == len(FORMAL_SEEDS):
                Pv.y[name] = np.mean(per_seed, axis=0)
                Pv.domain[name] = "all cells"
                Pv.meta[name] = {"kind": "rino", "dataset": ds, "protocol": proto}
                names.append(name)
                sources += srcs
    return names, sources


def i8_freeze_block(Pv: Panel) -> dict:
    """rex:1756-1763: the frozen fits and calibration constants of one slice from its VALIDATION panel (refuses any other population)."""
    _selection_panel(Pv, "I8 freeze", required=True)
    block = {"validation_population": population(Pv.ids), "targets": {}, "calibration": {}, "domains": {}}
    for name in sorted(Pv.y):
        block["targets"][name] = fit_target(Pv, name)
        block["domains"][name] = Pv.domain.get(name)
        c = calib_constants(Pv, name)
        if c:
            block["calibration"][name] = c
    return block


def i8_freeze(panels: Mapping[str, Panel], *, path: str | Path | None = None, inputs: Sequence = ()) -> dict:
    """rex:1735-1767: the frozen calibration of every slice ({slice label: validation panel with its region variants and validation
    targets}). With ``path`` the rule is written once through :func:`pdeobs.bench.rules.freeze` (kind I8_KIND) BEFORE any test record
    is read; :func:`i8_score_file` requires it."""
    frozen = {"kind": "frozen calibration (validation parents only; no test file read)", "models": list(MODELS), "families": FAMILY_IDX,
              "k_sets": [[k, idx] for k, idx in K_SETS], "slices": {}, "rules": I8_RULES}
    for label, Pv in panels.items():
        frozen["slices"][label] = i8_freeze_block(Pv)
    frozen.update(inputs=list(inputs), test_files_read=[])
    frozen = finite(frozen)
    if path is None:
        return {"frozen": frozen}
    from ..rules import freeze
    fr = freeze(I8_KIND, frozen, path, before="before any test record of the slices is read (INFO-fix I8 score phase)")
    return {"frozen": frozen, "path": fr.path, "sha256": fr.sha256, "file_sha256": fr.file_sha256}


def i8_score(frozen: Mapping, panels_t: Mapping[str, Panel], *, slices: Sequence = SLICES) -> tuple:
    """rex:1783-1814: test scores of the frozen fits per slice ({slice label: test panel with neural / RINO targets and region variants});
    the test targets without a validation fit are listed. Returns ({"slices": ...}, summary rows (I8_SUMMARY_HEADER))."""
    from ...revision.stats import ParentResamples
    out = {"slices": {}}
    rows = []
    for pde, ell, label in slices:
        fb = frozen["slices"].get(label)
        if not fb:
            continue
        if label not in panels_t:
            raise InputAbsent("I8 score: no test panel for %s" % label)
        Pt = panels_t[label]
        res = ParentResamples(Pt.ids, Pt.regime, boot=BOOT, seed=BOOT_SEED)
        sb = {"test_population": population(Pt.ids), "targets": {}, "calibration": {},
              "test_targets_without_validation_fit": sorted(n for n in Pt.y if n not in fb["targets"])}
        for name, fit in sorted(fb["targets"].items()):
            if name not in Pt.y:
                sb["targets"][name] = {"status": "test errors absent"}
                continue
            sc = score_target(Pt, name, fit, res)
            sb["targets"][name] = sc
            mm = sc["models"]
            cp = [v.get("risk", {}).get("test_r2_regime_demeaned") for v in sc["cross_parent"].values()]
            cp = [x for x in cp if x is not None]
            rows.append([label, name, Pt.domain.get(name)] + [mm.get(m, {}).get("test_r2") for m in ("M0", "M1", "M2", "M12")]
                        + [sc.get(k, {}).get("diff") for k in ("M1_minus_M0", "M2_minus_M1", "M12_minus_M1")]
                        + [sc["leave"].get(f, {}).get("M1", {}).get("r2") for f in FAMILY_IDX] + [sc["leave"].get(f, {}).get("M2", {}).get("r2") for f in FAMILY_IDX]
                        + [sc["k_transfer"].get("q2", {}).get("test_r2_within_parent"), sc["k_transfer"].get("risk", {}).get("test_r2_within_parent"),
                           float(np.median(cp)) if cp else None])
        for name, cal in fb["calibration"].items():
            if name.split("@")[0] in Pt.classical_eval:
                sb["calibration"][name] = calib_score(Pt, name, cal)
        out["slices"][label] = sb
    return out, rows


def read_frozen(path: str | Path, *, kind: str = I8_KIND, sha: str | None = None) -> tuple:
    """The frozen calibration and its file sha256: a bench frozen rule (:func:`pdeobs.bench.rules.require_frozen`, kind checked) or a
    stored rex file (frozen_calibration.json / frozen_rpb_calibration.json, read as stored)."""
    from ..rules import RULE_SCHEMA, require_frozen, sha256_file
    p = require(path, "frozen calibration (run the freeze phase first)")
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("schema") == RULE_SCHEMA:
        fr = require_frozen(p, kind=kind, sha=sha)
        return dict(fr.rule), {"path": str(p), "file_sha256": fr.file_sha256, "rule_sha256": fr.sha256, "format": "bench"}
    return d, {"path": str(p), "file_sha256": sha256_file(p), "format": "rex (stored)"}


def i8_score_file(path: str | Path, panels_t: Mapping[str, Panel], *, sha: str | None = None) -> dict:
    """rex:1770-1821: the I8 score phase; refuses without the frozen file and records its sha256."""
    frozen, meta = read_frozen(path, kind=I8_KIND, sha=sha)
    out, rows = i8_score(frozen, panels_t)
    return {"frozen": meta, **out, "summary_rows": rows}


# ---------------------------------------------------------------------------------------------------------------- I10
def _last_frame(t, k) -> np.ndarray:
    """rex:1202-1204."""
    u = np.asarray(t[k][-1], dtype=np.float64)
    return u.reshape(u.shape[0], u.shape[1], -1)[..., 0]


def load_rpb(view_dir: str | Path | None, raw_dir: str | Path | None, splits: Sequence[str] | None = None, limit: int | None = None) -> tuple:
    """rex:1233-1272: RPB fields by split, ordered by sample id: the V2 store view (as the October runs read it) or, if absent, the raw
    files rounded to float32 exactly as the conversion stored them; ids follow pdeobs.revision.external.rpb. Counts are checked
    (RPB_COUNTS) unless ``limit``. The RPB data are CC BY 4.0 and never redistributed: the user's own copy only."""
    import h5py
    want = tuple(splits or RPB_COUNTS)
    rows = {k: [] for k in want}
    if view_dir is not None and Path(view_dir).exists():
        files = sorted(Path(view_dir).rglob("*.h5"))
        for p in files:
            with h5py.File(p, "r") as f:
                md = [json.loads(x.decode() if isinstance(x, bytes) else x) for x in f["metadata"][()]]
                t = f["trajectory"]
                for k, m in enumerate(md):
                    s = m.get("split")
                    if s in rows and (limit is None or len(rows[s]) < limit):
                        rows[s].append((str(m["sample_id"]), str(m["parent_id"]), str(m.get("regime", "rpb")), _last_frame(t, k).reshape(-1)))
        source = {"kind": "V2 store view %s" % RPB_VIEW_ID, "dir": str(view_dir), "files": [file_entry(p) for p in files]}
    elif raw_dir is not None and Path(raw_dir).exists():
        used = set()
        for split, fn, start, count in RPB_SPLITS:
            if split not in rows:
                continue
            with h5py.File(Path(raw_dir) / fn, "r") as f:
                for k in range(start, start + (count if limit is None else min(count, limit))):
                    u = np.asarray(f["Sample_%d" % k]["output"][()], dtype=np.float64).reshape(RPB_N, RPB_N).astype(np.float32).astype(np.float64)
                    pid = "rpb/poisson/%s/%05d" % ("in" if fn.endswith("_IN.h5") else "out", k)
                    rows[split].append((pid + "/rpb/grid64", pid, "rpb", u.reshape(-1)))
            used.add(fn)
        source = {"kind": "raw RPB files, float32-rounded like the V2 view", "dir": str(raw_dir), "files": [file_entry(Path(raw_dir) / fn) for fn in sorted(used)]}
    else:
        raise InputAbsent("RPB fields absent: neither the V2 view %s nor the raw directory %s exists" % (view_dir, raw_dir))
    out = {}
    for s, r in rows.items():
        r.sort(key=lambda x: x[0])
        if not r:
            raise RuntimeError("RPB %s: no records" % s)
        if limit is None and len(r) != RPB_COUNTS[s]:
            raise RuntimeError("RPB %s: %d records, expected %d" % (s, len(r), RPB_COUNTS[s]))
        out[s] = {"ids": [x[0] for x in r], "parents": [x[1] for x in r], "regimes": [x[2] for x in r], "X": np.stack([x[3] for x in r])}
    return out, source


def rpb_prior(Xtr: np.ndarray) -> dict:
    """rex:1841-1860: the training covariance of the RPB IN training split (64^2, rank RANK), the eligible-interior region (62^2) as
    INFO-EXT does for V2 (all cells if the modes do not vanish on the ring), s_train, sigma = NOISE_REL x s_train, tail, retained
    fraction and sqrt(tr C / d). The rex loader always yields float64 fields; the asarray below is a no-op for them."""
    from ...revision.covariance import CovarianceReconstructor
    from ...revision.v2masks import eligible
    F = _F()
    Xtr = np.asarray(Xtr, dtype=np.float64)
    rec = CovarianceReconstructor(rank=RANK).fit(Xtr)
    cellvar = ((Xtr - rec.mu) ** 2).sum(0) / (len(Xtr) - 1)
    mean = float(Xtr.mean())
    s_train = float(max((Xtr * Xtr).mean() - mean * mean, 0.0) ** 0.5)
    region2d = eligible("poisson", RPB_N)
    region = region2d.ravel()
    g, energy = F.weight_diag(rec.U, rec.lam, region)
    full = False
    if energy > 1e-12:
        g, region, region2d, full = rec.lam, np.ones_like(region), np.ones_like(region2d), True
    prior = float(g.sum())
    total = float(cellvar[region].sum())
    return {"U": rec.U, "lam": rec.lam, "mu": rec.mu, "g": g, "region": region, "region2d": region2d, "outside_energy": float(energy), "region_is_all_cells": full,
            "s_train": s_train, "sigma": NOISE_REL * s_train, "tail": max(total - prior, 0.0), "retained": prior / total if total > 0 else None,
            "rank": int(rec.U.shape[1]), "sqrt_trC_over_d": float(np.sqrt(rec.lam.sum() / Xtr.shape[1]))}


def rpb_context(prior: Mapping[str, Any], selection: Mapping[str, Any], *, sigma: float | None = None, tail: float | None = None,
                retained: float | None = None) -> dict:
    """rex:1952 / 1997-1998: the row context of I10 (dataset id RPB_VIEW_ID, grid 64, the October RPB validation selection)."""
    region = np.asarray(prior["region"]).astype(bool)
    return {"sel": dict(selection), "ds": RPB_VIEW_ID, "grid": RPB_N, "U": prior["U"], "lam": prior["lam"], "mu": prior["mu"], "g": prior["g"],
            "region": region, "region2d": region.reshape(RPB_N, RPB_N), "sigma": prior["sigma"] if sigma is None else sigma,
            "tail": prior["tail"] if tail is None else tail, "retained": prior["retained"] if retained is None else retained}


def rpb_rows(g: Mapping[str, Any], part: str, sid: str, parent: str, regime: str, x: np.ndarray) -> tuple:
    """rex:1900-1917 (_rpb_rows): table-A / table-B rows of one RPB record over RPB_VIEWS (masks protocol_mask(view, 'poisson', parent,
    rep 0, n 64); noise field of (RPB_VIEW_ID, parent, 0))."""
    from ...revision.v2masks import mask_digest, protocol_mask
    F = _F()
    eps = F.noise_field(RPB_VIEW_ID, parent, 0, x.size)
    ra, rb = [], []
    for view in RPB_VIEWS:
        mask = protocol_mask(view, "poisson", parent, rep=0, n=RPB_N)
        digest = mask_digest(mask)
        geo = F.geometry(mask, False, g["region2d"], boundary=True)
        L = F.Layout(g["U"], g["lam"], np.flatnonzero(mask.ravel()), g=g["g"])
        ra.append(IE.table_a_row(g, part, sid, parent, regime, view, 0, digest, 0, geo, L))
        sel = g["sel"].get(view) or {}
        rb += IE.classical_rows(g, part, sid, parent, regime, view, 0, digest, L, mask, x, eps, float(sel["cov"]["reg"]), sel.get("gappy"))
    return ra, rb


def rpb_tables(g: Mapping[str, Any], data: Mapping[str, Mapping], parts: Sequence[str]) -> tuple:
    """rex:1920-1937 serially: rows of every record of the parts, sorted as rex:1934-1936."""
    ra, rb = defaultdict(list), defaultdict(list)
    for part in parts:
        Dp = data[part]
        for n in range(len(Dp["ids"])):
            x, y = rpb_rows(g, part, Dp["ids"][n], Dp["parents"][n], Dp["regimes"][n], Dp["X"][n])
            ra[part] += x
            rb[part] += y
    for part in parts:
        ra[part].sort(key=lambda r: (r[2], RPB_VIEWS.index(r[6])))
        rb[part].sort(key=lambda r: (r[2], RPB_VIEWS.index(r[5]), r[8]))
    return ra, rb


def i10_freeze(data: Mapping[str, Mapping], selection: Mapping[str, Any], *, path: str | Path | None = None, source: Any = None) -> dict:
    """rex:1940-1980: the frozen RPB calibration from the IN training split (prior) and the IN VALIDATION split only (fits of every
    target, calibration constants; no test or OOD record is read). ``selection`` = the October RPB validation selection
    (:func:`classical_selection` of classical_long task V4cls__poisson__rpb). With ``path`` (a NEW file) the rule is frozen through
    bench.rules.freeze and the prior is saved next to it (``<stem>_prior.npz``, its sha256 in the rule)."""
    absent = [v for v in RPB_VIEWS if v not in selection]
    if absent:
        raise InputAbsent("no October validation selection for the RPB views %s (classical_long task V4cls__poisson__rpb)" % absent)
    if set(data) - {"train", "validation"}:
        from ..data import PopulationError
        raise PopulationError("I10 freeze reads the IN train and validation splits only, not %s" % sorted(set(data) - {"train", "validation"}))
    pr = rpb_prior(data["train"]["X"])
    g = rpb_context(pr, selection)
    ra, rb = rpb_tables(g, data, ("validation",))
    Pv = build_panel(_rows_as_dicts(HEADER_A, ra["validation"]), _rows_as_dicts(HEADER_B, rb["validation"]), RPB_VIEWS)
    add_region_variants(Pv)
    _selection_panel(Pv, "I10 freeze", required=True)
    fits = {name: fit_target(Pv, name, RPB_FAMILY_IDX, RPB_K_SETS) for name in sorted(Pv.y)}
    cal = {}
    for name in sorted(Pv.y):
        c = calib_constants(Pv, name)
        if c:
            cal[name] = c
    frozen = {"kind": "frozen RPB calibration (in-distribution validation only; no test or OOD record read)", "views": list(RPB_VIEWS),
              "families": RPB_FAMILY_IDX, "k_sets": [[k, idx] for k, idx in RPB_K_SETS], "models": list(MODELS),
              "prior": {"fit_on": "RPB IN training split (Sample_0..1023)", "rank": pr["rank"], "s_train": pr["s_train"], "sigma": pr["sigma"],
                        "sqrt_trC_over_d": pr["sqrt_trC_over_d"], "tail": pr["tail"], "retained": pr["retained"], "outside_energy": pr["outside_energy"],
                        "region_is_all_cells": pr["region_is_all_cells"], "region_cells": int(np.asarray(pr["region"]).sum()),
                        "noise": "sigma = 0.01 x s_train (the INFO-EXT definition, F9)"},
              "selection": {v: selection[v] for v in RPB_VIEWS}, "selection_source": "classical_long V4cls__poisson__rpb (October, in-distribution validation)",
              "targets": fits, "calibration": cal, "validation_population": population(Pv.ids), "data_source": source,
              "no_K4096": "eligible interior 62^2 = 3,844 < 4,096: no K = 4,096 layout on RPB", "test_or_ood_read": False}
    out = {"prior": pr, "tables": {"A": ra["validation"], "B": rb["validation"]}}
    if path is not None:
        from ..rules import freeze, sha256_file
        p = Path(path)
        npz = p.with_name(p.stem + "_prior.npz")
        if npz.exists() or p.exists():
            raise FileExistsError(f"{p} or {npz} exists: the RPB calibration is frozen once")
        npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(npz, U=pr["U"], lam=pr["lam"], mu=pr["mu"], g=pr["g"], region=pr["region"])
        frozen["prior"]["prior_npz"] = npz.name
        frozen["prior"]["prior_npz_sha256"] = sha256_file(npz)
        fr = freeze(I10_KIND, finite(frozen), p, before="before any RPB test or OOD record is read (INFO-fix I10 score phase)")
        out.update(path=fr.path, sha256=fr.sha256, file_sha256=fr.file_sha256)
    out["frozen"] = finite(frozen)
    return out


def misspecification(st: Panel, oo: Panel, views: Sequence[str] = RPB_VIEWS) -> dict:
    """rex:2045-2050: per target present on both populations and view, mean relative L2 on OOD and on ID test and their ratio."""
    out = {}
    for name in sorted(set(st.y) & set(oo.y)):
        for j, v in enumerate(views):
            a_ = float(np.nanmean(np.sqrt(oo.y[name][:, j] / np.array([max(oo.norm2.get(s, 0.0), EPS ** 2) for s in oo.ids]))))
            b_ = float(np.nanmean(np.sqrt(st.y[name][:, j] / np.array([max(st.norm2.get(s, 0.0), EPS ** 2) for s in st.ids]))))
            out.setdefault(name, {})[v] = {"mean_rel_l2_ood": a_, "mean_rel_l2_id_test": b_, "ratio_ood_over_id": a_ / max(b_, 1e-300)}
    return out


def out_of_span(X: np.ndarray, mu: np.ndarray, U: np.ndarray) -> dict:
    """rex:2051-2060: labelled post-hoc diagnostic from the complete fields of a population (never an input of any prediction): the
    mean residual fraction outside the retained span and outside the first 256 modes."""
    k256 = min(256, U.shape[1])
    C_ = X - mu
    res_full = X - (mu + (C_ @ U) @ U.T)
    res_256 = X - (mu + (C_ @ U[:, :k256]) @ U[:, :k256].T)
    nx = np.maximum(np.linalg.norm(X, axis=1), EPS)
    return {"retained_span_modes": int(U.shape[1]), "mean_residual_fraction_retained_span": float((np.linalg.norm(res_full, axis=1) / nx).mean()),
            "mean_residual_fraction_first_256_modes": float((np.linalg.norm(res_256, axis=1) / nx).mean()),
            "label": "post hoc diagnostic: uses the complete fields of this population; never an input of any prediction"}


def i10_score(frozen: Mapping, prior: Mapping[str, Any], data: Mapping[str, Mapping], *, stored: Mapping | None = None,
              neural: Mapping[str, tuple] | None = None) -> dict:
    """rex:1993-2068 without files: tables of the ID test and OOD records with the FROZEN prior and selection, the agreement of the
    classical means with the October means (``stored`` = {"test": classical_means(..., "V4cls__poisson__rpb"), "ood": ... "__ood"}),
    the frozen fits scored on ID test and on OOD, calibration ratios, the stored RPB / RPBn network targets (``neural`` = {part:
    (oct_runs, view suffix, run prefix)}), misspecification ratios and the labelled out-of-span diagnostic."""
    from ...revision.stats import ParentResamples
    U, mu = prior["U"], prior["mu"]
    g = rpb_context(prior, frozen["selection"], sigma=frozen["prior"]["sigma"], tail=frozen["prior"]["tail"], retained=frozen["prior"]["retained"])
    ra, rb = rpb_tables(g, data, ("test", "ood"))
    panels, res = {}, {}
    out = {"targets": {}, "calibration": {}, "neural": {}, "misspecification": {}, "agreement_with_october_means": {}, "diagnostic_out_of_span": {}}
    neural = neural or {"test": ({}, "__rep0", ""), "ood": ({}, "__q0", "RPBood__")}
    for part in ("test", "ood"):
        Pn = build_panel(_rows_as_dicts(HEADER_A, ra[part]), _rows_as_dicts(HEADER_B, rb[part]), RPB_VIEWS)
        add_region_variants(Pn)
        oct_runs, suffix, prefix = neural[part]
        nn, nmiss = add_neural_test(Pn, oct_runs, "poisson", "rpb", families=RPB_FAMILIES, protocols=RPB_PROTOCOLS, view_suffix=suffix, prefix=prefix)
        panels[part] = (Pn, nn, nmiss)
        res[part] = ParentResamples(Pn.ids, Pn.regime, boot=BOOT, seed=BOOT_SEED)
        out["population_%s" % part] = population(Pn.ids)
        for v in RPB_VIEWS:
            for mine, theirs in (("cov_oct", "cov_linear"), ("gappy", "gappy_pod_ridge"), ("interp", "linear_interp_nearest_fallback")):
                vals = [float(r[12]) for r in rb[part] if r[5] == v and r[8] == mine and r[17] == "ok"]
                if stored and (v, theirs) in stored[part] and vals:
                    m_, s_ = float(np.mean(vals)), stored[part][(v, theirs)]
                    out["agreement_with_october_means"]["%s|%s|%s" % (part, v, mine)] = {"rex": m_, "stored": s_, "rel_diff": abs(m_ - s_) / max(abs(s_), EPS)}
    ag = [x["rel_diff"] for x in out["agreement_with_october_means"].values()]
    out["agreement_worst_rel_diff"] = max(ag) if ag else None
    for name, fit in frozen["targets"].items():
        for part in ("test", "ood"):
            Pn = panels[part][0]
            if name in Pn.y:
                out["targets"].setdefault(name, {})[part] = score_target(Pn, name, fit, res[part], RPB_FAMILY_IDX, RPB_K_SETS)
    for name, cal in frozen["calibration"].items():
        for part in ("test", "ood"):
            Pn = panels[part][0]
            if name.split("@")[0] in Pn.classical_eval:
                out["calibration"].setdefault(name, {})[part] = calib_score(Pn, name, cal, RPB_FAMILY_IDX)
    for part in ("test", "ood"):
        Pn, nn, nmiss = panels[part]
        for name in nn:
            out["neural"].setdefault(name, {})[part] = {"layout": layout_means(Pn, name), "within_layout_cross_parent": within_layout(Pn, name),
                                                        "concordance": concordance_block(Pn, name, res[part], RPB_K_SETS),
                                                        "prediction_models": "absent: no validation predictions of the RPB networks (needs replays)"}
        out["neural_missing_%s" % part] = nmiss
    out["misspecification"] = misspecification(panels["test"][0], panels["ood"][0])
    for part in ("test", "ood"):
        out["diagnostic_out_of_span"][part] = out_of_span(data[part]["X"], mu, U)
    out["reading"] = ("the posterior risk depends on the layout only: ID test and OOD records with the same layouts get the same predicted risk; "
                      "the OOD calibration ratio and the OOD within-parent R^2 of the ID-validation fits measure the prior misspecification")
    rows = []
    for name, parts in sorted(out["calibration"].items()):
        for part, sc in parts.items():
            for v, d in sc["per_layout"].items():
                rows.append([name, part, v, d["test_ratio"], d["over_layout_c"], d["over_pooled_c"]])
    out["calibration_rows"] = rows
    out["tables"] = {"A": dict(ra), "B": dict(rb)}
    return out


# ---------------------------------------------------------------------------------------------------------------- readers
STORED_FILES = {"I1": ("proxy_vs_achieved.csv", "classical_vs_proxy.csv", "defect_reproduction.csv", "rank_correlations.json", "checks.json",
                       "missing.json", "receipt.json"),
                "I2": ("train_deploy.csv.gz", "train_deploy.json", "counts.json", "checks.json", "missing.json", "matrices.csv", "receipt.json"),
                "I3": ("analysis.json", "summary.csv", "comparators.csv", "self_check.json", "receipt.json"),
                "I4": ("noise.csv", "units.csv", "geometry_physical.csv", "domains.csv", "ledger.json", "receipt.json"),
                "I5": ("analysis.json", "summary.csv", "receipt.json"),
                "I8": ("freeze/frozen_calibration.json", "score/scores.json", "score/summary.csv", "score/receipt.json"),
                "I10": ("freeze/frozen_rpb_calibration.json", "freeze/rpb_prior.npz", "score/analysis.json", "score/calibration.csv", "score/receipt.json")}


def read_info_fix(root: str | Path, step: str, tag: str = "main") -> dict:
    """The stored outputs of an info_fix step (``<root>/info_fix/<step>/<tag>/...`` under the expansion results root, or a step folder
    itself): parsed JSON / CSV contents, sha256 of every file, and the labels (cohort x5, the step's fixes). Read only."""
    from ..rules import sha256_file
    if step not in STORED_FILES:
        raise KeyError(f"unknown info_fix step {step!r}; stored steps: {sorted(STORED_FILES)}")
    base = Path(root)
    d = base / "info_fix" / step / tag if (base / "info_fix").is_dir() else base
    if not d.is_dir():
        raise InputAbsent(f"{d}: no stored info_fix {step} output")
    files, content = {}, {}
    for name in STORED_FILES[step]:
        p = d / name
        if not p.exists():
            files[name] = {"absent": True}
            continue
        files[name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
        if name.endswith(".json"):
            content[name] = json.loads(p.read_text(encoding="utf-8"))
        elif name.endswith((".csv", ".csv.gz")):
            content[name] = read_csv(p)
    return {"step": step, "tag": tag, "dir": str(d), "files": files, "content": content,
            "labels": {**LABELS, "study": "X5-INFO-%s" % step, "step_fixes": {f: FIX_TEXT[f] for f in FIXES.get(step, [])}}}


# ---------------------------------------------------------------------------------------------------------------- entry
def _oct_paths(config: Mapping[str, Any], names: Sequence[str]) -> list:
    """Per-record files: config["per_record"] (explicit paths) or config["oct_results"] (the October results root) + the rex names."""
    if config.get("per_record"):
        return [Path(p) for p in config["per_record"]]
    if config.get("oct_results"):
        return [Path(config["oct_results"]) / n for n in names]
    raise InputAbsent("give per_record (paths) or oct_results (the root holding part-A/update_20261021/per_record/...)")


def _tables(root: str | Path, part: str, slices: Sequence = SLICES) -> dict:
    return {(p, e): read_csv(IE.table_path(root, "A", p, e, part)) for p, e, _ in slices if IE.table_path(root, "A", p, e, part).exists()}


def run(config: Mapping[str, Any]) -> dict[str, Any]:
    """Analysis entry (key ``info_fix``); config["step"]:
      I1    {"rev_info": rev_info_v1 dir, "rino": rev_rino_v1 dir (optional), "repo": repository with results/revision_october}
      I2    {"info_ext": rev_info_ext_v1 dir, "per_record": [v2eval7 part A, part B] | "oct_results": root}
      I3    {"rino": rev_rino_v1 dir, "per_record" | "oct_results", "stored": rev_rino_v1/analysis.json (optional)}
      I4    {"rev_info": dir, "info_ext": dir}: noise ledger, geometry in physical units, domains
      I5    {"info_ext", "per_record" | "oct_results", "rino" (optional), "i6", "i7" (optional roots)}
      I8    {"phase": "freeze", "info_ext", "frozen": NEW file, "i6", "i7"} | {"phase": "score", "frozen", "info_ext", "per_record" |
            "oct_results", "rino", "sha" (optional expected rule sha256)}
      I10   {"phase": "freeze", "rpb_store" | "rpb_raw", "repo", "frozen": NEW file} | {"phase": "score", "frozen", "rpb_store" | "rpb_raw",
            "repo", "per_record" (v2eval7) + "per_record_ood" (rpbood) | "oct_results"}
      read  {"root", "stored_step": "I1" ... "I10", "tag"}: the stored outputs of a step
    I6 / I7 (replays of October checkpoints / REV-RINO maps) are not ported and raise Unavailable."""
    step = config.get("step")
    out: dict[str, Any] = {"analysis": "info_fix", "step": step, "labels": LABELS, "fixes": FIXES.get(str(step), []), "sources": SOURCES}
    if step in ("I6", "I7"):
        raise Unavailable(f"info_fix {step}: replays of October checkpoints / REV-RINO maps are not ported (campaign bridge only: rex.info_fix {step})")
    if step == "read":
        out["stored"] = read_info_fix(config["root"], config["stored_step"], config.get("tag", "main"))
        return out
    if step == "I1":
        rows_cls, cls_files = read_public("classical_long", config.get("repo"))
        runs, run_files = read_public("runs_long", config.get("repo"))
        rev = {(p, e): json.loads(require(Path(config["rev_info"]) / ("%s_%s.json" % (p, e)), "REV-INFO proxy record").read_text()) for p, e, _ in SLICES}
        rino, rfiles = {}, []
        if config.get("rino"):
            for ds in RINO_DATASETS:
                err, _, files = rino_records(rino_files(config["rino"], ds))
                rino[ds] = err
                rfiles += files
        out.update(finite(i1_join(rows_cls, runs, rev, rino)))
        out["inputs"] = cls_files + run_files + rfiles
        return out
    if step == "I2":
        skipped: dict = {}
        oct_runs = read_oct(tuple("%s__%s__%s__" % (c, p, e) for p, e, _ in SLICES for c in ("V4C", "P4")), _oct_paths(config, OCT_V2EVAL7), skipped=skipped)
        res = i2_matrices(oct_runs, _tables(config["info_ext"], "test"))
        out.update(finite(res))
        out["skipped_empty_errors"] = skipped
        return out
    if step == "I3":
        paths = _oct_paths(config, OCT_V2EVAL7)
        stored = json.loads(Path(config["stored"]).read_text()) if config.get("stored") and Path(config["stored"]).exists() else {}
        out["datasets"] = {}
        for ds, (pde, ell) in RINO_DATASETS.items():
            files = rino_files(config["rino"], ds)
            if not files:
                out["datasets"][ds] = {"missing": True, "reason": "no RINO per-record files"}
                continue
            err, reg, receipts = rino_records(files)
            oct_runs = read_oct(("V4C__%s__%s__" % (pde, ell), "P4__%s__%s__" % (pde, ell), "P5__%s__%s__" % (pde, ell)), paths)
            out["datasets"][ds] = finite(i3_dataset(ds, err, reg, oct_runs, stored=stored))
            out["datasets"][ds]["inputs"] = receipts
        return out
    if step == "I4":
        fitp = Path(config["info_ext"]) / "fit.json"
        fit = json.loads(fitp.read_text()) if fitp.exists() else {}
        noise, geo = [], []
        for pde, ell, label in SLICES:
            js = json.loads(require(Path(config["rev_info"]) / ("%s_%s.json" % (pde, ell)), "REV-INFO slice record").read_text())
            sj = json.loads(require(Path(config["info_ext"]) / ("slice_%s_%s.json" % (pde, ell)), "INFO-EXT slice record").read_text())
            noise.append(noise_ledger_row(label, js, sj, fit))
            for part in ("validation", "test"):
                A = IE.table_path(config["info_ext"], "A", pde, ell, part)
                if A.exists():
                    geo += geometry_physical_rows(label, part, read_csv(A))
        out.update(finite({"noise_header": NOISE_HEADER, "noise": noise, "geometry_header": GEOMETRY_HEADER, "geometry": geo, "domains": DOMAINS,
                           "definitions": NOISE_DEFINITIONS}))
        return out
    if step == "I5":
        oct_runs = read_oct(tuple("%s__%s__%s__" % (c, p, e) for p, e, _ in SLICES for c in ("V4C", "P4")), _oct_paths(config, OCT_V2EVAL7))
        out["slices"], out["summary"] = {}, []
        for pde, ell, label in SLICES:
            A, B = info_ext_tables(config["info_ext"], pde, ell, "test")
            ds = rino_ds(pde, ell)
            rino = rino_records(rino_files(config["rino"], ds)) if (ds and config.get("rino")) else None
            Pt, miss, _ = evaluation_panel(read_csv(require(A, "table A")), read_csv(require(B, "table B")), pde, ell, oct_runs=oct_runs, rino=rino,
                                           sources=[file_entry(A), file_entry(B)])
            block, summ = i5_slice(Pt, pde, ell, label, missing=miss,
                                   roots={"info_ext_root": config["info_ext"], "i6_root": config.get("i6"), "i7_root": config.get("i7")})
            out["slices"][label] = finite(block)
            out["summary"] += finite(summ)
            out.setdefault("nonfinite", {})[label] = Pt.nonfinite()
        return out
    if step == "I8":
        phase = config.get("phase", "freeze")
        if phase == "freeze":
            panels, inputs = {}, []
            for pde, ell, label in SLICES:
                A, B = info_ext_tables(config["info_ext"], pde, ell, "validation")
                Pv = build_panel_files(A, B)
                add_region_variants(Pv)
                _, srcs = i8_validation_targets(Pv, pde, ell, info_ext_root=config["info_ext"], i6_root=config.get("i6"), i7_root=config.get("i7"))
                panels[label] = Pv
                inputs += Pv.sources + srcs
            if not config.get("frozen"):
                raise ValueError("I8 freeze writes the frozen rule: give 'frozen' (a NEW file)")
            fz = i8_freeze(panels, path=config["frozen"], inputs=inputs)
            out.update(frozen_path=fz["path"], rule_sha256=fz["sha256"], file_sha256=fz["file_sha256"],
                       targets={k: len(v["targets"]) for k, v in fz["frozen"]["slices"].items()})
            return out
        frozen, meta = read_frozen(config["frozen"], kind=I8_KIND, sha=config.get("sha"))
        oct_runs = read_oct(tuple("%s__%s__%s__" % (c, p, e) for p, e, _ in SLICES for c in ("V4C", "P4")), _oct_paths(config, OCT_V2EVAL7))
        panels_t = {}
        for pde, ell, label in SLICES:
            if label not in frozen["slices"]:
                continue
            A, B = info_ext_tables(config["info_ext"], pde, ell, "test")
            ds = rino_ds(pde, ell)
            rino = rino_records(rino_files(config["rino"], ds)) if (ds and config.get("rino")) else None
            panels_t[label] = evaluation_panel(read_csv(require(A, "table A")), read_csv(require(B, "table B")), pde, ell, oct_runs=oct_runs, rino=rino)[0]
        sc, rows = i8_score(frozen, panels_t)
        out.update(finite({"frozen": meta, **sc, "summary_header": I8_SUMMARY_HEADER, "summary": rows}))
        return out
    if step == "I10":
        phase = config.get("phase", "freeze")
        rows_cls, cls_files = read_public("classical_long", config.get("repo"))
        if phase == "freeze":
            data, source = load_rpb(config.get("rpb_store"), config.get("rpb_raw"), splits=("train", "validation"))
            sel = classical_selection(rows_cls, RPB_DS, "V4cls__poisson__rpb")
            if not config.get("frozen"):
                raise ValueError("I10 freeze writes the frozen rule: give 'frozen' (a NEW file)")
            fz = i10_freeze(data, sel, path=config["frozen"], source=source)
            out.update(frozen_path=fz["path"], rule_sha256=fz["sha256"], file_sha256=fz["file_sha256"], targets=len(fz["frozen"]["targets"]))
            return out
        frozen, meta = read_frozen(config["frozen"], kind=I10_KIND, sha=config.get("sha"))
        npz = Path(config["frozen"]).with_name(Path(config["frozen"]).stem + "_prior.npz")
        from ..rules import sha256_file
        if meta["format"] == "bench" and sha256_file(require(npz, "I10 RPB prior")) != frozen["prior"]["prior_npz_sha256"]:
            raise RuntimeError("the RPB prior changed since the freeze")
        if meta["format"] != "bench":
            npz = require(Path(config["frozen"]).with_name("rpb_prior.npz"), "I10 RPB prior (rex)")
            if sha256_file(npz) != frozen["prior"]["prior_npz_sha256"]:
                raise RuntimeError("rpb_prior.npz changed since the freeze")
        with np.load(npz, allow_pickle=False) as z:
            prior = {"U": z["U"], "lam": z["lam"], "mu": z["mu"], "g": z["g"], "region": z["region"].astype(bool),
                     "sigma": frozen["prior"]["sigma"], "tail": frozen["prior"]["tail"], "retained": frozen["prior"]["retained"]}
        data, source = load_rpb(config.get("rpb_store"), config.get("rpb_raw"), splits=("train", "test", "ood"))
        stored = {"test": classical_means(rows_cls, RPB_DS, "V4cls__poisson__rpb"), "ood": classical_means(rows_cls, RPB_DS, "V4cls__poisson__rpb__ood")}
        if config.get("per_record") or config.get("oct_results"):
            p_v2 = _oct_paths(config, OCT_V2EVAL7)
            p_ood = [Path(p) for p in config["per_record_ood"]] if config.get("per_record_ood") else [Path(config["oct_results"]) / n for n in OCT_RPBOOD]
            neural = {"test": (read_oct(("RPB__poisson__rpb__", "RPBn__poisson__rpb__"), p_v2), "__rep0", ""),
                      "ood": (read_oct(("RPBood__",), p_ood), "__q0", "RPBood__")}
        else:
            neural = None
        sc = i10_score(frozen, prior, data, stored=stored, neural=neural)
        sc.pop("tables")
        out.update(finite({"frozen": meta, "data_source": source, **sc}))
        return out
    raise ValueError(f"unknown info_fix step {step!r}; steps: I1, I2, I3, I4, I5, I8, I10, read (I6 / I7: bridge only)")


__all__ = ["AUDIT_COUNTS", "AUDIT_NOISE_RATIO", "AUDIT_PR", "AUDIT_RHO", "BOOT", "BOOT_SEED", "CLASSICAL_VS_PROXY_HEADER", "COHORT", "DEFECT_HEADER",
           "DOMAINS", "FAMILIES", "FIXES", "FIX_TEXT", "GEOMETRY_HEADER", "I10_KIND", "I5_SUMMARY_HEADER", "I8_KIND", "I8_SUMMARY_HEADER", "InputAbsent",
           "LABELS", "LINEAR", "MATRICES_HEADER", "METHOD_OF_TOKEN", "NOISE_DEFINITIONS", "NOISE_HEADER", "OCT_RPBOOD", "OCT_V2EVAL7", "RINO_DATASETS",
           "RPB_COUNTS", "RPB_DS", "RPB_FAMILIES", "RPB_FAMILY_IDX", "RPB_K_SETS", "RPB_N", "RPB_PROTOCOLS", "RPB_VIEWS", "RPB_VIEW_ID", "RUN_TOKEN",
           "SOURCES", "SOURCE_PROTOCOLS", "add_neural_test", "add_region_variants", "add_rino_test", "build_panel",
           "build_panel_files", "calib_constants", "calib_score", "calibration", "classical_means", "classical_selection", "concordance_block",
           "count_matrices", "demean_by", "design", "file_entry", "finite", "fit_target", "geometry_physical_rows", "i10_freeze", "i10_score",
           "i1_join", "i2_matrices", "i3_dataset", "i5_slice", "i6_runs", "i7_configs", "i8_freeze", "i8_freeze_block", "i8_score",
           "i8_score_file", "i8_validation_targets", "info_ext_tables", "layout_means", "learned_means", "load_rpb", "method_of_token",
           "misspecification", "noise_ledger_row", "out_of_span", "parse_run_fixed", "population", "rankdata", "read_csv", "read_frozen",
           "read_info_fix", "read_oct", "read_public", "recipe_of_fixed", "ring_max_abs", "rino_ds", "rino_files", "rino_records", "risk_of",
           "rpb_context", "rpb_prior", "rpb_rows", "rpb_tables", "run", "run_id", "run_token", "score_target", "seed_mean3", "spearman_exact",
           "stack", "evaluation_panel", "validation_status", "within_layout"]
