"""STATIC-5 of the expansion cohort x5-20261110 (component A13, part STATIC-5): slot plan, coverage statuses, the frozen named
comparisons, the admission of labelled adaptations and the aggregation (tier P port of ``rex.static5``; the campaign froze the
rules on 2026-11-10 07:20Z and the aggregate on 2026-11-13, so the port follows the frozen code).

Source (own code, read only; ported verbatim: same arithmetic, constants, seeds, defaults, tie rules and refusals)::

  rex/static5.py  sha256 a2d1d23bba6b9d52a71666aa89c11b19424fe321244b5207e82b81871c904736  (1,864 lines; the module the final
                  aggregate 20261113T032817Z_adm1 ran, "rex.static5 a2d1d23b" in STATE.md)
    constants, settings, notes, expectations, known pathologies    lines 58-191
    protocol, own_views                                            194-203
    slot plan (_src, _sources, plan)                               316-391
    named_comparisons                                              394-415
    coverage (_recipe_check ... coverage)                          419-653, 924-1105
    admissions (paths, _verdict_record, adapted_comparisons, adapted_frozen_document, _check_adapted_frozen, admissions,
                _adapted_families, _admission_conflicts, _admitted_run, _cover_admitted)   661-944
    frozen_document, freeze, _check_frozen                         1109-1197
    aggregate (_score_block, _rino_blocks, _load_published, _regime_from_sid, detect, _paired, _stats, aggregate)  1201-1830

Deliberate differences (none changes a status, a selection, a number or an order):
  * Roots are arguments (:class:`Roots`, or :meth:`Roots.from_env`), never the ``rex.paths`` defaults. The campaign's
    ``P.OCT_ROOT``, ``P.OCT_IMPORT``, ``P.ST5_ROOT``, ``P.REB_RESULTS``, ``P.RESULTS`` and ``P.REB_ROOT`` become
    ``roots.oct_root`` ... ``roots.reb_root``. Paths recorded inside stored JSON files (coverage rows, admission records) are
    absolute cluster paths; ``remap`` {recorded prefix: local prefix} rewrites them when the files are read elsewhere.
  * Nothing is written by :func:`coverage` or :func:`aggregate`: they return the records and tables; :func:`write_coverage` /
    :func:`write_aggregate` write them once into a NEW directory (the rex ``<stamp>`` directory and ``latest.live.json``
    pointers are not reproduced). :func:`freeze` writes the frozen file once under the given results root, as rex did.
  * Environment records carry no hostname, job id or partition (privacy); the ``account`` column of the coverage table is
    filled by an optional ``account_of(path)`` callable (default: empty), and the note texts a1 / q2 name the accounts by role
    ("first account", "third account") instead of their user names. The note codes are unchanged.
  * ``admit`` (the one-time PI admission step that wrote ``frozen_static5_named_adapted_rino.json`` and
    ``admission/admit_rino.json``) is not ported: the bench reads and checks admission records (:func:`admissions`) and builds
    the adapted family (:func:`adapted_comparisons`, :func:`adapted_frozen_document`) to verify them.
  * :func:`compare_named` is the ``arm_vectors`` / ``compare`` closure pair of ``aggregate`` lifted to a function so that the
    named comparisons can also be recomputed from the stored per-record export (:func:`recompute_named`, the STATIC-5 part of
    receipt R04); ``aggregate`` calls it with exactly the closure's inputs.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from ..catalog import Unavailable
from ..rules import sha256_file, utc, write_once_json

SOURCE = {"file": "rex/static5.py", "sha256": "a2d1d23bba6b9d52a71666aa89c11b19424fe321244b5207e82b81871c904736",
          "lines": "58-1830 (CLI 1834-1864 not ported)", "cohort": "x5-20261110"}
STUDY = "static5"
COHORT = "x5-20261110"
FROZEN_NAME = "frozen_static5_named.json"
FROZEN_SCHEMA = "rex.static5.frozen/1"
COVERAGE_SCHEMA = "rex.static5.coverage/1"
AGGREGATE_SCHEMA = "rex.static5.aggregate/1"

SEEDS = (1101, 1102, 1103)
VIEWS_V2 = ("U256", "C256", "L256", "U1024", "C1024", "L1024", "G256")
VIEWS_RPB = ("U256", "C256", "U1024", "C1024", "G256")     # 64^2 Dirichlet: 3,844 eligible cells; no L256 / L1024, no K4096
LABEL_SUFFIX = {"test": "__rep0", "ood": "__q0"}
BOOT = 10000
BOOT_SEED = 20261110
CI_LEVEL = 0.95
ADMITTED = "ADAPTATION-ADMITTED"                            # slot of a method that is not qualified but has a PI admission record
STATUSES = ("REUSE", "REUSE-WITH-CAVEAT", "UNQUALIFIED", "MISSING", "NEW-X5S", "PENDING", ADMITTED)
USABLE = ("REUSE", "REUSE-WITH-CAVEAT", "NEW-X5S")          # statuses that may enter a named comparison of the base family
ADMISSION_SCHEMA = "rex.static5.admission/1"
ADAPTED_SCHEMA = "rex.static5.frozen_adapted/1"
ADAPT_SUFFIX = "_adapt"                                     # admitted arm <METHOD>_adapt|<policy>: never the base arm name
ADM_COLS = ("admission", "decision", "adaptation_label", "verdict")   # appended to the output tables only when an admission exists
DECISION_RE = re.compile(r"[A-Z]{1,3}-\d{4}")
RINO_COHORTS = ("REV-RINO", "X5-RINO", "X5B-RINO")          # RINO runs are read from per-record CSV files, not from run directories
ADMITTABLE = {
    "rino": {"method": "RINO", "settings": ("PM", "PR", "DM", "DR"),
             "source": "rex.rino_qual x5b (v2 dictionary): per_record_<tid>.csv.gz located by the verdict's per_record_glob, done/<tid>.json "
                       "as the completion marker, train_<tid>.json for the map digest; a reuse_<tid>.json note of x5b (configuration "
                       "identical to rev_rino_v1 R1) makes the rev_rino_v1 run the admitted source of that slot",
             "uncovered": "no RINO code for RPB (64^2, MXR2_K256; stageA.md section 2b, open)",
             "verdict": ("stageA_rino", "r7", "v2", "verdict.json")},
}
OCT_COHORTS = ("V4C", "P4", "P5", "RPB", "RPBn")            # October cohorts (published per-record files exist for them)
INVARIANCE_TOL = 1e-9                                       # input-independent output: identical per-record errors on all views
NEAR_CONSTANT_REL = 1e-3                                    # near-constant output: relative spread of the view means

SETTINGS = (
    {"key": "PM", "name": "V2 Poisson medium", "pde": "poisson", "ell": "ell009", "dataset_id": "v2_poisson_ell009_ref128",
     "x5": "poisson__ell009", "rino": None, "classical": {"test": "V4cls__poisson__ell009"}, "splits": ("test",),
     "views": VIEWS_V2, "n": {"test": 1800}, "stratified": True},
    {"key": "PR", "name": "V2 Poisson rough", "pde": "poisson", "ell": "ell0025", "dataset_id": "v2_poisson_ell0025_ref128",
     "x5": "poisson__ell0025", "rino": "poisson_rough", "classical": {"test": "V4cls__poisson__ell0025"}, "splits": ("test",),
     "views": VIEWS_V2, "n": {"test": 1800}, "stratified": True},
    {"key": "DM", "name": "V2 Darcy medium", "pde": "darcy", "ell": "ell009", "dataset_id": "v2_darcy_ell009_ref128",
     "x5": "darcy__ell009", "rino": None, "classical": {"test": "V4cls__darcy__ell009"}, "splits": ("test",),
     "views": VIEWS_V2, "n": {"test": 1800}, "stratified": True},
    {"key": "DR", "name": "V2 Darcy rough", "pde": "darcy", "ell": "ell0025", "dataset_id": "v2_darcy_ell0025_ref128",
     "x5": "darcy__ell0025", "rino": "darcy_rough", "classical": {"test": "V4cls__darcy__ell0025"}, "splits": ("test",),
     "views": VIEWS_V2, "n": {"test": 1800}, "stratified": True},
    {"key": "RPB", "name": "external RPB Poisson 64^2 (authors' split)", "pde": "poisson", "ell": "rpb",
     "dataset_id": "v2_poisson_rpb_ref128", "x5": "poisson__rpb", "rino": None,
     "classical": {"test": "V4cls__poisson__rpb", "ood": "V4cls__poisson__rpb__ood"}, "splits": ("test", "ood"),
     "views": VIEWS_RPB, "n": {"test": 256, "ood": 256}, "stratified": False},
)
SETTING = {s["key"]: s for s in SETTINGS}
EXPECTED_N = {(s["key"], sp): n for s in SETTINGS for sp, n in s["n"].items()}
METHODS = ("FNO", "CNO", "Voronoi-CNN", "Senseiver", "RINO")
POLICIES = ("U256", "MIX")
# Prespecified method pairs (a - b at the same policy, view and split): every learned method against FNO, and RINO against
# Voronoi-CNN (the REV-RINO comparator design). No other pair is ever computed.
PAIRS = (("CNO", "FNO"), ("Voronoi-CNN", "FNO"), ("Senseiver", "FNO"), ("RINO", "FNO"), ("RINO", "Voronoi-CNN"))
# Stage D FNO 2x2 (zero / nearest fill x U256 / mixed exposure); the zero-fill arms are the STATIC-5 FNO cells.
FNO2X2 = (
    ("fill_at_U256", ((1, "FNO-nearest|U256"), (-1, "FNO|U256"))),
    ("fill_at_MIX", ((1, "FNO-nearest|MIX"), (-1, "FNO|MIX"))),
    ("exposure_at_zero_fill", ((1, "FNO|MIX"), (-1, "FNO|U256"))),
    ("exposure_at_nearest_fill", ((1, "FNO-nearest|MIX"), (-1, "FNO-nearest|U256"))),
    ("interaction", ((1, "FNO-nearest|MIX"), (-1, "FNO|MIX"), (-1, "FNO-nearest|U256"), (1, "FNO|U256"))),
)
CLASSICAL = (("covariance", "cov_linear"), ("gappy_pod", "gappy_pod_ridge"), ("interpolation", "linear_interp_nearest_fallback"),
             ("train_mean", "train_mean"))
PUBLISHED = {"v2eval7": "assets/oct_results/part-A/update_20261021/per_record/v2eval7.csv.gz",
             "rpbood": "assets/oct_results/part-A/update_20261021/per_record/rpbood.csv.gz"}

# Note codes of scouting/static5_inventory.md section 3.1 (short form; the inventory has the evidence). a1 / q2: account user
# names replaced by their roles (privacy); the codes and every other text are those of rex/static5.py:133-156.
NOTES = {
    "f1": "frozen P4 FNO unusable here (collapse / training-mean predictor); V4C n3 is the current FNO",
    "c1": "CNO replays need the campaign adapter rev8k/cno_up.py (no CNO code in the public package)",
    "c2": "DR CNO: V4 screen dev curves oscillated 0.105-0.242; formal runs trained",
    "c3": "DM CNO exists only as frozen P5 (no normaliser, lr 3e-4): U256 s1101/s1103 diverge; MXR3 s1102 near-constant;"
          " MXR3 s1101/s1103 worse than the training mean; superseded by X5S",
    "c4": "V4C n1 is the normaliser version; P5 frozen and N6 are historical contrasts",
    "v1": "Voronoi-CNN on V2 has only the frozen V2 recipe (P4, no normaliser)",
    "a1": "trained on the third account before 10-09; read-only verified copy on the first account (import root)",
    "s1": "Senseiver alias: method field senseiver_v2, October run-id token senseiver",
    "s2": "PM Senseiver under-trained on the V4 screen (validation still falling at 20k updates)",
    "s3": "DR Senseiver MXR3 s1101: identical per-view statistics on all 7 test and 7 confirmation views (input-independent)",
    "s4": "senseiver_v2 evaluations must reuse the parent's frozen training statistics (release 28)",
    "q1": "RINO = own reimplementation, adaptation with a fidelity gap (B0.2 R2/P1-6); R1 = smallest frozen recipe",
    "q2": "RINO s1102/s1103 computed on the second account, merged into the first account (D-0161)",
    "q3": "admitted labelled adaptation (PI admission record results/static5/admission/admit_<method>.json): arm <METHOD>_adapt, "
          "separate rows with the label and the Stage A verdict, its own comparison family, never pooled with qualified methods",
    "q4": "x5b reuse note: this configuration is identical to rev_rino_v1 R1, so the rev_rino_v1 run is the admitted source",
    "r1": "RPB recipe transferred from V2 without an RPB screen; 1,024 records (32k / 64k updates vs 281k / 562k on V2)",
    "r2": "RPBn = post-hoc normaliser control after the frozen RPB Voronoi failed 9/9 (sustained_large_gradient)",
    "r3": "runs_long grid column says 128 for RPB; the grid is 64^2",
    "x5": "new X5S run: recipe screened on validation only (E-0005, tools/x5_choose_st5.py)",
    "e6": "X5F nearest-fill arm: zero-fill task + fill_input nearest, same recipe / init group / seed (E-0006)",
}
EXPECT = {
    "V4C-FNO": {"lr": 0.0003, "batch_size": 8, "epochs": 250, "v4_norm": "train_scalar"},
    "V4C-CNO": {"lr": 0.0001, "batch_size": 4, "epochs": 250, "v4_norm": "train_scalar"},
    "V4C-SNS-PM": {"lr": 0.0001, "batch_size": 4, "epochs": 250, "v4_norm": "train_scalar"},
    "V4C-SNS-DR": {"lr": 0.0001, "batch_size": 4, "epochs": 250, "v4_norm": "train_scalar", "v4_loss": "nmse"},
    "P4-VOR": {"lr": 0.0001, "batch_size": 4, "epochs": 250},
    "P5-CNO-DM": {"lr": 0.0003, "batch_size": 4, "epochs": 250},
    "RPB-FNO": {"lr": 0.0003, "batch_size": 8, "epochs": 250, "v4_norm": "train_scalar"},
    "RPBn-VOR": {"lr": 0.0001, "batch_size": 4, "epochs": 250, "v4_norm": "train_scalar"},
    "X5F": {"fill_input": "nearest"},
}
RECIPE_KEYS = ("method", "protocol", "seed", "dataset_id", "grid", "lr", "batch_size", "epochs", "v4_norm", "v4_loss", "v4_variant",
               "fill_input", "input_representation", "n_train", "records_per_epoch", "max_attempts", "parent_run_id", "init_group",
               "recipe", "adapter", "cohort", "x5_choice", "x5_variant", "x5_screen", "selection")
KNOWN_PATHOLOGIES = (
    {"run_id": "V4C__darcy__ell0025__senseiver__MXR3_K256__s1101", "role": "STATIC-5 cell (DR Senseiver MIX s1101)",
     "expected": ["input_independent_output"], "record": "mean/median/p90/max 0.118917/0.111608/0.215868/0.528085 on all 7 views"},
    {"run_id": "P5__darcy__ell009__cno_classic__MXR3_K256__s1102", "role": "UNQUALIFIED history (DM CNO)",
     "expected": ["near_constant_output", "own_view_worse_than_training_mean"], "record": "view means 0.25702-0.25709"},
    {"run_id": "P5__darcy__ell009__cno_classic__MXR3_K256__s1101", "role": "UNQUALIFIED history (DM CNO)",
     "expected": ["own_view_worse_than_training_mean"], "record": "view means 0.6437-0.6567: view-dependent, not constant"},
    {"run_id": "P5__darcy__ell009__cno_classic__U256__s1101", "role": "UNQUALIFIED history (DM CNO)",
     "expected": ["own_view_error_at_least_1"], "record": "U256 2.6956"},
    {"run_id": "P5__darcy__ell009__cno_classic__U256__s1103", "role": "UNQUALIFIED history (DM CNO)",
     "expected": ["own_view_error_at_least_1"], "record": "U256 2.1143"},
)
COV_COLS = ("slot_id", "kind", "setting", "method", "policy", "protocol", "seed", "status", "run_state", "cohort", "run_id", "account",
            "root", "recipe_version", "recipe_check", "notes", "reason", "history", "run_dir_exists", "completion_status",
            "ckpt_present", "ckpt_bytes", "ckpt_sha256", "ckpt_check", "receipt_check", "v2eval7_present", "v2eval7_valid",
            "ood_run_id", "ood_state", "ood_present", "ood_valid", "ood_parent_check", "queue_state", "zero_partner", "hf_weights",
            "files")
NAMED_COLS = ("comparison_id", "block", "setting", "split", "view", "label", "terms", "status", "n", "n_nonfinite",
              "mean_a", "mean_b", "mean_diff", "ci95_lo", "ci95_hi", "median_diff", "share_b_better",
              "ci_excludes_0", "seed_diffs", "seed_sd_of_diffs", "seeds_agreeing_in_sign")


class RootMissing(Unavailable):
    """A campaign root needed by this step is not configured (argument or environment variable)."""


# ---------------------------------------------------------------------------------------------------------------- roots
ENV = {"oct_root": "PDEOBS_BENCH_OCT_ROOT", "oct_import": "PDEOBS_BENCH_OCT_IMPORT", "st5_root": "PDEOBS_BENCH_ST5_ROOT",
       "reb_results": "PDEOBS_BENCH_REB_RESULTS", "results": "PDEOBS_BENCH_REX_RESULTS", "reb_root": "PDEOBS_BENCH_REB_ROOT"}


@dataclass(frozen=True)
class Roots:
    """The read-only inputs of STATIC-5 (rex.paths names in brackets):
    oct_root [OCT_ROOT] October campaign root (runs/<id>/, V4cls__* classical tasks, RPBood__* OOD runs);
    oct_import [OCT_IMPORT] read-only import copy of the October root (Darcy P4 / P5 runs);
    st5_root [ST5_ROOT] STATIC-5 training root (runs/X5S__*, X5F__*, E2ev__rpbood__*, queue/);
    reb_results [REB_RESULTS] follow-up results (rev_rino_v1/<ds>/);
    results [RESULTS] expansion results (static5/, stageA_rino/);
    reb_root [REB_ROOT] follow-up root (assets/oct_results/... published per-record files)."""

    oct_root: Path | None = None
    oct_import: Path | None = None
    st5_root: Path | None = None
    reb_results: Path | None = None
    results: Path | None = None
    reb_root: Path | None = None
    remap: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def from_env(cls, **override: Any) -> "Roots":
        kw = {k: (Path(os.environ[v]) if os.environ.get(v) else None) for k, v in ENV.items()}
        kw.update({k: (Path(v) if v is not None and k != "remap" else v) for k, v in override.items()})
        return cls(**kw)

    def need(self, name: str) -> Path:
        p = getattr(self, name)
        if p is None:
            raise RootMissing(f"STATIC-5: the {name} root is not configured (argument or {ENV.get(name, name)})")
        return Path(p)

    def opt(self, name: str) -> Path:
        """A root that may be absent: a path that does not exist (every presence check then says absent)."""
        p = getattr(self, name)
        return Path(p) if p is not None else Path("/nonexistent-root-%s" % name)

    def path(self, recorded: Any) -> Path:
        """A path recorded in a stored file, with the first matching ``remap`` prefix replaced."""
        s = str(recorded or "")
        for a, b in sorted(self.remap.items(), key=lambda kv: -len(kv[0])):
            if s.startswith(a):
                return Path(b + s[len(a):])
        return Path(s)


def _sha256(path, chunk: int = 1 << 22) -> str:
    return sha256_file(path)


def _rj(path):
    """JSON of a file, None if absent, {"_unreadable": reason} if it cannot be parsed."""
    path = Path(path)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as e:
        return {"_unreadable": "%s: %s" % (type(e).__name__, str(e)[:200])}


def _code_version() -> dict:
    return {"module": "pdeobs.bench.analyses.x5_static5", "module_sha256": _sha256(__file__), "ported_from": dict(SOURCE)}


def _host() -> dict:
    return {"device": "cpu", "python": sys.version.split()[0]}


def _clean(o):
    """JSON-safe copy: non-finite floats -> None (their counts are always reported next to them)."""
    if isinstance(o, bool) or o is None or isinstance(o, (int, str)):
        return o
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, Path):
        return str(o)
    item = getattr(o, "item", None)
    if callable(item):
        try:
            return _clean(item())
        except (TypeError, ValueError):
            return str(o)
    return str(o)


def _fmt(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float):
        return repr(x)
    if isinstance(x, (list, tuple, dict)):
        return json.dumps(_clean(x), sort_keys=True)
    return str(x)


def _write_csv(path, header, rows, gz: bool = False) -> int:
    """Atomic CSV (or csv.gz); never overwrites (rex/static5.py:263-280 without the expansion-root guard)."""
    path = Path(path)
    if path.exists():
        raise FileExistsError("%s exists; results are never overwritten" % path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-%d" % os.getpid())
    n = 0
    f = gzip.open(tmp, "wt", encoding="utf-8", newline="", compresslevel=5) if gz else open(tmp, "w", encoding="utf-8", newline="")
    with f:
        w = csv.writer(f)
        w.writerow(list(header))
        for r in rows:
            w.writerow(r)
            n += 1
    os.replace(tmp, path)
    return n


def _new_dir(out_dir) -> Path:
    d = Path(out_dir)
    if d.exists() and any(d.iterdir()):
        raise FileExistsError("%s is not empty; results go into a new directory" % d)
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------------------------------------------- helpers
def protocol(setting: str, policy: str) -> str:
    """rex/static5.py:194-197."""
    if policy == "U256":
        return "U256"
    return "MXR2_K256" if setting == "RPB" else "MXR3_K256"


def own_views(setting: str, policy: str) -> tuple:
    """rex/static5.py:200-203."""
    if policy == "U256":
        return ("U256",)
    return ("U256", "C256") if setting == "RPB" else ("U256", "C256", "L256")


# ---------------------------------------------------------------------------------------------------------------- slot plan
def _src(cohort, run_id, root_key, klass, recipe, notes=(), alt=(), expect=None) -> dict:
    return {"cohort": cohort, "run_id": run_id, "alt_ids": list(alt), "root_key": root_key, "class": klass, "recipe": recipe,
            "notes": list(notes), "expect": dict(expect or {})}


def _sources(s: dict, method: str, pol: str, p: str, seed: int):
    """(primary source or None, [history sources]) of one STATIC-5 slot; classes as in static5_inventory.md (rex/static5.py:321-366)."""
    k, pde, ell = s["key"], s["pde"], s["ell"]

    def x5s(token, alt=()):
        return _src("X5S", "X5S__%s__%s__%s__s%d" % (s["x5"], token, p, seed), "st5", "NEW",
                    "X5S validation-screened recipe (E-0005)", ["x5"], alt=["X5S__%s__%s__%s__s%d" % (s["x5"], a, p, seed) for a in alt])

    if method == "FNO":
        if k == "RPB":
            return _src("RPB", "RPB__poisson__rpb__fno__%s__s%d" % (p, seed), "oct", "REUSE-WITH-CAVEAT",
                        "RPB: V4C-Poisson n3 transferred (normaliser from RPB train)", ["r1", "r3"], expect=EXPECT["RPB-FNO"]), []
        return _src("V4C", "V4C__%s__%s__fno__%s__s%d" % (pde, ell, p, seed), "oct", "REUSE", "V4C n3",
                    [] if k == "PR" else ["f1"], expect=EXPECT["V4C-FNO"]), []
    if method == "CNO":
        if k in ("PM", "DR"):
            return _src("V4C", "V4C__%s__%s__cno_classic__%s__s%d" % (pde, ell, p, seed), "oct", "REUSE", "V4C n1",
                        ["c1", "c2" if k == "DR" else "c4"], expect=EXPECT["V4C-CNO"]), []
        hist = []
        if k == "DM":
            hist = [_src("P5", "P5__darcy__ell009__cno_classic__%s__s%d" % (p, seed), "oct_any", "UNQUALIFIED",
                         "P5 frozen V2 (no normaliser, lr 3e-4)", ["c3"], expect=EXPECT["P5-CNO-DM"])]
        return x5s("cno_classic"), hist
    if method == "Voronoi-CNN":
        if k == "RPB":
            failed = _src("RPB", "RPB__poisson__rpb__voronoi_cnn__%s__s%d" % (p, seed), "oct", "UNQUALIFIED",
                          "frozen V2 Voronoi recipe on RPB (failed 9/9)", ["r2"])
            return _src("RPBn", "RPBn__poisson__rpb__voronoi_cnn__%s__s%d" % (p, seed), "oct", "REUSE-WITH-CAVEAT",
                        "RPBn: frozen Voronoi + train-set normaliser (post hoc)", ["r2", "r1", "r3"], expect=EXPECT["RPBn-VOR"]), [failed]
        darcy = pde == "darcy"
        return _src("P4", "P4__%s__%s__voronoi_cnn__%s__s%d" % (pde, ell, p, seed), "oct_import" if darcy else "oct",
                    "REUSE-WITH-CAVEAT" if darcy else "REUSE", "P4 frozen V2", ["v1"] + (["a1"] if darcy else []),
                    expect=EXPECT["P4-VOR"]), []
    if method == "Senseiver":
        if k in ("PM", "DR"):
            rid = "V4C__%s__%s__senseiver__%s__s%d" % (pde, ell, p, seed)
            notes = ["s1", "s4"] + (["s2"] if k == "PM" else []) + (["s3"] if rid == KNOWN_PATHOLOGIES[0]["run_id"] else [])
            return _src("V4C", rid, "oct", "REUSE-WITH-CAVEAT", "V4C senseiver_v2 " + ("n1" if k == "PM" else "m1"), notes,
                        expect=EXPECT["V4C-SNS-" + k]), []
        return x5s("senseiver_v2", alt=("senseiver",)), []
    if method == "RINO":
        if s["rino"]:
            return _src("REV-RINO", "%s__RINO__%s__s%d" % (s["rino"], p, seed), "rino", "UNQUALIFIED",
                        "REV-RINO R1 (adaptation with a fidelity gap)", ["q1", "q2"]), []
        return None, []
    raise ValueError(method)


def plan() -> list:
    """The 150 STATIC-5 slots, then the 30 nearest-fill arms of the FNO 2x2 (rex/static5.py:369-391)."""
    rows = []
    for s in SETTINGS:
        for m in METHODS:
            for pol in POLICIES:
                p = protocol(s["key"], pol)
                for seed in SEEDS:
                    prim, hist = _sources(s, m, pol, p, seed)
                    rows.append({"slot_id": "S5|%s|%s|%s|s%d" % (s["key"], m, pol, seed), "kind": "static5", "setting": s["key"],
                                 "method": m, "policy": pol, "protocol": p, "seed": seed, "primary": prim, "history": hist,
                                 "zero_partner": None})
    for s in SETTINGS:
        for pol in POLICIES:
            p = protocol(s["key"], pol)
            for seed in SEEDS:
                zero = _sources(s, "FNO", pol, p, seed)[0]["run_id"]
                prim = _src("X5F", "X5F__%s__nearest" % zero, "st5", "NEW", "zero-fill task + fill_input nearest (E-0006)", ["e6"],
                            expect=EXPECT["X5F"])
                rows.append({"slot_id": "F2|%s|FNO-nearest|%s|s%d" % (s["key"], pol, seed), "kind": "fno2x2", "setting": s["key"],
                             "method": "FNO-nearest", "policy": pol, "protocol": p, "seed": seed, "primary": prim, "history": [],
                             "zero_partner": zero})
    return rows


def named_comparisons() -> list:
    """The frozen family: per setting, split and view. d = sum(coef * error) per parent; positive = the subtracted arm better
    (rex/static5.py:394-415)."""
    out = []

    def add(block, k, split, view, label, terms):
        out.append({"id": "|".join((block, k, split, view, label)), "block": block, "setting": k, "split": split, "view": view,
                    "label": label, "terms": [[int(c), a] for c, a in terms]})
    for s in SETTINGS:
        k = s["key"]
        for split in s["splits"]:
            for v in s["views"]:
                for m in METHODS:
                    add("MIXvsU256", k, split, v, m, ((1, "%s|MIX" % m), (-1, "%s|U256" % m)))
                for m in METHODS:
                    for pol in POLICIES:
                        add("vsCOV", k, split, v, "%s|%s" % (m, pol), ((1, "%s|%s" % (m, pol)), (-1, "classical|covariance")))
                for a, b in PAIRS:
                    for pol in POLICIES:
                        add("PAIR", k, split, v, "%s-%s|%s" % (a, b, pol), ((1, "%s|%s" % (a, pol)), (-1, "%s|%s" % (b, pol))))
                for name, terms in FNO2X2:
                    add("FNO2x2", k, split, v, name, terms)
    return out


# ---------------------------------------------------------------------------------------------------------------- coverage
def _recipe_check(fields: dict, expect: dict) -> str:
    if not expect:
        return "no expectation"
    bad, unrec = [], []
    for k, e in expect.items():
        if k not in fields or fields[k] is None:
            unrec.append(k)
            continue
        v = fields[k]
        if isinstance(e, float):
            try:
                ok = abs(float(v) - e) <= 1e-12 * max(1.0, abs(e))
            except (TypeError, ValueError):
                ok = False
        else:
            ok = str(v) == str(e)
        if not ok:
            bad.append("%s=%s (expected %s)" % (k, v, e))
    if bad:
        return "MISMATCH: " + "; ".join(bad)
    return "ok" if not unrec else "ok; unrecorded: " + ",".join(unrec)


def _inspect_eval(d: Path, labels, read: bool, ckpt_sha) -> dict:
    """Presence of <label>.score.json files; their valid / n fields only when read is True (never an error value)."""
    out = {"dir": str(d), "summary": (d / "summary.json").is_file(), "labels": {}, "n_expected": len(labels)}
    for lab in labels:
        f = d / (lab + ".score.json")
        e = {"present": f.is_file()}
        if e["present"]:
            e["bytes"] = f.stat().st_size
            if read:
                sc = _rj(f) or {}
                e.update(valid=bool(sc.get("valid")), n=sc.get("n"), expected_n=sc.get("expected_n"), reason=sc.get("reason"),
                         unreadable=sc.get("_unreadable"))
        out["labels"][lab] = e
    out["n_present"] = sum(1 for e in out["labels"].values() if e["present"])
    if read:
        out["n_valid"] = sum(1 for e in out["labels"].values() if e.get("valid"))
        sm = _rj(d / "summary.json")
        if sm and ckpt_sha:
            s = sm.get("checkpoint_sha256")
            out["summary_check"] = "no digest" if not s else ("match" if s == ckpt_sha else "MISMATCH")
    else:
        out["n_valid"] = None
    out["complete"] = out["n_present"] == len(labels) and (not read or out["n_valid"] == len(labels))
    return out


def _inspect_train(root: Path, rid: str, s: dict, hash_ckpt: bool, read: bool) -> dict:
    rd = Path(root) / "runs" / rid
    out = {"root": str(root), "run_dir": str(rd), "exists": rd.is_dir()}
    if not out["exists"]:
        return out
    comp, rec, ident, fail = (_rj(rd / n) for n in ("completion.json", "receipt.json", "identity.json", "failure.json"))
    task = ((ident or {}).get("task") or {}) if isinstance(ident, dict) else {}
    out.update(completion_status=(comp or {}).get("status"), final_train_loss=(comp or {}).get("final_train_loss"),
               epochs=(comp or {}).get("epochs"), failure=(str((fail or {}).get("error"))[:300] if fail else None),
               recipe_fields={k: task[k] for k in RECIPE_KEYS if k in task})
    ck = rd / "checkpoints" / "last.pt"
    stored = (comp or {}).get("checkpoint_sha256")
    rsha = (((rec or {}).get("terminal_checkpoint")) or {}).get("sha256") if isinstance(rec, dict) else None
    out.update(ckpt_present=ck.is_file(), ckpt_bytes=ck.stat().st_size if ck.is_file() else None, ckpt_sha256_stored=stored,
               ckpt_sha256_receipt=rsha)
    if ck.is_file() and hash_ckpt:
        h = _sha256(ck)
        out["ckpt_sha256"] = h
        out["ckpt_check"] = ("match" if h == stored else "MISMATCH") if stored else "no stored digest"
        out["receipt_check"] = ("match" if h == rsha else "MISMATCH") if rsha else "no receipt digest"
    elif ck.is_file():
        out["ckpt_check"] = out["receipt_check"] = "not computed (--no-hash)"
    else:
        out["ckpt_check"] = out["receipt_check"] = "checkpoint absent"
    out["v2eval7"] = _inspect_eval(rd / "eval" / "v2eval7", [v + LABEL_SUFFIX["test"] for v in s["views"]], read, stored)
    return out


def _inspect_ood(rid: str, roots, families, s: dict, parent_sha, read: bool) -> dict:
    """RPB out-of-distribution evaluation run(s) <family><rid> with suite rpbood; the first family found is primary."""
    labels = [v + LABEL_SUFFIX["ood"] for v in s["views"]]
    found = []
    for fam in families:
        for r in roots:
            if (Path(r) / "runs" / (fam + rid)).is_dir():
                found.append((fam, Path(r)))
                break
    out = {"families_found": [f for f, _ in found], "complete": False, "present": False}
    if not found:
        out.update(run_id=families[0] + rid, root=str(roots[0]))
        return out
    fam, r = found[0]
    eid = fam + rid
    rd = r / "runs" / eid
    comp = _rj(rd / "completion.json") or {}
    psha = comp.get("parent_checkpoint_sha256")
    ev = _inspect_eval(rd / "eval" / "rpbood", labels, read, None)
    out.update(run_id=eid, root=str(r), family=fam, present=True, completion_status=comp.get("status"), eval=ev,
               parent_check=("match" if psha == parent_sha else "MISMATCH") if (psha and parent_sha) else "no digest",
               complete=bool(ev["complete"] and comp.get("status") == "completed"))
    return out


def _queue_state(root: Path, tid: str) -> dict:
    q = Path(root) / "queue"
    task = _rj(q / "tasks" / (tid + ".json"))
    failed = _rj(q / "failed" / (tid + ".json"))
    done = (q / "done" / (tid + ".json")).is_file()
    claim = (q / "claims" / tid).exists()
    max_att = int((task or {}).get("max_attempts", 1) or 1) if isinstance(task, dict) else 1
    att = int((failed or {}).get("attempts", 1) or 1) if isinstance(failed, dict) else 0
    if done:
        st = "done"
    elif failed is not None and att >= max_att:
        st = "failed"
    elif claim:
        st = "running"
    elif failed is not None:
        st = "retry"
    elif task is not None:
        st = "queued"
    else:
        st = "absent"
    out = {"state": st, "task_present": task is not None, "attempts": att, "max_attempts": max_att,
           "error": (str((failed or {}).get("error"))[:300] if failed else None)}
    tf = q / "tasks" / (tid + ".json")
    if tf.is_file():
        out["task_sha256"] = _sha256(tf)
        out["task_recipe"] = {k: task[k] for k in RECIPE_KEYS if isinstance(task, dict) and k in task}
    return out


def _known_new(rid: str, roots: Roots) -> bool:
    r = roots.opt("st5_root")
    return (r / "runs" / rid).is_dir() or (r / "queue" / "tasks" / (rid + ".json")).is_file()


def _inspect_new(prim: dict, s: dict, hash_ckpt: bool, read: bool, roots: Roots) -> dict:
    st5 = roots.opt("st5_root")
    ids = [prim["run_id"]] + list(prim["alt_ids"])
    present = [i for i in ids if _known_new(i, roots)]
    if len(present) > 1:
        raise ValueError("alias ambiguity in %s: %s both exist; resolve by hand (explicit token map)" % (st5, present))
    rid = present[0] if present else prim["run_id"]
    ins = _inspect_train(st5, rid, s, hash_ckpt, read)
    ins["run_id"] = rid
    ins["queue"] = _queue_state(st5, rid)
    if "ood" in s["splits"]:
        ins["ood"] = _inspect_ood(rid, [st5], ("E2ev__rpbood__", "RPBood__"), s, ins.get("ckpt_sha256_stored"), read)
    q = ins["queue"]["state"]
    if q == "failed" or ins.get("completion_status") == "failed_gate":
        state = "failed"
    elif (q == "done" or ins.get("completion_status") == "completed") and ins.get("ckpt_present"):
        # the in-distribution v2eval7 decides; the RPB OOD evaluation is a separate population with its own state
        state = "completed" if ins.get("v2eval7", {}).get("complete") else "completed_eval_incomplete"
    elif q in ("running", "queued", "retry"):
        state = q
    elif ins.get("exists"):
        state = "running"
    else:
        state = "absent"
    ins["run_state"] = state
    return ins


def _inspect_oct(src: dict, s: dict, hash_ckpt: bool, roots: Roots) -> dict:
    rid = src["run_id"]
    O, I = roots.opt("oct_root"), roots.opt("oct_import")
    order = {"oct": (O, I), "oct_import": (I, O), "oct_any": (O, I)}[src["root_key"]]
    found = [Path(r) for r in order if (Path(r) / "runs" / rid).is_dir()]
    chosen = next((r for r in found if (r / "runs" / rid / "completion.json").is_file()), found[0] if found else Path(order[0]))
    ins = _inspect_train(chosen, rid, s, hash_ckpt, True)
    ins["run_id"] = rid
    ins["roots_with_run"] = [str(r) for r in found]
    if "ood" in s["splits"]:
        ins["ood"] = _inspect_ood(rid, [O, I], ("RPBood__", "E2ev__rpbood__"), s, ins.get("ckpt_sha256_stored"), True)
    st = ins.get("completion_status")
    if not ins["exists"]:
        ins["run_state"] = "absent"
    elif st == "completed":
        ins["run_state"] = "completed" if ins["v2eval7"]["complete"] else "completed_eval_incomplete"
    elif st in ("failed_gate",) or ins.get("failure"):
        ins["run_state"] = "failed"
    else:
        ins["run_state"] = "incomplete"
    ins["hf_weights"] = "hf ru1ch3n/PDE-OBS (model) october2026/models/%s/%s/weights.pt" % (src["cohort"], rid)
    return ins


def rino_verdict(roots: Roots) -> dict:
    """Stage A RINO verdict (<results>/stageA_rino/verdict.json; rex/static5.py:605-620). Expected keys: qualified (bool), recipe,
    reuse_rev_rino_v1 (bool), per_record_glob (optional pattern with {setting} {dataset_id} {pde} {ell} {protocol} {seed}
    {rino_dataset})."""
    p = roots.opt("results") / "stageA_rino" / "verdict.json"
    v = _rj(p)
    if v is None:
        return {"present": False, "qualified": False, "path": str(p)}
    if not isinstance(v, dict) or not isinstance(v.get("qualified"), bool):
        raise ValueError("%s has no boolean 'qualified' field; refusing to guess the RINO status" % p)
    out = {"present": True, "path": str(p), "sha256": _sha256(p), "qualified": v["qualified"], "recipe": v.get("recipe"),
           "reuse_rev_rino_v1": bool(v.get("reuse_rev_rino_v1")), "per_record_glob": v.get("per_record_glob")}
    src = v.get("source")
    if isinstance(src, dict) and src.get("sha256"):          # copy written by `rino_qual static5-verdict`: the r7 file it came from
        out["source_sha256"] = src["sha256"]
    return out


def _rino_new_path(verdict: dict, s: dict, p: str, seed: int, roots: Roots | None = None):
    g = verdict.get("per_record_glob")
    if not g:
        return None
    path = g.format(setting=s["key"], dataset_id=s["dataset_id"], pde=s["pde"], ell=s["ell"], protocol=p, seed=seed,
                    rino_dataset=s["rino"] or "")
    return roots.path(path) if roots is not None else Path(path)


def _inspect_rino(tid: str, ds: str, seed: int, hash_ckpt: bool, roots: Roots) -> dict:
    base = roots.opt("reb_results") / "rev_rino_v1" / ds
    fin = base / "final"
    pt, pr, done, failed = fin / (tid + ".pt"), fin / ("per_record_%s.csv.gz" % tid), fin / "done" / (tid + ".json"), fin / "failed" / (tid + ".json")
    rec = _rj(done) or {}
    choice = _rj(base / "choice.json") or {}
    om = (rec.get("recipe") or {}).get("omega0") if isinstance(rec, dict) else None
    if om is None and isinstance(choice, dict):
        om = (choice.get("recipe") or {}).get("omega0")
    dic = base / ("dictionary_s%d_w%g.pt" % (seed, float(om))) if om is not None else None
    out = {"root": str(base), "run_dir": str(fin), "exists": fin.is_dir(), "run_id": tid, "files": {
        "pt": pt.is_file(), "per_record": pr.is_file(), "done": done.is_file(), "failed": failed.is_file(),
        "dictionary": bool(dic and dic.is_file()), "choice": (base / "choice.json").is_file()},
        "per_record_path": str(pr), "ckpt_present": pt.is_file(), "ckpt_bytes": pt.stat().st_size if pt.is_file() else None,
        "dictionary_path": str(dic) if dic else None, "recipe_fields": {"recipe": rec.get("recipe") or choice.get("recipe")}}
    if pt.is_file() and hash_ckpt:
        out["ckpt_sha256"] = _sha256(pt)
        out["ckpt_check"] = "no stored digest (sha256 recorded)"
    else:
        out["ckpt_check"] = "checkpoint absent" if not pt.is_file() else "not computed (--no-hash)"
    out["run_state"] = ("completed" if (done.is_file() and pr.is_file()) else "failed" if failed.is_file()
                        else "partial" if (pt.is_file() or pr.is_file()) else "absent")
    return out


# ---------------------------------------------------------------------------------------------------------------- admission
def admission_path(key: str, roots: Roots) -> Path:
    return roots.opt("results") / STUDY / "admission" / ("admit_%s.json" % key)


def adapted_frozen_path(key: str, roots: Roots) -> Path:
    return roots.opt("results") / STUDY / ("frozen_static5_named_adapted_%s.json" % key)


def adapted_name(method: str) -> str:
    return method + ADAPT_SUFFIX


def _verdict_record(path) -> dict:
    """The Stage A verdict an admission is based on (rex/static5.py:673-692): an r7 verdict with its static5_verdict block or the
    static5-schema copy. Refuses a file without a boolean qualified field or without a per_record_glob."""
    path = Path(path)
    v = _rj(path)
    if v is None:
        raise FileNotFoundError("%s absent: the admission records the Stage A verdict it is based on" % path)
    if not isinstance(v, dict) or "_unreadable" in v:
        raise ValueError("%s is not a readable JSON object" % path)
    r7 = isinstance(v.get("static5_verdict"), dict)
    blk = v["static5_verdict"] if r7 else v
    q = blk.get("qualified")
    if not isinstance(q, bool):
        raise ValueError("%s has no boolean 'qualified' field; refusing to guess the status" % path)
    if not blk.get("per_record_glob"):
        raise ValueError("%s has no per_record_glob: the admitted runs cannot be located" % path)
    return {"path": str(path), "sha256": _sha256(path), "schema": "r7" if r7 else "static5",
            "verdict": str(v.get("verdict") or ("qualified" if q else "not qualified")), "qualified": q, "recipe": blk.get("recipe"),
            "per_record_glob": blk["per_record_glob"], "reuse_rev_rino_v1": bool(blk.get("reuse_rev_rino_v1")),
            "verdict_label": blk.get("label")}


def _adapt_label(block: str, label: str, method: str, arm_method: str) -> str:
    head, sep, tail = label.partition("|")
    if block == "PAIR":
        for a, b in PAIRS:
            if head == "%s-%s" % (a, b):
                head = "%s-%s" % (arm_method if a == method else a, arm_method if b == method else b)
                break
    elif head == method:
        head = arm_method
    return head + sep + tail


def adapted_comparisons(base: list, method: str, settings) -> list:
    """Every comparison of the frozen base family that names an arm of ``method`` on ``settings``, with that arm replaced by
    <method>_adapt|<policy>; ids prefixed 'ADAPTED|', the base id kept as 'mirrors' (rex/static5.py:707-720). Design only."""
    am = adapted_name(method)
    out = []
    for c in base:
        if c["setting"] not in settings or not any(arm.split("|")[0] == method for _, arm in c["terms"]):
            continue
        terms = [[int(coef), (am + "|" + arm.split("|", 1)[1]) if arm.split("|")[0] == method else arm] for coef, arm in c["terms"]]
        label = _adapt_label(c["block"], c["label"], method, am)
        out.append({"id": "|".join(("ADAPTED", c["block"], c["setting"], c["split"], c["view"], label)), "block": c["block"],
                    "setting": c["setting"], "split": c["split"], "view": c["view"], "label": label, "terms": terms, "mirrors": c["id"]})
    return out


def _admitted_paths(glob: str, settings, roots: Roots | None = None) -> list:
    """(setting, policy, seed, per-record path) of every admitted slot; paths only, nothing is opened."""
    return [(k, pol, seed, _rino_new_path({"per_record_glob": glob}, SETTING[k], protocol(k, pol), seed, roots))
            for k in settings for pol in POLICIES for seed in SEEDS]


def adapted_frozen_document(key: str, label: str, decision: str, ver: dict, base: dict, base_path: Path, roots: Roots | None = None) -> dict:
    """The adapted frozen file's content (rex/static5.py:729-771; utc / code / env of this process)."""
    spec = ADMITTABLE[key]
    m, am = spec["method"], adapted_name(spec["method"])
    comps = adapted_comparisons(base["named_comparisons"]["comparisons"], m, spec["settings"])
    files = _admitted_paths(ver["per_record_glob"], spec["settings"], roots)
    present = [str(p.name) for _, _, _, p in files if p.is_file()]
    return {
        "schema": ADAPTED_SCHEMA, "cohort": COHORT, "study": "STATIC-5 named comparisons of an admitted labelled adaptation",
        "utc": utc(), "code": _code_version(), "env": _host(),
        "method": m, "arm_method": am, "label": label, "decision": decision, "settings": list(spec["settings"]),
        "verdict": {k: ver[k] for k in ("path", "sha256", "schema", "verdict", "qualified")},
        "base_frozen": {"path": str(base_path), "sha256": _sha256(base_path), "utc": base.get("utc"),
                        "family_size": base["named_comparisons"]["family_size"]},
        "why": ("%s is written once and never overwritten; it withholds every arm that is not qualified (%s included: 'enters only if the "
                "Stage A verdict qualifies it'). The PI decided (%s) that %s enters STATIC-5 as the labelled adaptation '%s' whatever its "
                "Stage A verdict says (%s). This NEW file adds that arm's comparisons as a separate family under the arm name %s|<policy>; "
                "it is written before rex.static5 reads any score of the arm, and the base family, its rules and its statistics stay "
                "unchanged." % (FROZEN_NAME, m, decision, m, label, ver["verdict"], am)),
        "rule": {
            "entry": "the adapted arm enters a comparison with slot status %s on all three seeds and valid blocks of the full population "
                     "(the completeness rule of the base file); every other arm of the comparison needs a base usable status %s"
                     % (ADMITTED, list(USABLE)),
            "labels": "every row of the adapted arm (coverage, cells, seed means, per-record export, failures, flags and these "
                      "comparisons) carries the admission, the decision id, this label and the verdict string",
            "pooling": "never pooled with qualified methods: separate arm name, separate comparison file (named_adapted.csv), separate "
                       "counts in aggregate.json; the adapted arm never defines a population or a parent regime; the base family's %s "
                       "comparisons stay withheld" % m,
            "old_runs": "runs of the slot that are not the admitted source (rev_rino_v1 on PR / DR) stay UNQUALIFIED history: cells only, "
                        "arm %s[REV-RINO]|<policy>, never in a comparison" % m,
            "precedence": "a qualified Stage A verdict makes the admission void: the base path applies"},
        "named_comparisons": {
            "definition": base["named_comparisons"]["definition"],
            "construction": "every comparison of %s that names a %s arm, on the settings %s, with that arm replaced by %s|<policy>; same "
                            "blocks, coefficients and order" % (FROZEN_NAME, m, list(spec["settings"]), am),
            "family_size": len(comps), "per_block": dict(Counter(c["block"] for c in comps)),
            "multiplicity": "95 % percentile intervals per comparison; no multiplicity correction; this family's size is stated on its "
                            "own and never added to the base family's",
            "comparisons": comps},
        "bootstrap": base["bootstrap"], "seeds": base["seeds"], "completeness": base["completeness"],
        "presence_at_freeze": {"n_expected": len(files), "n_present": len(present), "present": present, "opened": False,
                               "note": "presence only, no file opened; x5b test writes its view means to done/<tid>.json and its lane "
                                       "log, which rex.static5 never reads"},
    }


def _check_adapted_frozen(doc: dict, base: dict, base_path: Path, key: str) -> None:
    m = ADMITTABLE[key]["method"]
    if doc.get("schema") != ADAPTED_SCHEMA or doc.get("method") != m:
        raise RuntimeError("adapted frozen file: schema %r / method %r, expected %r / %r" % (doc.get("schema"), doc.get("method"), ADAPTED_SCHEMA, m))
    if (doc.get("base_frozen") or {}).get("sha256") != _sha256(base_path):
        raise RuntimeError("the adapted family of %s was frozen against another %s" % (m, base_path))
    want = [c["id"] for c in adapted_comparisons(base["named_comparisons"]["comparisons"], m, ADMITTABLE[key]["settings"])]
    if [c["id"] for c in (doc.get("named_comparisons") or {}).get("comparisons") or []] != want:
        raise RuntimeError("the adapted family of %s is not the mirror of the base family" % m)
    b = doc.get("bootstrap") or {}
    if b.get("B") != BOOT or b.get("seed") != BOOT_SEED:
        raise RuntimeError("bootstrap B / seed differ between the adapted frozen file and the code")


def admissions(roots: Roots) -> dict:
    """{STATIC-5 method: validated admission record}; empty without a record (rex/static5.py:840-855). The verdict and adapted
    frozen files named in the record are re-hashed (paths through ``roots.remap``)."""
    out = {}
    for key, spec in ADMITTABLE.items():
        p = admission_path(key, roots)
        if not p.exists():
            continue
        a = _rj(p)
        if not isinstance(a, dict) or "_unreadable" in a or a.get("schema") != ADMISSION_SCHEMA or a.get("method") != spec["method"]:
            raise ValueError("%s is not a %s admission record of %s" % (p, ADMISSION_SCHEMA, spec["method"]))
        for role in ("verdict", "frozen_adapted"):
            f = roots.path((a.get(role) or {}).get("path") or "")
            if not f.is_file() or _sha256(f) != a[role].get("sha256"):
                raise RuntimeError("%s: the %s file %s is absent or changed since the admission; resolve by hand" % (p, role, f))
        out[spec["method"]] = dict(a, key=key, path=str(p), sha256=_sha256(p))
    return out


def _adapted_families(adm: dict, base: dict, base_path: Path, cov: dict, cov_path, roots: Roots) -> dict:
    """{method: adapted frozen document} of every admission, checked against the base frozen file; the coverage file must have been
    made with these admissions (rex/static5.py:858-872)."""
    out = {}
    cov_adm = {r.get("method") for r in cov.get("rows") or [] if r.get("status") == ADMITTED}
    if cov_adm - set(adm):
        raise RuntimeError("%s marks %s %s but no admission record exists; resolve by hand" % (cov_path, sorted(cov_adm - set(adm)), ADMITTED))
    for m, a in adm.items():
        if ((cov.get("admissions") or {}).get(m) or {}).get("sha256") != a["sha256"]:
            raise RuntimeError("%s predates the admission %s (or was made with another one): run the coverage step again"
                               % (cov_path, a["path"]))
        doc = json.loads(roots.path(a["frozen_adapted"]["path"]).read_text(encoding="utf-8"))
        _check_adapted_frozen(doc, base, base_path, a["key"])
        out[m] = doc
    return out


def _admission_conflicts(adm: dict, verdict: dict) -> None:
    """The verdict static5 reads and an admission must agree: not qualified, and copied from the same r7 file."""
    a = adm.get("RINO")
    if not a or not verdict.get("present"):
        return
    if verdict.get("qualified"):
        raise RuntimeError("%s says qualified, but %s admits RINO as an unqualified adaptation; resolve by hand" % (verdict["path"], a["path"]))
    src = verdict.get("source_sha256")
    if a["verdict"].get("schema") == "r7" and src and src != a["verdict"]["sha256"]:
        raise RuntimeError("%s was copied from another r7 verdict than the admission's %s" % (verdict["path"], a["verdict"]["path"]))


def _admitted_run(a: dict, s: dict, p: str, seed: int, hash_ckpt: bool, roots: Roots) -> dict:
    """Inspection of the admitted source of one slot: presence and digests only, no score file is opened."""
    newp = _rino_new_path({"per_record_glob": a["source"]["per_record_glob"]}, s, p, seed, roots)
    name = newp.name
    tid = name[len("per_record_"):-len(".csv.gz")] if name.startswith("per_record_") and name.endswith(".csv.gz") else name
    fin = newp.parent
    files = {"per_record": newp.is_file(), "done": (fin / "done" / (tid + ".json")).is_file(),
             "train": (fin / ("train_%s.json" % tid)).is_file(), "pt": (fin / (tid + ".pt")).is_file(),
             "reuse": (fin / ("reuse_%s.json" % tid)).is_file()}
    if files["reuse"] and s["rino"]:                         # x5b did not rerun: the rev_rino_v1 run is the identical configuration
        ins = _inspect_rino("%s__RINO__%s__s%d" % (s["rino"], p, seed), s["rino"], seed, hash_ckpt, roots)
        ins.update(cohort="REV-RINO", reuse_note=str(fin / ("reuse_%s.json" % tid)), x5b_tid=tid, x5b_files=files)
        return ins
    ck = fin / (tid + ".pt")
    tr = _rj(fin / ("train_%s.json" % tid)) if files["train"] else None
    tr = tr if isinstance(tr, dict) and "_unreadable" not in tr else None
    stored = ((tr or {}).get("map") or {}).get("sha256")
    ins = {"root": str(fin), "run_dir": str(fin), "exists": fin.is_dir(), "run_id": tid, "cohort": "X5B-RINO", "files": files,
           "per_record_path": str(newp), "ckpt_present": files["pt"], "ckpt_bytes": ck.stat().st_size if files["pt"] else None,
           "ckpt_sha256_stored": stored, "recipe_fields": {"recipe": (tr or {}).get("recipe")}}
    if files["pt"] and hash_ckpt:
        h = _sha256(ck)
        ins["ckpt_sha256"] = h
        ins["ckpt_check"] = ("match" if h == stored else "MISMATCH") if stored else "no stored digest (train marker absent)"
    else:
        ins["ckpt_check"] = "checkpoint absent" if not files["pt"] else "not computed (--no-hash)"
    if files["per_record"] and files["done"]:
        ins["run_state"] = "completed"
    elif files["per_record"]:
        ins["run_state"] = "incomplete"                      # per-record file without the done marker
    elif files["train"] or files["pt"]:
        ins["run_state"] = "test_pending"
    else:
        ins["run_state"] = "absent"
    return ins


def _cover_admitted(slot: dict, s: dict, a: dict, hash_ckpt: bool, roots: Roots, account_of: Callable[[str], str]) -> dict:
    row = {k: slot[k] for k in ("slot_id", "kind", "setting", "method", "policy", "protocol", "seed", "zero_partner")}
    ins = _admitted_run(a, s, slot["protocol"], slot["seed"], hash_ckpt, roots)
    prim = slot["primary"]
    hist = []
    if prim is not None and prim["root_key"] == "rino" and ins.get("cohort") != "REV-RINO":   # the old adaptation: history, cells only
        hi = _inspect_rino(prim["run_id"], s["rino"], slot["seed"], hash_ckpt, roots)
        hist.append({"cohort": prim["cohort"], "run_id": prim["run_id"], "class": "UNQUALIFIED", "root": hi["root"], "run_state": hi["run_state"],
                     "completion_status": None, "ckpt_check": hi.get("ckpt_check"), "recipe_check": "rev_rino_v1 choice.json",
                     "notes": list(prim["notes"]), "recipe": prim["recipe"], "per_record_path": hi.get("per_record_path")})
    rs = ins["run_state"]
    notes = ["q3"] + (["q4"] + list((prim or {}).get("notes") or []) if ins.get("reuse_note") else [])
    row.update(status=ADMITTED, run_state=rs, cohort=ins["cohort"], run_id=ins["run_id"], root=ins["root"], account=account_of(ins["root"]),
               recipe_version=str(a["source"].get("recipe")), notes=notes, history=hist, inspection=ins,
               per_record_path=ins.get("per_record_path"),
               recipe_check="admitted source (%s)" % ("rev_rino_v1 choice.json, x5b reuse note" if ins.get("reuse_note") else "x5b train marker"),
               reason="PI admission %s: labelled adaptation '%s'; Stage A verdict %s (not qualified); run state %s"
                      % (a["decision"], a["label"], a["verdict"]["verdict"], rs),
               admission=ADMITTED, decision=a["decision"], adaptation_label=a["label"], verdict=a["verdict"]["verdict"],
               adapted_arm="%s|%s" % (adapted_name(slot["method"]), slot["policy"]))
    return row


def _no_account(path: str) -> str:
    return ""


def cover_slot(slot: dict, hash_ckpt: bool, read_new: bool, verdict: dict, adm=None, *, roots: Roots,
               account_of: Callable[[str], str] = _no_account) -> dict:
    """Coverage row of one slot; with a PI admission of the slot's method (and no qualified verdict) the admitted path
    (rex/static5.py:947-958)."""
    s = SETTING[slot["setting"]]
    a = (adm or {}).get(slot["method"]) if slot["kind"] == "static5" else None
    if a is None or verdict.get("qualified"):
        return _cover_base(slot, hash_ckpt, read_new, verdict, roots, account_of)
    if s["key"] in a["settings"]:
        return _cover_admitted(slot, s, a, hash_ckpt, roots, account_of)
    row = _cover_base(slot, hash_ckpt, read_new, verdict, roots, account_of)
    row["reason"] = str(row.get("reason") or "") + "; the admitted adaptation (%s) has no runs on %s: %s" % (
        a["decision"], s["key"], a.get("uncovered") or "not covered")
    return row


def _cover_base(slot: dict, hash_ckpt: bool, read_new: bool, verdict: dict, roots: Roots, account_of: Callable[[str], str]) -> dict:
    s = SETTING[slot["setting"]]
    prim = slot["primary"]
    row = {k: slot[k] for k in ("slot_id", "kind", "setting", "method", "policy", "protocol", "seed", "zero_partner")}
    row["history"] = []
    for h in slot["history"]:
        hi = _inspect_oct(h, s, hash_ckpt, roots)
        row["history"].append({"cohort": h["cohort"], "run_id": h["run_id"], "class": h["class"], "root": hi["root"],
                               "run_state": hi["run_state"], "completion_status": hi.get("completion_status"),
                               "ckpt_check": hi.get("ckpt_check"), "recipe_check": _recipe_check(hi.get("recipe_fields") or {}, h["expect"]),
                               "notes": h["notes"]})
    if prim is None:                                                  # RINO on PM / DM / RPB
        newp = _rino_new_path(verdict, s, slot["protocol"], slot["seed"], roots) if verdict.get("qualified") else None
        if newp is not None and newp.is_file():
            row.update(status="NEW-X5S", run_state="completed", cohort="X5-RINO", run_id=newp.name, root=str(newp.parent),
                       per_record_path=str(newp), recipe_version=str(verdict.get("recipe")), reason="Stage A qualified recipe")
        else:
            row.update(status="MISSING", run_state="absent", cohort="", run_id="", root="", recipe_version="",
                       reason="never run (REV-RINO covered PR and DR only)" + ("" if not verdict.get("qualified") else
                                                                                "; qualified by Stage A, run not found"))
        row["notes"] = ["q1"]
        return row
    row.update(cohort=prim["cohort"], recipe_version=prim["recipe"], notes=list(prim["notes"]))
    if prim["root_key"] == "rino":
        ins = _inspect_rino(prim["run_id"], s["rino"], slot["seed"], hash_ckpt, roots)
        status, reason = "UNQUALIFIED", "REV-RINO adaptation with a fidelity gap; Stage A verdict absent or not qualified"
        if verdict.get("qualified"):
            newp = _rino_new_path(verdict, s, slot["protocol"], slot["seed"], roots)
            if verdict.get("reuse_rev_rino_v1") and ins["run_state"] == "completed":
                status, reason = "REUSE-WITH-CAVEAT", "Stage A qualified the rev_rino_v1 recipe"
            elif verdict.get("reuse_rev_rino_v1") and not (newp is not None and newp.is_file()):
                status, reason = "MISSING", "Stage A qualified the rev_rino_v1 recipe, but this configuration's files are absent"
            elif newp is not None and newp.is_file():
                status, reason = "NEW-X5S", "Stage A qualified a new recipe; new run found"
                ins.update(per_record_path=str(newp), run_id=newp.name, root=str(newp.parent), run_state="completed",
                           superseded_rev_rino_v1_state=ins.get("run_state"))
                row["cohort"] = "X5-RINO"
            else:
                reason = "Stage A qualified a recipe other than rev_rino_v1; old adaptation kept as history; new run absent"
        row.update(status=status, reason=reason)
    elif prim["root_key"] in ("oct", "oct_import", "oct_any"):
        ins = _inspect_oct(prim, s, hash_ckpt, roots)
        row.update(status=prim["class"], reason="October run (inventory class)" + ("" if ins["exists"] else "; RUN DIRECTORY ABSENT on the cluster"))
    else:
        ins = _inspect_new(prim, s, hash_ckpt, read_new, roots)
        st = ins["run_state"]
        if st in ("completed", "failed"):
            status, reason = "NEW-X5S", "new run, terminal state %s" % st
        elif st in ("completed_eval_incomplete", "running", "queued", "retry"):
            status, reason = "PENDING", "new run state %s" % st
        elif any(h["run_state"] != "absent" for h in row["history"]):
            status, reason = "UNQUALIFIED", "only the unqualified history run exists; X5S replacement absent"
        else:
            status, reason = "MISSING", "no run and no queued task"
        row.update(status=status, reason=reason)
        if not read_new:
            row["reason"] += "; validity of new score files not read (freeze absent)"
    row["run_state"] = ins.get("run_state")
    if "ood" in ins:
        o = ins["ood"]
        row["ood_state"] = "complete" if o.get("complete") else ("incomplete" if o.get("present") else "absent")
        row["reason"] = str(row.get("reason") or "") + "; OOD evaluation %s" % row["ood_state"]
    row["run_id"] = ins.get("run_id", prim["run_id"])
    row["root"] = ins.get("root")
    row["account"] = account_of(ins.get("root") or "")
    row["inspection"] = ins
    rf = ins.get("recipe_fields") or {}
    if prim["root_key"] == "st5":
        rf = dict((ins.get("queue") or {}).get("task_recipe") or {}, **rf)
    row["recipe_check"] = _recipe_check(rf, prim["expect"]) if prim["root_key"] != "rino" else "rev_rino_v1 choice.json"
    return row


def _flat(row: dict, col: str):
    ins = row.get("inspection") or {}
    ev = ins.get("v2eval7") or {}
    ood = ins.get("ood") or {}
    if col == "notes":
        return ";".join(row.get("notes") or [])
    if col == "history":
        return ";".join("%s:%s:%s" % (h["cohort"], h["run_id"], h["run_state"]) for h in row.get("history") or [])
    if col in ("run_dir_exists",):
        return _fmt(ins.get("exists"))
    if col in ("completion_status", "ckpt_present", "ckpt_bytes", "ckpt_sha256", "ckpt_check", "receipt_check", "hf_weights"):
        return _fmt(ins.get(col))
    if col == "v2eval7_present":
        return "%s/%s" % (ev.get("n_present"), ev.get("n_expected")) if ev else ""
    if col == "v2eval7_valid":
        return ("%s/%s" % (ev.get("n_valid"), ev.get("n_expected")) if ev.get("n_valid") is not None else "not read") if ev else ""
    if col == "ood_run_id":
        return ood.get("run_id", "")
    if col == "ood_present":
        e = ood.get("eval") or {}
        return ("%s/%s" % (e.get("n_present"), e.get("n_expected"))) if e else ("0/%d" % len(SETTING[row["setting"]]["views"]) if ood else "")
    if col == "ood_valid":
        e = ood.get("eval") or {}
        return ("%s/%s" % (e.get("n_valid"), e.get("n_expected")) if e.get("n_valid") is not None else "not read") if e else ""
    if col == "ood_parent_check":
        return ood.get("parent_check", "")
    if col == "queue_state":
        return (ins.get("queue") or {}).get("state", "")
    if col == "files":
        return _fmt(ins.get("files")) if ins.get("files") else ""
    return _fmt(row.get(col))


def frozen_path(roots: Roots) -> Path:
    return roots.opt("results") / STUDY / FROZEN_NAME


def coverage(roots: Roots, hash_ckpt: bool = True, *, read_new: bool | None = None,
             account_of: Callable[[str], str] = _no_account) -> dict:
    """The coverage record (rex/static5.py:1067-1105) as a dict; nothing is written (:func:`write_coverage`). ``read_new``
    defaults to the presence of the frozen file: before the freeze no score file of a new run is opened."""
    for name in ("oct_root", "oct_import", "st5_root", "reb_results", "results"):
        roots.need(name)                    # the campaign always had every root; a missing one would turn runs into "absent"
    if read_new is None:
        read_new = frozen_path(roots).exists()
    verdict = rino_verdict(roots)
    adm = admissions(roots)
    _admission_conflicts(adm, verdict)
    rows = [cover_slot(slot, hash_ckpt, read_new, verdict, adm, roots=roots, account_of=account_of) for slot in plan()]
    for r in rows:
        if r["status"] not in STATUSES:
            raise AssertionError(r["status"])
    counts = Counter(r["status"] for r in rows if r["kind"] == "static5")
    counts_2x2 = Counter(r["status"] for r in rows if r["kind"] == "fno2x2")
    rec = {"schema": COVERAGE_SCHEMA, "cohort": COHORT, "utc": utc(), "code": _code_version(), "env": _host(),
           "inputs": {"oct_root": str(roots.oct_root), "oct_import": str(roots.oct_import), "st5_root": str(roots.st5_root),
                      "rev_rino_v1": str(roots.opt("reb_results") / "rev_rino_v1"), "stageA_verdict": verdict},
           "freeze_present": bool(read_new), "new_score_validity_read": bool(read_new), "hash_checkpoints": bool(hash_ckpt),
           "counts_static5": dict(counts), "counts_fno2x2": dict(counts_2x2), "n_rows": len(rows),
           "notes": NOTES, "rows": rows,
           "rule": "statuses: October / follow-up runs keep the inventory class; new runs NEW-X5S at a terminal state "
                   "(completed or failed), PENDING before; MISSING = no run and no queued task"}
    if adm:
        admitted = {m: dict(Counter(r.get("run_state") for r in rows if r["status"] == ADMITTED and r["method"] == m)) for m in adm}
        rec["admissions"] = {m: {k: a.get(k) for k in ("path", "sha256", "label", "decision", "status", "adapted_arm_method", "settings",
                                                       "uncovered", "verdict", "frozen_adapted")} for m, a in adm.items()}
        rec["counts_admitted_run_state"] = admitted
        rec["rule"] += ("; ADAPTATION-ADMITTED = slot of a method that is not qualified but has a PI admission record (results/static5/"
                        "admission): the admitted run is the primary (arm <METHOD>_adapt in the aggregate), older runs of the slot are "
                        "UNQUALIFIED history, run_state is the data state; counted on its own, never as a qualified status")
    return rec


def write_coverage(rec: dict, out_dir) -> dict:
    """coverage.csv + coverage.json into a NEW directory (the columns of rex/static5.py:1080-1081)."""
    d = _new_dir(out_dir)
    cols = COV_COLS + (ADM_COLS if rec.get("admissions") else ())
    _write_csv(d / "coverage.csv", cols, ([_flat(r, c) for c in cols] for r in rec["rows"]))
    write_once_json(d / "coverage.json", _clean(rec))
    return {"dir": str(d), "coverage_json_sha256": _sha256(d / "coverage.json"), "counts_static5": rec["counts_static5"],
            "counts_fno2x2": rec["counts_fno2x2"]}


# ---------------------------------------------------------------------------------------------------------------- freeze
def frozen_document() -> dict:
    """The content of frozen_static5_named.json (rex/static5.py:1109-1169; utc / code / env of this process)."""
    comps = named_comparisons()
    return {
        "schema": FROZEN_SCHEMA, "cohort": COHORT, "study": "STATIC-5 (Stage B) named comparisons",
        "utc": utc(), "code": _code_version(), "env": _host(),
        "rule": "written before any new (X5S / X5F / Stage A RINO) test score is read; aggregate refuses to run without it",
        "design": {
            "settings": [{k: s[k] for k in ("key", "name", "dataset_id", "splits", "views", "n", "stratified")} for s in SETTINGS],
            "methods": list(METHODS), "policies": {"U256": "U256", "MIX": {"V2": "MXR3_K256 (U256 / C256 / L256)",
                                                                           "RPB": "MXR2_K256 (U256 / C256)"}},
            "seeds": list(SEEDS), "slots": 150, "fno2x2_arms": 30,
            "views_rule": "every view separately (7 V2 views; 5 RPB views); RPB in-distribution test and OOD are separate "
                          "populations and are never averaged",
            "usable_statuses": list(USABLE),
            "withheld": "an arm whose slot status is UNQUALIFIED, MISSING or PENDING (any seed) is withheld; RINO enters only if "
                        "the Stage A verdict qualifies it; the old 24-configuration adaptation is reported in the cell tables, "
                        "labelled UNQUALIFIED, never in a named comparison"},
        "named_comparisons": {
            "definition": "per parent d = sum(coef x error of the arm); the error of a learned arm is the mean over its three "
                          "training seeds at that parent; positive d = the subtracted arm has the lower error",
            "blocks": {"MIXvsU256": "each method's mixture minus its U256 specialist",
                       "vsCOV": "each method and policy minus the covariance reference",
                       "PAIR": "only the prespecified pairs %s, at the same policy" % ["%s-%s" % p for p in PAIRS],
                       "FNO2x2": "Stage D FNO zero/nearest fill x U256/mixed exposure: %s" % [n for n, _ in FNO2X2]},
            "pairs": [list(p) for p in PAIRS], "fno2x2": [[n, [list(t) for t in terms]] for n, terms in FNO2X2],
            "family_size": len(comps), "per_block": dict(Counter(c["block"] for c in comps)),
            "multiplicity": "95 % percentile intervals per comparison; no multiplicity correction; the family size is stated",
            "comparisons": comps},
        "covariance": {
            "estimator": "October V4cls cov_linear (rev8k.v4classical, V4-D, D-0061): Gaussian conditional mean u = mu + C S^T "
                         "(S C S^T + lam I)^-1 (z - S mu), empirical training covariance truncated to 2,048 POD modes with the "
                         "eigenvalue prior, lam = reg x trace(S C S^T) / K, reg chosen on the validation split only",
            "source": "<OCT_ROOT>/runs/V4cls__<pde>__<ell>/v4_classical.json and V4cls__poisson__rpb(__ood): per_record[view]"
                      "[cov_linear][raw] aligned with test_ids (values rounded to 1e-7 there; means also from the unrounded summary)",
            "not_used": "cov_n1 = the N1 re-selected covariance setting (rev8k.nclassical L742-790), the only T7 comparator on the "
                        "confirmation set: a DIFFERENT estimator, never mixed with V4cls; T7 results never stand for STATIC-5",
            "other_references": "gappy POD (gappy_pod_ridge) and interpolation (linear_interp_nearest_fallback) reported as cells"},
        "bootstrap": {
            "V2": "regime-stratified parent bootstrap: pdeobs.revision.stats.ParentResamples(ids, regime, boot, seed) with the "
                  "regime of each test parent (low / medium / high, 600 each)",
            "RPB": "plain bootstrap over the 256 in-distribution records, and separately over the 256 OOD records (one stratum)",
            "B": BOOT, "seed": BOOT_SEED, "interval": "95 % percentile interval of the bootstrap mean of d",
            "shared": "one resample matrix per population (setting x split), shared by every arm, view and comparison",
            "unit": "the test parent (V2 parent ids are unique within a slice); pairing by sample id, never by row order"},
        "seeds": {"primary": "the parent interval is computed on the seed-mean errors; it does not measure seed variation",
                  "separately_reported": "per-seed mean differences, their sample SD (ddof 1) and the sign agreement over the "
                                         "three seeds; per-cell seed means and seed SD",
                  "pairing": "seed index (MIX and U256 of one method share the initialisation group and seed; FNO-nearest shares "
                             "the zero-fill task's group and seed; across methods the index pairs runs with no shared weights)"},
        "completeness": {"requires": "all three seeds of every learned arm with valid blocks of the full population",
                         "incomplete": "listed with the missing / failed seeds and no interval; no imputation",
                         "nonfinite": "non-finite per-record values are counted; the full-population mean and interval are "
                                      "then undefined (null); a finite-subset value is reported only as a labelled diagnostic"},
        "pathology_detectors": {
            "input_independent_output": "per-record errors identical (<= %g) on all >= 5 views of a run" % INVARIANCE_TOL,
            "near_constant_output": "relative spread of the per-view means <= %g" % NEAR_CONSTANT_REL,
            "own_view_error_at_least_1": "mean error >= 1 on a view of its own training policy (worse than a zero output)",
            "own_view_worse_than_training_mean": "mean error above the training-mean reference on a view of its own policy",
            "use": "descriptive flags; flagged runs stay as finite poor results in every table",
            "known": list(KNOWN_PATHOLOGIES)},
    }


def freeze(roots: Roots) -> dict:
    """Write <results>/static5/frozen_static5_named.json once (rex/static5.py:1172-1186): refuses to overwrite and refuses when
    aggregate outputs exist. Reads no data."""
    path = frozen_path(roots)
    if path.exists():
        raise FileExistsError("%s exists; the named comparisons are frozen once" % path)
    agg = roots.need("results") / STUDY / "aggregate"
    if agg.exists() and any(agg.iterdir()):
        raise RuntimeError("aggregate outputs exist in %s before the freeze; the freeze must precede every new test read" % agg)
    doc = frozen_document()
    doc["coverage_at_freeze"] = None
    write_once_json(path, _clean(doc))
    return {"path": str(path), "sha256": _sha256(path), "family_size": doc["named_comparisons"]["family_size"]}


def _check_frozen(fr: dict) -> None:
    """The aggregate uses the frozen file's own comparison list; these constants must agree with it (rex/static5.py:1189-1197)."""
    if fr.get("schema") != FROZEN_SCHEMA:
        raise RuntimeError("frozen schema %r, expected %r" % (fr.get("schema"), FROZEN_SCHEMA))
    b = fr.get("bootstrap") or {}
    if b.get("B") != BOOT or b.get("seed") != BOOT_SEED:
        raise RuntimeError("bootstrap B / seed differ between the frozen file and the code")
    if [list(p) for p in PAIRS] != fr["named_comparisons"]["pairs"]:
        raise RuntimeError("prespecified pairs differ between the frozen file and the code")


def check_frozen_named(fr: dict) -> dict:
    """Frozen-before-read check of a stored frozen file against this code: schema, B, seed, pairs (``_check_frozen``) and the
    identical comparison list (ids, blocks, terms, order). New check of the bench (the campaign's aggregate used the stored list
    without comparing it); it raises on any difference."""
    _check_frozen(fr)
    want = named_comparisons()
    got = fr["named_comparisons"]["comparisons"]
    if [(c["id"], c["terms"]) for c in got] != [(c["id"], c["terms"]) for c in want]:
        raise RuntimeError("the frozen comparison list differs from the code's named_comparisons()")
    if fr["named_comparisons"].get("family_size") != len(want):
        raise RuntimeError("frozen family_size %r, expected %d" % (fr["named_comparisons"].get("family_size"), len(want)))
    return {"family_size": len(want), "per_block": dict(Counter(c["block"] for c in want)), "utc": fr.get("utc")}


def require_frozen(roots: Roots | None = None, path=None) -> tuple:
    """(frozen document, path, sha256): refuses a missing file and a file whose design differs from this code."""
    fz = Path(path) if path is not None else frozen_path(roots)
    if not fz.is_file():
        raise RuntimeError("%s absent: freeze the named comparisons before any new test score is read" % fz)
    frozen = json.loads(fz.read_text(encoding="utf-8"))
    _check_frozen(frozen)
    return frozen, fz, _sha256(fz)


# ---------------------------------------------------------------------------------------------------------------- aggregate
def _score_block(path: Path):
    """(state, {sid: error}, {sid: regime}, info); state ok | missing | invalid | unreadable (rex/static5.py:1201-1220)."""
    if not path.is_file():
        return "missing", None, None, {}
    try:
        sc = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as e:
        return "unreadable", None, None, {"reason": str(e)[:200]}
    if not sc.get("valid"):
        return "invalid", None, None, {"reason": sc.get("reason"), "n_nonfinite_records": sc.get("n_nonfinite_records")}
    vals, reg = {}, {}
    pr = sc.get("per_record") or []
    for row in pr:
        sid = str(row[0])
        vals[sid] = float(row[1])
        if len(row) > 2 and row[2] is not None:
            reg[sid] = str(row[2])
    if len(vals) != len(pr):
        return "invalid", None, None, {"reason": "repeated identities in the per-record list"}
    return "ok", vals, reg, {"n": sc.get("n"), "stored_mean": sc.get("mean")}


def _rino_blocks(path: Path, tid: str):
    """{view: (state, vals, regimes, info)} of the clean rows of one RINO per-record file (rex/static5.py:1223-1245)."""
    out = {v: ({}, {}) for v in VIEWS_V2}
    dup = Counter()
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("task") != tid or (r.get("noise") or "") != "" or r.get("view") not in out:
                continue
            vals, reg = out[r["view"]]
            sid = str(r["sample_id"])
            if sid in vals:
                dup[r["view"]] += 1
            vals[sid] = float(r["rel_l2"])
            reg[sid] = str(r.get("regime"))
    res = {}
    for v, (vals, reg) in out.items():
        if dup[v]:
            res[v] = ("invalid", None, None, {"reason": "repeated identities (%d)" % dup[v]})
        elif not vals:
            res[v] = ("missing", None, None, {})
        else:
            res[v] = ("ok", vals, reg, {"n": len(vals)})
    return res


def _load_published(suite: str, run_ids: set, reb_root: Path):
    """{run_id: {label: {sid: error}}} from the published October per-record file (rex/static5.py:1248-1258)."""
    p = Path(reb_root) / PUBLISHED[suite]
    out = defaultdict(lambda: defaultdict(dict))
    if not p.is_file() or not run_ids:
        return out
    with gzip.open(p, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["run_id"] in run_ids:
                out[r["run_id"]][r["view"]][str(r["sample_id"])] = float(r["error"])
    return out


def _regime_from_sid(sid: str):
    parts = str(sid).split("/")
    return parts[4] if len(parts) >= 6 else None


def detect(arrays: dict, own: tuple, train_mean: dict) -> list:
    """Descriptive pathology flags of one run from its per-view per-record error arrays (same parent order; rex/static5.py:1266-1296)."""
    import numpy as np
    flags = []
    views = [v for v in arrays if arrays[v] is not None]
    if len(views) >= 5:
        M = np.stack([np.asarray(arrays[v], dtype=np.float64) for v in views])
        if np.isfinite(M).all():
            spread = float(np.max(M.max(0) - M.min(0)))
            scale = float(np.mean(M))
            if spread <= INVARIANCE_TOL * max(1.0, scale):
                flags.append(["input_independent_output", {"max_cross_view_spread": spread, "views": len(views)}])
            else:
                bm = M.mean(1)
                rel = float((bm.max() - bm.min()) / max(float(bm.mean()), 1e-12))
                if rel <= NEAR_CONSTANT_REL:
                    flags.append(["near_constant_output", {"view_mean_relative_spread": rel}])
    for v in own:
        a = arrays.get(v)
        if a is None:
            continue
        a = np.asarray(a, dtype=np.float64)
        if not np.isfinite(a).all():
            continue
        m = float(a.mean())
        if m >= 1.0:
            flags.append(["own_view_error_at_least_1", {"view": v, "mean": m}])
        tm = train_mean.get(v)
        if tm is not None and math.isfinite(tm) and m > tm:
            flags.append(["own_view_worse_than_training_mean", {"view": v, "mean": m, "train_mean": tm}])
    return flags


def _paired(res, d) -> dict:
    import numpy as np
    d = np.asarray(d, dtype=np.float64)
    fin = np.isfinite(d)
    out = {"n": int(d.size), "n_nonfinite": int(d.size - fin.sum())}
    if out["n_nonfinite"]:
        sub = d[fin]
        out.update(mean_diff=None, ci95=None, median_diff=None, share_b_better=None, share_a_better=None, ci_excludes_0=None,
                   finite_subset={"n": int(fin.sum()), "mean_diff": float(sub.mean()) if sub.size else None,
                                  "label": "diagnostic only: non-finite records excluded"})
        return out
    bm = res.boot_mean(d)
    lo, hi = (float(x) for x in np.quantile(bm, [(1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2]))
    out.update(mean_diff=float(d.mean()), ci95=[lo, hi], median_diff=float(np.median(d)), share_b_better=float((d > 0).mean()),
               share_a_better=float((d < 0).mean()), ci_excludes_0=bool(lo > 0 or hi < 0))
    return out


def _stats(a) -> dict:
    import numpy as np
    a = np.asarray(a, dtype=np.float64)
    fin = np.isfinite(a)
    st = {"n": int(a.size), "n_nonfinite": int(a.size - fin.sum())}
    if st["n_nonfinite"]:
        sub = a[fin]
        st.update(mean=None, median=None, p90=None, max=None, mean_finite_subset=float(sub.mean()) if sub.size else None)
    else:
        st.update(mean=float(a.mean()), median=float(np.median(a)), p90=float(np.quantile(a, 0.9)), max=float(a.max()),
                  mean_finite_subset=None)
    return st


def compare_named(comparisons: Sequence[Mapping[str, Any]], pops: Mapping, vec: Mapping, cvec: Mapping, arm_status: Mapping,
                  adapted_arm_methods: Iterable[str] = ()) -> list:
    """The named rows of a comparison list: ``arm_vectors`` and ``compare`` of rex/static5.py:1657-1729, unchanged, with the
    closure inputs as arguments (pops {(setting, split): population}, vec {(setting, split, arm, seed, view): array}, cvec
    {(setting, split, reference, view): array}, arm_status {(setting, arm): {seed: (status, run_state)}}). One resample matrix
    per population, built on first use and released when the next population starts (B x N indices)."""
    import numpy as np
    from ...revision import stats as RS
    adapted_set = set(adapted_arm_methods)
    res_cache: dict = {}

    def is_adapted(arm) -> bool:
        return str(arm).split("|")[0] in adapted_set

    def resamples(k, sp):
        if (k, sp) not in res_cache:
            res_cache.clear()                                   # one population at a time (memory: B x N indices)
            pop = pops[(k, sp)]
            res = RS.ParentResamples(pop["ids"], pop["regime"] if pop["stratified"] else None, boot=BOOT, seed=BOOT_SEED)
            if list(res.ids) != pop["ids"]:
                raise RuntimeError("resample order differs from the population order")
            res_cache[(k, sp)] = res
        return res_cache[(k, sp)]

    def arm_vectors(k, sp, arm, v):
        """(seed-mean vector, per-seed means, reason or None)."""
        if arm.startswith("classical|"):
            a = cvec.get((k, sp, arm.split("|", 1)[1], v))
            if a is None:
                return None, None, "classical reference absent"
            m = float(a.mean()) if np.isfinite(a).all() else None
            return a, {sd: m for sd in SEEDS}, None
        sts = arm_status.get((k, arm), {})
        usable_here = USABLE + (ADMITTED,) if is_adapted(arm) else USABLE      # ADMITTED counts only for the adapted arm itself
        bad = {sd: sts.get(sd, ("MISSING", None)) for sd in SEEDS if sts.get(sd, ("MISSING", None))[0] not in usable_here}
        if bad and all(st[0] == ADMITTED for st in bad.values()):
            return None, None, ("withheld: not qualified; admitted as a labelled adaptation, compared as %s|%s in named_adapted.csv"
                                % (adapted_name(arm.split("|")[0]), arm.split("|")[-1]))
        if bad:
            return None, None, "withheld: " + ", ".join("s%d %s" % (sd, st[0]) for sd, st in sorted(bad.items()))
        failed = [sd for sd in SEEDS if sts[sd][1] == "failed"]
        if failed:
            return None, None, "incomplete: training failed for seeds %s (kept as failures)" % failed
        per = [vec.get((k, sp, arm, sd, v)) for sd in SEEDS]
        miss = [sd for sd, a in zip(SEEDS, per) if a is None]
        if miss:
            return None, None, "incomplete: no valid block for seeds %s" % miss
        stack = np.stack(per)
        means = {sd: (float(a.mean()) if np.isfinite(a).all() else None) for sd, a in zip(SEEDS, per)}
        return stack.mean(0), means, None

    def compare(c) -> list:
        k, sp, v = c["setting"], c["split"], c["view"]
        base = [c["id"], c["block"], k, sp, v, c["label"], json.dumps(c["terms"])]
        if (k, sp) not in pops:
            return base + ["withheld: no population (inputs absent)"] + [None] * 13
        vecs, seedm, reasons = [], [], []
        for coef, arm in c["terms"]:
            a, means, why = arm_vectors(k, sp, arm, v)
            if why:
                reasons.append("%s %s" % (arm, why))
            vecs.append((coef, a))
            seedm.append((coef, means))
        if reasons:
            return base + ["; ".join(reasons)] + [None] * 13
        d = sum(coef * a for coef, a in vecs)
        stt = _paired(resamples(k, sp), d)
        sdiff = {}
        for sd in SEEDS:
            vals = [(coef, (means or {}).get(sd)) for coef, means in seedm]
            sdiff[sd] = None if any(x is None for _, x in vals) else float(sum(coef * x for coef, x in vals))
        okd = [x for x in sdiff.values() if x is not None]
        seed_sd = float(np.std(okd, ddof=1)) if len(okd) > 1 else None
        agree = (sum(1 for x in okd if stt["mean_diff"] is not None and np.sign(x) == np.sign(stt["mean_diff"])) if okd else None)
        mean_a = float(vecs[0][1].mean()) if np.isfinite(vecs[0][1]).all() else None
        mean_b = float(vecs[1][1].mean()) if len(vecs) == 2 and np.isfinite(vecs[1][1]).all() else None
        return base + ["computed", stt["n"], stt["n_nonfinite"], mean_a, mean_b, stt["mean_diff"],
                       (stt["ci95"] or [None, None])[0], (stt["ci95"] or [None, None])[1], stt["median_diff"],
                       stt["share_b_better"], stt["ci_excludes_0"], json.dumps({str(sd): sdiff[sd] for sd in SEEDS}),
                       seed_sd, agree]

    return [compare(c) for c in comparisons]


def _by_state(rows_) -> Counter:
    return Counter(("computed" if r[7] == "computed" else r[7].split(":")[0].split(" ")[-1] if r[7] else "?") for r in rows_)


def aggregate(roots: Roots, *, coverage_path=None, frozen_file=None, crosscheck: bool = False) -> dict:
    """STATIC-5 aggregation (rex/static5.py:1331-1830): per-record joins, classical references, populations, failures, pathology
    flags, cell tables, the frozen named comparisons (and the adapted families of admissions). Requires the frozen file (default
    <results>/static5/frozen_static5_named.json) and a coverage.json; nothing is written: the result holds {"tables": {file
    name: (header, rows)}, "per_record": {file name: (header, rows)}, "inputs": [...], "report": aggregate.json content};
    :func:`write_aggregate` writes it. Needs roots.oct_root (classical references) and roots.results; roots.reb_root only for
    the published fallback / cross-check."""
    import numpy as np
    from ...revision import stats as RS
    roots.need("oct_root")
    frozen, fz, fz_sha = require_frozen(roots, frozen_file)
    if coverage_path is None:
        raise ValueError("coverage_path is required (the coverage.json the statuses come from)")
    cov_path = Path(coverage_path)
    cov = json.loads(cov_path.read_text(encoding="utf-8"))
    if cov.get("schema") != COVERAGE_SCHEMA:
        raise RuntimeError("coverage schema %r" % cov.get("schema"))
    adm = admissions(roots)                # PI admissions of labelled adaptations; empty: the base rules and outputs only
    adapted = _adapted_families(adm, frozen, fz, cov, cov_path, roots)
    reb_root = roots.opt("reb_root")
    oct_root = roots.opt("oct_root")
    inputs = [[str(fz), fz_sha, fz.stat().st_size, "frozen"], [str(cov_path), _sha256(cov_path), cov_path.stat().st_size, "coverage"]]
    for m, a in sorted(adm.items()):
        fpa = roots.path(a["frozen_adapted"]["path"])
        inputs += [[a["path"], a["sha256"], Path(a["path"]).stat().st_size, "admission"], [str(fpa), _sha256(fpa), fpa.stat().st_size, "frozen_adapted"]]
    arm_adm = {adapted_name(m): a for m, a in adm.items()}       # adapted arm method (RINO_adapt) -> admission

    def is_adapted(arm) -> bool:
        return str(arm).split("|")[0] in arm_adm

    def adm_cols(arm) -> list:
        if not adm:
            return []
        a = arm_adm.get(str(arm).split("|")[0])
        return [ADMITTED, a["decision"], a["label"], a["verdict"]["verdict"]] if a else ["", "", "", ""]
    acols = tuple(ADM_COLS) if adm else ()
    failures = []          # [kind, setting, split, arm, method, policy, seed, run_id, view, detail]
    raw = {}               # (setting, split, arm, seed, view) -> (vals, regimes, source)
    meta = {}              # (setting, arm, seed) -> {...}
    arm_status = defaultdict(dict)   # (setting, arm) -> {seed: (status, run_state)}
    oct_needed = defaultdict(list)   # suite -> [(key, run_id, label, view)]

    def note_fail(kind, k, split, arm, method, policy, seed, rid, view, detail):
        failures.append([kind, k, split, arm, method, policy, seed, rid, view, detail])

    def take(k, split, arm, method, policy, seed, rid, view, state, vals, reg, info, path, source, fallback=False):
        if state == "ok":
            raw[(k, split, arm, seed, view)] = (vals, reg, source)
        else:
            note_fail("block_" + state, k, split, arm, method, policy, seed, rid, view, json.dumps(_clean(info))[:300])
            if state == "missing" and fallback:          # October runs only: the published per-record files hold the same values
                oct_needed["v2eval7" if split == "test" else "rpbood"].append((k, split, arm, method, policy, seed, rid, view))
        if path is not None and Path(path).is_file():
            inputs.append([str(path), _sha256(path), Path(path).stat().st_size, "per_record"])

    # ---- learned arms (primary + unqualified history)
    rows = cov["rows"]
    for r in rows:
        k, s = r["setting"], SETTING[r["setting"]]
        method, pol, seed = r["method"], r["policy"], int(r["seed"])
        admitted = r["status"] == ADMITTED
        mname = adapted_name(method) if admitted else method
        arm = "%s|%s" % (mname, pol)
        arm_status[(k, arm)][seed] = (r["status"], r.get("run_state"))
        if admitted:
            arm_status[(k, "%s|%s" % (method, pol))][seed] = (r["status"], r.get("run_state"))
        ins = r.get("inspection") or {}
        meta[(k, arm, seed)] = {"status": r["status"], "run_state": r.get("run_state"), "run_id": r.get("run_id"), "cohort": r.get("cohort"),
                                "notes": r.get("notes") or [], "slot_id": r["slot_id"]}
        is_oct = r.get("cohort") in OCT_COHORTS
        rs = r.get("run_state")
        usable = r["status"] in USABLE
        if rs == "failed":
            note_fail("training_failed", k, "", arm, mname, pol, seed, r.get("run_id"), "", str(r.get("reason"))[:300])
        elif (usable or admitted) and rs != "completed":
            note_fail("run_" + str(rs), k, "", arm, mname, pol, seed, r.get("run_id"), "",
                      "October run: published per-record fallback attempted" if is_oct else str(r.get("reason"))[:300])
        load = (usable or admitted or (r["status"] == "UNQUALIFIED" and r.get("cohort") == "REV-RINO")) and (
            rs == "completed" or (is_oct and rs in ("absent", "completed_eval_incomplete")))
        if load:
            if r.get("cohort") in RINO_COHORTS:
                pth = roots.path(ins.get("per_record_path") or r.get("per_record_path") or "")
                tid = r.get("run_id") if r.get("cohort") == "REV-RINO" else Path(pth).name.replace("per_record_", "").replace(".csv.gz", "")
                if pth.is_file():
                    for v, (st, vals, reg, info) in _rino_blocks(pth, tid).items():
                        take(k, "test", arm, mname, pol, seed, tid, v, st, vals, reg, info, None, "rino_csv")
                    inputs.append([str(pth), _sha256(pth), pth.stat().st_size, "per_record"])
                else:
                    note_fail("block_missing", k, "test", arm, mname, pol, seed, tid, "", "RINO per-record file absent")
            else:
                for split in s["splits"]:
                    if split == "test":
                        d = roots.path(r["root"]) / "runs" / r["run_id"] / "eval" / "v2eval7"
                        rid_eval = r["run_id"]
                    else:
                        ood = ins.get("ood") or {}
                        if not ood.get("present") and not is_oct:     # new runs: OOD evaluation pending (not a failure)
                            note_fail("ood_eval_" + str(r.get("ood_state") or "absent"), k, "ood", arm, method, pol, seed, ood.get("run_id"),
                                      "", "OOD evaluation not present; OOD comparisons of this arm stay incomplete")
                            continue
                        d = roots.path(ood.get("root") or r["root"]) / "runs" / (ood.get("run_id") or "") / "eval" / "rpbood"
                        rid_eval = ood.get("run_id")
                    for v in s["views"]:
                        f = d / (v + LABEL_SUFFIX[split] + ".score.json")
                        st, vals, reg, info = _score_block(f)
                        take(k, split, arm, method, pol, seed, rid_eval, v, st, vals, reg, info, f, "run_dir", fallback=is_oct)
        for h in r.get("history") or []:          # unqualified history runs: cells and flags only
            harm = "%s[%s]|%s" % (method, h["cohort"], pol)
            arm_status[(k, harm)][seed] = ("UNQUALIFIED", h["run_state"])
            meta[(k, harm, seed)] = {"status": "UNQUALIFIED", "run_state": h["run_state"], "run_id": h["run_id"], "cohort": h["cohort"],
                                     "notes": h.get("notes") or [], "slot_id": r["slot_id"] + "|history"}
            if h["run_state"] == "failed":
                note_fail("training_failed", k, "", harm, method, pol, seed, h["run_id"], "", "unqualified history run failed")
            if h["run_state"] not in ("completed", "completed_eval_incomplete"):
                continue
            if h["cohort"] == "REV-RINO":
                pth = roots.path(h.get("per_record_path") or "")
                if pth.is_file():
                    for v, (st, vals, reg, info) in _rino_blocks(pth, h["run_id"]).items():
                        take(k, "test", harm, method, pol, seed, h["run_id"], v, st, vals, reg, info, None, "rino_csv")
                    inputs.append([str(pth), _sha256(pth), pth.stat().st_size, "per_record"])
                else:
                    note_fail("block_missing", k, "test", harm, method, pol, seed, h["run_id"], "", "RINO per-record file absent")
                continue
            for split in s["splits"]:
                if split != "test":
                    continue
                d = roots.path(h["root"]) / "runs" / h["run_id"] / "eval" / "v2eval7"
                for v in s["views"]:
                    f = d / (v + LABEL_SUFFIX[split] + ".score.json")
                    st, vals, reg, info = _score_block(f)
                    take(k, split, harm, method, pol, seed, h["run_id"], v, st, vals, reg, info, f, "run_dir",
                         fallback=h["cohort"] in OCT_COHORTS)

    # ---- published October per-record: fallback for blocks absent from run directories, optional full cross-check
    crossrep = {}
    oct_rows = [r for r in rows if r.get("cohort") in OCT_COHORTS and r.get("run_state") == "completed"]
    for suite, split in (("v2eval7", "test"), ("rpbood", "ood")):
        want = {}
        for r in oct_rows:
            if split not in SETTING[r["setting"]]["splits"]:
                continue
            rid = r["run_id"] if split == "test" else ((r.get("inspection") or {}).get("ood") or {}).get("run_id")
            if rid:
                want[rid] = r
        need = {x[6] for x in oct_needed[suite]}
        if not (need or (crosscheck and want)):
            continue
        pub = _load_published(suite, (set(want) if crosscheck else set()) | need, reb_root)
        pth = reb_root / PUBLISHED[suite]
        if pth.is_file():
            inputs.append([str(pth), _sha256(pth), pth.stat().st_size, "published_per_record"])
        for (k, sp, arm, method, pol, seed, rid, v) in oct_needed[suite]:
            got = pub.get(rid, {}).get(v + LABEL_SUFFIX[sp])
            if got:
                raw[(k, sp, arm, seed, v)] = (got, {}, "published_fallback")
                note_fail("used_published_fallback", k, sp, arm, method, pol, seed, rid, v, "run-dir score file absent; published value used")
        if crosscheck:
            nd, mx, cmp_n = 0, 0.0, 0
            for (k, sp, arm, seed, v), (vals, reg, source) in raw.items():
                if sp != split or source != "run_dir":
                    continue
                rid = meta[(k, arm, seed)]["run_id"] if split == "test" else None
                if split == "ood":
                    rr = next((x for x in oct_rows if x["setting"] == k and "%s|%s" % (x["method"], x["policy"]) == arm and int(x["seed"]) == seed), None)
                    rid = ((rr or {}).get("inspection") or {}).get("ood", {}).get("run_id") if rr else None
                got = pub.get(rid, {}).get(v + LABEL_SUFFIX[sp]) if rid else None
                if not got:
                    continue
                for sid, e in vals.items():
                    g = got.get(sid)
                    if g is None:
                        nd += 1
                        continue
                    cmp_n += 1
                    dd = abs(g - e)
                    if dd > 0:
                        nd += 1
                        mx = max(mx, dd)
            crossrep[suite] = {"records_compared": cmp_n, "records_differing_or_absent": nd, "max_abs_diff": mx}

    # ---- classical references and populations
    classical = {}
    for s in SETTINGS:
        for split in s["splits"]:
            task = s["classical"][split]
            pth = oct_root / "runs" / task / "v4_classical.json"
            cj = _rj(pth)
            if not cj or "_unreadable" in cj:
                note_fail("classical_missing", s["key"], split, "classical", "", "", "", task, "", str((cj or {}).get("_unreadable", "absent")))
                continue
            inputs.append([str(pth), _sha256(pth), pth.stat().st_size, "classical"])
            ids = [str(i) for i in cj.get("test_ids") or []]
            arrs, summ = {}, {}
            for v in s["views"]:
                pv = (cj.get("per_record") or {}).get(v) or {}
                for name, key in CLASSICAL:
                    if key in pv:
                        arrs[(name, v)] = [float("nan") if x is None else float(x) for x in pv[key]["raw"]]
                        summ[(name, v)] = ((cj.get("views") or {}).get(v) or {}).get(key, {}).get("raw") or {}
            classical[(s["key"], split)] = {"task": task, "ids": ids, "arr": arrs, "summary": summ, "selection": cj.get("selection"),
                                            "test_ids_sha256": cj.get("test_ids_sha256")}

    pops = {}
    for s in SETTINGS:
        for split in s["splits"]:
            key = (s["key"], split)
            blocks = [(a, sd, v, val) for (k, sp, a, sd, v), val in raw.items() if k == s["key"] and sp == split and not is_adapted(a)]
            ids = classical.get(key, {}).get("ids") or (sorted(blocks[0][3][0]) if blocks else [])
            if not ids:
                continue
            ids = sorted(ids)
            if len(ids) != len(set(ids)) or len(ids) != EXPECTED_N[key]:
                raise RuntimeError("population %s: %d ids (%d unique), expected %d" % (key, len(ids), len(set(ids)), EXPECTED_N[key]))
            regime = {}
            for (a, sd, v, (vals, reg, src)) in blocks:
                for sid, g in (reg or {}).items():
                    if regime.setdefault(sid, g) != g:
                        raise RuntimeError("population %s: conflicting regimes for %s" % (key, sid))
            from_path, path_disagree = 0, 0
            for sid in ids:
                rg = _regime_from_sid(sid)
                if sid not in regime and rg is not None:
                    regime[sid] = rg
                    from_path += 1
                elif rg is not None and regime.get(sid) != rg:
                    path_disagree += 1
            if s["stratified"] and any(sid not in regime for sid in ids):
                raise RuntimeError("population %s: parents without a regime" % (key,))
            pops[key] = {"ids": ids, "regime": {i: regime.get(i) for i in ids}, "n": len(ids),
                         "ids_sha256": hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest(),
                         "regime_counts": dict(Counter(regime.get(i) for i in ids)), "stratified": s["stratified"],
                         "regime_source": {"score_files": len(ids) - from_path, "sample_id_path": from_path,
                                           "path_label_differs_from_score_files": path_disagree}}

    # ---- align everything to the population order (sorted ids)
    vec = {}
    for (k, sp, arm, seed, v), (vals, reg, src) in raw.items():
        pop = pops.get((k, sp))
        if not pop:
            continue
        if set(vals) != set(pop["ids"]):
            m = meta.get((k, arm, seed), {})
            note_fail("block_identity_mismatch", k, sp, arm, arm.split("|")[0], arm.split("|")[-1], seed, m.get("run_id"), v,
                      "%d missing, %d extra" % (len(set(pop["ids"]) - set(vals)), len(set(vals) - set(pop["ids"]))))
            continue
        if is_adapted(arm):
            other = sum(1 for sid, g in (reg or {}).items() if pop["regime"].get(sid) is not None and pop["regime"][sid] != g)
            if other:
                note_fail("block_regime_mismatch", k, sp, arm, arm.split("|")[0], arm.split("|")[-1], seed, meta.get((k, arm, seed), {}).get("run_id"),
                          v, "%d records carry another regime than the population (admitted arm; block dropped)" % other)
                continue
        vec[(k, sp, arm, seed, v)] = np.asarray([vals[i] for i in pop["ids"]], dtype=np.float64)
    cvec = {}
    for (k, sp), c in classical.items():
        pop = pops.get((k, sp))
        if not pop:
            continue
        pos = {sid: j for j, sid in enumerate(c["ids"])}
        if set(pos) != set(pop["ids"]):
            note_fail("classical_identity_mismatch", k, sp, "classical", "", "", "", c["task"], "", "test_ids differ from the population")
            continue
        for (name, v), arr in c["arr"].items():
            if len(arr) != len(c["ids"]):
                note_fail("classical_length", k, sp, "classical|" + name, "", "", "", c["task"], v, "per-record length differs from test_ids")
                continue
            a = np.asarray([arr[pos[sid]] for sid in pop["ids"]], dtype=np.float64)
            cvec[(k, sp, name, v)] = a
            nnf = int((~np.isfinite(a)).sum())
            if nnf:
                note_fail("classical_nonfinite", k, sp, "classical|" + name, name, "", "", c["task"], v, "%d non-finite records" % nnf)

    # ---- pathology flags (generic detectors) per run
    flags = []
    for (k, arm, seed), m in sorted(meta.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        arrays = {v: vec.get((k, "test", arm, seed, v)) for v in SETTING[k]["views"]}
        if not any(a is not None for a in arrays.values()):
            continue
        pol = arm.split("|")[-1]
        tm = {v: (float(np.mean(cvec[(k, "test", "train_mean", v)])) if (k, "test", "train_mean", v) in cvec else None)
              for v in SETTING[k]["views"]}
        for fl, det in detect(arrays, own_views(k, pol), tm):
            flags.append([k, arm, seed, m.get("run_id"), fl, det])
            note_fail("pathology_flag", k, "test", arm, arm.split("|")[0], pol, seed, m.get("run_id"), "", fl)
    flag_by_run = defaultdict(list)
    for f in flags:
        flag_by_run[f[3]].append(f[4])
    known = []
    for kp in KNOWN_PATHOLOGIES:
        got = sorted(set(flag_by_run.get(kp["run_id"], [])))
        known.append(dict(kp, detected=got, all_expected_detected=all(e in got for e in kp["expected"]),
                          evaluated=any(m.get("run_id") == kp["run_id"] for m in meta.values())))

    # ---- cell tables
    cell_rows, seed_rows, cls_rows = [], [], []
    for (k, sp, arm, seed, v), a in sorted(vec.items(), key=lambda x: (x[0][0], x[0][1], x[0][2], x[0][3], x[0][4])):
        m = meta.get((k, arm, seed), {})
        st = _stats(a)
        cell_rows.append([k, sp, v, arm, arm.split("|")[0], arm.split("|")[-1], seed, m.get("status"), m.get("cohort"), m.get("run_id"),
                          raw[(k, sp, arm, seed, v)][2], st["n"], st["n_nonfinite"], st["mean"], st["median"], st["p90"], st["max"],
                          st["mean_finite_subset"], ";".join(sorted(set(flag_by_run.get(m.get("run_id"), []))))] + adm_cols(arm))
    arms_by_pop = defaultdict(set)
    for (k, sp, arm, seed, v) in vec:
        arms_by_pop[(k, sp)].add(arm)
    for (k, sp), arms in sorted(arms_by_pop.items()):
        for arm in sorted(arms):
            for v in SETTING[k]["views"]:
                per = {sd: vec.get((k, sp, arm, sd, v)) for sd in SEEDS}
                means = {sd: (float(a.mean()) if a is not None and np.isfinite(a).all() else None) for sd, a in per.items()}
                ok = [x for x in means.values() if x is not None]
                sts = sorted(set(str(arm_status[(k, arm)].get(sd, ("MISSING", None))[0]) for sd in SEEDS))
                seed_rows.append([k, sp, v, arm, "/".join(sts), len(ok), float(np.mean(ok)) if ok else None,
                                  float(np.std(ok, ddof=1)) if len(ok) > 1 else None, json.dumps({str(sd): means[sd] for sd in SEEDS})]
                                 + adm_cols(arm))
    for (k, sp, name, v), a in sorted(cvec.items()):
        st = _stats(a)
        c = classical[(k, sp)]
        summ = c["summary"].get((name, v)) or {}
        fin = a[np.isfinite(a)]
        rounding = None
        if summ.get("mean") is not None and fin.size:
            rounding = abs(float(fin.mean()) - float(summ["mean"]))
        sel = c.get("selection") or {}
        cls_rows.append([k, sp, v, name, c["task"], st["n"], st["n_nonfinite"], st["mean"], st["median"], st["p90"], st["max"],
                         st["mean_finite_subset"], summ.get("mean"), summ.get("n"), rounding,
                         json.dumps(_clean({"gappy": {kk: (sel.get("gappy") or {}).get(kk) for kk in ("rank", "reg")},
                                            "cov": {kk: (sel.get("cov") or {}).get(kk) for kk in ("reg", "cov_rank")}}))])

    # ---- frozen named comparisons (base family from the frozen file; adapted families from theirs)
    named_rows = compare_named(frozen["named_comparisons"]["comparisons"], pops, vec, cvec, arm_status, arm_adm)
    adapted_rows = {m: [row + [c.get("mirrors"), ADMITTED, adm[m]["decision"], adm[m]["label"], adm[m]["verdict"]["verdict"]]
                        for row, c in zip(compare_named(doc["named_comparisons"]["comparisons"], pops, vec, cvec, arm_status, arm_adm),
                                          doc["named_comparisons"]["comparisons"])]
                    for m, doc in sorted(adapted.items())}

    # ---- per-record export (long form, one csv.gz per setting x split)
    per_record = {}
    for (k, sp), pop in sorted(pops.items()):
        prow = []
        for (kk, ss, arm, seed, v), a in sorted(vec.items(), key=lambda x: (x[0][2], x[0][3], x[0][4])):
            if kk != k or ss != sp:
                continue
            m = meta.get((k, arm, seed), {})
            extra = adm_cols(arm)
            for sid, e in zip(pop["ids"], a):
                prow.append([k, sp, v, sid, pop["regime"].get(sid), arm, arm.split("|")[0], arm.split("|")[-1], seed, m.get("status"),
                             m.get("run_id"), repr(float(e))] + extra)
        for (kk, ss, name, v), a in sorted(cvec.items()):
            if kk != k or ss != sp:
                continue
            extra = adm_cols("classical|" + name)
            for sid, e in zip(pop["ids"], a):
                prow.append([k, sp, v, sid, pop["regime"].get(sid), "classical|" + name, name, "", "", "REFERENCE",
                             classical[(k, sp)]["task"], repr(float(e))] + extra)
        per_record["%s__%s.csv.gz" % (k, sp)] = (("setting", "split", "view", "sample_id", "regime", "arm", "method", "policy", "seed",
                                                  "status", "run_id", "error") + acols, prow)

    tables = {
        "cells.csv": (("setting", "split", "view", "arm", "method", "policy", "seed", "status", "cohort", "run_id", "source",
                       "n", "n_nonfinite", "mean", "median", "p90", "max", "mean_finite_subset_diagnostic", "flags") + acols,
                      [[_fmt(x) for x in r] for r in cell_rows]),
        "cells_seedmean.csv": (("setting", "split", "view", "arm", "statuses", "n_seeds_valid", "mean_of_seed_means", "seed_sd",
                                "seed_means") + acols, [[_fmt(x) for x in r] for r in seed_rows]),
        "classical.csv": (("setting", "split", "view", "reference", "task", "n", "n_nonfinite", "mean", "median", "p90", "max",
                           "mean_finite_subset_diagnostic", "stored_summary_mean_finite", "stored_summary_n",
                           "abs_diff_rounded_vs_summary", "selection"), [[_fmt(x) for x in r] for r in cls_rows]),
        "named.csv": (NAMED_COLS, [[_fmt(x) for x in r] for r in named_rows]),
        "failures.csv": (("kind", "setting", "split", "arm", "method", "policy", "seed", "run_id", "view", "detail") + acols,
                         [[_fmt(x) for x in r + adm_cols(r[3])] for r in failures]),
        "flags.csv": (("setting", "arm", "seed", "run_id", "flag", "detail") + acols, [[_fmt(x) for x in r + adm_cols(r[1])] for r in flags]),
    }
    if adm:
        tables["named_adapted.csv"] = (NAMED_COLS + ("mirrors",) + ADM_COLS,
                                       [[_fmt(x) for x in r] for m in sorted(adapted_rows) for r in adapted_rows[m]])
    status_named = _by_state(named_rows)
    rep = {"schema": AGGREGATE_SCHEMA, "cohort": COHORT, "utc": utc(), "code": _code_version(), "env": _host(),
           "frozen": {"path": str(fz), "sha256": fz_sha, "utc": frozen.get("utc")},
           "coverage": {"path": str(cov_path), "sha256": _sha256(cov_path), "utc": cov.get("utc"),
                        "counts_static5": cov.get("counts_static5"), "counts_fno2x2": cov.get("counts_fno2x2"),
                        "precedes_freeze": bool(cov.get("utc") and frozen.get("utc") and str(cov["utc"]) < str(frozen["utc"])),
                        "note": "statuses come from this coverage file; re-run coverage after new runs finish (and after the freeze)"},
           "bootstrap_module": {"path": getattr(RS, "__file__", None), "sha256": _sha256(RS.__file__) if getattr(RS, "__file__", None) else None},
           "populations": {"%s|%s" % key: {kk: vv for kk, vv in pop.items() if kk not in ("ids", "regime")} for key, pop in pops.items()},
           "counts": {"blocks_loaded": sum(1 for key in vec if not is_adapted(key[2])), "classical_vectors": len(cvec),
                      "named_rows": len(named_rows), "named_by_state": dict(status_named),
                      "failures_by_kind": dict(Counter(f[0] for f in failures if not is_adapted(f[3]))),
                      "flags_by_kind": dict(Counter(f[4] for f in flags if not is_adapted(f[1])))},
           "known_pathologies": known, "crosscheck_published": crossrep or ("not requested" if not crosscheck else {}),
           "per_record_files": [[name, len(rows_)] for name, (_, rows_) in per_record.items()],
           "inputs_manifest": "inputs.csv.gz (%d entries)" % len(inputs),
           "notes": "cells of UNQUALIFIED arms (old RINO adaptation, P5 / frozen RPB history) are reported for completeness and "
                    "never enter a named comparison; flagged runs stay as finite poor results"}
    if adm:
        rep["adapted"] = {}
        for m, a in sorted(adm.items()):
            am = adapted_name(m)
            rep["adapted"][m] = {
                "arm_method": am, "label": a["label"], "decision": a["decision"], "verdict": a["verdict"], "status": ADMITTED,
                "admission": {"path": a["path"], "sha256": a["sha256"]},
                "frozen": {"path": a["frozen_adapted"]["path"], "sha256": a["frozen_adapted"]["sha256"], "utc": adapted[m].get("utc"),
                           "family_size": adapted[m]["named_comparisons"]["family_size"]},
                "file": "named_adapted.csv", "named_rows": len(adapted_rows[m]), "named_by_state": dict(_by_state(adapted_rows[m])),
                "blocks_loaded": sum(1 for key in vec if key[2].split("|")[0] == am),
                "failures_by_kind": dict(Counter(f[0] for f in failures if f[3].split("|")[0] == am)),
                "flags_by_kind": dict(Counter(f[4] for f in flags if f[1].split("|")[0] == am)),
                "rule": "labelled adaptation admitted by the PI: separate arm, separate comparison family and separate counts; never "
                        "pooled with qualified methods; it defines no population or regime; the base comparisons of %s stay withheld" % m}
        rep["notes"] += ("; admitted labelled adaptations (%s) are separate arms <METHOD>_adapt with status %s, the admission, decision, "
                         "label and verdict on every row (columns %s), and their own comparison family in named_adapted.csv"
                         % (", ".join(sorted(adm)), ADMITTED, ", ".join(ADM_COLS)))
    return {"tables": tables, "per_record": per_record, "inputs": inputs, "report": rep, "named_rows": named_rows,
            "adapted_rows": adapted_rows, "populations": pops}


def write_aggregate(result: Mapping[str, Any], out_dir) -> dict:
    """The aggregate files of rex/static5.py:1735-1825 into a NEW directory (per_record/, cells.csv, ..., inputs.csv.gz,
    aggregate.json with the output digests)."""
    d = _new_dir(out_dir)
    for name, (header, rows) in result["per_record"].items():
        _write_csv(d / "per_record" / name, header, rows, gz=True)
    for name, (header, rows) in result["tables"].items():
        _write_csv(d / name, header, rows)
    _write_csv(d / "inputs.csv.gz", ("path", "sha256", "bytes", "role"), ([_fmt(x) for x in r] for r in result["inputs"]), gz=True)
    rep = dict(result["report"])
    rep["outputs"] = {str(f.relative_to(d)): {"sha256": _sha256(f), "bytes": f.stat().st_size} for f in sorted(d.rglob("*")) if f.is_file()}
    write_once_json(d / "aggregate.json", _clean(rep))
    return {"dir": str(d), "named_by_state": rep["counts"]["named_by_state"], "aggregate_json_sha256": _sha256(d / "aggregate.json")}


# ---------------------------------------------------------------------------------------------------------------- receipts
def read_named_csv(path) -> dict:
    """{comparison_id: row dict} of a stored named.csv / named_adapted.csv (strings as written)."""
    with open(path, newline="", encoding="utf-8") as f:
        return {r["comparison_id"]: r for r in csv.DictReader(f)}


def load_per_record_export(agg_dir) -> tuple:
    """(pops, vec, cvec) rebuilt from a stored aggregate's per_record/<setting>__<split>.csv.gz export: population = the sorted
    sample ids of each file with the exported regimes; arm vectors per (arm, seed, view); classical vectors per (reference,
    view). Values are parsed from the repr() text the aggregate wrote (exact)."""
    import numpy as np
    pops, vals, cvals = {}, defaultdict(dict), defaultdict(dict)
    for f in sorted((Path(agg_dir) / "per_record").glob("*__*.csv.gz")):
        k, sp = f.name[:-len(".csv.gz")].split("__")
        regime = {}
        with gzip.open(f, "rt", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                sid = r["sample_id"]
                if r["regime"] not in ("", "None"):
                    regime.setdefault(sid, r["regime"])
                if r["arm"].startswith("classical|"):
                    cvals[(k, sp, r["arm"].split("|", 1)[1], r["view"])][sid] = float(r["error"])
                else:
                    vals[(k, sp, r["arm"], int(r["seed"]), r["view"])][sid] = float(r["error"])
        ids = sorted({sid for key, d in list(vals.items()) + list(cvals.items()) if key[0] == k and key[1] == sp for sid in d})
        s = SETTING[k]
        pops[(k, sp)] = {"ids": ids, "regime": {i: regime.get(i) for i in ids}, "n": len(ids), "stratified": s["stratified"]}
    vec = {key: np.asarray([d[i] for i in pops[key[:2]]["ids"]], dtype=np.float64) for key, d in vals.items()}
    cvec = {key: np.asarray([d[i] for i in pops[key[:2]]["ids"]], dtype=np.float64) for key, d in cvals.items()}
    return pops, vec, cvec


def arm_status_from_coverage(cov: Mapping[str, Any]) -> dict:
    """arm_status {(setting, arm): {seed: (status, run_state)}} exactly as the aggregate builds it from coverage rows."""
    arm_status = defaultdict(dict)
    for r in cov["rows"]:
        k, method, pol, seed = r["setting"], r["method"], r["policy"], int(r["seed"])
        admitted = r["status"] == ADMITTED
        arm = "%s|%s" % (adapted_name(method) if admitted else method, pol)
        arm_status[(k, arm)][seed] = (r["status"], r.get("run_state"))
        if admitted:
            arm_status[(k, "%s|%s" % (method, pol))][seed] = (r["status"], r.get("run_state"))
        for h in r.get("history") or []:
            arm_status[(k, "%s[%s]|%s" % (method, h["cohort"], pol))][seed] = ("UNQUALIFIED", h["run_state"])
    return arm_status


def recompute_named(agg_dir, coverage_json, frozen_json, *, adapted_json: Sequence | Mapping = ()) -> dict:
    """The STATIC-5 part of receipt R04 (class T1, gate 1e-12): the frozen named comparisons recomputed from the stored
    per-record export of an aggregate with the frozen B / seed, compared row by row with the stored named.csv (and, with
    ``adapted_json`` {method: adapted frozen file path}, named_adapted.csv). Returns the comparison counts and the maxima."""
    frozen = json.loads(Path(frozen_json).read_text(encoding="utf-8"))
    check_frozen_named(frozen)
    cov = json.loads(Path(coverage_json).read_text(encoding="utf-8"))
    pops, vec, cvec = load_per_record_export(agg_dir)
    arm_status = arm_status_from_coverage(cov)
    adapted = dict(adapted_json) if isinstance(adapted_json, Mapping) else {}
    arm_methods = [adapted_name(m) for m in adapted]
    out = {"families": {}}
    fams = [("named.csv", frozen["named_comparisons"]["comparisons"])]
    for m, p in sorted(adapted.items()):
        fams.append(("named_adapted.csv", json.loads(Path(p).read_text(encoding="utf-8"))["named_comparisons"]["comparisons"]))
    for fname, comps in fams:
        stored = read_named_csv(Path(agg_dir) / fname)
        mine = compare_named(comps, pops, vec, cvec, arm_status, arm_methods)
        n_rows, n_status_diff, max_abs = 0, 0, 0.0
        for row in mine:
            st = stored.get(row[0])
            n_rows += 1
            if st is None or _fmt(row[7]) != st["status"]:
                n_status_diff += 1
                continue
            for j, col in enumerate(NAMED_COLS[8:], start=8):
                a, b = row[j], st[col]
                if col == "seed_diffs" and a is not None and b not in ("", None):
                    da, db = json.loads(a), json.loads(b)
                    if set(da) != set(db) or any((da[s] is None) != (db[s] is None) for s in da):
                        n_status_diff += 1
                        break
                    for s_ in da:
                        if da[s_] is not None:
                            max_abs = max(max_abs, abs(float(da[s_]) - float(db[s_])))
                elif isinstance(a, float) and not isinstance(a, bool) and b not in ("", None):
                    max_abs = max(max_abs, abs(a - float(b)))
                elif _fmt(a) != b:
                    n_status_diff += 1
                    break
        out["families"][fname] = {"rows": n_rows, "stored_rows": len(stored), "status_or_field_differences": n_status_diff,
                                  "max_abs_numeric_difference": max_abs, "by_state": dict(_by_state(mine))}
    out["gate"] = "T1: identical statuses and fields; numeric differences <= 1e-12 (stored values are repr() of float64)"
    out["passed"] = all(f["status_or_field_differences"] == 0 and f["max_abs_numeric_difference"] <= 1e-12 and f["rows"] == f["stored_rows"]
                        for f in out["families"].values())
    return out


def describe() -> dict:
    comps = named_comparisons()
    return {"source": dict(SOURCE), "slots": len(plan()), "named_comparisons": len(comps),
            "per_block": dict(Counter(c["block"] for c in comps)),
            "adapted_family_rino": len(adapted_comparisons(comps, "RINO", ADMITTABLE["rino"]["settings"])),
            "statuses": list(STATUSES), "usable": list(USABLE), "bootstrap": {"B": BOOT, "seed": BOOT_SEED},
            "roots_env": dict(ENV)}


__all__ = ["ADMITTED", "ADM_COLS", "BOOT", "BOOT_SEED", "COV_COLS", "EXPECTED_N", "FNO2X2", "KNOWN_PATHOLOGIES", "METHODS", "NAMED_COLS",
           "NOTES", "PAIRS", "POLICIES", "Roots", "RootMissing", "SEEDS", "SETTING", "SETTINGS", "SOURCE", "STATUSES", "USABLE",
           "VIEWS_RPB", "VIEWS_V2", "adapted_comparisons", "adapted_frozen_document", "admissions", "aggregate", "arm_status_from_coverage",
           "check_frozen_named", "compare_named", "cover_slot", "coverage", "describe", "detect", "freeze", "frozen_document",
           "load_per_record_export", "named_comparisons", "own_views", "plan", "protocol", "read_named_csv", "recompute_named",
           "require_frozen", "rino_verdict", "write_aggregate", "write_coverage"]
