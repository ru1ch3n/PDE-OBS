"""SDIFT local adaptation (component F05): results-only readers and a plugin protocol (``pdeobs-bench/1``, phase 2, part C).

Tier R. PI decision 2 is open, so F05 has a reader and a protocol only; PDE-OBS has no executable SDIFT path. Card: method key
``method:sdift_local``, method status ``unqualified``, label ``unqualified_local_adaptation`` (the Stage A verdict, s8 v1 and v2),
permissions P-FCST (frame 0 observed at the cells of a layout; frames 1-3 predicted) and P-PRIOR-FRAMES (a prior fitted on
complete TRAINING frames 0-3; only frame 0 conditions at test time).

Cohorts
  rev  rev_sdift_v1 (REV-SDIFT): V2 NS medium (ell009) and rough (ell0025); 300 test parents, 100 per regime (the id rule of
       :func:`rev_population`); views U256 / C256 / L256 / U1024 (layout rep 0, the October ``<view>__rep0`` blocks); 8 posterior
       draws; seeds 1101-1103
  x5   x5-20261110: stageA_sdift/forecast5 (FORECAST-5 2D families heat / burgers / reaction_diffusion / navier_stokes; 200 test
       records x 9 views x 8 draws, seeds 1101-1103; dev seed 9101 on the 300 dev-val records) and the SDIFT rows of the FC5
       aggregate. A labelled local adaptation admitted by PI decision E-0019. KS (native 1D) is a recorded gap.

Readers (read only; files are never modified; every other layout is refused). Every row carries cohort, method ``sdift_local``,
method status ``unqualified``, the permissions and the label. The label rides in ``policy``: PerRecordTable has no free label
column, and SDIFT has no layout training policy (its prior never sees an observation layout). Metric names are
``<base>__draw<d>`` (one posterior draw), ``<base>__mean_of_draws`` (the score of the mean of the draws) and
``<base>__expected_single`` (the record mean over its draws); bases rel_l2_joint, rel_l2_h1-h3 and the stored diagnostics. A
stored failure or a non-finite value is kept with status "failed": nothing is dropped and denominators never change.
  read_rev_per_record   rev_sdift_v1/<slice>/per_record_s<seed>.csv.gz
  read_x5_per_record    stageA_sdift/forecast5/<family>/s<seed>/per_record_s<seed>.csv.gz (also chunk_<view>, dev/dev_<cand>_<view>)
  read_fc5_aggregate    fc5/aggregate/<tag>/per_record_fc5.csv.gz: the admitted SDIFT rows (sdift_adapt, sdift_adapt_single) only
  read_per_record       one of the three, chosen by the header
  read_verdict, read_frozen_gates, read_admission, read_gap, read_rev_population, read_x5_summary   the JSON records
  population_report, require_population   counts, unique ids, ids sha256 (pdeobs.revision.contracts.ids_sha256)
  rev_population        the stored id rule of the follow-up population (identities only, no data)
  expected_single       the FC5 per-record rule for the expected single draw
  find_files            the stored files under a results root (nothing is opened)

Plugin protocol: the user's OWN implementation, never the upstream code. SDIFTPlugin (typing.Protocol), SDIFTPluginBase (ABC),
check_plugin, load_plugin("package.module:attr"), fit_plugin, as_predictor (a bench Predictor for FieldInputs task="forecast",
horizon 3, output (N, T, H, W, C)), plugin_labels. Every prediction made through a plugin carries PLUGIN_LABEL.

Sources (stored formats, ids, labels and verdict schemas only; read for this port, never imported, executed or ported):
  reb/sdift.py:21-34 (slices, views, draws, parents per regime), :89-96 and :464 (population rule), :340-344 (layout rep 0),
    :386 / :395 (single / mean rows), :401 (HEADER), :465-472 (test_population.json, per_record_s<seed>.csv.gz)
  reb/common.py:61-64 (seed64), :99-111 (write_csv_gz); reb/aggregate_rest.py:220-282 (summary.csv, analysis.json)
  reb/registry.py:96-98, run_registry.csv:26-31 (file names, run ids, seeds 1101-1103)
  rex/sdift_fc5.py:53-86 (families, views, seeds, label, KS gap, HEADER), :332-353 (rows), :388-413 (admission.json, gap.json),
    :497-504 (dev files), :556-616 (per_record_s<seed>.csv.gz, summary.json)
  rex/sdift_qual.py:257-259 (population records), :1055 (Stage A record header), :1061-1098 (frozen_gates.json),
    :2635-2680 and :2738-2798 (verdict.json)
  rex/fc5.py:83-91 (admission keys), :238-242 (record key), :1945-1956 (admit_<method>.json), :2001-2045 (adapted loader),
    :2280-2297 (per_record_fc5.csv.gz); rex/paths.py:20-35 (roots, cohort)
  audit-20261108/tables/result_file_digests.tsv:539-567 (REV_SHA256; also rex/sdift_qual.py:101-132)
  api/API_COVERAGE_AND_DESIGN.md rows F05 (189), 2.10 (282), 3.7 (578-579), R17 (637), 3.9 (646-648)

Licence (LICENCE below): the upstream OceanSTARLab/SDIFT @fa0eddeb has no licence. This module contains no SDIFT code, notebook
cell, demo file, upstream class name or weights, and imports neither the upstream clone nor the campaign code built around it. It
reads PDE-OBS result files; it is PDE-OBS own code (MIT).
"""
from __future__ import annotations

import abc
import csv
import gzip
import hashlib
import importlib
import inspect
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from ..revision.contracts import ids_sha256
from ..revision.v2spec import REGIMES as V2_REGIMES
from ..revision.v2spec import parent_id as v2_parent_id
from ..revision.v2spec import split_range as v2_split_range
from .records import PerRecordTable
from .rules import scrub, sha256_file

# ---------------------------------------------------------------------------------------------------------------- card
COMPONENT = "F05"
METHOD = "sdift_local"
METHOD_KEY = "method:" + METHOD
METHOD_STATUS = "unqualified"
LABEL = "unqualified_local_adaptation"
PERMISSIONS = ("P-FCST", "P-PRIOR-FRAMES")
COHORTS = {"rev": "rev_sdift_v1", "x5": "x5-20261110"}
VERDICTS = ("qualified", LABEL)
ADMISSION_LABEL = "SDIFT, local adaptation (unqualified, s8 v2)"          # rex/sdift_fc5.py:75
DECISION = "E-0019"                                                        # rex/sdift_fc5.py:76
UPSTREAM = "OceanSTARLab/SDIFT @fa0eddeb (Chen et al., NeurIPS 2025, arXiv:2505.09284)"
TASK = ("forecast: frame 0 observed at the cells of a layout -> frames 1-3 predicted (horizon 3, no teacher forcing). Test-time input: "
        "the frame-0 values at the available cells only (P-FCST). A prior may be fitted on complete TRAINING frames 0-3 (P-PRIOR-FRAMES).")
LICENCE = ("The upstream repository " + UPSTREAM + " has no licence: no LICENSE file, GitHub licence null (checked 2026-11-08). The "
           "campaign used it for internal evaluation only, imported at run time from a clone on compute storage. PDE-OBS redistributes "
           "nothing of it; this module contains none of it and imports neither the clone nor the campaign code built around it.")
WHY_RESULTS_ONLY = ("SDIFT has no executable path in PDE-OBS. Without a licence the upstream code, notebook, demo files and trained "
                    "weights cannot be redistributed, and the campaign code (reb/sdift.py, rex/sdift_qual.py, rex/sdift_fc5.py) is built "
                    "around the upstream classes, so even a wrapper that imports a user's clone stays internal. PDE-OBS therefore "
                    "publishes the stored per-record results with their labels and the Stage A verdict and admission records, plus a "
                    "plugin protocol through which a user runs their OWN implementation under the same task and permissions.")
NEVER_REDISTRIBUTED = ("any source file of the upstream clone " + UPSTREAM,
                       "upstream notebook cells",
                       "upstream demo files (shipped data and checkpoints)",
                       "upstream class or function names as PDE-OBS API",
                       "trained weights of any campaign SDIFT pipeline (ftm.pt, gpsd.pt)",
                       "the campaign wrappers around the upstream (reb/sdift.py, rex/sdift_qual.py, rex/sdift_fc5.py), as code or as a "
                       "bridge")
VERDICT_NOTE = ("Stage A qualification (x5-20261110), s8 v1 and v2: unqualified_local_adaptation. G1 settings pass; G2 sampler "
                "equivalence, G3 stability (no recipe eligible) and G4 multi-time fail. rev_sdift_v1 keeps its recorded results and "
                "labels.")
ADMISSION_NOTE = ("PI decision E-0019: SDIFT enters FORECAST-5 as a labelled local adaptation, label '" + ADMISSION_LABEL + "'; FC5 "
                  "method keys sdift_adapt (mean of the draws) and sdift_adapt_single (expected single draw); never pooled with "
                  "qualified methods.")
GAP_NOTE = "native 1D SDIFT was not built: the upstream components are 2D by construction (a recorded gap, reported MISSING)"
PLUGIN_NOTE = ("SDIFTPlugin: the user's own implementation fits a prior on complete TRAINING frames 0-3 (fit_prior) and predicts frames "
               "1..H from frame-0 observations only (predict). It declares exactly P-FCST and P-PRIOR-FRAMES and the licence of its own "
               "code. load_plugin imports the user's module (never SDIFT); as_predictor wraps it as a bench Predictor.")
PLUGIN_LABEL = ("user plugin: not the campaign SDIFT; the unqualified_local_adaptation status and the stored SDIFT results do not "
                "transfer to it")
RECEIPT_NOTE = ("R17: results reader only. Schema, population, ids and labels of the rev_sdift_v1 and stageA_sdift/forecast5 per-record "
                "files (and the SDIFT rows of the FC5 aggregate); class T0 (counts, ids); no upstream code is executed by the public API.")

# ---------------------------------------------------------------------------------------------------------------- layouts
STORED_STATUSES = ("ok", "numerical_failure")
KINDS = ("single", "mean_of_draws")
# rev_sdift_v1 (reb/sdift.py:21-34, 401; seeds: run_registry.csv:26-31)
REV_HEADER = ("view", "kind", "draw", "sample_id", "regime", "status", "rel_l2_joint", "h1", "h2", "h3", "u0_rel_l2")
REV_SLICES = {"ns_medium": "ell009", "ns_rough": "ell0025"}
REV_VIEWS = ("U256", "C256", "L256", "U1024")
REV_SEEDS = (1101, 1102, 1103)
REV_DRAWS = 8
REV_PER_REGIME = 100
REV_RECORDS = 300
REV_RUN = "REV-SDIFT__{slice}__SDIFT__shared_prior_frames0to3__s{seed}"
# sha256 of the stored follow-up files, from the evidence audit (audit-20261108/tables/result_file_digests.tsv:539-567)
REV_SHA256 = {
    "analysis.json": "8cd86a88ce505a3ad8e7a47cf16b29869dd44c95e57b4b324e18a5e68a19d35e",
    "summary.csv": "dc833555ea131b85df14968ecc6978b4800a303692dfaada8b0891a7381b179e",
    "ns_medium/test_population.json": "e959076aeaf59aa4b9f611bdcdb94b1023d1dafb24dde8fdb616e41b17770797",
    "ns_medium/per_record_s1101.csv.gz": "158e065398c3f723952bb6ad9f77588c93a5cf4135c3a285e711939adb39e14d",
    "ns_medium/per_record_s1102.csv.gz": "754c5ac5258b22fa85588efc4d83362f049da53a45797c759b3582f6e499b324",
    "ns_medium/per_record_s1103.csv.gz": "237067412323306ae92b5527b73cb5f618eabf9c29f6c5af3ee17bafb4b8d2d5",
    "ns_rough/test_population.json": "4a496df6b3a0e0a418ee1bb462cf7ceeabb492e8b60b3f11e0c5f20d9972fb75",
    "ns_rough/per_record_s1101.csv.gz": "e891c1827caecfa6e56b4084d2a3eb4fd949b8267615881be9819e7c90ab67dd",
    "ns_rough/per_record_s1102.csv.gz": "180cae93785c8c6ffde489a4d607b5c06032f02e659c859c4f56fbec913689b6",
    "ns_rough/per_record_s1103.csv.gz": "b273968fc1a20855f8e9f66e3b65c1da197e49ee1e83df9f139aad75ef65ff54",
}
# stageA_sdift/forecast5 (rex/sdift_fc5.py:53-86)
X5_HEADER = ("family", "view", "seed", "sample_id", "regime", "status", "rel_l2_joint", "h1", "h2", "h3", "kind", "draw", "recipe",
             "u0_rel_l2", "r_obs", "diverged", "n_draws_nonfinite", "n_draws_diverged")
X5_FAMILIES = ("heat", "burgers", "reaction_diffusion", "navier_stokes")
X5_GAP_FAMILY = "kuramoto_sivashinsky"
X5_VIEWS = ("R50", "H", "CL", "R65", "R80", "BL", "LI", "V", "BD")
X5_PRIMARY = ("R50", "H", "CL")
X5_SEEDS = (1101, 1102, 1103)
X5_DEV_SEED = 9101
X5_N_TEST = 200
X5_N_DEV_VAL = 300
X5_DRAWS = 8
X5_RUN = "X5-FC5__{family}__SDIFT__s{seed}"
X5_DEV_RUN = "X5-FC5-DEV__{family}__SDIFT__{recipe}__s{seed}"
# FC5 aggregate (rex/fc5.py:83-91, 2294-2296)
FC5_HEADER = ("family", "view", "method", "seed", "record", "regime", "rel_l2_joint", "h1", "h2", "h3", "cohort", "information")
FC5_ADMISSION_COLUMNS = ("admission", "decision", "adaptation_label", "verdict")
FC5_METHODS = {"sdift_adapt": "mean_of_draws", "sdift_adapt_single": "expected_single"}
FC5_QUALIFIED_KEYS = ("sdift", "sdift_single")
FC5_ADMITTED = "ADAPTATION-ADMITTED"
FC5_ADMISSION_SCHEMA = "rex.fc5.admission/1"
# Stage A qualification records (rex/sdift_qual.py:1055): validation diagnostics behind the verdict, refused as results
STAGEA_RECORD_HEADER = ("arm", "view", "draw", "sample_id", "parent_id", "regime", "status", "e0", "efc", "h1", "h2", "h3", "r_obs")
LAYOUTS = {
    "rev_sdift_v1": {"header": REV_HEADER, "path": "rev_sdift_v1/<slice>/per_record_s<seed>.csv.gz",
                     "source": "reb/sdift.py:386, 395, 401, 470"},
    "x5_forecast5": {"header": X5_HEADER, "path": "stageA_sdift/forecast5/<family>/s<seed>/per_record_s<seed>.csv.gz",
                     "source": "rex/sdift_fc5.py:85-86, 332-353, 606"},
    "x5_fc5_aggregate": {"header": FC5_HEADER + FC5_ADMISSION_COLUMNS, "path": "fc5/aggregate/<tag>/per_record_fc5.csv.gz",
                         "source": "rex/fc5.py:2280-2297"},
}
ERROR_COLUMNS = ("rel_l2_joint", "h1", "h2", "h3")
COUNT_COLUMNS = ("diverged", "n_draws_nonfinite", "n_draws_diverged")
BASE_OF = {"rel_l2_joint": "rel_l2_joint", "h1": "rel_l2_h1", "h2": "rel_l2_h2", "h3": "rel_l2_h3", "u0_rel_l2": "u0_rel_l2",
           "r_obs": "r_obs", "diverged": "diverged", "n_draws_nonfinite": "n_draws_nonfinite", "n_draws_diverged": "n_draws_diverged"}
BASE_METRICS = tuple(BASE_OF.values())
ERROR_METRICS = ("rel_l2_joint", "rel_l2_h1", "rel_l2_h2", "rel_l2_h3")
REV_SINGLE = ERROR_COLUMNS + ("u0_rel_l2",)
REV_MEAN = ERROR_COLUMNS
X5_SINGLE = ERROR_COLUMNS + ("u0_rel_l2", "r_obs", "diverged")
X5_MEAN = ERROR_COLUMNS + ("n_draws_nonfinite", "n_draws_diverged")
GATES = ("G1_settings", "G2_equivalence", "G3_stability", "G4_multitime")
GATE_STATUSES = ("pass", "fail", "missing")

_REV_FILE = re.compile(r"^per_record_s(\d+)\.csv(?:\.gz)?$")
_X5_PER_RECORD = _REV_FILE
_X5_CHUNK = re.compile(r"^chunk_([A-Za-z0-9]+)\.csv(?:\.gz)?$")
_X5_DEV = re.compile(r"^dev_(.+)_([A-Za-z0-9]+)\.csv(?:\.gz)?$")
_V2_NS_ID = re.compile(r"^rev8k-v2/ns/(low|medium|high)/(\d{5})/(ell\d+)$")


class SDIFTLayoutError(ValueError):
    """A file that is not one of the stored SDIFT layouts, or is inconsistent with it (refused, never guessed)."""


class SDIFTLabelError(SDIFTLayoutError):
    """A record whose verdict, admission, cohort or label differs from the F05 card (refused rather than relabelled)."""


class PopulationMismatch(ValueError):
    """Counts, ids or regimes differ from the expected population."""


class SDIFTPluginError(TypeError):
    """A plugin that does not satisfy the protocol, declares other permissions, or is (or imports) SDIFT itself."""


def card() -> dict[str, Any]:
    """The F05 card text: why results-only, what is never redistributed, the layouts, the plugin protocol and the receipt."""
    from .catalog import COMPONENTS
    out: dict[str, Any] = {
        "component": COMPONENT, "name": "SDIFT local adaptation", "tier": "R", "availability": "results_only", "method_key": METHOD_KEY,
        "method_status": METHOD_STATUS, "label": LABEL, "permissions": list(PERMISSIONS), "cohorts": dict(COHORTS), "task": TASK,
        "verdict": VERDICT_NOTE, "admission": ADMISSION_NOTE, "gaps": {X5_GAP_FAMILY: GAP_NOTE}, "why_results_only": WHY_RESULTS_ONLY,
        "licence": LICENCE, "never_redistributed": list(NEVER_REDISTRIBUTED), "plugin": PLUGIN_NOTE, "plugin_label": PLUGIN_LABEL,
        "layouts": {k: {"path": v["path"], "header": list(v["header"]), "source": v["source"]} for k, v in LAYOUTS.items()},
        "receipt": RECEIPT_NOTE}
    c = COMPONENTS.get(COMPONENT)
    if c is not None:
        out["catalogue"] = c.to_dict()
    return out


# ---------------------------------------------------------------------------------------------------------------- helpers
def metric_name(base: str, kind: str, draw: int | None = None) -> str:
    """``<base>__draw<d>`` (kind single), ``<base>__mean_of_draws`` or ``<base>__expected_single``."""
    if base not in BASE_METRICS:
        raise ValueError(f"unknown SDIFT metric base {base!r}; bases: {BASE_METRICS}")
    if kind == "single":
        if draw is None or int(draw) < 0:
            raise ValueError("a single-draw metric names its draw")
        return f"{base}__draw{int(draw)}"
    if kind in ("mean_of_draws", "expected_single"):
        return f"{base}__{kind}"
    raise ValueError(f"unknown kind {kind!r}")


def parse_metric(name: str) -> tuple[str, str, int | None]:
    """(base, kind, draw) of an SDIFT metric name; kind is single (with its draw), mean_of_draws or expected_single."""
    base, sep, tail = str(name).rpartition("__")
    if sep and base in BASE_METRICS:
        if tail in ("mean_of_draws", "expected_single"):
            return base, tail, None
        if tail.startswith("draw") and tail[4:].isdigit():
            return base, "single", int(tail[4:])
    raise ValueError(f"{name!r} is not an SDIFT metric name (<base>__draw<d> | <base>__mean_of_draws | <base>__expected_single)")


def record_key(sample_id: Any) -> str:
    """The FC5 aggregate record key of a record id (rex.fc5.rid, rex/fc5.py:238-242): its last two parts, '<regime>/<index>'."""
    s = str(sample_id).replace("\\", "/")
    p = [x for x in s.split("/") if x]
    return "/".join(p[-2:]) if len(p) >= 2 else s


def _open_text(path):
    p = str(path)
    return gzip.open(p, "rt", encoding="utf-8", newline="") if p.endswith(".gz") else open(p, "r", encoding="utf-8", newline="")


def _header(path) -> tuple[str, ...]:
    with _open_text(path) as fh:
        row = next(csv.reader(fh), None)
    if not row:
        raise SDIFTLayoutError(f"{path}: empty file")
    return tuple(row)


def _records(path, header: Sequence[str]):
    """(line number, {column: text}) of every data row; every row must have as many fields as the header."""
    with _open_text(path) as fh:
        rd = csv.reader(fh)
        got = tuple(next(rd, None) or ())
        if got[:len(header)] != tuple(header):
            raise SDIFTLayoutError(f"{path}: header {list(got)} does not start with {list(header)}")
        for line, row in enumerate(rd, start=2):
            if len(row) != len(got):
                raise SDIFTLayoutError(f"{path}:{line}: {len(row)} fields, the header has {len(got)}")
            yield line, dict(zip(got, row))


def _not_layout(p, header, name: str) -> str:
    lay = LAYOUTS[name]
    return f"{p}: header {list(header)} is not the {name} layout {list(lay['header'])} ({lay['source']})"


def _num(text: str, what: str, where: str) -> float:
    s = (text or "").strip()
    if not s:
        return math.nan
    try:
        return float(s)
    except ValueError:
        raise SDIFTLayoutError(f"{where}: {what} {text!r} is not a number") from None


def _int(text: str, what: str, where: str) -> int:
    s = (text or "").strip()
    if not re.fullmatch(r"-?\d+", s):
        raise SDIFTLayoutError(f"{where}: {what} {text!r} is not an integer")
    return int(s)


def _empty(rec: Mapping[str, str], cols: Sequence[str], kind: str, where: str) -> None:
    for c in cols:
        if (rec.get(c) or "").strip():
            raise SDIFTLayoutError(f"{where}: column {c} holds {rec[c]!r}; the {kind} rows of this layout leave it empty")


def _wanted(metrics: Any, allowed: Sequence[str] = BASE_METRICS) -> frozenset[str] | None:
    if metrics is None or metrics == "all":
        return None
    m = (metrics,) if isinstance(metrics, str) else tuple(metrics)
    bad = [x for x in m if x not in allowed]
    if bad or not m:
        raise ValueError(f"metrics {bad or m}: choose from {tuple(allowed)} or 'all'")
    return frozenset(m)


def _kinds(kinds: Any) -> frozenset[str]:
    k = (kinds,) if isinstance(kinds, str) else tuple(kinds)
    bad = [x for x in k if x not in KINDS]
    if bad or not k:
        raise ValueError(f"kinds {bad or k}: choose from {KINDS}")
    return frozenset(k)


def _source(p: Path, layout: str, cohort: str, **extra: Any) -> dict[str, Any]:
    return {"path": str(p), "layout": layout, "layout_source": LAYOUTS[layout]["source"], "sha256": sha256_file(p), "component": COMPONENT,
            "method_key": METHOD_KEY, "method_status": METHOD_STATUS, "label": LABEL, "permissions": list(PERMISSIONS),
            "campaign_cohort": COHORTS[cohort], **extra}


def _emit(t: PerRecordTable, labels: Mapping[str, Any], kind: str, draw: int | None, columns: Sequence[str], rec: Mapping[str, str],
          failed: bool, want: frozenset[str] | None, where: str, tally: dict[str, int], keep: bool = True) -> None:
    """Rows of one stored line: every column is parsed (schema check) whether or not it is kept. Errors and diagnostics of a stored
    failure get status "failed"; a non-finite value of an "ok" line is kept as a failure and counted; counts / flags stay as stored."""
    for col in columns:
        base = BASE_OF[col]
        if col in COUNT_COLUMNS:
            v, status = float(_int(rec[col], col, where)), None
        else:
            v = _num(rec[col], col, where)
            if failed:
                status = "failed"
                if col in ERROR_COLUMNS and math.isfinite(v):
                    tally["failed_values_finite"] += 1
            else:
                status = None
                if not math.isfinite(v):
                    tally["ok_values_nonfinite"] += 1
        if keep and (want is None or base in want):
            t.add(metric=metric_name(base, kind, draw), value=v, status=status, **labels)


def _structure(singles: Mapping, means: Mapping, *, mean_draw_is_count: bool, count_check: bool) -> tuple[list[str], int, dict]:
    """Complete blocks: every (view, record) has draws 0..D-1 and one mean_of_draws row; every view covers the same records.
    singles[(view, id)] = {draw: (failed, diverged)}; means[(view, id)] = (failed, stored draw, n_draws_nonfinite, n_draws_diverged)."""
    problems: list[str] = []
    keys = set(singles) | set(means)
    d = 1 + max((max(v) for v in singles.values() if v), default=-1)
    for key in sorted(keys):
        ds = singles.get(key, {})
        if set(ds) != set(range(d)):
            problems.append(f"{key[0]} {key[1]}: draws {sorted(ds)}, expected 0-{d - 1}")
        m = means.get(key)
        if m is None:
            problems.append(f"{key[0]} {key[1]}: no mean_of_draws row")
            continue
        if mean_draw_is_count and m[1] != len(ds):
            problems.append(f"{key[0]} {key[1]}: the mean_of_draws row says {m[1]} draws, the file holds {len(ds)}")
        if count_check:
            nf, dv = sum(1 for x in ds.values() if x[0]), sum(x[1] for x in ds.values())
            if (m[2], m[3]) != (nf, dv):
                problems.append(f"{key[0]} {key[1]}: n_draws_nonfinite / n_draws_diverged {m[2]} / {m[3]} != {nf} / {dv} of its draws")
    by_view: dict[str, set] = {}
    for v, s in keys:
        by_view.setdefault(v, set()).add(s)
    if len({frozenset(x) for x in by_view.values()}) > 1:
        problems.append(f"the views cover different records ({ {v: len(x) for v, x in by_view.items()} })")
    return problems, d, by_view


def _checks(tally, fails, regimes, problems, d, by_view, views, **extra) -> dict[str, Any]:
    per: dict[str, int] = {}
    for g in regimes.values():
        per[g or "all"] = per.get(g or "all", 0) + 1
    return {"csv_rows": tally["csv_rows"], "records": len(regimes), "views": [v for v in views if v in by_view], "draws": d,
            "stored_failures": dict(fails), "ok_values_nonfinite": tally["ok_values_nonfinite"],
            "failed_values_finite": tally["failed_values_finite"], "ids_sha256": ids_sha256(regimes), "regimes": dict(sorted(per.items())),
            "problems": problems, **extra}


def _check_rev_id(sid: str, regime: str, ell: str, where: str) -> None:
    m = _V2_NS_ID.match(sid)
    if m is None:
        raise SDIFTLayoutError(f"{where}: {sid!r} is not a V2 NS record id (rev8k-v2/ns/<regime>/<ordinal>/<ell>)")
    if m.group(1) != regime:
        raise SDIFTLayoutError(f"{where}: regime column {regime!r}, the id says {m.group(1)!r}")
    if m.group(3) != ell:
        raise SDIFTLayoutError(f"{where}: {sid} is an {m.group(3)} record, the slice holds {ell} records")
    lo, hi = v2_split_range("test")
    if not lo <= int(m.group(2)) < hi:
        raise SDIFTLayoutError(f"{where}: {sid} is not a V2 test parent (ordinals {lo}-{hi - 1})")


def _check_paper_id(sid: str, family: str, regime: str, where: str) -> None:
    """A full paper id seed-<s>/<pde>/<boundary>/<setting>/<regime>/<index> of the family, or a record key <regime>/<index>."""
    parts = [x for x in str(sid).replace("\\", "/").split("/") if x]
    if len(parts) == 6 and parts[0].startswith("seed-"):
        if parts[1] != family:
            raise SDIFTLayoutError(f"{where}: {sid!r} is a {parts[1]} record, the row says {family}")
        if regime and parts[4] != regime:
            raise SDIFTLayoutError(f"{where}: regime column {regime!r}, the id says {parts[4]!r}")
        return
    if len(parts) == 2:
        if regime and parts[0] != regime:
            raise SDIFTLayoutError(f"{where}: regime column {regime!r}, the record key says {parts[0]!r}")
        return
    raise SDIFTLayoutError(f"{where}: {sid!r} is neither a paper record id (seed-<s>/<pde>/<boundary>/<setting>/<regime>/<index>) nor a "
                           "record key <regime>/<index>")


# ---------------------------------------------------------------------------------------------------------------- per-record readers
def _rev_where(p: Path, slice_name: str | None, seed: int | None) -> tuple[str, int]:
    m = _REV_FILE.match(p.name)
    path_slice = p.parent.name if p.parent.name in REV_SLICES else None
    path_seed = int(m.group(1)) if m else None
    if slice_name is not None and path_slice is not None and slice_name != path_slice:
        raise SDIFTLayoutError(f"{p}: slice_name={slice_name!r} but the file lies in {path_slice}/")
    if seed is not None and path_seed is not None and int(seed) != path_seed:
        raise SDIFTLayoutError(f"{p}: seed={seed} but the file is named for seed {path_seed}")
    sl = slice_name if slice_name is not None else path_slice
    sd = int(seed) if seed is not None else path_seed
    if sl not in REV_SLICES:
        raise SDIFTLayoutError(f"{p}: the slice comes from the stored path <slice>/per_record_s<seed>.csv.gz (reb/aggregate_rest.py:226) "
                               f"or slice_name= ({sorted(REV_SLICES)}); got {sl!r}")
    if sd is None:
        raise SDIFTLayoutError(f"{p}: the seed comes from the stored name per_record_s<seed>.csv.gz or seed=")
    if sd not in REV_SEEDS:
        raise SDIFTLayoutError(f"{p}: seed {sd} is not a formal seed of rev_sdift_v1 {REV_SEEDS}")
    return sl, sd


def read_rev_per_record(path: str | Path, *, slice_name: str | None = None, seed: int | None = None, metrics: Any = "all",
                        kinds: Any = KINDS, strict: bool = True) -> PerRecordTable:
    """A rev_sdift_v1 per-record file (header reb/sdift.py:401; rows :386 single, :395 mean of the draws). The file has no slice or
    seed column: both come from the stored path ``<slice>/per_record_s<seed>.csv.gz`` (or ``slice_name=`` / ``seed=``). Ids must be
    V2 NS test records of the slice with the stored regime. ``metrics`` ('all' or bases), ``kinds`` (single, mean_of_draws) select
    rows; every line is parsed regardless. ``strict`` refuses incomplete or inconsistent blocks (strict=False lists them in
    ``source['checks']['problems']``). Rows: view = the stored layout label (layout rep 0), parent_id = the id without its ell."""
    p = Path(path)
    sl, sd = _rev_where(p, slice_name, seed)
    ell = REV_SLICES[sl]
    h = _header(p)
    if h != REV_HEADER:
        raise SDIFTLayoutError(_not_layout(p, h, "rev_sdift_v1"))
    want, kset = _wanted(metrics), _kinds(kinds)
    fixed = dict(run_id=REV_RUN.format(slice=sl, seed=sd), cohort="rev", method=METHOD, method_status=METHOD_STATUS, policy=LABEL, seed=sd,
                 dataset=f"v2:ns_{ell}_ref128", part="test", permissions=PERMISSIONS)
    t = PerRecordTable(source=_source(p, "rev_sdift_v1", "rev", slice=sl, ell=ell, seed=sd, view_rep=0))
    tally = {"csv_rows": 0, "ok_values_nonfinite": 0, "failed_values_finite": 0}
    fails = {"single": 0, "mean_of_draws": 0}
    seen: set = set()
    singles: dict = {}
    means: dict = {}
    regimes: dict[str, str] = {}
    for line, rec in _records(p, REV_HEADER):
        where = f"{p.name}:{line}"
        tally["csv_rows"] += 1
        view, kind, status, sid, regime = rec["view"], rec["kind"], rec["status"], rec["sample_id"], rec["regime"]
        if kind not in KINDS:
            raise SDIFTLayoutError(f"{where}: kind {kind!r} (stored kinds {KINDS})")
        if status not in STORED_STATUSES:
            raise SDIFTLayoutError(f"{where}: status {status!r} (stored statuses {STORED_STATUSES})")
        if view not in REV_VIEWS:
            raise SDIFTLayoutError(f"{where}: view {view!r} (rev_sdift_v1 views {REV_VIEWS})")
        _check_rev_id(sid, regime, ell, where)
        draw = _int(rec["draw"], "draw", where)
        key = (view, kind, draw, sid)
        if key in seen:
            raise SDIFTLayoutError(f"{where}: repeated record {key}")
        seen.add(key)
        failed = status != "ok"
        if kind == "single":
            singles.setdefault((view, sid), {})[draw] = (failed, 0)
            cols = REV_SINGLE
        else:
            _empty(rec, ("u0_rel_l2",), kind, where)
            means[(view, sid)] = (failed, draw, None, None)
            cols = REV_MEAN
        fails[kind] += int(failed)
        regimes[sid] = regime
        _emit(t, dict(fixed, view=view, sample_id=sid, parent_id=sid.rsplit("/", 1)[0], regime=regime), kind,
              draw if kind == "single" else None, cols, rec, failed, want, where, tally, keep=kind in kset)
    if not seen:
        raise SDIFTLayoutError(f"{p}: no rows")
    problems, d, by_view = _structure(singles, means, mean_draw_is_count=True, count_check=False)
    if problems and strict:
        raise SDIFTLayoutError(f"{p}: {len(problems)} structural problems, e.g. {problems[:3]} (strict=False lists them)")
    t.source["checks"] = _checks(tally, fails, regimes, problems, d, by_view, REV_VIEWS)
    return t


def _x5_name(name: str) -> tuple[str | None, int | None, str | None, str | None]:
    m = _X5_PER_RECORD.match(name)
    if m:
        return "per_record", int(m.group(1)), None, None
    m = _X5_CHUNK.match(name)
    if m:
        return "chunk", None, m.group(1), None
    m = _X5_DEV.match(name)
    if m:
        return "dev", None, m.group(2), m.group(1)
    return None, None, None, None


def _x5_part(p: Path, part: str | None, name_kind, name_seed, name_recipe, seed: int, recipe: str) -> str:
    if name_kind == "per_record" and name_seed != seed:
        raise SDIFTLayoutError(f"{p.name}: the name says seed {name_seed}, the rows say {seed}")
    if name_kind == "dev" and name_recipe != recipe:
        raise SDIFTLayoutError(f"{p.name}: the name says candidate {name_recipe}, the rows say {recipe}")
    inferred = ("dev_val" if name_kind == "dev" else "test" if name_kind in ("per_record", "chunk")
                else "dev_val" if seed == X5_DEV_SEED else "test")
    got = part or inferred
    if got not in ("test", "dev_val"):
        raise SDIFTLayoutError(f"part {got!r}: forecast5 files are test (formal seeds) or dev_val (dev seed {X5_DEV_SEED})")
    if part is not None and name_kind is not None and part != inferred:
        raise SDIFTLayoutError(f"{p.name}: part={part!r} but the stored name is a {inferred} file")
    if got == "dev_val" and seed != X5_DEV_SEED:
        raise SDIFTLayoutError(f"{p.name}: dev-val rows come from the development seed {X5_DEV_SEED}, not {seed} "
                               "(rex/sdift_fc5.py:497-499)")
    if got == "test" and seed not in X5_SEEDS:
        raise SDIFTLayoutError(f"{p.name}: test rows come from the formal seeds {X5_SEEDS}, not {seed} (rex/sdift_fc5.py:546-548)")
    return got


def read_x5_per_record(path: str | Path, *, part: str | None = None, metrics: Any = "all", kinds: Any = KINDS,
                       strict: bool = True) -> PerRecordTable:
    """A stageA_sdift/forecast5 per-record file (header rex/sdift_fc5.py:85-86, rows :332-353): ``per_record_s<seed>.csv.gz`` and
    ``chunk_<view>.csv.gz`` (part test, formal seeds) or ``dev/dev_<cand>_<view>.csv.gz`` (part dev_val, dev seed 9101; the
    validation files of the T choice). One family x seed x recipe per file. Single rows add the diagnostics u0_rel_l2 (frame-0
    error of the decoded draw), r_obs (observed-point residual) and the diverged flag (frame-0 error > 2, scored and kept); mean
    rows add n_draws_nonfinite / n_draws_diverged, which must equal the counts of their own draws. KS rows are refused (gap)."""
    p = Path(path)
    h = _header(p)
    if h != X5_HEADER:
        raise SDIFTLayoutError(_not_layout(p, h, "x5_forecast5"))
    want, kset = _wanted(metrics), _kinds(kinds)
    name_kind, name_seed, name_view, name_recipe = _x5_name(p.name)
    t = PerRecordTable()
    tally = {"csv_rows": 0, "ok_values_nonfinite": 0, "failed_values_finite": 0}
    fails = {"single": 0, "mean_of_draws": 0}
    seen: set = set()
    singles: dict = {}
    means: dict = {}
    regimes: dict[str, str] = {}
    fixed: dict[str, Any] = {}
    first: tuple | None = None
    diverged = 0
    for line, rec in _records(p, X5_HEADER):
        where = f"{p.name}:{line}"
        tally["csv_rows"] += 1
        fam = rec["family"]
        if fam == X5_GAP_FAMILY:
            raise SDIFTLabelError(f"{where}: {fam} has no SDIFT rows; native 1D SDIFT is a recorded gap (rex/sdift_fc5.py:78-84)")
        if fam not in X5_FAMILIES:
            raise SDIFTLayoutError(f"{where}: family {fam!r} (FORECAST-5 2D families {X5_FAMILIES})")
        seed = _int(rec["seed"], "seed", where)
        recipe = rec["recipe"].strip()
        if first is None:
            first = (fam, seed, recipe)
            got = _x5_part(p, part, name_kind, name_seed, name_recipe, seed, recipe)
            run = (X5_DEV_RUN if got == "dev_val" else X5_RUN).format(family=fam, recipe=recipe, seed=seed)
            fixed = dict(run_id=run, cohort="x5", method=METHOD, method_status=METHOD_STATUS, policy=LABEL, seed=seed,
                         dataset=f"paper:{fam}", part=got, permissions=PERMISSIONS)
        elif (fam, seed, recipe) != first:
            raise SDIFTLayoutError(f"{where}: (family, seed, recipe) {(fam, seed, recipe)} differs from {first}: one per file")
        view, kind, status, sid, regime = rec["view"], rec["kind"], rec["status"], rec["sample_id"], rec["regime"]
        if view not in X5_VIEWS:
            raise SDIFTLayoutError(f"{where}: view {view!r} (FORECAST-5 2D views {X5_VIEWS})")
        if name_view is not None and view != name_view:
            raise SDIFTLayoutError(f"{where}: view {view} in a file named for view {name_view}")
        if kind not in KINDS:
            raise SDIFTLayoutError(f"{where}: kind {kind!r} (stored kinds {KINDS})")
        if status not in STORED_STATUSES:
            raise SDIFTLayoutError(f"{where}: status {status!r} (stored statuses {STORED_STATUSES})")
        _check_paper_id(sid, fam, regime, where)
        failed = status != "ok"
        if kind == "single":
            draw = _int(rec["draw"], "draw", where)
            _empty(rec, ("n_draws_nonfinite", "n_draws_diverged"), kind, where)
            flag = _int(rec["diverged"], "diverged", where)
            if flag not in (0, 1):
                raise SDIFTLayoutError(f"{where}: diverged {flag} is not a 0 / 1 flag")
            cols = X5_SINGLE
        else:
            draw, flag = None, 0
            _empty(rec, ("draw", "u0_rel_l2", "r_obs", "diverged"), kind, where)
            cols = X5_MEAN
        key = (view, kind, draw, sid)
        if key in seen:
            raise SDIFTLayoutError(f"{where}: repeated record {key}")
        seen.add(key)
        if kind == "single":
            singles.setdefault((view, sid), {})[draw] = (failed, flag)
            diverged += flag
        else:
            means[(view, sid)] = (failed, None, _int(rec["n_draws_nonfinite"], "n_draws_nonfinite", where),
                                  _int(rec["n_draws_diverged"], "n_draws_diverged", where))
        fails[kind] += int(failed)
        regimes[sid] = regime
        _emit(t, dict(fixed, view=view, sample_id=sid, parent_id=None, regime=regime or None), kind, draw, cols, rec, failed, want, where,
              tally, keep=kind in kset)
    if first is None:
        raise SDIFTLayoutError(f"{p}: no rows")
    problems, d, by_view = _structure(singles, means, mean_draw_is_count=False, count_check=True)
    if problems and strict:
        raise SDIFTLayoutError(f"{p}: {len(problems)} structural problems, e.g. {problems[:3]} (strict=False lists them)")
    t.source = _source(p, "x5_forecast5", "x5", family=first[0], seed=first[1], recipe=first[2], part=fixed["part"],
                       admission_label=ADMISSION_LABEL, decision=DECISION)
    t.source["checks"] = _checks(tally, fails, regimes, problems, d, by_view, X5_VIEWS, diverged_draws=diverged, recipe=first[2])
    return t


def read_fc5_aggregate(path: str | Path, *, metrics: Any = "all") -> PerRecordTable:
    """The SDIFT rows of an FC5 aggregate ``per_record_fc5.csv.gz`` (rex/fc5.py:2280-2297): method sdift_adapt (kind mean_of_draws)
    and sdift_adapt_single (kind expected_single). Every other method is skipped and counted. Refused: SDIFT rows without the
    admission columns or with another admission, decision, label, verdict or cohort, KS rows, and the qualified path (sdift /
    sdift_single), which contradicts the recorded verdict. ``sample_id`` is the stored record key '<regime>/<index>' (record_key)."""
    p = Path(path)
    h = _header(p)
    n = len(FC5_HEADER)
    if h[:n] != FC5_HEADER or h[n:] not in ((), FC5_ADMISSION_COLUMNS):
        raise SDIFTLayoutError(_not_layout(p, h, "x5_fc5_aggregate"))
    admitted = h[n:] == FC5_ADMISSION_COLUMNS
    want = _wanted(metrics, ERROR_METRICS)
    expect = {"admission": FC5_ADMITTED, "decision": DECISION, "adaptation_label": ADMISSION_LABEL, "verdict": LABEL}
    t = PerRecordTable()
    skipped: dict[str, int] = {}
    info: dict[str, str] = {}
    seen: set = set()
    nonfinite = 0
    ids: set = set()
    for line, rec in _records(p, FC5_HEADER):
        where = f"{p.name}:{line}"
        m = rec["method"]
        if m in FC5_QUALIFIED_KEYS:
            raise SDIFTLabelError(f"{where}: method {m!r} is the QUALIFIED SDIFT path of the aggregate; the recorded verdict is {LABEL} "
                                  "(s8 v1, v2), so the rows are refused rather than relabelled")
        if m not in FC5_METHODS:
            skipped[m] = skipped.get(m, 0) + 1
            continue
        if not admitted:
            raise SDIFTLabelError(f"{where}: an SDIFT row without the admission columns {FC5_ADMISSION_COLUMNS} (rex/fc5.py:2295-2296)")
        got = {c: rec[c] for c in FC5_ADMISSION_COLUMNS}
        if got != expect:
            raise SDIFTLabelError(f"{where}: admission columns {got} differ from the F05 admission {expect}")
        if rec["cohort"] != COHORTS["x5"]:
            raise SDIFTLabelError(f"{where}: cohort {rec['cohort']!r}, the admitted SDIFT rows are {COHORTS['x5']}")
        fam = rec["family"]
        if fam == X5_GAP_FAMILY:
            raise SDIFTLabelError(f"{where}: {fam} has no SDIFT rows (recorded gap)")
        if fam not in X5_FAMILIES:
            raise SDIFTLayoutError(f"{where}: family {fam!r}")
        if rec["view"] not in X5_VIEWS:
            raise SDIFTLayoutError(f"{where}: view {rec['view']!r}")
        seed = _int(rec["seed"], "seed", where)
        if seed not in X5_SEEDS:
            raise SDIFTLayoutError(f"{where}: seed {seed} is not a formal seed {X5_SEEDS}")
        _check_paper_id(rec["record"], fam, rec["regime"], where)
        key = (fam, rec["view"], m, seed, rec["record"])
        if key in seen:
            raise SDIFTLayoutError(f"{where}: repeated record {key}")
        seen.add(key)
        ids.add(rec["record"])
        info.setdefault(m, rec["information"])
        kind = FC5_METHODS[m]
        labels = dict(run_id=X5_RUN.format(family=fam, seed=seed), cohort="x5", method=METHOD, method_status=METHOD_STATUS, policy=LABEL,
                      seed=seed, dataset=f"paper:{fam}", part="test", view=rec["view"], sample_id=rec["record"], parent_id=None,
                      regime=rec["regime"] or None, permissions=PERMISSIONS)
        for col in ERROR_COLUMNS:
            v = _num(rec[col], col, where)
            nonfinite += int(not math.isfinite(v))
            if want is None or BASE_OF[col] in want:
                t.add(metric=metric_name(BASE_OF[col], kind), value=v, **labels)
    t.source = _source(p, "x5_fc5_aggregate", "x5", admission=dict(expect) if seen else None, information=info, skipped_methods=skipped,
                       checks={"sdift_rows": len(seen), "records": len(ids), "nonfinite_values": nonfinite,
                               "ids_sha256": ids_sha256(ids) if ids else None,
                               "note": "record keys '<regime>/<index>' (rex/fc5.py:238-242); join forecast5 rows through record_key()"})
    return t


def read_per_record(path: str | Path, **kw: Any) -> PerRecordTable:
    """Any stored SDIFT per-record layout, chosen by its header; every other layout is refused (Stage A records with a reason)."""
    h = _header(path)
    if h == REV_HEADER:
        return read_rev_per_record(path, **kw)
    if h == X5_HEADER:
        return read_x5_per_record(path, **kw)
    if h[:len(FC5_HEADER)] == FC5_HEADER:
        return read_fc5_aggregate(path, **kw)
    if h[:len(STAGEA_RECORD_HEADER)] == STAGEA_RECORD_HEADER:
        raise SDIFTLayoutError(f"{path}: a Stage A qualification record file (rex/sdift_qual.py:1055): validation-population diagnostics "
                               "behind the verdict, not results; read the outcome with read_verdict")
    raise SDIFTLayoutError(f"{path}: header {list(h)} is not a stored SDIFT layout ({', '.join(LAYOUTS)})")


def expected_single(table: PerRecordTable) -> PerRecordTable:
    """Per (run, view, record): the mean over its single draws of rel_l2_joint and rel_l2_h1-h3, the rule of the FC5 aggregate
    (rex/fc5.py:2036-2041): joint = numpy mean of the draws in draw order, horizons = the axis-0 mean of the (draws, 3) array, and a
    record with any failed or non-finite draw is a failed record (kept). The follow-up aggregate (reb/aggregate_rest.py:238-254)
    instead skipped failed draws; rev_sdift_v1 has none recorded, so both rules agree there. Metric ``<base>__expected_single``."""
    import numpy as np
    groups: dict[tuple, dict] = {}
    for r in table.rows:
        try:
            base, kind, draw = parse_metric(r["metric"])
        except ValueError:
            continue
        if kind != "single" or base not in ERROR_METRICS:
            continue
        g = groups.setdefault((r["run_id"], r["view"], str(r["sample_id"])), {"row": r, "draws": {}})
        g["draws"].setdefault(draw, {})[base] = r["value"] if r["status"] == "ok" else math.nan
    if not groups:
        raise ValueError("expected_single needs the single-draw rows of rel_l2_joint and rel_l2_h1-h3 (kinds including 'single')")
    if len({tuple(sorted(g["draws"])) for g in groups.values()}) != 1:
        raise PopulationMismatch("records hold different draw sets; the expected single draw needs complete blocks")
    out = PerRecordTable(source=dict(table.source, derived="expected_single: record mean over its draws (rex/fc5.py:2036-2041)"))
    for g in groups.values():
        draws = sorted(g["draws"])
        if any(set(g["draws"][d]) != set(ERROR_METRICS) for d in draws):
            raise ValueError("expected_single needs all four error bases (metrics='all' or ERROR_METRICS)")
        j = [g["draws"][d]["rel_l2_joint"] for d in draws]
        joint = float(np.mean(j)) if all(math.isfinite(x) for x in j) else math.nan
        hs = np.array([[g["draws"][d][b] for b in ERROR_METRICS[1:]] for d in draws], dtype=np.float64)
        hor = [float(x) for x in hs.mean(0)] if np.isfinite(hs).all() else [math.nan] * 3
        r = g["row"]
        labels = {c: r.get(c) for c in ("run_id", "cohort", "method", "method_status", "policy", "seed", "dataset", "part", "view",
                                        "sample_id", "parent_id", "regime", "permissions")}
        for base, v in zip(ERROR_METRICS, [joint] + hor):
            out.add(metric=metric_name(base, "expected_single"), value=v, **labels)
    return out


# ---------------------------------------------------------------------------------------------------------------- populations
def population_report(table: PerRecordTable) -> dict[str, Any]:
    """Counts per (run, view, metric) block: records, uniqueness, failures, regimes and the ids sha256 (sorted ids joined by
    newlines, pdeobs.revision.contracts.ids_sha256), plus whether every block of a run covers the same records."""
    blocks: dict[tuple, dict] = {}
    for r in table.rows:
        b = blocks.setdefault((r["run_id"], r["view"], r["metric"]), {"ids": [], "failed": 0, "regimes": {}})
        b["ids"].append(str(r["sample_id"]))
        b["failed"] += int(r["status"] != "ok")
        g = r.get("regime") or "all"
        b["regimes"][g] = b["regimes"].get(g, 0) + 1
    detail, by_run, dups = [], {}, []
    for (run, view, metric), b in blocks.items():
        uniq = set(b["ids"])
        if len(uniq) != len(b["ids"]):
            dups.append(f"{run} {view} {metric}: {len(b['ids']) - len(uniq)} repeated ids")
        digest = ids_sha256(uniq)
        by_run.setdefault(run, set()).add(digest)
        detail.append({"run_id": run, "view": view, "metric": metric, "n": len(b["ids"]), "unique": len(uniq) == len(b["ids"]),
                       "ids_sha256": digest, "failed": b["failed"], "regimes": dict(sorted(b["regimes"].items()))})
    all_ids = {str(r["sample_id"]) for r in table.rows}
    return {"rows": len(table.rows), "blocks": len(blocks), "records": len(all_ids), "ids_sha256": ids_sha256(all_ids),
            "uniform_within_runs": all(len(v) == 1 for v in by_run.values()), "uniform": len({d["ids_sha256"] for d in detail}) <= 1,
            "duplicates": dups, "failed_rows": sum(d["failed"] for d in detail), "runs": sorted(by_run),
            "views": sorted({d["view"] for d in detail}), "metrics": sorted({d["metric"] for d in detail}), "labels": table.labels(),
            "block_detail": detail}


def require_population(table: PerRecordTable, *, n: int | None = None, per_regime: int | None = None, ids: Sequence[str] | None = None,
                       sha256: str | None = None, views: Sequence[str] | None = None, uniform: bool = True) -> dict[str, Any]:
    """:func:`population_report`, refusing (PopulationMismatch) repeated ids, blocks of one run over different records (``uniform``),
    and any block whose count, per-regime count, id set (``ids``) or ids sha256 (``sha256``) differs from the expectation."""
    rep = population_report(table)
    problems = list(rep["duplicates"])
    if not rep["blocks"]:
        problems.append("the table holds no rows")
    if uniform and not rep["uniform_within_runs"]:
        problems.append("the blocks of one run cover different records")
    want = ids_sha256(ids) if ids is not None else None
    for b in rep["block_detail"]:
        tag = f"{b['run_id']} {b['view']} {b['metric']}"
        if n is not None and b["n"] != int(n):
            problems.append(f"{tag}: {b['n']} records, expected {n}")
        if per_regime is not None and any(c != int(per_regime) for c in b["regimes"].values()):
            problems.append(f"{tag}: per regime {b['regimes']}, expected {per_regime} each")
        if want is not None and b["ids_sha256"] != want:
            problems.append(f"{tag}: the ids differ from the expected population")
        if sha256 is not None and b["ids_sha256"] != sha256:
            problems.append(f"{tag}: ids sha256 {b['ids_sha256'][:12]} != {str(sha256)[:12]}")
    if views is not None and set(rep["views"]) != set(views):
        problems.append(f"views {rep['views']} != {sorted(views)}")
    if problems:
        raise PopulationMismatch(f"{len(problems)} population problems: " + "; ".join(problems[:8]))
    return rep


def rev_population(slice_name: str, part: str = "test", *, per_regime: int = REV_PER_REGIME) -> list[str]:
    """The record ids of the rev_sdift_v1 population from identities only (reb/sdift.py:89-96, 464): per regime, the V2 NS parents of
    the split ordered by (seed64('rev_sdift_population', '<slice>/<part>', parent), parent), the first ``per_regime``; seed64 is
    reb.common.seed64 (= pdeobs.bench.thin.rebuttal_seed64). The stored test_population.json is authoritative; this rule assumes
    every parent of the split is in the store (ordinals 3300-3899 test, 3000-3299 validation; pdeobs.revision.v2spec)."""
    from .thin import rebuttal_seed64
    if slice_name not in REV_SLICES:
        raise KeyError(f"unknown slice {slice_name!r}; slices {sorted(REV_SLICES)}")
    if part not in ("test", "validation"):
        raise ValueError("the follow-up populations are 'test' (final) and 'validation' (development)")
    lo, hi = v2_split_range(part)
    label = f"{slice_name}/{part}"
    out: list[str] = []
    for regime in sorted(V2_REGIMES):
        parents = sorted((v2_parent_id("navier_stokes", regime, o) for o in range(lo, hi)),
                         key=lambda q: (rebuttal_seed64("rev_sdift_population", label, q), q))
        out += [f"{q}/{REV_SLICES[slice_name]}" for q in parents[:int(per_regime)]]
    return sorted(out)


# ---------------------------------------------------------------------------------------------------------------- JSON records
def _json(p: Path) -> tuple[Any, str]:
    raw = p.read_bytes()
    try:
        return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()
    except ValueError as exc:
        raise SDIFTLayoutError(f"{p}: not JSON ({exc})") from None


def read_rev_population(path: str | Path) -> dict[str, Any]:
    """rev_sdift_v1/<slice>/test_population.json (reb/sdift.py:465-466): slice, parents, ids, regimes and the rule; checked for equal
    lengths, unique ids, id = parent + '/' + ell, V2 NS test records and stored regimes."""
    p = Path(path)
    d, sha = _json(p)
    need = ("slice", "parents", "ids", "regimes", "rule")
    if not isinstance(d, dict) or any(k not in d for k in need):
        raise SDIFTLayoutError(f"{p}: not a rev_sdift_v1 population file (keys {need})")
    sl = d["slice"]
    if sl not in REV_SLICES:
        raise SDIFTLayoutError(f"{p}: slice {sl!r}")
    ids, parents, regimes = [str(x) for x in d["ids"]], [str(x) for x in d["parents"]], [str(x) for x in d["regimes"]]
    if not len(ids) == len(parents) == len(regimes):
        raise SDIFTLayoutError(f"{p}: {len(ids)} ids, {len(parents)} parents, {len(regimes)} regimes")
    if len(set(ids)) != len(ids):
        raise PopulationMismatch(f"{p}: repeated ids")
    ell = REV_SLICES[sl]
    per: dict[str, int] = {}
    for i, q, g in zip(ids, parents, regimes):
        _check_rev_id(i, g, ell, p.name)
        if i != f"{q}/{ell}":
            raise SDIFTLayoutError(f"{p}: id {i} is not parent {q} + /{ell}")
        per[g] = per.get(g, 0) + 1
    return {"slice": sl, "n": len(ids), "ids": ids, "ids_sha256": ids_sha256(ids), "per_regime": dict(sorted(per.items())),
            "rule": d["rule"], "sha256": sha, "path": str(p)}


def read_x5_summary(path: str | Path) -> dict[str, Any]:
    """stageA_sdift/forecast5/<family>/s<seed>/summary.json (rex/sdift_fc5.py:611-615): label, recipe, chosen candidate, per-view
    statistics, totals, the per-record file digests and the test population (n, ids sha256 of the sorted ids = ids_sha256)."""
    p = Path(path)
    d, sha = _json(p)
    need = ("cohort", "family", "seed", "label", "recipe", "views", "totals", "files", "population_test")
    if not isinstance(d, dict) or any(k not in d for k in need):
        raise SDIFTLayoutError(f"{p}: not a forecast5 summary (keys {need})")
    if d["cohort"] != COHORTS["x5"] or d["label"] != ADMISSION_LABEL:
        raise SDIFTLabelError(f"{p}: cohort {d['cohort']!r} / label {d['label']!r}, expected {COHORTS['x5']} / {ADMISSION_LABEL!r}")
    if d["family"] not in X5_FAMILIES or int(d["seed"]) not in X5_SEEDS:
        raise SDIFTLayoutError(f"{p}: family {d['family']!r} / seed {d['seed']!r}")
    pop = d["population_test"] or {}
    if "n" not in pop or "ids_sha256" not in pop:
        raise SDIFTLayoutError(f"{p}: population_test without n / ids_sha256")
    choice = d.get("choice") if isinstance(d.get("choice"), dict) else {}
    return {"family": d["family"], "seed": int(d["seed"]), "label": d["label"], "recipe": d["recipe"], "chosen": choice.get("chosen"),
            "choice_sha256": choice.get("sha256"), "views": d["views"], "totals": d["totals"], "files": dict(d["files"]),
            "population_test": {"n": int(pop["n"]), "ids_sha256": pop["ids_sha256"]}, "sha256": sha, "path": str(p)}


def read_frozen_gates(path: str | Path, *, expected_sha256: str | None = None) -> dict[str, Any]:
    """The criteria of a Stage A verdict: results/stageA_sdift/freeze/<tag>/frozen_gates.json (rex/sdift_qual.py:1061-1098): the rule
    and thresholds of G1-G4 and the verdict rule. ``expected_sha256`` (the digest the verdict records) refuses other criteria."""
    p = Path(path)
    d, sha = _json(p)
    if expected_sha256 is not None and sha != expected_sha256:
        raise SDIFTLabelError(f"{p}: sha256 {sha} is not the digest {expected_sha256} that the verdict records (other criteria)")
    if not isinstance(d, dict) or d.get("study") != "stageA_sdift" or not isinstance(d.get("gates"), dict):
        raise SDIFTLayoutError(f"{p}: not the frozen Stage A SDIFT gates (study stageA_sdift, gates G1-G4)")
    miss = [k for k in GATES if k not in d["gates"]]
    if miss:
        raise SDIFTLayoutError(f"{p}: gates {miss} missing")
    tag = p.parent.name if p.parent.parent.name == "freeze" else None
    return scrub({"schema": "pdeobs-bench-sdift-gates/1", "tag": tag, "sha256": sha, "cohort": d.get("cohort"),
                  "gates": {k: d["gates"][k] for k in GATES}, "verdict_rule": d["gates"].get("verdict"),
                  "diagnostic_only": d["gates"].get("diagnostic_only"), "open_items": list(d.get("open_items") or ())})


@dataclass(frozen=True)
class StageAVerdict:
    """A Stage A SDIFT verdict (results/stageA_sdift/s8/<tag>/verdict.json), read only. ``gates`` = {gate: pass | fail | missing};
    ``detail`` = the gate records without paths; ``criteria`` = the frozen gates when supplied (digest checked)."""

    path: str
    sha256: str
    tag: str | None
    cohort: str
    verdict: str
    gates: Mapping[str, str]
    incomplete: tuple[str, ...]
    detail: Mapping[str, Any]
    frozen_gates_sha256: str | None
    changes_vs_v1: Mapping[str, Any] | None
    information_permissions: Mapping[str, Any]
    keeps: str
    open_items: tuple[str, ...]
    inputs_sha256: Mapping[str, str]
    criteria: Mapping[str, Any] | None = None

    @property
    def qualified(self) -> bool:
        return self.verdict == "qualified"

    def to_dict(self) -> dict[str, Any]:
        """Public form: no absolute path, host, account or job id (pdeobs.bench.rules.scrub)."""
        return scrub({"schema": "pdeobs-bench-sdift-verdict/1", "component": COMPONENT, "tag": self.tag, "cohort": self.cohort,
                      "verdict": self.verdict, "qualified": self.qualified, "gates": dict(self.gates), "incomplete": list(self.incomplete),
                      "detail": self.detail, "frozen_gates_sha256": self.frozen_gates_sha256, "changes_vs_v1": self.changes_vs_v1,
                      "information_permissions": self.information_permissions, "keeps": self.keeps, "open_items": list(self.open_items),
                      "inputs_sha256": dict(self.inputs_sha256), "criteria": self.criteria, "sha256": self.sha256})


def read_verdict(path: str | Path, *, gates: str | Path | None = None, expected_sha256: str | None = None) -> StageAVerdict:
    """A Stage A SDIFT verdict (rex/sdift_qual.py:2789-2796; gates :2635-2680). Refuses another step or cohort, an unknown verdict, a
    gate set other than G1-G4, a status outside pass / fail / missing, a verdict that contradicts its gates (qualified iff every gate
    passes, :2763) and an ``incomplete`` list that differs from the missing gates. ``gates`` (frozen_gates.json) adds the criteria
    after checking their sha256 against the digest the verdict records. Code, environment and input paths are not carried."""
    p = Path(path)
    d, sha = _json(p)
    if expected_sha256 is not None and sha != expected_sha256:
        raise SDIFTLabelError(f"{p}: sha256 {sha} differs from the expected {expected_sha256}")
    need = ("cohort", "step", "verdict", "incomplete", "gates", "frozen_gates")
    if not isinstance(d, dict) or any(k not in d for k in need):
        raise SDIFTLayoutError(f"{p}: not a Stage A SDIFT verdict (keys {need}; rex/sdift_qual.py:2789-2796)")
    if d["step"] != "s8":
        raise SDIFTLayoutError(f"{p}: step {d['step']!r}, a verdict is written by s8")
    if d["cohort"] != COHORTS["x5"]:
        raise SDIFTLabelError(f"{p}: cohort {d['cohort']!r}, the Stage A SDIFT qualification is {COHORTS['x5']}")
    if d["verdict"] not in VERDICTS:
        raise SDIFTLayoutError(f"{p}: verdict {d['verdict']!r} (verdicts {VERDICTS})")
    g = d["gates"]
    if not isinstance(g, dict) or set(g) != set(GATES):
        raise SDIFTLayoutError(f"{p}: gates {sorted(g) if isinstance(g, dict) else g!r} != {list(GATES)}")
    status: dict[str, str] = {}
    for k in GATES:
        s = g[k].get("status") if isinstance(g[k], dict) else None
        if s not in GATE_STATUSES:
            raise SDIFTLayoutError(f"{p}: gate {k} status {s!r} (statuses {GATE_STATUSES})")
        status[k] = s
    if (d["verdict"] == "qualified") != all(s == "pass" for s in status.values()):
        raise SDIFTLayoutError(f"{p}: verdict {d['verdict']!r} contradicts the gates {status} (qualified iff G1-G4 pass)")
    if set(d["incomplete"] or ()) != {k for k, s in status.items() if s == "missing"}:
        raise SDIFTLayoutError(f"{p}: incomplete {d['incomplete']} contradicts the gates {status}")
    fg = d["frozen_gates"] if isinstance(d["frozen_gates"], dict) else {}
    fg_sha = fg.get("sha256")
    criteria = None
    if gates is not None:
        if not fg_sha:
            raise SDIFTLabelError(f"{p}: the verdict records no frozen-gates digest, so criteria cannot be attached")
        criteria = read_frozen_gates(gates, expected_sha256=fg_sha)
    ch = d.get("changes_vs_v1")
    changes = None
    if isinstance(ch, dict):
        v1f = ch.get("v1_verdict_file") if isinstance(ch.get("v1_verdict_file"), dict) else {}
        changes = scrub({k: v for k, v in ch.items() if k != "v1_verdict_file"} | {"v1_verdict_sha256": v1f.get("sha256")})
    inputs = {k: v["sha256"] for k, v in (d.get("inputs") or {}).items() if isinstance(v, dict) and v.get("sha256")}
    tag = p.parent.name if p.parent.parent.name == "s8" else None
    detail = scrub({k: {kk: vv for kk, vv in g[k].items() if kk != "status"} for k in GATES})
    return StageAVerdict(path=str(p), sha256=sha, tag=tag, cohort=d["cohort"], verdict=d["verdict"], gates=status,
                         incomplete=tuple(d["incomplete"] or ()), detail=detail, frozen_gates_sha256=fg_sha, changes_vs_v1=changes,
                         information_permissions=dict(d.get("information_permissions") or {}), keeps=str(d.get("keeps") or ""),
                         open_items=tuple(d.get("open_items") or ()), inputs_sha256=inputs, criteria=criteria)


@dataclass(frozen=True)
class SDIFTAdmission:
    """An admission record of the labelled local adaptation: layout ``forecast5`` (results/stageA_sdift/forecast5/admission.json,
    rex/sdift_fc5.py:403-411) or ``fc5`` (results/fc5/admission/admit_sdift.json, rex/fc5.py:1945-1956)."""

    path: str
    sha256: str
    layout: str
    label: str
    decision: str
    verdict: str
    verdict_sha256: str | None
    qualified: bool
    status: str
    method: str
    method_keys: Mapping[str, str]
    families: tuple[str, ...]
    seeds: tuple[int, ...]
    gaps: Mapping[str, str]
    cohort: str
    frozen_sha256: str | None
    producer_admission_sha256: str | None
    records_present: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "path"}
        return scrub(dict(d, schema="pdeobs-bench-sdift-admission/1", component=COMPONENT))


def read_admission(path: str | Path, *, verdict: StageAVerdict | None = None) -> SDIFTAdmission:
    """Either admission record (layout chosen by its keys). Refuses another method, label, decision, cohort or verdict, a record that
    says qualified, families outside FORECAST-5 2D, gaps other than KS, and (with ``verdict``) a record resting on another verdict
    file (sha256)."""
    p = Path(path)
    d, sha = _json(p)
    if not isinstance(d, dict):
        raise SDIFTLayoutError(f"{p}: not an admission record")
    problems: list[str] = []
    if d.get("schema") == FC5_ADMISSION_SCHEMA:
        need = ("cohort", "method", "method_keys", "status", "label", "decision", "verdict", "frozen")
        if any(k not in d for k in need):
            raise SDIFTLayoutError(f"{p}: an FC5 admission record needs {need} (rex/fc5.py:1945-1956)")
        v = d["verdict"] if isinstance(d["verdict"], dict) else {}
        layout, vstr, vsha, qual = "fc5", v.get("verdict"), v.get("sha256"), v.get("qualified")
        status, decision = d["status"], d["decision"]
        keys = dict(d["method_keys"] or {})
        if status != FC5_ADMITTED:
            problems.append(f"status {status!r} != {FC5_ADMITTED}")
        if keys != {"mean_of_draws": "sdift_adapt", "single": "sdift_adapt_single"}:
            problems.append(f"method keys {keys}")
        families, seeds, gaps = (), (), {}
        frozen = d["frozen"].get("sha256") if isinstance(d["frozen"], dict) else None
        prod = d.get("producer_admission")
        producer = prod.get("sha256") if isinstance(prod, dict) else None
        rec = d.get("records") if isinstance(d.get("records"), dict) else {}
        present = tuple(str(x) for x in rec.get("present_at_admission") or ())
    elif "admitted_as" in d:
        need = ("label", "pi_decision", "verdict_file", "qualified", "admitted_as", "method", "cohort")
        if any(k not in d for k in need):
            raise SDIFTLayoutError(f"{p}: a forecast5 admission record needs {need} (rex/sdift_fc5.py:403-411)")
        vf = d["verdict_file"] if isinstance(d["verdict_file"], dict) else {}
        layout, vstr, vsha, qual, status = "forecast5", vf.get("verdict"), vf.get("sha256"), d["qualified"], d["admitted_as"]
        decision = DECISION if DECISION in str(d["pi_decision"]) else str(d["pi_decision"])
        keys = {}
        if status != "labelled local adaptation":
            problems.append(f"admitted_as {status!r}")
        families = tuple(str(x) for x in d.get("families") or ())
        seeds = tuple(int(x) for x in d.get("seeds") or ())
        gaps = {str(k): str(v.get("reason") if isinstance(v, dict) else v) for k, v in (d.get("gaps") or {}).items()}
        frozen = d["frozen"].get("sha256") if isinstance(d.get("frozen"), dict) else None
        producer, present = None, ()
    else:
        raise SDIFTLayoutError(f"{p}: neither the forecast5 admission (rex/sdift_fc5.py:403-411) nor the FC5 admission record "
                               "(rex/fc5.py:1945-1956)")
    if d["method"] != "sdift":
        problems.append(f"method {d['method']!r}")
    if d["label"] != ADMISSION_LABEL:
        problems.append(f"label {d['label']!r} != {ADMISSION_LABEL!r}")
    if decision != DECISION:
        problems.append(f"decision {decision!r} != {DECISION}")
    if vstr != LABEL:
        problems.append(f"verdict {vstr!r} != {LABEL}")
    if qual is not False:
        problems.append(f"qualified {qual!r}: an admitted adaptation is not qualified")
    if d["cohort"] != COHORTS["x5"]:
        problems.append(f"cohort {d['cohort']!r}")
    if not set(families) <= set(X5_FAMILIES):
        problems.append(f"families {families}")
    if not set(gaps) <= {X5_GAP_FAMILY}:
        problems.append(f"gaps {sorted(gaps)}")
    if problems:
        raise SDIFTLabelError(f"{p}: not the F05 admission: " + "; ".join(problems))
    if verdict is not None and vsha != verdict.sha256:
        raise SDIFTLabelError(f"{p}: the admission rests on verdict sha256 {vsha}, not on {verdict.path} ({verdict.sha256})")
    return SDIFTAdmission(path=str(p), sha256=sha, layout=layout, label=d["label"], decision=decision, verdict=str(vstr),
                          verdict_sha256=vsha, qualified=False, status=str(status), method="sdift", method_keys=keys, families=families,
                          seeds=seeds, gaps=gaps, cohort=d["cohort"], frozen_sha256=frozen, producer_admission_sha256=producer,
                          records_present=present)


def read_gap(path: str | Path) -> dict[str, Any]:
    """results/stageA_sdift/forecast5/kuramoto_sivashinsky/gap.json (rex/sdift_fc5.py:400-402): the recorded KS gap, status MISSING."""
    p = Path(path)
    d, sha = _json(p)
    if not isinstance(d, dict) or any(k not in d for k in ("family", "method", "status", "reason")):
        raise SDIFTLayoutError(f"{p}: not a gap record (family, method, status, reason)")
    if d["family"] != X5_GAP_FAMILY or d["method"] != "sdift" or d["status"] != "MISSING" or not str(d["reason"]).strip():
        raise SDIFTLabelError(f"{p}: not the recorded KS gap (family {X5_GAP_FAMILY}, method sdift, status MISSING, a reason)")
    return {"family": d["family"], "method": "sdift", "status": "MISSING", "reason": str(d["reason"]), "cohort": d.get("cohort"),
            "sha256": sha}


def find_files(root: str | Path) -> dict[str, Any]:
    """The stored SDIFT files under a results root: the follow-up results root (holding rev_sdift_v1/) or rev_sdift_v1 itself, and / or
    the expansion results root (holding stageA_sdift/ and fc5/). A root that holds results/ is entered. Nothing is opened."""
    r = Path(root)
    out: dict[str, Any] = {"rev_per_record": [], "rev_population": {}, "rev_summary": None, "rev_analysis": None, "verdicts": {},
                           "frozen_gates": {}, "x5_per_record": [], "x5_summary": {}, "x5_dev": [], "x5_unexpected": [],
                           "x5_admission": None, "x5_gap": None, "fc5_admission": None, "fc5_aggregate": []}
    if (r / "results").is_dir() and not any((r / x).is_dir() for x in ("rev_sdift_v1", "stageA_sdift", "fc5")):
        r = r / "results"
    rev = r / "rev_sdift_v1" if (r / "rev_sdift_v1").is_dir() else (r if r.name == "rev_sdift_v1" and r.is_dir() else None)
    if rev is not None:
        for sl in REV_SLICES:
            for p in sorted((rev / sl).glob("per_record_s*.csv.gz")):
                m = _REV_FILE.match(p.name)
                if m:
                    out["rev_per_record"].append((sl, int(m.group(1)), p))
            if (rev / sl / "test_population.json").is_file():
                out["rev_population"][sl] = rev / sl / "test_population.json"
        out["rev_summary"] = rev / "summary.csv" if (rev / "summary.csv").is_file() else None
        out["rev_analysis"] = rev / "analysis.json" if (rev / "analysis.json").is_file() else None
    st = r / "stageA_sdift" if (r / "stageA_sdift").is_dir() else (r if r.name == "stageA_sdift" and r.is_dir() else None)
    if st is not None:
        out["verdicts"] = {p.parent.name: p for p in sorted(st.glob("s8/*/verdict.json"))}
        out["frozen_gates"] = {p.parent.name: p for p in sorted(st.glob("freeze/*/frozen_gates.json"))}
        f5 = st / "forecast5"
        known = set()
        for fam in X5_FAMILIES:
            for p in sorted((f5 / fam).glob("s*/per_record_s*.csv.gz")):
                m = _X5_PER_RECORD.match(p.name)
                if m and p.parent.name == f"s{int(m.group(1))}":
                    out["x5_per_record"].append((fam, int(m.group(1)), p))
                    known.add(p)
                    if (p.parent / "summary.json").is_file():
                        out["x5_summary"][(fam, int(m.group(1)))] = p.parent / "summary.json"
            out["x5_dev"] += [(fam, p) for p in sorted((f5 / fam / "dev").glob("dev_*.csv.gz"))]
        if f5.is_dir():
            out["x5_unexpected"] = [p for p in sorted(f5.glob("**/per_record*.csv.gz")) if p not in known]
        out["x5_admission"] = f5 / "admission.json" if (f5 / "admission.json").is_file() else None
        gap = f5 / X5_GAP_FAMILY / "gap.json"
        out["x5_gap"] = gap if gap.is_file() else None
    fc5 = r / "fc5"
    if fc5.is_dir():
        adm = fc5 / "admission" / "admit_sdift.json"
        out["fc5_admission"] = adm if adm.is_file() else None
        out["fc5_aggregate"] = sorted(fc5.glob("aggregate/*/per_record_fc5.csv.gz"))
    return out


# ---------------------------------------------------------------------------------------------------------------- plugin protocol
PRIOR_FRAMES = 4                    # frames 0-3 (P-PRIOR-FRAMES)
HORIZON = 3                         # frames 1-3 from frame 0
PRIOR_POPULATIONS = ("train", "dev_train")
FORBIDDEN_PARAMETERS = ("target", "targets", "reference", "references", "truth", "ground_truth", "y_true", "future", "future_frames")
CAMPAIGN_MODULES = ("reb.sdift", "rex.sdift_qual", "rex.sdift_fc5")
UPSTREAM_DIRECTORY = "SDIFT"        # the directory name of the upstream clone (reb/sdift.py:37-38, rex/paths.py:34)


@runtime_checkable
class SDIFTPlugin(Protocol):
    """What a user's OWN SDIFT-like forecaster provides (never the upstream code, never the campaign wrappers).

    ``name``         a short name; predictions are labelled ``user_plugin:<name>``
    ``permissions``  exactly ("P-FCST", "P-PRIOR-FRAMES")
    ``licence``      the licence statement of the plugin's own code
    """

    name: str
    permissions: Sequence[str]
    licence: str

    def fit_prior(self, frames: Any, *, ids: Sequence[str], seed: int) -> Any:
        """Fit the prior on complete TRAINING frames 0-3: ``frames`` (N, 4, H, W, C) floating, ``ids`` the N training record ids.
        Returns any state object; it is handed back to :meth:`predict`."""
        ...

    def predict(self, state: Any, values: Any, available: Any, *, horizon: int, context: Sequence[Mapping[str, Any]], seed: int) -> Any:
        """Frames 1..horizon from frame-0 observations only: ``values`` (N, H, W, C) the filled frame 0 (only ``values[available]``
        are observations), ``available`` (N, H, W) bool, ``context`` the per-record task keys. Returns (N, horizon, H, W, C)."""
        ...


class SDIFTPluginBase(abc.ABC):
    """Optional base class: set ``name`` and ``licence`` and implement the two methods (see :class:`SDIFTPlugin`)."""

    name: str = ""
    permissions: tuple[str, ...] = PERMISSIONS
    licence: str = ""

    @abc.abstractmethod
    def fit_prior(self, frames: Any, *, ids: Sequence[str], seed: int) -> Any:
        """See :meth:`SDIFTPlugin.fit_prior`."""

    @abc.abstractmethod
    def predict(self, state: Any, values: Any, available: Any, *, horizon: int, context: Sequence[Mapping[str, Any]], seed: int) -> Any:
        """See :meth:`SDIFTPlugin.predict`."""


def _upstream_reason(module_name: str | None, file: str | None) -> str | None:
    name = str(module_name or "")
    for m in CAMPAIGN_MODULES:
        if name == m or name.startswith(m + "."):
            return f"{name} is a campaign SDIFT wrapper built around the unlicensed upstream classes (internal only)"
    if file and UPSTREAM_DIRECTORY in PurePath(str(file)).parts:
        return (f"{file} lies in a directory named {UPSTREAM_DIRECTORY!r}, the layout of the unlicensed upstream clone; a plugin is the "
                "user's own code (rename the directory if it is)")
    return None


def _module_file(name: str | None) -> str | None:
    mod = sys.modules.get(str(name or ""))
    return getattr(mod, "__file__", None) if mod is not None else None


def check_plugin(plugin: Any) -> dict[str, Any]:
    """Refuse (SDIFTPluginError) anything but a plugin instance with a name, a licence statement, exactly the F05 permissions, the two
    methods callable as the protocol calls them, a predict without a target-like parameter, and code that is not SDIFT (the campaign
    wrappers or a module from a directory named SDIFT). Returns the plugin description."""
    if inspect.isclass(plugin) or inspect.ismodule(plugin) or inspect.isfunction(plugin):
        raise SDIFTPluginError(f"{plugin!r}: pass a plugin instance (load_plugin instantiates a class or calls a factory)")
    problems: list[str] = []
    name = getattr(plugin, "name", None)
    if not isinstance(name, str) or not name.strip():
        problems.append("name: a non-empty string")
    lic = getattr(plugin, "licence", None)
    if not isinstance(lic, str) or not lic.strip():
        problems.append("licence: a non-empty statement of the licence of the plugin's own code")
    perms = getattr(plugin, "permissions", None)
    if isinstance(perms, str) or not isinstance(perms, (tuple, list, set, frozenset)) or not all(isinstance(x, str) for x in perms):
        problems.append(f"permissions: a sequence of permission codes, exactly {list(PERMISSIONS)}")
    else:
        extra, missing = sorted(set(perms) - set(PERMISSIONS)), sorted(set(PERMISSIONS) - set(perms))
        if extra:
            problems.append(f"permissions {extra} are outside F05 {list(PERMISSIONS)}: oracle, parameter, measured-target or extra-frame "
                            "inputs make a diagnostic, not this method")
        if missing:
            problems.append(f"permissions {missing} missing: fit_prior receives complete training frames 0-3 (P-PRIOR-FRAMES) and predict "
                            "frame-0 observations (P-FCST); declare both")
    calls = (("fit_prior", (None,), {"ids": (), "seed": 0}),
             ("predict", (None, None, None), {"horizon": HORIZON, "context": (), "seed": 0}))
    for meth, args, kw in calls:
        f = getattr(plugin, meth, None)
        if not callable(f):
            problems.append(f"{meth}: a method")
            continue
        try:
            sig = inspect.signature(f)
        except (TypeError, ValueError):
            problems.append(f"{meth}: no inspectable signature")
            continue
        try:
            sig.bind(*args, **kw)
        except TypeError as exc:
            problems.append(f"{meth}{sig} cannot be called as the protocol calls it ({exc})")
        if meth == "predict":
            bad = sorted(n for n in sig.parameters if n.lower() in FORBIDDEN_PARAMETERS)
            if bad:
                problems.append(f"predict takes {bad}: a prediction is target-free (frame-0 observations only)")
    owners = {type(plugin).__module__} | {getattr(getattr(plugin, m, None), "__module__", None) for m in ("fit_prior", "predict")}
    for mod in sorted(o for o in owners if o):
        r = _upstream_reason(mod, _module_file(mod))
        if r:
            problems.append(r)
    if problems:
        raise SDIFTPluginError(f"{type(plugin).__name__} is not an SDIFT plugin: " + "; ".join(problems))
    return {"name": name.strip(), "permissions": list(PERMISSIONS), "licence": lic.strip(), "module": type(plugin).__module__,
            "class": type(plugin).__qualname__}


def load_plugin(spec: str) -> SDIFTPlugin:
    """Import the USER's module of ``spec`` = 'package.module:attr' (attr: an instance, a class or a zero-argument factory) and return
    the checked plugin. The campaign wrappers are refused before any import; after the import, the module is refused (before any
    plugin method runs) if it, a module it imported or an object it holds comes from the campaign wrappers or from a directory named
    SDIFT. Nothing of SDIFT is ever imported by this function on its own account."""
    if not isinstance(spec, str) or spec.count(":") != 1:
        raise SDIFTPluginError(f"{spec!r}: a plugin is named 'package.module:attr'")
    mod_name, attr = (x.strip() for x in spec.split(":"))
    if not mod_name or not attr:
        raise SDIFTPluginError(f"{spec!r}: a plugin is named 'package.module:attr'")
    r = _upstream_reason(mod_name, None)
    if r:
        raise SDIFTPluginError(f"{spec}: refused before import: {r}")
    before = set(sys.modules)
    try:
        module = importlib.import_module(mod_name)
    except ImportError as exc:
        raise SDIFTPluginError(f"{spec}: cannot import {mod_name} ({exc})") from exc
    seen = [module] + [sys.modules[k] for k in sorted(set(sys.modules) - before) if sys.modules.get(k) is not None]
    for v in list(vars(module).values()):
        if inspect.ismodule(v):
            seen.append(v)
        elif inspect.isclass(v) or inspect.isfunction(v):
            owner = sys.modules.get(getattr(v, "__module__", None) or "")
            if owner is not None:
                seen.append(owner)
    for m in seen:
        r = _upstream_reason(getattr(m, "__name__", None), getattr(m, "__file__", None))
        if r:
            raise SDIFTPluginError(f"{spec}: refused: {r}")
    obj: Any = module
    for part in attr.split("."):
        if not hasattr(obj, part):
            raise SDIFTPluginError(f"{spec}: {mod_name} has no attribute {attr}")
        obj = getattr(obj, part)
    if inspect.isclass(obj) or inspect.isfunction(obj):
        obj = obj()
    check_plugin(obj)
    return obj


@dataclass
class FittedPrior:
    """A plugin with its prior state, fitted on complete training frames 0-3 of a training population (the receipt is ``prior``)."""

    plugin: Any
    state: Any
    seed: int
    plugin_info: dict[str, Any]
    prior: dict[str, Any]


def fit_plugin(plugin: Any, frames: Any, *, ids: Sequence[str], part: str = "train", seed: int = 1101) -> FittedPrior:
    """Check the plugin and fit its prior on complete TRAINING frames 0-3: ``frames`` (N, 4, H, W[, C]) floating and finite, ``ids``
    unique, ``part`` train or dev_train (every evaluation population, validation and dev_val are refused: P-PRIOR-FRAMES covers
    training frames only). The receipt records the population digest (ids_sha256), the shape and the seed."""
    import numpy as np
    from .data import PopulationError, check_selection_population
    from .inputs import BenchContractError
    info = check_plugin(plugin)
    check_selection_population(part)
    if part not in PRIOR_POPULATIONS:
        raise PopulationError(f"population {part!r}: P-PRIOR-FRAMES covers complete TRAINING frames 0-3 only {PRIOR_POPULATIONS}")
    f = np.asarray(frames)
    if f.ndim == 4:
        f = f[..., None]
    if f.ndim != 5 or f.dtype.kind != "f":
        raise BenchContractError(f"frames must be floating (N, 4, H, W[, C]), got {f.shape} {f.dtype}")
    if f.shape[1] != PRIOR_FRAMES:
        raise BenchContractError(f"frames 0-3 only (P-PRIOR-FRAMES): got {f.shape[1]} frames; pass frames[:, :4]")
    if not np.isfinite(f).all():
        raise BenchContractError("training frames must be finite (complete training fields)")
    rid = [str(i) for i in ids]
    if len(rid) != f.shape[0] or len(set(rid)) != len(rid) or any(not i for i in rid):
        raise BenchContractError(f"{len(rid)} ids for {f.shape[0]} training records; ids must be unique and non-empty")
    t0 = time.perf_counter()
    state = plugin.fit_prior(f, ids=list(rid), seed=int(seed))
    prior = {"part": part, "records": int(f.shape[0]), "ids_sha256": ids_sha256(rid), "frames": list(range(PRIOR_FRAMES)),
             "shape": [int(x) for x in f.shape], "dtype": str(f.dtype), "seed": int(seed), "seconds": round(time.perf_counter() - t0, 4),
             "permission": "P-PRIOR-FRAMES: a prior fitted on complete training frames 0-3"}
    return FittedPrior(plugin=plugin, state=state, seed=int(seed), plugin_info=info, prior=prior)


def as_predictor(plugin: Any, *, frames: Any = None, ids: Sequence[str] | None = None, part: str = "train", seed: int = 1101,
                 horizon: int = HORIZON, fill: str = "zero", name: str | None = None, cohort: str | None = None):
    """A bench :class:`~pdeobs.bench.methods.Predictor` for the forecast task from a plugin (its prior is fitted first on ``frames``
    / ``ids`` / ``part``) or from a :class:`FittedPrior`. Use it with ``bench.predict`` on FieldInputs(task="forecast",
    horizon=3): the plugin sees the filled frame 0 and the availability mask only and returns (N, T, H, W, C). The predictor is named
    ``user_plugin:<name>``, has method status unqualified, the F05 permissions and a card carrying PLUGIN_LABEL; a campaign cohort
    label (rev, x5, ...) is refused."""
    import numpy as np
    from .catalog import COHORTS as CATALOG_COHORTS
    from .inputs import BenchContractError
    from .methods import Predictor
    h = int(horizon)
    if not 1 <= h <= PRIOR_FRAMES - 1:
        raise BenchContractError(f"horizon {horizon}: a plugin predicts frames 1..H of frames 0-3 (1 <= H <= 3)")
    if fill not in ("zero", "nearest"):
        raise ValueError("fill must be zero or nearest")
    if cohort is not None and (str(cohort) in CATALOG_COHORTS or str(cohort) in COHORTS.values()):
        raise ValueError(f"cohort {cohort!r} is a campaign cohort; a user plugin's predictions never carry a campaign cohort label")
    if isinstance(plugin, FittedPrior):
        if frames is not None or ids is not None:
            raise ValueError("a FittedPrior already holds its prior; pass frames / ids only with a plugin")
        fitted = plugin
    else:
        if frames is None or ids is None:
            raise ValueError("as_predictor(plugin, frames=..., ids=...) fits the prior first (or pass a FittedPrior)")
        fitted = fit_plugin(plugin, frames, ids=ids, part=part, seed=seed)
    info, p = fitted.plugin_info, fitted.plugin
    label = f"user_plugin:{name or info['name']}"

    def fn(values, available, context):
        out = np.asarray(p.predict(fitted.state, values, available, horizon=h, context=context, seed=fitted.seed))
        want = (values.shape[0], h) + tuple(values.shape[1:])
        if out.shape == want[:-1] and want[-1] == 1:
            out = out[..., None]
        if out.shape != want:
            raise BenchContractError(f"{label}: plugin output {out.shape} != {want} (N, T, H, W, C) for horizon {h}; a plugin forecasts "
                                     "(FieldInputs task='forecast')")
        return out

    card_ = {"component": COMPONENT, "label": PLUGIN_LABEL, "task": "forecast", "horizon": h, "plugin": dict(info),
             "prior": dict(fitted.prior),
             "convention": "plugin.predict(state, values (N,H,W,C) filled frame 0, available (N,H,W) bool, horizon=, context=, seed=) "
                           "-> (N, horizon, H, W, C)",
             "not": "the campaign SDIFT: no upstream code; no stored SDIFT result, verdict or receipt transfers to this predictor"}
    return Predictor(name=label, fn=fn, fill=fill, method_status=METHOD_STATUS, permissions=PERMISSIONS, cohort=cohort, card=card_)


def plugin_labels(prediction: Any) -> dict[str, Any]:
    """The labels of a prediction made through :func:`as_predictor`, for ``bench.score(..., labels=plugin_labels(pred))`` so that the
    ScoreReport carries PLUGIN_LABEL too. Any other prediction is refused."""
    d = getattr(prediction, "predictor", None) or {}
    if d.get("label") != PLUGIN_LABEL or d.get("component") != COMPONENT:
        raise ValueError("not a prediction made through pdeobs.bench.sdift.as_predictor")
    return {"label": PLUGIN_LABEL, "component": COMPONENT, "method": d.get("name"), "method_status": d.get("method_status"),
            "permissions": list(d.get("permissions") or ()), "cohort": d.get("cohort"), "plugin": d.get("plugin")}


__all__ = ["ADMISSION_LABEL", "BASE_METRICS", "COHORTS", "COMPONENT", "DECISION", "ERROR_METRICS", "FC5_ADMISSION_COLUMNS", "FC5_HEADER",
           "FC5_METHODS", "FittedPrior", "KINDS", "LABEL", "LAYOUTS", "LICENCE", "METHOD", "METHOD_KEY", "METHOD_STATUS",
           "NEVER_REDISTRIBUTED", "PERMISSIONS", "PLUGIN_LABEL", "PopulationMismatch", "REV_DRAWS", "REV_HEADER", "REV_PER_REGIME",
           "REV_RECORDS", "REV_SEEDS", "REV_SHA256", "REV_SLICES", "REV_VIEWS", "SDIFTAdmission", "SDIFTLabelError", "SDIFTLayoutError",
           "SDIFTPlugin", "SDIFTPluginBase", "SDIFTPluginError", "STAGEA_RECORD_HEADER", "StageAVerdict", "WHY_RESULTS_ONLY",
           "X5_DEV_SEED", "X5_DRAWS", "X5_FAMILIES", "X5_GAP_FAMILY", "X5_HEADER", "X5_N_DEV_VAL", "X5_N_TEST", "X5_PRIMARY", "X5_SEEDS",
           "X5_VIEWS", "as_predictor", "card", "check_plugin", "expected_single", "find_files", "fit_plugin", "load_plugin", "metric_name",
           "parse_metric", "plugin_labels", "population_report", "read_admission", "read_fc5_aggregate", "read_frozen_gates", "read_gap",
           "read_per_record", "read_rev_per_record", "read_rev_population", "read_verdict", "read_x5_per_record", "read_x5_summary",
           "record_key", "require_population", "rev_population"]
