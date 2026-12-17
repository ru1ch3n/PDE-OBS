"""FORECAST-5 of the expansion cohort x5-20261110 (component A13, part FORECAST-5): the 75 method slots + 15 control slots, the
per-record store, the paired comparisons against the hybrid, the horizon / seed / extra-pair tables, the admission of a labelled
adaptation (SDIFT, E-0019) and the KS collect step (tier P port of the aggregation steps of ``rex.fc5``; the FORECAST-5 aggregate
x5final_adm_20261112 is frozen).

Source (own code, read only; ported verbatim: same arithmetic, constants, seeds, defaults, tie rules and refusals)::

  rex/fc5.py  sha256 4dde357b0e4bf4995881a2f05c9b8eb34125a49f243f11e6b23a5a3f84c82bf8  (2,409 lines; "rex11 fc5.py 4dde357b",
              the module of the final aggregate x5final_adm_20261112)
    constants                                                       lines 59-97
    helpers read_json, read_csv_gz, fnum, kind_of                   186-188, 225-247
    frozen rules frozen_aggregate.json / frozen_aggregate_adapted.json, require_frozen   379-426
    step_ks_collect                                                 833-860
    PF5_METHODS ... SLOT_METHODS, Store, hz_of, per_record_mean, mean_of, paired, seed_sd, views_of, hsplit   1587-1731
    loaders (load_pf5_export ... load_sdift)                        1734-1884
    admissions, labels_with, adapted_flags, adapted_slots, load_sdift_adapted   1890-2045 (step_admit 1912-1960 not ported)
    table_main, table_extra, table_horizons, table_seeds, default_reason, coverage_rows, collect_reasons, reuse_check   2048-2244
    step_aggregate                                                  2247-2327

Reused package code (identical ports already in the package): ``rid`` = :func:`pdeobs.bench.sdift.record_key` (rex/fc5.py:238-
242); ``paired`` = :func:`pdeobs.bench.stats.pf5_paired` (rex/fc5.py:1701-1717, the same loop: fresh rng of seed 20261109 per
comparison, 10,000 replicates, regime strata in 2D, one stratum for KS; None below 10 common finite records); ``COMPOSE_MAP`` and
``run_id`` = :mod:`pdeobs.bench.forecast.control` (rex/fc5.py:1594-1598, 264-272).

Deliberate differences (no number, status or order changes): every input directory is an argument (the rex defaults under
``rex.paths`` are not used); :func:`aggregate` returns the tables and the summary, and :func:`write_aggregate` writes them into a
NEW directory; :func:`ks_collect` returns the combined rows instead of writing them and does not re-check the KS CNO rule file
(the KS CNO gate failed, E-0010: the step never ran in the campaign, and the rule text belongs to F04 in
:mod:`pdeobs.bench.forecast.neural1d`); environment records carry no host, user or job id; paths recorded in stored admission
records are rewritten through ``remap`` {recorded prefix: local prefix}.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..forecast.control import COMPOSE_MAP, run_id                       # noqa: F401  (re-exported: rex/fc5.py:1594-1598, 264-272)
from ..rules import sha256_file, utc, write_once_json
from ..sdift import record_key as rid
from ..stats import pf5_paired

SOURCE = {"file": "rex/fc5.py", "sha256": "4dde357b0e4bf4995881a2f05c9b8eb34125a49f243f11e6b23a5a3f84c82bf8",
          "lines": "59-97, 186-247, 379-426, 833-860, 1587-2327", "cohort": "x5-20261110"}
COHORT = "x5-20261110"
SEEDS = (1101, 1102, 1103)
DEV_SEED = 9101
FAM2D = ("heat", "burgers", "reaction_diffusion", "navier_stokes")
KSF = "kuramoto_sivashinsky"
FAMILIES = FAM2D + (KSF,)
SHORT = {"heat": "heat", "burgers": "burgers", "reaction_diffusion": "rd", "navier_stokes": "ns"}
VIEWS_2D = ("R50", "H", "CL", "R65", "R80", "BL", "LI", "V", "BD")
VIEWS_KS = ("KU64", "KL64", "KC64", "KU32", "KU96")
PRIMARY = {"2d": ("R50", "H", "CL"), "ks": ("KU64", "KL64", "KC64")}
SUPP = {"2d": ("R65", "R80", "BL", "LI", "V", "BD"), "ks": ("KU32", "KU96")}
N_TEST = {"2d": 200, "ks": 300}
REPLAY_TOL = 1e-3
RESCORE_TOL = 1e-8
B_REPS = 10000
B_SEED = 20261109
EPS = 1e-12
ADMITTED = "ADAPTATION-ADMITTED"
ADMISSION_SCHEMA = "rex.fc5.admission/1"
ADAPTED_RULE = "frozen_aggregate_adapted.json"
DECISION_RE = re.compile(r"[A-Z]{1,3}-\d{4}")
ADMITTABLE = {
    "sdift": {"slot": "sdift", "methods": {"mean_of_draws": "sdift_adapt", "single": "sdift_adapt_single"},
              "verdict": ("stageA_sdift", "s8", "v2", "verdict.json"), "records": ("stageA_sdift", "forecast5")},
}
HEADER_EVAL = ["family", "view", "init", "dynamics", "seed", "sample_id", "regime", "status", "rel_l2_joint", "h1", "h2", "h3", "u0_rel_l2"]
HEADER_NEURAL = ["family", "view", "method", "seed", "sample_id", "regime", "status", "rel_l2_joint", "h1", "h2", "h3", "u0_rel_l2"]
HEADER_RESCORE = ["family", "view", "method", "seed", "run", "sample_id", "regime", "status", "rel_l2_joint_stored", "rel_l2_joint_rescored",
                  "h1", "h2", "h3"]
PER_RECORD_HEADER = ["family", "view", "method", "seed", "record", "regime", "rel_l2_joint", "h1", "h2", "h3", "cohort", "information"]

PF5_METHODS = ("hybrid", "cov_discovered", "fno", "deeponet", "linear_ref", "retrieval", "persistence", "diag_enc_trueeq",
               "diag_cov_trueeq", "diag_trueu0_disc", "diag_floor")
PF5_ORDINARY = ("hybrid", "cov_discovered", "fno", "deeponet", "linear_ref", "retrieval", "persistence")
PF5_EVAL_MAP = {("encoder_refine", "discovered_policy"): "hybrid", ("covariance", "discovered_policy"): "cov_discovered",
                ("encoder_refine", "true_equation_true_params"): "diag_enc_trueeq",
                ("covariance", "true_equation_true_params"): "diag_cov_trueeq",
                ("true_u0", "discovered_policy"): "diag_trueu0_disc", ("true_u0", "true_equation_true_params"): "diag_floor"}
LABELS = {
    "hybrid": ("Hybrid: PDE-FIND discovery + encoder + refinement + rollout", "ordinary"),
    "fno": ("FNO trained on the balanced mixture (MXR3 / KS mixture)", "ordinary"),
    "deeponet": ("DeepONet trained on the balanced mixture (MXR3 / KS mixture)", "ordinary"),
    "cno": ("CNO-family: CompactCNO2d rollout on MXR3 (2D); CompactCNO1d native-1D adaptation (KS)", "ordinary"),
    "sdift": ("SDIFT (Stage A qualified), mean of the posterior draws", "ordinary"),
    "sdift_single": ("SDIFT (Stage A qualified), expected single draw", "ordinary"),
    "ctrl_fullstate": ("Supervision control: frozen PF5 encoder + refinement u0_hat -> full-state FNO trained on complete training "
                       "frames", "ordinary information (supervision control; not in the five-method count)"),
    "ctrl_fullstate_cov": ("Control variant: covariance u0 -> full-state FNO", "ordinary information (control variant)"),
    "cov_discovered": ("Covariance init + discovered dynamics", "ordinary"),
    "linear_ref": ("Covariance init + latent linear dynamics", "ordinary"),
    "retrieval": ("Retrieval (observation only)", "ordinary"),
    "persistence": ("Persistence (filled u0 held)", "ordinary"),
    "diag_enc_mxr3fno_ones": ("Zero-training diagnostic: u0_hat -> PF5 MXR3 FNO with an all-ones mask",
                              "ordinary information; diagnostic (that FNO never saw a complete first input in training)"),
    "diag_trueu0_fullstate": ("True complete u0 -> full-state FNO", "privileged: complete true u0"),
    "diag_trueu0_disc": ("True complete u0 -> discovered dynamics", "privileged: complete true u0"),
    "diag_enc_trueeq": ("Encoder u0 -> true equation and true per-record parameters", "privileged: true equation and parameters"),
    "diag_cov_trueeq": ("Covariance u0 -> true equation and true per-record parameters", "privileged: true equation and parameters"),
    "diag_floor": ("True complete u0 -> true dynamics (numerical floor)", "privileged: complete true u0, true equation and parameters"),
}
ORDER = tuple(LABELS)
X5_METHODS = ("cno", "sdift", "sdift_single", "ctrl_fullstate", "ctrl_fullstate_cov", "diag_enc_mxr3fno_ones", "diag_trueu0_fullstate",
              "sdift_adapt", "sdift_adapt_single")
SEED_SEMANTICS = {
    "hybrid": "encoder seed: three encoder trainings on ONE deterministic discovery fit and frozen policy (not three discovery "
              "experiments)",
    "diag_enc_trueeq": "encoder seed",
    "fno": "training seed", "deeponet": "training seed", "cno": "training seed",
    "sdift": "training seed of FTM + GPSD (posterior draws are not seeds)", "sdift_single": "training seed of FTM + GPSD",
    "sdift_adapt": "training seed of FTM + GPSD (posterior draws are not seeds)", "sdift_adapt_single": "training seed of FTM + GPSD",
    "ctrl_fullstate": "pipeline seed s = PF5 encoder seed s + full-state FNO seed s",
    "ctrl_fullstate_cov": "full-state FNO seed (the covariance u0 is deterministic)",
    "diag_enc_mxr3fno_ones": "pipeline seed s = PF5 encoder seed s + PF5 FNO seed s",
    "diag_trueu0_fullstate": "full-state FNO seed",
}
EXTRA_PAIRS = (("fno", "ctrl_fullstate", "control minus MXR3 FNO (same training records: complete-frame supervision with an explicit "
                                         "state estimate vs the end-to-end masked-input network)"),
               ("ctrl_fullstate", "diag_enc_mxr3fno_ones", "PF5 MXR3 FNO minus full-state FNO, both fed the same u0_hat"))
SLOT_METHODS = ("hybrid", "fno", "deeponet", "cno", "sdift")

# The two rule texts the aggregation checks (rex/fc5.py:379-414, verbatim).
FROZEN_RULES = {
    "frozen_aggregate.json": {
        "bootstrap": {"replicates": B_REPS, "seed": B_SEED, "strata": "regime (2D), none (KS)",
                      "implementation": "pf5.aggregate.paired exactly (fresh rng per comparison)"},
        "per_record_rule": "seeded methods are averaged per record over the seeds present; a record non-finite in any seed is a "
                           "failure, excluded from the mean and the paired comparisons and counted",
        "comparisons": "every method minus the hybrid on the same records, masks and views (2D views R50 H CL + R65 R80 BL LI V BD; "
                       "KS KU64 KL64 KC64 + KU32 KU96), joint and per horizon; view 'any': full-state FNO minus discovered "
                       "dynamics, both from the true u0 (privileged); extra: control minus FNO, PF5 FNO fed u0_hat minus control",
        "slots": "75 = 5 families x {hybrid, FNO, DeepONet, CNO-family, SDIFT} x seeds 1101-1103; 15 control slots separately",
        "sdift": "MISSING with the reason of results/stageA_sdift/verdict.json unless that verdict says qualified",
        "hybrid_seeds": "encoder seeds on one deterministic discovery fit and frozen policy",
        "reuse_check": "the pf5 Table 1 rows (mean, paired difference and interval) must be reproduced exactly from the pf5 "
                       "per-record export",
    },
    "frozen_aggregate_adapted.json": {
        "scope": "a method that did not pass its Stage A qualification but carries a PI admission record (results/fc5/admission/"
                 "admit_<method>.json, written once by `python -m rex.fc5 admit`); for that method this rule replaces the 'sdift' "
                 "line of frozen_aggregate.json, which stays in force, unchanged, for everything else and is never rewritten",
        "why_new_file": "frozen_aggregate.json was frozen before the PI decision E-0019 (SDIFT enters FORECAST-5 as a labelled local "
                        "adaptation); a frozen rule is never overwritten, so the admission rule is this separate file, written before "
                        "the aggregation reads any FORECAST-5 record of the admitted method",
        "admission": "the record holds the label, the decision id, the verdict file with its sha256, this file's sha256 and the utc; "
                     "the aggregation re-hashes both files and refuses on a change; a qualified verdict always wins (the admission is "
                     "then recorded as superseded and the qualified path applies)",
        "method_keys": "sdift -> sdift_adapt (kind mean_of_draws or empty), sdift_single -> sdift_adapt_single (kind single); other "
                       "kinds are skipped and counted; a repeated (family, view, kind, seed, sample) key is refused, never averaged",
        "rows": "every row of the admitted method in table_main, table_horizons, table_seeds, coverage_75 and per_record_fc5 carries "
                "the admission (ADAPTATION-ADMITTED), the decision id, the admission label and the verdict string",
        "comparisons": "computed exactly as for the qualified methods: the method minus the hybrid on the same records, masks and "
                       "views, joint and per horizon, pf5.aggregate.paired (10,000 replicates, seed 20261109, regime strata in 2D)",
        "coverage": "the method's 15 slots are ADAPTATION-ADMITTED, never EXISTS / NEW / MISSING; views_present / views_expected and "
                    "data_state (complete / partial / absent) give the data state",
        "pooling": "never pooled with qualified methods: by_status counts ADAPTATION-ADMITTED on its own, no best-method choice or count "
                   "of qualified methods includes it, and its records never set or change the regime of a record already known from "
                   "the other methods (conflicts are counted)",
    },
}


# ------------------------------------------------------------------------------------------------------------------- helpers
def clean(o):
    """JSON-safe copy: non-finite floats -> None, numpy scalars / arrays -> Python, paths -> str (rex/fc5.py:151-167)."""
    import numpy as np
    if o is None or isinstance(o, (bool, str)):
        return o
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, np.generic):
        return clean(o.item())
    if isinstance(o, Path):
        return str(o)
    return o


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv_gz(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fnum(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan


def kind_of(fam: str) -> str:
    return "ks" if fam == KSF else "2d"


def _remap(path, remap: Mapping[str, str] | None) -> Path:
    s = str(path or "")
    for a, b in sorted((remap or {}).items(), key=lambda kv: -len(kv[0])):
        if s.startswith(a):
            return Path(b + s[len(a):])
    return Path(s)


def _code_version() -> dict:
    return {"module": "pdeobs.bench.analyses.x5_fc5", "module_sha256": sha256_file(__file__), "ported_from": dict(SOURCE), "cohort": COHORT}


def _env() -> dict:
    import numpy as np
    return {"python": sys.version.split()[0], "numpy": np.__version__, "device": "cpu", "utc": utc()}


def require_frozen(results_root, name: str) -> dict:
    """The stored rule file <results>/fc5/frozen/<name> must hold the identical rule text (rex/fc5.py:418-426)."""
    p = Path(results_root) / "fc5" / "frozen" / name
    if not p.exists():
        raise RuntimeError("%s is missing: the FORECAST-5 rules are frozen before the data they judge" % p)
    stored = read_json(p)
    want = clean(FROZEN_RULES[name])
    if json.dumps(stored.get("rule"), sort_keys=True) != json.dumps(want, sort_keys=True):
        raise RuntimeError("%s differs from the rule text of this code version; a changed rule needs a new file, never an overwrite" % p)
    return {"path": str(p), "sha256": sha256_file(p), "frozen_utc": stored.get("utc")}


def frozen_rule_document(name: str) -> dict:
    """A rule file's content as rex/fc5.py:441-442 writes it (utc / code of this process): for fixtures and new studies."""
    return {"rule": FROZEN_RULES[name], "utc": utc(), "code": _code_version(), "env": _env(),
            "note": "written before any data judged by this rule are read"}


# ------------------------------------------------------------------------------------------------------------------- KS collect
def ks_collect(ks_cno_dir) -> dict:
    """step_ks_collect (rex/fc5.py:833-860) without writing: the three formal seeds' per_record_s<seed>.csv.gz (each verified
    against the digest in final_s<seed>.json) combined in seed order, and the summary fields. Refuses an unfinished seed."""
    out = Path(ks_cno_dir)
    rows, summ, files = [], {}, {}
    for s in SEEDS:
        sp, pr = out / ("final_s%d.json" % s), out / ("per_record_s%d.csv.gz" % s)
        if not (sp.exists() and pr.exists()):
            raise RuntimeError("seed %d is not finished (%s); the combined file needs all three formal seeds" % (s, sp))
        js = read_json(sp)
        got = sha256_file(pr)
        if (js.get("files") or {}).get(pr.name) != got:
            raise RuntimeError("%s differs from the digest recorded in %s" % (pr, sp))
        files[pr.name] = got
        for row in read_csv_gz(pr):
            rows.append([row[k] for k in HEADER_NEURAL])
        for v, b in (js.get("views") or {}).items():
            summ["%s|%d" % (v, s)] = {"mean": b.get("mean"), "failed": b.get("failed")}
        summ["train_seconds|%d" % s] = (js.get("train") or {}).get("seconds")
    return {"header": list(HEADER_NEURAL), "rows": rows, "summary": dict(summ, files=files, method="cno"),
            "test_ids": sorted({r[4] for r in rows})}


# ------------------------------------------------------------------------------------------------------------------- store
class Store:
    """v[(family, view, method)][seed][record] = joint relative L2 (nan = numerical failure); h[...] = (h1, h2, h3);
    regime[(family, record)]; camp[(family, view, method, seed, record)] = stored campaign joint (cross-check)."""

    def __init__(self):
        self.v, self.h, self.regime, self.sources, self.camp = {}, {}, {}, {}, {}

    def put(self, fam, view, method, seed, r, joint=None, hor=None, regime=None, src=None):
        seed = "-" if str(seed) in ("", "None", "-") else str(seed)
        if joint is not None:
            self.v.setdefault((fam, view, method), {}).setdefault(seed, {})[r] = float(joint)
        if hor is not None:
            self.h.setdefault((fam, view, method), {}).setdefault(seed, {})[r] = tuple(float(x) for x in hor)
        if regime:
            self.regime[(fam, r)] = str(regime)
        if src:
            self.sources.setdefault((fam, method), set()).add(str(src))

    def regimes(self, fam) -> dict:
        return {r: g for (f, r), g in self.regime.items() if f == fam}

    def crosscheck(self) -> dict:
        mism, n = [], 0
        for (fam, view, meth, seed, r), js in self.camp.items():
            ev = self.v.get((fam, view, meth), {}).get(seed, {}).get(r)
            if ev is None:
                mism.append({"key": [fam, view, meth, seed, r], "export": None, "stored": js})
                continue
            n += 1
            if not ((math.isnan(ev) and math.isnan(js)) or ev == js):
                mism.append({"key": [fam, view, meth, seed, r], "export": ev, "stored": js})
        return {"compared": n, "n_mismatches": len(mism), "mismatches": mism[:50]}


def hz_of(row) -> tuple:
    if row.get("status") not in (None, "", "ok"):
        return (math.nan, math.nan, math.nan)
    return tuple(fnum(row.get(k)) for k in ("h1", "h2", "h3"))


def per_record_mean(by):
    """pf5.aggregate.Store.per_record: seed mean per record, failure when any seed is non-finite; per-seed means."""
    import numpy as np
    if not by:
        return None, [], {}
    seeds = sorted(by)
    rids = sorted(set().union(*[set(x) for x in by.values()]))
    out = {}
    for r in rids:
        vals = [by[s].get(r, math.nan) for s in seeds]
        out[r] = float(np.mean(vals)) if all(math.isfinite(v) for v in vals) else math.nan
    sm = {s: float(np.nanmean([v for v in by[s].values()])) if any(math.isfinite(v) for v in by[s].values()) else None for s in seeds}
    return out, seeds, sm


def mean_of(d):
    import numpy as np
    v = [x for x in d.values() if math.isfinite(x)]
    return (float(np.mean(v)) if v else None), len(v), sum(1 for x in d.values() if not math.isfinite(x))


def paired(regimes, fam, a, b):
    """rex/fc5.py:1701-1717 = bench.stats.pf5_paired: mean(b - a) over the records finite in both, 95 % bootstrap interval
    (fresh rng of seed 20261109 per comparison, 10,000 replicates, strata = regime in 2D, one stratum for KS)."""
    if a is None or b is None:
        return None
    return pf5_paired(a, b, regimes, ks=fam == KSF, boot=B_REPS, seed=B_SEED)


def seed_sd(sm):
    import numpy as np
    vals = [v for v in sm.values() if v is not None]
    return float(np.std(vals, ddof=1)) if len(vals) >= 2 else None


def views_of(fam, include_any: bool = True) -> tuple:
    k = kind_of(fam)
    return PRIMARY[k] + SUPP[k] + (("any",) if include_any else ())


def hsplit(hz, k):
    return {s: {r: v[k] for r, v in by.items()} for s, by in hz.items()}


# ------------------------------------------------------------------------------------------------------------------- loaders
def load_pf5_export(st, pf5_results) -> dict:
    p = Path(pf5_results) / "aggregate_per_record" / "per_record_scores.csv.gz"
    n = 0
    for row in read_csv_gz(p):
        m = row["method"]
        if m not in PF5_METHODS:
            continue
        st.put(row["family"], row["view"], m, row["seed"], row["record"], joint=fnum(row["rel_l2_joint_or_u0"]),
               regime=row.get("regime") or None, src="pf5-20261109 per-record export")
        n += 1
    return {"path": str(p), "sha256": sha256_file(p), "rows_used": n}


def load_pf5_horizons(st, pf5_results) -> dict:
    R = Path(pf5_results)
    files = {}
    for fam in FAMILIES:
        for fname, kind in (("per_record.csv.gz", "eval"), ("per_record_baselines.csv.gz", "baselines")):
            p = R / fam / fname
            if not p.exists():
                files[str(p)] = "missing"
                continue
            for row in read_csv_gz(p):
                m = PF5_EVAL_MAP.get((row.get("init"), row.get("dynamics"))) if kind == "eval" else row.get("method")
                if m is None:
                    continue
                st.put(fam, row["view"], m, row.get("seed") or "-", rid(row["sample_id"]), hor=hz_of(row), regime=row.get("regime") or None)
            files[str(p)] = sha256_file(p)
    for meth in ("fno", "deeponet"):
        p = R / KSF / ("neural_%s" % meth) / "per_record_neural.csv.gz"
        if not p.exists():
            files[str(p)] = "missing"
            continue
        for row in read_csv_gz(p):
            st.put(KSF, row["view"], meth, row["seed"], rid(row["sample_id"]), hor=hz_of(row))
        files[str(p)] = sha256_file(p)
    return files


def _verified(path, recorded) -> str:
    got = sha256_file(path)
    if recorded and got != recorded:
        raise RuntimeError("%s: sha256 %s differs from the digest recorded by its producing step (%s)" % (path, got, recorded))
    return got


def load_rescore(st, dirs) -> dict:
    out = {}
    for d in dirs:
        d = Path(d)
        if not d.exists():
            out[str(d)] = "missing"
            continue
        for sp in sorted(d.glob("*/*/summary.json")):
            s = read_json(sp)
            pr = sp.parent / "per_record_horizons.csv.gz"
            got = _verified(pr, (s.get("files") or {}).get(pr.name))
            for row in read_csv_gz(pr):
                fam, view, meth, seed = row["family"], row["view"], row["method"], row["seed"]
                r = rid(row["sample_id"])
                js = fnum(row["rel_l2_joint_stored"])
                if meth == "cno":
                    joint = js if math.isfinite(js) else (fnum(row["rel_l2_joint_rescored"]) if row.get("status") == "ok" else math.nan)
                    st.put(fam, view, "cno", seed, r, joint=joint, hor=hz_of(row), regime=row.get("regime"),
                           src="x5-20261110 campaign old9 + rescored horizons")
                else:
                    st.put(fam, view, meth, seed, r, hor=hz_of(row), regime=row.get("regime"))
                    st.camp[(fam, view, meth, str(seed), r)] = js
            out[str(sp.parent)] = {"run": s.get("run"), "all_views_reproduce": s.get("all_views_reproduce"), "sha256": got}
    return out


def load_ks_cno(st, ks_dir) -> dict:
    base = Path(ks_dir) / "ks_cno"
    comb = base / "per_record_neural.csv.gz"
    if comb.exists():
        fs = read_json(base / "final_summary.json") if (base / "final_summary.json").exists() else {}
        files = [(comb, (fs.get("files") or {}).get(comb.name))]
    else:
        files = []
        for s in SEEDS:
            p, sp = base / ("per_record_s%d.csv.gz" % s), base / ("final_s%d.json" % s)
            if p.exists() and sp.exists():
                files.append((p, (read_json(sp).get("files") or {}).get(p.name)))
    out = {}
    for p, rec in files:
        out[str(p)] = _verified(p, rec)
        for row in read_csv_gz(p):
            ok = row.get("status") == "ok"
            st.put(KSF, row["view"], "cno", row["seed"], rid(row["sample_id"]), joint=fnum(row["rel_l2_joint"]) if ok else math.nan,
                   hor=hz_of(row), regime="ks", src="x5-20261110 KS CompactCNO1d")
    return out


def load_compose(st, dirs) -> dict:
    out = {}
    for d in dirs:
        d = Path(d)
        if not d.exists():
            out[str(d)] = "missing"
            continue
        for sp in sorted(d.glob("**/s11*/summary.json")):
            s = read_json(sp)
            pr = sp.parent / "per_record.csv.gz"
            got = _verified(pr, (s.get("files") or {}).get(pr.name))
            for row in read_csv_gz(pr):
                m = COMPOSE_MAP.get((row["init"], row["dynamics"]))
                if m is None:
                    continue
                ok = row["status"] == "ok"
                st.put(row["family"], row["view"], m, row["seed"], rid(row["sample_id"]), joint=fnum(row["rel_l2_joint"]) if ok else math.nan,
                       hor=hz_of(row), regime=row.get("regime"), src="x5-20261110 composition")
            out[str(sp.parent)] = {"family": s.get("family"), "seed": s.get("seed"), "sha256": got,
                                   "replay_ok": (read_json(sp.parent / "replay_check.json").get("ok") if (sp.parent / "replay_check.json").exists() else None)}
    return out


def sdift_state(verdict_path) -> dict:
    p = Path(verdict_path)
    if not p.exists():
        return {"qualified": False, "verdict": None,
                "reason": "MISSING: the Stage A SDIFT verdict (%s) is absent, so SDIFT is not qualified and no FORECAST-5 SDIFT slot "
                          "was run" % p}
    v = read_json(p)
    q = v.get("qualified")
    if q is None:
        q = str(v.get("status") or v.get("verdict") or "").strip().lower() in ("qualified", "pass", "passed")
    rec = {"path": str(p), "sha256": sha256_file(p)}
    if not q:
        return {"qualified": False, "verdict": rec,
                "reason": "MISSING: Stage A verdict = not qualified (%s)" % (v.get("reason") or v.get("summary") or "no reason given")}
    return {"qualified": True, "verdict": rec, "reason": "qualified by Stage A (%s)" % p}


def load_sdift(st, sdift_dir) -> dict:
    import numpy as np
    files = sorted(Path(sdift_dir).glob("**/per_record*.csv.gz")) if sdift_dir and Path(sdift_dir).exists() else []
    acc = {}
    for p in files:
        for row in read_csv_gz(p):
            kind = (row.get("kind") or "mean_of_draws").strip()
            m = "sdift_single" if kind == "single" else "sdift"
            ok = row.get("status") == "ok"
            key = (row["family"], row["view"], m, row["seed"], rid(row["sample_id"]))
            acc.setdefault(key, []).append((fnum(row.get("rel_l2_joint")) if ok else math.nan, hz_of(row), row.get("regime")))
    for (fam, view, m, seed, r), vals in acc.items():
        j = [x[0] for x in vals]
        hs = np.array([x[1] for x in vals], dtype=np.float64)
        joint = float(np.mean(j)) if all(math.isfinite(x) for x in j) else math.nan
        hor = tuple(float(x) for x in hs.mean(0)) if np.isfinite(hs).all() else (math.nan, math.nan, math.nan)
        st.put(fam, view, m, seed, r, joint=joint, hor=hor, regime=vals[0][2], src="Stage A qualified SDIFT")
    return {"files": {str(p): sha256_file(p) for p in files}}


# ------------------------------------------------------------------------------------------------------------------- admissions
def admission_path(results_root, method: str) -> Path:
    return Path(results_root) / "fc5" / "admission" / ("admit_%s.json" % method)


def admissions(results_root, *, remap: Mapping[str, str] | None = None) -> dict:
    """{method: validated admission record}; empty without a record (rex/fc5.py:1894-1909)."""
    out = {}
    for m in ADMITTABLE:
        p = admission_path(results_root, m)
        if not p.exists():
            continue
        rec = read_json(p)
        if not isinstance(rec, dict) or rec.get("schema") != ADMISSION_SCHEMA or rec.get("method") != m:
            raise RuntimeError("%s is not a %s admission record of %s" % (p, ADMISSION_SCHEMA, m))
        for role in ("verdict", "frozen"):
            f = _remap((rec.get(role) or {}).get("path") or "", remap)
            if not f.is_file() or sha256_file(f) != rec[role].get("sha256"):
                raise RuntimeError("%s: the %s file %s is absent or changed since the admission; resolve by hand" % (p, role, f))
        out[m] = dict(rec, path=str(p), sha256=sha256_file(p))
    return out


def labels_with(active: dict) -> dict:
    """LABELS plus the method keys of the active admissions, placed after the qualified SDIFT keys (rex/fc5.py:1963-1982)."""
    if not active:
        return LABELS
    extra = {}
    for m, rec in active.items():
        for kind, key in ADMITTABLE[m]["methods"].items():
            what = "mean of the posterior draws" if kind == "mean_of_draws" else "expected single draw"
            extra[key] = ("%s; %s" % (rec["label"], what),
                          "ordinary information; labelled adaptation admitted by the PI (%s), Stage A verdict %s: not qualified, never "
                          "pooled with qualified methods" % (rec["decision"], rec["verdict"]["verdict"]))
    out = {}
    for k, v in LABELS.items():
        out[k] = v
        if k == "sdift_single":
            out.update(extra)
    for k, v in extra.items():
        out.setdefault(k, v)
    return out


def adapted_flags(active: dict) -> dict:
    out = {}
    for m, rec in active.items():
        for key in ADMITTABLE[m]["methods"].values():
            out[key] = {"admission": ADMITTED, "decision": rec["decision"], "adaptation_label": rec["label"],
                        "verdict": rec["verdict"]["verdict"]}
    return out


def adapted_slots(active: dict) -> dict:
    return {ADMITTABLE[m]["slot"]: {"data_method": ADMITTABLE[m]["methods"]["mean_of_draws"], "label": rec["label"],
                                    "verdict": rec["verdict"]["verdict"], "decision": rec["decision"]} for m, rec in active.items()}


def load_sdift_adapted(st, sdift_dir, adm) -> dict:
    """The admitted SDIFT adaptation's records under their own method keys (rex/fc5.py:2001-2045): a repeated (family, view, kind,
    seed, sample[, draw]) key is refused; other kinds are skipped and counted; a known regime is never changed (conflicts counted)."""
    import numpy as np
    keys = ADMITTABLE["sdift"]["methods"]
    d = Path(sdift_dir) if sdift_dir else None
    files = sorted(d.glob("**/per_record*.csv.gz")) if d is not None and d.is_dir() else []
    src = "SDIFT labelled local adaptation admitted by the PI (%s; verdict %s)" % (adm["decision"], adm["verdict"]["verdict"])
    seen, skipped, conflicts, n = {}, {}, 0, 0
    acc = {}
    for p in files:
        for row in read_csv_gz(p):
            kind = (row.get("kind") or "mean_of_draws").strip()
            m = keys.get(kind)
            if m is None:
                skipped[kind] = skipped.get(kind, 0) + 1
                continue
            fam, view, seed, r = row["family"], row["view"], str(row["seed"]), rid(row["sample_id"])
            key = (fam, view, m, seed, r)
            dkey = key + ((str(row.get("draw") or ""),) if kind == "single" else ("",))
            if dkey in seen:
                raise RuntimeError("repeated SDIFT record %s in %s (first in %s): point --sdift-dir at one output folder" % (dkey, p, seen[dkey]))
            seen[dkey] = str(p)
            reg = row.get("regime") or None
            known = st.regime.get((fam, r))
            if reg and known and known != reg:
                conflicts += 1
            ok = row.get("status") == "ok"
            acc.setdefault(key, {"vals": [], "reg": reg, "known": known})
            acc[key]["vals"].append((fnum(row.get("rel_l2_joint")) if ok else math.nan, hz_of(row)))
            n += 1
    for (fam, view, m, seed, r), rec in acc.items():
        j = [x[0] for x in rec["vals"]]
        hs = np.array([x[1] for x in rec["vals"]], dtype=np.float64)
        joint = float(np.mean(j)) if all(math.isfinite(x) for x in j) else math.nan
        hor = tuple(float(x) for x in hs.mean(0)) if np.isfinite(hs).all() else (math.nan, math.nan, math.nan)
        st.put(fam, view, m, seed, r, joint=joint, hor=hor, regime=rec["reg"] if (rec["reg"] and not rec["known"]) else None, src=src)
    side = d / "admission.json" if d is not None else None
    return {"dir": str(d) if d is not None else None, "files": {str(p): sha256_file(p) for p in files}, "rows_used": n,
            "skipped_kinds": skipped, "regime_conflicts": conflicts, "method_keys": dict(keys),
            "producer_admission": {"path": str(side), "sha256": sha256_file(side)} if side is not None and side.is_file() else None}


# ------------------------------------------------------------------------------------------------------------------- tables
def table_main(st, labels=None, flags=None) -> list:
    labels = labels or LABELS
    flags = flags or {}
    rows = []
    for fam in FAMILIES:
        reg = st.regimes(fam)
        for view in views_of(fam):
            base = "hybrid" if view != "any" else "diag_trueu0_disc"
            bpr = per_record_mean(st.v.get((fam, view, base)))[0]
            for meth in labels:
                by = st.v.get((fam, view, meth))
                if not by:
                    continue
                pr, seeds, sm = per_record_mean(by)
                mu, n, nf = mean_of(pr)
                c = paired(reg, fam, bpr, pr) if (bpr is not None and meth != base) else None
                rows.append(dict({"family": fam, "view": view, "primary": view in PRIMARY[kind_of(fam)], "method": meth, "label": labels[meth][0],
                                  "information": labels[meth][1], "cohort": "x5-20261110" if meth in X5_METHODS else "pf5-20261109",
                                  "seed_semantics": SEED_SEMANTICS.get(meth, "deterministic (no seed)"), "n_records": n, "n_failed": nf,
                                  "mean_rel_l2": mu, "seeds": ",".join(seeds), "seed_means": json.dumps(clean(sm)), "seed_sd": seed_sd(sm),
                                  "baseline": base, "delta_vs_baseline": c["delta"] if c else None, "ci_lo": c["lo"] if c else None,
                                  "ci_hi": c["hi"] if c else None, "n_paired": c["n"] if c else None,
                                  "baseline_better": (c["lo"] > 0) if c else None, "baseline_worse": (c["hi"] < 0) if c else None,
                                  "sources": "; ".join(sorted(st.sources.get((fam, meth), [])))}, **flags.get(meth, {})))
    return rows


def table_extra(st) -> list:
    rows = []
    for fam in FAMILIES:
        reg = st.regimes(fam)
        for view in views_of(fam, include_any=False):
            for base, other, label in EXTRA_PAIRS:
                a_ = per_record_mean(st.v.get((fam, view, base)))[0]
                b_ = per_record_mean(st.v.get((fam, view, other)))[0]
                c = paired(reg, fam, a_, b_)
                if c is None:
                    continue
                rows.append({"family": fam, "view": view, "baseline": base, "method": other, "meaning": label,
                             "delta": c["delta"], "ci_lo": c["lo"], "ci_hi": c["hi"], "n_paired": c["n"]})
    return rows


def table_horizons(st, labels=None, flags=None) -> list:
    labels = labels or LABELS
    flags = flags or {}
    rows = []
    for fam in FAMILIES:
        reg = st.regimes(fam)
        for view in views_of(fam):
            base = "hybrid" if view != "any" else "diag_trueu0_disc"
            bh = st.h.get((fam, view, base))
            bprs = [per_record_mean(hsplit(bh, k))[0] if bh else None for k in range(3)]
            for meth in labels:
                hz = st.h.get((fam, view, meth))
                if not hz:
                    continue
                for k in range(3):
                    pr, seeds, sm = per_record_mean(hsplit(hz, k))
                    mu, n, nf = mean_of(pr)
                    c = paired(reg, fam, bprs[k], pr) if (bprs[k] is not None and meth != base) else None
                    rows.append(dict({"family": fam, "view": view, "horizon": k + 1, "method": meth, "n_records": n, "n_failed": nf,
                                      "mean_rel_l2": mu, "seeds": ",".join(seeds), "seed_means": json.dumps(clean(sm)), "baseline": base,
                                      "delta_vs_baseline": c["delta"] if c else None, "ci_lo": c["lo"] if c else None,
                                      "ci_hi": c["hi"] if c else None, "n_paired": c["n"] if c else None},
                                     **(dict(flags[meth], label=labels[meth][0]) if meth in flags else {})))
    return rows


def table_seeds(st, labels=None, flags=None) -> list:
    import numpy as np
    labels = labels or LABELS
    flags = flags or {}
    rows = []
    for (fam, view, meth), by in sorted(st.v.items()):
        if meth not in labels:
            continue
        extra = dict(flags[meth], label=labels[meth][0]) if meth in flags else {}
        sm = {}
        for s in sorted(by):
            vals = [v for v in by[s].values() if math.isfinite(v)]
            sm[s] = float(np.mean(vals)) if vals else None
            rows.append(dict({"family": fam, "view": view, "method": meth, "seed": s, "seed_semantics": SEED_SEMANTICS.get(meth, "deterministic (no seed)"),
                              "mean_rel_l2": sm[s], "n_finite": len(vals), "n_failed": len(by[s]) - len(vals)}, **extra))
        if len(sm) >= 2:
            rows.append(dict({"family": fam, "view": view, "method": meth, "seed": "sd", "seed_semantics": "sample SD over the seeds (ddof 1)",
                              "mean_rel_l2": seed_sd(sm), "n_finite": None, "n_failed": None}, **extra))
    return rows


def default_reason(fam, meth) -> str:
    if meth in ("hybrid", "fno", "deeponet"):
        return "not in the pf5 per-record export"
    if meth == "cno":
        return "no rescored old9 output in the aggregation inputs" if fam != KSF else "no KS CompactCNO1d formal output"
    if meth == "ctrl_fullstate":
        return "no composition output in the aggregation inputs"
    if meth == "sdift":
        return "qualified by Stage A, but no FORECAST-5 SDIFT per-record output in the aggregation inputs"
    return "not available"


def coverage_rows(st, reasons, sdift, n_test=None, families=FAMILIES, methods=SLOT_METHODS + ("ctrl_fullstate",), admitted=None) -> list:
    """The 75 method slots and the 15 control slots (rex/fc5.py:2149-2197): EXISTS (pf5-20261109) / NEW (x5-20261110) / MISSING
    with the reason, or ADAPTATION-ADMITTED with the data state of the admitted method keys."""
    n_test = n_test or N_TEST
    rows = []
    for fam in families:
        k = kind_of(fam)
        vlist = PRIMARY[k] + SUPP[k]
        nexp = n_test[k]
        for meth in methods:
            adm = None if (meth == "sdift" and sdift.get("qualified")) else (admitted or {}).get(meth)
            data_meth = adm["data_method"] if adm else meth
            for s in SEEDS:
                present, short, nfail = [], [], 0
                for v in vlist:
                    by = st.v.get((fam, v, data_meth), {}).get(str(s))
                    if by is None:
                        short.append(v)
                        continue
                    if len(by) != nexp:
                        short.append("%s (%d of %d records)" % (v, len(by), nexp))
                        continue
                    present.append(v)
                    nfail += sum(1 for x in by.values() if not math.isfinite(x))
                full = len(present) == len(vlist)
                reused = meth in ("hybrid", "fno", "deeponet")
                if adm:
                    status = ADMITTED
                    reason = "" if full else ("partial: views missing or incomplete: " + ", ".join(short) if present else
                                              reasons.get((fam, meth, s)) or "admitted labelled adaptation (%s); no FORECAST-5 per-record "
                                                                              "output of %s in the aggregation inputs" % (adm["decision"], data_meth))
                elif meth == "sdift" and not sdift.get("qualified"):
                    status, reason = "MISSING", sdift.get("reason")
                elif full:
                    status, reason = ("EXISTS" if reused else "NEW"), ""
                elif present:
                    status, reason = "MISSING", "partial: views missing or incomplete: " + ", ".join(short)
                else:
                    status, reason = "MISSING", reasons.get((fam, meth, s)) or default_reason(fam, meth)
                row = {"family": fam, "method": meth, "seed": s, "status": status,
                       "cohort": ("pf5-20261109" if reused else "x5-20261110") if status != "MISSING" else "",
                       "seed_semantics": SEED_SEMANTICS.get(meth, ""), "views_present": len(present), "views_expected": len(vlist),
                       "n_failed_records": nfail, "reason": reason,
                       "sources": "; ".join(sorted(st.sources.get((fam, data_meth), [])))}
                if adm:
                    row.update(admission=ADMITTED, decision=adm["decision"], adaptation_label=adm["label"], verdict=adm["verdict"],
                               data_state="complete" if full else ("partial" if present else "absent"), data_method=data_meth)
                rows.append(row)
    return rows


def collect_reasons(rescore_dirs: Sequence, ks_dir, compose2d_dirs: Sequence) -> dict:
    """{(family, method, seed): reason} from the rescore status files, the KS CNO choice / final files and the composition failure
    records (rex/fc5.py:2200-2221; the argparse namespace replaced by its three fields)."""
    reasons = {}
    for d in rescore_dirs:
        for sp in sorted(Path(d).glob("*/status.live.json")):
            j = read_json(sp)
            for e in (j.get("runs") or {}).values():
                if e.get("state") not in ("completed", "rescored"):
                    reasons[(j.get("family"), e.get("method"), int(e.get("seed")))] = "%s: %s" % (e.get("state"), e.get("reason") or "")
    ks = Path(ks_dir) / "ks_cno"
    ch = ks / "choice.json"
    for s in SEEDS:
        if not ch.exists():
            reasons.setdefault((KSF, "cno", s), "KS CompactCNO1d learning-rate development not finished (no choice.json)")
        elif not read_json(ch).get("qualified"):
            reasons.setdefault((KSF, "cno", s), "KS CompactCNO1d failed its pre-score checks: %s" % read_json(ch).get("qualification"))
        elif not (ks / ("final_s%d.json" % s)).exists():
            reasons.setdefault((KSF, "cno", s), "formal seed not trained / evaluated yet")
    for d in list(compose2d_dirs) + [str(Path(ks_dir) / "compose_ks")]:
        for fp in sorted(Path(d).glob("**/s11*.failure.live.json")):
            j = read_json(fp)
            reasons.setdefault((j.get("family"), "ctrl_fullstate", int(j.get("seed"))), "composition failed: %s" % j.get("error"))
    return reasons


def reuse_check(main_rows, table1_path, tol: float = 1e-12) -> dict:
    p = Path(table1_path)
    if not p.exists():
        return {"path": str(p), "state": "missing", "n_compared": 0, "mismatches": []}
    with open(p, newline="", encoding="utf-8") as f:
        ref = {(r["family"], r["view"], r["method"]): r for r in csv.DictReader(f)}
    mism, n = [], 0
    for r in main_rows:
        key = (r["family"], r["view"], r["method"])
        if r["method"] not in PF5_ORDINARY or key not in ref or ref[key].get("status") != "ok":
            continue
        for mine, theirs in (("mean_rel_l2", "mean_rel_l2"), ("delta_vs_baseline", "delta_vs_hybrid"), ("ci_lo", "ci_lo"), ("ci_hi", "ci_hi")):
            x = r.get(mine)
            y = fnum(ref[key].get(theirs)) if ref[key].get(theirs) not in (None, "") else None
            if x is None and y is None:
                continue
            n += 1
            if x is None or y is None or abs(float(x) - float(y)) > tol:
                mism.append({"key": list(key), "column": mine, "mine": x, "pf5": y})
    return {"path": str(p), "sha256": sha256_file(p), "state": "ok" if not mism else "mismatch", "n_compared": n, "mismatches": mism[:50],
            "n_mismatches": len(mism)}


# ------------------------------------------------------------------------------------------------------------------- aggregate
def aggregate(*, results_root, pf5_results, pf5_table1=None, rescore_dirs: Sequence = (), compose2d_dirs: Sequence = (), ks_dir=None,
              sdift_verdict=None, sdift_dir=None, allow_mismatch: bool = False, no_reuse_check: bool = False,
              remap: Mapping[str, str] | None = None, tag: str = "") -> dict:
    """step_aggregate (rex/fc5.py:2247-2327) without writing. The rex CLI defaults are explicit arguments here:
    ``pf5_table1`` <pf5_results>/aggregate/table1_ordinary.csv, ``ks_dir`` <results_root>/fc5, ``sdift_verdict``
    <results_root>/stageA_sdift/verdict.json, ``sdift_dir`` <results_root>/stageA_sdift/forecast5; ``rescore_dirs`` /
    ``compose2d_dirs`` the copied rescore_old9 / compose2d folders (rex: <REX>/inputs/fc5_<account>/...). Returns {"tables": {file name:
    rows}, "per_record": (header, rows), "summary": aggregate.json content without its "files" digests}."""
    results_root = Path(results_root)
    pf5_table1 = pf5_table1 if pf5_table1 is not None else Path(pf5_results) / "aggregate" / "table1_ordinary.csv"
    ks_dir = ks_dir if ks_dir is not None else results_root / "fc5"
    sdift_verdict = sdift_verdict if sdift_verdict is not None else results_root / "stageA_sdift" / "verdict.json"
    sdift_dir = sdift_dir if sdift_dir is not None else results_root / "stageA_sdift" / "forecast5"
    fr = require_frozen(results_root, "frozen_aggregate.json")
    st = Store()
    inputs = {"pf5_export": load_pf5_export(st, pf5_results), "pf5_horizons": load_pf5_horizons(st, pf5_results),
              "rescore": load_rescore(st, rescore_dirs), "ks_cno": load_ks_cno(st, ks_dir),
              "compose": load_compose(st, list(compose2d_dirs) + [str(Path(ks_dir) / "compose_ks")])}
    sd = sdift_state(sdift_verdict)
    adm = admissions(results_root, remap=remap)
    fr_adapted = require_frozen(results_root, ADAPTED_RULE) if adm else None
    for m, rec in adm.items():
        if rec["frozen"]["sha256"] != fr_adapted["sha256"]:
            raise RuntimeError("%s was written against another %s (sha256 %s, now %s)" % (rec["path"], ADAPTED_RULE, rec["frozen"]["sha256"],
                                                                                         fr_adapted["sha256"]))
    active = {}
    if sd["qualified"]:                    # a qualified verdict always wins: the admission (if any) is superseded
        inputs["sdift"] = load_sdift(st, sdift_dir)
    elif "sdift" in adm:
        inputs["sdift_adapted"] = load_sdift_adapted(st, sdift_dir, adm["sdift"])
        active["sdift"] = adm["sdift"]
    labels, flags = labels_with(active), adapted_flags(active)
    cross = st.crosscheck()
    if cross["n_mismatches"] and not allow_mismatch:
        raise RuntimeError("campaign scores in the rescore files differ from the pf5 export: %s" % cross["mismatches"][:3])
    main = table_main(st, labels, flags)
    reuse = reuse_check(main, pf5_table1) if not no_reuse_check else {"state": "skipped (--no-reuse-check)"}
    if reuse.get("state") == "mismatch" and not allow_mismatch:
        raise RuntimeError("pf5 Table 1 is not reproduced: %s" % reuse["mismatches"][:3])
    extra, hz, seeds = table_extra(st), table_horizons(st, labels, flags), table_seeds(st, labels, flags)
    cov = coverage_rows(st, collect_reasons(rescore_dirs, ks_dir, compose2d_dirs), sd, admitted=adapted_slots(active))
    per = []
    keys = sorted(set(st.v) | set(st.h))
    for key in keys:
        fam, view, meth = key
        if meth not in labels:
            continue
        acol = ([flags[meth][c] for c in ("admission", "decision", "adaptation_label", "verdict")] if meth in flags
                else ["", "", "", ""]) if active else []
        byv, byh = st.v.get(key, {}), st.h.get(key, {})
        for s in sorted(set(byv) | set(byh)):
            for r in sorted(set(byv.get(s, {})) | set(byh.get(s, {}))):
                hv = byh.get(s, {}).get(r, (None, None, None))
                per.append([fam, view, meth, s, r, st.regime.get((fam, r), ""), byv.get(s, {}).get(r, ""), *["" if x is None else x for x in hv],
                            "x5-20261110" if meth in X5_METHODS else "pf5-20261109", labels[meth][1], *acol])
    per_header = list(PER_RECORD_HEADER)
    if active:
        per_header += ["admission", "decision", "adaptation_label", "verdict"]
    slots = [r for r in cov if r["method"] in SLOT_METHODS]
    statuses = ("EXISTS", "NEW", "MISSING") + ((ADMITTED,) if active else ())
    summ = {"tag": tag, "frozen": fr, "inputs": inputs, "sdift": sd, "crosscheck": cross, "reuse_check": reuse,
            "coverage": {"slots": len(slots), "by_status": {k: sum(1 for r in slots if r["status"] == k) for k in statuses},
                         "control": {k: sum(1 for r in cov if r["method"] == "ctrl_fullstate" and r["status"] == k) for k in ("NEW", "MISSING")}},
            "test_records": {fam: len(set().union(*[set(x) for x in (st.v.get((fam, PRIMARY[kind_of(fam)][0], "hybrid")) or {"-": {}}).values()]))
                             for fam in FAMILIES},
            "bootstrap": {"replicates": B_REPS, "seed": B_SEED, "strata": "regime (2D), none (KS)"},
            "code": _code_version(), "env": _env(), "utc": utc()}
    if adm:
        summ["adapted_rule"] = fr_adapted
        summ["admissions"] = {m: {"path": rec["path"], "sha256": rec["sha256"], "label": rec["label"], "decision": rec["decision"],
                                  "verdict": rec["verdict"], "frozen": rec["frozen"], "method_keys": rec.get("method_keys"),
                                  "state": "active" if m in active else "superseded: %s says qualified, the qualified path applies" % sdift_verdict}
                              for m, rec in adm.items()}
        summ["adapted"] = {}
        for m in active:
            mk = set(ADMITTABLE[m]["methods"].values())
            own = [r for r in slots if r["method"] == ADMITTABLE[m]["slot"]]
            summ["adapted"][m] = {"status": ADMITTED, "slots": len(own),
                                  "by_data_state": {k: sum(1 for r in own if r.get("data_state") == k) for k in ("complete", "partial", "absent")},
                                  "table_main_rows": sum(1 for r in main if r["method"] in mk),
                                  "rule": "separate method keys %s, separate rows and counts; never pooled with qualified methods" % sorted(mk)}
    return {"tables": {"table_main.csv": main, "table_extra_pairs.csv": extra, "table_horizons.csv": hz, "table_seeds.csv": seeds,
                       "coverage_75.csv": slots, "coverage_control.csv": [r for r in cov if r["method"] == "ctrl_fullstate"]},
            "per_record": (per_header, per), "summary": summ, "store": st}


def _write_csv_dicts(path, rows) -> str:
    """rex/fc5.py:205-222: a DictWriter over the union of the row keys in first-seen order; None -> ''."""
    path = Path(path)
    if path.exists():
        raise FileExistsError("%s exists; results are never overwritten" % path)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    tmp = path.with_name(path.name + ".tmp-%d" % os.getpid())
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in keys})
    os.replace(tmp, path)
    return sha256_file(path)


def _write_csv_gz(path, header, rows) -> str:
    path = Path(path)
    if path.exists():
        raise FileExistsError("%s exists; results are never overwritten" % path)
    tmp = path.with_name(path.name + ".tmp-%d" % os.getpid())
    with gzip.open(tmp, "wt", encoding="utf-8", newline="", compresslevel=5) as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)
    return sha256_file(path)


def write_aggregate(result: Mapping[str, Any], out_dir) -> dict:
    """The files of rex/fc5.py:2297-2325 into a NEW directory; aggregate.json gets the "files" digests."""
    d = Path(out_dir)
    if d.exists() and any(d.iterdir()):
        raise FileExistsError("%s is not empty; results go into a new directory" % d)
    d.mkdir(parents=True, exist_ok=True)
    header, rows = result["per_record"]
    files = {"per_record_fc5.csv.gz": _write_csv_gz(d / "per_record_fc5.csv.gz", header, rows)}
    for name, trows in result["tables"].items():
        files[name] = _write_csv_dicts(d / name, trows)
    summ = dict(result["summary"], files=files)
    write_once_json(d / "aggregate.json", clean(summ))
    return {"dir": str(d), "coverage": summ["coverage"], "reuse_check": summ["reuse_check"].get("state"),
            "crosscheck": summ["crosscheck"]["n_mismatches"]}


def describe() -> dict:
    return {"source": dict(SOURCE), "slots": len(FAMILIES) * len(SLOT_METHODS) * len(SEEDS), "control_slots": len(FAMILIES) * len(SEEDS),
            "bootstrap": {"replicates": B_REPS, "seed": B_SEED}, "rules": sorted(FROZEN_RULES), "admittable": sorted(ADMITTABLE)}


__all__ = ["ADMITTABLE", "ADMITTED", "B_REPS", "B_SEED", "COMPOSE_MAP", "EXTRA_PAIRS", "FAMILIES", "FROZEN_RULES", "LABELS", "PRIMARY",
           "SEED_SEMANTICS", "SLOT_METHODS", "SOURCE", "SUPP", "Store", "X5_METHODS", "adapted_flags", "adapted_slots", "admissions",
           "aggregate", "collect_reasons", "coverage_rows", "describe", "frozen_rule_document", "hz_of", "ks_collect", "labels_with",
           "load_compose", "load_ks_cno", "load_pf5_export", "load_pf5_horizons", "load_rescore", "load_sdift", "load_sdift_adapted",
           "mean_of", "paired", "per_record_mean", "require_frozen", "reuse_check", "rid", "run_id", "sdift_state", "seed_sd",
           "table_extra", "table_horizons", "table_main", "table_seeds", "views_of", "write_aggregate"]
