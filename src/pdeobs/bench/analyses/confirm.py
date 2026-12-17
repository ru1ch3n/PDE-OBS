"""Confirmation and paired statistics of the October revision (component A10); analysis keys ``t7_confirm`` and
``e4_rpb_paired``. ``run(config)`` dispatches on ``config["analysis"]``.

T7  the confirmation statistics on the sealed V2 confirmation parents (600 per slice, 200 per physical regime): per (slice,
    view, method, seed) n / missing / non-finite, mean, median, p90, p95, max, failure rate (rel L2 >= 1) and Skill_mu
    against the training-mean predictor; paired differences d = e_A - e_B per parent with a regime-stratified bootstrap whose
    resamples are shared by every method, view, mask and seed of a slice; training seeds kept separate. Claims C1 (static
    covariance cov_n1 vs every named neural model: the 1,425 per-seed comparisons of the audit table label_t7_c1_1425.csv),
    C2 (D3 / C3 transfer and the MXR3 mixtures, per seed), C3 (Poisson rough grid jitter), C4 (NS medium nested densities),
    C5 (NS rough information control). Only stored per-record errors are read: no model is run, no confirmation target is
    read, nothing is fitted or chosen on the confirmation set.
E4  the paired statistics of the external RPB Poisson results: in-distribution test (v2eval7, 256 records) and OOD
    (rpbood, 256 records) analysed separately with a plain parent bootstrap (one regime): (a) MXR2 vs the destination
    specialist, (b) every neural model x protocol x seed vs covariance, gappy POD and interpolation per view, (c) FNO vs
    Voronoi-CNN + normaliser.

Port (tier P, verbatim): same arithmetic, seeds, constants, defaults and bootstrap draws as the campaign modules (own code of
the PDE-OBS authors; local copies of the October campaign code, cited as file:line):

  rev8k/n7stats.py   sha256 0000e00fd65a93f0277da878ccb4e9223661df8e87f8a42c51d174fba848bd90 (360 lines)
                     STATIC_VIEWS / UCL / FAIL_AT 26-28, parse_pid 31-37, load_neural 40-72, load_classical 75-91, Slice
                     94-114, describe 117-130, boot_mean 133-136, paired 139-149, ratio_ci 152-160, main 163-356 (task
                     defaults 178, slice seeds 186-196, summary 197-209, C1 210-231, C2 232-258, C3 259-295, C4 296-323,
                     C5 324-348)
  rev8k/rpbstats.py  sha256 49e479d56373ed5b0a92904bfad5505c3e8e9d17295039b8118eaa0a98bbd27a (112 lines)
                     VIEWS / CLS 18-19, task defaults 34, inputs 37-72, statistics 73-101
  plan8k/make_t78.py sha256 ca4ad76735d083035204806c2dc4c87a0e7257f21afb584b510b62292065243c (the T7 task: boot 2000,
                     boot_seed 20261015, lines 21-23)

Reused package code (E06 / E08), never copied:
  * Slice(ids, regime, B, seed) (n7stats.py:97-105) is pdeobs.bench.stats.resamples(ids, regimes, preset_key="oct_t7",
    boot=B, seed=seed) = pdeobs.revision.stats.ParentResamples with the campaign's regime strings: the same sorted ids, the
    same strata in sorted order and the same rng.choice calls, so the index matrix is identical. The campaign labels an id
    without a regime "None" (str(regime.get(i))), ParentResamples "all"; the bench passes the campaign's strings explicitly.
    E4 (one regime 'rpb', rpbstats.py:73) is bench.stats.resamples(ids, preset_key="rpb_e4", seed=seed): one stratum, the
    identical matrix.
  * Slice.vec / boot_mean / paired (n7stats.py:107-149) are ParentResamples.vector / boot_mean and
    pdeobs.revision.stats.paired_difference: the same operations on float64 vectors. bench.stats.paired wraps the same
    numbers with labels; the stored outputs are the bare dicts, so this module calls the engine.
  * describe and ratio_ci (n7stats.py:117-130, 152-160) are ported here (no package equivalent with these fields).
  * pdeobs.bench.records.PerRecordTable (E08): per-record tables of schema pdeobs-per-record/1 are an input route
    (t7_inputs_from_tables, e4_inputs_from_table) besides the campaign-root readers.
  * pdeobs.bench.analyses.e125.compare_tree: leaf-by-leaf comparison with the stored results.

Bench guards (they never change a number; they refuse inputs the statistics must not silently absorb): a record id twice in
one block, two stored blocks for one (model, seed, view), a block that misses records of its population (the paired means
would run over a smaller denominator), a population size or regime count other than the declared one. ``strict=False`` /
``require_complete=False`` reproduce the campaign's silent behaviour (last value wins; missing records are NaN and leave the
nan-means).

Stored results replayed by receipt R04 (class T1: statistics recomputed from identical per-record inputs with the identical
resample matrix: exact, gate 1e-12): the T7 output runs/<T7 task>/t7.json of the October root and the audit table
label_t7_c1_1425.csv (sha256 b504c102bd10f75e52931b276f6db077eedeaed344e47304918cf6de96d6e28f, 1,425 rows); the E4 output
runs/E4stats__poisson__rpb/e4.json and its published copy results/revision_october/final_analyses/e4_rpb_paired_bootstrap.json
(sha256 adee84fac3ab54d37237c4cf07884e34b7d9f3443dd6e14e799b340638f574c3).
"""
from __future__ import annotations

import csv
import glob
import io
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..data import PopulationError

COMPONENT = "A10"
CONTRACT = "pdeobs.bench.analyses.confirm/1 (verbatim port of rev8k/n7stats.py T7 and rev8k/rpbstats.py E4)"
ANALYSES = ("t7_confirm", "e4_rpb_paired")
SOURCES = {
    "rev8k/n7stats.py": "0000e00fd65a93f0277da878ccb4e9223661df8e87f8a42c51d174fba848bd90",
    "rev8k/rpbstats.py": "49e479d56373ed5b0a92904bfad5505c3e8e9d17295039b8118eaa0a98bbd27a",
    "plan8k/make_t78.py": "ca4ad76735d083035204806c2dc4c87a0e7257f21afb584b510b62292065243c",
}
STORED = {
    "label_t7_c1_1425.csv": "b504c102bd10f75e52931b276f6db077eedeaed344e47304918cf6de96d6e28f",
    "e4_rpb_paired_bootstrap.json": "adee84fac3ab54d37237c4cf07884e34b7d9f3443dd6e14e799b340638f574c3",
    "T7 task file of the stored run (queue/tasks/T7stats__<account>.json)": "b7d36c342cb4e33ec6609ddd87fea15595223054a4fdfbd2668943d7dc65ca78",
    "queue/tasks/E4stats__poisson__rpb.json": "84e2a377e28cdf2f15bbd04e0b95990c77bd0e0822fab432826c5aa47f431573",
}

# ---------------------------------------------------------------------------------------------------------------- T7 constants
STATIC_VIEWS = ("U256", "C256", "L256", "U1024", "C1024", "L1024", "G256")      # rev8k/n7stats.py:26
UCL = ("U256", "C256", "L256")                                               # n7stats.py:27
FAIL_AT = 1.0                                                                # n7stats.py:28
T7_BOOT_DEFAULT = 2000                                                       # n7stats.py:178 (code default)
T7_SEED_DEFAULT = 20261015                                                   # n7stats.py:178 (code default; = the task file)
T7_POPULATION = "v2_confirm (600 parents per slice; split confirm)"           # n7stats.py:181
T7_SCHEME = "parents resampled within physical regime; shared by every method, view, mask and seed of a slice"   # n7stats.py:182-183
T7_FAILURE = "rel L2 >= %.1f (no better than the zero prediction) or non-finite" % FAIL_AT                   # n7stats.py:184
T7_EXPECTED_N = 600
T7_PER_REGIME = 200
T7_C4_KS = (64, 128, 256, 512, 1024, 4096)                                   # n7stats.py:300
T7_C1_COMPARISONS = 1425                                                     # label_t7_c1_1425.csv: 475 cells x 3 seeds
T7_C1_BY_SLICE = {"darcy__ell0025": 294, "darcy__ell009": 168, "poisson__ell0025": 669, "poisson__ell009": 294}
# The seeds of the stored run follow the rule boot_seed + k over the sorted slices of its account (n7stats.py:186-194):
# five slices (the four static slices and NS medium) -> 20261015 ... 20261019 (population ledger POP-T7-C1: "seeds
# 20261015-20261019 by slice"). Derived from the rule, not read from a file.
T7_STORED_SEEDS = {"darcy__ell0025": 20261015, "darcy__ell009": 20261016, "ns__ell009": 20261017, "poisson__ell0025": 20261018,
                   "poisson__ell009": 20261019}
T7_C1_COLUMNS = ("slice", "view", "model", "seed", "n_parents", "mean_diff_neural_minus_cov", "ci_lo", "ci_hi", "share_cov_better")
T7_SECTIONS = ("task", "study", "population", "bootstrap", "failure_definition", "slices", "summary", "C1", "C2", "C3", "C4", "C5")
T7_RECORD_SECTIONS = ("problems", "training_cost")          # file-system records of the run, reported (not statistics)

# ---------------------------------------------------------------------------------------------------------------- E4 constants
E4_VIEWS = ("U256", "C256", "U1024", "C1024", "G256")                         # rev8k/rpbstats.py:18
E4_CLS = {"cov_linear": "covariance", "gappy_pod_ridge": "gappy_pod", "linear_interp_nearest_fallback": "interpolation"}   # rpbstats.py:19
E4_BOOT_DEFAULT = 2000                                                       # rpbstats.py:34
E4_SEED_DEFAULT = 20261016                                                   # rpbstats.py:34 (the E4 task file sets neither)
E4_SCHEME = "parents resampled (one regime), shared by every method / view / seed of a population"           # rpbstats.py:35
E4_POPULATIONS = (("id_test", "v2eval7", "", "V4cls__poisson__rpb"), ("ood", "rpbood", "RPBood__", "V4cls__poisson__rpb__ood"))   # rpbstats.py:37
E4_EXPECTED_N = 256
E4_PUBLISHED = "e4_rpb_paired_bootstrap.json"
E4_TASK_ID = "E4stats__poisson__rpb"

LABELS_T7 = {"component": COMPONENT, "analysis": "analysis:t7_confirm", "study": "T7", "catalogue_cohorts": ["oct_v2", "oct_v4"],
             "population": "v2_confirm: the sealed confirmation parents (D06); stored per-record errors only, never a fit or a choice",
             "comparator": {"C1": "method:cov_n1 (reference, the N7 setting)"}, "seeds": "formal training seeds kept separate (never averaged)",
             "preset": "preset:oct_t7 (B and seed from the T7 task file)", "statistic": "d = e_A - e_B per parent (positive: B better)"}
LABELS_E4 = {"component": COMPONENT, "analysis": "analysis:e4_rpb_paired", "study": "E4", "catalogue_cohorts": ["oct_v4"],
             "populations": {"id_test": "RPB in-distribution test (the authors' 256 records)", "ood": "RPB OOD (256 records)"},
             "preset": "preset:rpb_e4 (B 2000; seed from the E4 task file, code default 20261016)",
             "statistic": "d = e_A - e_B per parent (positive: B better)", "pairing": "ID and OOD are separate populations (no cross-file pairing)"}
RULES = {"seeds": "every comparison is per training seed; seeds are never pooled",
         "failures": "a non-finite error stays in the population: describe counts it (missing_or_nonfinite), paired uses the finite "
                     "differences (n) and nan-means; nothing is replaced",
         "population": "bench guard: duplicated ids, duplicated blocks, incomplete blocks and changed population sizes are refused "
                       "(strict / require_complete; the campaign code accepted them silently)",
         "confirm": "the confirmation set is read as stored per-record errors; no model, fit or choice touches it"}


# ---------------------------------------------------------------------------------------------------------------- kernels
def parse_pid(pid: str) -> dict[str, str]:
    """rev8k/n7stats.py:31-37: FAM__key__ell__model__proto__sNNNN; families without a protocol field get one from the family
    (GJ2 / MXR6)."""
    p = pid.split("__")
    fam, key, ell, model, seed = p[0], p[1], p[2], p[3], p[-1]
    proto = "__".join(p[4:-1]) or {"N3GJ2": "GJ2", "N5MXR6": "MXR6"}.get(fam, fam)
    return {"family": fam, "key": key, "ell": ell, "model": model, "proto": proto, "seed": seed,
            "model_id": "__".join([fam, key, ell, model, proto])}


def resamples(ids: Iterable[str], regime: Mapping[str, Any], boot: int, seed: int):
    """Slice(ids, regime, boot, seed) of rev8k/n7stats.py:97-105 through E06 (bench.stats.resamples, preset oct_t7): the
    campaign's regime string of every id (str(regime.get(i)); 'None' when an id has none) and the explicit B and seed."""
    from ..stats import resamples as _resamples
    ids = sorted(str(i) for i in ids)
    return _resamples(ids, {i: str(regime.get(i)) for i in ids}, preset_key="oct_t7", boot=int(boot), seed=int(seed))


def e4_resamples(ids: Iterable[str], boot: int, seed: int):
    """Slice(idset, {i: 'rpb'}, B, seed) of rev8k/rpbstats.py:73 through E06 (bench.stats.resamples, preset rpb_e4): one
    stratum, the identical index matrix."""
    from ..stats import resamples as _resamples
    return _resamples(sorted(str(i) for i in ids), None, preset_key="rpb_e4", boot=int(boot), seed=int(seed))


def describe(v, base=None) -> dict[str, Any]:
    """rev8k/n7stats.py:117-130: statistics of the finite values (n, missing_or_nonfinite, mean, median, p90, p95, max,
    failure_rate = share with rel L2 >= 1) and, with the training-mean predictor's errors ``base``, Skill_mu = 1 - mean / mean
    of base (over base's finite values at the finite positions of v). No finite value: {"n": 0}."""
    v = np.asarray(v, dtype=np.float64)
    fin = np.isfinite(v)
    x = v[fin]
    if not x.size:
        return {"n": 0}
    out = {"n": int(x.size), "missing_or_nonfinite": int((~fin).sum()), "mean": float(x.mean()), "median": float(np.median(x)),
           "p90": float(np.quantile(x, 0.9)), "p95": float(np.quantile(x, 0.95)), "max": float(x.max()),
           "failure_rate": float((x >= FAIL_AT).mean())}
    if base is not None:
        base = np.asarray(base, dtype=np.float64)
        b = base[fin & np.isfinite(base)]
        if b.size:
            out["skill_mu"] = float(1.0 - x.mean() / b.mean())
    return out


def boot_mean(res, v) -> np.ndarray:
    """rev8k/n7stats.py:133-136 (= ParentResamples.boot_mean)."""
    return res.boot_mean(v)


def paired(res, a, b) -> dict[str, Any]:
    """rev8k/n7stats.py:139-149: d = a - b per parent (positive: b better): n, mean_diff, ci95, median_diff, share_b_better
    (= pdeobs.revision.stats.paired_difference, the E06 engine)."""
    from ...revision.stats import paired_difference
    return paired_difference(res, a, b)


def ratio_ci(res, num_vs, den_vs) -> dict[str, Any]:
    """rev8k/n7stats.py:152-160: mean of the num vectors / mean of the den vectors (each the mean over parents), with the
    shared resamples: ratio and gap with their 95 % percentile intervals."""
    num = np.mean([np.nanmean(v) for v in num_vs])
    den = np.mean([np.nanmean(v) for v in den_vs])
    bn = np.mean([boot_mean(res, v) for v in num_vs], axis=0)
    bd = np.mean([boot_mean(res, v) for v in den_vs], axis=0)
    r = bn / bd
    g = bn - bd
    return {"num": float(num), "den": float(den), "ratio": float(num / den), "ratio_ci95": [float(x) for x in np.quantile(r, [0.025, 0.975])],
            "gap": float(num - den), "gap_ci95": [float(x) for x in np.quantile(g, [0.025, 0.975])]}


def _sl(key: Any) -> tuple[str, str]:
    if isinstance(key, (tuple, list)):
        return (str(key[0]), str(key[1]))
    a, b = str(key).split("__", 1)
    return (a, b)


def t7_slice_seeds(slices: Iterable[Any], boot_seed: int) -> dict[tuple[str, str], int]:
    """rev8k/n7stats.py:187-194: slice k of the sorted slice list of the run (every slice with neural or classical results
    in the account) draws its resamples with seed boot_seed + k. The seeds therefore depend on the WHOLE slice list of the
    stored run (T7_STORED_SEEDS)."""
    return {sl: int(boot_seed) + k for k, sl in enumerate(sorted({_sl(s) for s in slices}))}


# ---------------------------------------------------------------------------------------------------------------- T7 inputs
def _dup(what: str) -> PopulationError:
    return PopulationError(what + " (a stored block holds one value per record; strict=False reproduces the campaign's last-value-wins)")


def _read_json(path: str) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def t7_load_neural(root: str | Path, *, strict: bool = True):
    """rev8k/n7stats.py:40-72: ({(key, ell): {model_id: {seed: {label: {id: e}}}}}, {(key, ell): {id: regime}}, training
    receipts per model and seed, problems) from runs/N7ev__<parent>/eval/n7confirm/<label>.score.json (valid blocks; an
    unreadable or invalid block is a problem, not an input) and the parent receipts named by queue/tasks/N7ev__<parent>.json
    (parent_root, else the root). Globs are sorted as in the source."""
    root = str(root)
    out, reg, meta, problems = {}, {}, {}, []
    for d in sorted(glob.glob(root + "/runs/N7ev__*")):
        pid = os.path.basename(d)[6:]
        info = parse_pid(pid)
        sl = (info["key"], info["ell"])
        for f in sorted(glob.glob(d + "/eval/n7confirm/*.score.json")):
            label = os.path.basename(f)[:-len(".score.json")]
            try:
                s = _read_json(f)
            except ValueError:
                problems.append([pid, label, "unreadable"])
                continue
            if not s.get("valid"):
                problems.append([pid, label, s.get("reason")])
                continue
            rec = {}
            for i, e, g in s["per_record"]:
                if strict and str(i) in rec:
                    raise _dup(f"{f}: record {i} occurs twice")
                rec[str(i)] = float(e) if e is not None else float("nan")
                if g is not None:
                    reg.setdefault(sl, {})[str(i)] = g
            out.setdefault(sl, {}).setdefault(info["model_id"], {}).setdefault(info["seed"], {})[label] = rec
            meta.setdefault(info["model_id"], {}).setdefault(info["seed"], {})["block_seconds_" + label] = s.get("seconds")
        tf = root + "/queue/tasks/N7ev__" + pid + ".json"
        try:
            t = _read_json(tf)
            proot = t.get("parent_root") or root
            rc = _read_json(proot + "/runs/" + pid + "/receipt.json")
            m = meta.setdefault(info["model_id"], {}).setdefault(info["seed"], {})
            m.update(gpu_seconds=rc.get("gpu_seconds_attributed"), devices=rc.get("devices"), params=rc.get("parameter_count"),
                     epochs=rc.get("completed_epochs"), steps=rc.get("optimizer_steps"))
        except (OSError, ValueError):
            problems.append([pid, "receipt", "missing"])
    return out, reg, meta, problems


def t7_load_classical(root: str | Path, *, strict: bool = True):
    """rev8k/n7stats.py:75-91: ({(key, ell): {method: {<view>__q0: {id: e}}}}, {(key, ell): {id: regime}}) from
    runs/N7cls__<key>__<ell>/n7_per_record.json (static slices; the NS files carry no sample ids)."""
    root = str(root)
    out, reg = {}, {}
    for f in sorted(glob.glob(root + "/runs/N7cls__*/n7_per_record.json")):
        tid = os.path.basename(os.path.dirname(f))
        _, key, ell = tid.split("__")
        per = _read_json(f)
        for v, d in per.items():
            ids = [str(i) for i in d["ids"]]
            if strict and len(set(ids)) != len(ids):
                raise _dup(f"{f}: view {v} lists a record twice")
            for i, g in zip(ids, d.get("regime") or [None] * len(ids)):
                if g is not None:
                    reg.setdefault((key, ell), {})[i] = g
            for m, vals in d.items():
                if m in ("ids", "regime"):
                    continue
                out.setdefault((key, ell), {}).setdefault(m, {})[v + "__q0"] = {i: float(x) for i, x in zip(ids, vals)}
    return out, reg


def _strip_n7ev(run_id: str) -> str:
    rid = str(run_id)
    for pre in ("N7ev__n7confirm__", "N7ev__"):
        if rid.startswith(pre):
            return rid[len(pre):]
    return rid


def t7_inputs_from_tables(neural=None, classical=None, *, strict: bool = True, regimes: Mapping[str, Any] | None = None):
    """The structures of :func:`t7_load_neural` / :func:`t7_load_classical` from per-record tables (E08, schema
    pdeobs-per-record/1, e.g. read_october_per_record of the n7confirm export): neural rows carry run_id N7ev__<parent run>
    (or the parent run id), view = the stored block label <view>__q<rep>, the error and the regime; classical rows carry
    run_id N7cls__<key>__<ell>, method (cov_n1, gappy_pod_ridge, train_mean, ...), view (<view> or <view>__q0). Returns
    (neural, regime_neural, classical, regime_classical). A duplicated (block, record) is refused (strict). The October
    per-record exports carry no regime column: ``regimes`` ({sample_id: regime}) supplies it, otherwise the resamples are
    unstratified and differ from the campaign's."""
    nn, rn, cl, rc = {}, {}, {}, {}
    for r in (neural.rows if neural is not None else []):
        pid = _strip_n7ev(r["run_id"])
        info = parse_pid(pid)
        sl = (info["key"], info["ell"])
        rec = nn.setdefault(sl, {}).setdefault(info["model_id"], {}).setdefault(info["seed"], {}).setdefault(str(r["view"]), {})
        sid = str(r["sample_id"])
        if strict and sid in rec:
            raise _dup(f"{r['run_id']} / {r['view']}: record {sid} occurs twice")
        rec[sid] = float(r["value"])
        g = r.get("regime") if r.get("regime") is not None else (regimes or {}).get(sid)
        if g is not None:
            rn.setdefault(sl, {})[sid] = g
    for r in (classical.rows if classical is not None else []):
        _, key, ell = str(r["run_id"]).split("__")
        lab = str(r["view"]) if "__q" in str(r["view"]) else str(r["view"]) + "__q0"
        rec = cl.setdefault((key, ell), {}).setdefault(str(r["method"]), {}).setdefault(lab, {})
        sid = str(r["sample_id"])
        if strict and sid in rec:
            raise _dup(f"{r['run_id']} / {r['method']} / {lab}: record {sid} occurs twice")
        rec[sid] = float(r["value"])
        g = r.get("regime") if r.get("regime") is not None else (regimes or {}).get(sid)
        if g is not None:
            rc.setdefault((key, ell), {})[sid] = g
    return nn, rn, cl, rc


def check_blocks(blocks: Mapping[Any, Mapping[str, float]], population: Iterable[str], *, what: str, expected_n: int | None = None,
                 regimes: Mapping[str, Any] | None = None, per_regime: int | None = None, require_complete: bool = True) -> dict[str, Any]:
    """Bench population guard (no campaign counterpart; it never changes a number). Refuses (PopulationError) a population
    whose size differs from ``expected_n`` or whose regime counts differ from ``per_regime`` (a changed denominator), and a
    block that misses records of the population or holds records outside it (``require_complete``)."""
    pop = sorted({str(i) for i in population})
    ps = set(pop)
    rep: dict[str, Any] = {"what": what, "n": len(pop), "blocks": len(blocks), "incomplete": [], "outside": []}
    problems = []
    if expected_n is not None and len(pop) != int(expected_n):
        problems.append(f"{what}: {len(pop)} parents, declared {int(expected_n)} (a changed denominator)")
    if per_regime is not None and regimes is not None:
        counts: dict[str, int] = {}
        for i in pop:
            g = str(regimes.get(i))
            counts[g] = counts.get(g, 0) + 1
        rep["regimes"] = counts
        if set(counts) == {"None"}:
            # no regime recorded for any record: the campaign then draws ONE stratum (Slice groups 'None'); reported, not refused
            rep["unstratified"] = True
        else:
            bad = {g: c for g, c in counts.items() if c != int(per_regime)}
            if bad:
                problems.append(f"{what}: regime counts {bad}, declared {int(per_regime)} per regime")
    for key, rec in blocks.items():
        ks = {str(i) for i in rec}
        miss, extra = len(ps - ks), len(ks - ps)
        if miss:
            rep["incomplete"].append([str(key), miss])
        if extra:
            rep["outside"].append([str(key), extra])
    if rep["outside"]:
        problems.append(f"{what}: {len(rep['outside'])} block(s) hold records outside the population (first: {rep['outside'][0]})")
    if require_complete and rep["incomplete"]:
        problems.append(f"{what}: {len(rep['incomplete'])} block(s) miss records of the population (first: {rep['incomplete'][0]}); the paired "
                        "means would run over a smaller denominator (require_complete=False keeps the campaign's NaN handling)")
    rep["status"] = "refused" if problems else "pass"
    if problems:
        raise PopulationError("; ".join(problems))
    return rep


def t7_population_checks(neural, regime_neural, classical, regime_classical, *, expected_n: int | None = T7_EXPECTED_N,
                         per_regime: int | None = T7_PER_REGIME, require_complete: bool = True) -> dict[str, Any]:
    """check_blocks per slice over every neural (model, seed, label) and classical (method, label) block; the population of
    a slice is the campaign's (the ids with a regime and every id of a neural block, n7stats.py:188-193)."""
    out = {}
    for sl in sorted(set(neural) | set(classical)):
        reg = dict(regime_neural.get(sl, {}), **regime_classical.get(sl, {}))
        ids = set(reg)
        blocks = {}
        for mid, seeds in neural.get(sl, {}).items():
            for sd, labs in seeds.items():
                for lab, rec in labs.items():
                    ids |= set(rec)
                    blocks[(mid, sd, lab)] = rec
        for m, by in classical.get(sl, {}).items():
            for lab, rec in by.items():
                blocks[(m, lab)] = rec
        out["%s__%s" % sl] = check_blocks(blocks, ids, what="T7 slice %s__%s" % sl, expected_n=expected_n, regimes=reg,
                                          per_regime=per_regime, require_complete=require_complete)
    return out


# ---------------------------------------------------------------------------------------------------------------- T7 statistics
def t7_statistics(neural, regime_neural, classical, regime_classical, *, boot: int, boot_seed: int, task_id: str | None = None,
                  problems: Sequence[Any] | None = None, training_cost: Mapping[str, Any] | None = None,
                  slice_seeds: Mapping[Any, int] | None = None, exclude_models: Iterable[str] = ()) -> dict[str, Any]:
    """The t7.json content of rev8k/n7stats.py:181-348 (without "seconds"), verbatim. ``slice_seeds`` overrides the
    campaign's seed rule (boot_seed + k over the sorted slices) when only part of a run's slices is replayed;
    ``exclude_models`` leaves model ids out of every summary and comparison (a declared filter, e.g. models added after the
    stored run); the slice populations and seeds are always those of the unfiltered inputs."""
    NNall, regN, CL, regC = neural, regime_neural, classical, regime_classical
    skip = set(exclude_models or ())
    NN = {sl: {m: s for m, s in by.items() if m not in skip} for sl, by in NNall.items()}
    B, bseed = int(boot), int(boot_seed)
    out = {"task": task_id, "study": "t7", "population": T7_POPULATION,
           "bootstrap": {"B": B, "seed": bseed, "scheme": T7_SCHEME},
           "failure_definition": T7_FAILURE,
           "slices": {}, "C1": {}, "C2": {}, "C3": {}, "C4": {}, "C5": {}, "problems": list(problems or []), "training_cost": dict(training_cost or {})}
    all_slices = sorted(set(NNall) | set(CL))
    seeds = t7_slice_seeds(all_slices, bseed) if slice_seeds is None else {_sl(k): int(v) for k, v in slice_seeds.items()}
    unseeded = [sl for sl in all_slices if sl not in seeds]
    if unseeded:
        raise ValueError("slice_seeds has no seed for %s" % ["%s__%s" % sl for sl in unseeded])
    slices = {}
    for sl in all_slices:
        reg = dict(regN.get(sl, {}), **regC.get(sl, {}))
        ids = set(reg)
        for m in NNall.get(sl, {}).values():
            for s in m.values():
                for rec in s.values():
                    ids |= set(rec)
        S = resamples(ids, reg, B, seeds[sl])
        slices[sl] = S
        out["slices"]["%s__%s" % sl] = {"parents": len(S.ids), "regimes": dict(S.regimes)}
    # ---------------------------------------------------------------- per-method summaries (n7stats.py:197-209)
    summ = {}
    for sl, S in slices.items():
        k = "%s__%s" % sl
        base = {lab: S.vector(r) for lab, r in CL.get(sl, {}).get("train_mean", {}).items()}
        for m, by in CL.get(sl, {}).items():
            for lab, rec in by.items():
                summ.setdefault(k, {}).setdefault(lab, {})[m] = describe(S.vector(rec), base.get(lab))
        for mid, seeds_ in NN.get(sl, {}).items():
            for sd, labs in seeds_.items():
                for lab, rec in labs.items():
                    summ.setdefault(k, {}).setdefault(lab, {}).setdefault(mid, {})[sd] = describe(S.vector(rec), base.get(lab))
    out["summary"] = summ
    # ---------------------------------------------------------------- C1: static covariance vs every named neural model (210-231)
    for sl, S in slices.items():
        cov = CL.get(sl, {}).get("cov_n1")
        if not cov:
            continue
        k = "%s__%s" % sl
        res, tot, fav, contra = {}, 0, 0, []
        for lab, crec in cov.items():
            c = S.vector(crec)
            for mid, seeds_ in NN.get(sl, {}).items():
                for sd, labs in seeds_.items():
                    if lab not in labs:
                        continue
                    p = paired(S, S.vector(labs[lab]), c)
                    res.setdefault(lab, {}).setdefault(mid, {})[sd] = p
                    if p.get("n"):
                        tot += 1
                        if p["ci95"][0] > 0:
                            fav += 1
                        else:
                            contra.append([lab, mid, sd, p["mean_diff"], p["ci95"]])
        out["C1"][k] = {"comparisons": tot, "covariance_better_ci_excludes_0": fav, "not_excluding": contra, "paired": res}
    # ---------------------------------------------------------------- C2: D3 / C3 transfer and MXR3 mixtures, per seed (232-258)
    for sl, S in slices.items():
        k = "%s__%s" % sl
        fams = {}
        for mid, seeds_ in NN.get(sl, {}).items():
            p = parse_pid(mid + "__s0")
            fams.setdefault((p["family"], p["model"]), {})[p["proto"]] = seeds_
        for (fam, model), protos in sorted(fams.items()):
            if not all(x in protos for x in UCL):
                continue
            for sd in sorted(set.intersection(*[set(protos[x]) for x in UCL])):
                try:
                    diag = [S.vector(protos[x][sd][x + "__q0"]) for x in UCL]
                    off = [S.vector(protos[x][sd][y + "__q0"]) for x in UCL for y in UCL if y != x]
                except KeyError:
                    continue
                r = {"D3_C3": ratio_ci(S, off, diag)}
                if "MXR3_K256" in protos and sd in protos["MXR3_K256"]:
                    mx = [S.vector(protos["MXR3_K256"][sd][y + "__q0"]) for y in UCL if y + "__q0" in protos["MXR3_K256"][sd]]
                    if len(mx) == 3:
                        r["MX3_vs_D3"] = ratio_ci(S, mx, diag)
                        r["MX3_vs_C3"] = ratio_ci(S, mx, off)
                for x in UCL:                                      # each specialist: matched vs every other view
                    for y in UCL:
                        if y != x:
                            r["%s->%s" % (x, y)] = paired(S, S.vector(protos[x][sd][y + "__q0"]), S.vector(protos[x][sd][x + "__q0"]))
                out["C2"].setdefault(k, {}).setdefault("%s__%s" % (fam, model), {})[sd] = r
    # ---------------------------------------------------------------- C3: grid jitter, Poisson rough (259-295)
    S = slices.get(("poisson", "ell0025"))
    if S is not None:
        m = NN.get(("poisson", "ell0025"), {})
        for mid, seeds_ in sorted(m.items()):
            p = parse_pid(mid + "__s0")
            if p["proto"] not in ("G256", "GJ2", "U256", "MXR3_K256"):
                continue
            for sd, labs in sorted(seeds_.items()):
                if "G256__q0" not in labs or not any(lb.startswith("GJ1_") for lb in labs):
                    continue
                g = S.vector(labs["G256__q0"])
                r = {"G256": describe(g)}
                for j in (1, 2, 3):
                    reps = [S.vector(labs[lb]) for lb in sorted(labs) if lb.startswith("GJ%d_K256" % j)]
                    if reps:
                        jv = np.nanmean(np.stack(reps), axis=0)
                        r["jitter%d" % j] = dict(describe(jv), vs_G256=paired(S, jv, g))
                shifts = [S.vector(labs[lb]) for lb in sorted(labs) if lb.startswith("GT")]
                if shifts:
                    sv = np.nanmean(np.stack(shifts), axis=0)
                    r["coherent_shift"] = dict(describe(sv), vs_G256=paired(S, sv, g))
                out["C3"].setdefault(mid, {})[sd] = r
        for model in ("fno", "voronoi_cnn"):                     # GJ2 mitigation: GJ2-trained vs G256-trained, same parents
            a = m.get("N3GJ2__poisson__ell0025__%s__GJ2" % model, {})
            b = m.get("V4D__poisson__ell0025__%s__G256" % model, {})
            for sd in sorted(set(a) & set(b)):
                r = {}
                for j in (1, 2, 3):
                    la = sorted(lb for lb in a[sd] if lb.startswith("GJ%d_K256" % j))
                    if la and all(lb in b[sd] for lb in la):
                        r["jitter%d" % j] = paired(S, np.nanmean(np.stack([S.vector(b[sd][lb]) for lb in la]), axis=0),
                                                   np.nanmean(np.stack([S.vector(a[sd][lb]) for lb in la]), axis=0))
                r["G256"] = paired(S, S.vector(b[sd]["G256__q0"]), S.vector(a[sd]["G256__q0"])) if "G256__q0" in a[sd] else None
                out["C3"].setdefault("GJ2_vs_G256__%s" % model, {})[sd] = r
    else:
        out["C3"] = "not in this account"
    # ---------------------------------------------------------------- C4: NS medium density, nested uniform K (296-323)
    S = slices.get(("ns", "ell009"))
    if S is not None:
        m = NN.get(("ns", "ell009"), {})
        Ks = T7_C4_KS
        curves = {}
        for mid, seeds_ in sorted(m.items()):
            for sd, labs in sorted(seeds_.items()):
                c = {}
                for K in Ks:
                    reps = [S.vector(labs[lb]) for lb in ("U%d__q0" % K, "U%d__q1" % K, "U%d__q2" % K) if lb in labs]
                    if reps:
                        c[K] = np.nanmean(np.stack(reps), axis=0)
                if c:
                    curves.setdefault(mid, {})[sd] = c
                    r = {"K%d" % K: describe(v) for K, v in c.items()}
                    for K1, K2 in zip(Ks, Ks[1:]):
                        if K1 in c and K2 in c:
                            r["K%d_minus_K%d" % (K2, K1)] = paired(S, c[K2], c[K1])
                    out["C4"].setdefault(mid, {})[sd] = r
        a = curves.get("N5MXR6__ns__ell009__fno__MXR6", {})
        for ref in ("P4__ns__ell009__fno__U256", "P4__ns__ell009__fno__MXR3_K256", "P4__ns__ell009__fno__U1024"):
            b = curves.get(ref, {})
            for sd in sorted(set(a) & set(b)):
                out["C4"].setdefault("MXR6_vs_" + ref.split("__")[-1], {})[sd] = {
                    "K%d" % K: paired(S, b[sd][K], a[sd][K]) for K in Ks if K in a[sd] and K in b[sd]}
    else:
        out["C4"] = "not in this account"
    # ---------------------------------------------------------------- C5: NS rough information control, V4-E (324-348)
    S = slices.get(("ns", "ell0025"))
    if S is not None:
        m = NN.get(("ns", "ell0025"), {})
        for model in ("fno", "voronoi_cnn"):
            cells = {c: m.get("V4E__ns__ell0025__%s__%s" % (model, c), {}) for c in
                     ("partial_nuhidden", "partial_nuprovided", "full_nuhidden", "full_nuprovided")}
            for sd in sorted(set.intersection(*[set(v) for v in cells.values()]) if all(cells.values()) else []):
                part = {c: np.nanmean(np.stack([S.vector(cells[c][sd][v + "__q0"]) for v in UCL if v + "__q0" in cells[c][sd]]), axis=0)
                        for c in ("partial_nuhidden", "partial_nuprovided")}
                full = {c: S.vector(cells[c][sd]["U16384__q0"]) for c in ("full_nuhidden", "full_nuprovided") if "U16384__q0" in cells[c][sd]}
                r = {c: describe(v) for c, v in dict(part, **full).items()}
                if "full_nuhidden" in full:
                    r["partial_minus_full__nuhidden"] = paired(S, part["partial_nuhidden"], full["full_nuhidden"])
                if "full_nuprovided" in full:
                    r["partial_minus_full__nuprovided"] = paired(S, part["partial_nuprovided"], full["full_nuprovided"])
                    r["full__hidden_minus_provided"] = paired(S, full.get("full_nuhidden", np.full(len(S.ids), np.nan)), full["full_nuprovided"])
                r["partial__hidden_minus_provided"] = paired(S, part["partial_nuhidden"], part["partial_nuprovided"])
                for v in ("U1024", "C1024", "L1024"):                 # dense views: does the viscosity help there?
                    if all(v + "__q0" in cells[c][sd] for c in ("partial_nuhidden", "partial_nuprovided")):
                        r["%s__hidden_minus_provided" % v] = paired(S, S.vector(cells["partial_nuhidden"][sd][v + "__q0"]),
                                                                     S.vector(cells["partial_nuprovided"][sd][v + "__q0"]))
                out["C5"].setdefault(model, {})[sd] = r
    else:
        out["C5"] = "not in this account"
    return out


def t7_task(task: Any) -> dict[str, Any]:
    """The T7 task (a task-file path or dict): id, boot, boot_seed with the code defaults of n7stats.py:178."""
    t = _read_json(str(task)) if isinstance(task, (str, Path)) else dict(task)
    return {"id": t.get("id"), "boot": int(t.get("boot", T7_BOOT_DEFAULT)), "boot_seed": int(t.get("boot_seed", T7_SEED_DEFAULT)), "file": t}


def t7_from_root(root: str | Path, task: Any, *, strict: bool = True, slice_seeds: Mapping[Any, int] | None = None,
                 exclude_models: Iterable[str] = ()) -> dict[str, Any]:
    """rev8k/n7stats.py main (163-356) on an October root, read only: the t7.json content without "seconds"."""
    t = t7_task(task)
    NN, regN, META, problems = t7_load_neural(root, strict=strict)
    CL, regC = t7_load_classical(root, strict=strict)
    return t7_statistics(NN, regN, CL, regC, boot=t["boot"], boot_seed=t["boot_seed"], task_id=t["id"], problems=problems,
                         training_cost=META, slice_seeds=slice_seeds, exclude_models=exclude_models)


def stored_models(t7: Mapping[str, Any]) -> set[str]:
    """Model ids present in a stored t7.json (summary entries of every slice and label)."""
    out = set()
    for by_lab in (t7.get("summary") or {}).values():
        for by_m in by_lab.values():
            for m, v in by_m.items():
                if isinstance(v, Mapping) and v and all(str(s).startswith("s") and isinstance(x, Mapping) for s, x in v.items()):
                    out.add(m)
    return out


# ---------------------------------------------------------------------------------------------------------------- T7 C1 table
def t7_c1_rows(t7: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The C1 comparisons as rows of the audit table label_t7_c1_1425.csv (columns T7_C1_COLUMNS; n_parents = the paired n,
    mean_diff_neural_minus_cov = mean_diff, ci_lo / ci_hi = ci95, share_cov_better = share_b_better), comparisons with n > 0
    only (n7stats.py:225-226), sorted by (slice, view, model, seed)."""
    rows = []
    for sl, c in sorted((t7.get("C1") or {}).items()):
        if not isinstance(c, Mapping):
            continue
        for lab, by_model in sorted((c.get("paired") or {}).items()):
            for mid, by_seed in sorted(by_model.items()):
                for sd, p in sorted(by_seed.items()):
                    if not p.get("n"):
                        continue
                    rows.append({"slice": sl, "view": lab, "model": mid, "seed": sd, "n_parents": int(p["n"]),
                                 "mean_diff_neural_minus_cov": float(p["mean_diff"]), "ci_lo": float(p["ci95"][0]), "ci_hi": float(p["ci95"][1]),
                                 "share_cov_better": float(p["share_b_better"])})
    return rows


def write_t7_c1_csv(rows: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    """Write the C1 rows in the audit layout (floats as repr); refuses to overwrite."""
    p = Path(path)
    if p.exists():
        raise FileExistsError(f"refusing to overwrite {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(T7_C1_COLUMNS)
    for r in rows:
        w.writerow([repr(r[c]) if isinstance(r[c], float) else r[c] for c in T7_C1_COLUMNS])
    p.write_text(buf.getvalue(), encoding="utf-8")
    return p


def read_t7_c1_csv(path: str | Path) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    """The audit table (label_t7_c1_1425.csv layout) keyed by (slice, view, model, seed); refuses another header and a
    repeated key."""
    out: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    with open(path, encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        header = tuple(next(rd))
        if header != T7_C1_COLUMNS:
            raise ValueError(f"{path}: header {header}, expected {T7_C1_COLUMNS}")
        for k, row in enumerate(rd):
            if not row:
                continue
            r = dict(zip(header, row))
            key = (r["slice"], r["view"], r["model"], r["seed"])
            if key in out:
                raise _dup(f"{path}: row {k + 2} repeats the comparison {key}")
            out[key] = {"n_parents": int(r["n_parents"]), "mean_diff_neural_minus_cov": float(r["mean_diff_neural_minus_cov"]),
                        "ci_lo": float(r["ci_lo"]), "ci_hi": float(r["ci_hi"]), "share_cov_better": float(r["share_cov_better"]), "row": k + 2}
    return out


def _rel(a: float, b: float) -> float:
    """PHASE2_RECEIPTS 0.4: |a - b| / max(|b|, 1e-12); equal non-finite values count as 0."""
    if a == b or (math.isnan(a) and math.isnan(b)):
        return 0.0
    return abs(a - b) / max(abs(b), 1e-12)


def compare_t7_c1(rows: Sequence[Mapping[str, Any]], stored: Mapping[tuple[str, str, str, str], Mapping[str, Any]], *,
                  gate: float = 1e-12) -> dict[str, Any]:
    """Recomputed C1 rows vs the stored table (receipt R04, class T1 exact): every stored key present (missing = fail), extra
    keys listed (reported, not gated: a declared filter must have removed them), n_parents identical, every float column
    within ``gate`` (relative, floor 1e-12; expected 0.0)."""
    got = {(r["slice"], r["view"], r["model"], r["seed"]): r for r in rows}
    missing = sorted(k for k in stored if k not in got)
    extra = sorted(k for k in got if k not in stored)
    cols = ("mean_diff_neural_minus_cov", "ci_lo", "ci_hi", "share_cov_better")
    worst = {c: 0.0 for c in cols}
    exact, n_diff, over = 0, 0, []
    for k, s in stored.items():
        g = got.get(k)
        if g is None:
            continue
        if int(g["n_parents"]) != int(s["n_parents"]):
            n_diff += 1
        same = True
        for c in cols:
            d = _rel(float(g[c]), float(s[c]))
            worst[c] = max(worst[c], d)
            if d != 0.0:
                same = False
            if d > gate:
                over.append({"key": list(k), "column": c, "got": float(g[c]), "stored": float(s[c]), "rel": d})
        exact += int(same and int(g["n_parents"]) == int(s["n_parents"]))
    by_slice: dict[str, int] = {}
    for k in stored:
        by_slice[k[0]] = by_slice.get(k[0], 0) + 1
    status = "pass" if not missing and not n_diff and not over else "fail"
    return {"stored": len(stored), "recomputed": len(got), "compared": len(stored) - len(missing), "exact": exact, "missing": len(missing),
            "missing_keys": [list(k) for k in missing[:20]], "extra": len(extra), "extra_keys": [list(k) for k in extra[:20]],
            "n_parents_different": n_diff, "max_rel": worst, "over_gate": over[:20], "gate": gate, "stored_by_slice": by_slice,
            "status": status}


# ---------------------------------------------------------------------------------------------------------------- E4
def e4_task(task: Any = None) -> dict[str, Any]:
    """The E4 task (path or dict; None = the stored task, which sets neither): id, B and seed with the code defaults of
    rpbstats.py:34."""
    t = {} if task is None else (_read_json(str(task)) if isinstance(task, (str, Path)) else dict(task))
    return {"id": t.get("id", E4_TASK_ID), "boot": int(t.get("boot", E4_BOOT_DEFAULT)), "boot_seed": int(t.get("boot_seed", E4_SEED_DEFAULT)), "file": t}


def e4_load(root: str | Path, population: str, *, strict: bool = True) -> tuple[dict, dict, list]:
    """rev8k/rpbstats.py:38-70 for one population ('id_test' | 'ood'): (neural {(label, protocol): {seed: {view: {id: e}}}},
    classical {covariance | gappy_pod | interpolation: {view: {id: e}}}, problems). Neural: the valid score files of
    runs/{prefix}RPB*__poisson__rpb__*/eval/{suite}/ (label = model for RPB, model+norm for RPBn; view = the label before the
    first '__'); classical: runs/{ctask}/v4_classical.json (test_ids, per_record[view][method]['raw']). Globs are sorted here
    (the source iterates the file system order); with ``strict`` a second block for one (model, protocol, seed, view) and a
    record twice in one block are refused, so the order cannot matter."""
    spec = {p[0]: p for p in E4_POPULATIONS}
    if population not in spec:
        raise KeyError(f"unknown E4 population {population!r}; populations: {sorted(spec)}")
    _, suite, prefix, ctask = spec[population]
    R = str(root)
    neural: dict = {}
    problems: list = []
    for d in sorted(glob.glob(R + f"/runs/{prefix}RPB*__poisson__rpb__*")):
        rid = os.path.basename(d)
        core = rid[len(prefix):]
        if prefix == "" and core.startswith("RPBood"):
            continue
        p = core.split("__")
        fam, model, proto, sd = p[0], p[3], p[4], p[5]
        label = model if fam == "RPB" else model + "+norm"
        for f in sorted(glob.glob(d + f"/eval/{suite}/*.score.json")):
            s = _read_json(f)
            if not s.get("valid"):
                continue
            v = os.path.basename(f).split("__")[0]
            per = s["per_record"]
            blk = {str(i): float(e) for i, e, *_ in per}
            if strict:
                if len(blk) != len(per):
                    raise _dup(f"{f}: a record occurs twice")
                if v in neural.get((label, proto), {}).get(sd, {}):
                    raise _dup(f"{f}: a second block for ({label}, {proto}, {sd}, {v})")
            neural.setdefault((label, proto), {}).setdefault(sd, {})[v] = blk
    cls: dict = {}
    try:
        c = _read_json(R + f"/runs/{ctask}/v4_classical.json")
        cls = e4_classical(c)
    except (OSError, KeyError, ValueError) as exc:
        problems.append([population, "classical", repr(exc)[:200]])
    return neural, cls, problems


def e4_classical(v4_classical: Mapping[str, Any]) -> dict[str, dict[str, dict[str, float]]]:
    """rpbstats.py:55-60: the classical per-record raw errors of a stored v4_classical.json (7 decimals as stored; None = NaN)."""
    c = v4_classical
    cls: dict = {}
    ids = [str(i) for i in c["test_ids"]]
    for v, byk in c["per_record"].items():
        for k, lab in E4_CLS.items():
            if k in byk:
                cls.setdefault(lab, {})[v] = {i: (float(e) if e is not None else float("nan")) for i, e in zip(ids, byk[k]["raw"])}
    return cls


def e4_inputs_from_table(table, population: str, *, strict: bool = True) -> dict:
    """The neural structure of :func:`e4_load` from a per-record table (E08; e.g. read_october_per_record of the v2eval7 /
    rpbood exports): rows whose run_id is RPB* / RPBn* (population id_test) or RPBood__RPB* (ood), view = the stored block
    label (the view is the part before the first '__')."""
    spec = {p[0]: p for p in E4_POPULATIONS}
    prefix = spec[population][2]
    neural: dict = {}
    for r in table.rows:
        rid = str(r["run_id"])
        if prefix and not rid.startswith(prefix):
            continue
        core = rid[len(prefix):]
        if not core.startswith("RPB") or "__poisson__rpb__" not in core or (prefix == "" and core.startswith("RPBood")):
            continue
        p = core.split("__")
        fam, model, proto, sd = p[0], p[3], p[4], p[5]
        label = model if fam == "RPB" else model + "+norm"
        v = str(r["view"]).split("__")[0]
        blk = neural.setdefault((label, proto), {}).setdefault(sd, {}).setdefault(v, {})
        sid = str(r["sample_id"])
        if strict and sid in blk:
            raise _dup(f"{rid} / {r['view']}: record {sid} occurs twice")
        blk[sid] = float(r["value"])
    return neural


def e4_population(neural: Mapping, cls: Mapping, *, boot: int = E4_BOOT_DEFAULT, seed: int = E4_SEED_DEFAULT) -> Any:
    """rev8k/rpbstats.py:63-101 for one population: parents, summary, mixture_vs_specialist, neural_vs_classical,
    fno_vs_voronoi_norm ('no records' when the population is empty)."""
    idset = set()
    for m in neural.values():
        for sd in m.values():
            for rec in sd.values():
                idset |= set(rec)
    for m in cls.values():
        for rec in m.values():
            idset |= set(rec)
    if not idset:
        return "no records"
    S = e4_resamples(idset, boot, seed)
    res = {"parents": len(S.ids), "summary": {}, "mixture_vs_specialist": {}, "neural_vs_classical": {}, "fno_vs_voronoi_norm": {}}
    for (lab, proto), sds in sorted(neural.items()):
        for sd, vv in sorted(sds.items()):
            for v, rec in vv.items():
                res["summary"].setdefault(f"{lab}__{proto}", {}).setdefault(sd, {})[v] = describe(S.vector(rec))
    for lab, vv in cls.items():
        for v, rec in vv.items():
            res["summary"].setdefault(lab, {})[v] = describe(S.vector(rec))
    for lab in sorted({k[0] for k in neural}):
        mx = neural.get((lab, "MXR2_K256"), {})
        for dest in ("U256", "C256"):
            sp = neural.get((lab, dest), {})
            for sd in sorted(set(mx) & set(sp)):
                if dest in mx[sd] and dest in sp[sd]:
                    res["mixture_vs_specialist"].setdefault(f"{lab}__on_{dest}", {})[sd] = paired(S, S.vector(sp[sd][dest]), S.vector(mx[sd][dest]))
    for (lab, proto), sds in sorted(neural.items()):
        for sd, vv in sorted(sds.items()):
            for v, rec in vv.items():
                for cl, cv in cls.items():
                    if v in cv:
                        res["neural_vs_classical"].setdefault(f"{lab}__{proto}__vs__{cl}", {}).setdefault(sd, {})[v] = paired(S, S.vector(rec), S.vector(cv[v]))
    for proto in ("U256", "C256", "MXR2_K256"):
        a, b = neural.get(("fno", proto), {}), neural.get(("voronoi_cnn+norm", proto), {})
        for sd in sorted(set(a) & set(b)):
            for v in E4_VIEWS:
                if v in a[sd] and v in b[sd]:
                    res["fno_vs_voronoi_norm"].setdefault(proto, {}).setdefault(sd, {})[v] = paired(S, S.vector(a[sd][v]), S.vector(b[sd][v]))
    return res


def e4_population_checks(neural: Mapping, cls: Mapping, *, what: str, expected_n: int | None = E4_EXPECTED_N,
                         require_complete: bool = True) -> dict[str, Any]:
    ids, blocks = set(), {}
    for (lab, proto), sds in neural.items():
        for sd, vv in sds.items():
            for v, rec in vv.items():
                ids |= set(rec)
                blocks[(lab, proto, sd, v)] = rec
    for lab, vv in cls.items():
        for v, rec in vv.items():
            ids |= set(rec)
            blocks[(lab, v)] = rec
    if not ids:
        return {"what": what, "n": 0, "status": "no records"}
    return check_blocks(blocks, ids, what=what, expected_n=expected_n, require_complete=require_complete)


def e4_statistics(inputs: Mapping[str, tuple[Mapping, Mapping]], *, boot: int = E4_BOOT_DEFAULT, seed: int = E4_SEED_DEFAULT,
                  task_id: str | None = E4_TASK_ID, problems: Sequence[Any] = ()) -> dict[str, Any]:
    """The e4.json content of rev8k/rpbstats.py:35-101 (without "seconds"): inputs[population] = (neural, classical) for
    id_test and ood; both populations draw with the same seed (rpbstats.py:73)."""
    out: dict[str, Any] = {"task": task_id, "study": "e4", "bootstrap": {"B": int(boot), "seed": int(seed), "scheme": E4_SCHEME}, "populations": {}}
    if problems:
        out["problems"] = [list(p) for p in problems]
    for pop, _suite, _prefix, _ctask in E4_POPULATIONS:
        if pop not in inputs:
            continue
        neural, cls = inputs[pop]
        out["populations"][pop] = e4_population(neural, cls, boot=boot, seed=seed)
    return out


def e4_from_root(root: str | Path, task: Any = None, *, strict: bool = True) -> dict[str, Any]:
    """rev8k/rpbstats.py main (22-108) on an October root, read only: the e4.json content without "seconds"."""
    t = e4_task(task)
    inputs, problems = {}, []
    for pop, *_ in E4_POPULATIONS:
        neural, cls, prob = e4_load(root, pop, strict=strict)
        inputs[pop] = (neural, cls)
        problems += prob
    return e4_statistics(inputs, boot=t["boot"], seed=t["boot_seed"], task_id=t["id"], problems=problems)


def e4_final(e4: Mapping[str, Any]) -> dict[str, Any]:
    """The numeric content of final_analyses/e4_rpb_paired_bootstrap.json: e4.json's bootstrap and populations (the
    published file adds analysis / question / notes and leaves out task, study, problems and seconds)."""
    return {"bootstrap": e4.get("bootstrap"), "populations": e4.get("populations")}


def published_e4(path: str | Path | None = None, *, repo_root: str | Path | None = None) -> dict[str, Any]:
    from .e125 import _repo_root
    p = Path(path) if path else Path(repo_root or _repo_root()) / "results" / "revision_october" / "final_analyses" / E4_PUBLISHED
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------------------------- comparison
GATE = 1e-12


def compare_sections(got: Mapping[str, Any], want: Mapping[str, Any], *, gated: Sequence[str], gate: float = GATE,
                     skip: Sequence[str] = ("seconds",)) -> dict[str, Any]:
    """Leaf-by-leaf comparison (pdeobs.bench.analyses.e125.compare_tree) per top-level section of the stored ``want``; the
    ``gated`` sections must be complete with every number within ``gate`` (relative); the others are reported."""
    from .e125 import compare_tree
    sections, ok = {}, True
    for k in want:
        if k in skip:
            continue
        c = compare_tree(_json_safe(got.get(k)), want[k])
        c.pop("sections", None)
        c["gated"] = k in gated
        if k in gated and (c["n_missing"] or c["n_mismatched"] or c["n_not_recomputed"] or c["max_rel"] > gate):
            ok = False
        sections[k] = c
    return {"status": "pass" if ok else "fail", "gate": gate, "sections": sections}


def _json_safe(x: Any) -> Any:
    """JSON-safe copy: numpy scalars to Python numbers, tuples to lists, non-finite floats to None (report writing only)."""
    if isinstance(x, Mapping):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, np.generic):
        return _json_safe(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _count_nonfinite(x: Any) -> int:
    if isinstance(x, Mapping):
        return sum(_count_nonfinite(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(_count_nonfinite(v) for v in x)
    if isinstance(x, (float, np.floating)):
        return int(not math.isfinite(float(x)))
    return 0


def _table(spec: Any):
    """A PerRecordTable from a path (bench.per_record) or a list of paths (concatenated)."""
    from .. import per_record
    from ..records import PerRecordTable
    if spec is None or isinstance(spec, PerRecordTable):
        return spec
    paths = [spec] if isinstance(spec, (str, Path)) else list(spec)
    out = PerRecordTable(source={"paths": [str(p) for p in paths]})
    for p in paths:
        out.rows.extend(per_record(p).rows)
    return out


# ---------------------------------------------------------------------------------------------------------------- entries
def run_t7(config: Mapping[str, Any]) -> dict[str, Any]:
    """T7 entry. config:
      task            the T7 task file (path or dict; B and seed with the code defaults) - required (preset oct_t7: B and
                      seed come from the task file), or "boot" + "boot_seed" (+ "task_id")
      root            an October root (runs/N7ev__*, runs/N7cls__*, queue/tasks/N7ev__*), read only; or
      tables          {"neural": per-record file(s), "classical": per-record file(s)} (E08 tables; bench.per_record) with
                      "regimes" ({sample_id: regime} or a JSON file) when the tables carry no regime
      slice_seeds     {"<key>__<ell>": seed} overriding the campaign's seed rule (default: the rule over the input slices)
      exclude_models  model ids to leave out, or "not_in_stored" (every model id absent from stored_t7)
      strict, require_complete, expected_n (600), per_regime (200; None = unchecked)
      stored_t7       a stored t7.json to compare with (sections task ... C5 gated, problems / training_cost reported)
      stored_c1_csv   the audit table label_t7_c1_1425.csv to compare the C1 rows with (T1 exact, gate 1e-12)"""
    if config.get("task") is not None:
        t = t7_task(config["task"])
    elif config.get("boot") is not None and config.get("boot_seed") is not None:
        t = {"id": config.get("task_id"), "boot": int(config["boot"]), "boot_seed": int(config["boot_seed"]), "file": None}
    else:
        raise ValueError("t7_confirm needs the T7 task file ('task') or 'boot' and 'boot_seed' (preset oct_t7 has no default)")
    strict = bool(config.get("strict", True))
    if config.get("root"):
        NN, regN, META, problems = t7_load_neural(config["root"], strict=strict)
        CL, regC = t7_load_classical(config["root"], strict=strict)
        source = {"root": str(config["root"])}
    elif config.get("tables"):
        tb = config["tables"]
        reg = config.get("regimes")
        reg = _read_json(str(reg)) if isinstance(reg, (str, Path)) else reg
        NN, regN, CL, regC = t7_inputs_from_tables(_table(tb.get("neural")), _table(tb.get("classical")), strict=strict, regimes=reg)
        META, problems = {}, []
        source = {"tables": {k: (str(v) if isinstance(v, (str, Path)) else v) for k, v in tb.items()}}
    else:
        raise ValueError("t7_confirm needs 'root' (an October root) or 'tables'")
    stored = _read_json(str(config["stored_t7"])) if config.get("stored_t7") else None
    excl = config.get("exclude_models") or ()
    if excl == "not_in_stored":
        if stored is None:
            raise ValueError("exclude_models 'not_in_stored' needs stored_t7")
        keep = stored_models(stored)
        excl = sorted({m for by in NN.values() for m in by} - keep)
    checks = t7_population_checks(NN, regN, CL, regC, expected_n=config.get("expected_n", T7_EXPECTED_N),
                                  per_regime=config.get("per_regime", T7_PER_REGIME), require_complete=bool(config.get("require_complete", True)))
    seeds_cfg = config.get("slice_seeds")
    seeds = t7_slice_seeds(set(NN) | set(CL), t["boot_seed"]) if seeds_cfg is None else {_sl(k): int(v) for k, v in seeds_cfg.items()}
    t7 = t7_statistics(NN, regN, CL, regC, boot=t["boot"], boot_seed=t["boot_seed"], task_id=t["id"], problems=problems,
                       training_cost=META, slice_seeds=seeds, exclude_models=excl)
    rows = t7_c1_rows(t7)
    comparison: dict[str, Any] = {}
    if stored is not None:
        comparison["t7_json"] = compare_sections(t7, stored, gated=T7_SECTIONS)
    if config.get("stored_c1_csv"):
        comparison["c1_csv"] = compare_t7_c1(rows, read_t7_c1_csv(config["stored_c1_csv"]))
    status = None
    if comparison:
        status = "pass" if all(c.get("status") == "pass" for c in comparison.values()) else "fail"
    c1 = {k: {"comparisons": v["comparisons"], "covariance_better_ci_excludes_0": v["covariance_better_ci_excludes_0"]}
          for k, v in t7["C1"].items() if isinstance(v, Mapping)}
    return _json_safe({"analysis": "t7_confirm", "component": COMPONENT, "contract": CONTRACT, "sources": dict(SOURCES), "stored_digests": dict(STORED),
                       "input": source, "task": {"id": t["id"], "boot": t["boot"], "boot_seed": t["boot_seed"]},
                       "slice_seeds": {"%s__%s" % k: v for k, v in sorted(seeds.items())}, "excluded_models": list(excl),
                       "population_checks": checks, "c1": {"rows": len(rows), "by_slice": c1, "expected_stored": T7_C1_COMPARISONS},
                       "c1_rows": rows, "nonfinite_in_output": _count_nonfinite(t7), "t7": t7, "comparison": comparison, "status": status,
                       "labels": LABELS_T7, "rules": RULES})


def run_e4(config: Mapping[str, Any]) -> dict[str, Any]:
    """E4 entry. config:
      task        the E4 task file (path or dict; default: the stored task, B 2000, seed 20261016 = rpbstats.py:34)
      root        an October root (runs/RPB*, runs/RPBn*, runs/RPBood__*, runs/V4cls__poisson__rpb[__ood]), read only; or
      tables      {"id_test": per-record file(s), "ood": per-record file(s)} (neural rows, E08) and
                  "v4_classical" {"id_test": path, "ood": path} (stored v4_classical.json files) for the classical rows
      strict, require_complete, expected_n (256)
      published   the published final_analyses/e4_rpb_paired_bootstrap.json (default: the repository file; False = none)
      stored_e4   the campaign's runs/E4stats__poisson__rpb/e4.json (optional)"""
    t = e4_task(config.get("task"))
    strict = bool(config.get("strict", True))
    inputs, problems = {}, []
    if config.get("root"):
        for pop, *_ in E4_POPULATIONS:
            neural, cls, prob = e4_load(config["root"], pop, strict=strict)
            inputs[pop] = (neural, cls)
            problems += prob
        source = {"root": str(config["root"])}
    elif config.get("tables"):
        tb, v4 = config["tables"], config.get("v4_classical") or {}
        for pop, *_ in E4_POPULATIONS:
            if pop not in tb:
                continue
            neural = e4_inputs_from_table(_table(tb[pop]), pop, strict=strict)
            cls = e4_classical(_read_json(str(v4[pop]))) if v4.get(pop) else {}
            inputs[pop] = (neural, cls)
        source = {"tables": {k: (str(v) if isinstance(v, (str, Path)) else v) for k, v in tb.items()}}
    else:
        raise ValueError("e4_rpb_paired needs 'root' (an October root) or 'tables'")
    checks = {pop: e4_population_checks(n, c, what=f"E4 {pop}", expected_n=config.get("expected_n", E4_EXPECTED_N),
                                        require_complete=bool(config.get("require_complete", True))) for pop, (n, c) in inputs.items()}
    e4 = e4_statistics(inputs, boot=t["boot"], seed=t["boot_seed"], task_id=t["id"], problems=problems)
    comparison: dict[str, Any] = {}
    pub = config.get("published", True)
    if pub is not False:
        try:
            want = published_e4(pub if isinstance(pub, (str, Path)) else None, repo_root=config.get("repo_root"))
        except OSError:
            want = None
            if isinstance(pub, (str, Path)):
                raise
        if want is not None:
            comparison["published"] = compare_sections(e4_final(e4), {k: want[k] for k in ("bootstrap", "populations") if k in want},
                                                       gated=("bootstrap", "populations"))
    if config.get("stored_e4"):
        comparison["e4_json"] = compare_sections(e4, _read_json(str(config["stored_e4"])), gated=("task", "study", "bootstrap", "populations"),
                                                 skip=("seconds", "problems"))
    status = None
    if comparison:
        status = "pass" if all(c.get("status") == "pass" for c in comparison.values()) else "fail"
    return _json_safe({"analysis": "e4_rpb_paired", "component": COMPONENT, "contract": CONTRACT, "sources": dict(SOURCES), "stored_digests": dict(STORED),
                       "input": source, "task": {"id": t["id"], "boot": t["boot"], "boot_seed": t["boot_seed"]}, "population_checks": checks,
                       "nonfinite_in_output": _count_nonfinite(e4), "e4": e4, "comparison": comparison, "status": status,
                       "labels": LABELS_E4, "rules": RULES})


def run(config: Mapping[str, Any]) -> dict[str, Any]:
    """Analysis entry: config["analysis"] = t7_confirm | e4_rpb_paired (the ``analysis:`` prefix and t7 / e4 are accepted)."""
    key = str(config.get("analysis", ""))
    name = key.split(":", 1)[1] if key.startswith("analysis:") else key
    if name in ("t7_confirm", "t7"):
        return run_t7(config)
    if name in ("e4_rpb_paired", "e4"):
        return run_e4(config)
    raise KeyError(f"unknown analysis {key!r}; this module serves {ANALYSES}")


__all__ = ["ANALYSES", "COMPONENT", "CONTRACT", "E4_BOOT_DEFAULT", "E4_CLS", "E4_EXPECTED_N", "E4_POPULATIONS", "E4_PUBLISHED", "E4_SCHEME",
           "E4_SEED_DEFAULT", "E4_TASK_ID", "E4_VIEWS", "FAIL_AT", "GATE", "LABELS_E4", "LABELS_T7", "RULES", "SOURCES", "STATIC_VIEWS", "STORED",
           "T7_BOOT_DEFAULT", "T7_C1_BY_SLICE", "T7_C1_COLUMNS", "T7_C1_COMPARISONS", "T7_C4_KS", "T7_EXPECTED_N", "T7_FAILURE", "T7_PER_REGIME",
           "T7_POPULATION", "T7_SCHEME", "T7_SECTIONS", "T7_SEED_DEFAULT", "T7_STORED_SEEDS", "UCL", "boot_mean", "check_blocks", "compare_sections",
           "compare_t7_c1", "describe", "e4_classical", "e4_final", "e4_from_root", "e4_inputs_from_table", "e4_load", "e4_population",
           "e4_population_checks", "e4_resamples", "e4_statistics", "e4_task", "paired", "parse_pid", "published_e4", "ratio_ci",
           "read_t7_c1_csv", "resamples", "run", "run_e4", "run_t7", "stored_models", "t7_c1_rows", "t7_from_root", "t7_inputs_from_tables",
           "t7_load_classical", "t7_load_neural", "t7_population_checks", "t7_slice_seeds", "t7_statistics", "t7_task", "write_t7_c1_csv"]
