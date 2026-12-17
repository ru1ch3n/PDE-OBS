"""Replay the completed REV-REAL evaluation (RealPDEBench Cylinder PIV) through the measurement interface and compare
with the stored results of the study. Needs the study's prepared store and results directory (not distributed).

For every finished network run (fno / voronoi x training protocol x seed), both test populations (test_in, test_out) and
the four test views (U256, C256, U1024, G256): the prediction inputs and, separately, the reference are built with
``pdeobs.measurements.realpdebench``, the stored checkpoint predicts through ``pdeobs.measurements.predict``, the shared
scorer scores, and every record is compared with the stored per-record score computed on the same kind of kernel (CPU
here): the primary file of a CPU-trained run, the ``reeval_cpu`` file of a GPU-trained FNO run. The covariance reference is
refitted on the training part (deterministic) with the stored validation-selected ridge and compared likewise. Optional:
the layout cells against the study's own layout function (``--campaign-code``). Aggregates (run means, then the mean over
runs, then seeds) are recomputed through ``pdeobs.measurements.scoring.aggregate`` from the stored primary files and from
the replayed values and compared with ``analysis.json``, and so are the study's paired run-bootstrap comparisons.

    python reproduce/measurements/realpdebench_replay.py --store <assets/real_piv_v1> --results <results/rev_real_v1> --out <new dir>
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from pdeobs import measurements as M
from pdeobs.measurements import realpdebench as R
from pdeobs.measurements.scoring import aggregate

STORED = {"hidden": "rel_hidden", "support": "rel_V", "all": "rel_all", "nrmse_u": "nrmse_u_hidden", "nrmse_v": "nrmse_v_hidden"}
CLASSICAL = {"hidden": "rel_hidden", "support": "rel_V", "nrmse_u": "nrmse_u_hidden", "nrmse_v": "nrmse_v_hidden"}


def read_rows(path: Path, part: str, view: str, method: str | None = None) -> dict[str, dict]:
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["part"] == part and row["view"] == view and (method is None or row["method"] == method):
                out[row["key"]] = row
    return out


def compare(new: dict[str, list], stored: dict[str, dict], cols: dict[str, str]) -> dict:
    ids = new["record_id"]
    res = {"records": len(ids), "missing_in_stored": [k for k in ids if k not in stored][:5], "extra_in_stored": len(set(stored) - set(ids))}
    for m, col in cols.items():
        if m not in new:
            continue
        a = np.array([np.nan if v is None else v for v in new[m]], dtype=np.float64)
        b = np.array([float(stored[k][col]) if k in stored else np.nan for k in ids], dtype=np.float64)
        d = np.abs(a - b)
        res[m] = {"max_abs_diff": float(np.nanmax(d)), "max_rel_diff": float(np.nanmax(d / np.maximum(np.abs(b), 1e-12))),
                  "nonfinite_new": int((~np.isfinite(a)).sum()), "nonfinite_stored": int((~np.isfinite(b)).sum()),
                  "mean_new": float(np.nanmean(a)), "mean_stored": float(np.nanmean(b))}
    return res


def run_means(per_key: dict[str, float]) -> dict[str, float]:
    groups: dict[str, list[int]] = {}
    keys = list(per_key)
    for i, k in enumerate(keys):
        groups.setdefault(k.split("/")[0], []).append(i)
    return aggregate(np.array([per_key[k] for k in keys]), groups)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default=None, help="comma-separated run directory names (default: every run with completion.json)")
    ap.add_argument("--parts", default="test_in,test_out")
    ap.add_argument("--views", default=",".join(R.VIEWS))
    ap.add_argument("--skip-networks", action="store_true")
    ap.add_argument("--skip-classical", action="store_true")
    ap.add_argument("--campaign-code", default=None, help="directory containing the study's 'reb' package, for the layout check")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--classical-procs", type=int, default=1, help="worker processes for the covariance replay (records are independent)")
    ap.add_argument("--classical-chunk", type=int, default=25, help="records per worker task")
    ap.add_argument("--limit", type=int, default=None, help="first N records per part only (smoke runs)")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    results = Path(a.results)
    parts = [p for p in a.parts.split(",") if p]
    views = [v for v in a.views.split(",") if v]
    t0 = time.time()
    support, info = R.load_support(a.store)
    frames = {p: R.load_prepared(a.store, p) for p in parts}
    packs = {}
    for p in parts:
        idx = None if a.limit is None else list(range(a.limit))
        for v in views:
            packs[(p, v)] = R.to_measurements(frames[p], p, v, support, info, index=idx, store=str(a.store))
    rep: dict = {"store": str(a.store), "results": str(results), "parts": parts, "views": views, "support": {k: info.get(k) for k in ("cells_in_V", "support_sha256")},
                 "records_per_part": {p: packs[(p, views[0])][0].n_records for p in parts}, "networks": {}, "classical": {}, "layout_check": None}
    new_rows = []
    if a.campaign_code:
        sys.path.insert(0, str(a.campaign_code))
        import reb.real_study as RS  # the study's own code
        same = total = 0
        for (p, v), (inp, _) in packs.items():
            kind, k = R.parse_view(v)
            for n, key in enumerate(inp.records.record_id):
                total += 1
                same += int(np.array_equal(np.sort(RS.layout_cells(kind, k, key, 0, support)), np.flatnonzero(inp.available[n].ravel())))
        rep["layout_check"] = {"records": total, "identical": same, "campaign_code": str(a.campaign_code)}
        print(json.dumps({"layout_check": rep["layout_check"]}), flush=True)
    if not a.skip_networks:
        names = [x for x in (a.runs.split(",") if a.runs else sorted(d.name for d in (results / "runs").iterdir() if (d / "completion.json").exists())) if x]
        for name in names:
            rd = results / "runs" / name
            comp = json.loads((rd / "completion.json").read_text())
            trained = comp.get("device")
            # (fft, stored file, description, is the study's primary file)
            if trained == "cpu":
                variants = [("native", rd / "per_record.csv.gz", "primary file (trained and scored on CPU)", True)]
            else:
                variants = [("cufft_compat", rd / "per_record.csv.gz", "primary file (scored on the training GPU); replayed on CPU with the "
                             "cuFFT-compatible inverse FFT (pdeobs.revision.fftcompat)", True)]
                if (rd / "reeval_cpu" / "per_record.csv.gz").exists():
                    variants.append(("native", rd / "reeval_cpu" / "per_record.csv.gz", "reeval_cpu (the study's CPU re-scoring), native CPU FFT", False))
            entry = {"trained_on": trained, "variants": {}}
            for fft, stored, source, primary in variants:
                torch.set_flush_denormal(trained == "cpu")   # the study's CPU training jobs scored with flush-to-zero on
                pred = R.predictor_from_checkpoint(rd / "last.pt", support, batch_size=32, fft=fft)
                var = {"stored_file": str(stored), "stored_source": source, "primary": primary, "cells": {}}
                for (p, v), (inp, ref) in packs.items():
                    t = time.time()
                    prediction = M.predict(pred, inp)
                    sc = M.score(prediction, ref, channel_scale=list(pred.normaliser.std))
                    per = sc["per_record"]
                    res = compare(per, read_rows(stored, p, v), STORED)
                    res["seconds"] = round(time.time() - t, 1)
                    var["cells"][f"{p}|{v}"] = res
                    if primary:
                        for i, key in enumerate(per["record_id"]):
                            new_rows.append([name, p, v, key, per["hidden"][i], per["support"][i], per.get("all", [None] * len(per["record_id"]))[i],
                                             per["nrmse_u"][i], per["nrmse_v"][i]])
                    print(json.dumps({"run": name, "fft": fft, "cell": f"{p}|{v}", "hidden_max_abs_diff": res["hidden"]["max_abs_diff"],
                                      "seconds": res["seconds"]}), flush=True)
                entry["variants"][fft] = var
            rep["networks"][name] = entry
    if not a.skip_classical:
        summary = json.loads((results / "classical" / "summary.json").read_text())
        t = time.time()
        regs = {v: summary["select|" + v]["cov"]["reg"] for v in views}
        cov = R.covariance_predictor(a.store, support, regs[views[0]])
        rep["classical"]["fit_seconds"] = round(time.time() - t, 1)
        rep["classical"]["rank"] = int(cov.rec.U.shape[1])
        t = time.time()
        scored = classical_scores(cov, packs, regs, training_std(a.store), a, out)
        rep["classical"]["predict_and_score_seconds"] = round(time.time() - t, 1)
        rep["classical"]["processes"] = max(1, a.classical_procs)
        for (p, v), (inp, ref) in packs.items():
            per = scored[(p, v)]
            res = compare(per, read_rows(results / "classical" / "per_record.csv.gz", p, v, "covariance"), CLASSICAL)
            res["reg"] = regs[v]
            rep["classical"][f"{p}|{v}"] = res
            for i, key in enumerate(per["record_id"]):
                new_rows.append(["covariance", p, v, key, per["hidden"][i], per["support"][i], None, per["nrmse_u"][i], per["nrmse_v"][i]])
            print(json.dumps({"classical": f"{p}|{v}", "hidden_max_abs_diff": res["hidden"]["max_abs_diff"]}), flush=True)
    rep["aggregates"] = aggregate_replay(results, new_rows, parts, views)
    rep["seconds_total"] = round(time.time() - t0, 1)
    with gzip.open(out / "per_record_replayed.csv.gz", "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "part", "view", "key", "rel_hidden", "rel_V", "rel_all", "nrmse_u_hidden", "nrmse_v_hidden"])
        w.writerows(new_rows)
    (out / "replay.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"replay": str(out / "replay.json"), "seconds": rep["seconds_total"]}), flush=True)
    return 0


def classical_scores(cov, packs: dict, regs: dict, scale: list[float], a, out: Path) -> dict:
    """Per-record covariance scores for every (part, view) through ``M.predict`` / ``M.score``. Each record is an independent
    linear solve, so with ``--classical-procs N`` the records are split into chunks and computed by N worker processes with
    single-threaded BLAS (same algorithm and fitted modes; only the thread layout differs)."""
    if a.classical_procs <= 1:
        res = {}
        for (p, v), (inp, ref) in packs.items():
            cov.reg = regs[v]
            res[(p, v)] = M.score(M.predict(cov, inp), ref, channel_scale=scale)["per_record"]
        return res
    import multiprocessing as mp
    path = str(out / "covariance_refit.npz")
    cov.save(path)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"   # read by the BLAS of each newly spawned worker; the parent keeps its own thread count
    n_of = {key: inp.n_records for key, (inp, _) in packs.items()}
    order = sorted(packs, key=lambda key: (-R.parse_view(key[1])[1], key))   # the largest systems first
    tasks = [(p, v, regs[v], s, min(s + a.classical_chunk, n_of[(p, v)])) for (p, v) in order for s in range(0, n_of[(p, v)], a.classical_chunk)]
    got: dict[tuple, dict[int, dict]] = {}
    with mp.get_context("spawn").Pool(a.classical_procs, initializer=_classical_worker_init,
                                      initargs=(path, str(a.store), sorted({p for p, _ in packs}), list(scale))) as pool:
        for p, v, start, per in pool.imap_unordered(_classical_worker, tasks):
            got.setdefault((p, v), {})[start] = per
    res = {}
    for key, chunks in got.items():
        merged: dict[str, list] = {}
        for start in sorted(chunks):
            for m, vals in chunks[start].items():
                merged.setdefault(m, []).extend(vals)
        res[key] = merged
    return res


_WORKER: dict = {}


def _classical_worker_init(cov_path: str, store: str, parts: list[str], scale: list[float]) -> None:
    from pdeobs.measurements.predictors import CovarianceFieldPredictor
    support, info = R.load_support(store)
    _WORKER.update(cov=CovarianceFieldPredictor.load(cov_path), support=support, info=info, store=store, scale=scale,
                   frames={p: R.load_prepared(store, p) for p in parts})


def _classical_worker(task: tuple) -> tuple:
    part, view, reg, start, stop = task
    w = _WORKER
    w["cov"].reg = reg
    inp, ref = R.to_measurements(w["frames"][part], part, view, w["support"], w["info"], index=list(range(start, stop)), store=w["store"])
    return part, view, start, M.score(M.predict(w["cov"], inp), ref, channel_scale=w["scale"])["per_record"]


_TRAIN_STD: dict[str, list[float]] = {}


def training_std(store: str) -> list[float]:
    """Training-split standard deviation of u and v (the scale of the study's classical NRMSE), from the training part only."""
    if store not in _TRAIN_STD:
        tr = R.load_prepared(store, "train")
        _TRAIN_STD[store] = [float(tr["u"].std()), float(tr["v"].std())]
    return _TRAIN_STD[store]


def aggregate_replay(results: Path, new_rows: list, parts: list[str], views: list[str]) -> dict:
    """Run means -> mean over runs -> mean / SD over seeds, from the stored primary files and from the replay."""
    analysis = json.loads((results / "analysis.json").read_text())
    stored: dict[tuple, dict[str, float]] = {}
    for rd in sorted((results / "runs").iterdir()):
        if not (rd / "completion.json").exists():
            continue
        method, proto, seed = rd.name.split("__")
        with gzip.open(rd / "per_record.csv.gz", "rt", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                stored.setdefault((method, proto, seed, row["part"], row["view"]), {})[row["key"]] = float(row["rel_hidden"])
    replay: dict[tuple, dict[str, float]] = {}
    for run, p, v, key, hidden, *_ in new_rows:
        if run == "covariance":
            replay.setdefault(("covariance", p, v), {})[key] = hidden
        else:
            method, proto, seed = run.split("__")
            replay.setdefault((method, proto, seed, p, v), {})[key] = hidden
    out = {"matrix": {}, "classical": {}}
    for k, m in analysis.get("matrix", {}).items():
        method, proto, part, view = k.split("|")
        if part not in parts or view not in views:
            continue
        seeds = sorted({s for (mm, pp, s, pa, vi) in stored if (mm, pp, pa, vi) == (method, proto, part, view)})
        st = [run_means(stored[(method, proto, s, part, view)])["mean_of_group_means"] for s in seeds]
        rp = [run_means(replay[(method, proto, s, part, view)])["mean_of_group_means"] for s in seeds if (method, proto, s, part, view) in replay]
        out["matrix"][k] = {"analysis_mean": m["rel_hidden_mean"], "analysis_per_seed": m["per_seed"],
                            "stored_files_mean": float(np.mean(st)), "stored_files_per_seed": st,
                            "stored_files_abs_diff": float(abs(np.mean(st) - m["rel_hidden_mean"])),
                            "replay_mean": float(np.mean(rp)) if len(rp) == len(st) else None, "replay_per_seed": rp,
                            "replay_abs_diff": float(abs(np.mean(rp) - m["rel_hidden_mean"])) if len(rp) == len(st) else None,
                            "seed_sd_analysis": m.get("rel_hidden_sd"), "seed_sd_replay": float(np.std(rp, ddof=1)) if len(rp) > 1 else None}
    for k, m in analysis.get("classical", {}).items():
        meth, part, view = k.split("|")
        if meth != "covariance" or part not in parts or view not in views or ("covariance", part, view) not in replay:
            continue
        r = run_means(replay[("covariance", part, view)])["mean_of_group_means"]
        out["classical"][k] = {"analysis": m["rel_hidden"], "replay": r, "abs_diff": abs(r - m["rel_hidden"])}
    out["paired"] = paired_replay(results, analysis, stored, replay, parts, views)
    return out


def paired_replay(results: Path, analysis: dict, stored: dict, replay: dict, parts: list[str], views: list[str]) -> dict:
    """The paired run-bootstrap comparisons of analysis.json (another training layout minus the own-layout specialist on the
    same test view; the own specialist minus the covariance reference), recomputed with the study's procedure: run means,
    the mean over seeds per physical run, pdeobs.revision.stats.ParentResamples(runs, boot=2000, seed=0) and
    paired_difference (d = a - b per run; positive: b better). From the stored primary files and from the replay."""
    from pdeobs.revision.stats import ParentResamples, paired_difference
    cov_stored: dict[tuple, dict[str, float]] = {}
    with gzip.open(results / "classical" / "per_record.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["method"] == "covariance":
                cov_stored.setdefault((row["part"], row["view"]), {})[row["key"]] = float(row["rel_hidden"])
    cov_replay = {(k[1], k[2]): d for k, d in replay.items() if len(k) == 3}

    def seed_vec(src: dict, method: str, proto: str, part: str, view: str) -> dict[str, float] | None:
        seeds = sorted(s for (mm, pp, s, pa, vi) in (k for k in src if len(k) == 5) if (mm, pp, pa, vi) == (method, proto, part, view))
        if not seeds:
            return None
        rms = [run_means(src[(method, proto, s, part, view)])["group_means"] for s in seeds]
        return {r: float(np.mean([rm[r] for rm in rms])) for r in sorted(rms[0])}

    fields = ("mean_diff", "median_diff", "share_b_better")
    out = {}
    for key, ref in analysis.get("paired", {}).items():
        part, rest = key.split("|", 1)
        rest = rest.replace(" (run bootstrap)", "")
        if " own " in rest:                                   # "<method> own <view> minus covariance"
            method, _, view, *_ = rest.split(" ")
            proto = None
        else:                                                 # "<method>|<training layout>-><view>"
            method, pv = rest.split("|")
            proto, view = pv.split("->")
        if part not in parts or view not in views:
            continue
        entry = {"analysis": ref}
        for label, src, cov in (("stored_files", stored, cov_stored), ("replay", replay, cov_replay)):
            own = seed_vec(src, method, view, part, view)
            if own is None:
                continue
            if proto is None:
                if (part, view) not in cov:
                    continue
                a, b = own, run_means(cov[(part, view)])["group_means"]
            else:
                a, b = seed_vec(src, method, proto, part, view), own
                if a is None:
                    continue
            res = ParentResamples(sorted(own), None, boot=2000, seed=0)
            d = paired_difference(res, res.vector(a), res.vector(b))
            entry[label] = d
            if "mean_diff" in d and "mean_diff" in ref:
                diffs = [abs(d[f] - ref[f]) for f in fields] + [abs(x - y) for x, y in zip(d["ci95"], ref["ci95"])]
                entry[label + "_max_abs_diff"] = float(max(diffs))
                entry[label + "_n_equal"] = d["n"] == ref.get("n")
        out[key] = entry
    return out


if __name__ == "__main__":
    raise SystemExit(main())
