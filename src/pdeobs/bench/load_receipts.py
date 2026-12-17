"""Receipt R05 of ``pdeobs.bench.load`` (components M03, M04 with O15): the sample chosen by identity, the replay of a
run's suite through bench against the stored per-record errors, the tolerance class and the negative controls.
The plan, with the expected sample and the command lines, is ``reproduce/bench/receipts_p3a.md``.

    S = r05_sample({"A": "results/revision_october/runs_long.part-A.csv", "B": "results/revision_october/runs_long.part-B.csv"})
    p = B.load("method:fno_v2", weights, recipe=run_id, models_manifest=MANIFEST, device="cuda")
    rec = replay(p, run_id, "v2eval7", data_root=V2, stored=PER_RECORD_V2EVAL7, out=NEW_DIR)   # receipt JSON, write once

Replay path (design 3.8, steps 2-5): suites_p2.plan(suite, dataset of the run, parent_run_id=run) -> bench.data.dataset
(the stored geometry is checked bit for bit against the boundary ring) -> bench.inputs per block (the plan's layout,
replicate and noise) -> bench.load.predict (target-free) -> bench.score(rev8k_strict_v1, float64 targets) -> per record
against the stored error of (stored run id, block label): no missing or extra id, the same non-finite count, the class
criterion (bench.adapters.external.compare: T2 <= 1e-6 absolute; T2-OCT <= 1e-3 relative per record and <= 1e-4 relative
on the view mean). Negative controls on the first compared block: a stored error perturbed by 1 % must fail T2-OCT;
predicting the same inputs again gives the same bytes and scoring that prediction against permuted targets changes the
errors (reference isolation).

Tolerance class (decided from the predictor card and the devices, before any score is read): Voronoi-CNN -> T2-OCT; an
FNO replayed on the GPU type it was trained on -> T2-OCT; an FNO on a CPU (cuFFT-compatible transform) or on another GPU
type, or with an unknown training device -> T3 (maxima and the largest view-mean shift reported, not gated; the stored
primary scores stay authoritative).

Sample rule (frozen here; ``r05_sample`` applies it to the committed run-level tables results/revision_october/
runs_long.part-{A,B}.csv, standard library only):
  1. own runs: rows of suite v2eval7 whose run_id starts with the cohort, method fno / voronoi_cnn, every row valid;
     seeds 1104 / 1105 (post hoc) are never sampled;
  2. per (cohort, method), the configuration = run id without ``__s<seed>``; candidates = configurations with an s1101 run;
     preferred = candidates whose s1101 run has a stored perturbation suite (evaluation-only rows with that parent);
  3. the configuration with the smallest sha256(<configuration>__s1101) among the preferred (else among all candidates);
  4. its second run: the smallest sha256(run id) among its s1102 / s1103 runs with a stored v2eval7;
  5. suites per run: v2eval7 (stored run id = the run) + the first of PERTURBATION_ORDER stored for the s1101 run (also
     for the second run when stored for it); the stored evaluation id is the first of EVAL_PREFERENCE among the
     evaluation tasks that hold that (parent, suite).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

SAMPLE_SCHEMA = "pdeobs-bench-r05-sample/1"
RECEIPT_SCHEMA = "pdeobs-bench-receipt/1"
R05_COHORTS = ("P4", "V4C", "V4D", "N3GJ2", "N5MXR6", "N8", "RPB", "RPBn", "E6")      # API_COVERAGE_AND_DESIGN.md 3.8, R05
R05_METHODS = ("fno", "voronoi_cnn")
PERTURBATION_ORDER = ("n2noise", "n3geom", "n5nested", "n4shift", "rpbood", "v2noise14")
EVAL_PREFERENCE = ("N2ev", "N3ev", "N4ev", "N5ev", "RPBood", "E6ev", "V4P7nev", "E2ev")
POSTHOC_SEEDS = (1104, 1105)
PRIMARY_SEED = 1101
SECOND_SEEDS = (1102, 1103)
# cohorts of configs/paper/october/recipes.yaml (a run id resolves to its recipe); the others need the identity task
RECIPE_COHORTS = ("E6", "N3GJ2", "N5MXR6", "N6", "P4", "P5", "RPB", "RPBn", "V4C", "V4D", "V4E")
NEGATIVE_PERTURBATION = 1e-2
CLASSES = ("T2-OCT", "T3")


# ---------------------------------------------------------------------------------------------------------------- identities
def sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def seed_of(run_id: str) -> int | None:
    tail = str(run_id).rsplit("__s", 1)
    return int(tail[1]) if len(tail) == 2 and tail[1].isdigit() else None


def config_of(run_id: str) -> str:
    """The run id without its seed token ``__s<seed>``."""
    return str(run_id).rsplit("__s", 1)[0] if seed_of(run_id) is not None else str(run_id)


def read_runs_long(paths: Mapping[str, str | Path] | Sequence[str | Path]) -> list[dict[str, Any]]:
    """Rows of the run-level tables (results/revision_october/runs_long.part-*.csv) with the export part ("A" / "B") under
    ``_part`` and the file digest under ``_sha256``."""
    items = list(paths.items()) if isinstance(paths, Mapping) else [(None, p) for p in paths]
    rows: list[dict[str, Any]] = []
    for part, p in items:
        path = Path(p)
        label = part or ("A" if "part-A" in path.name else "B" if "part-B" in path.name else path.stem)
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        for r in csv.DictReader(raw.decode("utf-8").splitlines()):
            r = dict(r)
            r["_part"], r["_sha256"] = str(label), digest
            rows.append(r)
    return rows


def _tables(rows: Iterable[Mapping[str, Any]]):
    own: dict[str, dict[str, Any]] = {}
    bad_own: set[str] = set()
    evals: dict[str, dict[str, dict[str, dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    bad_eval: set[str] = set()
    for r in rows:
        rid, suite, parent = str(r.get("run_id") or ""), str(r.get("suite") or ""), str(r.get("parent_run_id") or "")
        if not rid or not suite:
            continue
        valid = str(r.get("valid")) == "True"
        if suite == "v2eval7" and not parent:
            cohort = str(r.get("cohort") or "")
            if not rid.startswith(cohort + "__"):
                continue
            if not valid:
                bad_own.add(rid)
            own.setdefault(rid, {"cohort": cohort, "method": str(r.get("method") or ""), "part": r.get("_part"), "seed": seed_of(rid),
                                 "views": 0})
            own[rid]["views"] += 1
        elif parent and suite in PERTURBATION_ORDER:
            if not valid:
                bad_eval.add(rid)
            ent = evals[parent][suite].setdefault(rid, {"eval_id": rid, "eval_cohort": rid.split("__", 1)[0], "part": r.get("_part"), "blocks": 0,
                                                        "labels": []})
            ent["blocks"] += 1
            ent["labels"].append(str(r.get("view") or ""))
    for rid in bad_own:
        own.pop(rid, None)
    for parent in list(evals):
        for suite in list(evals[parent]):
            for rid in [k for k in evals[parent][suite] if k in bad_eval]:
                evals[parent][suite].pop(rid)
            if not evals[parent][suite]:
                evals[parent].pop(suite)
    return own, evals


def views_of_labels(labels: Sequence[str]) -> list[list[Any]]:
    """[[protocol, rep], ...] of stored block labels ``<protocol>__q<rep>`` (n7confirm / rpbood), in their stored order."""
    out: list[list[Any]] = []
    for lab in labels:
        proto, sep, rep = str(lab).rpartition("__q")
        if not sep or not rep.isdigit():
            raise ValueError(f"{lab!r} is not a <protocol>__q<rep> block label")
        if [proto, int(rep)] not in out:
            out.append([proto, int(rep)])
    return out


def _eval_choice(cands: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    order = {c: i for i, c in enumerate(EVAL_PREFERENCE)}
    best = sorted(cands.values(), key=lambda e: (order.get(e["eval_cohort"], len(order)), e["eval_id"]))
    return dict(best[0], alternatives=[e["eval_id"] for e in best[1:]])


def r05_sample(rows_or_paths, *, cohorts: Sequence[str] = R05_COHORTS, methods: Sequence[str] = R05_METHODS,
               exclude: Iterable[str] = ()) -> dict[str, Any]:
    """The R05 sample (module docstring, rule 1-5) from the run-level tables: a mapping {part: path}, a list of paths or
    the rows of :func:`read_runs_long`. ``exclude``: run ids whose checkpoint is not available (purged, unreadable); they
    are never sampled, every exclusion is listed in the sample, and the rule is otherwise unchanged (an availability
    filter, decided before any score is read)."""
    if isinstance(rows_or_paths, (Mapping, str, Path)) or (isinstance(rows_or_paths, Sequence) and rows_or_paths
                                                            and not isinstance(rows_or_paths[0], Mapping)):
        rows = read_runs_long(rows_or_paths if not isinstance(rows_or_paths, (str, Path)) else [rows_or_paths])
    else:
        rows = list(rows_or_paths)
    inputs = sorted({(str(r.get("_part")), str(r.get("_sha256"))) for r in rows})
    own, evals = _tables(rows)
    excluded = sorted({str(x) for x in exclude})
    for rid in excluded:
        own.pop(rid, None)
    entries = []
    for cohort in cohorts:
        for method in methods:
            cands = [rid for rid, o in own.items() if o["cohort"] == cohort and o["method"] == method and o["seed"] not in POSTHOC_SEEDS]
            base = {"cohort": cohort, "method": method, "loader": "recipe (recipes.yaml)" if cohort in RECIPE_COHORTS else "identity task (load_run)"}
            if not cands:
                entries.append(dict(base, status="no stored v2eval7 run", runs=[]))
                continue
            configs = sorted({config_of(r) for r in cands})
            primary = [c for c in configs if f"{c}__s{PRIMARY_SEED}" in own]
            if not primary:
                entries.append(dict(base, status="no s1101 run", runs=[]))
                continue
            with_pert = [c for c in primary if any(s in evals.get(f"{c}__s{PRIMARY_SEED}", {}) for s in PERTURBATION_ORDER)]
            pool = with_pert or primary
            chosen = min(pool, key=lambda c: sha256_text(f"{c}__s{PRIMARY_SEED}"))
            first = f"{chosen}__s{PRIMARY_SEED}"
            others = [f"{chosen}__s{s}" for s in SECOND_SEEDS if f"{chosen}__s{s}" in own]
            second = min(others, key=sha256_text) if others else None
            pert = next((s for s in PERTURBATION_ORDER if s in evals.get(first, {})), None)
            runs = []
            for rid in (first, second):
                if rid is None:
                    continue
                suites = [{"suite": "v2eval7", "stored_run_id": rid, "part": own[rid]["part"], "blocks": own[rid]["views"]}]
                if pert is not None and pert in evals.get(rid, {}):
                    ch = _eval_choice(evals[rid][pert])
                    s = {"suite": pert, "stored_run_id": ch["eval_id"], "part": ch["part"], "blocks": ch["blocks"], "alternatives": ch["alternatives"]}
                    if pert == "rpbood":                         # the plan takes the (protocol, rep) views of the task: from the labels
                        s["views"] = views_of_labels(ch["labels"])
                    suites.append(s)
                runs.append({"run_id": rid, "seed": seed_of(rid), "sha256": sha256_text(rid), "suites": suites})
            entries.append(dict(base, status="sampled", configuration=chosen, candidates=len(primary),
                                perturbation_suite=pert, preferred_pool="with a stored perturbation suite" if with_pert else "all", runs=runs))
    return {"schema": SAMPLE_SCHEMA, "rule": __doc__.split("Sample rule", 1)[1].strip() if __doc__ else "", "inputs": inputs,
            "cohorts": list(cohorts), "methods": list(methods), "perturbation_order": list(PERTURBATION_ORDER),
            "eval_preference": list(EVAL_PREFERENCE), "excluded": excluded, "entries": entries}


# ---------------------------------------------------------------------------------------------------------------- stored side
def stored_errors(stored: str | Path, *, run_id: str, label: str, cache: dict | None = None) -> tuple[dict[str, float] | None, dict[str, Any]]:
    """{sample_id: error} stored for (run id, block label): ``<stored>/<label>.score.json`` when ``stored`` is a directory
    (the campaign evaluation directory runs/<id>/eval/<suite>), else the October per-record export (csv / csv.gz;
    columns run_id, view, sample_id, error). None when absent (reported, never a pass)."""
    from .records import read_october_per_record
    p = Path(stored)
    if p.is_dir():
        f = p / f"{label}.score.json"
        if not f.is_file():
            return None, {"source": "score.json", "path": f.name, "found": False}
        sj = json.loads(f.read_text(encoding="utf-8"))
        if not sj.get("valid"):
            return {}, {"source": "score.json", "path": f.name, "found": True, "stored_valid": False, "reason": sj.get("reason")}
        out = {}
        for row in sj.get("per_record") or []:
            out[str(row[0])] = float("nan") if row[1] is None else float(row[1])
        return out, {"source": "score.json", "path": f.name, "found": True, "stored_valid": True}
    key = (str(p), str(run_id))
    table = None if cache is None else cache.get(key)
    if table is None:
        table = read_october_per_record(p, [run_id]).filter(run_id=run_id)
        if cache is not None:
            cache[key] = table
    t = table.view(label)
    if not len(t):
        return None, {"source": "october per-record export", "path": p.name, "found": False}
    return t.values(), {"source": "october per-record export", "path": p.name, "found": True}


# ---------------------------------------------------------------------------------------------------------------- classes
def tolerance_class(predictor, *, trained_device: str | Sequence[str] | None = None) -> dict[str, Any]:
    """The class of a replay (module docstring), from the predictor card and the devices; decided before any score."""
    card = predictor.card
    arch = card["architecture"]
    dev = str(card.get("device", "cpu"))
    trained = trained_device if trained_device is not None else card.get("trained_on")
    trained = [trained] if isinstance(trained, str) else list(trained or [])
    if not arch.get("spectral"):
        return {"class": "T2-OCT", "gated": True, "why": "no FFT layer: same kernels up to the torch version (T2-OCT)", "trained_on": trained}
    if dev.startswith("cpu"):
        return {"class": "T3", "gated": False, "why": "GPU-trained FNO replayed on a CPU (cuFFT-compatible transform)", "trained_on": trained}
    try:
        import torch
        replay_name = torch.cuda.get_device_name(torch.device(dev))
    except Exception:  # noqa: BLE001 - no CUDA name: the class cannot be T2-OCT
        replay_name = None
    if trained and replay_name and all(t == replay_name for t in trained):
        return {"class": "T2-OCT", "gated": True, "why": "FNO replayed on the GPU type it was trained on", "trained_on": trained,
                "replay_device": replay_name}
    return {"class": "T3", "gated": False, "why": "FNO replayed on another or an unknown GPU type", "trained_on": trained,
            "replay_device": replay_name}


def negative_control(replayed: Mapping[str, float], stored: Mapping[str, float]) -> dict[str, Any]:
    """A stored error perturbed by 1 % must fail T2-OCT (the comparison detects a wrong stored value)."""
    from .adapters.external import compare
    keys = [k for k in sorted(stored) if k in replayed and math.isfinite(stored[k]) and stored[k] != 0.0]
    if not keys:
        return {"ran": False, "why": "no finite non-zero stored value to perturb"}
    bad = dict(stored)
    bad[keys[0]] = stored[keys[0]] * (1.0 + NEGATIVE_PERTURBATION)
    c = compare(replayed, bad)
    return {"ran": True, "perturbed": keys[0], "relative": NEGATIVE_PERTURBATION, "T2_OCT_after": c["T2_OCT"], "detected": not c["T2_OCT"]}


def _subset_inputs(inp, keep: Sequence[int]):
    from .inputs import FieldInputs
    return FieldInputs(values=inp.values[keep], available=inp.available[keep], ids=[inp.ids[k] for k in keep],
                       parent_ids=None if inp.parent_ids is None else [inp.parent_ids[k] for k in keep], pde=inp.pde, task=inp.task,
                       horizon=inp.horizon, periodic=inp.periodic, observation=inp.observation, perturbation=inp.perturbation,
                       context=[inp.context[k] for k in keep] if inp.context else [], provenance=dict(inp.provenance, subset=len(keep)))


def _values_sha(pred) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(pred.values)).tobytes()).hexdigest()


def json_safe(x: Any) -> Any:
    """A JSON-writable copy: numpy scalars to Python numbers, tuples to lists, a non-finite float to None (the write-once
    writer refuses NaN / Infinity; the non-finite counts are recorded separately)."""
    if isinstance(x, Mapping):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, np.generic):
        return json_safe(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


# ---------------------------------------------------------------------------------------------------------------- replay
def replay(predictor, run_id: str, suite: str, *, data_root: str | Path, stored: str | Path, stored_run_id: str | None = None,
           noise_record: str | Path | Mapping[str, Any] | None = None, test_dataset: str | None = None,
           views: Sequence[tuple[str, int]] | None = None, max_records: int | None = None, klass: str = "auto",
           trained_device: str | Sequence[str] | None = None, out: str | Path | None = None,
           repo_root: str | Path | None = None) -> dict[str, Any]:
    """One R05 replay: the run's ``suite`` through bench against the stored errors (module docstring). ``stored`` is the
    campaign evaluation directory (``<root>/runs/<eval id>/eval/<suite>``) or the October per-record export of the suite;
    ``stored_run_id`` defaults to the plan's evaluation id (the run itself for v2eval7). ``max_records`` (first records
    in id order) is for quick checks only; a receipt uses the whole population. With ``out`` (a new or empty directory)
    the receipt is written once as ``<out>/R05__<run id>__<suite>.json``."""
    from . import load as L
    from .adapters.external import check_stored_geometry, compare
    from .data import dataset
    from .evaluate import score
    from .inputs import Targets, inputs as make_inputs, targets as make_targets
    from .observe import NoiseSpec, PerturbationSpec, observation
    from .rules import code_sha, write_once_json
    from .suites_p2 import dataset_of_run, plan as make_plan
    t0 = time.time()
    card = getattr(predictor, "card", {}) or {}
    if card.get("run_id") not in (None, run_id):
        raise ValueError(f"the predictor was loaded for {card.get('run_id')!r}, the replay names {run_id!r}")
    if klass == "auto":
        cls = tolerance_class(predictor, trained_device=trained_device)
    elif klass in CLASSES:
        cls = {"class": klass, "gated": klass == "T2-OCT", "why": "given"}
    else:
        raise ValueError(f"klass must be auto or one of {CLASSES}")
    key, grid = dataset_of_run(run_id)
    native = 64 if key.startswith("rpb:") else 128
    p = make_plan(suite, dataset=key, parent_run_id=run_id, noise_record=noise_record, test_dataset=test_dataset, views=views,
                  grid=None if grid == native else grid)
    sid = stored_run_id or p.eval_id
    records = dataset(p.dataset, root=data_root, part=p.part, grid=None if p.grid == native else p.grid, repo_root=repo_root)
    geometry = check_stored_geometry(records)
    tg = make_targets(records)
    keep = None
    if max_records is not None:
        keep = list(range(min(int(max_records), len(tg.ids))))
        tg = Targets(values=tg.values[keep], ids=[tg.ids[k] for k in keep], task=tg.task, provenance=dict(tg.provenance, subset=len(keep)))
    expected = list(tg.ids)
    cache: dict = {}
    blocks: dict[str, Any] = {}
    controls: dict[str, Any] = {}
    for b in p.blocks:
        op = observation(f"v2:{b.proto}", rep=b.rep)
        pert = None
        if not b.clean:
            pert = PerturbationSpec(noise=NoiseSpec(level=float(b.noise_level), realization=int(b.noise_rep), rule=b.noise_rule, s_train=p.s_train,
                                                    scale_record=(p.noise_record or {}).get("file_sha256")))
        inp = make_inputs(records, op, perturbation=pert)
        if keep is not None:
            inp = _subset_inputs(inp, keep)
        pred = L.predict(predictor, inp)
        rep = score(pred, tg, scorer="rev8k_strict_v1", expected_ids=expected)
        mine = {i: r["error"] for i, r in rep.per_record.items()} if rep.valid else {}
        st, src = stored_errors(stored, run_id=sid, label=b.label, cache=cache)
        if st is not None and keep is not None:
            st = {i: st[i] for i in expected if i in st}
        entry: dict[str, Any] = {"valid": rep.valid, "reason": rep.reason, "n": rep.n, "stored": src, "prediction_sha256": _values_sha(pred),
                                 "inputs_sha256": pred.provenance.get("inputs_sha256")}
        if st is None:
            entry["status"] = "stored block absent"
        elif src.get("stored_valid") is False:
            entry["status"] = "stored block invalid" + (" (replay valid)" if rep.valid else " (replay invalid too)")
        elif not rep.valid:
            entry["status"] = "replay invalid, stored valid"
        else:
            entry["comparison"] = compare(mine, st)
            entry["status"] = "compared"
            if not controls:
                again = L.predict(predictor, inp)
                perm = np.roll(np.arange(len(tg.ids)), 1)
                rep_perm = score(pred, Targets(values=np.asarray(tg.values)[perm], ids=list(tg.ids), task=tg.task), scorer="rev8k_strict_v1",
                                 expected_ids=expected)
                changed = rep_perm.valid and any(rep_perm.per_record[i]["error"] != mine[i] for i in mine) if len(mine) > 1 else None
                controls = {"block": b.label, "perturbed_stored": negative_control(mine, st),
                            "reference_isolation": {"same_prediction_on_repeat": _values_sha(again) == entry["prediction_sha256"],
                                                    "permuted_targets_change_the_errors": changed}}
        blocks[b.label] = entry
    comps = [e["comparison"] for e in blocks.values() if "comparison" in e]
    complete = bool(comps) and len(comps) == len(blocks) and all(not c["missing"] and not c["extra"]
                                                                  and c["nonfinite_replayed"] == c["nonfinite_stored"] for c in comps)
    ctl_ok = bool(controls) and controls["perturbed_stored"].get("detected") is True and \
        controls["reference_isolation"]["same_prediction_on_repeat"] is True and \
        controls["reference_isolation"]["permuted_targets_change_the_errors"] in (True, None)
    if cls["gated"]:
        passed = complete and ctl_ok and all(c["T2_OCT"] for c in comps)
    else:
        passed = complete and ctl_ok
    summary = {"blocks": len(blocks), "compared": len(comps), "complete": complete, "controls_ok": ctl_ok,
               "all_T2_OCT": bool(comps) and all(c["T2_OCT"] for c in comps), "all_T2": bool(comps) and all(c["T2"] for c in comps),
               "max_abs_diff": max((c["max_abs_diff"] or 0.0) for c in comps) if comps else None,
               "max_rel_diff": max((c["max_rel_diff"] or 0.0) for c in comps) if comps else None,
               "max_view_mean_rel_diff": max((c["view_mean_rel_diff"] or 0.0) for c in comps) if comps else None}
    receipt = {"schema": RECEIPT_SCHEMA, "receipt": "R05", "components": ["M03" if card.get("component") == "M03" else "M04", "O15"],
               "run_id": run_id, "suite": p.suite, "plan_sha256": p.sha256(), "eval_id": p.eval_id, "stored_run_id": sid,
               "dataset": p.dataset, "part": p.part, "population": p.population, "expected_n": p.expected_n, "replayed_n": len(expected),
               "subset": keep is not None, "class": cls, "pass": bool(passed), "status": "pass" if passed else "fail",
               "summary": summary, "negative_controls": controls, "blocks": blocks, "geometry": geometry, "dataset_receipt": records.receipt,
               "predictor": json.loads(json.dumps(predictor.describe(), default=str)), "code": code_sha(),
               "seconds": round(time.time() - t0, 1), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if keep is not None:
        receipt["status"] += " (subset: a quick check, never the receipt)"
    if out is not None:
        write_once_json(Path(out) / f"R05__{run_id}__{p.suite}.json", json_safe(receipt))   # refuses an existing receipt
    return receipt


def freeze_sample(sample: Mapping[str, Any], path: str | Path, *, classes: Mapping[str, str] | None = None) -> Any:
    """Freeze the sample and the criteria (bench.rules.freeze, kind ``replay_plan``) before any replay runs."""
    from .rules import freeze
    rule = {"receipt": "R05", "sample": dict(sample), "criteria": {"T2-OCT": "per record <= 1e-3 relative, view mean <= 1e-4 relative; "
                                                                             "no missing / extra id; the same non-finite count",
                                                                   "T3": "maxima and the largest view-mean shift reported, not gated",
                                                                   "negative_controls": "a 1 % perturbed stored error fails T2-OCT; a "
                                                                                        "repeated prediction is identical; permuted targets "
                                                                                        "change the errors"},
            "classes": dict(classes or {})}
    return freeze("replay_plan", rule, path, before="before any R05 replay runs")


__all__ = ["CLASSES", "EVAL_PREFERENCE", "PERTURBATION_ORDER", "R05_COHORTS", "R05_METHODS", "RECEIPT_SCHEMA", "RECIPE_COHORTS", "SAMPLE_SCHEMA",
           "config_of", "freeze_sample", "json_safe", "negative_control", "r05_sample", "read_runs_long", "replay", "seed_of", "sha256_text",
           "stored_errors", "tolerance_class", "views_of_labels"]
