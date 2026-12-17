"""October old-data H-blocks (component T02, tiers B + R): results-only readers of the stored per-record results of the H0 / H2 /
P2 / H3 / H5 / H7 blocks with cohort, method-status, permission and checkpoint labels, and the card stating why there is no
executable training path.

What is executable elsewhere in the package (tier P, part A): the H0 learning-rate rule D-0005
(:func:`pdeobs.bench.policies.h0_lr_rule`) and the old-data mixture masks MXF3 / MXC3 / MXR3
(:func:`pdeobs.bench.policies.old_mixture_mask`). What stays out: the old-data TRAINING itself. By PI decision 7 it stays the
campaign bridge (:mod:`pdeobs.bench.adapters.campaign`, bundle ``oct`` = supp / rev8k on the October campaign stack; internal), the
Navier-Stokes old-data checkpoints were purged (results kept, weights missing), and the other old-data weights are only in the
excluded-checkpoint archive on Hugging Face (not part of the public release). This module therefore only READS stored results.

Stored layout (one run directory per task; read only), from the campaign code:
  runs/<run id>/completion.json   {"status": "completed" | "failed_gate", "checkpoint_sha256", "epochs", ...}  supp/train.py:483-500
  runs/<run id>/failure.json      {"error", ...} of a failed attempt                                           supp/train.py:537-542
  runs/<run id>/identity.json     {"task": {...}, "learning_rate", "train_records", ...}                       supp/train.py:428-442
  runs/<run id>/eval/old9/<V>__rep0.score.json   the nine paper views V in supp/masks.py VIEW_ORDER (rep 0 = the manifest seed
                                  chain); per_record [[sample_id, error, regime]], valid, n, mean ...          rev8k/evalblock.py:162-255
  runs/<run id>/eval/h5/{R50__rep0, R50__rep1, R50__rep2 | FULL}.score.json   H5 cells                     rev8k/evalblock.py:258-284
  runs/<run id>/dev_eval.json     H0dev / H3dev development scores (300 dev-val records, views R50 / H / CL)  supp/train.py:250-287
Run ids: <package>__<pde>__<method>__old_<pde>__<protocol>__<hidden|supplied>__clean__s<seed>__<input representation>
(e.g. H2__poisson__fno__old_poisson__R50__hidden__clean__s1101__zero_mask_geometry); development: H0dev__<pde>__<method>__lr<lr>__s9101.

Sources (own code, read only; sha256 of the local copies at the port; experiments/supp-20261001/code)::
  supp/train.py      208cb43198e4c7905464e41d8426c3330d111cd63934ab575b63c7346261d744  lines 22-27, 250-287, 428-542
  supp/data.py       5d78a37ac7407c43fda592996d051bcaa03565c0ee2521f9d3e556c647a0f208  lines 416-484 (protocols), 487-515 (H5 slot),
                                                                                       526-562 (paper / dev splits)
  supp/masks.py      a7995e50a609ac693ac124df6737a9ddfb794d6f2e44e6ab054284e482780ceb  lines 24-36 (PAPER_VIEWS, VIEW_ORDER, MIX3)
  supp/pool.py       1b3b9ed51329a0842d34f612a4f755252e303b98f9cfee9a5d6e5562f9b19558  lines 10-12, 140-158 (queue layout; the
                                                                                       scheduler runner itself stays out, I06)
  rev8k/evalblock.py 8442612d8adada985520dc7cb434465a561f1735612c9f2118e03ae713217983  lines 162-284 (score files, old9, h5)
Labels that are derived (not stored per run): cohort ``oct_old`` (seeds 1101-1103) / ``oct_posthoc`` (the seed extension 1104 /
1105, never in a mean); permissions P-STAT (static families) / P-FCST (rollouts), plus P-PARAM for a supplied parameter slot and
P-ORACLE for the FULL input (complete true state); those H5 cells are privileged diagnostics (catalogue F10 / E11 codes and the
information_permissions wording of the evaluation contract, rev8k/evalblock.py:202-204). H3 Senseiver (the original adapter) is
labelled unqualified (its H3 block record: input independence, value-use gate); every other old-data method is qualified.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

from .records import PerRecordTable, read_score_json

COMPONENT = "T02"
CONTRACT = "pdeobs.bench.results_oct_old/1 (results-only reader)"
COHORT = "oct_old"
POSTHOC_COHORT = "oct_posthoc"
SOURCES = MappingProxyType({
    "supp/train.py": "208cb43198e4c7905464e41d8426c3330d111cd63934ab575b63c7346261d744",
    "supp/data.py": "5d78a37ac7407c43fda592996d051bcaa03565c0ee2521f9d3e556c647a0f208",
    "supp/masks.py": "a7995e50a609ac693ac124df6737a9ddfb794d6f2e44e6ab054284e482780ceb",
    "supp/pool.py": "1b3b9ed51329a0842d34f612a4f755252e303b98f9cfee9a5d6e5562f9b19558",
    "rev8k/evalblock.py": "8442612d8adada985520dc7cb434465a561f1735612c9f2118e03ae713217983",
})
VIEW_ORDER = ("R50", "R65", "R80", "BL", "LI", "H", "V", "BD", "CL")        # supp/masks.py:35
MIX3 = ("R50", "H", "CL")                                                    # supp/masks.py:36 (dev views, mixture components)
OLD_MIXTURES = ("MXF3", "MXC3", "MXR3")                                      # supp/data.py:439
PROTOCOLS = VIEW_ORDER + OLD_MIXTURES                                        # the 12 old-data training protocols (9 specialists + 3)
H5_PROTOCOLS = ("R50", "FULL")
H5_LABELS = {"FULL": ("FULL",), "R50": ("R50__rep0", "R50__rep1", "R50__rep2")}    # rev8k/evalblock.py:269-284
OLD9_LABELS = tuple(v + "__rep0" for v in VIEW_ORDER)                       # rev8k/evalblock.py:252-255
PACKAGES = MappingProxyType({
    "H0dev": "H0 learning-rate development: R50 training on the 1,500 dev-train records, 100 epochs, seed 9101; dev_eval.json on the "
             "300 dev-val records (R50 / H / CL); the H0 rule D-0005 picks 3e-4 or 1e-3 (bench.policies.h0_lr_rule)",
    "H2": "old-data transfer matrices, first wave: 12 training protocols (9 paper views + MXF3 / MXC3 / MXR3) x seeds 1101-1103, "
          "evaluated on the nine paper views (old9)",
    "P2": "old-data transfer matrices, completion of H2 (same protocols, seeds and old9 evaluation); seeds 1104 / 1105 are the post-hoc "
          "seed extension (P2_SEED5), never in a mean",
    "H3": "external adapters on the old data (Voronoi-CNN; the original Senseiver adapter, blocked), old9",
    "H3dev": "H3 adapter learning-rate development (dev_eval.json)",
    "H5": "information control: R50 or FULL input x parameter slot hidden / supplied (h5: R50 rep 0-2, FULL)",
    "H7": "nearest-observation fill FNO (voronoi_mask_geometry input; otherwise the H2 zero-fill recipe), old9",
})
STATIC_PDES = ("poisson", "darcy", "helmholtz")                               # supp/data.py STATIC
PDE_NAMES = MappingProxyType({"ns": "navier_stokes", "rd": "reaction_diffusion"})
QUALIFIED = "qualified"
UNQUALIFIED_METHODS = MappingProxyType({("H3", "senseiver"): "H3 Senseiver (original adapter): blocked (input independence; value-use "
                                                             "gate of the standardised adapter); results kept, labelled unqualified"})
WEIGHTS_PURGED = ("navier_stokes",)
CHECKPOINT_STATUS = MappingProxyType({
    "purged": "missing_original: the old-data Navier-Stokes checkpoints were purged; the stored scores are kept (results-only)",
    "archived": "excluded-checkpoint archive (Hugging Face, not part of the public release); not loadable through pdeobs.bench",
    "none": "no checkpoint (the run did not complete)",
})
WHY_NO_TRAINING = ("Old-data training stays the campaign bridge (PI decision 7): it runs the October campaign stack (supp / rev8k on "
                   "the campaign pdeobs, registry v7, recipes.lock.json) through pdeobs.bench.adapters.campaign (bundle 'oct'; internal "
                   "receipts only). Ported here: the H0 learning-rate rule (bench.policies.h0_lr_rule, D-0005) and the old-data mixture "
                   "masks (bench.policies.old_mixture_mask). The Navier-Stokes checkpoints were purged and the other weights sit in "
                   "the excluded-checkpoint archive, so no stored old-data model can be replayed by the public package: the "
                   "stored per-record results are read as they are (tier R).")


class OldDataLayoutError(ValueError):
    """A run id or a stored file does not have the old-data layout."""


def card() -> dict[str, Any]:
    """The T02 card text of this reader (status, tiers, why no executable path, what is ported elsewhere)."""
    return {"component": COMPONENT, "tiers": "B (training: campaign bridge) + R (stored results)", "cohort": COHORT,
            "status": "results_only reader (training: bridge)", "why_no_executable_path": WHY_NO_TRAINING,
            "ported_elsewhere": {"rule:h0_lr": "pdeobs.bench.policies.h0_lr_rule", "mix:old_mxr3 / mix:old_mxf3 / mix:old_mxc3":
                                 "pdeobs.bench.policies.old_mixture_mask"},
            "checkpoints": dict(CHECKPOINT_STATUS), "packages": dict(PACKAGES), "contract": CONTRACT, "sources": dict(SOURCES)}


# ---------------------------------------------------------------------------------------------------------------- ids and labels
def parse_run_id(run_id: str) -> dict[str, Any]:
    """The fields of an old-data run id (package, pde token, method, dataset, protocol, parameter slot, noise, seed, input
    representation) or of a development id (H0dev / H3dev: package, pde, method, lr, seed). Refuses anything else."""
    parts = str(run_id).split("__")
    if parts and parts[0] in ("H0dev", "H3dev"):
        if len(parts) != 5 or not parts[3].startswith("lr") or not parts[4].startswith("s"):
            raise OldDataLayoutError(f"{run_id!r}: not a development id <package>__<pde>__<method>__lr<lr>__s<seed>")
        return {"run_id": run_id, "package": parts[0], "pde_token": parts[1], "pde": PDE_NAMES.get(parts[1], parts[1]), "method": parts[2],
                "lr": float(parts[3][2:]), "seed": int(parts[4][1:]), "development": True}
    if len(parts) != 9 or parts[0] not in ("H2", "P2", "H3", "H5", "H7") or parts[3] != "old_" + parts[1] or not parts[7].startswith("s"):
        raise OldDataLayoutError(f"{run_id!r}: not an old-data run id <package>__<pde>__<method>__old_<pde>__<protocol>__<slot>__"
                                 "<noise>__s<seed>__<representation>")
    pkg, pde_t, method, dataset, proto, slot, noise, seed, rep = parts
    if slot not in ("hidden", "supplied"):
        raise OldDataLayoutError(f"{run_id!r}: parameter slot {slot!r}")
    if proto not in PROTOCOLS + ("FULL",):
        raise OldDataLayoutError(f"{run_id!r}: protocol {proto!r} is not an old-data protocol")
    return {"run_id": run_id, "package": pkg, "pde_token": pde_t, "pde": PDE_NAMES.get(pde_t, pde_t), "method": method, "dataset": dataset,
            "protocol": proto, "parameter_slot": slot, "noise": noise, "seed": int(seed[1:]), "input_representation": rep, "development": False}


def checkpoint_status(parsed: Mapping[str, Any], completed: bool = True) -> str:
    if not completed:
        return "none"
    return "purged" if parsed["pde"] in WEIGHTS_PURGED else "archived"


def labels_of(parsed: Mapping[str, Any]) -> dict[str, Any]:
    """The labels every row of the run carries (see the module docstring for the derived ones)."""
    static = parsed["pde"] in STATIC_PDES
    perms = ["P-STAT" if static else "P-FCST"]
    status = UNQUALIFIED_METHODS.get((parsed["package"], parsed["method"]))
    method_status = "unqualified" if status else QUALIFIED
    if parsed.get("parameter_slot") == "supplied":
        perms.append("P-PARAM")
        method_status = "privileged_diagnostic"
    if parsed.get("protocol") == "FULL":
        perms.append("P-ORACLE")
        method_status = "privileged_diagnostic"
    seed = int(parsed["seed"])
    cohort = POSTHOC_COHORT if seed in (1104, 1105) else COHORT
    if parsed.get("development"):
        policy = "development:R50 (lr %g)" % parsed["lr"]
    elif parsed["protocol"] in OLD_MIXTURES:
        policy = "mixture:%s" % parsed["protocol"]
    elif parsed["protocol"] == "FULL":
        policy = "full_state"
    else:
        policy = "specialist:%s" % parsed["protocol"]
    if parsed.get("input_representation") == "voronoi_mask_geometry" and parsed.get("method") == "fno":
        policy += "+fill:nearest"
    if parsed.get("parameter_slot"):
        policy += "+parameter:%s" % parsed["parameter_slot"]
    return {"cohort": cohort, "method": parsed["method"], "method_status": method_status, "policy": policy,
            "dataset": "paper:%s" % parsed["pde"], "permissions": tuple(perms), "seed": seed,
            "note": status or ("post-hoc seed: never in a mean" if cohort == POSTHOC_COHORT else "")}


def expected_blocks(parsed: Mapping[str, Any]) -> tuple[str, tuple[str, ...]]:
    """(suite, block labels) of a run's formal evaluation: h5 for H5 (FULL, or R50 rep 0-2), old9 otherwise."""
    if parsed.get("development"):
        return "dev", MIX3
    if parsed["package"] == "H5":
        return "h5", H5_LABELS["FULL" if parsed["protocol"] == "FULL" else "R50"]
    return "old9", OLD9_LABELS


# ---------------------------------------------------------------------------------------------------------------- readers
@dataclass
class OldRun:
    """One stored old-data run: id fields, labels, run state, block states and the per-record table of its valid blocks."""

    run_id: str
    parsed: dict[str, Any]
    labels: dict[str, Any]
    state: str
    completion: dict[str, Any] = field(default_factory=dict)
    blocks: dict[str, dict[str, Any]] = field(default_factory=dict)
    table: PerRecordTable = field(default_factory=PerRecordTable)
    checkpoint: str = "none"
    failure: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "parsed": dict(self.parsed), "labels": {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.labels.items()},
                "state": self.state, "completion": dict(self.completion), "blocks": dict(self.blocks), "rows": len(self.table),
                "checkpoint": self.checkpoint, "checkpoint_note": CHECKPOINT_STATUS[self.checkpoint], "failure": self.failure}


def _rj(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as e:
        return {"_unreadable": "%s: %s" % (type(e).__name__, str(e)[:200])}


def run_state(run_dir) -> tuple[str, dict, str | None]:
    """(state, completion record, failure text): completed | failed (failed_gate or a failure.json) | incomplete | absent."""
    d = Path(run_dir)
    if not d.is_dir():
        return "absent", {}, None
    comp = _rj(d / "completion.json") or {}
    fail = _rj(d / "failure.json")
    ferr = str((fail or {}).get("error"))[:300] if fail else None
    st = comp.get("status")
    if st == "completed":
        return "completed", comp, ferr
    if st == "failed_gate" or fail is not None:
        return "failed", comp, ferr
    return "incomplete", comp, ferr


def read_run(run_dir, *, metrics: str = "rel_l2") -> OldRun:
    """One run directory: labels from the id, state from completion / failure records, every expected block's state (ok | invalid |
    missing | unreadable) and the rows of the valid blocks (bench.records.read_score_json: the stored values exactly, ids and
    regimes as stored). A failed or invalid block is kept as a state, never dropped silently; nothing is re-scored."""
    d = Path(run_dir)
    parsed = parse_run_id(d.name)
    labels = labels_of(parsed)
    state, comp, ferr = run_state(d)
    run = OldRun(run_id=d.name, parsed=parsed, labels=labels, state=state, completion=dict(comp), failure=ferr,
                 checkpoint=checkpoint_status(parsed, state == "completed"))
    if parsed["development"]:
        dev = _rj(d / "dev_eval.json")
        if dev is not None and "_unreadable" not in dev:
            run.table = dev_eval_table(d / "dev_eval.json", labels=labels, run_id=d.name)
            run.blocks = {v: {"state": "ok", "n": (dev.get("views") or {}).get(v, {}).get("n")} for v in (dev.get("views") or {})}
        return run
    suite, wanted = expected_blocks(parsed)
    fixed = {k: v for k, v in labels.items() if k in ("method", "method_status", "policy", "dataset", "permissions", "seed")}
    for lab in wanted:
        f = d / "eval" / suite / (lab + ".score.json")
        sc = _rj(f)
        if sc is None:
            run.blocks[lab] = {"state": "missing", "suite": suite}
            continue
        if "_unreadable" in sc:
            run.blocks[lab] = {"state": "unreadable", "suite": suite, "reason": sc["_unreadable"]}
            continue
        if not sc.get("valid"):
            run.blocks[lab] = {"state": "invalid", "suite": suite, "reason": sc.get("reason"), "n": sc.get("n")}
            continue
        t = read_score_json(f, run_id=d.name, view=lab, cohort=labels["cohort"], labels=fixed)
        nonfinite = sum(1 for r in t.rows if not math.isfinite(r["value"]))
        run.blocks[lab] = {"state": "ok", "suite": suite, "n": len(t), "stored_n": sc.get("n"), "stored_mean": sc.get("mean"),
                           "n_nonfinite": nonfinite, "eval_id": sc.get("eval_id")}
        run.table.rows.extend(t.rows)
    run.table.source = {"run_dir": str(d), "layout": "old-data run directory (rev8k score.json blocks)", "cohort": labels["cohort"],
                        "checkpoint": CHECKPOINT_STATUS[run.checkpoint]}
    return run


def dev_eval_table(path, *, labels: Mapping[str, Any] | None = None, run_id: str | None = None) -> PerRecordTable:
    """The per-record rows of a stored dev_eval.json (views {v: {"rows": [[id, rel_l2], ...]}}; supp/train.py:268-279), part
    dev_val; the selection score stays in :func:`read_dev_eval`."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    rid = run_id or d.get("task")
    lab = dict(labels or {})
    t = PerRecordTable(source={"path": str(path), "layout": "supp dev_eval.json", "selection_score": d.get("selection_score")})
    for v, b in (d.get("views") or {}).items():
        for sid, e in b.get("rows") or []:
            t.add(run_id=rid, cohort=lab.get("cohort", COHORT), method=lab.get("method", d.get("method")), method_status=lab.get("method_status"),
                  policy=lab.get("policy"), seed=d.get("seed"), dataset=lab.get("dataset"), part="dev_val", view=v, sample_id=str(sid),
                  metric="rel_l2", value=e, permissions=lab.get("permissions"))
    return t


def read_dev_eval(path) -> dict[str, Any]:
    """A stored H0dev / H3dev dev_eval.json: lr, seed, the per-view means and the selection score (mean over the dev views of the
    per-view mean, supp/train.py:281-283); refuses a test population."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    part = (d.get("dev_receipt") or {}).get("part")
    if part not in (None, "dev_val", "validation"):
        raise OldDataLayoutError(f"{path}: development scores on {part!r}")
    return {"task": d.get("task"), "pde": d.get("pde"), "method": d.get("method"), "lr": d.get("lr"), "seed": d.get("seed"),
            "views": {v: b.get("mean") for v, b in (d.get("views") or {}).items()}, "selection_score": d.get("selection_score"),
            "selection_rule": d.get("selection_rule")}


def h0_choice(dev_records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The H0 rule D-0005 on the stored development scores of ONE (pde, method): bench.policies.h0_lr_rule({lr: score})."""
    from .policies import h0_lr_rule
    recs = list(dev_records)
    keys = {(r.get("pde"), r.get("method")) for r in recs}
    if len(keys) != 1:
        raise OldDataLayoutError(f"h0_choice needs the development runs of one (pde, method), got {sorted(map(str, keys))}")
    return dict(h0_lr_rule({float(r["lr"]): float(r["selection_score"]) for r in recs}), pde_method=next(iter(keys)))


def read_recipe_lock(path) -> dict[tuple[str, str], float]:
    """{(pde, method): learning rate} of the frozen old-data recipe lock (registry/recipes.lock.json, key 'recipes' {"<pde>/<method>":
    {"learning_rate": ...}})."""
    d = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return {tuple(k.split("/")): float(v["learning_rate"]) for k, v in (d.get("recipes") or {}).items()}


def read_root(root, *, packages: Sequence[str] = ("H2", "P2", "H3", "H5", "H7"), run_ids: Iterable[str] | None = None) -> list[OldRun]:
    """Every old-data run under <root>/runs whose id belongs to ``packages`` (or exactly ``run_ids``), sorted by id."""
    base = Path(root) / "runs"
    if run_ids is not None:
        names = sorted(set(run_ids))
    else:
        names = sorted(p.name for p in base.iterdir() if p.is_dir() and p.name.split("__", 1)[0] in tuple(packages)) if base.is_dir() else []
    return [read_run(base / n) for n in names]


def per_record(runs: Sequence[OldRun]) -> PerRecordTable:
    """One table (schema pdeobs-per-record/1) of the valid blocks of ``runs``; cohorts stay labelled (oct_old vs oct_posthoc), so
    bench.stats refuses to pool them."""
    t = PerRecordTable(source={"layout": "old-data runs", "runs": len(runs), "cohorts": sorted({r.labels["cohort"] for r in runs})})
    for r in runs:
        t.rows.extend(r.table.rows)
    return t


def summary(runs: Sequence[OldRun]) -> dict[str, Any]:
    """Counts by package / state / checkpoint status / block state; a results census, no number re-scored."""
    from collections import Counter
    return {"runs": len(runs), "by_package": dict(Counter(r.parsed["package"] for r in runs)),
            "by_state": dict(Counter(r.state for r in runs)), "by_checkpoint": dict(Counter(r.checkpoint for r in runs)),
            "by_cohort": dict(Counter(r.labels["cohort"] for r in runs)),
            "blocks": dict(Counter(b["state"] for r in runs for b in r.blocks.values())), "rows": sum(len(r.table) for r in runs)}


__all__ = ["CHECKPOINT_STATUS", "COHORT", "COMPONENT", "CONTRACT", "H5_LABELS", "MIX3", "OLD9_LABELS", "OLD_MIXTURES", "OldDataLayoutError",
           "OldRun", "PACKAGES", "POSTHOC_COHORT", "PROTOCOLS", "SOURCES", "VIEW_ORDER", "WHY_NO_TRAINING", "card", "checkpoint_status",
           "dev_eval_table", "expected_blocks", "h0_choice", "labels_of", "parse_run_id", "per_record", "read_dev_eval", "read_recipe_lock",
           "read_root", "read_run", "run_state", "summary"]
