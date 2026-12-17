"""Evaluation plans: the declared suites of :mod:`pdeobs.bench.suites` made executable (component O15; the O06 / O07 /
O08 / O09 suites n5nested, n3geom, n2noise / x5noise, n4shift and the x5 suites of the expansion).

A plan is the exact work list of one evaluation task of the campaign: the evaluated record set (the parent's own slice,
or for n4shift the test split of the other construction), its population (test / confirm / ood), the expected record
count, and per block the stored block label, the layout (protocol, replicate), the noise (level, realization, seed rule,
the frozen s_train of the EVALUATED slice), the mask and noise definitions written into the block contract. Running a
plan builds target-free inputs (:func:`pdeobs.bench.inputs.inputs`), predicts (:func:`pdeobs.bench.methods.predict`),
scores with ``rev8k_strict_v1`` (float64 targets, the October arithmetic) and writes the campaign's ``<label>.score.json``
layout (per-record ``[id, error, regime]``, ``mean_by_regime``, the E2 data-consistency split on valid static clean
blocks), so a stored block can be compared record by record.

Sources (own code, read only; file:line of <workspace>/PDE-OBS/experiments/supp-20261001/code and .../expansion-20261110/code):
  rev8k/evalsuite.py:24-29         N2_LEVELS, N2_VIEWS, N3_VIEWS, N5_K (bench.suites, unchanged)
  rev8k/evalsuite.py:32-38         n2_noise_fn: sd = level x s_train, seed h64("n2_test_noise", pde, record, view, level, rep)
  rev8k/evalsuite.py:60-99         views_of: labels, layouts, mask and noise definitions of n2noise / n3geom / n4shift /
                                   n7confirm / rpbood / n5nested
  rev8k/evalsuite.py:136-166       the evaluated slice (test_dataset_id for n4shift), the population, s_train of the
                                   evaluated slice, expected_n = v2_expected
  rev8k/evalblock.py:74-135        dc_metrics, strict_score (the public pdeobs.revision.dc / scoring are the same code)
  rev8k/evalblock.py:162-240       _run_blocks: eval_id, contract keys, per-record [id, error, regime], mean_by_regime, the dc
                                   split only for valid static clean blocks, summary.json
  rev8k/evalblock.py:305-376       v2_eval7 (feasible views), v2_full1, v2_noise (the P7 test rule)
  rex/x5suite.py:53-97             views_x5: declared views of frozen_rpb_geometry.json, s_train must equal the declared value
  rex/stageD.py:225-232, 556, 712-771, 789-827   x5 view lists, task ids X5Dev__<suite>__<model>, the geometry freeze and
                                   the noise declaration
Nothing here trains, selects or reads a test score before the plan is fixed; plans are pure functions of identities and
frozen records, and :meth:`EvaluationPlan.sha256` names a plan before it runs.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .catalog import Unavailable
from .keys import BenchKeyError

PLAN_SCHEMA = "pdeobs-bench-plan/1"
SCORER_VERSION = "rev8k-strict-v1"
MASK_CONTRACT = "pdeobs.rev8k.v2.masks/1"
STATIC = ("poisson", "darcy", "helmholtz")
# rev8k/evalblock.py:23
STORED_T = {"heat": 0.25, "reaction_diffusion": 0.8, "burgers": 0.35, "navier_stokes": 0.4}
# rev8k/evalsuite.py:165 (population names of the block contracts)
POPULATION = {"test": "v2_test", "confirm": "v2_confirm", "ood": "rpb_ood"}
# the executed construction shift pairs (campaign task files N4ev__*: test_dataset_id ell009 <-> ell0025 of the same PDE)
N4_SHIFT = {"ell009": "ell0025", "ell0025": "ell009"}
EVAL_PREFIX = {"n2noise": "N2ev", "n3geom": "N3ev", "n4shift": "N4ev", "n5nested": "N5ev", "x5nested": "X5Dev", "x5geom": "X5Dev",
               "x5noise": "X5Dev", "x5eval7": "X5Dev"}
OWN_STATE = ("v2eval7", "v2full1", "v2noise14")          # scored on the run's own terminal checkpoint by default
PLANNED = ("v2eval7", "v2noise14", "n2noise", "n3geom", "n4shift", "n5nested", "n7confirm", "rpbood", "v2full1", "x5nested",
           "x5geom", "x5noise", "x5eval7")
N2_DRAW = "per (record, view, level, realization), paired across methods"
P7_DRAW = "per (record, view, level), paired across models"
X5_DRAW = "per (record, view, level, realization), paired across methods (n2_test_noise)"
NOISE_KIND = "gaussian on visible input values only"


class PlanError(ValueError):
    """A plan that cannot be built from the given records (missing frozen record, mismatched declaration, ...)."""


@dataclass(frozen=True)
class PlanBlock:
    """One evaluation block: the stored label, the layout and the noise (None = clean)."""

    label: str
    proto: str
    rep: int = 0
    noise_level: float | None = None
    noise_rep: int = 0
    noise_rule: str = "n2"
    mask_definition: Mapping[str, Any] = field(default_factory=dict)
    noise_definition: Any = "clean"

    @property
    def clean(self) -> bool:
        return self.noise_level is None

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "proto": self.proto, "rep": int(self.rep), "noise_level": self.noise_level, "noise_rep": int(self.noise_rep),
                "noise_rule": self.noise_rule, "mask_definition": dict(self.mask_definition),
                "noise_definition": self.noise_definition if isinstance(self.noise_definition, str) else dict(self.noise_definition)}


@dataclass
class EvaluationPlan:
    suite: str
    dataset: str
    source_dataset: str
    part: str
    population: str
    expected_n: int
    pde: str
    grid: int
    eval_id: str
    parent_run_id: str | None
    blocks: tuple[PlanBlock, ...]
    checkpoint_tag: str = ""
    s_train: float | None = None
    noise_record: dict | None = None
    frozen: dict | None = None
    source: str = ""
    notes: list = field(default_factory=list)

    def labels(self) -> list[str]:
        return [b.label for b in self.blocks]

    def to_dict(self) -> dict[str, Any]:
        return {"schema": PLAN_SCHEMA, "suite": self.suite, "dataset": self.dataset, "source_dataset": self.source_dataset, "part": self.part,
                "population": self.population, "expected_n": int(self.expected_n), "pde": self.pde, "grid": int(self.grid),
                "eval_id": self.eval_id, "parent_run_id": self.parent_run_id, "checkpoint_tag": self.checkpoint_tag, "s_train": self.s_train,
                "noise_record": self.noise_record, "frozen": self.frozen, "source": self.source, "notes": list(self.notes),
                "blocks": [b.to_dict() for b in self.blocks]}

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, default=str).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------------------------------------------- identities
def dataset_parts(key: str) -> tuple[str, str, str]:
    """(namespace, pde family name, ell code) of a bench V2 / RPB dataset key."""
    from .keys import split_key
    ns, label = split_key(key)
    if ns == "rpb":
        return "rpb", "poisson", "rpb"
    if ns != "v2":
        raise BenchKeyError(f"{key!r}: evaluation plans run on V2 / RPB record sets (v2:<pde>_<ell>_ref128, rpb:poisson_rpb_ref128)")
    parts = label.split("_")
    return "v2", {"ns": "navier_stokes"}.get(parts[0], parts[0]), parts[1]


def dataset_id_of(key: str) -> str:
    ns, pde, ell = dataset_parts(key)
    return "v2_poisson_rpb_ref128" if ns == "rpb" else f"v2_{'ns' if pde == 'navier_stokes' else pde}_{ell}_ref128"


def dataset_of_run(run_id: str) -> tuple[str, int]:
    """(bench dataset key, grid) of a campaign run id <cohort>__<key>__<ell>__<method>__...__s<seed> (``__g<N>`` = N8 grid)."""
    p = str(run_id).split("__")
    if len(p) < 5:
        raise BenchKeyError(f"{run_id!r} is not a campaign run id")
    key, ell = p[1], p[2]
    grid = 128
    for tok in p[4:-1]:
        if tok.startswith("g") and tok[1:].isdigit():
            grid = int(tok[1:])
    if ell == "rpb":
        return "rpb:poisson_rpb_ref128", 64
    return f"v2:{key}_{ell}_ref128", grid


def expected_records(key: str, part: str) -> int:
    """supp.data.v2_expected: records per split (V2: 600 x 3 regimes test, 200 x 3 confirm; RPB: 256 test / ood)."""
    from ..revision.data import v2_layout
    counts, regimes = v2_layout(dataset_id_of(key))
    if part not in counts:
        raise PlanError(f"{key} has no {part!r} population")
    return int(counts[part]) * len(regimes)


def default_eval_id(suite: str, parent_run_id: str | None) -> str:
    if parent_run_id is None:
        return f"bench__{suite}"
    if suite in OWN_STATE:
        return str(parent_run_id)
    if suite == "n7confirm":
        return f"N7ev__{parent_run_id}"
    if suite == "rpbood":
        return f"RPBood__{parent_run_id}"
    return f"{EVAL_PREFIX[suite]}__{suite}__{parent_run_id}"


# ---------------------------------------------------------------------------------------------------------------- frozen records
def load_noise_record(record: str | Path | Mapping[str, Any] | None) -> dict | None:
    """The frozen s_train record of the evaluated slice (``<root>/config/v2_noise_scale/<dataset_id>.json``), read by
    :func:`pdeobs.bench.noise.read_noise_scale` (refuses a missing / invalid record) or given as a dict."""
    if record is None:
        return None
    if isinstance(record, Mapping):
        rec = dict(record)
        s = rec.get("s_train")
        if not (isinstance(s, (int, float)) and s > 0 and np.isfinite(s)):
            raise PlanError("invalid s_train in the noise record")
        return rec
    from .noise import read_noise_scale
    return read_noise_scale(record)


def load_frozen_geometry(path: str | Path) -> dict:
    """frozen_rpb_geometry.json of rex.stageD freeze, with its file sha256 (the block contracts carry it)."""
    p = Path(path)
    raw = p.read_bytes()
    rec = json.loads(raw.decode("utf-8"))
    if rec.get("kind") != "frozen_rpb_geometry":
        raise PlanError(f"{p}: not a frozen_rpb_geometry record")
    return {"record": rec, "path": str(p), "sha256": hashlib.sha256(raw).hexdigest()}


def check_x5_views(suite: str, frozen: Mapping[str, Any], pde: str = "poisson", grid: int = 64) -> list:
    """The declared x5 views of the frozen record, refused unless they equal bench.suites.x5_views (receipt R01 / S2)."""
    from .suites import x5_views
    rec = frozen["record"] if "record" in frozen else frozen
    stored = list(rec["views"][suite])
    policy = (rec.get("geometry") or {}).get("gj3_policy", "drop_if_bin_capped")
    mine = x5_views(pde, grid, policy)[suite]
    if stored != mine:
        raise PlanError(f"{suite}: the frozen views differ from bench.suites.x5_views ({len(stored)} vs {len(mine)} views)")
    return stored


# ---------------------------------------------------------------------------------------------------------------- plans
def plan(suite: str, *, dataset: str, parent_run_id: str | None = None, eval_id: str | None = None, test_dataset: str | None = None,
         noise_record: str | Path | Mapping[str, Any] | None = None, noise_declaration: str | Path | Mapping[str, Any] | None = None,
         frozen_geometry: str | Path | Mapping[str, Any] | None = None, views: Sequence[tuple[str, int]] | None = None,
         grid: int | None = None, checkpoint_tag: str | None = None) -> EvaluationPlan:
    """The evaluation plan of one suite for a model trained on ``dataset`` (a bench V2 / RPB key).

    n2noise / v2noise14 / x5noise need ``noise_record``: the frozen s_train record of the EVALUATED slice; x5noise also the
    ``noise_declaration`` (frozen_noise_scale_<setting>.json), whose s_train must be equal. n4shift evaluates the test split
    of ``test_dataset`` (default: the other construction of N4_SHIFT). n7confirm / rpbood take the (protocol, rep) views of
    the evaluation task file. The x5 suites take their views from ``frozen_geometry`` (frozen_rpb_geometry.json) and
    refuse views that differ from bench.suites.x5_views."""
    from .suites import N2_LEVELS, N2_VIEWS, N3_VIEWS, N5_K, P7_TEST_LEVELS, REPS, RPB_EVAL7, V2_EVAL_VIEWS, feasible_views
    k = suite.split(":", 1)[1] if suite.startswith("suite:") else suite
    k = k.strip().lower()
    if k not in PLANNED:
        if k in ("old9", "h5", "pf5_primary", "pf5_supplementary", "real4", "rino30", "ks_primary", "ks_supplementary"):
            raise Unavailable(f"suite {k}: an evaluation plan exists for the V2 / RPB suites {PLANNED}; {k} runs through its own interface "
                              "(paper views: pdeobs.api; PIV: pdeobs.measurements; RINO / KS: phase-2 ports)")
        raise PlanError(f"unknown suite {suite!r}; plans: {PLANNED}")
    ns, pde, ell = dataset_parts(dataset)
    native = 64 if ns == "rpb" else 128
    n = int(grid or native)
    static = pde in STATIC
    source_dataset = dataset
    evaluated = dataset
    part = "test"
    base = {"contract": MASK_CONTRACT, "layout_owner": "parent"}
    notes: list[str] = []
    blocks: list[PlanBlock] = []
    rec = load_noise_record(noise_record)
    s_train = None if rec is None else float(rec["s_train"])
    frozen_meta = None
    source = "rev8k/evalsuite.py::views_of"
    if k in ("n2noise", "v2noise14", "x5noise") and rec is None:
        raise PlanError(f"{k} needs the frozen s_train record of the evaluated slice (config/v2_noise_scale/<dataset_id>.json)")
    if k == "v2eval7":
        ok, skip = feasible_views(V2_EVAL_VIEWS, pde, n)
        blocks = [PlanBlock(f"{v}__rep0", v, 0, mask_definition={"view": v, "contract": MASK_CONTRACT, "replica": 0, "layout_owner": "parent"})
                  for v in ok]
        if skip:
            notes.append(f"views absent on the {n}^2 grid: {skip}")
        source = "rev8k/evalblock.py:305-326 (v2_eval7)"
    elif k == "v2noise14":
        for v in V2_EVAL_VIEWS:
            for lev in P7_TEST_LEVELS:
                nd = {"kind": NOISE_KIND, "sd_over_s_train": lev, "s_train": s_train, "sd": lev * s_train, "s_train_record": rec.get("record_sha256"),
                      "draw": P7_DRAW, "hidden_fill": "no target values"}
                blocks.append(PlanBlock(f"{v}__rep0__noise{lev}", v, 0, float(lev), 0, "p7",
                                        {"view": v, "contract": MASK_CONTRACT, "replica": 0, "layout_owner": "parent"}, nd))
        source = "rev8k/evalblock.py:348-376 (v2_noise)"
    elif k == "n2noise":
        for v in N2_VIEWS:
            for lev in N2_LEVELS:
                for rep in (0, 1, 2):
                    nd = {"kind": NOISE_KIND, "sd_over_s_train": lev, "s_train": s_train, "sd": lev * s_train, "realization": rep, "draw": N2_DRAW}
                    blocks.append(PlanBlock(f"{v}__noise{lev}__q{rep}", v, 0, float(lev), rep, "n2", dict(base, view=v, replica=0), nd))
    elif k == "n3geom":
        for label, proto in N3_VIEWS:
            blocks.append(PlanBlock(label, proto, 0, mask_definition=dict(base, view=proto, replica=0,
                                                                          layout_owner="grid (shared by every parent)" if proto != "U256" else "parent")))
    elif k == "n4shift":
        if ns != "v2" or not static:
            raise PlanError("n4shift is defined for the static V2 slices (construction shift ell009 <-> ell0025)")
        if test_dataset is None:
            if ell not in N4_SHIFT:
                raise PlanError(f"no executed construction shift from {ell}; pass test_dataset")
            test_dataset = f"v2:{pde}_{N4_SHIFT[ell]}_ref128"
        tns, tpde, tell = dataset_parts(test_dataset)
        if tpde != pde or tns != "v2":
            raise PlanError("INVALID_CONTRACT: the evaluated slice must belong to the parent's PDE")
        evaluated = test_dataset
        shift = f"{dataset_id_of(dataset)} -> {dataset_id_of(test_dataset)}"
        blocks = [PlanBlock(f"{v}__rep0", v, 0, mask_definition=dict(base, view=v, replica=0, construction_shift=shift)) for v in N2_VIEWS]
        notes.append("source-trained weights and normaliser (the checkpoint carries it); no target-side adjustment")
    elif k == "n5nested":
        blocks = [PlanBlock(f"U{kk}__q{rep}", f"U{kk}", rep, mask_definition=dict(base, view=f"U{kk}", replica=rep,
                                                                                    nested="prefix of the per-parent U ordering"))
                  for kk in N5_K for rep in REPS]
    elif k in ("n7confirm", "rpbood"):
        if views is None:
            raise PlanError(f"{k}: give the (protocol, rep) views of the evaluation task file")
        part = "confirm" if k == "n7confirm" else "ood"
        if k == "rpbood" and ns != "rpb":
            raise PlanError("rpbood evaluates the RPB out-of-distribution split")
        if k == "n7confirm" and ns != "v2":
            raise PlanError("n7confirm evaluates the sealed V2 confirmation parents")
        popn = POPULATION[part]
        blocks = [PlanBlock(f"{p}__q{int(r)}", p, int(r), mask_definition=dict(base, view=p, replica=int(r), population=popn)) for p, r in views]
    elif k == "v2full1":
        full = "U16384"
        blocks = [PlanBlock(f"{full}__rep0", full, 0, mask_definition={"view": full, "contract": MASK_CONTRACT, "replica": 0,
                                                                        "layout_owner": "parent", "meaning": "all cells observed"})]
        source = "rev8k/evalblock.py:329-345 (v2_full1)"
    else:                                                              # x5nested / x5geom / x5noise / x5eval7
        source = "rex/x5suite.py:53-97 (views_x5); rex/stageD.py:225-232 (x5_suite_views)"
        if k == "x5eval7":
            names = RPB_EVAL7 if n == 64 else V2_EVAL_VIEWS
            specs = [{"label": "%s__rep0" % v, "proto": v, "layout_rep": 0} for v in names]
        else:
            if frozen_geometry is None:
                raise PlanError(f"x5 suite {k} needs frozen_rpb_geometry.json (rex.stageD freeze)")
            fz = frozen_geometry if isinstance(frozen_geometry, Mapping) and "record" in frozen_geometry else (
                {"record": dict(frozen_geometry), "path": None, "sha256": None} if isinstance(frozen_geometry, Mapping) else load_frozen_geometry(frozen_geometry))
            specs = check_x5_views(k, fz, pde, n)
            frozen_meta = {"path": fz.get("path"), "sha256": fz.get("sha256")}
        xbase = {"contract": MASK_CONTRACT, "layout_owner": "parent", "x5_suite": k, "x5_frozen_sha256": None if frozen_meta is None else frozen_meta["sha256"]}
        if k == "x5noise":
            if noise_declaration is None:
                raise PlanError("x5noise needs the noise declaration frozen_noise_scale_<setting>.json")
            decl = dict(noise_declaration) if isinstance(noise_declaration, Mapping) else json.loads(Path(noise_declaration).read_text(encoding="utf-8"))
            if float(decl["s_train"]) != s_train:
                raise PlanError("X5_NOISE_SCALE: root record s_train %r differs from the declared %r" % (s_train, decl["s_train"]))
        for spec in specs:
            label, proto, rep = spec["label"], spec["proto"], int(spec.get("layout_rep", 0))
            md = dict(xbase, view=proto, replica=rep)
            if spec.get("nested"):
                md["nested"] = "prefix of the per-parent U ordering"
            if spec.get("grid_layout"):
                md["layout_owner"] = "grid (shared by every parent)"
            lev = spec.get("noise_level")
            if lev:
                lev, q = float(lev), int(spec["noise_rep"])
                nd = {"kind": NOISE_KIND, "sd_over_s_train": lev, "s_train": s_train, "sd": lev * s_train, "realization": q, "draw": X5_DRAW}
                blocks.append(PlanBlock(label, proto, 0, lev, q, "n2", md, nd))
            else:
                blocks.append(PlanBlock(label, proto, rep, mask_definition=md))
    expected = expected_records(evaluated, part)
    tag = checkpoint_tag if checkpoint_tag is not None else ("" if k in OWN_STATE else "__parent_last")
    return EvaluationPlan(suite=k, dataset=evaluated, source_dataset=source_dataset, part=part, population=POPULATION.get(part, "v2_test"),
                          expected_n=expected, pde=pde, grid=n, eval_id=eval_id or default_eval_id(k, parent_run_id), parent_run_id=parent_run_id,
                          blocks=tuple(blocks), checkpoint_tag=tag, s_train=s_train,
                          noise_record=None if rec is None else {k2: rec.get(k2) for k2 in ("s_train", "file", "file_sha256", "record_sha256",
                                                                                            "train_ids_sha256", "n_values", "n_records")},
                          frozen=frozen_meta, source=source, notes=notes)


def plan_from_task(task: Mapping[str, Any], *, noise_record=None, noise_declaration=None, frozen_geometry=None) -> EvaluationPlan:
    """The plan of a campaign evaluation task file (N2ev / N3ev / N4ev / N5ev / N7ev / RPBood / X5Dev / P7nev ...): suite,
    parent run, evaluated slice, views and eval id as the task states them. The parent's slice comes from its run id. An
    evaluation-only task scores the parent's copied checkpoint, so its block ids carry the tag ``__parent_last``
    (rev8k/evalsuite.py:127-128, rev8k/evalnoise.py:37-38 -> rev8k/evalblock.py:182-184)."""
    suite = str(task["suite"]) if task.get("suite") else ("v2noise14" if task.get("module") == "rev8k.evalnoise" else None)
    if suite is None:
        raise PlanError("the task names no suite")
    parent = str(task["parent_run_id"])
    ds, grid = dataset_of_run(parent)
    test_ds = None
    if task.get("test_dataset_id"):
        tid = str(task["test_dataset_id"])
        test_ds = "rpb:poisson_rpb_ref128" if "_rpb_" in tid else "v2:" + tid[len("v2_"):]
    views = [(str(p), int(r)) for p, r in task["views"]] if task.get("views") else None
    if task.get("x5_views") and frozen_geometry is None and suite != "x5eval7":
        frozen_geometry = {"record": {"kind": "frozen_rpb_geometry", "views": {suite: list(task["x5_views"])}}, "path": (task.get("x5_frozen") or {}).get("path"),
                           "sha256": (task.get("x5_frozen") or {}).get("sha256")}
    if suite == "x5noise" and noise_declaration is None and task.get("x5_s_train_declared") is not None:
        noise_declaration = {"s_train": float(task["x5_s_train_declared"])}
    # rev8k/evalnoise.py:51 hands the PARENT's task to evalblock.v2_noise, whose block ids are f"{task['id']}__..." (evalblock.py:184):
    # the blocks of an evaluation-only noise task (P7nev / V4P7nev) are named after the parent run (stored, e.g.
    # P4__...__s1103__v2_test__parent_last__C1024__rep0__noise0.01). rev8k/evalsuite.py passes dict(etask, id=task["id"]): every
    # other evaluation task names its blocks after itself.
    eid = parent if task.get("module") == "rev8k.evalnoise" else str(task["id"])
    return plan(suite, dataset=ds, parent_run_id=parent, eval_id=eid, test_dataset=test_ds, noise_record=noise_record,
                noise_declaration=noise_declaration, frozen_geometry=frozen_geometry, views=views, grid=grid, checkpoint_tag="__parent_last")


def plan_from_eval_id(eval_id: str, *, noise_record=None, noise_declaration=None, frozen_geometry=None) -> EvaluationPlan:
    """The plan of a stored evaluation id <prefix>__<suite>__<parent run id> (N2ev / N3ev / N4ev / N5ev / E2ev / E6ev /
    X5Dev): the suite and the parent come from the id; n4shift evaluates the other construction of N4_SHIFT. Suites whose
    views live only in the task file (n7confirm, rpbood) need :func:`plan_from_task`."""
    p = str(eval_id).split("__")
    if len(p) < 3 or p[1] not in PLANNED or p[1] in ("n7confirm", "rpbood"):
        raise PlanError(f"{eval_id!r}: not <prefix>__<suite>__<parent> of a suite with a fixed view list (n7confirm / rpbood views "
                        "live in the task file: plan_from_task(<queue/tasks/<eval id>.json>))")
    suite, parent = p[1], "__".join(p[2:])
    ds, grid = dataset_of_run(parent)
    return plan(suite, dataset=ds, parent_run_id=parent, eval_id=eval_id, noise_record=noise_record, noise_declaration=noise_declaration,
                frozen_geometry=frozen_geometry, grid=grid, checkpoint_tag="__parent_last")


def check_plan_against_stored(p: EvaluationPlan, stored_dir: str | Path, *, expected_ids: Sequence[str],
                              regime_of: Mapping[str, str] | None = None) -> dict:
    """T0 identity of a plan with a stored evaluation directory (``runs/<eval id>/eval/<suite>/``), no model needed: the
    stored block labels equal the plan's; every stored score file names the eval id ``<eval id>__<population><tag>__<label>``,
    holds the planned population exactly once in the planned order (the sorted record ids) and, when stored, the regimes."""
    d = Path(stored_dir)
    stored = sorted(x.name[:-len(".score.json")] for x in d.glob("*.score.json"))
    out = {"labels_equal": sorted(p.labels()) == stored, "missing_blocks": sorted(set(p.labels()) - set(stored)),
           "extra_blocks": sorted(set(stored) - set(p.labels())), "blocks": {}}
    exp = [str(i) for i in expected_ids]
    for label in sorted(set(stored) & set(p.labels())):
        sj = json.loads((d / f"{label}.score.json").read_text(encoding="utf-8"))
        r = {"eval_id_equal": sj.get("eval_id") == f"{p.eval_id}__{p.population}{p.checkpoint_tag}__{label}", "valid": bool(sj.get("valid"))}
        if sj.get("valid"):
            ids = [str(e[0]) for e in sj.get("per_record") or []]
            r["ids_equal"] = ids == exp
            r["expected_n_equal"] = int(sj.get("expected_n", -1)) == len(exp) == p.expected_n
            if regime_of is not None and sj["per_record"] and len(sj["per_record"][0]) == 3:
                r["regimes_equal"] = all(str(e[2]) == str(regime_of.get(str(e[0]))) for e in sj["per_record"])
        r["pass"] = all(v for k, v in r.items() if k != "valid")
        out["blocks"][label] = r
    out["pass"] = out["labels_equal"] and all(b["pass"] for b in out["blocks"].values())
    return out


# ---------------------------------------------------------------------------------------------------------------- execution
def dc_summary(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, ids: Sequence[str]) -> dict:
    """rev8k/evalblock.py:74-101 (dc_metrics) through pdeobs.revision.dc.dc_split (the same operations): summaries and the
    per-record [id, obs, hid, hid_rel]."""
    from ..revision.dc import dc_split
    d = dc_split(pred, target, mask)
    m = np.asarray(mask).reshape(len(ids), -1) > 0.5
    return {"dc": {"mean": {"raw": float(d["raw"].mean()), "obs": float(d["obs"].mean()), "hid": float(d["hid"].mean()), "hid_rel": float(d["hid_rel"].mean())},
                   "median": {"raw": float(np.median(d["raw"])), "hid": float(np.median(d["hid"])), "hid_rel": float(np.median(d["hid_rel"]))},
                   "observed_fraction": float(m.mean())},
            "per_record_dc": [[i, float(a), float(b), float(c)] for i, a, b, c in zip(ids, d["obs"], d["hid"], d["hid_rel"])]}


def block_score(report, block: PlanBlock, p: EvaluationPlan, *, prediction, targets, available, expected: Sequence[str],
                regime_of: Mapping[str, str], contract: Mapping[str, Any]) -> dict:
    """The campaign's ``<label>.score.json`` content (rev8k/evalblock.py:216-230) of one scored block."""
    if report.status == "valid":
        res = {"scorer_version": SCORER_VERSION, "expected_n": len(expected), "valid": True, "n": int(report.n)}
        res.update({k: report.summaries["error"][k] for k in ("mean", "median", "p90", "max")})
        pr = [[i, float(report.per_record[i]["error"])] for i in expected]
        if "mean_per_horizon" in report.summaries:
            res["mean_per_horizon"] = report.summaries["mean_per_horizon"]
        if p.pde in STATIC and block.clean:
            pi = {i: k for k, i in enumerate(prediction.ids)}
            ti = {i: k for k, i in enumerate(targets.ids)}
            order_p = [pi[i] for i in expected]
            pv = np.asarray(prediction.values)[order_p]
            tv = np.asarray(targets.values)[[ti[i] for i in expected]].astype(np.float64)
            mv = np.asarray(available)[order_p]
            res.update(dc_summary(pv, tv, mv, expected))
        res["per_record"] = [[i, e, regime_of.get(i)] for i, e in pr]
        by: dict[str, list] = {}
        for i, e, g in res["per_record"]:
            by.setdefault(g, []).append(e)
        res["mean_by_regime"] = {g: float(np.mean(v)) for g, v in sorted(by.items(), key=lambda kv: str(kv[0]))}
    else:
        res = dict(report.summaries.get("detail") or {}, scorer_version=SCORER_VERSION, expected_n=len(expected), valid=False, reason=report.reason)
    res.update(eval_id=contract["eval_id"], prediction_file_sha256=None,
               contract_sha256=hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest())
    return res


def run_plan(p: EvaluationPlan, predictor, *, root: str | Path | None = None, records=None, out: str | Path | None = None,
             checkpoint_sha256: str | None = None, input_representation: str = "zero_mask_geometry",
             information_permissions: str = "partial observation of the target field; regime parameters hidden",
             labels: Mapping[str, Any] | None = None, allow_partial: bool = False, repo_root: str | Path | None = None) -> dict:
    """Run a plan: target-free inputs per block, ``predict``, ``score`` (rev8k_strict_v1, float64 targets), the stored
    score layout. ``records`` (a bench record set of ``p.dataset`` / ``p.part``) skips the data load. With ``out`` (a new
    or empty directory) every block is written once as ``<out>/eval/<suite>/<label>.score.json`` with ``summary.json``.
    Returns {"summary": summary.json content, "scores": {label: score json}, "per_record": PerRecordTable}."""
    from ..revision.contracts import LOGICAL, ids_sha256
    from .data import dataset as load_dataset
    from .evaluate import score
    from .inputs import inputs as make_inputs, targets as make_targets
    from .methods import predict
    from .observe import NoiseSpec, PerturbationSpec, observation
    from .records import PerRecordTable
    from .rules import write_once_json
    t0 = time.time()
    if records is None:
        if root is None:
            raise PlanError("give the data root (or the record set)")
        native = 64 if p.dataset.startswith("rpb:") else 128
        records = load_dataset(p.dataset, root=root, part=p.part, grid=None if p.grid == native else p.grid, repo_root=repo_root)
    if records.key != p.dataset or records.part != p.part:
        raise PlanError(f"the record set is {records.key}/{records.part}, the plan evaluates {p.dataset}/{p.part}")
    expected = [str(i) for i in records.ids]
    if len(set(expected)) != len(expected):
        raise PlanError("repeated record identities in the evaluated population")
    if len(expected) != p.expected_n and not allow_partial:
        raise PlanError(f"{len(expected)} records, the population has {p.expected_n} (allow_partial is for smoke tests only)")
    out_dir = None
    if out is not None:
        out_dir = Path(out) / "eval" / p.suite
        if out_dir.exists() and any(out_dir.iterdir()):
            raise FileExistsError(f"{out_dir} is not empty; evaluation blocks are written once")
    regime = records.regime_of
    tg = make_targets(records)
    static = p.pde in STATIC
    receipt = records.receipt
    from ..revision import V2_DATA_CONTRACT
    view_dir = receipt.get("view", records.key)
    dataset_version = f"pdeobs rev8k V2 {view_dir} ({V2_DATA_CONTRACT}; {p.part} ids sha256 {str(receipt.get('sample_ids_sha256', ''))[:16]})"
    lab = dict(labels or {})
    table = PerRecordTable(source={"plan": p.sha256(), "suite": p.suite, "eval_id": p.eval_id})
    scores, blocks, contracts = {}, {}, {}
    for b in p.blocks:
        b0 = time.time()
        op = observation(f"v2:{b.proto}", rep=b.rep)
        pert = None
        if not b.clean:
            pert = PerturbationSpec(noise=NoiseSpec(level=float(b.noise_level), realization=int(b.noise_rep), rule=b.noise_rule, s_train=p.s_train,
                                                    scale_record=(p.noise_record or {}).get("file_sha256")))
        inp = make_inputs(records, op, perturbation=pert)
        pred = predict(predictor, inp)
        rep = score(pred, tg, scorer="rev8k_strict_v1", expected_ids=expected, labels=lab)
        masks = np.asarray(inp.available, dtype=bool)
        contract = {"eval_id": f"{p.eval_id}__{p.population}{p.checkpoint_tag}__{b.label}", "run_id": p.eval_id,
                    "checkpoint_sha256": checkpoint_sha256, "dataset_version": dataset_version, "population": p.population,
                    "ordered_test_ids_hash": ids_sha256(expected), "expected_N": len(expected),
                    "task": "recovery" if static else "rollout3", "target_frames": [] if static else [1, 2, 3],
                    "physical_times": [] if static else [h * STORED_T[p.pde] / 14 for h in (1, 2, 3)],
                    "mask_definition": dict(b.mask_definition), "mask_sha256": hashlib.sha256(np.packbits(masks).tobytes()).hexdigest(),
                    "noise_definition": b.noise_definition if isinstance(b.noise_definition, str) else dict(b.noise_definition),
                    "input_representation": input_representation, "information_permissions": information_permissions,
                    "predicted_shape": list(np.asarray(pred.values).shape), "predicted_layout": "channels-last (bench)",
                    "scorer_version": SCORER_VERSION, "pde_key": LOGICAL[p.pde], "plan_sha256": p.sha256()}
        sj = block_score(rep, b, p, prediction=pred, targets=tg, available=masks, expected=expected, regime_of=regime, contract=contract)
        sj["seconds"] = round(time.time() - b0, 2)
        scores[b.label] = sj
        contracts[b.label] = contract
        blocks[b.label] = {k: sj.get(k) for k in ("valid", "reason", "n", "mean", "median", "p90", "max", "mean_per_horizon", "mean_by_regime", "dc")}
        if rep.status == "valid":
            for i, e, g in sj["per_record"]:
                table.add(run_id=p.eval_id, cohort=lab.get("cohort"), method=lab.get("method") or pred.predictor.get("name"),
                          method_status=lab.get("method_status") or pred.predictor.get("method_status"),
                          permissions=tuple(lab.get("permissions") or pred.predictor.get("permissions") or ()), policy=lab.get("policy"),
                          seed=lab.get("seed"), dataset=p.dataset, part=p.part, view=b.label, sample_id=i, regime=g, metric="rel_l2", value=e)
        if out_dir is not None:
            write_once_json(out_dir / f"{b.label}.score.json", sj)
    summary = {"run_id": p.eval_id, "suite": p.suite, "checkpoint_sha256": checkpoint_sha256, "blocks": blocks,
               "all_valid": all(v["valid"] for v in blocks.values()), "eval_seconds": round(time.time() - t0, 1), "device": "cpu",
               "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "plan": p.to_dict(), "plan_sha256": p.sha256(),
               "predictor": predictor.describe() if hasattr(predictor, "describe") else str(predictor)}
    if out_dir is not None:
        write_once_json(out_dir / "summary.json", summary)
    return {"summary": summary, "scores": scores, "contracts": contracts, "per_record": table}


def compare_with_stored(scores: Mapping[str, Mapping[str, Any]], stored_dir: str | Path, *, tol: float = 1e-12) -> dict:
    """Block-by-block comparison of a run's score files with the stored ``<label>.score.json`` of the campaign
    (``eval/<suite>/``): identical id order and valid flag; per record |e_bench - e_stored| / max(1, |e_stored|) <= tol;
    the block means within the same bound. Missing stored blocks are reported, never skipped silently."""
    out, worst, ok = {}, 0.0, True
    for label, sj in scores.items():
        path = Path(stored_dir) / f"{label}.score.json"
        if not path.exists():
            out[label] = {"status": "stored block absent", "path": str(path)}
            ok = False
            continue
        st = json.loads(path.read_text(encoding="utf-8"))
        r = {"valid_equal": bool(st.get("valid")) == bool(sj.get("valid"))}
        if st.get("valid") and sj.get("valid"):
            a = [(e[0], float(e[1])) for e in sj["per_record"]]
            b = [(e[0], float(e[1])) for e in st["per_record"]]
            r["ids_equal"] = [x for x, _ in a] == [x for x, _ in b]
            d = [abs(x - y) / max(1.0, abs(y)) for (_, x), (_, y) in zip(a, b)]
            r["max_scaled_diff"] = max(d) if d else 0.0
            r["mean_scaled_diff"] = abs(float(sj["mean"]) - float(st["mean"])) / max(1.0, abs(float(st["mean"])))
            r["pass"] = bool(r["valid_equal"] and r["ids_equal"] and r["max_scaled_diff"] <= tol and r["mean_scaled_diff"] <= tol)
            worst = max(worst, r["max_scaled_diff"], r["mean_scaled_diff"])
        else:
            r["pass"] = r["valid_equal"]
        ok = ok and r["pass"]
        out[label] = r
    return {"blocks": out, "pass": ok, "max_scaled_diff": worst, "tolerance": tol}


__all__ = ["EVAL_PREFIX", "EvaluationPlan", "N4_SHIFT", "PLANNED", "PLAN_SCHEMA", "POPULATION", "PlanBlock", "PlanError", "STORED_T",
           "block_score", "check_plan_against_stored", "check_x5_views", "compare_with_stored", "dataset_id_of", "dataset_of_run",
           "dataset_parts", "dc_summary", "default_eval_id", "expected_records", "load_frozen_geometry", "load_noise_record", "plan",
           "plan_from_eval_id", "plan_from_task", "run_plan"]
