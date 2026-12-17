"""Executable plans of the two suites that phase 2 left declared only (in the style of :mod:`pdeobs.bench.suites_p2`):

  suite:v2eval7_prefix_pass250  (component O15)  the P6 / V4P6 prefix-checkpoint evaluation: the v2eval7 blocks of the state
                                after 250 passes over the N training records (checkpoint ``prefix_pass250.pt``, saved at epoch
                                250 N / records_per_epoch of a run with a fixed optimizer horizon); same scorer, contract and
                                score layout as v2eval7, its own suite name and eval ids
                                ``<run id>__v2_test__prefix_pass250__<label>``. An :class:`~pdeobs.bench.suites_p2.EvaluationPlan`,
                                run by :func:`pdeobs.bench.suites_p2.run_plan` with the prefix state's predictor.
  suite:e5compose               (component F10)  the E5 composition (NS rough, V4-E full-input FNO): per training seed the
                                blocks ``true_full`` and ``<view>__cov`` / ``<view>__nearest`` (u0 reconstructed from the view's
                                observation, fed on the full layout U16384), eval ids
                                ``E5compose__ns__ell0025__s<seed>__v2_test__parent_last__<label>``. A privileged diagnostic:
                                every arm is a ``diag:`` key (diag:e5_compose_cov, diag:e5_compose_nearest; true_full =
                                diag:true_u0_fullstate), never a ranked method (``pdeobs.bench.stats.rank`` refuses them). An
                                :class:`E5Plan`, run by :func:`run_e5_plan` over :func:`pdeobs.bench.analyses.e125.run_e5`
                                (the one implementation of the E5 numerics; nothing of it is copied here).

Sources (own code of the October campaign, experiments/supp-20261001/code; read only; sha256 of the files read, line ranges):
  rev8k/e5compose.py  sha256 aae2910a77a4d7460de5c2917fc91095b0539df85f92789b8feaefcc9d890d29
                      REGS / RANK 22-23; the per-seed loop 143-186: parent run id 145, completion check 146-149, the copied
                      checkpoint parent_last.pt 150-155, the U16384 setup 165-167, the block list and mask definitions
                      169-173, _run_blocks 174-177 (suite e5compose, expected_n 1800, population v2_test, dataset_version),
                      the forecast summary 179; e5.json 188-191
  rev8k/evalblock.py  sha256 8442612d8adada985520dc7cb434465a561f1735612c9f2118e03ae713217983
                      _run_blocks 162-240 (checkpoint tag 182-184, contract 194-206, per-record [id, error, regime] and
                      mean_by_regime 222-227, <label>.score.json 228-232); v2_eval7 305-326 (suite / checkpoint arguments)
  supp/train.py       sha256 208cb43198e4c7905464e41d8426c3330d111cd63934ab575b63c7346261d744
                      TASK_IDENTITY_EXTRA 26, PREFIX_CKPT 28; fit_slice saves the prefix state 210-212; prefix_eval 321-338
                      (suite "v2eval7_" + the checkpoint stem); the prefix epoch 456-461 (refused unless a whole number of
                      epochs); the prefix evaluation only with formal_eval v2eval7, after the terminal one 521-526
  rev8k/evalsuite.py  sha256 b4398d35df1df54e32f088c554a771ec22a6f4e9fcb86873510d1fb6489550b3  views_of 60-99 (the
                      mask-definition base {contract, layout_owner}; neither suite is in views_of)
  task files          E5compose__ns__ell0025.json (views U256 / C256 / L256 / U1024, seeds 1101-1103; = e125.E5_VIEWS /
                      E5_SEEDS); P6__* / V4P6__* (n_train 1800 / 5400, records_per_epoch 9000, prefix_pass 250, formal_eval
                      v2eval7): 14 run groups x 3 seeds (PREFIX_RUN_GROUPS)
Plans are pure functions of identities and frozen records; nothing here trains, selects or reads a test score.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import suites_p2 as SP
from .suites_p2 import EvaluationPlan, PlanBlock, PlanError

SUITES = ("v2eval7_prefix_pass250", "e5compose")
PREFIX_PASS = 250
PREFIX_SUITE = "v2eval7_prefix_pass%d" % PREFIX_PASS
PREFIX_CKPT = "prefix_pass{}.pt"                         # supp/train.py:28
PREFIX_TAG = "__prefix_pass%d" % PREFIX_PASS             # evalblock.py:184: "__" + the checkpoint stem
# the executed prefix runs (build/bundle/tasks/<account>/{P6,V4P6}__*.json): group id + __s1101 / __s1102 / __s1103
PREFIX_RUN_GROUPS = tuple("P6__%s__ell0025__%s__MXR3_K256__N%d" % (p, m, n) for p, m in (("darcy", "fno"), ("darcy", "voronoi_cnn"), ("ns", "fno"),
                                                                                    ("ns", "voronoi_cnn"), ("poisson", "voronoi_cnn"))
                          for n in (1800, 5400)) + tuple("V4P6__%s__ell0025__fno__MXR3_K256__N%d" % (p, n) for p in ("ns", "poisson")
                                                         for n in (1800, 5400))
PREFIX_SEEDS = (1101, 1102, 1103)
E5_TAG = "__parent_last"                                 # e5compose.py:152 (parent_last.pt) -> evalblock.py:184
E5_POPULATION = "v2_test"
E5_EXPECTED_N = 1800
E5_GRID = 128
SOURCES = {"rev8k/e5compose.py": {"sha256": "aae2910a77a4d7460de5c2917fc91095b0539df85f92789b8feaefcc9d890d29", "lines": "22-23, 143-191"},
           "rev8k/evalblock.py": {"sha256": "8442612d8adada985520dc7cb434465a561f1735612c9f2118e03ae713217983", "lines": "162-240, 305-326"},
           "supp/train.py": {"sha256": "208cb43198e4c7905464e41d8426c3330d111cd63934ab575b63c7346261d744", "lines": "26, 28, 210-212, 321-338, 456-461, 521-526"},
           "rev8k/evalsuite.py": {"sha256": "b4398d35df1df54e32f088c554a771ec22a6f4e9fcb86873510d1fb6489550b3", "lines": "60-99"}}


def _e125():
    from .analyses import e125 as E
    return E


# ---------------------------------------------------------------------------------------------------------------- v2eval7_prefix_pass250
def prefix_epoch(prefix_pass: int, n_train: int, records_per_epoch: int) -> int:
    """supp/train.py:458-461: the epoch after which the prefix state is saved (prefix_pass passes over the N records with
    epochs of records_per_epoch draws); refused unless it is a whole number of epochs."""
    pe, rem = divmod(int(prefix_pass) * int(n_train), int(records_per_epoch))
    if rem:
        raise PlanError("INVALID_CONTRACT: prefix_pass x N is not a whole number of epochs")
    return int(pe)


def plan_prefix(*, dataset: str, parent_run_id: str | None = None, eval_id: str | None = None, grid: int | None = None,
                prefix_pass: int = PREFIX_PASS, n_train: int | None = None, records_per_epoch: int | None = None) -> EvaluationPlan:
    """The plan of ``suite:v2eval7_prefix_pass250`` for the run ``parent_run_id`` trained on ``dataset``: the v2eval7 blocks
    (feasible views, rep 0, mask definitions of rev8k/evalblock.py:317-318), suite name v2eval7_prefix_pass250, checkpoint
    tag __prefix_pass250, eval id = the run id (the run's own state). With ``n_train`` and ``records_per_epoch`` the plan
    records the prefix epoch."""
    if int(prefix_pass) != PREFIX_PASS:
        raise PlanError("only the prefix state after %d passes was saved and evaluated (P6 / V4P6); prefix_pass %r has no stored "
                        "evaluation" % (PREFIX_PASS, prefix_pass))
    base = SP.plan("v2eval7", dataset=dataset, parent_run_id=parent_run_id, eval_id=eval_id or parent_run_id or "bench__" + PREFIX_SUITE,
                   grid=grid, checkpoint_tag=PREFIX_TAG)
    notes = list(base.notes)
    notes.append("evaluated state: checkpoints/%s (supp/train.py:210-212, 321-338); the same passes over the N records as a 250-epoch "
                 "run with less optimizer work; its learning-rate schedule phase differs and is reported as such" % PREFIX_CKPT.format(PREFIX_PASS))
    if n_train is not None and records_per_epoch is not None:
        pe = prefix_epoch(prefix_pass, n_train, records_per_epoch)
        notes.append("prefix epoch %d = %d passes x %d records / %d records per epoch" % (pe, int(prefix_pass), int(n_train), int(records_per_epoch)))
    return replace(base, suite=PREFIX_SUITE, notes=notes,
                   source="rev8k/evalblock.py:305-326 (v2_eval7 with suite v2eval7_prefix_pass250 and the prefix checkpoint); "
                          "supp/train.py:321-338, 456-461, 521-526")


def plan_prefix_from_task(task: Mapping[str, Any]) -> EvaluationPlan:
    """The prefix plan of a campaign training task (P6__* / V4P6__*): it needs prefix_pass, records_per_epoch and n_train,
    and formal_eval v2eval7 (supp/train.py:521: the prefix state is evaluated only then)."""
    if not task.get("prefix_pass"):
        raise PlanError("the task has no prefix_pass: only the P6 / V4P6 tasks save a prefix state")
    if task.get("formal_eval") != "v2eval7":
        raise PlanError("supp/train.py:521: the prefix state is evaluated only with formal_eval v2eval7, the task has %r" % task.get("formal_eval"))
    if not task.get("records_per_epoch") or task.get("n_train") is None:
        raise PlanError("a prefix task needs records_per_epoch and n_train (supp/train.py:458)")
    ds, grid = SP.dataset_of_run(str(task["id"]))
    return plan_prefix(dataset=ds, parent_run_id=str(task["id"]), grid=int(task.get("grid") or grid), prefix_pass=int(task["prefix_pass"]),
                       n_train=int(task["n_train"]), records_per_epoch=int(task["records_per_epoch"]))


# ---------------------------------------------------------------------------------------------------------------- e5compose
@dataclass(frozen=True)
class E5Arm:
    """One E5 block: its stored label, the view the u0 is reconstructed from, the reconstruction (true | cov | nearest),
    the diagnostic key, the permission codes and the block contract's mask definition (e5compose.py:169-173)."""

    label: str
    view: str
    u0: str
    diag: str
    permissions: tuple
    mask_definition: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "view": self.view, "u0": self.u0, "diag": self.diag, "permissions": list(self.permissions),
                "mask_definition": dict(self.mask_definition), "method_status": "privileged_diagnostic", "ranked": False}


@dataclass(frozen=True)
class E5Plan:
    """The E5 composition blocks of one training seed (one evaluation id). ``reg`` is the covariance regulariser chosen on
    validation (None until chosen: the cov blocks' mask definitions carry it). Run with :func:`run_e5_plan`; an E5 plan is
    never an observation-layout plan (no ``blocks``: :func:`pdeobs.bench.suites_p2.run_plan` cannot run it)."""

    seed: int
    arms: tuple
    reg: float | None = None
    views: tuple = ()
    task_id: str = ""
    dataset: str = ""
    part: str = "test"
    population: str = E5_POPULATION
    expected_n: int = E5_EXPECTED_N
    pde: str = "navier_stokes"
    grid: int = E5_GRID
    checkpoint_tag: str = E5_TAG
    suite: str = "e5compose"
    parent_run_id: str = ""
    notes: tuple = ()
    source: str = "rev8k/e5compose.py:143-191; rev8k/evalblock.py:162-240"

    @property
    def eval_id(self) -> str:
        return "%s__s%d" % (self.task_id, int(self.seed))

    def labels(self) -> list[str]:
        return [a.label for a in self.arms]

    def block_eval_id(self, label: str) -> str:
        return "%s__%s%s__%s" % (self.eval_id, self.population, self.checkpoint_tag, label)

    def to_dict(self) -> dict[str, Any]:
        E = _e125()
        return {"schema": SP.PLAN_SCHEMA, "suite": self.suite, "kind": "e5_composition", "seed": int(self.seed), "eval_id": self.eval_id,
                "dataset": self.dataset, "part": self.part, "population": self.population, "expected_n": int(self.expected_n), "pde": self.pde,
                "grid": int(self.grid), "parent_run_id": self.parent_run_id, "checkpoint_tag": self.checkpoint_tag, "reg": self.reg,
                "views": list(self.views), "regs": list(E.E5_REGS), "rank": E.E5_RANK, "selection_views": list(E.E5_SELECTION_VIEWS),
                "selection_rule": E.E5_SELECTION_RULE, "fed_as": E.E5_FULL, "arms": [a.to_dict() for a in self.arms],
                "labels": dict(E.E5_LABELS), "rules": dict(E.E5_RULES), "notes": list(self.notes), "source": self.source}

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, default=str).encode("utf-8")).hexdigest()

    def _identity_plan(self) -> EvaluationPlan:
        """The labels / eval ids / population of the plan in the EvaluationPlan form, for the T0 identity check against a stored
        evaluation directory only (its blocks name the fed layout U16384; it is never run)."""
        E = _e125()
        return EvaluationPlan(suite=self.suite, dataset=self.dataset, source_dataset=self.dataset, part=self.part, population=self.population,
                              expected_n=int(self.expected_n), pde=self.pde, grid=int(self.grid), eval_id=self.eval_id,
                              parent_run_id=self.parent_run_id,
                              blocks=tuple(PlanBlock(a.label, E.E5_FULL, 0, mask_definition=dict(a.mask_definition)) for a in self.arms),
                              checkpoint_tag=self.checkpoint_tag, source=self.source,
                              notes=["identity check only: the E5 blocks feed a reconstructed u0 on U16384 (run_e5_plan), never these layouts"])


def plan_e5(seed: int, *, views: Sequence[str] | None = None, reg: float | None = None, task_id: str | None = None) -> E5Plan:
    """The E5 plan of one training seed of the frozen V4-E full_nuhidden FNO: block order true_full, then per view cov,
    nearest (e5compose.py:169-173); the mask definitions {"view", "u0", "fed_as", "reg"} of the block contracts. ``reg``
    must be one of the grid E5_REGS (the validation choice)."""
    E = _e125()
    vs = tuple(str(v) for v in (views or E.E5_VIEWS))
    if reg is not None and float(reg) not in [float(r) for r in E.E5_REGS]:
        raise PlanError("reg %r is not on the E5 grid %s (it is chosen on validation, e5compose.py:93-108)" % (reg, list(E.E5_REGS)))
    notes = []
    if int(seed) not in E.E5_SEEDS:
        notes.append("seed %d is not one of the executed seeds %s: new, not evaluated" % (int(seed), list(E.E5_SEEDS)))
    if vs != tuple(E.E5_VIEWS):
        notes.append("views %s differ from the executed task %s: new, not evaluated" % (list(vs), list(E.E5_VIEWS)))
    if reg is None:
        notes.append("reg not yet chosen: the cov blocks' mask definitions carry the validation choice (e125.e5_select_reg); rebuild "
                     "the plan with reg=<chosen> before comparing contracts")
    arms = [E5Arm("true_full", E.E5_FULL, "true", E.E5_ARMS["true_full"], tuple(E.E5_PERMISSIONS["true_full"]),
                  {"view": E.E5_FULL, "u0": "true"})]
    for v in vs:
        for meth in ("cov", "nearest"):
            arms.append(E5Arm("%s__%s" % (v, meth), v, meth, E.E5_ARMS[meth], tuple(E.E5_PERMISSIONS[meth]),
                              {"view": v, "u0": meth, "fed_as": E.E5_FULL, "reg": (float(reg) if reg is not None else None) if meth == "cov" else None}))
    return E5Plan(seed=int(seed), arms=tuple(arms), reg=None if reg is None else float(reg), views=vs, task_id=task_id or E.E5_TASK,
                  dataset=E.E5_DATASET, parent_run_id=E.E5_PARENT.format(seed=int(seed)), notes=tuple(notes))


def plan_e5_from_task(task: Mapping[str, Any], seed: int, *, reg: float | None = None) -> E5Plan:
    """The E5 plan of one seed of the campaign task file E5compose__ns__ell0025.json (id, views, seeds, dataset, pde)."""
    E = _e125()
    if task.get("module") not in (None, "rev8k.e5compose"):
        raise PlanError("not an E5 composition task (module %r)" % task.get("module"))
    if str(task.get("dataset_id", "v2_ns_ell0025_ref128")) != "v2_ns_ell0025_ref128" or task.get("pde", E.E5_PDE) != E.E5_PDE:
        raise PlanError("E5 is defined for NS rough (v2_ns_ell0025_ref128); the task names %r / %r" % (task.get("dataset_id"), task.get("pde")))
    seeds = [int(s) for s in task.get("seeds", E.E5_SEEDS)]
    if int(seed) not in seeds:
        raise PlanError("seed %d is not in the task's seeds %s" % (int(seed), seeds))
    return plan_e5(int(seed), views=[str(v) for v in task.get("views", E.E5_VIEWS)], reg=reg, task_id=str(task.get("id", E.E5_TASK)))


def run_e5_plan(p: E5Plan, *, data: Mapping[str, Any] | None = None, forecast: Mapping[str, Any] | None = None, per_record: str | Path | None = None,
                score_root: str | Path | None = None, e5_json: str | Path | None = None, published: Any = None) -> dict[str, Any]:
    """Run an E5 plan through :func:`pdeobs.bench.analyses.e125.run_e5` (config keys as there; ``data`` gets the plan's views,
    ``forecast`` the plan's seed) and check the result against the plan: the forecast block labels of the seed and, when the
    plan carries one, the selected reg. The arms stay privileged diagnostics (labels attached, never ranked)."""
    E = _e125()
    if not isinstance(p, E5Plan):
        raise PlanError("run_e5_plan takes an E5Plan (plan_e5 / plan_e5_from_task)")
    config: dict[str, Any] = {"analysis": "e5_compose"}
    if data is not None:
        config["data"] = dict(data, views=list(p.views))
    if forecast is not None:
        config["forecast"] = dict(forecast, seeds=[int(p.seed)])
    for k, v in (("per_record", per_record), ("score_root", score_root), ("e5_json", e5_json), ("published", published)):
        if v is not None:
            config[k] = str(v) if isinstance(v, Path) else v
    rep = E.run_e5(config)
    blocks = (rep["e5"].get("forecast") or {}).get(str(int(p.seed)))
    reg = (rep["e5"].get("selection") or {}).get("reg")
    checks = {"forecast_present": blocks is not None,
              "labels_equal": blocks is not None and sorted(blocks) == sorted(p.labels()),
              "reg_equal": p.reg is None or reg is None or float(reg) == float(p.reg)}
    return {"plan": p.to_dict(), "plan_sha256": p.sha256(), "e5": rep, "checks": checks, "pass": all(checks.values()),
            "labels": dict(E.E5_LABELS), "ranked": False}


def check_e5_against_stored(p: E5Plan, stored_dir: str | Path, *, expected_ids: Sequence[str], regime_of: Mapping[str, str] | None = None) -> dict:
    """T0 identity of an E5 plan with a stored evaluation directory (runs/E5compose__ns__ell0025__s<seed>/eval/e5compose/), no
    model: labels, eval ids <task>__s<seed>__v2_test__parent_last__<label>, the population in order, expected_n, regimes
    (:func:`pdeobs.bench.suites_p2.check_plan_against_stored`)."""
    return SP.check_plan_against_stored(p._identity_plan(), stored_dir, expected_ids=expected_ids, regime_of=regime_of)


# ---------------------------------------------------------------------------------------------------------------- dispatch
def plan(suite: str, **kw: Any):
    """``plan("v2eval7_prefix_pass250", dataset=..., parent_run_id=...)`` (an EvaluationPlan) or ``plan("e5compose", seed=1101,
    reg=...)`` (an E5Plan)."""
    k = suite.split(":", 1)[1] if suite.startswith("suite:") else suite
    k = k.strip().lower()
    if k == PREFIX_SUITE:
        return plan_prefix(**kw)
    if k == "e5compose":
        if "seed" not in kw:
            raise PlanError("an E5 plan is per training seed: plan('e5compose', seed=1101, ...)")
        seed = kw.pop("seed")
        return plan_e5(seed, **kw)
    raise PlanError("suites_p3 plans: %s (the other suites: pdeobs.bench.suites_p2.plan)" % (SUITES,))


def plan_from_task(task: Mapping[str, Any], *, seed: int | None = None, reg: float | None = None):
    """The plan of a campaign task file: a P6 / V4P6 training task (prefix suite) or the E5 composition task (with ``seed``)."""
    if task.get("module") == "rev8k.e5compose" or str(task.get("id", "")).startswith("E5compose__"):
        if seed is None:
            raise PlanError("the E5 task holds three seeds; give seed=")
        return plan_e5_from_task(task, seed, reg=reg)
    return plan_prefix_from_task(task)


def run_plan(p, predictor=None, **kw: Any) -> dict:
    """A prefix plan through :func:`pdeobs.bench.suites_p2.run_plan` (``predictor`` = the prefix state's predictor); an E5 plan
    is refused here (its blocks are not observation layouts): use :func:`run_e5_plan`."""
    if isinstance(p, E5Plan):
        raise PlanError("an E5 plan runs through run_e5_plan (u0 reconstruction from the view, the frozen full-input FNO on U16384)")
    if not isinstance(p, EvaluationPlan) or p.suite != PREFIX_SUITE:
        raise PlanError("suites_p3.run_plan runs %s plans; other suites: pdeobs.bench.suites_p2.run_plan" % PREFIX_SUITE)
    if predictor is None:
        raise PlanError("give the predictor of the prefix state (checkpoints/%s of the run)" % PREFIX_CKPT.format(PREFIX_PASS))
    return SP.run_plan(p, predictor, **kw)


def suite(key: str, *, pde: str = "poisson", grid: int = 128):
    """The declared view collection of the two suites (what :func:`pdeobs.bench.suites.suite` returns after the merge)."""
    from .suites import V2_EVAL_VIEWS, ObservationSuite, SuiteView, feasible_views
    E = _e125()
    k = key.split(":", 1)[1] if key.startswith("suite:") else key
    k = k.strip().lower()
    if k == PREFIX_SUITE:
        ok, skip = feasible_views(V2_EVAL_VIEWS, pde, grid)
        return ObservationSuite(PREFIX_SUITE, tuple(SuiteView("%s__rep0" % v, "v2:%s" % v) for v in ok), "test", SP.MASK_CONTRACT,
                                "rev8k/evalblock.py::v2_eval7 (suite v2eval7_prefix_pass250); supp/train.py::prefix_eval",
                                note="the v2eval7 views of the prefix state (checkpoint prefix_pass250.pt, eval ids <run>__v2_test__prefix_pass250__<label>)"
                                     + ("; views absent on %d^2: %s" % (grid, skip) if skip else ""))
    if k == "e5compose":
        vs = [SuiteView("true_full", "v2:%s" % E.E5_FULL)]
        for v in E.E5_VIEWS:
            vs += [SuiteView("%s__cov" % v, "v2:%s" % v), SuiteView("%s__nearest" % v, "v2:%s" % v)]
        return ObservationSuite("e5compose", tuple(vs), "test", SP.MASK_CONTRACT, "rev8k/e5compose.py:165-177",
                                note="u0 reconstructed from the view (covariance at the validation reg, or nearest fill) and fed on U16384 to the "
                                     "frozen V4-E FNO; privileged diagnostic arms (diag:e5_compose_cov, diag:e5_compose_nearest; true_full = "
                                     "diag:true_u0_fullstate), never ranked; NS rough only")
    raise PlanError("suites_p3 declares %s" % (SUITES,))


def describe() -> dict[str, Any]:
    E = _e125()
    return {"suites": list(SUITES), "prefix": {"suite": PREFIX_SUITE, "checkpoint": PREFIX_CKPT.format(PREFIX_PASS), "tag": PREFIX_TAG,
                                               "run_groups": list(PREFIX_RUN_GROUPS), "seeds": list(PREFIX_SEEDS)},
            "e5compose": {"task": E.E5_TASK, "seeds": list(E.E5_SEEDS), "views": list(E.E5_VIEWS), "tag": E5_TAG, "arms": dict(E.E5_ARMS),
                          "ranked": False}, "sources": dict(SOURCES)}


__all__ = ["E5Arm", "E5Plan", "E5_EXPECTED_N", "E5_POPULATION", "E5_TAG", "PREFIX_CKPT", "PREFIX_PASS", "PREFIX_RUN_GROUPS", "PREFIX_SEEDS",
           "PREFIX_SUITE", "PREFIX_TAG", "SOURCES", "SUITES", "check_e5_against_stored", "describe", "plan", "plan_e5", "plan_e5_from_task",
           "plan_from_task", "plan_prefix", "plan_prefix_from_task", "prefix_epoch", "run_e5_plan", "run_plan", "suite"]
