"""x5 training policies and choosers of the expansion cohort x5-20261110 (component T07): the STATIC-5 recipe screens and their
chooser, the formal X5S tasks, the X5F nearest-fill arms, the FORECAST-5 2-D CNO learning-rate development (H0 rule), the RINO
x5B task plan and recipe rule, and the SDIFT fc5 settings and T choice. Tier P since the campaign froze these rules (the GPU
work ended 2026-11-12; the aggregates are frozen). Every choice reads training / validation / development data only.

Sources (own code and records, read only; sha256 of the local copies at the port)::

  rex/static5.py    a2d1d23bba6b9d52a71666aa89c11b19424fe321244b5207e82b81871c904736  X5S / X5F ids and sources :316-391,
                    notes x5 / e6 :154-155, EXPECT["X5F"] :166 (reused from pdeobs.bench.analyses.x5_static5)
  rex/fc5.py        4dde357b0e4bf4995881a2f05c9b8eb34125a49f243f11e6b23a5a3f84c82bf8  run_id :264-272 (reused from
                    pdeobs.bench.forecast.control), KS CNO dev rule :766-770 (pdeobs.bench.forecast.neural1d.h0_choice)
  rex/rino_qual.py  d98d6f9d9033ca6cd567b21b4309280569c4ab44dbf057114eadd9f1d8798a7f  choose_on_validation :629-632,
                    R1 :73, ALL_DATASETS :68, X5B constants :1349-1371, x5b_tid :1839-1841, x5b_per_record_glob :1850-1852,
                    x5b_recipe :1855-1868 (constants, r6 / d2 choices and x5b_tid reused from pdeobs.bench.rino)
  rex/sdift_fc5.py  e4779d224e68c289a0daeec79b4798a895a9ef6374791b52bb3eafd612a7fd14  constants :53-77, candidates :118-121,
                    frozen selection rule :171-176, the select table :511-524, choose :371-377 (rules only: no SDIFT code)
  supp/train.py     208cb43198e4c7905464e41d8426c3330d111cd63934ab575b63c7346261d744  dev_eval / dev_curve :250-305
                    (selection_score = mean over the dev views of the per-view mean; dev_curve.json selection_score_by_epoch)
  expansion STATE.md (decision log, not hashed: it is a live log)  E-0003 / E-0004 / E-0005 / E-0006 (decisions, cont.) and the
                    01:00 / 01:2x progress entries of 2026-11-10 (the 8 CNO dev runs, the 15 screens, the chooser rule)

The cluster chooser tools ``tools/x5_choose_st5.py`` (STATIC-5) and ``tools/x5_choose_cno.py`` (FORECAST-5 CNO) are NOT on this
PC. Their rules are DERIVED here from the decisions E-0003 / E-0005 and the progress entries quoted in :data:`DERIVED_RULES`,
from rex/static5.py (the X5S ids, the notes x5 / e6) and from the stored-record layout of supp/train.py; a receipt (phase 3)
compares the derived choices with the stored formal tasks (identity.json ``v4_variant`` / ``recipe_source`` of X5S, the
learning rate of the X5 CNO runs). Points the derivation could not settle are listed in :data:`ASSUMPTIONS`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from .analyses import x5_static5 as S5
from .forecast.control import SHORT as FC5_SHORT, run_id as fc5_run_id                      # noqa: F401 (re-export)
from .policies import H0_LR_CANDIDATES, h0_lr_rule
from .rino import (D2_NAMES, DATASETS_V1, DATASETS_V2, RECIPES_V1, SETTING_KEY, X5B_PROTOCOLS, X5B_RECIPE, d2_choose,  # noqa: F401
                   r6_choose, r6_final_score, r6_shortlist, x5b_tid)
from .rules import SelectionRule, sha256_file
from .sdift import ADMISSION_LABEL as SDIFT_LABEL, X5_DEV_SEED as SDIFT_DEV_SEED, X5_DRAWS, X5_FAMILIES, X5_PRIMARY

COMPONENT = "T07"
COHORT = "x5-20261110"
CONTRACT = "pdeobs.bench.policies_x5/1"
SOURCES = MappingProxyType({
    "rex/static5.py": "a2d1d23bba6b9d52a71666aa89c11b19424fe321244b5207e82b81871c904736",
    "rex/fc5.py": "4dde357b0e4bf4995881a2f05c9b8eb34125a49f243f11e6b23a5a3f84c82bf8",
    "rex/rino_qual.py": "d98d6f9d9033ca6cd567b21b4309280569c4ab44dbf057114eadd9f1d8798a7f",
    "rex/sdift_fc5.py": "e4779d224e68c289a0daeec79b4798a895a9ef6374791b52bb3eafd612a7fd14",
    "supp/train.py": "208cb43198e4c7905464e41d8426c3330d111cd63934ab575b63c7346261d744",
})
DERIVED_RULES = MappingProxyType({
    "st5_screens": "E-0005: STATIC-5 recipe screens = top-2 union of the screened slices at 20k updates on the new setting's validation "
                   "split; RPB with MXR2_K256, dev views U256/C256, all 1,024 training records; CNO in_size / Senseiver image_size = grid "
                   "(declared adapter change)",
    "st5_runs": "STATE.md 2026-11-10 01:2x: 15 screens X5dev__<setting>__<method>__<var>__u20000 (PR ell0025, DM ell009, RPB; cno n1/m1, "
                "senseiver n1/m1/n3); chooser tools/x5_choose_st5.py (lowest validation selection_score at 20k updates; failed loses; "
                "tie n1>m1>n3) queues 36 X5S formal tasks and E2ev rpbood OOD evals",
    "x5f": "E-0006: Stage D FNO 2x2 nearest-fill arms = zero-fill task + fill_input nearest (E6 pattern), same recipe / init group / seed",
    "fc5_cno": "E-0003: FORECAST-5 CNO = CompactCNO2d rollout (the grid's cno), H0 lr rule; STATE.md 2026-11-10 01:00: 8 CNO dev "
               "X5dev__<fam>__cno__lr{3e-4,1e-3}__s9101, chooser tools/x5_choose_cno.py (H0 rule) queues 12 formal "
               "X5__<sh>__cno__...MXR3 tasks",
    "fc5_control": "E-0004: supervision control trained fresh for all five families; lr 1e-3 frozen (PF5 FNO choice in all four 2D "
                   "families), seeds paired encoder s <-> FNO s (pdeobs.bench.forecast.control)",
})
ASSUMPTIONS = (
    "st5_choose: every declared variant of a (setting, method) group must have a screen record (a missing screen raises); a screen "
    "is 'failed' when its completion status is not 'completed', a failure.json exists, or its selection score is absent / non-finite; "
    "when every screen of a group failed no recipe is chosen (status BLOCKED). The cluster tool's behaviour in these cases is not "
    "recorded on the PC; the stored campaign had 15 / 15 completed screens (no failure path was exercised).",
    "st5 selection score = dev_eval.json 'selection_score' of the terminal (20,000-update) state, which equals dev_curve.json "
    "selection_score_by_epoch['40'] (supp/train.py:281-283, 533; epochs of 500 updates).",
    "fc5 CNO development run ids use the full family name (X5dev__<family>__cno__lr<3e-4|1e-3>__s9101): STATE.md writes <fam> there "
    "and <sh> for the formal / control ids; the chooser itself reads the learning rate from dev_eval.json, never from the id.",
    "fc5_cno_choose = the H0 rule D-0005 (bench.policies.h0_lr_rule: both candidates required, the lower selection score wins, an "
    "exact tie keeps 1e-3); a failed development run is not handled by the H0 rule (it raises), as in plan8k/freeze_recipes.py.",
    "x5f_task copies the zero-fill task and changes only the id and fill_input (E-0006); fields the cluster generator may have added "
    "(e.g. queue bookkeeping) are not known here; check_x5f_task verifies the recipe / init group / seed equalities on stored tasks.",
)

# ---------------------------------------------------------------------------------------------------------------- STATIC-5 screens
ST5_METHOD_TOKEN = MappingProxyType({"CNO": "cno_classic", "Senseiver": "senseiver_v2"})
ST5_VARIANTS = MappingProxyType({"CNO": ("n1", "m1"), "Senseiver": ("n1", "m1", "n3")})
ST5_TIE_ORDER = ("n1", "m1", "n3")
ST5_SCREEN_SETTINGS = ("PR", "DM", "RPB")          # the slots with a NEW (X5S) primary in rex/static5.py:_sources
ST5_SCREEN_UPDATES = 20000
ST5_SCREEN_SEED = 9101
ST5_SCREEN_DEV_VIEWS = MappingProxyType({"V2": ("U256", "C256", "L256"), "RPB": ("U256", "C256")})
ST5_FORMAL_EPOCHS = 250
# descriptive only (the V4 variant names of configs/paper/october/recipes.yaml: V4C CNO n1, Senseiver n1 / m1, FNO n3)
ST5_VARIANT_TEXT = MappingProxyType({"n1": "training-set scalar normaliser, relative L2 loss, learning rate 1e-4",
                                     "m1": "training-set scalar normaliser, normalised MSE loss (nmse), learning rate 1e-4",
                                     "n3": "training-set scalar normaliser, relative L2 loss, learning rate 3e-4"})
ST5_CHOICES_AT_FREEZE = MappingProxyType({("PR", "CNO"): "n1", ("DM", "CNO"): "n1", ("RPB", "CNO"): "n1",
                                          ("PR", "Senseiver"): "n3", ("DM", "Senseiver"): "n3", ("RPB", "Senseiver"): "n3"})
ST5_CHOICES_SOURCE = ("the formal X5S runs' identity.json (v4_variant, recipe_source <screen>__u20000), as read by an independent "
                      "verification script of 2026-11-13 (scripts/groups/x5_static5.py); recomputed from the screens by st5_choose")


def screen_run_id(setting: str, method: str, variant: str) -> str:
    """X5dev__<pde>__<ell>__<method token>__<variant>__u20000 (STATE.md 01:2x; the setting tokens of rex/static5.py SETTINGS x5)."""
    if setting not in ST5_SCREEN_SETTINGS or variant not in ST5_VARIANTS[method]:
        raise ValueError(f"no STATIC-5 screen for ({setting}, {method}, {variant})")
    return "X5dev__%s__%s__%s__u%d" % (S5.SETTING[setting]["x5"], ST5_METHOD_TOKEN[method], variant, ST5_SCREEN_UPDATES)


def parse_screen_id(run_id: str) -> dict:
    parts = run_id.split("__")
    if len(parts) != 6 or parts[0] != "X5dev" or parts[5] != "u%d" % ST5_SCREEN_UPDATES:
        raise ValueError(f"{run_id!r} is not a STATIC-5 screen id")
    x5 = "%s__%s" % (parts[1], parts[2])
    setting = next((s["key"] for s in S5.SETTINGS if s["x5"] == x5), None)
    method = next((m for m, t in ST5_METHOD_TOKEN.items() if t == parts[3]), None)
    if setting not in ST5_SCREEN_SETTINGS or method is None or parts[4] not in ST5_VARIANTS[method]:
        raise ValueError(f"{run_id!r}: unknown screen setting / method / variant")
    return {"setting": setting, "method": method, "variant": parts[4]}


def screen_plan() -> list:
    """The 15 screens: settings PR / DM / RPB x CNO {n1, m1} + Senseiver {n1, m1, n3}, seed 9101, 20,000 updates, MXR3_K256 on V2 /
    MXR2_K256 on RPB, scored on the setting's validation split (dev views U256 / C256 / L256; RPB U256 / C256)."""
    rows = []
    for s in ST5_SCREEN_SETTINGS:
        for m in ("CNO", "Senseiver"):
            for var in ST5_VARIANTS[m]:
                rows.append({"run_id": screen_run_id(s, m, var), "setting": s, "method": m, "variant": var,
                             "protocol": S5.protocol(s, "MIX"), "seed": ST5_SCREEN_SEED, "updates": ST5_SCREEN_UPDATES,
                             "dev_views": ST5_SCREEN_DEV_VIEWS["RPB" if s == "RPB" else "V2"], "population": "validation",
                             "adapter_grid": adapter_grid(m, s)})
    return rows


def adapter_grid(method: str, setting: str) -> dict:
    """E-0005 declared adapter change: CNO in_size and Senseiver image_size = the task grid (64 on RPB, 128 on V2)."""
    grid = 64 if setting == "RPB" else 128
    key = {"CNO": "in_size", "Senseiver": "image_size"}[method]
    return {key: grid, "rule": "E-0005: %s = task grid (declared adapter change; only RPB differs from 128)" % key}


def read_screen(run_dir) -> dict:
    """One stored screen run (read only): its id fields, state and the validation selection score at 20,000 updates (dev_eval.json;
    dev_curve.json for the 5k / 10k / 15k / 20k curve). State 'completed' needs completion.json status completed, no failure.json and
    a finite selection score; anything else is 'failed' (a missing run directory raises)."""
    d = Path(run_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"{d}: no screen run directory")
    rec = dict(parse_screen_id(d.name), run_id=d.name)

    def rj(name):
        p = d / name
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    comp, fail, dev, curve, ident = (rj(n) for n in ("completion.json", "failure.json", "dev_eval.json", "dev_curve.json", "identity.json"))
    score = (dev or {}).get("selection_score")
    ok = (comp or {}).get("status") == "completed" and fail is None and score is not None and math.isfinite(float(score))
    task = (ident or {}).get("task") or {}
    rec.update(state="completed" if ok else "failed", selection_score=float(score) if score is not None else None,
               selection_rule=(dev or {}).get("selection_rule"), views={v: b.get("mean") for v, b in ((dev or {}).get("views") or {}).items()},
               population=((dev or {}).get("dev_receipt") or {}).get("part"),
               curve=(curve or {}).get("selection_score_by_epoch"), completion_status=(comp or {}).get("status"),
               failure=(fail or {}).get("error"), task_variant=task.get("v4_variant"), task_protocol=task.get("protocol"),
               checkpoint_sha256=(comp or {}).get("checkpoint_sha256"))
    if rec["population"] not in (None, "validation"):
        raise ValueError(f"{d}: the screen was scored on {rec['population']!r}, not on validation")
    return rec


def st5_choose(screens: Mapping[str, Mapping[str, Any]], method: str | None = None) -> dict:
    """The STATIC-5 chooser (E-0005; tools/x5_choose_st5.py, derived): the lowest validation selection score at 20,000 updates; a
    failed screen loses; ties n1 > m1 > n3. ``screens`` {variant: {"state", "selection_score"}} of ONE (setting, method) group.
    Returns {"chosen": variant | None, "status": "CHOSEN" | "BLOCKED (...)", "order": [...]}."""
    variants = list(screens)
    if method is not None:
        missing = [v for v in ST5_VARIANTS[method] if v not in screens]
        extra = [v for v in screens if v not in ST5_VARIANTS[method]]
        if missing or extra:
            raise ValueError(f"{method}: screens {sorted(screens)} differ from the declared variants {ST5_VARIANTS[method]}")
    unknown = [v for v in variants if v not in ST5_TIE_ORDER]
    if unknown:
        raise ValueError(f"unknown variants {unknown}; tie order {ST5_TIE_ORDER}")

    def lost(r) -> bool:
        s = r.get("selection_score")
        return r.get("state") != "completed" or s is None or not math.isfinite(float(s))

    def key(v):
        r = screens[v]
        return (math.inf if lost(r) else float(r["selection_score"]), ST5_TIE_ORDER.index(v))
    order = sorted(variants, key=key)
    if not order or lost(screens[order[0]]):
        return {"chosen": None, "status": "BLOCKED (every screen failed)", "order": order, "rule": DERIVED_RULES["st5_runs"]}
    return {"chosen": order[0], "status": "CHOSEN", "order": order,
            "scores": {v: (None if lost(screens[v]) else float(screens[v]["selection_score"])) for v in variants},
            "rule": "lowest validation selection_score at 20,000 updates; a failed run loses; ties n1 > m1 > n3 (E-0005)",
            "population": "validation"}


def st5_choose_runs(runs_dir) -> dict:
    """{(setting, method): st5_choose(...)} over the 15 screens under ``runs_dir`` (<ST5 root>/runs). Every screen of the plan must
    have a run directory."""
    groups: dict = {}
    for row in screen_plan():
        rec = read_screen(Path(runs_dir) / row["run_id"])
        groups.setdefault((row["setting"], row["method"]), {})[row["variant"]] = rec
    return {g: dict(st5_choose(v, g[1]), screens=v) for g, v in groups.items()}


def st5_formal_tasks(choices: Mapping[tuple, str]) -> list:
    """The 36 formal X5S tasks of the chosen variants: (PR, DM, RPB) x (CNO, Senseiver) x (U256, MIX) x seeds 1101-1103, run ids of
    rex/static5.py (X5S__<setting x5>__<token>__<protocol>__s<seed>), v4_variant = the chosen screen variant, recipe_source = the
    screen id, 250 epochs on all training records (9,000 V2 / 1,024 RPB)."""
    out = []
    for s in ST5_SCREEN_SETTINGS:
        for m in ("CNO", "Senseiver"):
            var = choices[(s, m)]
            if var is None:
                continue
            for pol in S5.POLICIES:
                p = S5.protocol(s, pol)
                for seed in S5.SEEDS:
                    prim, _ = S5._sources(S5.SETTING[s], m, pol, p, seed)
                    out.append({"run_id": prim["run_id"], "setting": s, "method": m, "policy": pol, "protocol": p, "seed": seed,
                                "v4_variant": var, "recipe_source": screen_run_id(s, m, var), "epochs": ST5_FORMAL_EPOCHS,
                                "n_train": 1024 if s == "RPB" else 9000, "adapter_grid": adapter_grid(m, s), "notes": ["x5"]})
    return out


def check_formal_identity(task: Mapping[str, Any], choices: Mapping[tuple, str]) -> list:
    """Differences between a stored X5S task (identity.json 'task') and the chooser: v4_variant and the recipe_source suffix."""
    rid = str(task.get("id") or task.get("run_id") or "")
    parts = rid.split("__")
    x5 = "%s__%s" % (parts[1], parts[2]) if len(parts) > 3 else ""
    setting = next((s["key"] for s in S5.SETTINGS if s["x5"] == x5), None)
    method = next((m for m, t in ST5_METHOD_TOKEN.items() if len(parts) > 3 and t == parts[3]), None)
    if (setting, method) not in choices:
        return [f"{rid}: not a formal X5S CNO / Senseiver task"]
    var = choices[(setting, method)]
    bad = []
    if task.get("v4_variant") != var:
        bad.append(f"v4_variant {task.get('v4_variant')!r} != chosen {var!r}")
    if not str(task.get("recipe_source") or "").endswith("__%s__u%d" % (var, ST5_SCREEN_UPDATES)):
        bad.append(f"recipe_source {task.get('recipe_source')!r} does not name the {var} screen")
    return bad


# ---------------------------------------------------------------------------------------------------------------- X5F nearest-fill arms
X5F_FILL = "nearest"
X5F_SAME_FIELDS = ("method", "protocol", "seed", "dataset_id", "lr", "batch_size", "epochs", "v4_norm", "v4_loss", "v4_variant",
                   "initialization_group", "init_group", "recipe", "recipe_key", "n_train", "grid", "parent_run_id")


def x5f_plan() -> list:
    """The 30 nearest-fill arms of the Stage D FNO 2x2 (E-0006): X5F__<zero-fill run id>__nearest for every setting x policy x seed,
    paired with the STATIC-5 FNO zero-fill run (rex/static5.py:381-390, via pdeobs.bench.analyses.x5_static5.plan)."""
    return [{"run_id": r["primary"]["run_id"], "zero_partner": r["zero_partner"], "setting": r["setting"], "policy": r["policy"],
             "protocol": r["protocol"], "seed": r["seed"], "fill_input": X5F_FILL, "expect": dict(r["primary"]["expect"]), "notes": ["e6"]}
            for r in S5.plan() if r["kind"] == "fno2x2"]


def x5f_task(zero_task: Mapping[str, Any]) -> dict:
    """E-0006: the zero-fill task with fill_input 'nearest' and the id X5F__<zero id>__nearest; recipe, initialisation group and seed
    unchanged (derived rule; see ASSUMPTIONS)."""
    zid = str(zero_task["id"])
    if zid.startswith("X5F__"):
        raise ValueError(f"{zid} is already a nearest-fill arm")
    if zero_task.get("fill_input") not in (None, "", "zero"):
        raise ValueError(f"{zid}: the parent is not a zero-fill task (fill_input {zero_task.get('fill_input')!r})")
    return dict(zero_task, id="X5F__%s__nearest" % zid, fill_input=X5F_FILL)


def check_x5f_task(zero_task: Mapping[str, Any], task: Mapping[str, Any]) -> list:
    """Differences between a stored X5F task and the E-0006 rule (id, fill_input, and the unchanged recipe / group / seed fields)."""
    bad = []
    if task.get("id") != "X5F__%s__nearest" % zero_task.get("id"):
        bad.append(f"id {task.get('id')!r}")
    if task.get("fill_input") != X5F_FILL:
        bad.append(f"fill_input {task.get('fill_input')!r}")
    for k in X5F_SAME_FIELDS:
        if zero_task.get(k) != task.get(k):
            bad.append(f"{k}: {zero_task.get(k)!r} -> {task.get(k)!r}")
    return bad


# ---------------------------------------------------------------------------------------------------------------- FC5 CNO development
FC5_FAMILIES_2D = ("heat", "burgers", "reaction_diffusion", "navier_stokes")
FC5_CNO_LRS = H0_LR_CANDIDATES                       # (3e-4, 1e-3), D-0005
FC5_CNO_DEV_SEED = 9101
FC5_CNO_DEV_EPOCHS = 100
FC5_CNO_DEV_VIEWS = ("R50", "H", "CL")
FC5_CNO_CHOICES_AT_FREEZE = MappingProxyType({f: 3e-4 for f in FC5_FAMILIES_2D})
FC5_CNO_CHOICES_SOURCE = ("every formal 2-D X5 CNO run's identity.json learning_rate (0.0003), as read by an independent verification "
                          "script of 2026-11-13 (scripts/groups/x5_fc5.py); recomputed from the dev runs by fc5_cno_choose")


def _lr_token(lr: float) -> str:
    return {3e-4: "3e-4", 1e-3: "1e-3"}[float(lr)]


def fc5_cno_dev_run_id(family: str, lr: float) -> str:
    """X5dev__<family>__cno__lr<3e-4|1e-3>__s9101 (STATE.md 2026-11-10 01:00; full family name, see ASSUMPTIONS)."""
    if family not in FC5_FAMILIES_2D:
        raise ValueError(f"{family}: the FORECAST-5 2-D CNO development covers {FC5_FAMILIES_2D}")
    return "X5dev__%s__cno__lr%s__s%d" % (family, _lr_token(lr), FC5_CNO_DEV_SEED)


def fc5_cno_plan() -> list:
    """8 development runs (4 families x lr {3e-4, 1e-3}, R50 training on the 1,500 development-training records, 100 epochs, seed 9101,
    scored on the 300 development-validation records on R50 / H / CL) and the 12 formal MXR3 runs X5__<sh>__cno__... of the
    chosen learning rate (rex/fc5.py:264-272)."""
    dev = [{"run_id": fc5_cno_dev_run_id(f, lr), "family": f, "lr": lr, "seed": FC5_CNO_DEV_SEED, "epochs": FC5_CNO_DEV_EPOCHS,
            "train": "R50, 1,500 development-training records", "dev_views": FC5_CNO_DEV_VIEWS, "population": "dev_val"}
           for f in FC5_FAMILIES_2D for lr in FC5_CNO_LRS]
    formal = [{"run_id": fc5_run_id("x5", f, "cno", s), "family": f, "seed": s, "protocol": "MXR3", "lr": "fc5_cno_choose(family)"}
              for f in FC5_FAMILIES_2D for s in (1101, 1102, 1103)]
    return dev + formal


def read_dev_eval(path) -> dict:
    """A stored dev_eval.json (supp/train.py:250-287): lr, seed, per-view means, selection score; refuses another population."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    part = (d.get("dev_receipt") or {}).get("part")
    if part not in (None, "validation", "dev_val"):
        raise ValueError(f"{path}: scored on {part!r}")
    return {"task": d.get("task"), "lr": d.get("lr"), "seed": d.get("seed"), "selection_score": d.get("selection_score"),
            "selection_rule": d.get("selection_rule"), "views": {v: b.get("mean") for v, b in (d.get("views") or {}).items()},
            "finite": all(bool(b.get("finite", True)) for b in (d.get("views") or {}).values()), "sha256": sha256_file(path)}


def fc5_cno_choose(scores: Mapping[float, float], family: str | None = None) -> dict:
    """E-0003: the H0 rule D-0005 on the FORECAST-5 2-D CNO development runs (bench.policies.h0_lr_rule: both candidates, the lower
    mean of the R50 / H / CL development-validation means wins, an exact tie keeps 1e-3)."""
    out = dict(h0_lr_rule(scores))
    out.update(family=family, rule_source="E-0003 (tools/x5_choose_cno.py, derived): " + out["rule"])
    return out


def fc5_cno_choose_runs(runs_dir) -> dict:
    """{family: fc5_cno_choose} from <FC5 root>/runs/X5dev__<family>__cno__lr*__s9101/dev_eval.json."""
    out = {}
    for f in FC5_FAMILIES_2D:
        recs = {lr: read_dev_eval(Path(runs_dir) / fc5_cno_dev_run_id(f, lr) / "dev_eval.json") for lr in FC5_CNO_LRS}
        for lr, r in recs.items():
            if r["lr"] is not None and abs(float(r["lr"]) - lr) > 1e-15:
                raise ValueError(f"{f}: dev run of lr {lr} records lr {r['lr']}")
        out[f] = dict(fc5_cno_choose({lr: r["selection_score"] for lr, r in recs.items()}, f), dev=recs)
    return out


# ---------------------------------------------------------------------------------------------------------------- RINO x5B
X5B_DATASETS = tuple(DATASETS_V2)                    # poisson_rough, darcy_rough, poisson_medium, darcy_medium (rex/rino_qual.py:68)
X5B_STATIC5_PROTOCOLS = ("U256", "MXR3_K256")        # the protocols STATIC-5 admits (rex/rino_qual.py:1370 comment; E-0016)
X5B_SEEDS = (1101, 1102, 1103)


def x5b_plan() -> list:
    """The 48 x5B configurations (4 V2 datasets x U256 / C256 / L256 / MXR3_K256 x 3 seeds) with their task ids and whether STATIC-5
    admits them (U256 / MXR3_K256: 24)."""
    return [{"tid": x5b_tid(ds, p, s), "dataset": ds, "setting": SETTING_KEY[ds], "protocol": p, "seed": s,
             "static5": p in X5B_STATIC5_PROTOCOLS}
            for ds in X5B_DATASETS for p in X5B_PROTOCOLS for s in X5B_SEEDS]


def x5b_identical_to_r1(ds: str, candidate: str, recipe: Mapping[str, Any]) -> bool:
    """rex/rino_qual.py:1866: the v2 recipe IS rev_rino_v1 R1 (stored v1 dictionary, q 64, lam 1e-5 on PR / DR): x5b then writes a
    reuse note instead of training."""
    r1 = RECIPES_V1["R1"]
    return bool(ds in DATASETS_V1 and candidate == "v1_stored" and int(recipe["atoms"]) == r1.atoms and float(recipe["lam"]) == r1.lam)


def x5b_recipe(ds: str, choice_d2: Mapping[str, Any], choice_r6: Mapping[str, Any]) -> dict:
    """rex/rino_qual.py:1855-1868 from the loaded choice files (choice_d2.json content, r6/<ds>/<tag>/choice_v2.json content); the
    campaign's SystemExit refusals raise ValueError here with the same reasons."""
    rc = choice_r6.get("chosen_recipe")
    if not rc:
        raise ValueError("r6 v2 of %s chose nothing" % ds)
    dd = choice_r6.get("dictionary")
    if not isinstance(dd, dict) or dd.get("candidate") != choice_d2["chosen"]:
        raise ValueError("r6 of %s was not run on the dictionary of choice_d2.json (use r6 --dict v2)" % ds)
    cand = choice_d2["chosen"]
    return {"recipe": dict(rc), "candidate": cand, "q": int(rc["atoms"]), "lam": float(rc["lam"]),
            "identical_to_rev_rino_v1_R1": x5b_identical_to_r1(ds, cand, rc)}


def x5b_per_record_glob(x5b_final_dir) -> str:
    """rex/rino_qual.py:1850-1852 with the x5b final directory (<results>/stageA_rino/x5b/<tag>/final) as an argument: the static5
    verdict pattern with {pde} {ell} {protocol} {seed}."""
    return str(Path(x5b_final_dir) / ("per_record_%s__{pde}__{ell}__RINO__{protocol}__s{seed}.csv.gz" % X5B_RECIPE))


def choose_on_validation(sweep: list, key: str = "validation") -> int:
    """Index of the setting with the lowest validation error (old metric); ties by sweep order. Test values are never read here
    (rex/rino_qual.py:629-632, the R2 antiderivative check)."""
    vals = [s[key]["mse_over_max2"] for s in sweep]
    return min(range(len(vals)), key=lambda i: (vals[i], i))


# ---------------------------------------------------------------------------------------------------------------- SDIFT fc5 (rules only)
SDIFT_FAMILIES = X5_FAMILIES                         # heat, burgers, reaction_diffusion, navier_stokes; KS = recorded gap
SDIFT_R = 48
SDIFT_OMEGA = 20
SDIFT_FTM_EPOCHS = 1000
SDIFT_GPSD_STEPS = 15001
SDIFT_HEUN = 20
SDIFT_DRAWS = tuple(range(X5_DRAWS))                 # 8 posterior draws (not seeds)
SDIFT_NB_C, SDIFT_NB_GAMMA = 0.45, 5.0
SDIFT_CANDIDATE_T = (0.5, 1.0, 2.0)                  # T <= 2: the Stage A v2 search found T >= 3 diverging
SDIFT_T_MAX = 2.0
SDIFT_E0_DIV = 2.0
SDIFT_SEEDS = (1101, 1102, 1103)
SDIFT_TRAINING = MappingProxyType({"R": SDIFT_R, "omega": SDIFT_OMEGA, "ftm_epochs": SDIFT_FTM_EPOCHS, "ftm_batch": 512, "ftm_lr": 2e-4,
                                   "gpsd_steps": SDIFT_GPSD_STEPS, "gpsd_batch": 16, "gpsd_accumulation": 2, "gpsd_lr": 2e-4,
                                   "gpsd_warmup": 5000, "time_labels": "linspace(0, 1, 4)", "ema": "omitted; raw weights, as rev_sdift_v1",
                                   "records": {"final seeds 1101-1103": "all 1,800 training records",
                                               "dev seed 9101": "the 1,500 dev-train records"},
                                   "information": "complete training frames 0-3 (disclosed)"})    # rex/sdift_fc5.py:159-165
SDIFT_SELECTION = MappingProxyType({
    "pipeline": "dev seed %d (trained on the 1,500 dev-train records)" % SDIFT_DEV_SEED, "population": "the 300 dev-val records",
    "views": list(X5_PRIMARY), "draws": list(SDIFT_DRAWS),
    "objective": "mean over R50 / H / CL of the view mean (300 records) of the mean-of-8-draws joint relative L2 "
                 "(pf5.discover.score), the kind reported as 'sdift'",
    "rule": "smallest (number of records whose mean-of-draws forecast is non-finite, summed over the three views; "
            "objective over finite records; T); written to choice.json before any test record is read"})   # rex/sdift_fc5.py:171-176


def sdift_candidates(kappa_up: float) -> dict:
    """The stable range of the Stage A v2 search (T >= 3 diverged): nb family, normalised step zeta_rel = T x kappa_up
    (rex/sdift_fc5.py:118-121)."""
    return {"T%g_nb" % t: {"R": SDIFT_R, "zeta": None, "zeta_rel": float(kappa_up) * t, "c": SDIFT_NB_C, "msg_gamma": SDIFT_NB_GAMMA,
                           "kappa_mult": t, "family": "nb", "heun": SDIFT_HEUN} for t in SDIFT_CANDIDATE_T}


def sdift_choose(table: Mapping[str, Mapping[str, Any]], cands: Mapping[str, Mapping[str, Any]]) -> str:
    """Frozen selection rule: fewest non-finite mean-of-draws records, then the objective, then the smaller T (rex/sdift_fc5.py:371-377)."""
    def key(name):
        t = table[name]
        obj = t.get("objective_finite")
        return (int(t["n_records_mean_nonfinite"]), obj if (obj is not None and math.isfinite(obj)) else math.inf, float(cands[name]["kappa_mult"]))
    return min(cands, key=key)


def sdift_dev_table(stats: Mapping[str, Mapping[str, Mapping[str, Any]]], cands: Mapping[str, Any]) -> dict:
    """The select table of rex/sdift_fc5.py:511-524 from the dev files' "stats" blocks: {candidate: {view: stats}} ->
    {candidate: {"views", "n_records_mean_nonfinite" (sum over R50 / H / CL), "objective_finite" (numpy mean of the three view means,
    None if one is None)}}."""
    import numpy as np
    table = {}
    for nm in cands:
        views, nonfin, objs = {}, 0, []
        for v in X5_PRIMARY:
            st = stats[nm][v]
            views[v] = {k: st[k] for k in ("mean_of_draws_mean", "expected_single_mean", "n_records_mean_nonfinite", "n_draws_nonfinite",
                                            "n_draws_diverged", "u0_rel_median", "r_obs_median")}
            nonfin += int(st["n_records_mean_nonfinite"])
            objs.append(st["mean_of_draws_mean"])
        obj = float(np.mean(objs)) if all(o is not None for o in objs) else None
        table[nm] = {"views": views, "n_records_mean_nonfinite": nonfin, "objective_finite": obj}
    return table


def read_sdift_dev(dev_dir, cands: Mapping[str, Any]) -> dict:
    """{candidate: {view: stats}} from <forecast5>/<family>/dev/dev_<candidate>_<view>.json (validation files; rex/sdift_fc5.py:501-504)."""
    out = {}
    for nm in cands:
        out[nm] = {}
        for v in X5_PRIMARY:
            p = Path(dev_dir) / ("dev_%s_%s.json" % (nm, v))
            js = json.loads(p.read_text(encoding="utf-8"))
            out[nm][v] = js["stats"]
    return out


def sdift_choose_family(dev_dir, kappa_up: float, stored_choice=None) -> dict:
    """The T choice of one family recomputed from its stored dev files; with ``stored_choice`` (choice.json) the stored chosen
    candidate and table must agree."""
    cands = sdift_candidates(kappa_up)
    table = sdift_dev_table(read_sdift_dev(dev_dir, cands), cands)
    chosen = sdift_choose(table, cands)
    out = {"chosen": chosen, "recipe": cands[chosen], "table": table, "rule": SDIFT_SELECTION["rule"], "population": "dev_val",
           "label": SDIFT_LABEL}
    if stored_choice is not None:
        sc = json.loads(Path(stored_choice).read_text(encoding="utf-8"))
        out["stored_chosen"] = sc.get("chosen")
        out["agrees"] = sc.get("chosen") == chosen and json.dumps(sc.get("table"), sort_keys=True) == json.dumps(table, sort_keys=True)
    return out


# ---------------------------------------------------------------------------------------------------------------- rule objects
def selection_rules() -> dict:
    """The x5 choices as declarative SelectionRule objects (population guard). The functions above are the implementations (they
    also handle the failed / non-finite candidates that SelectionRule refuses)."""
    return {
        "rule:st5_chooser": SelectionRule(key="rule:st5_chooser", candidates=ST5_TIE_ORDER, objective="validation selection_score at "
                                          "20,000 updates (mean over the screen's dev views of the per-view mean)", tie_break="first",
                                          population="validation", note="E-0005; a failed screen loses; tie order n1, m1, n3 (st5_choose)"),
        "rule:fc5_cno_h0": SelectionRule(key="rule:fc5_cno_h0", candidates=FC5_CNO_LRS, objective="mean of the R50 / H / CL dev-validation "
                                         "means after 100 epochs (seed 9101)", tie_break="prefer:0.001", population="dev_val",
                                         note="E-0003 = D-0005 (fc5_cno_choose -> bench.policies.h0_lr_rule)"),
        "rule:sdift_t": SelectionRule(key="rule:sdift_t", candidates=tuple("T%g_nb" % t for t in SDIFT_CANDIDATE_T),
                                      objective=SDIFT_SELECTION["objective"], tie_break="first", population="dev_val",
                                      note="T <= 2; fewest non-finite mean-of-draws records, then the objective, then the smaller T (sdift_choose)"),
    }


def describe() -> dict[str, Any]:
    return {"component": COMPONENT, "contract": CONTRACT, "sources": dict(SOURCES), "derived_rules": dict(DERIVED_RULES),
            "assumptions": list(ASSUMPTIONS), "screens": len(screen_plan()), "x5s_formal": 36, "x5f_arms": len(x5f_plan()),
            "fc5_cno": {"dev": 8, "formal": 12}, "x5b": len(x5b_plan()), "sdift_candidates": list(SDIFT_CANDIDATE_T),
            "choices_at_freeze": {"st5": {"%s|%s" % k: v for k, v in ST5_CHOICES_AT_FREEZE.items()}, "fc5_cno": dict(FC5_CNO_CHOICES_AT_FREEZE)}}


__all__ = ["ASSUMPTIONS", "COMPONENT", "DERIVED_RULES", "FC5_CNO_CHOICES_AT_FREEZE", "FC5_CNO_LRS", "FC5_FAMILIES_2D", "SDIFT_CANDIDATE_T",
           "SDIFT_SELECTION", "SDIFT_TRAINING", "SOURCES", "ST5_CHOICES_AT_FREEZE", "ST5_TIE_ORDER", "ST5_VARIANTS", "X5B_STATIC5_PROTOCOLS",
           "adapter_grid", "check_formal_identity", "check_x5f_task", "choose_on_validation", "d2_choose", "describe", "fc5_cno_choose",
           "fc5_cno_choose_runs", "fc5_cno_dev_run_id", "fc5_cno_plan", "fc5_run_id", "parse_screen_id", "r6_choose", "read_dev_eval",
           "read_screen", "read_sdift_dev", "screen_plan", "screen_run_id", "sdift_candidates", "sdift_choose", "sdift_choose_family",
           "sdift_dev_table", "selection_rules", "st5_choose", "st5_choose_runs", "st5_formal_tasks", "x5b_identical_to_r1", "x5b_per_record_glob",
           "x5b_plan", "x5b_recipe", "x5b_tid", "x5f_plan", "x5f_task"]
