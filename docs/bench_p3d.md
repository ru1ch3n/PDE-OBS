# `pdeobs.bench` part p3d: x5 choosers, the x5 study aggregations and the October old-data results

This part adds three components that were campaign bridges in phase 2:

| Component | Module | Tier now | What it serves |
|---|---|---|---|
| T07 x5 policies and choosers | `bench.policies_x5` | P (the campaign froze the rules) | STATIC-5 screens and chooser, formal X5S tasks, X5F arms, FC5 2-D CNO H0 rule, RINO x5B plan and recipe rule, SDIFT fc5 T choice |
| A13 study aggregations | `bench.analyses.x5` (+ `x5_static5`, `x5_fc5`, `x5_real5`) | P (the aggregates are frozen) | STATIC-5 coverage and named comparisons, FORECAST-5 slots and tables, REAL-5 N1-N6 |
| T02 October old-data H-blocks | `bench.results_oct_old` | B (training) + R (results) | reader of the stored H0 / H2 / P2 / H3 / H5 / H7 per-record results with labels |

Every module is a verbatim port of own campaign code (same arithmetic, constants, seeds, defaults and tie rules). The module
docstrings name each source file, its SHA-256 and the line ranges. Where the port differs, the docstring lists the difference;
no difference changes a status, a choice, a number or an order. All receipts are planned (`receipt_status: planned (phase-3
cluster checks)`): no number produced through this part is yet a verified replay of a stored result.

## x5 policies and choosers (T07)

```python
from pdeobs.bench import policies_x5 as T
T.screen_plan()                                   # 15 screens: PR / DM / RPB x CNO {n1, m1} + Senseiver {n1, m1, n3}
T.st5_choose({"n1": {"state": "completed", "selection_score": 0.21}, "m1": {...}}, "CNO")   # {"chosen": "n1", ...}
T.st5_choose_runs(ST5_ROOT / "runs")              # every (setting, method) group from the stored screens
T.st5_formal_tasks(choices)                       # the 36 X5S tasks (run ids of STATIC-5, v4_variant, recipe_source)
T.x5f_plan(); T.x5f_task(zero_fill_task)          # the 30 nearest-fill arms (E-0006)
T.fc5_cno_choose({3e-4: s1, 1e-3: s2})            # the H0 rule D-0005 (bench.policies.h0_lr_rule)
T.x5b_plan(); T.x5b_recipe(ds, choice_d2, choice_r6)        # RINO x5B: 48 configurations, the recipe and R1-identity rules
T.sdift_choose_family(DEV_DIR, kappa_up, stored_choice)     # SDIFT fc5: T in {0.5, 1, 2}, dev-val only
```

| Rule | Population | Definition |
|---|---|---|
| STATIC-5 chooser (`rule:st5_chooser`) | validation | the lowest validation `selection_score` after 20,000 updates (the mean over the screen's dev views of the per-view mean); a failed screen loses; ties n1 > m1 > n3. CNO `in_size` and Senseiver `image_size` = the task grid (64 on RPB) |
| X5F arms (`policy:x5f_nearest_fill`) | (training) | the zero-fill FNO task with `fill_input: nearest`; recipe, initialisation group and seed unchanged |
| FC5 2-D CNO (`rule:fc5_cno_h0`) | dev_val | both learning rates 3e-4 / 1e-3 trained (R50, 1,500 development records, 100 epochs, seed 9101); the lower mean of the R50 / H / CL development means wins; an exact tie keeps 1e-3 |
| RINO x5B (`rule:x5b_recipe`) | validation | the v2 recipe = the r6 choice on the d2 dictionary; a configuration identical to rev_rino_v1 R1 is reused, not retrained |
| SDIFT fc5 (`rule:sdift_t`) | dev_val | fewest records with a non-finite mean-of-draws forecast, then the mean over R50 / H / CL of the view means, then the smaller T |

**Derived rules.** The cluster chooser tools (`tools/x5_choose_st5.py`, `tools/x5_choose_cno.py`) were not available where this
part was written. Their rules are derived from the campaign decisions E-0003 / E-0005, from `rex/static5.py` and from the stored
record layout (`policies_x5.DERIVED_RULES`). `policies_x5.ASSUMPTIONS` lists the points the derivation could not settle, for
example what happens when every screen of a group fails. The phase-3 receipt checks the derived choices against the stored
formal runs. At the freeze the formal runs used CNO n1 and Senseiver n3 on PR / DM / RPB, and lr 3e-4 for the 2-D CNO in all
four families.

## Study aggregations STATIC-5 / FORECAST-5 / REAL-5 (A13)

```python
from pdeobs import bench as B
from pdeobs.bench.analyses import x5_static5 as S5
roots = S5.Roots.from_env()                                    # or S5.Roots(oct_root=..., st5_root=..., ...)
rec = S5.coverage(roots); S5.write_coverage(rec, "new_dir/coverage")
res = S5.aggregate(roots, coverage_path="new_dir/coverage/coverage.json"); S5.write_aggregate(res, "new_dir/aggregate")
S5.recompute_named(AGG_DIR, COVERAGE_JSON, FROZEN_JSON, adapted_json={"RINO": ADAPTED_JSON})   # the R04 STATIC-5 part
B.analyze("forecast5", {"step": "aggregate", "results_root": REX, "pf5_results": PF5, "rescore_dirs": [...], "out_dir": "new"})
B.analyze("real5", {"step": "aggregate", "frozen": F, "nets_root": N, "classical_dir": C, "support_json": S, "verdict": V})
```

STATIC-5 (`x5_static5`, port of `rex/static5.py`):
- **Slots.** 180 coverage rows: 150 slots (5 settings x 5 methods x U256 / mixture x seeds 1101-1103) and the 30 X5F arms.
- **Statuses.** REUSE / REUSE-WITH-CAVEAT / UNQUALIFIED (October and follow-up runs keep their inventory class); NEW-X5S (a new
  run in a terminal state, failures kept); PENDING; MISSING; and ADAPTATION-ADMITTED for the RINO slots admitted by the PI
  (E-0016), never counted as qualified.
- **Freeze before read.** Before `frozen_static5_named.json` exists, no score file of a new run is opened (presence only).
  `aggregate` refuses without the frozen file and refuses a different bootstrap B / seed or prespecified pairs.
  `check_frozen_named` compares a stored frozen file with the code's 1,140 comparisons.
- **Comparisons.** 1,140 frozen named comparisons (MIXvsU256 190, vsCOV 380, PAIR 380, FNO2x2 190). Per parent d = sum(coef x
  seed-mean error); the regime-stratified parent bootstrap (V2) or plain bootstrap (RPB), B 10,000, seed 20261110, through
  `pdeobs.revision.stats.ParentResamples`. The admitted RINO family adds 196 comparisons in its own file, never pooled.
- **Writes.** Coverage and aggregate tables are returned and written only into a new directory.

FORECAST-5 (`x5_fc5`, port of the aggregation steps of `rex/fc5.py`):
- **Slots.** 75 method slots (5 families x hybrid / FNO / DeepONet / CNO-family / SDIFT x 3 seeds) and 15 control slots:
  EXISTS / NEW / MISSING with the reason, or ADAPTATION-ADMITTED for SDIFT (E-0019).
- **Comparisons.** Every method minus the hybrid on the same records, joint and per horizon, with `bench.stats.pf5_paired` (B
  10,000, seed 20261109, regime strata in 2-D, one stratum for KS).
- **Checks.** The crosscheck of the stored campaign joints and the reuse check of the pf5 Table 1 rows; the frozen rule files
  `frozen_aggregate.json` / `frozen_aggregate_adapted.json` must hold the code's rule text. `ks_collect` is the KS collect step
  (never run in the campaign: the KS CNO gate failed, E-0010).

REAL-5 (`x5_real5`, port of the aggregation of `rex/real5.py`):
- **Comparisons.** N1-N6 expand to 130 paired comparisons on the physical-run bootstrap (B 2,000, seed 0).
- **Tables.** Cells with their 95 % intervals; 120 coverage rows (the 20 RINO-PIV rows stay MISSING).
- **Reuse.** The XW256 rule and the REAL-5 classical references are in `pdeobs.measurements.regions` (part A).

Roots are arguments or environment variables, never the campaign defaults. Paths recorded inside stored files (coverage rows,
admission records, the REAL-5 frozen inputs) are absolute cluster paths; `remap={recorded prefix: local prefix}` rewrites them.

## October old-data H-blocks (T02)

```python
from pdeobs.bench import results_oct_old as O
runs = O.read_root(OCT_ROOT)            # H2 / P2 / H3 / H5 / H7 run directories
t = O.per_record(runs)                  # pdeobs-per-record/1, one row per (run, block, record)
O.summary(runs); O.card()
O.h0_choice([O.read_dev_eval(p) for p in dev_files])   # the H0 rule on stored development scores
```

The reader returns the stored per-record values exactly as stored (old9: nine paper views; h5: R50 rep 0-2 or FULL;
`dev_eval.json` of H0dev / H3dev). Failed runs and invalid or missing blocks stay as states, nothing is re-scored. Labels on
every row:

| Label | Values |
|---|---|
| cohort | `oct_old` (seeds 1101-1103); `oct_posthoc` (seed extension 1104 / 1105, never in a mean) |
| permissions | P-STAT (static families) / P-FCST (rollouts); + P-PARAM (supplied parameter slot); + P-ORACLE (FULL input) |
| method status | qualified; privileged_diagnostic (H5 supplied / FULL); unqualified (H3 Senseiver, the blocked original adapter) |
| checkpoint | purged (Navier-Stokes: results kept, weights missing); excluded-checkpoint archive (other runs); none (not completed) |

There is no executable training path. By PI decision 7 old-data training stays the campaign bridge (`bench.adapters.campaign`,
bundle `oct`, internal). The H0 rule and the old-data mixture masks are the part-A ports in `bench.policies`.

## Status of part p3d

- Cards: T07 and A13 become tier P, status `bench`; T02 becomes status `results_only` (tier B for training, a results reader).
  The new registry keys are `policy:x5f_nearest_fill` and `rule:x5b_recipe`. `rule:st5_chooser`, `rule:sdift_t`,
  `rule:fc5_cno_h0`, `analysis:static5`, `analysis:forecast5` and `analysis:real5` become `bench`.
- Command line (`python -m pdeobs.bench`):
  - `x5 choose-st5 | choose-fc5-cno | choose-sdift`
  - `x5 static5-coverage | static5-aggregate | static5-recompute`
  - `x5 fc5-aggregate`
  - `x5 real5-aggregate`
  - `oct-old`
- Not ported:
  - the one-time campaign actions `static5 admit` and `fc5 admit` (the bench reads and checks their records);
  - the REAL-5 evaluation steps (`eval-nets`, `classical`: part A and the bridge) and the RINO-PIV gate;
  - the FC5 GPU / CPU training and evaluation steps (part B: `bench.forecast`);
  - the cluster scheduler (I06).
- Receipts: `reproduce/bench/receipts_p3d.md` (the STATIC-5 part of R04, the FC5 parts of R11, the A13 aggregates, the T07
  choices, the T02 reader as part of R03).
- Tests: `tests/test_bench_p3d_*.py`. They are synthetic, plus data tests that skip without these variables (skips are not passes):

| Variable | Used by |
|---|---|
| `PDEOBS_REX_CODE` + `PDEOBS_REBUTTAL_CODE` | the rex rules and designs in a separate process |
| `PDEOBS_BENCH_ST5_ROOT` | stored screens and formal X5S runs |
| `PDEOBS_BENCH_FC5_ROOT` | stored FC5 CNO development and formal runs |
| `PDEOBS_BENCH_REX_RESULTS` | stored frozen files, final coverage, SDIFT dev files |
| `PDEOBS_BENCH_P3D_HEAVY=1` | the full R04 STATIC-5 recompute (minutes of CPU) |
| `PDEOBS_BENCH_OCT_ROOT` | stored old-data runs |

The STATIC-5 steps also read `PDEOBS_BENCH_OCT_IMPORT`, `PDEOBS_BENCH_REB_RESULTS`, `PDEOBS_BENCH_REB_ROOT`, and FORECAST-5
reads `PDEOBS_PF5_RESULTS`.
