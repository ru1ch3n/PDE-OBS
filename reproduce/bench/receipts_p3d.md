# Receipts of part p3d (T02, T07, A13): plan

Status: **planned (phase-3 cluster checks)**. Nothing below has run yet. Every receipt follows the protocol of the API design
(section 3.8):
1. Freeze the plan first with `bench.freeze(kind="replay_plan", ...)`.
2. Replay through `pdeobs.bench` only.
3. Compare every record present on either side.
4. Report the maxima.
5. Run the negative controls.
6. Write a write-once receipt into a new directory.
7. Scrub hostnames, accounts and absolute paths (`bench.rules.scrub`) from any copy that may become public.

The aggregates are frozen (the GPU work ended 2026-11-12), so these receipts read stored files only. They need no GPU and
train nothing.

Roots (placeholders; set the environment variables of `docs/bench_p3d.md`):

| Placeholder | Meaning |
|---|---|
| `$REX` | expansion results root (`PDEOBS_BENCH_REX_RESULTS`): `static5/`, `fc5/`, `real5/`, `stageA_rino/`, `stageA_sdift/` |
| `$OCT` / `$IMP` | October campaign root and its read-only import copy (`PDEOBS_BENCH_OCT_ROOT`, `PDEOBS_BENCH_OCT_IMPORT`) |
| `$ST5` | STATIC-5 training root after the merge-back (`PDEOBS_BENCH_ST5_ROOT`) |
| `$FC5` | FORECAST-5 training root (`PDEOBS_BENCH_FC5_ROOT`) |
| `$REBR` / `$REB` | follow-up results (`rev_rino_v1/`, `rev_real_v1/`) and follow-up root (`assets/`) |
| `$PF5` | five-family results (`PDEOBS_PF5_RESULTS`) |
| `$INP` | the copied FORECAST-5 inputs (`rescore_old9/`, `compose2d/`) |
| `$OUT` | a NEW output directory |

`PY` is the CPU interpreter of the receipt job. `--remap OLD=NEW` is needed only where the stored paths differ from the paths
of the job.

## 1. R04, STATIC-5 part: named comparisons recomputed from the stored per-record export

| Item | Plan |
|---|---|
| Replayed vs stored | `x5_static5.recompute_named` on `$REX/static5/aggregate/20261113T032817Z_adm1/per_record/*.csv.gz` (the export holds every arm, seed, view and classical vector the comparisons use) vs `named.csv` (1,140 rows) and `named_adapted.csv` (196 rows) of the same aggregate |
| Inputs held fixed | the frozen file `static5/frozen_static5_named.json` (checked against the code: 1,140 ids, terms, B 10,000, seed 20261110, pairs); the adapted file `frozen_static5_named_adapted_rino.json`; the coverage `static5/coverage/20261113T032816Z_postadmit/coverage.json` (arm statuses and failed seeds) |
| Sample | all 1,336 comparisons |
| Class | T1 exact: identical statuses and withheld reasons; numeric fields \|diff\| <= 1e-12 (the export stores repr() of float64, so identical inputs give identical floats); recorded counts 874 computed + 266 withheld (base), 196 adapted |
| Negative control | a copy of the export with one FNO U256 value x 1.01 must fail (`passed: false`); a frozen file with one changed term must be refused |
| Device / cost | CPU, 1 job, 4 CPUs, 8 GB; about 1,336 resample gathers of 10,000 x 1,800: 5-10 min (INFERRED) |

```
$PY -m pdeobs.bench x5 static5-recompute --aggregate $REX/static5/aggregate/20261113T032817Z_adm1 \
    --coverage $REX/static5/coverage/20261113T032816Z_postadmit/coverage.json --frozen $REX/static5/frozen_static5_named.json \
    --adapted RINO=$REX/static5/frozen_static5_named_adapted_rino.json --out $OUT/r04_static5.json
PDEOBS_BENCH_REX_RESULTS=$REX PDEOBS_BENCH_P3D_HEAVY=1 $PY -m pytest -q -p no:cacheprovider tests/test_bench_p3d_static5.py
```

## 2. A13 STATIC-5: coverage and aggregate replayed from the stored runs

| Item | Plan |
|---|---|
| Replayed vs stored | `x5_static5.coverage` + `aggregate` over `$OCT`, `$IMP`, `$ST5`, `$REBR`, `$REX` vs `coverage/20261113T032816Z_postadmit` and `aggregate/20261113T032817Z_adm1` |
| Compared | coverage rows: slot id, status, run_state, run_id, ckpt_check, receipt_check, v2eval7 / OOD presence and validity, queue state, admission columns (utc / code / env excluded); aggregate tables: cells.csv, cells_seedmean.csv, classical.csv, named.csv, named_adapted.csv, failures.csv, flags.csv and the per_record files row by row; aggregate.json counts, populations (n, ids sha256, regime counts), known pathologies |
| Recorded values | coverage REUSE 48, REUSE-WITH-CAVEAT 36, ADAPTATION-ADMITTED 24, NEW-X5S 66, MISSING 6; blocks 1,266; classical vectors 152; failures 6 training_failed + 32 pathology flags |
| Class | T0 (statuses, ids, counts, digests of the checkpoints and score files); T1 exact for every number |
| Negative control | a coverage file older than the admission record must be refused; a changed verdict file must be refused (`admissions`) |
| Device / cost | CPU, 4 CPUs, 16 GB; coverage about 5 min (sha256 of ~160 checkpoints), aggregate 3-15 min (the campaign's run took 170 s) |

```
$PY -m pdeobs.bench x5 static5-coverage --oct-root $OCT --oct-import $IMP --st5-root $ST5 --reb-results $REBR --results $REX --out $OUT/cov
$PY -m pdeobs.bench x5 static5-aggregate --oct-root $OCT --oct-import $IMP --st5-root $ST5 --reb-results $REBR --results $REX --reb-root $REB \
    --coverage $OUT/cov/coverage.json --crosscheck --out $OUT/agg
```
A plain `diff` of the CSV tables against the stored aggregate is the comparison. The JSON files are compared without their
utc / code / env fields.

## 3. R11, FORECAST-5 parts: the aggregate replayed from the stored inputs

| Item | Plan |
|---|---|
| Replayed vs stored | `x5_fc5.aggregate` on the pf5 per-record export (`$PF5/aggregate_per_record/per_record_scores.csv.gz`), the pf5 per-family horizon files, `$INP/rescore_old9/*`, `$INP/compose2d/*`, `$REX/fc5` (ks_cno, compose_ks), `$REX/stageA_sdift/forecast5` and the admission record, vs `$REX/fc5/aggregate/x5final_adm_20261112` |
| Compared | table_main.csv, table_horizons.csv, table_seeds.csv, table_extra_pairs.csv, coverage_75.csv, coverage_control.csv, per_record_fc5.csv.gz; aggregate.json coverage / crosscheck / reuse_check |
| Recorded values | coverage EXISTS 45, NEW 12, ADAPTATION-ADMITTED 15, MISSING 3 (KS CNO, E-0010); crosscheck 43,200 compared / 0 mismatches; reuse check 1,025 / 0 |
| Frozen rules | `fc5/frozen/frozen_aggregate.json` and `frozen_aggregate_adapted.json` hold the code's rule text (`x5_fc5.require_frozen`); the admission's verdict and rule digests are re-hashed |
| Class | T1 exact (the same pf5 bootstrap loop through `bench.stats.pf5_paired`, B 10,000, seed 20261109); T0 for the coverage and counts |
| Negative control | a repeated SDIFT record must be refused; a changed rule file must be refused |
| Device / cost | CPU, 4 CPUs, 8 GB, 2-6 min |

```
$PY -m pdeobs.bench x5 fc5-aggregate --results $REX --pf5-results $PF5 --rescore-dir $INP/rescore_old9 --compose2d-dir $INP/compose2d \
    --out $OUT/fc5
```
The KS parts of R11 (FNO1d / DeepONet1d / CNO1d and `compose_ks`) belong to part B (`bench.forecast`). This receipt only
checks the aggregation over their stored outputs.

## 4. A13 REAL-5: the aggregate replayed from the stored per-record files

| Item | Plan |
|---|---|
| Replayed vs stored | `x5_real5.aggregate` with `$REX/real5/frozen_xw256.json`, `$REX/real5/x5-20261110/nets`, `$REX/real5/x5-20261110/classical/main`, the REAL store's `support.json` and the Stage A RINO verdict, vs `$REX/real5/x5-20261110/aggregate/main` |
| Compared | cells.csv (632 cells), comparisons.csv (130), coverage.csv (120), analysis.json (cells and comparisons) |
| Frozen rule | `x5_real5.check_frozen_named`: the stored N1-N6 equal the code's, B 2,000, seed 0 |
| Class | T1 exact (physical-run bootstrap, `pdeobs.revision.stats.ParentResamples`, B 2,000, seed 0) |
| Negative control | a network folder scored under another frozen file must be refused |
| Device / cost | CPU, 1 CPU, 4 GB, under 1 min |

```
$PY -m pdeobs.bench x5 real5-aggregate --frozen $REX/real5/frozen_xw256.json --nets $REX/real5/x5-20261110/nets \
    --classical $REX/real5/x5-20261110/classical/main --support-json $REB/assets/real_piv_v1/support.json \
    --verdict $REX/stageA_rino/verdict.json --out $OUT/real5
```

## 5. T07: the choices reproduced from the stored development records (parts of R04 / R08 / R11)

| Choice | Replayed vs stored | Sample | Class |
|---|---|---|---|
| STATIC-5 screens | `x5 choose-st5 --runs $ST5/runs` vs the 36 formal X5S tasks' `identity.json` (`v4_variant`, `recipe_source`) | 15 screens, 36 formal runs | T0 (expected: CNO n1, Senseiver n3 on PR / DM / RPB) |
| X5F arms | `policies_x5.check_x5f_task(zero task, X5F task)` on the stored task files (queue/tasks) | 30 arms | T0 |
| FC5 2-D CNO | `x5 choose-fc5-cno --runs $FC5/runs` vs the 12 formal X5 CNO runs' learning rate | 8 development runs | T0 (expected: 3e-4 in all four families) |
| RINO x5B | `policies_x5.x5b_recipe` from `choice_d2.json` + `r6/<ds>/<tag>/choice_v2.json` vs the recipe in `train_<tid>.json` and the reuse notes | 48 configurations | T0 |
| SDIFT fc5 | `x5 choose-sdift --dev-dir $REX/stageA_sdift/forecast5/<family>/dev --kappa-up <s6 v1 kappa_up> --stored-choice .../choice.json` | 4 families | T0 (chosen candidate and table identical) |

A choice that differs from the stored one is reported as a finding against the derived rule (`policies_x5.ASSUMPTIONS`). It
is never corrected by changing the rule after the fact. Cost: CPU, seconds.

```
$PY -m pdeobs.bench x5 choose-st5 --runs $ST5/runs --out $OUT/t07_st5.json
$PY -m pdeobs.bench x5 choose-fc5-cno --runs $FC5/runs --out $OUT/t07_fc5_cno.json
PDEOBS_BENCH_ST5_ROOT=$ST5 PDEOBS_BENCH_FC5_ROOT=$FC5 PDEOBS_BENCH_REX_RESULTS=$REX $PY -m pytest -q -p no:cacheprovider tests/test_bench_p3d_policies_x5.py
```

## 6. T02: the old-data results reader (part of R03)

| Item | Plan |
|---|---|
| Replayed vs stored | `results_oct_old.read_root($OCT)` vs the stored `eval/old9/*.score.json`, `eval/h5/*.score.json` and `dev_eval.json` files |
| Compared | per-record values and ids identical to the files (T0); block states (ok / invalid / missing); run states from completion.json / failure.json; the labels (cohort oct_old / oct_posthoc, permissions, method status, checkpoint purged for Navier-Stokes) |
| Expected | 358 old-data runs in the read-only fetches of 2026-10-10; the receipt reports the count found on the root and the difference |
| Class | T0 |
| Device / cost | CPU, 1 CPU, minutes (I/O bound) |

```
$PY -m pdeobs.bench oct-old --root $OCT --out $OUT/oct_old_per_record.csv.gz --summary $OUT/oct_old_summary.json
PDEOBS_BENCH_OCT_ROOT=$OCT $PY -m pytest -q -p no:cacheprovider tests/test_bench_p3d_oct_old.py
```

## Tests of the part (synthetic; run first)

```
$PY -m pytest -q -p no:cacheprovider tests/test_bench_p3d_policies_x5.py tests/test_bench_p3d_static5.py \
    tests/test_bench_p3d_fc5_real5.py tests/test_bench_p3d_oct_old.py tests/test_bench_p3d_fragment.py
```
With `PDEOBS_REX_CODE` and `PDEOBS_REBUTTAL_CODE` set, the bridge tests compare the ported rules and designs with the rex
modules in a separate process (`bench.adapters.campaign`).
