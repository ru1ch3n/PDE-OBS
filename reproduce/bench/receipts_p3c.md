# pdeobs.bench part 3c: receipt plan R04 (T7 / E4) and R19 (COST)

Status: plan only. It was written before any part-3c run, and nothing in it has been executed. The criteria are fixed
here; a result that misses one is a FAIL and stays recorded. Receipts follow API_COVERAGE_AND_DESIGN.md section 3.8:
- a frozen plan before the run;
- the replay through `pdeobs.bench` only;
- every record on either side compared;
- negative controls;
- one write-once receipt per step in a new directory;
- hostnames, account names, job ids and absolute paths scrubbed (`pdeobs.bench.rules.scrub`) in any copy that may become
  public.

A missing input is `not_found` and is never a pass. A pytest skip is listed with its reason and is never a pass.

## 0. Placement (placeholders; the coordinator substitutes the cluster paths)

```
TREE    the merged tree (git archive of the merge head + .git_head); PYTHONPATH=$TREE/src
PY      the CPU venv of the phase-2 receipts (numpy, scipy, h5py, pytest; torch only for the pool-timer test)
OCT     the October campaign root of the account that ran T7, E4 and T8: runs/, queue/tasks/, code/ (read only)
REX     the expansion results root: results/stageF/{frozen,cost_plan,cost/out} (read only)
PF5R    the PF5 results root: results/<family>/, results/aggregate/ (read only)
RB      the follow-up results root: results/rev_pdefind_v1/ (read only)
V2      the V2 store (only for the optional step R19-d)
AUDIT   a sha-checked copy of the audit table label_t7_c1_1425.csv
        (sha256 b504c102bd10f75e52931b276f6db077eedeaed344e47304918cf6de96d6e28f; 1,426 lines = header + 1,425 rows)
T7TASK  the id of the T7 task file in $OCT/queue/tasks (T7stats__<account>.json; sha256 b7d36c34...65ca78 for the stored run)
OUT     a NEW directory for the receipts of this job
```

Device and cost (INFERRED):
- one CPU-only job, 4 CPUs, 16 GB, 1 h, no GPU (`CUDA_VISIBLE_DEVICES` empty), BLAS threads 1 except step R19-d (8);
- R04: under 10 CPU-min. T7 reads about 1,200 score files and the five slices' classical files, and the C1 / C2 bootstraps
  are B 2,000 x 600;
- R19-a to R19-c: seconds (JSON reads);
- R19-d (optional): about 10 CPU-min per slice.

The statistics of R04 are numpy reductions whose result does not depend on the thread count. R19-d involves LAPACK /
BLAS and is therefore T1 (1e-10), not exact.

## 1. R04: T7 and E4 recomputed from the stored per-record files (class T1 exact, gate 1e-12)

| Step | Command (in $TREE) | Stored side | Sample | Criterion | Expected |
|---|---|---|---|---|---|
| R04-a T7 | `$PY -m pdeobs.bench confirm t7 --task $OCT/queue/tasks/$T7TASK.json --root $OCT --stored-t7 $OCT/runs/$T7TASK/t7.json --c1-csv $AUDIT/label_t7_c1_1425.csv --exclude-models not_in_stored --out $OUT/R04_t7` | `runs/$T7TASK/t7.json` (sections task, study, population, bootstrap, failure_definition, slices, summary, C1-C5); `label_t7_c1_1425.csv` | all: the 1,425 C1 rows keyed (slice, view, model, seed) and every numeric leaf of the gated t7.json sections | C1 table: missing 0, n_parents identical, every float column rel <= 1e-12; t7.json: every gated section complete and rel <= 1e-12; `problems` / `training_cost` reported, not gated | exit 0. c1_csv: stored 1,425, exact 1,425, max_rel 0.0. By slice 294 / 168 / 669 / 294 (darcy ell0025 / darcy ell009 / poisson ell0025 / poisson ell009). Slice seeds 20261015-20261019 (darcy ell0025, darcy ell009, ns ell009, poisson ell0025, poisson ell009). C1: 1,425 of 1,425 intervals exclude 0. Extra rows 0 (the filter removes later models, e.g. the 10-21 U1024 specialists) |
| R04-a guards | inside R04-a | - | every slice | population 600 per slice, 200 per regime; no duplicated id or block; every block complete | pass. A refusal is recorded; the step then runs again with `--lenient` (second receipt), so that a guard refusal and a statistics difference stay apart |
| R04-a controls | `bench.analyses.confirm.compare_t7_c1` on a copy of the audit table with one `ci_lo` x (1 + 1e-9); R04-a with `--slice-seeds` darcy ell0025 = 20261016 | - | 1 row; 1 slice | both must fail | fail, fail |
| R04-b E4 | `$PY -m pdeobs.bench confirm e4 --root $OCT --stored-e4 $OCT/runs/E4stats__poisson__rpb/e4.json --out $OUT/R04_e4` (task defaults = the stored task file, which sets neither B nor seed) | `results/revision_october/final_analyses/e4_rpb_paired_bootstrap.json` (sha256 adee84fac3ab54d37237c4cf07884e34b7d9f3443dd6e14e799b340638f574c3; sections bootstrap, populations) and `runs/E4stats__poisson__rpb/e4.json` | all leaves of both populations | complete; rel <= 1e-12 | exit 0. Bootstrap B 2000, seed 20261016; id_test and ood 256 parents each; max_rel 0.0 |
| R04-b controls | R04-b with `--task` {"boot_seed": 20261017} | the published file | all | must fail | fail |
| R04-c (optional) | R04-a on the second account's root (its T7 task: NS rough, C5) | its runs/<T7 task>/t7.json | all | as R04-a (no C1 table) | reported; not part of the 1,425 |
| R04-d tests | `$PY -m pytest -q -p no:cacheprovider -rfEs tests/test_bench_p3c_confirm.py` with `PDEOBS_CAMPAIGN_CODE=$OCT/code`, `PDEOBS_BENCH_OCT_ROOT=$OCT`, `PDEOBS_BENCH_T7_C1_CSV=$AUDIT/label_t7_c1_1425.csv` | the campaign modules rev8k.n7stats / rpbstats (fixture, separate process) | - | 0 failed, 0 errors | 17 passed, 0 skipped (14 synthetic, 1 fixture, 2 data) |

Input isolation: the job only reads $OCT. It records the sha256 of every stored file it compares before and after the
step; the two lists must be identical.

## 2. R19: COST protocol identity (class T5; no timing is compared)

| Step | Command (in $TREE) | Stored side (sha256 in `bench.analyses.cost.STORED`) | Criterion | Expected |
|---|---|---|---|---|
| R19-a x5 | `$PY -m pdeobs.bench cost check --rex-results $REX --plan 20261110T085936Z --out $OUT/R19_x5` | `stageF/frozen/frozen_cost.json` (83d3968b...); `stageF/cost_plan/20261110T085936Z/`: cost_plan.json (569845cb...), x5cost_pool__20261110T085936Z__c0.json (4f1dcf67...), __c1.json (156e7af5...), x5cost_classical__20261110T085936Z.json (f7af1d82...), worklist_gpu.json (c0da7d46...), worklist_cpu.json (4e5e07b0...), the declared re-runs worklist_gpu_b.json (fe5ca8af...) and worklist_cpu_pf5b.json (5fb6d41e...); `stageF/cost/out/*.json` | frozen: protocol view == `frozen_cost_def()`, code receipt module = rex/stageF.py e586af77..., file sha256 as stored. Plan: every task file and both original work lists equal (protocol view) to what `cost_plan` rebuilds from the plan's own parent list; the October parent list equal to `pool_parents` (14 models in the stored order; missing = the 2 NS forecasters + 5 X5F arms); the declared re-runs: every entry without a note equals an original entry. Outputs: x5cost outputs carry x5cost.py 1543758f... and their task file's sha256, with the task's batches, caps and repeats in every stage; Stage F parts carry stageF.py and x5cost.py and the part's structure | exit 0 and every item pass. Error records are listed, not failures: the failed c1 attempt (4 models, adapter checkout absent), the first CPU pf5 run (RD, NS) and any budget skip |
| R19-b T8 | `$PY -m pdeobs.bench cost check --oct-root $OCT --out $OUT/R19_t8` | `queue/tasks/T8cls__{poisson,darcy}__{ell009,ell0025}.json`, `queue/tasks/T8gpu__static.json`; `runs/T8cls__*/cost_cls.json`, `runs/T8gpu__static/cost_gpu.json` | task files == `t8_tasks()` (protocol view: roots and scheduling fields are environment); cost_cls: views U256 / C256 / U1024, 9,000 training records, every `mean_error` == its `n7_mean_error` (T1, exact as stored); cost_gpu: batch 32, phases cold / warm / batch1 for U256 / U1024 | exit 0; 10 items pass |
| R19-c PF5 | `$PY -m pdeobs.bench cost stages --pf5-results $PF5R/results --pf5-old $RB/results/rev_pdefind_v1 --pf5-roots <the campaign run roots of the PF5 aggregate job, ':'-separated> --pf5-stage-csv $PF5R/results/aggregate/table5_stage_seconds.csv --out $OUT/R19_pf5` | `aggregate/table5_stage_seconds.csv` (baf79e151aa212b401ce508f620a1a0f01831df2f9fe9de0f4981b83587b2860, 132 rows) | T0: identical bytes | exit 0 |
| R19-d (optional, T1) | per static slice: `OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 $PY -m pdeobs.bench cost t8-classical --root $V2 --dataset v2:<pde>_<ell>_ref128 --n7 $OCT/runs/N7cls__<pde>__<ell>/n7.json --interp --out $OUT/R19_t8cls_<pde>_<ell>` | the stored `cost_cls.json` and the slice of `x5cost_classical__20261110T085936Z.json` | mean_error (cov, gappy, interp) and fallback_fraction_mean rel <= 1e-10; settings, records, distinct masks and observations per record identical; the timings are new environment records (reported, never compared) | pass; the timings are reported |
| R19-e tests | `$PY -m pytest -q -p no:cacheprovider -rfEs tests/test_bench_p3c_cost.py tests/test_bench_p3c_fragment.py` with `PDEOBS_BENCH_REX_RESULTS=$REX`, `PDEOBS_BENCH_OCT_ROOT=$OCT`, `PDEOBS_PF5_RESULTS=$PF5R/results`, `PDEOBS_PF5_AGG_RUNS=<as R19-c>`, `PDEOBS_REV_PDEFIND=$RB/results/rev_pdefind_v1` | - | 0 failed, 0 errors | 23 passed after the merge (17 + 3 cost data tests + 3 fragment tests); before the merge the post-merge fragment test skips |

Negative controls of R19 (in the synthetic test `test_r19_protocol_check_on_a_synthetic_stored_tree` and repeated on
a copy of the stored plan folder under $OUT, never in $REX):
- a task file with `batch1_records` 128 must fail;
- an output with another x5cost digest must fail;
- a missing plan folder is `not_found`.

## 3. Exit and report

- Every gated comparison meets its criterion, or each failure is listed with its maxima. not_found, skipped and optional
  items are listed apart and never counted as passes.
- After the receipts, the coordinator changes `receipt_status` only on the cards whose receipt passed: A10 (R04), A06
  (R19).
- What these receipts do not show:
  - a timing's value (T5: an environment record of the job that measured it);
  - any SDIFT timing through the package (protocol and plugin hook only);
  - the second account's T7 slices unless R04-c runs.
