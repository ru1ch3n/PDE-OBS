# Receipt R05 of `pdeobs.bench.load` (components M03, M04, O15): plan

Status: plan, written before any R05 run. Nothing in this file has been executed. The criteria, the sample rule and the
tolerance classes are fixed here; a result that misses one is a FAIL and stays recorded. The code is
`pdeobs.bench.load` (the loader) and `pdeobs.bench.load_receipts` (sample, replay, comparison, controls); the design is
API_COVERAGE_AND_DESIGN.md sections 3.7 (M03 / M04 are tier-P0 ports) and 3.8 (receipt R05).

## 1. What is replayed against what

| Side | What |
|---|---|
| Replayed | the stored checkpoint of the run, loaded by `bench.load` (digest verified), through `bench.suites_p2.plan(suite, dataset of the run, parent_run_id=run)` -> `bench.data.dataset` (stored geometry checked bit for bit) -> `bench.inputs` per block (layout, replicate, noise) -> `bench.load.predict` (target-free) -> `bench.score(..., "rev8k_strict_v1")` with float64 targets |
| Stored | the October per-record exports `october2026/results/part-{A,B}/update_20261021/per_record/<suite>.csv.gz` of the dataset repository (columns `run_id, view, sample_id, error`), row key (evaluation id, block label, sample id). Where a block is absent there, the campaign evaluation directory `<October root>/runs/<evaluation id>/eval/<suite>/<label>.score.json`. Absent on both sides: `not_found`, never a pass |
| Checkpoint | preferred: the campaign run directory `<October root>/runs/<run id>` (`load_run`: completion status `completed`, `checkpoints/last.pt` SHA-256 = the record's `checkpoint_sha256`, identity task, receipt parameter count and architecture core, V4 root record). Alternative for recipe cohorts: the public `october2026/models/<cohort>/<run id>/weights.pt` with its `weights_sha256` from `models_manifest.part-<k>.json` |

Evaluation ids (the stored `run_id` column): the run itself for v2eval7 and v2noise14 own-state blocks; for the
evaluation-only suites the id of the stored task (`N2ev__n2noise__<run>`, `N3ev__n3geom__<run>`, `N5ev__n5nested__<run>`,
`RPBood__<run>`, `E6ev__n3geom__<run>`, `V4P7nev__<run>`), taken from the committed run-level tables by the sample.

## 2. Sample, chosen by identity before the run

Rule (`load_receipts.r05_sample`, frozen in its module docstring) on the committed run-level tables
`results/revision_october/runs_long.part-A.csv` (sha256 `a0a4ffe82e4e928850fcbf09d0840001c2a6196e7027105b6c95d2b80e148dcd`)
and `runs_long.part-B.csv` (sha256 `95fadf7e1693ab07359c72e39e23d5578a902ee8ac8fa0de632b862f805b4975`):

1. Own runs: v2eval7 rows of the run's cohort, method `fno` / `voronoi_cnn`, every row valid. Seeds 1104 / 1105 are
   never sampled.
2. Per (cohort, method) of P4, V4C, V4D, N3GJ2, N5MXR6, N8, RPB, RPBn, E6: the configurations with an s1101 run. Those
   whose s1101 run has a stored perturbation suite are preferred.
3. The configuration with the smallest sha256(`<configuration>__s1101`).
4. Its second run: the smallest sha256(run id) among its s1102 / s1103 runs.
5. Suites: v2eval7, plus the first of n2noise, n3geom, n5nested, n4shift, rpbood, v2noise14 stored for the s1101 run.
   The stored evaluation id is the first of N2ev, N3ev, N4ev, N5ev, RPBood, E6ev, V4P7nev, E2ev.

Availability filter: a run whose checkpoint is missing (purged or unreadable) is passed to `--exclude` before the sample
is frozen. The rule then picks the next configuration, and the sample lists every exclusion.

Expected sample (computed from the two committed tables; `tests/test_bench_p3a_receipts.py` checks it):

| Cohort / method | Runs (seeds) | Suites (stored part) | Blocks x records | Loader |
|---|---|---|---|---|
| P4 fno | `P4__ns__ell009__fno__U1024__s1101`, `__s1102` | v2eval7 (B), n5nested (A, `N5ev__n5nested__<run>`) | 7 + 18 blocks x 1,800 | recipe |
| P4 voronoi_cnn | `P4__ns__ell009__voronoi_cnn__U256__s1101`, `__s1103` | v2eval7 (B), n5nested (A) | 7 + 18 x 1,800 | recipe |
| V4C fno | `V4C__ns__ell0025__fno__MXR3_K256__s1101`, `__s1103` | v2eval7 (B), v2noise14 (B, `V4P7nev__<run>`) | 7 + 14 x 1,800 | recipe |
| V4D fno | `V4D__poisson__ell0025__fno__G256__s1101`, `__s1102` | v2eval7 (A), n3geom (A, `N3ev__n3geom__<run>`) | 7 + 15 x 1,800 | recipe |
| V4D voronoi_cnn | `V4D__poisson__ell0025__voronoi_cnn__G256__s1101`, `__s1102` | v2eval7 (A), n3geom (A) | 7 + 15 x 1,800 | recipe |
| N3GJ2 fno | `N3GJ2__poisson__ell0025__fno__s1101`, `__s1103` | v2eval7 (A), n3geom (A) | 7 + 15 x 1,800 | recipe |
| N3GJ2 voronoi_cnn | `N3GJ2__poisson__ell0025__voronoi_cnn__s1101`, `__s1103` | v2eval7 (A), n3geom (A) | 7 + 15 x 1,800 | recipe |
| N5MXR6 fno | `N5MXR6__ns__ell009__fno__s1101`, `__s1102` | v2eval7 (A), n5nested (A) | 7 + 18 x 1,800 | recipe |
| N8 fno | `N8__poisson__ell0025__fno__U256__g256__s1101`, `__s1102` | v2eval7 (B) only (no perturbation suite stored) | 7 x 1,800 on 256^2 | identity task |
| N8 voronoi_cnn | `N8__ns__ell0025__voronoi_cnn__C256__g64__s1101`, `__s1102` | v2eval7 (B) only | 7 x 1,800 on 64^2 | identity task |
| RPB fno | `RPB__poisson__rpb__fno__MXR2_K256__s1101`, `__s1103` | v2eval7 (A), rpbood (A, `RPBood__<run>`, views C1024 / C256 / G256 / U1024 / U256 rep 0) | 5 + 5 x 256 on 64^2 | recipe |
| RPBn voronoi_cnn | `RPBn__poisson__rpb__voronoi_cnn__MXR2_K256__s1101`, `__s1102` | v2eval7 (A), rpbood (A) | 5 + 5 x 256 on 64^2 | recipe |
| E6 fno | `E6__poisson__ell0025__fno__G256__nearest__s1101`, `__s1103` | v2eval7 (A), n3geom (A, `E6ev__n3geom__<run>`) | 7 + 15 x 1,800 | recipe |

No stored v2eval7 run (recorded, nothing to replay): V4C voronoi_cnn, N5MXR6 voronoi_cnn, RPB voronoi_cnn, RPBn fno, E6
voronoi_cnn.

Coverage of the loader branches by the sample:
- zero-fill FNO, plain (P4, N5MXR6) or in NormWrap (V4C, V4D, N3GJ2, RPB);
- nearest-fill FNO in NormWrap(filled) (E6);
- the Voronoi-CNN, plain (P4, V4D, N3GJ2) or in NormWrap(filled) (RPBn);
- rollouts (P4, V4C, N5MXR6);
- grids 64 (RPB, N8) and 256 (N8).

N8 runs need their identity task (`load_run`).

## 3. Tolerance classes (decided from the predictor card and the devices before any score is read)

| Case | Class | Criterion |
|---|---|---|
| Voronoi-CNN, any device | T2-OCT (gated) | per record <= 1e-3 relative; view mean <= 1e-4 relative |
| FNO on the GPU type it trained on (`slices.json` / receipt devices equal the replay device name) | T2-OCT (gated) | as above |
| FNO on another GPU type, an unknown training device, or a CPU with the cuFFT-compatible transform | T3 (reported, not gated) | maximum per-record difference and largest view-mean shift reported; the stored primary scores stay authoritative |

Every receipt, whatever its class, also requires:
- the same record set on both sides: no missing or extra id, the same non-finite count, the same valid flag per block;
- the negative controls on the first compared block:
  - the stored error of one record perturbed by 1 % fails T2-OCT;
  - a repeated prediction of the same inputs has the same bytes;
  - the prediction scored against permuted targets gives different errors (reference isolation);
- for the bench path: every input check passed and the stored geometry equals the boundary ring.

## 4. Steps and command lines

Placeholders:
- `TREE`: the packaged tree of the merged branch;
- `V2`: the V2 store;
- `OCT`: the October campaign root (read only);
- `DS`: a download of `october2026/` of the dataset repository;
- `MOD`: a download of `october2026/` of the model repository;
- `OUT`: a new receipts directory.

Every output goes into `OUT`, and campaign roots are only read.

```
export PYTHONPATH=$TREE/src
# 0. the sample, frozen before any replay (EXCLUDE: run ids whose checkpoint is missing, from a listing of $OCT/runs)
python -m pdeobs.bench r05-sample --runs-long A=$TREE/results/revision_october/runs_long.part-A.csv \
    --runs-long B=$TREE/results/revision_october/runs_long.part-B.csv [--exclude RUN_ID ...] --out $OUT/r05_sample.json
python -c "import json; from pdeobs.bench.load_receipts import freeze_sample; \
    freeze_sample(json.load(open('$OUT/r05_sample.json')), '$OUT/frozen_r05.json')"

# 1. GPU job: every sampled (run, suite), full population, campaign checkpoints
python -m pdeobs.bench load-replay --run-dir $OCT/runs/P4__ns__ell009__fno__U1024__s1101 --trust-checkpoint --device cuda \
    --suite v2eval7 --data-root $V2 --stored $DS/results/part-B/update_20261021/per_record/v2eval7.csv.gz --out $OUT/gpu
python -m pdeobs.bench load-replay --run-dir $OCT/runs/P4__ns__ell009__fno__U1024__s1101 --trust-checkpoint --device cuda \
    --suite n5nested --data-root $V2 --stored $DS/results/part-A/update_20261021/per_record/n5nested.csv.gz \
    --stored-run-id N5ev__n5nested__P4__ns__ell009__fno__U1024__s1101 --out $OUT/gpu
python -m pdeobs.bench load-replay --run-dir $OCT/runs/V4C__ns__ell0025__fno__MXR3_K256__s1101 --trust-checkpoint --device cuda \
    --suite v2noise14 --noise-record $OCT/config/v2_noise_scale/v2_ns_ell0025_ref128.json --data-root $V2 \
    --stored $DS/results/part-B/update_20261021/per_record/v2noise14.csv.gz \
    --stored-run-id V4P7nev__V4C__ns__ell0025__fno__MXR3_K256__s1101 --out $OUT/gpu
python -m pdeobs.bench load-replay --run-dir $OCT/runs/RPB__poisson__rpb__fno__MXR2_K256__s1101 --trust-checkpoint --device cuda \
    --suite rpbood --views C1024:0,C256:0,G256:0,U1024:0,U256:0 --data-root $V2 \
    --stored $DS/results/part-A/update_20261021/per_record/rpbood.csv.gz \
    --stored-run-id RPBood__RPB__poisson__rpb__fno__MXR2_K256__s1101 --out $OUT/gpu
# ... the same pattern for every row of section 2 (suite, stored part and evaluation id from r05_sample.json)

# 2. CPU job: the s1101 run of every sampled configuration, v2eval7 only (Voronoi-CNN T2-OCT, FNO T3 with the
#    cuFFT-compatible transform: --fft auto on a CPU)
python -m pdeobs.bench load-replay --run-dir $OCT/runs/V4D__poisson__ell0025__voronoi_cnn__G256__s1101 --trust-checkpoint \
    --device cpu --suite v2eval7 --data-root $V2 --stored $DS/results/part-A/update_20261021/per_record/v2eval7.csv.gz --out $OUT/cpu

# 3. public-weights variant (recipe cohorts): the same replay from the published weights and manifest digest
python -m pdeobs.bench load-replay --recipe V4D__poisson__ell0025__fno__G256__s1101 \
    --checkpoint $MOD/models/V4D/V4D__poisson__ell0025__fno__G256__s1101/weights.pt --models-manifest $MOD/models_manifest.part-<k>.json \
    --device cuda --suite v2eval7 --data-root $V2 --stored $DS/results/part-A/update_20261021/per_record/v2eval7.csv.gz --out $OUT/public
```

The same through the API: `p = B.load.load_run(run_dir, trust_checkpoint=True, device="cuda")`, then
`from pdeobs.bench import load_receipts as R5` and
`R5.replay(p, run_id, suite, data_root=V2, stored=..., stored_run_id=..., noise_record=..., views=..., out=OUT)`.

Each call writes `R05__<run id>__<suite>.json` once. It holds the class, the per-block comparisons, the maxima, the
negative controls, the predictor card (checkpoint digest, normaliser guard, fft), the plan digest, the dataset receipt and
the code digest. Hostnames, account names and absolute paths go through `bench.rules.scrub` before any copy may become
public.

## 5. Device and expected cost (estimates)

- About 440 blocks of 1,800 records and 40 blocks of 256 records (step 1), that is about 0.8 M record predictions, a third
  of them three-step rollouts.
- Network time on one GPU: about 1-4 ms per record.
- Input building is CPU-bound (`bench.inputs` reads the records again per block and computes the nearest fill per record),
  so the wall time is set by the CPUs. Expect 2-4 h for step 1 with 16 CPUs, and more if the GPU process is not given
  enough cores. Running two or three replay processes on one GPU keeps the card busier.
- Step 2: about 13 runs x 7 blocks x 1,800 records on 16 CPU threads, about 1-2 h.
- Step 3: one or two runs, minutes.
- No training and no data download is needed. Every input must exist when the job runs.

## 6. Exit criterion

R05 passes when every receipt of step 1 passes under its class and every T2-OCT receipt of step 2 passes. T3 receipts
report their maxima; a T3 receipt with a missing record, a different non-finite count or a failed control is a FAIL.
Until R05 has passed, the cards M03 / M04 keep `receipt_status: planned (phase-3 cluster checks)`.
