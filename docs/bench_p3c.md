# `pdeobs.bench` phase 3c: confirmation statistics (A10) and cost timing (A06)

This page documents the part-3c additions to `pdeobs.bench` (API `pdeobs-bench/1`). `docs/bench.md` links its sections at
the places named in `src/pdeobs/bench/_fragments/p3c.json`. Both modules are own code ported from the October and
expansion campaigns with the same arithmetic, seeds, constants and defaults. No existing module changes behaviour.

Status: the code is on a local review branch. Its receipts (R04 and R19 of the API inventory) have not run, so no number
produced through these modules is yet a verified replay of a stored result. Receipt plan: `reproduce/bench/receipts_p3c.md`.

## Confirmation statistics T7 and E4 (`pdeobs.bench.analyses.confirm`; component A10)

```python
from pdeobs.bench.analyses import confirm as CF
rep = B.analyze("t7_confirm", {"root": OCT, "task": f"{OCT}/queue/tasks/<T7 task>.json",
                               "stored_t7": f"{OCT}/runs/<T7 task>/t7.json", "exclude_models": "not_in_stored",
                               "stored_c1_csv": "label_t7_c1_1425.csv"}, out="new_dir")
rep = B.analyze("e4_rpb_paired", {"root": OCT}, out="new_dir")       # compared with final_analyses/e4_rpb_paired_bootstrap.json
t7 = CF.t7_statistics(neural, regimes_n, classical, regimes_c, boot=2000, boot_seed=20261015)   # your own per-record dicts
rows = CF.t7_c1_rows(t7)                                             # the 1,425-row audit layout
```

`B.analyze` dispatches these keys (the fragment is merged). Directly: `CF.run(config)` or
`python -m pdeobs.bench.cli_p3c`; both run the same code.

Both analyses read stored per-record errors only. No model is run, and nothing is fitted or chosen on the sealed
confirmation set.

| Analysis | Source | Population | Bootstrap | Sections |
|---|---|---|---|---|
| `t7_confirm` | `rev8k/n7stats.py` | 600 confirmation parents per slice, 200 per regime | parents within regime, B and seed from the T7 task file (2,000; 20261015); the seed of a slice is the task seed + the slice's index in the sorted slice list | summary (n, non-finite, mean, median, p90, p95, max, failure rate = rel L2 >= 1, Skill_mu against the training mean); C1 covariance `cov_n1` vs every neural model, per seed (the 1,425 comparisons); C2 D3 / C3 and MXR3; C3 grid jitter; C4 NS nested K; C5 V4-E |
| `e4_rpb_paired` | `rev8k/rpbstats.py` | RPB in-distribution test and OOD, 256 records each, never paired across | plain (one regime), B 2,000, seed 20261016 (the code default; the task file sets neither) | summary; MXR2 vs the destination specialist; every neural model vs covariance, gappy POD, interpolation; FNO vs Voronoi-CNN + normaliser |

How it is computed:
- Every difference is d = e_A - e_B per parent (positive: B better). Each comparison reports the mean, the 95 %
  percentile interval, the median difference and the share of parents where B is better. Seeds are never pooled.
- The resample matrix is E06: `bench.stats.resamples` with the presets `oct_t7` / `rpb_e4`, and the paired difference
  is `revision.stats.paired_difference`. The campaign's `Slice` draws the same index matrix. One detail matters: the
  campaign names a record without a regime `"None"`, so the port passes the campaign's regime strings explicitly.
- Inputs come from an October root (`runs/N7ev__*/eval/n7confirm/*.score.json`, `runs/N7cls__*/n7_per_record.json`,
  the RPB `v2eval7` / `rpbood` score files, `runs/V4cls__poisson__rpb[__ood]/v4_classical.json`), or from per-record
  tables (E08: `t7_inputs_from_tables`, `e4_inputs_from_table`). The October per-record exports carry no regime column,
  so pass `regimes` there; the classical per-record errors are not exported, so the C1 and E4 classical sections need
  the campaign files.
- Population guards refuse what the campaign accepted silently:
  - a record twice in one block, or two stored blocks for one model / seed / view;
  - a block that misses records of its population (the paired means would run over a smaller denominator);
  - a population size or regime count other than the declared one (600 / 200 for T7, 256 for E4).
  `strict=False`, `require_complete=False` (CLI `--lenient`) restore the campaign's behaviour. The guards never change
  a number.
- Comparisons with stored results: `compare_sections` (leaf by leaf, per top-level section; statistics sections gated at
  1e-12, the file-system records `problems` / `training_cost` reported) and `compare_t7_c1` (keyed by slice, view, model,
  seed; a missing stored comparison fails, an extra one is listed).
- The seeds of the stored T7 run depend on the whole slice list of its account (`T7_STORED_SEEDS`: 20261015 ... 20261019
  for darcy ell0025, darcy ell009, ns ell009, poisson ell0025, poisson ell009). `slice_seeds` fixes them when only part
  of the slices is replayed; `exclude_models` (or `"not_in_stored"`) leaves out models added after the stored run
  without moving any population or seed.

Command line:

    python -m pdeobs.bench confirm t7 --task T7_TASK.json --root OCT [--stored-t7 t7.json] [--c1-csv label_t7_c1_1425.csv] \
        [--exclude-models not_in_stored] --out <new dir>
    python -m pdeobs.bench confirm e4 --root OCT [--stored-e4 e4.json] --out <new dir>

## Cost timing (`pdeobs.bench.analyses.cost`; component A06)

```python
from pdeobs.bench.analyses import cost as CO
plan = CO.cost_plan(CO.pool_parents(locate)[0], stamp=..., frozen=CO.freeze_cost("frozen_cost.json"))
views = CO.pool_model_cost(loader, prepare, forward, set_view=..., reset_fill_cache=..., device="cuda")
rec = CO.t8_classical(train_records, confirm_records_of_view, n7_setting, n7_views=n7["views"])
rep = B.analyze("cost", {"mode": "check", "rex_results": REX_RESULTS, "oct_root": OCT}, out="new_dir")   # receipt R19
```

What is ported is the timing protocol. The numbers a timer produces are new records of the environment it runs in
(tolerance class T5): they are never replayed and never compared as numbers, and a timing never selects or changes a
model.

| Study | Stages and timers | Function |
|---|---|---|
| T8 classical (October, CPU) | POD fit of the 9,000 training fields (2,048 modes); per confirmation record the `cov_n1` solve + reconstruction and gappy POD; U256 / C256 / U1024 | `t8_classical`, `t8_accuracy_check` |
| T8 neural (October, GPU) | end-to-end predictor pass at batch 32 with the fill cache cold and warm, batch 1 without workers; attributed training GPU-seconds | `t8_gpu_model_cost`, `training_cost` |
| x5 pool (GPU) | per view (U256, U1024) and batch (1 / 32 / 128): input cold / warm, inference on prebuilt batches, whole pass; batch 1 on 256 records | `pool_model_cost`, `time_input`, `prebuilt`, `time_inference`, `time_whole` |
| x5 classical (CPU) | T8 classical plus linear interpolation | `t8_classical`, `interp_cost` |
| x5 RINO | layout cells, coefficient solve, map + decode at batch 1 / 128 / all | `rino_cost`, `rino_inputs` |
| x5 SDIFT | observation operator, noise, posterior sampling, decode (16 / 64 parents, 8 draws) | `sdift_cost` (plugin hook only) |
| x5 PF5 | encoder, closed-form refinement, decode, policy rollout | `pf5_cost`, `pf5_cost_family` |
| PF5 Table 5 | stage seconds recorded by the stage outputs; accounting rows | `pf5_stage_seconds`, `read_accounting_rows` |

Rules:
- One warm-up pass before every timed pass, a synchronize around GPU timings, medians over repeats
  (`frozen_cost_def`, `timed`).
- The neural timers take your `loader(batch, workers)`, `prepare(batch)` and `forward(prepared)` callables. The campaign's
  parent loaders are not ported; October networks can be loaded with `bench.load` (phase 3a) and passed in.
- No SDIFT code is in the package. `sdift_cost` times your own implementation of the four stages
  (`SDIFTCostStages`) and labels the record `bench.sdift.PLUGIN_LABEL`.
- Attributed training GPU-seconds (`training_cost`) are indicative: no method cost is derived from a mixed job.
- Public records carry no host, job id, partition, account, scratch path or GPU UUID:
  - `read_cost_record` / `public_environment` give the stored records in this form;
  - `read_accounting_rows` drops the identifying columns.

Protocol identity:
- `protocol_view` keeps the protocol fields of a definition, plan, task file or work list. It leaves out roots, output
  paths, the commands' environment and interpreter, the plan stamp and the definition's code receipt.
- `protocol_digest` is its sha256: the same plan gives the same digest.
- `check_protocol` is receipt R19 on the stored artefacts:
  - the frozen definition, the plan `20261110T085936Z` (task files and work lists rebuilt by `cost_plan`), and every
    output (module digests, task file digest, batches, caps and repeats);
  - the T8 task files and outputs, with the T8 mean errors equal to the N7 means (T1);
  - the PF5 stage-seconds table (identical bytes, T0).

Command line:

    python -m pdeobs.bench cost protocol | plan | check | read | stages | t8-classical | freeze  ...  [--out <new dir>]

## Status of part 3c

- Served now: A10 (`t7_confirm`, `e4_rpb_paired`) and A06 (`cost`: the protocol, the timers, plans and digests, readers,
  the R19 check).
- Command line through `pdeobs.bench.cli_p3c`: `confirm` and `cost`. They are wired into `python -m pdeobs.bench` at the
  merge, and also run standalone as `python -m pdeobs.bench.cli_p3c`.
- Tests: `tests/test_bench_p3c_*.py`.
  - 33 synthetic tests need no data; one of them skips without the published E4 file, and the post-merge fragment test
    skips before the merge.
  - The campaign fixture (rev8k.n7stats / rpbstats on a synthetic October root, separate process) skips without
    `PDEOBS_CAMPAIGN_CODE`.
  - The data tests skip without their variables: `PDEOBS_BENCH_OCT_ROOT` (+ `PDEOBS_BENCH_T7_TASK`,
    `PDEOBS_BENCH_T7_JSON`, `PDEOBS_BENCH_T7_C1_CSV`, `PDEOBS_BENCH_E4_JSON`), `PDEOBS_BENCH_REX_RESULTS`, and
    `PDEOBS_PF5_RESULTS` + `PDEOBS_PF5_AGG_RUNS` + `PDEOBS_REV_PDEFIND`.
  - Skips are not passes.
- Pending: the receipts R04 (T7 1,425 + E4, class T1 exact) and R19 (COST protocol identity, class T5). Until they run,
  `receipt_status` is `planned`.
- Not ported: the campaign's parent loaders and lane machinery, and the SDIFT timing itself (the upstream has no
  licence). The x5 model list of a target root is an input.
