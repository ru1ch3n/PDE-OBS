# `pdeobs.bench` phase 3b: observation-only retrieval, health checks, two suites, the nine-view mixture

This page documents the phase-3b additions to `pdeobs.bench` (API `pdeobs-bench/1`). `docs/bench.md` links it at the places
named in `src/pdeobs/bench/_fragments/p3b.json`. Every module is own code ported from the follow-up, October and expansion
campaigns with the same arithmetic, or a thin layer over code already in this package. No existing module changes
behaviour.

Status: the code is on a local review branch. Its receipts (`reproduce/bench/receipts_p3b.md`) have not run, so no number
produced through these modules is yet a verified replay of a stored result. Every card says `receipt_status: planned
(phase-3 cluster checks)`.

| Module | Components | What it serves |
|---|---|---|
| `bench.forecast.retrieval_obs` | M12 `method:retrieval_obs` (+ `method:retrieval_obs_extended_bank`) | the REV-OVERLAP retrieval as a target-free forecast predictor |
| `bench.health` | T09 (`rule:completion_gate`) | training health monitors, the completion gate, pathology detectors, the failure policy |
| `bench.suites_p3` | O15 `suite:v2eval7_prefix_pass250`, F10 `suite:e5compose` | executable plans of the two suites phase 2 left declared |
| `bench.policies_p3` | O03 `mix:mixed_nine_views` | the S-MIX5 nine-view training mixture (training only) |
| `bench.cli_p3b` | - | `python -m pdeobs.bench suite-plan / health / mixture` |

## 1. Observation-only retrieval (`pdeobs.bench.forecast.retrieval_obs`; component M12)

```python
from pdeobs import bench as B
from pdeobs.bench.forecast import data as DA, predictors as FP, retrieval_obs as RO
d    = DA.load2d("heat", PAPER_DATA)                                   # the campaign data dictionary
p    = RO.retrieval_obs(d, "R50", selection_out="new_dir/selection_R50.json")    # chosen on development, written first
pred = RO.predict(p, FP.paper_inputs(d, "test", "R50"))                # float64 (N, 3, 128, 128, 1), reference_used False
rep  = B.score(pred, FP.paper_targets(d, "test"), scorer="pf5_joint_h3")
ext  = RO.retrieval_obs(d, "R50", ext=True)                            # method:retrieval_obs_extended_bank
```

The method:
- the forecast of a test record is the continuation (frames 1-3) of the training state(s) nearest to its frame 0 on the
  OBSERVED cells; the hidden cells of the initial state and every future frame take no part;
- the distance is `raw` (mean squared difference on the observed cells) or `scaled` (the residual after the best
  amplitude, which then multiplies the continuation); k in {1, 2, 4, 8, 16, 32}; uniform or inverse-distance weights;
- the setting is chosen per (PDE, view) on the development partition: bank = the 1,500 development-training
  trajectories, queries = the 300 development-validation parents, score = mean joint relative L2, the lowest wins (ties:
  the first in sorted-name order). With `selection_out` it is written once before the predictor exists;
- the test bank is frame 0 of the 1,800 training trajectories, kept as a training-only copy inside the predictor;
- `ext=True` is the extra-training-information arm of REV-OVERLAP: every stored training frame t <= T - 4 with its
  continuation. It is refused unless the stored time offsets are one pattern in train and test, uniform within a record
  (the campaign rule; it is never re-timed).

Labels: component M12, method status `reference`, permission `P-FCST` (partial frame 0, frames 1-3 predicted), cohort
`rev`, deterministic. Families: heat, reaction-diffusion, Burgers, NS (the 2-D paper families of REV-OVERLAP). The KS
retrieval reference is `method:retrieval_traj` (F08, part B).

Contract:
- `RO.predict(predictor, inputs)` has no target argument. It refuses targets, recovery inputs and 1-D inputs (through
  `bench.forecast.predictors.predict`), and inputs that declare another paper view than the one the setting was chosen for.
- A stored setting (e.g. `rev_overlap_v1/<pde>/selection.json`) can be supplied with `selection=`; the card then says
  `supplied`.
- `RO.from_arrays(traj, train=, dev_train=, dev_val=, dev_masks=, test=)` is the same predictor from arrays; it refuses a
  partition where dev_train and dev_val do not split train, or train and test overlap.

Arithmetic: the numpy core is `bench.analyses.overlap` (`Bank`, `select_on_dev`, `combine`, `nearest_rows`, the verbatim
part-C port of `reb/overlap.py`), not a copy. Hidden entries reach the discrepancy as zeros, as the campaign's mask product
made them; the predictions are float64. The stored numbers are reproduced with the 200 test records in the campaign order in
one call; `RO.replay_rev_overlap(d, view, stored_dir)` is the receipt core.

## 2. Health checks and the failure policy (`pdeobs.bench.health`; component T09)

```python
from pdeobs.bench import health as H
mon = H.HealthMonitor(run_config["training"])          # thresholds = pdeobs.training.TrainingConfig fields
mon.batch(loss=l, target_std=ts, prediction_std=ps, preclip_norm=g)   # per recorded batch
mon.epoch(train_loss, epoch)                           # epoch-scope loss spike + the epoch's health summary
H.replay_epoch_losses(history_losses, run_config["training"])   # the events a stored history implies (scope epoch)
H.completion_gate(history, epochs=250, optimizer_steps=s, batch_size=4, records_per_epoch=9000)
H.check_stored_run("runs/<run id>")                     # the stored verdict re-derived (health.json, T0)
H.detect(arrays_by_view, H.own_views("PM", "MIX"), train_mean_by_view)    # STATIC-5 pathology flags
H.population_stats(errors)                              # non-finite records counted; the mean is then None
```

| Layer | Rule (verbatim) |
|---|---|
| monitors | sustained loss spike (loss > 10 x the median of the last 20 values, 3 times in a row); constant-output collapse (prediction std / target std <= 1e-4 for N consecutive batches, target std > 1e-12); sustained large gradient (pre-clip norm > 1,000, 3 times in a row; an event when fatal, else a warning); non-finite loss / gradients / parameters raise; insufficient validation improvement |
| policy | `off` (nothing recorded), `record` (events recorded), `fail` (the first event raises `TrainingPathology`, a RuntimeError with the Trainer's message) |
| completion gate | accepted iff every epoch ran, optimizer steps = ceil(draws per epoch / batch) x epochs, no health event, every train loss finite; otherwise `failed_gate` |
| pathology flags | `input_independent_output` (per-record errors identical within 1e-9 on >= 5 views), `near_constant_output` (relative spread of the view means <= 1e-3), `own_view_error_at_least_1`, `own_view_worse_than_training_mean`; descriptive: flagged runs stay as finite poor results |
| failure policy | a failure is kept and counted, never replaced, imputed, clipped, dropped or silently retried; with a non-finite record the population mean and interval are `None`, a finite-subset mean is a labelled diagnostic |

`H.KNOWN_PATHOLOGIES` lists the five October runs the detectors must flag (DR Senseiver MIX s1101: input-independent; the
DM CNO-classic runs). The monitors replay recorded values: a stored history has per-epoch values only, so from it only the
epoch-scope loss spike is replayable (`loss_spike_scope: epoch`, the October and S-MIX5 configurations). The health lines
of `src/pdeobs/training.py` are identical to the campaign stack copy that trained the stored runs.

## 3. Two suites as executable plans (`pdeobs.bench.suites_p3`; components O15, F10)

```python
from pdeobs.bench import suites_p3 as S3, suites_p2 as SP
p = S3.plan_prefix_from_task(json.load(open("P6__darcy__ell0025__fno__MXR3_K256__N1800__s1101.json")))
res = S3.run_plan(p, prefix_state_predictor, root=V2, out="new_dir")          # = SP.run_plan; eval/v2eval7_prefix_pass250/
e = S3.plan_e5(1101, reg=1e-3)                                                # E5 arms of one seed
S3.check_e5_against_stored(e, f"{OCT}/runs/E5compose__ns__ell0025__s1101/eval/e5compose", expected_ids=ids, regime_of=reg)
out = S3.run_e5_plan(e, data={"root": V2, "device": "cpu"}, forecast={"checkpoints": {...}})    # over bench.analyses.e125
```

`suite:v2eval7_prefix_pass250` (P6 / V4P6):
- the v2eval7 blocks (rep-0 layouts of the feasible views, the same mask definitions, scorer and score layout) of the
  prefix state `checkpoints/prefix_pass250.pt`;
- that state is saved after 250 x N / records_per_epoch epochs: epoch 50 for N 1,800 and 150 for N 5,400 with 9,000 draws
  per epoch. Its learning-rate schedule phase differs from a 250-epoch run, and the plan says so;
- eval ids `<run id>__v2_test__prefix_pass250__<label>`;
- 14 run groups x 3 seeds (`S3.PREFIX_RUN_GROUPS`). A task without prefix_pass, records_per_epoch, n_train or formal_eval
  v2eval7 is refused. A plan from a task file records the prefix epoch.
- `bench.load` (phase 3a) loads final October checkpoints; it has no option for the pass-250 prefix states: run the plan
  with your predictor of that state. The identity check against stored blocks needs no model.

`suite:e5compose` (E5, NS rough):
- per training seed of the frozen V4-E full_nuhidden FNO: the blocks `true_full`, then per view (U256, C256, L256, U1024)
  `<view>__cov` and `<view>__nearest`. The u0 is reconstructed from the view and fed on the full layout U16384;
- block-contract mask definitions `{"view", "u0", "fed_as", "reg"}`; the reg is the validation choice (`reg=`);
- eval ids `E5compose__ns__ell0025__s<seed>__v2_test__parent_last__<label>`;
- a privileged diagnostic: every arm is a `diag:` key (`diag:e5_compose_cov`, `diag:e5_compose_nearest`;
  `true_full` = `diag:true_u0_fullstate`), never a ranked method (`B.rank` refuses them);
- an `E5Plan` is not an observation-layout plan (no `blocks`): `S3.run_plan` refuses it, and `S3.run_e5_plan` runs it
  through `bench.analyses.e125.run_e5`, the one implementation of the E5 numerics.

`S3.suite(key)` returns the declared view collection of either suite (the routing of `B.suite` after the merge).

## 4. The nine-view training mixture (`pdeobs.bench.policies_p3`; component O03, `mix:mixed_nine_views`)

```python
from pdeobs.bench import policies_p3 as PL3
PL3.policy().to_dict()                                   # spec, seed rule, base view, protocols, the six study rows
m, info = PL3.training_mask(record_metadata)              # the mask of one training record (fixed over the epochs)
PL3.assignment(metadata, train_positions)                 # per-regime component counts (= stage-audit.json)
cfg = PL3.study_config(base_cfg, pde="heat", method="deeponet", epochs=500)   # only name and data.mask change
```

The S-MIX5 study (`mixed-nine-views-20260925`, the matched-budget mixed-pattern control):
- spec: the nine frozen paper views with their campaign arguments, one component each, weight 1;
- component of a training record: cycle position `(regime_sample_index + derive_seed(20260804, "mask_mixture", spec, pde,
  boundary, setting, regime)) mod 9`, the same at every epoch;
- sensors: the component's mask with `derive_seed(20260804, "mask", sample id, protocol)`, i.e. exactly the record's
  sensors under that view's per-pattern row;
- budget: the per-pattern row's recipe. Only `name` and `data.mask` differ from the frozen random_50pct row (500 epochs,
  last checkpoint); the poisson / ufno_2d row ran the settings-v3 200-epoch budget with its recorded patch (lr 5e-4,
  one_cycle).

The masks come from the package's own mixture path (`pdeobs.mask_specs`, `BenchmarkDataset._spec_mask`), whose files are
byte-identical to the release that the study used. `mix:mixed_nine_views` is training only: `policy().as_test_input()`
refuses, and the study scored the nine frozen views. Training is not ported here. The study ran the pinned one-setting v7
runner through `tools/mixed_pattern_study`; a retrained row is a reproduction (class T4).

## 5. Command line

```
python -m pdeobs.bench suite-plan v2eval7_prefix_pass250 (--task P6_TASK.json | --dataset KEY [--parent RUN]) --out plan.json
python -m pdeobs.bench suite-plan e5compose --seed 1101 [--reg 0.001] [--task E5compose__ns__ell0025.json] --out plan.json
python -m pdeobs.bench health gate --run-dir <October root>/runs/<run id>      # exit 0 equal, 1 different, 4 not found
python -m pdeobs.bench health describe
python -m pdeobs.bench mixture describe | config --base BASE.json --pde P --method M --epochs E --out study.json
```
Standalone: `python -m pdeobs.bench.cli_p3b ...` (merged: `python -m pdeobs.bench ...`).

## 6. Tests and what remains

Tests: `tests/test_bench_p3b_*.py`.
- 36 synthetic tests need no data. They include the M12 predictor against the campaign retrieval core record by record,
  the M12 receipt core on constructed stored files (with a perturbed copy that must fail), the S-MIX5 masks against
  `BenchmarkDataset._spec_mask`, and the study configs against the stored receipts of `results/mixed_pattern_study`.
- One post-merge test checks that the fragment was applied. It skips until then.
- The data tests skip without their variables. Skips are not passes.

| Variable | Test |
|---|---|
| `PDEOBS_PAPER_DATA` + `PDEOBS_BENCH_REB_RESULTS` | M12: Heat R50 vs `rev_overlap_v1` |
| `PDEOBS_PAPER_DATA` | O03: per-regime component counts of the five stored rows (metadata only) |
| `PDEOBS_OCT_ROOT` | T09: stored completion verdicts |
| `PDEOBS_BENCH_REX_RESULTS` | T09: STATIC-5 flags from the aggregate's own per-record tables |
| `PDEOBS_BENCH_V2_ROOT` + `PDEOBS_OCT_ROOT` / `PDEOBS_OCT_IMPORT_ROOT` | O15: stored prefix blocks |
| `PDEOBS_BENCH_V2_ROOT` + `PDEOBS_BENCH_E5_ROOT` | F10: stored E5 blocks |

Pending: the receipts P3B-M1, P3B-T1-T3, P3B-S1, P3B-S2 and P3B-O1 of `reproduce/bench/receipts_p3b.md`.
