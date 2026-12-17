# `pdeobs.bench` phase 2a: classical references, evaluation plans, training policies, XW256

This page documents the phase-2a additions to `pdeobs.bench` (API `pdeobs-bench/1`). `docs/bench.md` links its sections
at the places named in `src/pdeobs/bench/_fragments/p2a.json` (section 7 there is the phase-2 index). All of it is own code ported from the
October, follow-up and expansion campaigns with the same arithmetic. No existing module changes behaviour.

Status: the code is on a local review branch. Its receipts (R01, R05, R07, R15 of the API inventory) have not run, so no
number produced through these modules is yet a verified replay of a stored result.

## Classical references and their selection rules (`pdeobs.bench.classical`; components M08, M09, M10, T08)

```python
from pdeobs.bench import classical as CL
train = CL.records(B.dataset(key, root=V2, part="train"), "U256")          # float32 targets, as the campaign stored them
dev = {v: CL.records(B.dataset(key, root=V2, part="validation"), v) for v in CL.VIEWS_DEV}
test = B.dataset(key, root=V2, part="test")
out = CL.run_v4cls(train, dev, lambda v: CL.records(test, v))             # = runs/V4cls__<key>__<ell>/v4_classical.json
ref = CL.fit_reference("cov_linear", train, dev)                          # the fitted reference; ref.predictor() for bench.predict
```

| Runner | Campaign task | What it fits and selects (validation only) |
|---|---|---|
| `run_p3` | `P3cal__*` (rev8k/v2classical.py) | POD at rank 128; gappy POD rank x reg by `rule:p3_gappy` |
| `run_v4cls` | `V4cls__*` (rev8k/v4classical.py) | POD at 2,048 modes (static) / 512 (NS); gappy ranks 16-512 (`rule:gappy_rank_reg`), then the covariance reg (`rule:cov_reg_grid`); views absent on the grid skipped |
| `run_n1` | `N1cls__*` (rev8k/nclassical.py) | `cov_n1`: eigenvalue / isotropic priors x rank 32-2,048 and the untruncated covariance, reg over 1e-10..1 (`rule:n1_cov_reg`); nested training sizes |
| `run_n2` | `N2cls__*` | clean-fixed and noise-aware regularisation (`rule:n2_noise_aware`, the `n2_val_noise` draw) |
| `run_n7` | `N7cls__*` | the references on the sealed confirmation parents (never fitted on) |
| `info_ext_rows` | REV-INFO-EXT (reb/analyze_information.py) | `cov_oct`, `cov_pinv`, `cov_fixed_noise`, interpolation, nearest fill, gappy POD of one record |

The arithmetic is the campaign's, operation by operation:
- Targets are kept in float32, the storage dtype, and every fit, solve and error is computed in float64 from them.
- The POD basis is `pod_eig`: syevr of the Gram matrix, or a covariance accumulated with dsyrk over chunks of 500 records
  when there are more rows than cells (NS frames 1-3).
- Each estimator keeps its own solve:
  - `cov_linear`: K-space Cholesky;
  - `cov_n1` / N2 / N7: `cov_multi`, an eigendecomposition of the smaller system;
  - the N2 test: eigh of S C S^T;
  - INFO-EXT: `pdeobs.revision.information.Layout`.
- A choice is the first minimum in candidate order. A failed solve scores `inf` in the selection and is never dropped.

The runners return `per_record_full` (unrounded) and `per_record` (rounded as the stored files: 7 decimals for P3 /
V4cls, 8 for N1 / N2 / N7). `fit_reference(...).predictor()` follows the bench predictor convention, but `bench.predict`
stores float32 predictions. Errors computed from them differ from the float64 campaign errors at the float32 rounding
level, so use the runners for exact replays.

Not ported here: the E1 regulariser curves (rev8k/rpbdiag.py, analysis A07) and the INFO-EXT tables (analysis A02).

## Evaluation plans (`pdeobs.bench.suites_p2`; component O15 with O06-O09)

```python
from pdeobs.bench import suites_p2 as SP
p = SP.plan("n2noise", dataset="v2:poisson_ell0025_ref128", parent_run_id=run,
            noise_record=f"{OCT}/config/v2_noise_scale/v2_poisson_ell0025_ref128.json")
p = SP.plan_from_task(json.load(open("N4ev__n4shift__....json")))      # a campaign evaluation task file
res = SP.run_plan(p, predictor, root=V2, out="new_dir")               # eval/<suite>/<label>.score.json + summary.json
SP.compare_with_stored(res["scores"], f"{OCT}/runs/{p.eval_id}/eval/{p.suite}")
```

A plan fixes, from identities and frozen records only:
- the evaluated record set: the parent's slice, or for `n4shift` the test split of the other construction
  (ell009 <-> ell0025);
- the population (`v2_test`, `v2_confirm`, `rpb_ood`) and the expected count;
- per block:
  - the stored label;
  - the layout and replicate;
  - the noise: level, realization, seed rule (`n2` / `p7`) and the frozen s_train of the evaluated slice;
  - the mask and noise definitions that the campaign wrote into the block contract.

Plans exist for `v2eval7`, `v2noise14`, `n2noise`, `n3geom`, `n4shift`, `n5nested`, `n7confirm`, `rpbood`, `v2full1`,
`x5nested`, `x5geom`, `x5noise` and `x5eval7`. The x5 suites take their views from `frozen_rpb_geometry.json`, and
`plan` refuses views that differ from `bench.suites.x5_views`. `x5noise` refuses a declaration whose s_train differs
from the root record.

`run_plan` writes the campaign's score layout:
- per-record `[id, error, regime]` and `mean_by_regime`;
- the E2 data-consistency split, only on valid static clean blocks;
- the eval id `<eval id>__<population><tag>__<label>`, where the tag is `__parent_last` for evaluation-only tasks.

Scoring is `rev8k_strict_v1` with float64 targets. `check_plan_against_stored` checks the T0 identity of a plan with a
stored evaluation directory without any model (labels, eval ids, ordered ids, regimes).

## Training policies (`pdeobs.bench.policies`; components T03-T06, O03, O05, O11)

```python
from pdeobs.bench import policies as PL
pol = PL.from_run_id("E6__poisson__ell0025__fno__GJ2__nearest__s1101")   # augmentation, fill nearest, train_scalar
pol = PL.from_task(json.load(open("V4P6__....json")))                   # every campaign training task
masks = PL.epoch_masks(PL.policy("mix:MXR3_K256"), "poisson", parents, epoch, positions=pos)
rec = PL.train(PL.run_spec(run_id), data_root=V2, out="new_dir", device="cuda")   # reproduction path D
```

| Kind | Rule |
|---|---|
| specialist | the parent's fixed rep-0 layout |
| mixture | component `(j + epoch) mod q`; j over the whole training list (a nested subset keeps the full-list ranks); positions re-drawn for epoch >= 1. Old data: MXF3 / MXC3 / MXR3 on the paper view bank. PIV MXR2 (REV-REAL) |
| augmentation | GJ2_K256: a fresh within-bin jitter per (parent, epoch) |
| full_state | U16384 on the 128^2 periodic grid (V4-E); the old FULL protocol |

The one-factor modifiers:
- `fill="nearest"`;
- `normaliser="train_scalar"` with `loss="nmse"`;
- `train_size` + `records_per_epoch` + `prefix_pass` (P6 pass sampler, fixed optimizer horizon);
- `noise` (P7 levels 0 / 0.01 / 0.05 x s_train per record and epoch);
- `grid` 64 / 256 (N8);
- `param_channel` hidden / supplied.

Rules:
- `h0_lr_rule`: D-0005; an exact tie keeps 1e-3.
- `v2_dev_lr_rule`: D-0025; a failed candidate is unsuitable, and an exact tie keeps the larger LR.

`train` generalises `reproduce/october/train_run.py` to every V2 / RPB policy over the public trainer. It reproduces the
campaign's epoch loop (sampler.set_epoch, last.pt every epoch, the P6 prefix checkpoint) and its completion gate.
- A retrained model is a reproduction (receipt class T4), never an equivalence receipt.
- Old-data and PIV trainings, CNO classic and Senseiver are refused: they need the T02 bridge and the part-B adapters.
- The (index, epoch) dataset class is created at run time. DataLoader workers therefore need the fork start method (the
  Linux default).

## XW256 near-wake exclusion (`pdeobs.measurements.regions`; component O12)

```python
from pdeobs.measurements import realpdebench as R, regions as RG
V, info = R.load_support(STORE)
E = RG.region_from_support(info)                         # 1,683 cells: columns 46-96 x rows 17-49
RG.check_region(E, V)                                    # the freeze checks (|V \ E| = 5,226)
inp, ref = RG.xw_inputs(R.load_prepared(STORE, "test_in"), "test_in", V, info, E)
part = RG.partition_errors(prediction, ref, E)           # rel_E_hidden / rel_outE_hidden per record
```

The frozen rule, from `frozen_xw256.json` (decision E-0007):
- E is the set of cells with 0.75 D < x - x_c <= 5 D and |y - y_c| <= 1.5 D.
  - The offsets are measured from the train-frozen cylinder centre, in metres on the anisotropic grid.
- XW256 is the first 256 cells outside E of the record's U permutation of V (the REV-REAL generator).
  - So XW256 keeps every U256 sensor that lies outside E.
- It is labelled a synthetic acquisition intervention on measured fields, not an observed device failure.
- The scoring support stays V.

`partition_score` adds the partition to the measurement-interface report.

Three arithmetic options:
- `partition_errors` uses the measurement scorer's float64 arithmetic by default;
- `arithmetic="torch_float32"` gives the campaign's network arithmetic;
- `vector_scores` gives the campaign's classical arithmetic on the (u, v) vector restricted to V.

`fit_classical`, `classical_selection`, `classical_predictions` and `classical_rows` are the REAL-5 classical
references:
- selection on validation records 0, s, 2s, ...;
- the covariance reg by np.argmin;
- the gappy POD by the first strict minimum over ranks, then regs.

Command line: `python -m pdeobs.measurements.regions check --store STORE [--frozen frozen_xw256.json]` and `convert`.

The rule and the code are MIT. They are applied to CC BY-NC 4.0 data that PDE-OBS never redistributes.

## Status of phase 2a

- Served now:
  - the classical references M08 / M09 / M10 and their rule semantics (T08);
  - executable plans for the suites listed above;
  - the training policies T03-T06 (masks, samplers, noise, channels, the training entry);
  - XW256 (O12).
- Command line through `pdeobs.bench.cli_p2a`: `plan`, `plan-task`, `policy`, `classical`, wired into
  `python -m pdeobs.bench` (also standalone: `python -m pdeobs.bench.cli_p2a`).
- Tests: `tests/test_bench_p2a_*.py`. The 28 synthetic tests need no data. The 5 campaign fixtures (the campaign code in
  a separate process) skip without `PDEOBS_CAMPAIGN_CODE`, `PDEOBS_REX_CODE` and `PDEOBS_REB_CODE`. The 5 data tests skip
  without `PDEOBS_BENCH_V2_ROOT`, `PDEOBS_OCT_ROOT`, `PDEOBS_BENCH_PIV_STORE` and `PDEOBS_REAL5_FROZEN`; one of them
  trains a model for one epoch on 8 records (CPU), so set these variables only inside a compute job.
- Pending: the receipts R01 (masks), R05 (plans with network predictors, needs `bench.load` of part B), R07 (classical
  refits) and R15 (XW256). Until they run, `receipt_status` is `planned`.
