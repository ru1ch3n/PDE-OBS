# Use every PDE-OBS component: `pdeobs.bench` (API `pdeobs-bench/1`, phases 1, 2 and 3)

`pdeobs.bench` is one documented interface to the components of the paper, the October revision, the follow-up and the
expansion studies. Phase 1 contains the catalogue of all 89 components, the data, observation, evaluation, statistics
and rules APIs, and three analyses (`transfer_dc`, `deploy`, `info`). All of them run on code that is already in this
package or on small own-code ports. The namespace only adds code: no existing module changes behaviour, and
`pdeobs.api`, `pdeobs.measurements` and `pdeobs.revision` keep their versions.

Phase 2 adds three parts, each with its own page (section 7 is the index):
- [part A](bench_p2a.md): classical references and their selection rules, executable evaluation plans, training
  policies, the XW256 near-wake exclusion;
- [part B](bench_p2b.md): forecasting (the KS 1-D family, the 1-D networks with their gate, the PDE-FIND hybrid, the
  forecasting references, the full-state control);
- [part C](bench_p2c.md): the fail-closed adapters (CNO classic, Senseiver), the internal campaign bridge, RINO, the SDIFT
  readers and the SUB / OVERLAP / INFO-EXT / INFO-fix / E1 / E2 / E5 analyses.

Phase 3 adds four parts, each with its own page (section 7 is the index):
- [part 3a](bench_p3a.md): the October checkpoint loader `bench.load` (October FNO M03, Voronoi-CNN M04) and the helpers
  of its receipt R05;
- [part 3b](bench_p3b.md): the observation-only retrieval predictor (M12), the health checks and the failure policy (T09),
  the suites `e5compose` / `v2eval7_prefix_pass250` as executable plans, the S-MIX5 training mixture `mix:mixed_nine_views`;
- [part 3c](bench_p3c.md): the COST timing protocol (A06) and the T7 / E4 confirmation statistics (A10);
- [part p3d](bench_p3d.md): the x5 policies and choosers (T07), the x5 study aggregations STATIC-5 / FORECAST-5 / REAL-5
  (A13) and the reader of the October old-data H-block results (T02, results only).

The status of this document: the code is on a local review branch. The phase-1 receipts have run on the cluster (every
phase-1 path has a passing receipt). The phase-2 receipts (parts A, B, C) and the phase-3 receipts (parts 3a, 3b, 3c, p3d)
are planned: every phase-2 card says `receipt_status: planned` and every phase-3 card `planned (phase-3 cluster checks)`,
so no number produced through a phase-2 or phase-3 module is yet a verified replay of a stored result.

## 1. Principles

These come from `pdeobs.measurements`:

- `predict(predictor, inputs)` accepts target-free inputs only. Its output records `reference_used: false` and the
  SHA-256 of the inputs.
- A score exists only after `score(prediction, targets)`, where the targets are a separate object and a separate file.
- Selection APIs (`SelectionRule`, `select`, `check_selection_population`) accept only `train`, `validation`,
  `dev_train` and `dev_val`. They refuse `test`, `confirm`, `ood`, `test_in` and `test_out`. The sealed V2 confirmation
  set (`confirm`) is never used for a fit or a choice.
- A rule is frozen before the data it judges (`freeze`, `require_frozen`). Results are written once.
- Every number keeps its labels: cohort, method status (qualified / labelled adaptation / unqualified / privileged
  diagnostic / reference) and permission codes.
  - Aggregates refuse to pool across cohorts.
  - Aggregates refuse to rank a privileged diagnostic (`diag:`).
  - The development seed 9101 and the post-hoc seeds 1104 / 1105 never enter a mean.
- Failures stay in the population. A non-finite record is counted, never dropped or replaced. The failure policy and the
  training health checks are `bench.health` (`bench.health.FAILURE_POLICY`; [part 3b, section 2](bench_p3b.md)).
- The command line runs the same code as the API: `python -m pdeobs.bench --help`.

## 2. Catalogue and keys

```python
from pdeobs import bench as B
B.list("observations", status="bench")       # component cards (filters: availability, tier, cohort, study, status)
B.describe("O08")                             # card: tier, availability, status, licence, permissions, cohorts, receipts
B.require("method:cno_classic")               # the M05 card (availability adapter, NVIDIA non-commercial activation): running it
                                              # needs your checkout and an upstream lock (bench.adapters.cno, part C)
B.require("analysis:static5")                 # the A13 card (part p3d: the x5 study aggregations)
B.require("method:sdift_local")               # raises Unavailable: results-only (the upstream SDIFT code has no licence)
B.list_entries("suites")                      # registry entries "namespace:label"
```

Every component has a card, including those that cannot run here.

| Field | Values |
|---|---|
| Tier | P0 public already; P port; A fail-closed adapter; B campaign bridge; R results only; X out |
| Availability | public, adapter, bridge, results_only, withheld, status_only |
| Status | `bench` (served here, phase 1, 2 or 3), `existing` (documented API elsewhere in the package), `phase2` (planned; no card or entry holds it since the phase-3 merge), `results_only`, `withheld`, `status`, `excluded` |
| Receipts | R01-R19 of the inventory, or `c147` (the measurement-interface verification); `receipt_status` `planned` until a phase-2 receipt has run, `planned (phase-3 cluster checks)` until a phase-3 receipt has run |
| Registries | datasets, observations, suites, methods, diagnostics, policies, scorers, statistics, analyses, cohorts, grids (phase 2: `grid:regular_2d`, `grid:periodic_2d`, `grid:periodic_1d`, the last a provisional label) |

`python -m pdeobs.bench catalog-md --out docs/bench_catalog.md` generates the full catalogue page.

Keys are `namespace:label` and are case-insensitive.
- A bare label is accepted only if it is unique.
- Known identity traps are always refused as bare labels: `MXR3` (old MXR3, `mix:MXR3_K256`, the KS analogue),
  `MXR2` (REAL vs RPB), `P4n` (October vs November), `U256` / `C256` / `G256` (V2 vs PIV).
- Aliases go one way only, and a warning names both keys (`method:senseiver` -> `method:senseiver_v2`).

## 3. Data

```python
ds = B.dataset("v2:poisson_ell0025_ref128", root=V2_STORE, part="test")   # RecordSet: ids, parent ids, regimes, receipt
rpb = B.dataset("rpb:poisson_rpb_ref128", root=RPB_STORE, part="ood")      # stored on 64^2 (grid=128 is refused)
inp, ref = B.measured(PIV_STORE, part="test_in", view="U256")              # pdeobs.measurements (MeasurementInputs, reference)
```

- V2 and RPB records go through `pdeobs.revision.data.v2_config` / `v2_split`. These are the records, order and split
  receipt of `reproduce/october/score_method.py`.
- Resolution views exist for Poisson rough and NS rough only: `grid=64 | 256`.
- `paper:<pde>` wraps `pdeobs.api.load_dataset`.
- `dev_partition` is the executed development split (1,500 / 300, seed 9101).
- The KS 1-D data: `B.dataset("pf5:ks_v1", root=KS_STORE, part="test")` returns the KS records of `bench.forecast.ks1d`
  (parts train / validation / test / dev_train / dev_val; grid kind `grid:periodic_1d`, contract `pdeobs-bench-ks1d/1`).
  See [part B, section 2](bench_p2b.md).
- The XW256 near-wake exclusion region of the PIV case and its scoring partition are `pdeobs.measurements.regions`. See
  [part A, "XW256 near-wake exclusion"](bench_p2a.md).

## 4. Observation operators, suites, noise and thinning

```python
op = B.observation("v2:C256", rep=0)               # U / C / L / G <K>, GT<d><x|y>_K256, GJ<r>_K256_r<q>
blk = B.masks(op, pde="poisson", parents=ds.parent_ids)              # identities only; blk.digests = packed-mask sha256
mix = B.masks("mix:MXR3_K256", pde="poisson", parents=train.parent_ids, regimes=train.parent_regime, epoch=3)
B.suite("n2noise").labels()                         # the stored block labels, e.g. "U256__noise0.01__q2"
op, pert = B.perturb(op, noise=B.NoiseSpec(0.01, 2, "n2", s_train=rec["s_train"]))
inp = B.inputs(ds, op, perturbation=pert)           # FieldInputs: values NaN where not observed, no target
```

- The `paper`, `general`, `custom` and `stored` namespaces wrap `pdeobs.api`. `ObservationSpec.from_api` / `to_api`
  keep the api `observation_id`.
- A V2 layout belongs to the parent, so the three ell records of a parent share it. Nested `U<K>` sets are prefixes of
  one ordering. The Dirichlet ring is never observed.
- Training-only operators (`mix:`, `v2aug:GJ2_K256`) produce masks per epoch but are refused as test inputs.
- Noise (`bench.noise`) is a port of the October rules:
  - sd = level x s_train on the visible values only, before any fill;
  - seeds are identity hashes, the same for every method (`n2`: `h64("n2_test_noise", pde, record, view, level, rep)`;
    `p7`: `h64("p7_test_noise", pde, record, view, level)`);
  - `read_noise_scale` reads the frozen s_train record.
- Thinning (`bench.thin`) is a port of `reb/thin.py`: a uniform fixed-count subset of the acquired locations, 8 draws.
- Suites are defined from the campaign constants: `v2eval7`, `v2noise14`, `n2noise`, `n3geom`, `n4shift`, `n5nested`,
  `n7confirm`, `rpbood`, `v2full1`, `old9`, `h5`, `x5nested` / `x5geom` / `x5noise` (the RPB 64^2 rules) / `x5eval7`,
  `pf5_primary` / `pf5_supplementary`, `real4`, `rino30`, and (phase 2) `ks_primary` / `ks_supplementary`.
- Phase 2: the suites become executable evaluation plans (`B.plan`, `B.run_plan`, the stored block labels, eval ids and
  score layout; [part A, "Evaluation plans"](bench_p2a.md)). The KS layouts `ks1d:KU64` ... and the KS training mixture
  `mix:ks_MXR3` give (N, 128) masks through `B.masks` ([part B, section 2](bench_p2b.md)). The SUB thinning arms are
  `bench.analyses.sub.suite("sub_grid" | "sub_v2")` ([part C, section 5](bench_p2c.md)).
- Phase 3, part 3b: `e5compose` and `v2eval7_prefix_pass250` are executable plans too (`bench.suites_p3`; `B.suite` returns
  their views). `v2eval7_prefix_pass250` is the v2eval7 blocks of the P6 / V4P6 prefix state; `e5compose` holds privileged
  diagnostic arms only (`diag:e5_compose_cov`, `diag:e5_compose_nearest`, `diag:true_u0_fullstate`), never ranked
  ([part 3b, section 3](bench_p3b.md)). The S-MIX5 nine-view training mixture `mix:mixed_nine_views` is training only; its
  masks come from the record metadata through `bench.policies_p3.mask_block` (`B.masks` refuses it, it needs no parent
  ids; [part 3b, section 4](bench_p3b.md)).

## 5. Prediction and scoring

```python
pred = B.predict(B.from_callable(fn, name="my_method", fill="nearest"), inp)   # fn(values, available, context)
rep = B.score(pred, B.targets(ds), scorer="rev8k_strict_v1")
```

| Scorer | What it computes |
|---|---|
| `rev8k_strict_v1` | the revision block scorer, unchanged: id alignment, float64 relative L2 joint over the frames; a non-finite prediction makes the block invalid |
| `rev8k_stationary_1` | raw / observed / hidden / data-consistent / hid_rel, for static noise-free recovery only |
| `pf5_joint_h3` | joint and per-horizon forecast error; a non-finite record is a counted failure that stays in the population |
| `pdeobs_measurements_1` | delegates to `pdeobs.measurements.score` |

**Arithmetic of `rev8k_strict_v1`.** The October evaluation blocks were scored from two inputs: the float32 predictions
stored in the block file, upcast to float64; and the float32 dataset targets, upcast to float64 (`target.double()`).
The error `||p - t|| / max(||t||, 1e-12)` was then computed per record in float64, over the flattened record.

`B.score` does the same by default (`targets_dtype="float64"`). It casts the targets to float64 before scoring, so a
stored October block re-scores bit for bit: the same operands and the same reductions give the same values.
- `B.targets` keeps the stored float32 values; the cast happens in the scorer.
- The opt-in `targets_dtype="as_given"` (CLI `--targets-dtype as_given`) scores the targets in their own dtype. With
  float32 targets, `||t||` is then accumulated in float32. The errors then differ from the stored October values by a
  rounding-level amount: about 1e-7 relative over 128^2 or 64^2 records.
- The report records the arithmetic used under `summaries["arithmetic"]`.

The other scorers always compute in float64.

The built-in predictors `zero_fill` and `nearest_fill` are labelled references. Phase 2 adds:
- fitted classical references with their validation-selected settings: `B.classical.fit_reference(...).predictor()` and
  the exact float64 runners `run_v4cls`, `run_p3`, `run_n1`, `run_n2`, `run_n7` ([part A, "Classical references and their
  selection rules"](bench_p2a.md));
- forecasting predictors: `B.forecast.predictors` (`B.method(key)` returns the method card of a forecasting key with its
  constructor; [part B](bench_p2b.md));
- the fail-closed adapters `bench.adapters.cno` / `bench.adapters.senseiver` and RINO `bench.rino` ([part C](bench_p2c.md)).

Phase 3 adds:
- the October FNO / Voronoi-CNN checkpoints through `bench.load` (below; [part 3a](bench_p3a.md));
- the observation-only retrieval forecaster `method:retrieval_obs` (and the extra-training-information arm
  `method:retrieval_obs_extended_bank`): `bench.forecast.retrieval_obs`, target-free, permission P-FCST, the setting chosen
  on the development partition before any test record; `B.method(key)` returns its method card
  ([part 3b, section 1](bench_p3b.md)).

**Loading October checkpoints** ([part 3a, "Loading October checkpoints"](bench_p3a.md); components M03, M04). `B.load` is
a module whose call is `B.load.load(key, checkpoint, ...)`:

```python
p = B.load("method:fno_v2", "weights.pt", recipe="V4C__poisson__ell009__fno__U256__s1101",
           models_manifest="models_manifest.part-1.json")                   # public weights: the published digest
p = B.load.load_run("<October root>/runs/<run id>", trust_checkpoint=True)  # a campaign run: its completion record
pred = B.load.predict(p, B.inputs(ds, B.observation("v2:C256")))            # target-free; every input check first
```

- A run id resolves to its frozen recipe (`configs/paper/october/recipes.yaml`); `load_run` takes the run's identity task.
  The networks are the public October ones (`revision.models.build_model`: CompactFNO2d, the Voronoi-CNN port), with the
  V4 NormWrap and the rollout wrapper where the recipe has them.
- Fail closed: the checkpoint SHA-256 must equal `expected_sha256=`, the models manifest or the run's completion record;
  the state loads strictly; the V4 normaliser buffers must equal the frozen records (never recomputed); grid, channel,
  PDE, task and fill are checked before a forward pass.
- `fft="auto" | "native" | "cufft_compat"` (the cuFFT-compatible CPU transform of `pdeobs.revision.fftcompat`; a CPU replay
  is class T3). `B.load.load_rev_real` returns the REV-REAL 2-channel `pdeobs.measurements` predictor after the digest check.
- The Voronoi-CNN is a port of kfukami/Voronoi-CNN @99f043dc: upstream Apache-2.0; its README asks for academic research
  use only, and every Voronoi-CNN predictor card repeats this condition.
- Refused here: CNO classic and Senseiver (their part-C adapters), the V4-E parameter-channel runs (results only), the
  old-data runs (T02). The receipt R05 helpers are `bench.load_receipts` (`replay`, `r05_sample`).

## 6. Per-record tables, statistics, rules and analyses

```python
t = B.per_record("per_record/v2eval7.csv.gz")      # also grid per_identity jsonl.gz, rev_* csv, rev8k score.json
s = B.read_score_json("eval/v2eval7/U256__rep0.score.json", run_id=run, view="U256__rep0")   # [id, error] or [id, error, regime]
res = B.resamples(ids, regimes, preset_key="st5_frozen")            # == pdeobs.revision.stats.ParentResamples
cmp = B.paired(t.filter(run_id=a).view("U256__rep0"), t.filter(run_id=b).view("U256__rep0"), res)   # d = a - b
fr = B.freeze("comparisons", rule, "frozen.json", before="before any test score of the runs is read")
B.analyze("deploy", config, out="new_dir")         # also "transfer_dc" and "info"; phase 2 / 3 keys below
```

Statistics presets (`B.PRESETS`):

| Preset | Unit / strata | B, seed |
|---|---|---|
| `oct_t7` | parent / regime | from the T7 task file |
| `rpb_e4` | parent / one regime | B 2000; seed from the E4 task file |
| `st5_frozen` | parent / regime (V2), none (RPB) | 10000, 20261110 |
| `pf5_fc5` | record / regime (2D), none (KS) | 10000, 20261109; the campaign's own loop, `pf5_paired` |
| `grid_tools` | identity / regime | 5000, 20260926 |
| `sub` | parent / regime | 2000, 0 |
| `real_runs` | physical run / none | 2000, 0 |

Analyses:
- `transfer_dc`: D, C, C/D and C - D of layout specialists.
- `deploy`: deployment risk under the frozen equal / skew_U256 weightings. It is a port of the expansion campaign's
  numpy core. The collection of specialists is a separate row. No policy is selected on test.
- `info`: coverage and Gaussian information of layouts, over `pdeobs.revision.information` (the information-measure module).
- Phase 2 ([part C](bench_p2c.md)): `sub` (thinning SUB), `overlap` (nearest-state audit), `info_ext` / `info_fix`
  (INFO-EXT, INFO-fix I1-I10), `e1_rpb_ood`, `e2_dc_transfer`, `e5_compose` (the October post-hoc analyses E1 / E2 / E5;
  the E5 arms are privileged diagnostics). `B.analyze(key, config, out=...)` runs every one of them. Phase 3c: cost (A06,
  the COST protocol), t7_confirm / e4_rpb_paired (A10) ([bench_p3c.md](bench_p3c.md)). Part p3d: `static5`, `forecast5`,
  `real5` (A13) ([bench_p3d.md](bench_p3d.md)).
- **Confirmation statistics T7 and E4** ([part 3c](bench_p3c.md); A10, `bench.analyses.confirm`): `B.analyze("t7_confirm",
  ...)` is `rev8k/n7stats.py` (600 confirmation parents per slice, the regime-stratified parent bootstrap, the 1,425 C1
  comparisons of `cov_n1` against every neural model, C2-C5); `B.analyze("e4_rpb_paired", ...)` is `rev8k/rpbstats.py`
  (RPB in-distribution and OOD separately, plain bootstrap B 2,000, seed 20261016). Both read stored per-record errors
  only, over E06 (presets `oct_t7` / `rpb_e4`) and E08 (per-record tables); population guards refuse duplicated ids,
  incomplete blocks and changed denominators.
- **Cost timing** ([part 3c](bench_p3c.md); A06, `bench.analyses.cost`): the COST timing protocol (frozen definitions,
  plans and protocol digests, the timers, the readers of the stored timing records, the R19 protocol check). A timing is a
  record of the environment it ran in (class T5): it is never replayed, never compared as a number and never selects a
  model. No SDIFT code: `sdift_cost` times your own stages.
- **x5 policies and choosers** ([part p3d](bench_p3d.md); T07, `bench.policies_x5`): the STATIC-5 screens and chooser
  (`rule:st5_chooser`), the X5F nearest-fill arms (`policy:x5f_nearest_fill`), the FC5 2-D CNO H0 rule
  (`rule:fc5_cno_h0`), the RINO x5B plan and recipe rule (`rule:x5b_recipe`), the SDIFT fc5 T choice (`rule:sdift_t`;
  rules only). The rules of the cluster chooser tools are derived (`policies_x5.DERIVED_RULES`, `ASSUMPTIONS`).
- **Study aggregations STATIC-5 / FORECAST-5 / REAL-5** ([part p3d](bench_p3d.md); A13, `bench.analyses.x5` with
  `x5_static5`, `x5_fc5`, `x5_real5`): coverage, the frozen named comparisons (no new score is read before the freeze),
  the FORECAST-5 slots and tables, the REAL-5 N1-N6 comparisons; pure functions over stored files, every root an argument
  or an environment variable.
- **October old-data H-blocks** ([part p3d](bench_p3d.md); T02, `bench.results_oct_old`): a results-only reader of the
  stored H0 / H2 / P2 / H3 / H5 / H7 per-record results with their labels (cohort `oct_old` / `oct_posthoc`, method status,
  permissions, checkpoint status). There is no executable training path (PI decision 7: the campaign bridge).
- Training policies (mixtures, one-factor variants, the LR rules, `B.policies.train`): [part A, "Training
  policies"](bench_p2a.md). Training health checks, the completion gate and the pathology detectors: `bench.health`
  ([part 3b, section 2](bench_p3b.md)).

## 7. Phases 2 and 3: modules and pages

| Part | Page | Modules | Components | Command line |
|---|---|---|---|---|
| A | [bench_p2a.md](bench_p2a.md) | `bench.classical`, `bench.suites_p2`, `bench.policies`, `measurements.regions` | M08-M10, T03-T06, T08, O03, O05-O09, O11, O12, O15 | `python -m pdeobs.bench plan / plan-task / policy / classical`; `python -m pdeobs.measurements.regions check / convert` |
| B | [bench_p2b.md](bench_p2b.md) | `bench.forecast` (ks1d, grids, solvers, pdefind, encoders, evaluate, baselines, neural1d, control, predictors, receipts) | D10, O13, F01-F04, F06-F10 | `python -m pdeobs.bench forecast ...` |
| C | [bench_p2c.md](bench_p2c.md) | `bench.adapters` (upstream, cno, senseiver, external, campaign), `bench.rino`, `bench.rino_store`, `bench.sdift`, `bench.analyses.{sub, overlap, info_ext, info_fix, e125}` | M05-M07, F05, A02, A04, A05, A07, A08, F10 (E5) | `python -m pdeobs.bench adapters ...`; `python -m pdeobs.bench analyze <key>` |
| 3A | [bench_p3a.md](bench_p3a.md) | `bench.load`, `bench.load_receipts` | M03, M04 (+ M11, O15 notes) | `python -m pdeobs.bench load / load-replay / r05-sample` |
| 3B | [bench_p3b.md](bench_p3b.md) | `bench.forecast.retrieval_obs`, `bench.health`, `bench.suites_p3`, `bench.policies_p3` | M12, T09, O03 (`mix:mixed_nine_views`), O15 (`v2eval7_prefix_pass250`), F10 (`suite:e5compose`) | `python -m pdeobs.bench suite-plan / health / mixture` |
| 3C | [bench_p3c.md](bench_p3c.md) | `bench.analyses.cost`, `bench.analyses.confirm`, `bench.cli_p3c` | A06, A10 | `python -m pdeobs.bench confirm t7 / e4`; `python -m pdeobs.bench cost protocol / plan / check / read / stages / t8-classical / freeze` |
| 3D (p3d) | [bench_p3d.md](bench_p3d.md) | `bench.policies_x5`, `bench.analyses.x5` (+ `x5_static5`, `x5_fc5`, `x5_real5`), `bench.results_oct_old` | T07, A13, T02 (results only) | `python -m pdeobs.bench x5 ...`; `python -m pdeobs.bench oct-old` |

The phase-3 command lines are wired into `python -m pdeobs.bench` (`bench.cli_p3a` ... `bench.cli_p3d`) and also run
standalone (`python -m pdeobs.bench.cli_p3a` ...).

Where the parts meet:
- one implementation of the October covariance kernels (`pod_eig`, `ridge_multi`, `cov_multi`) and of the INFO-EXT
  estimators: `bench.classical` (part A); the E1 analysis and INFO-EXT (part C) call it;
- the cards F07 / F09 are part B's (PF5 references) and list the October V2 dynamic references of part A; A02 is part C's
  and lists the INFO-EXT estimators of part A;
- `pf5:ks_v1`, `ks1d:<layout>`, `mix:ks_MXR3` and `suite:ks_*` route to `bench.forecast.ks1d` from `B.dataset`,
  `B.observation`, `B.masks` and `B.suite`;
- phase 3: the O15 card carries the notes of 3A (network replays of the plans, receipt R05) and 3B (the prefix suite);
  the M12 predictor (3B) and the OVERLAP audit (part C, A05) share one retrieval core, `bench.analyses.overlap`; the E5
  suite plan (3B) runs through `bench.analyses.e125.run_e5` (part C); the T7 / E4 statistics (3C) run on E06 / E08; the x5
  choosers (p3d) use the H0 rule of part A (`bench.policies.h0_lr_rule`) and the RINO choices of `bench.rino`;
  `suite:e5compose` / `suite:v2eval7_prefix_pass250` route to `bench.suites_p3` from `B.suite`, `mix:mixed_nine_views`
  to `bench.policies_p3` from `B.observation`, and `method:retrieval_obs*` to `bench.forecast.retrieval_obs` from
  `B.method`.

## 8. Status, limits and what remains

Implemented / tested / replay-verified / accessible / released, by part, and the test record of this revision: [api_status.md](api_status.md).

- Still planned (status `phase2`): nothing since the phase-3 merge. Every item of the phase-2 list is served: `bench.load`
  (M03, M04; part 3a), the observation-only retrieval method key (M12; part 3b), the health checks (T09; part 3b), COST
  (A06; part 3c), the T7 / E4 confirmation analyses (A10; part 3c), the x5 policies and aggregates (T07, A13; part p3d).
  The old-data H-blocks (T02) are a results-only reader (part p3d); their training stays the internal campaign bridge.
- Status of phase 3a ([bench_p3a.md](bench_p3a.md)): `bench.load` serves the October FNO / Voronoi-CNN runs of every cohort
  in `configs/paper/october/recipes.yaml`, other V2 / RPB cohorts through `load_run`, the REV-REAL 2-channel checkpoints
  through `load_rev_real`, and the R05 helpers. Not served: the V4-E parameter-channel runs, the old-data H-block runs
  (T02), CNO classic and Senseiver (their adapters); the x5 identity-task format is not verified.
- Status of phase 3b ([bench_p3b.md](bench_p3b.md), section 6): M12, T09, the two suites and the S-MIX5 mixture are served;
  the receipts P3B-M1, P3B-T1-T3, P3B-S1, P3B-S2 and P3B-O1 of `reproduce/bench/receipts_p3b.md` are pending. The
  batch-scope health monitors cannot be replayed from stored histories (per-epoch values only); the S-MIX5 training runner
  stays a script (a retrained row is class T4).
- Status of part 3c ([bench_p3c.md](bench_p3c.md)): A10 (`t7_confirm`, `e4_rpb_paired`) and A06 (`cost`) are served;
  receipts R04 (T7 1,425 + E4, class T1 exact) and R19 (COST protocol identity, class T5) are pending. Not ported: the
  campaign's parent loaders and lane machinery, and the SDIFT timing itself (no licence).
- Status of part p3d ([bench_p3d.md](bench_p3d.md)): T07 and A13 are tier P, status `bench`; T02 is status `results_only`.
  Not ported: the one-time campaign actions `static5 admit` / `fc5 admit`, the REAL-5 evaluation steps and the RINO-PIV
  gate, the FC5 training and evaluation steps (part B), the cluster scheduler (I06).
- SDIFT stays results-only (no licence); no SDIFT code is in the package. Part C adds readers and a plugin protocol.
- CNO classic and Senseiver run only through their fail-closed adapters: your pinned checkout, an upstream lock recorded
  once from the campaign clone, and (CNO) the CUDA toolchain.
- Equivalence with the stored campaign results is proven by the receipts R01-R19 of the API inventory, which run on the
  cluster. Phase 1: every path has a passing receipt. Phase 2: `receipt_status` says `planned` until its receipt has run.
  Phase 3: every phase-3 card says `planned (phase-3 cluster checks)` until its receipt has run (receipt plans:
  `reproduce/bench/receipts_p3a.md` ... `receipts_p3d.md`).
- Tests: `tests/test_bench_*.py` (phase 1), `tests/test_bench_p2{a,b,c}_*.py` (phase 2) and
  `tests/test_bench_p3{a,b,c,d}_*.py` (phase 3), plus `tests/test_bench_p2_merge.py` (the three phase-2 fragments applied)
  and `tests/test_bench_p3{a,b,c,d}_fragment.py` (each phase-3 fragment applied). The data tests skip without their data variables
  (`PDEOBS_BENCH_V2_ROOT`, `PDEOBS_BENCH_RPB_ROOT`, ...); the campaign fixtures skip without the campaign code variables
  (`PDEOBS_CAMPAIGN_CODE`, `PDEOBS_PF5_CODE`, `PDEOBS_REB_CODE` / `PDEOBS_REBUTTAL_CODE`, `PDEOBS_REX_CODE`). Skips are not
  passes. Each part page lists its own variables.
