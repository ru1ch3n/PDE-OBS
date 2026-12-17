# Forecasting components of `pdeobs.bench` (phase 2, part B)

`pdeobs.bench.forecast` adds the forecasting components of the five-family PDE-FIND study (cohort `pf5-20261109`) and of
FORECAST-5 (cohort `x5-20261110`) to the bench interface:

- the native 1-D Kuramoto-Sivashinsky data `pf5:ks_v1` and its layouts;
- the 1-D networks FNO1d, DeepONet1d and CompactCNO1d, with their qualification gate;
- the PDE-FIND + initial-state-inference hybrid in 2-D and 1-D;
- the latent-linear, retrieval and persistence references;
- the same-supervision full-state control.

Components: D10, O13, F01-F04 (1-D), F06-F10. The status of this page: the code is on a local review branch (part B,
merged with parts A and C). The equivalence checks against the stored campaign artefacts are planned (`receipt_status:
planned`), so no number produced here is yet a verified replay. `python -m pdeobs.bench forecast ...` forwards to
`python -m pdeobs.bench.forecast ...`.

## 1. Rules carried over from `pdeobs.bench`

- Predictors are target-free. `forecast.predict(predictor, inputs)` takes `FieldInputs` (2-D) or `Inputs1D` (KS) only and
  records `reference_used: false` with the inputs digest. A score exists only after
  `B.score(prediction, targets, scorer="pf5_joint_h3")`.
- Every choice reads training and development records only: the recipe, the parameter policy, the covariance ridge, the
  encoder recipe, the learning rate and the retrieval setting. A row set that touches the test rows is refused
  (`PopulationError`). A per-record refit on test records reads their own future frames; it is allowed only as an explicit
  `privileged=True` diagnostic.
- Outputs are written once into new directories. The resumable `*.ckpt.pt` encoder checkpoints are status files.
- Labels travel with every prediction: bench key, component, method status, permissions, cohort and seed semantics
  (`forecast.METHODS`). Privileged diagnostics are `diag:` keys; aggregates never rank them.

## 2. KS 1-D data, grid kind and layouts

```python
from pdeobs import bench as B
from pdeobs.bench import forecast as F
ks  = F.ks1d.dataset(KS_ROOT, part="test")          # 300 parents; parts train / validation / test (+ dev_train, dev_val)
inp = F.ks1d.inputs(ks, "ks1d:KU64")                 # Inputs1D: float64 values (NaN where not observed), availability
tgt = F.ks1d.targets(ks)                             # Targets (N, 3, 128, 1), task forecast: a separate object
F.ks1d.mask_block("mix:ks_MXR3", train_ids, epoch=3) # the training mixture: layout (j + epoch) mod 3, draw = epoch
F.ks1d.suite("ks_primary").labels()                  # ['KU64', 'KL64', 'KC64']
```

**Equation and numerics.** `u_t + u u_x + u_xx + u_xxxx = 0` on `[0, 22)` with 128 nodes `x_j = 22 j / 128`, in float64.
The integrator is ETDRK4 with `h = 0.025`, a 64-point complex contour and 2/3 dealiasing.

**Parents.** There are 2,400 independent parents: 1,800 train, 300 validation and 300 test. A parent's initial field
comes from `seed64("pf5-ks-v1", parent id)`. It is followed by a burn-in of 100 time units and 15 frames at the frozen
spacing.

**Frame spacing.** `ks1d.qualify` freezes the spacing before generation, from the persistence error on the validation
parents. The campaign record is `dt = 1.0`. `ks1d.generate` regenerates the store. Its file digest changes between runs
(zip time stamps); `state_sha256` does not.

**Grid kind.** The grid kind is `grid:periodic_1d`, behind a registry (`F.grids.GRID_KINDS`). The label is provisional
until the PI decides the KS grid kind. A rename is one registry entry plus a one-directional alias in
`F.grids.GRID_ALIASES`. Every KS object reads the kind from `F.grids.KS_GRID_KIND`.

1-D records are never duplicated into 2-D. Their contract is `pdeobs-bench-ks1d/1`. The inputs stay float64, because
the stored states are float64; the 2-D `FieldInputs` store float32, which is exact for the float32 paper data.

**Layouts.** There are 64 of 128 sites, unless the name says otherwise:

| Layout | Rule |
|---|---|
| KU64 / KU32 / KU96 | uniform random sites |
| KL64 | every second site |
| KC64 | 8 blocks of 8 contiguous sites with one common cyclic shift |

The seed is `seed64("pf5-ks-mask-v1", parent, layout, draw)`. Draw 0 gives the evaluation masks.

## 3. 1-D networks and the qualification gate

| Bench key | Network | Parameters | Status |
|---|---|---:|---|
| `method:fno1d_ks` | FNO1d (width 64, 16 modes, 4 layers) | 287,811 | qualified (pf5) |
| `method:deeponet1d_ks` | DeepONet1d (branch 2 x 128 -> 512 -> 512 -> 384, trunk 8 Fourier features) | 692,227 | qualified (pf5) |
| `method:cno1d_ks` | CompactCNO1d (native-1D labelled adaptation of CompactCNO2d) | 35,043 | **unqualified** (x5, E-0010) |

The protocol is that of `pf5/neural1d.py`. Training uses AdamW, OneCycle, batch 32, MSE on training-normalised targets,
gradient clip 5, and the KU64 / KL64 / KC64 mixture re-drawn every epoch.

The learning rate follows the H0 rule (`neural1d.h0_choice`):
- candidates 1e-3 and 3e-4, 100 epochs, seed 9101, scored on the validation parents;
- a non-finite score counts as infinity;
- an exact tie keeps 1e-3.

The gate runs before any formal score (`neural1d.qualify_1d`, thresholds in `neural1d.GATE`):
- small-data fit: 32 parents, 300 epochs, seed 7, relative L2 below 0.1;
- observation use: the prediction changes by more than 0.05 when the observed values are zeroed;
- checkpoint reload: maximum absolute difference below 1e-5.

**The CNO1d gate failed.** The small-data fit was 0.1168 > 0.1. The observation-use and reload checks passed.

- The record is `F.neural1d.CNO1D_GATE_E0010`; `python -m pdeobs.bench.forecast gate` prints it and exits with 3.
- `neural1d.step_final` and `predictors.neural1d(..., "cno1d")` raise `GateFailed` with the gate report attached.
- No recipe is changed after the fact. A new recipe would be a new declared rule.

## 4. The PDE-FIND hybrid

```python
d    = F.data.load2d("burgers", PAPER_DATA)          # or F.data.load_ks(KS_ROOT); the campaign data dictionary
F.pdefind.step_discover(d, "new/disc")               # recipes A-D by development rollout, K = 3 prior; cohort="rev_pdefind_v1"
F.pdefind.step_policy(d, "new/disc", "new/fam")      # P1 / P2 / P3 on development records, frozen
F.encoders.step_encoder(d, "new/disc", "new/fam", "dev")   # E1-E4, seed 1101; then "final", seeds 1101-1103
hyb  = F.predictors.hybrid(d, DISC_DIR, FAMILY_DIR, seed=1101)        # from stored or new artefacts
pred = F.predict(hyb, F.predictors.paper_inputs(d, "test", "R50"))
rep  = B.score(pred, F.predictors.paper_targets(d, "test"), scorer="pf5_joint_h3")
```

- **Libraries.** `solvers2d.terms_for`:

  | Family | Terms |
  |---|---|
  | Heat, Burgers, reaction-diffusion | 24: `{1, u, u^2, u^3}` x `{1, d_x, d_y, d_xx, d_xy, d_yy}` |
  | Navier-Stokes | 30: polynomial terms, the Biot-Savart advective products and 8 forcing fields |
  | KS | 20: `{1, u, u^2, u^3}` x `{1, d_x, ..., d_xxxx}` |
  | REV-PDEFIND cohort (`lib="rev_pdefind_v1"`) | 18: the old library that Heat / Burgers reused |

- **Regression.** Own TrainSTRidge (`pdefind.train_stridge`) after Rudy et al. 2017. Recipes B-D carry the declared
  scale-aware penalty. The upstream PDE-FIND repository has no licence, and nothing of it is used.
- **Solvers.** 1-D: ETDRK4. 2-D: integrating-factor RK4, at most 256 substeps; the REV-PDEFIND solver allows at most 64.
- **Batch coupling.** The substep count of a batch follows the batch's largest `|u|` and coefficient. Batches are 32
  records (2-D), 64 (REV-PDEFIND) or 512 (KS), in input order. Stored numbers are reproduced with the campaign record
  order.
- **Encoders.** The targets are POD coefficients of the complete training `u0`, a disclosed complete-state training access
  (permission `P-FCST+u0`).
  - The refinement is closed-form on the observed values only.
  - `tau2` comes from the development encoder.
  - The KS rollout-loss recipes E3 / E4 are recorded infeasible (`encoders.KS_INFEASIBLE`).
- **Evaluation.** `evaluate.step_evaluate` covers:
  - the hybrid (`method:pdefind_hybrid`);
  - covariance + discovered dynamics (`method:pdefind_cov_discovered`);
  - the labelled privileged arms `diag:true_equation_true_params` and `diag:true_u0_discovered`.

  `evaluate.step_evaluate_rev` is the REV-PDEFIND evaluation. It includes `diag:supplied_parameter`.
- **Sensitivity variants.** These are never primary: the integral refit (`pdefind.step_integral`), and the frames-1-3 and
  all-15-frames discovery arms.

## 5. References and the full-state control

- `baselines.step_baselines` and `predictors.references(d, view)` give three references:

  | Key | Method |
  |---|---|
  | `method:latent_linear` | covariance u0 + per-horizon ridge maps in POD space |
  | `method:retrieval_traj` | observation-only k-NN over the training initial states |
  | `method:persistence_cov` | covariance u0 held constant |

  Rank, ridge and retrieval setting are chosen on development records per view. Ties go to the first candidate in sorted
  order.
- The full-state control (FORECAST-5, F06) on KS:
  - `control.step_ks_control` trains the full-state FNO1d: lr 1e-3, 500 epochs, every site observed.
  - `control.compose_ks` produces the arms: the control, `diag:true_u0_fullstate` and `diag:enc_mxr3fno_ones`, plus the
    covariance variant on request.
- The full-state control in 2-D:
  - `control.step_compose2d` loads the campaign X5C and PF5 FNO checkpoints into the public
    `AutoregressiveModel(CompactFNO2d)`.
  - On CPU it uses the cuFFT-compatible inverse FFT.
  - Two replay gates must pass first (maximum relative difference 1e-3 against the stored score blocks).
  - The 2-D control training itself is the campaign trainer's FULL protocol. It is not ported: a campaign bridge.

## 6. Arithmetic notes

- **Predictions are float64**, as the campaign scored them. The generic `B.predict` casts to float32 and is not used for
  forecasts.
- **The zero fill reproduces the campaign products.** The campaign multiplied hidden values by the zero mask or never
  indexed them. `receipts.target_free_equivalence` checks bitwise equality on the stored records.
- **Scoring is the phase-1 port of `reb.pdefind.score_records`.** It computes the float64 relative L2 per record, jointly
  and per horizon, with a floor of 1e-12. A non-finite record is a counted failure.

## 7. Command line

```
python -m pdeobs.bench.forecast describe | gate [--choice choice.json]
python -m pdeobs.bench.forecast ks-qualify --out DIR ; ks-generate --out DIR ; ks-masks --ks-root K --layout ks1d:KU64 --out m.npz
python -m pdeobs.bench.forecast discover|policy|encoder|evaluate|baselines|integral --family F (--paper-data P | --ks-root K) ... --out NEW
python -m pdeobs.bench.forecast neural1d --ks-root K --method fno1d --phase dev|final ... ; ks-control ; compose-ks ; compose2d
python -m pdeobs.bench.forecast receipt <name> --config cfg.json --out receipt.json
```

## 8. Limits

- No KS data are deposited. The store is regenerated from seeds; the regeneration receipt R10 is pending.
- The 2-D MXR3 training of FNO / DeepONet / CNO and the 2-D X5C full-state training stay with the campaign trainer (bridge).
  - Bench replays the FNO checkpoints.
  - The DeepONet / CNO 2-D campaign checkpoints have no bench loader yet.
- The REV-OVERLAP retrieval (k up to 32 and the extended bank; M12 / A05) belongs to the overlap analysis, not to these
  references.
- The E5 composition (`diag:e5_compose_*`) is not part of this module.
- Training is not bitwise replayable across devices (class T4). The receipts replay the stored encoders and networks and
  recompute the numpy stages (classes T1 / T2).
