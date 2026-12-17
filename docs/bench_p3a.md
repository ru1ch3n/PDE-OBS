# `pdeobs.bench` phase 3a: loading the October checkpoints (`bench.load`)

This page documents the phase-3a additions to `pdeobs.bench` (API `pdeobs-bench/1`): the general loader of the October
network checkpoints (components M03 October FNO and M04 Voronoi-CNN) and the helpers of its equivalence receipt R05.
`docs/bench.md` links its sections at the places named in `src/pdeobs/bench/_fragments/p3a.json`. The loader reuses the
public October code (`pdeobs.revision.models`, `pdeobs.revision.data`, `pdeobs.revision.fftcompat`, `pdeobs.training`,
`pdeobs.measurements`) and ports the parent-loading rules of the campaign evaluator. No existing module changes behaviour.

Status: the code is on a local review branch. Receipt R05 has not run, so no number produced through these modules is yet
a verified replay of a stored result. The receipt plan is `reproduce/bench/receipts_p3a.md`.

## Loading October checkpoints (`pdeobs.bench.load`; components M03, M04)

```python
from pdeobs import bench as B
p = B.load("method:fno_v2", "weights.pt", recipe="V4C__poisson__ell009__fno__U256__s1101",
           models_manifest="models_manifest.part-1.json")                   # public weights: the published digest
p = B.load.load_run("<October root>/runs/<run id>", trust_checkpoint=True)  # a campaign run: its completion record
pred = B.load.predict(p, B.inputs(ds, B.observation("v2:C256")))            # target-free; every input check first
rep = B.score(pred, B.targets(ds), scorer="rev8k_strict_v1")
B.load.architecture("P4__ns__ell009__voronoi_cnn__U256__s1101").to_dict()   # the mapping only (no weights, no data)
```

`B.load` is a module whose call is `B.load.load(key, checkpoint, ...)`, so the design signature and the other functions
of the module (`load_run`, `load_rev_real`, `architecture`, `build`, `predict`, `v4_normaliser_guard`, ...) are both
available.

**From a run to a network.** A run id resolves to its frozen recipe in `configs/paper/october/recipes.yaml` (through
`bench.policies.recipe_of`, which also reads the N3GJ2 / N5MXR6 cohort protocols and the E6 `nearest` / N8 `g<grid>`
tokens). `load_run` takes the run's identity task instead. The recipe gives the experiment configuration
(`revision.data.experiment_config`, configs only) and the network (`revision.models.build_model`):

| Recipe | Network | Input fill | Wrappers |
|---|---|---|---|
| `fno` (P4, N5MXR6) | CompactFNO2d, width 32, 12 modes, 4 layers, (z, M, coordinates, G) | zero | rollout for NS |
| `fno` + `v4_norm` (V4C, V4D, N3GJ2, RPB) | the same | zero | NormWrap (re-masked); rollout for NS |
| `fno` + `fill_input: nearest` (E6) | the same | nearest | NormWrap(filled) when `v4_norm` |
| `voronoi_cnn` (P4, V4D, N3GJ2, RPB) | Voronoi-CNN port: 7 hidden 7x7 convolutions (48 filters) + a linear 3x3 output, (fill, M, G) | nearest | rollout for NS |
| `voronoi_cnn` + `v4_norm` (RPBn) | the same | nearest | NormWrap(filled) |
| `cno_classic`, `senseiver_v2` | refused here | - | the fail-closed adapters of part C |
| V4-E (`param_channel`) | refused here | - | results only (no input slot for the parameter) |

The derived parameter counts are 1,186,497 (FNO, also inside the rollout wrapper or NormWrap) and 685,201 (Voronoi-CNN).
The grid is the recipe's (128; RPB 64; N8 64 / 256). The geometry channel is the stored boundary ring on the Dirichlet
slices and zero on the periodic ones; the replay helpers check the stored geometry bit for bit.

**Checkpoint digest (fail closed).** The SHA-256 of the checkpoint file must equal:
- `expected_sha256=`, or
- the `weights_sha256` of the run in a published models manifest (`models_manifest=`), or
- for `load_run`, the `checkpoint_sha256` of the run's completion record, whose status must be `completed`
  (`rev8k/evalsuite.py:120-130`).

A mismatch raises `DigestMismatch`. Without any expected value the load is refused; `allow_unverified=True` loads the file
and labels every prediction "unverified checkpoint". The state is loaded strictly: every key and shape must fit the
architecture. A pickled training payload (a campaign `last.pt`) needs `trust_checkpoint=True`, for your own files only.
`load_run` also compares the parameter count and the architecture core (wrapper, network, layer kwargs) with the run's
`receipt.json` when it exists.

**V4 normaliser guard.** A `v4_norm` checkpoint carries its frozen training statistics as the NormWrap buffers
`v4_mu` / `v4_sigma`. The guard refuses:
- missing buffers, non-finite values, `sigma <= 0`, or the construction defaults (0, 1);
- a missing root record `<root>/config/v4_norm_stats/<dataset_id>.json` when a root is given (the campaign rule,
  `rev8k/evalsuite.py:132-135`; `load_run` uses the root that holds `runs/`);
- any supplied record (root record, the identity task's `_v4_norm_stats`, `v4_record=`) whose float32 values differ from
  the buffers, or that belongs to another slice.

Statistics are never recomputed. Under a construction shift (n4shift) the normaliser stays the training slice's. A
recipe without `v4_norm` whose checkpoint carries such buffers is refused too.

**Inputs and arithmetic.** The network receives exactly what the October harness gave it:
- float32 BCHW observations, zero filled, or nearest filled by `bench.predict` (Euclidean on Dirichlet slices, torus on
  periodic slices, ties to the smallest flat index);
- the (m > 0) mask and the geometry, through `pdeobs.training._to_tensor` and `_forward`;
- rollouts as a (B, 1, C, H, W) history with horizon 3 (frames 1-3).

Batches of 32 run under TF32 off and deterministic cuDNN, and float32 predictions come back to the host. `rev8k_strict_v1`
then scores them with float64 targets.

**FFT.** The October FNOs were trained and scored with cuFFT, whose large-batch inverse real FFT keeps the imaginary parts
of the kx = 0 / Nyquist bins that CPU libraries drop.
- `fft="auto"` (default) uses the cuFFT-compatible transform on a CPU and the native transform on CUDA.
- `"native"` and `"cufft_compat"` force one.
- A CPU replay is labelled T3 (cross kernel).
- The Voronoi-CNN has no FFT.

**Refusals before a forward pass** (`IncompatibleInputs`; `B.load.predict` checks everything, the plain `B.predict` path
checks what the predictor function receives):
- a grid other than the run's (no resampling);
- more than one state channel;
- records of another PDE (`rev8k/evalsuite.py:136-138`); a construction shift of the same PDE is allowed;
- the wrong task or horizon;
- the wrong fill topology (`periodic`);
- an observation namespace other than `v2:`.

**REV-REAL 2-channel case.** `B.load.load_rev_real(checkpoint, support, expected_sha256=..., trust_checkpoint=True)`
returns the `pdeobs.measurements` predictor of `realpdebench.predictor_from_checkpoint` (verified by c147) after the digest
check. The REV-REAL completion records carry no checkpoint digest, so the expected value must be given. With `fft="auto"`
the FNO uses the cuFFT-compatible transform on a CPU. Use it with `B.measured(...)` and `pdeobs.measurements.predict`. Weights
trained on CC BY-NC data need a licence decision before any redistribution.

**Licences.** The loader is PDE-OBS own code (MIT). The Voronoi-CNN is a port of kfukami/Voronoi-CNN @99f043dc:
- the upstream LICENSE is Apache-2.0;
- the upstream README asks for academic research use only, with no commercial use without the authors' permission;
- every Voronoi-CNN predictor card repeats this condition.

**Receipt R05 helpers (`pdeobs.bench.load_receipts`).**

```python
from pdeobs.bench import load_receipts as R5
S = R5.r05_sample({"A": ".../runs_long.part-A.csv", "B": ".../runs_long.part-B.csv"})   # the sample, by identity
R5.freeze_sample(S, "<new dir>/frozen_r05.json")                                        # before any replay
rec = R5.replay(p, run_id, "n5nested", data_root=V2, stored=".../per_record/n5nested.csv.gz",
                stored_run_id="N5ev__n5nested__" + run_id, out="<new dir>")
```

- `replay` builds the run's evaluation plan (`bench.suites_p2.plan`) and the target-free inputs per block. It predicts
  with the loaded network, scores, and compares every record with the stored error of the same (evaluation id, block
  label). The stored side is a campaign `eval/<suite>/` directory or the October per-record export.
- Tolerance classes:
  - T2-OCT (per record <= 1e-3 relative, view mean <= 1e-4) is gated for the Voronoi-CNN and for an FNO replayed on the
    GPU type it trained on;
  - T3 (maxima reported, not gated) applies otherwise.
- Negative controls:
  - a stored error perturbed by 1 % must fail;
  - a repeated prediction must be identical;
  - permuted targets must change the errors.
- The receipt is written once.

## Command line

    python -m pdeobs.bench load --recipe RUN_ID --checkpoint weights.pt --models-manifest F [--device cpu] [--fft auto]
    python -m pdeobs.bench load --run-dir <root>/runs/<run id> --trust-checkpoint
    python -m pdeobs.bench load-replay <load options> --suite S --data-root V2 --stored <eval dir | per_record file> --out NEW_DIR
    python -m pdeobs.bench r05-sample --runs-long A=results/revision_october/runs_long.part-A.csv --runs-long B=...

The same commands run standalone: `python -m pdeobs.bench.cli_p3a ...`. Exit codes:
- 0 done (`load-replay`: the receipt passes);
- 1 the receipt fails;
- 2 refused (digest, guard, architecture, inputs);
- 3 unavailable (an adapter method, V4-E, old data).

## Status of phase 3a

- Served now:
  - `bench.load` for the October FNO (M03) and Voronoi-CNN (M04) runs of every cohort in
    `configs/paper/october/recipes.yaml`;
  - other V2 / RPB cohorts through `load_run` and their identity task;
  - the REV-REAL 2-channel checkpoints through `load_rev_real`;
  - the R05 helpers.
- Tests: `tests/test_bench_p3a_*.py`.
  - The synthetic tests (CPU, torch; no data) build and save their own checkpoints. They show the mapping, the derived
    parameter counts, the refusals, the digest and normaliser rules, bitwise equality with the October network call
    (static, rollout, NormWrap, cuFFT-compatible), and golden Voronoi-CNN inputs against the brute-force nearest fill.
  - The golden R05 sample of the committed run-level tables runs whenever `results/revision_october` is in the checkout.
  - The gated tests skip without their variables:
    - `PDEOBS_CAMPAIGN_CODE`, and `PDEOBS_CAMPAIGN_STACK` for the FNO: the campaign classes in a separate process;
    - `PDEOBS_BENCH_V2_ROOT` + `PDEOBS_P3A_CHECKPOINTS` (`PDEOBS_P3A_MAX_RECORDS`, `PDEOBS_P3A_DEVICE`): stored
      checkpoints;
    - `PDEOBS_P3A_RUN_DIRS`: campaign run directories;
    - `PDEOBS_BENCH_PIV_STORE` + `PDEOBS_P3A_REAL_RUNS`: REV-REAL.
  - Skips are not passes.
- Not served:
  - the V4-E parameter-channel runs (no bench input slot for a supplied parameter; results only);
  - the old-data H-block runs (bridge T02);
  - CNO classic and Senseiver (their adapters).
  - The x5 identity-task format is not verified.
- Pending: receipt R05 (`reproduce/bench/receipts_p3a.md`). Until it runs, `receipt_status` is
  `planned (phase-3 cluster checks)`.
