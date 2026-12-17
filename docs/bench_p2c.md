# `pdeobs.bench` phase 2, part C: adapters, the campaign bridge, RINO, SDIFT and six analyses

This page documents the part-C additions to `pdeobs.bench` (API `pdeobs-bench/1`). `docs/bench.md` section 7 (the phase-2
index) links it (fragment `src/pdeobs/bench/_fragments/p2c.json`).

Status: code on a local review branch, not pushed. No number in this page has been reproduced through these modules
yet. The equivalence receipts (R06, R08, R12-R14, R17 of the API inventory) and the phase-2 cluster checks are planned.
Until they run, every card keeps `receipt_status: planned`. `python -m pdeobs.bench adapters ...` forwards to
`python -m pdeobs.bench.adapters ...`.

| Module | Components | Tier | What it serves |
|---|---|---|---|
| `bench.adapters.upstream` | M05, M06 | A | pinned-checkout verifier and upstream locks |
| `bench.adapters.cno` | M05 `method:cno_classic` | A | CNO classic from your clone (CUDA only) |
| `bench.adapters.senseiver` | M06 `method:senseiver_v2` | A | Senseiver from your clone |
| `bench.adapters.external` | M05, M06 | - | shared run / recipe / input logic and the v2eval7 forward check |
| `bench.adapters.campaign` | T02, T07, A13 and the receipts | B (internal) | runs campaign code in a separate process |
| `bench.rino`, `bench.rino_store` | M07 `method:rino_v1`, `method:rino_v2` | P (labelled adaptation) | RINO port, stored-artefact replay, readers |
| `bench.sdift` | F05 `method:sdift_local` | R | results readers and a plugin protocol; no SDIFT code |
| `bench.analyses.sub` | A04 (+ O10 arms) | P | thinning SUB |
| `bench.analyses.overlap` | A05 (+ the M12 numpy core) | P | nearest-state audit OVERLAP |
| `bench.analyses.info_ext`, `info_fix` | A02 | P | INFO-EXT and INFO-fix I1-I10 |
| `bench.analyses.e125` | A07, A08, F10 (E5) | P | the October post-hoc analyses E1, E2, E5 |

## 1. Fail-closed adapters: `cno_classic` and `senseiver_v2`

PDE-OBS never vendors or redistributes third-party code. An adapter imports the upstream files unchanged from your own
clone, and only after `bench.adapters.upstream.verify_checkout` has attested that clone:
- `HEAD` is the pinned commit;
- the pinned paths are clean (no modified, staged, deleted or untracked file; bytecode aside);
- every pinned code file in the working tree equals its committed blob byte for byte;
- the SHA-256 of every pinned file equals the recorded digest, and the set of files is the recorded set.

| Pin | Repository @ commit | Pinned files | Licence |
|---|---|---|---|
| `cno_classic` | camlab-ethz/ConvolutionalNeuralOperator @6e765198aa02 | every code file under `CNO2d_classic/` + `LICENSE` | CNO MIT; the activation is NVIDIA StyleGAN3 `filtered_lrelu`, NVIDIA Source Code License (non-commercial research / evaluation only) |
| `senseiver` | OrchardLANL/Senseiver @e443eb0ca188 | `model.py`, `positional.py`, `LICENSE.md` | BSD-3-Clause (Triad); `model.py` derived from perceiver-io (Apache-2.0) |

The digests are recorded once, from the clone that trained the campaign checkpoints, into a write-once upstream lock.
Without a lock, or digests in the code, the adapters refuse to run:

    python -m pdeobs.bench.adapters record-lock --key cno_classic --checkout <campaign clone> --out cno_lock.json
    python -m pdeobs.bench.adapters verify --key cno_classic --checkout <your clone> --lock cno_lock.json
    python -m pdeobs.bench.adapters toolchain --record <October root>/config/cno_toolchain.json

```python
from pdeobs import bench as B
from pdeobs.bench.adapters import cno, senseiver, external
p = cno.load(ckpt, checkout=CLONE, lock="cno_lock.json", run_id="V4C__poisson__ell009__cno_classic__U256__s1101",
             device="cuda", toolchain=TOOLCHAIN_JSON, trust_checkpoint=True)      # your own campaign checkpoint
pred = B.predict(p, B.inputs(ds, B.observation("v2:C256")))                       # target-free
s = senseiver.load(ckpt2, checkout=CLONE2, lock="senseiver_lock.json", run_id="V4C__poisson__ell009__senseiver__U256__s1101")
rep = external.forward_check(p, run_id, data_root=V2, run_root=OCT_RUNS)          # per-record replay of v2eval7
```

The adapters rebuild what the October runs did:
- **Architecture.** CNO is the D-0016 configuration (the paper's best Darcy setting) at in_size 128 with (z, M, G)
  input. Senseiver is the H3 candidate configuration with the senseiver_v2 value standardisation (D-0024).
- **Wrapping.** V4 recipes (`v4_norm`) wrap CNO in the training-set scalar normaliser. senseiver_v2 is never wrapped,
  as `supp/train.py` decided.
- **Inputs.** Zero-filled observations, the binary mask and the boundary-ring geometry are built exactly as
  `pdeobs.training._to_tensor` builds them. The stored geometry is checked bit for bit.
- **Evaluation arithmetic.** Batches of 32, TF32 off, deterministic cuDNN, float32 predictions to the host. The bench
  scorer `rev8k_strict_v1` then upcasts both sides to float64.

Gates and labels:
- `cno_classic` runs on CUDA only, for two reasons.
  - The CPU path of `filtered_lrelu` is a different arithmetic. `allow_reference_activation=True` runs it anyway and
    labels the result "not the campaign arithmetic".
  - Toolchain gate: nvcc of the same CUDA major version as torch, ninja, and a node-local `TORCH_EXTENSIONS_DIR`.
    After the first batch the CUDA plugin must be loaded, otherwise the run is refused.
- Strict state-dict loading. An optional expected checkpoint SHA-256. Campaign checkpoints are full training states, so
  they need `trust_checkpoint=True`, which you should pass for your own files only.
- The run-id token `senseiver` resolves to `method:senseiver_v2` through the alias table, and the resolution is announced.
- `grid=64` (the x5 ST5 adapter patch: in_size or image_size = grid) is supported and labelled "new, not evaluated".
- Senseiver needs `einops`, which PDE-OBS does not install. Pass `extra_site=` to point at a directory that holds it.

## 2. Campaign bridge (internal; for fixtures and receipts)

`bench.adapters.campaign` runs campaign code in a separate `python -I` process, with an explicit `sys.path`: the bundle
code first, then its own `pdeobs` stack. The campaign's `pdeobs` (the October stack, or the follow-up tree
`tree_14ebbec9b479`) therefore never shadows this tree.
- Arguments and results are exchanged bit for bit through files: JSON for the structure, npz for arrays (numpy arrays
  and scalars, torch tensors).
- Every call writes a receipt with the SHA-256 of every source file on the path, the interpreter, the `pdeobs` that the
  subprocess imported, the return code and the time.
- `expect=` turns the recorded digests into a gate.

```python
from pdeobs.bench.adapters import campaign as CB
b = CB.from_env("reb")                      # PDEOBS_REBUTTAL_CODE (+ PDEOBS_REBUTTAL_STACK); BundleMissing otherwise
r = CB.call(b, "reb.thin:thin_mask", acquired, 256, dataset=DS, parent=PID, source_view="U1024", draw=0)
from pdeobs.bench import thin
assert (r.value == thin.thin_mask(acquired, 256, dataset=DS, parent=PID, source_view="U1024", draw=0)).all()
CB.run_module(b, "rex.stageF", ["freeze", ...], workdir=NEW_DIR)   # a campaign CLI step; REX_ROOT -> NEW_DIR/rex_root
```

| Bundle | Environment variables | Path order |
|---|---|---|
| `oct` | `PDEOBS_CAMPAIGN_CODE`, `PDEOBS_CAMPAIGN_STACK` | supp + rev8k, stack |
| `reb` | `PDEOBS_REBUTTAL_CODE`, `PDEOBS_REBUTTAL_STACK` | reb, stack |
| `pf5` | `PDEOBS_PF5_CODE`, plus the reb variables | pf5, reb, stack |
| `rex` | `PDEOBS_REX_CODE`, plus the reb variables | rex, reb, stack |

The bridge only reads campaign roots and needs a new or empty work directory. It is not a public API page. Receipts go
through `bench.rules.scrub` before anything may become public.

## 3. RINO, PDE-OBS task adaptation (component M07)

`pdeobs.bench.rino` is a verbatim port of the campaign RINO code: `reb/rino.py` (REV-RINO) and `rex/rino_qual.py`
(x5-20261110).
- RINO is an own reimplementation of Bahmani et al. 2025: a greedy SIREN dictionary, a K-normalised ridge projection
  and an MLP coefficient map. No upstream code exists.
- `pdeobs.bench.rino_store` loads the stored artefacts (dictionaries, maps) and replays the campaign evaluation loop.

| Key | What | Status |
|---|---|---|
| `method:rino_v1` | rev_rino_v1, recipe R1 (64 atoms, omega0 20, lam 1e-5), Poisson / Darcy rough; cohort `rev` | labelled adaptation, verdict `adaptation_with_fidelity_gap` |
| `method:rino_v2` | x5B maps on the v2 dictionaries (c6_deep_w10 on PM / PR); cohort `x5` | labelled adaptation, verdict pending (r7v2) |
| `diag:rino_projection_floor` | dictionary floor and POD reference of complete validation fields | privileged diagnostic, validation only |

Labels on every output:
- method_status `labelled_adaptation`;
- permissions `P-STAT` + `P-FULLFIELD-TRAIN`: the dictionary and the map targets use complete training fields, while
  test coefficients use only the supplied values and coordinates;
- display name "RINO, PDE-OBS task adaptation (v2 dictionary), fidelity limits stated";
- fidelity: the paper-data check stays open, because the download was not approved (R1) and no fetch code exists;
- publication: "unpublished: PI decision 3 open".

```python
from pdeobs.bench import rino_store as RS
model = RS.stored_v1("<follow-up root>/results", "poisson_rough", "U256", 1101)     # stored dictionary + map, no regrowth
pred = B.predict(model.predictor(), B.inputs(ds, B.observation("v2:C256")))
data, _ = RS.load_v2_static("<V2 store>", "poisson_rough", ("test",))
rep = RS.replay_config(model, data["test"], s_train=RS.s_train_of("<October root>", "poisson", "ell0025")["s_train"])
receipt = RS.compare_with_stored(rep, RS.read_per_record("<...>/per_record_poisson_rough__RINO__U256__s1101.csv.gz"))
```

- **Recipes** are frozen objects: `rino.RECIPES_V1` (R1-R4), `rino.D2_CANDIDATES` (v1_stored, c0-c6), `rino.SEARCH_V2`,
  `rino.R6Grid` and `rino.selection_rules()`. Choices read validation data only.
- **Grid.** Every function takes `n`; the default 128 is the campaign grid. Any other grid, RPB 64^2 included, is
  supported and labelled "new, not evaluated".
- **Equivalence.** Receipt R08 is class T2 (≤ 1e-6 absolute per record). Regrowing a dictionary or retraining a map is
  class T4: a reproduction, never an equivalence.

## 4. SDIFT local adaptation (component F05): results-only readers and a plugin protocol

PDE-OBS contains no SDIFT code.
- The upstream repository (OceanSTARLab/SDIFT @fa0eddeb) has no licence. Its code, notebook, demo files and trained
  weights (`ftm.pt`, `gpsd.pt`) are never redistributed.
- The campaign wrappers around it stay internal.
- `pdeobs.bench.sdift` reads the stored results and defines how you plug in your own implementation.

```python
from pdeobs.bench import sdift
t = sdift.read_per_record(".../rev_sdift_v1/ns_medium/per_record_s1101.csv.gz")   # also forecast5/..., fc5/aggregate/...
sdift.require_population(t, n=300, per_regime=100, ids=sdift.rev_population("ns_medium"))
v = sdift.read_verdict(".../stageA_sdift/s8/v2/verdict.json", gates=".../stageA_sdift/freeze/v2/frozen_gates.json")
```

| Item | Value |
|---|---|
| Key, status, label | `method:sdift_local`, `unqualified`, `unqualified_local_adaptation` (Stage A s8 v1 and v2) |
| Permissions | P-FCST (frame 0 at the layout's cells → frames 1-3); P-PRIOR-FRAMES (a prior on complete training frames 0-3) |
| Cohort `rev` | rev_sdift_v1: V2 NS medium / rough, 300 test parents, 4 views, 8 draws, seeds 1101-1103 |
| Cohort `x5` | stageA_sdift/forecast5 and the FC5 aggregate rows: a labelled local adaptation (E-0019); KS is a recorded gap |

Reader rules:
- The label travels in the `policy` column of the per-record table.
- Failures stay in the table with status `failed`.
- Unknown layouts, Stage-A diagnostic files and rows with another verdict or label are refused.

Your own implementation subclasses `sdift.SDIFTPluginBase` (or satisfies `sdift.SDIFTPlugin`). It declares exactly
P-FCST and P-PRIOR-FRAMES and the licence of its own code. Its prior is fitted on `train` or `dev_train` only.
`sdift.as_predictor(sdift.load_plugin("mypkg.mod:MySDIFT"), ...)` gives a target-free bench Predictor.
- Its predictions are named `user_plugin:<name>`, with status `unqualified`.
- They carry the label "user plugin: not the campaign SDIFT".
- No stored SDIFT result, verdict or receipt transfers to them.
- `load_plugin` refuses the campaign wrappers, and any module loaded from a directory named `SDIFT`.

## 5. Thinning (SUB, A04) and the nearest-state audit (OVERLAP, A05)

These modules are verbatim ports of REV-SUB and REV-OVERLAP (`reb`, cohort `rev`) and of rex Stage F (cohort `x5`).

**SUB** (`pdeobs.bench.analyses.sub`):

    lay = SUB.grid_layouts(test_ids)                       # R50 / R65 / R80 from the paper seed chain (ids only)
    out = SUB.evaluate_model(predict, (test_ids, targets), expected=test_ids, regime=reg, panel="grid", model_id=...,
                             layouts=lay, static=True, dataset=SUB.thin_dataset_label("grid", pde="poisson"))
    with SUB.fft_context("grid"): ...                      # the FFT semantics of the stored grid scores
    rep = B.analyze("sub", {"rev_sub_root": ".../rev_sub_v1", ...}, out="<new dir>")

- `predict(layout, arm)` is your forward pass. Every input is rebuilt from the retained mask only.
- Arms are `direct_<view>`, `thin_<dense>_to_<train>__d0..7` (uniform count-subsets of the acquired cells, from
  `bench.thin`) and `ens8_<dense>_to_<train>`. Static PDEs also have `proj_<dense>__d<k>` = `diag:static_projection`,
  which is never a thinning result.
- The four error kinds stay apart: single draw (mean of 8 draws), ensemble of 8, dense input, dense-trained specialist.
- **Statistics.** One regime-stratified resample matrix per model (preset `sub`: B 2000, seed 0). Repair fraction and
  unrepaired share come with ratio-of-bootstrap-means intervals. Verdicts are full / partial / none / no_gap, plus four
  flags. Cohorts `rev` and `x5` are never pooled.

**OVERLAP** (`pdeobs.bench.analyses.overlap`):
- Exact hashes of every stored frame.
- Exhaustive float64 distances (raw, translations, the declared symmetry group, heat with amplitude) by FFT
  cross-correlation. Every winner is recomputed directly.
- Banks: train1800 (own trajectory excluded) and devtrain1500, each also on frames 0-3.
- Test vs development: median difference, Cliff's delta, KS.
- Selection: development bands are frozen before any test distance is computed. Retrieval settings use development data
  only.
- Provenance checks: `split_lineage`, `v2_lineage`, `content_hash*`, `normaliser_check`.
- The observation-only retrieval core (M12) is `retrieve` / `select_on_dev`. Its method key is not wired yet; it forecasts
  from frame 0 (P-FCST).

## 6. INFO-EXT and INFO-fix (component A02)

`info_ext` ports REV-INFO-EXT (`reb/analyze_information.py`). `info_fix` ports the corrected expansion analyses X5-INFO
I1-I10 (`rex/info_fix.py`). Both run over `pdeobs.revision.information` (A01) with the campaign's arithmetic, seeds,
tolerances and resample plans (`info_ext.SOURCES`, `info_fix.SOURCES` record the source digests).

What is computed:
- **INFO-GEO:** Q2 (the primary measure), fill distance and nearest-distance percentiles.
- **INFO-COV:** the prior and posterior risk at sigma = 0.01 s_train, and the pseudoinverse limit. Achieved errors of
  the covariance variants (October ridge, pseudoinverse, fixed noise), interpolation, nearest fill and gappy POD.
- **INFO-MONO:** the nested sets.
- **Difficulty prediction:** M0 / M1 / M2 / M12 with one intercept per parent; leave-one-family-out; fixed-K
  concordance.
- **INFO-TRAIN:** deployment.
- **INFO-fix:**
  - I1: exact-task join;
  - I2: the Senseiver run token and the 10 complete matrices;
  - I3: RINO comparators;
  - I4: ledger;
  - I5: test panels;
  - I8: validation-frozen calibration;
  - I10: the RPB OOD set as prior misspecification;
  - I6 / I7 stay on the bridge.

Rules:
- Fits refuse test or OOD panels. A score phase needs its frozen rule (`bench.rules.freeze`) and records its sha256.
- Training-seed means use 1101-1103 only.
- `info_ext` reproduces the REV-INFO-EXT defects (named in its LABELS); `info_fix` is the corrected analysis.

## 7. Post-hoc October analyses E1, E2, E5 (`pdeobs.bench.analyses.e125`)

These are ports of `rev8k/rpbdiag.py` (E1), `rev8k/dcscore.py` (E2) and `rev8k/e5compose.py` (E5). The entry is
`run(config)`, with `config["analysis"]` = `e1_rpb_ood` | `e2_dc_transfer` | `e5_compose`.

| Key | Component | Computes |
|---|---|---|
| `analysis:e1_rpb_ood` | A07 | RPB population spectra; covariance / gappy curves over the alpha grid; the representation split at the validation-selected setting |
| `analysis:e2_dc_transfer` | A08 | per block obs / hid / hid_rel (E03); D, C, C/D, C - D per family and seed under raw / hid / hid_rel |
| `analysis:e5_compose` | F10 | u0 by covariance (rank 2,048, reg chosen on validation) or nearest fill, then the frozen V4-E FNO |

Rules:
- **E1:** the curves are post hoc; OOD never selects anything.
- **E2:** seeds are never pooled.
- **E5:** the arms (`diag:e5_compose_cov`, `diag:e5_compose_nearest`, true_full = `diag:true_u0_fullstate`) are
  privileged diagnostics, and `bench.stats.rank` refuses them.
- Reports carry `labels`, `rules`, and a `comparison` with the published `results/revision_october/final_analyses` files.

## 8. Tests and what remains

Tests (`tests/test_bench_p2c_*.py`) come in three kinds:
- **Synthetic:** CPU, no data.
- **Bridge fixtures:** they compare a port with the campaign function in a separate process, and skip without the
  bundle variables.
- **Data-gated:** they replay stored results, and skip without their data variables.

Skips are not passes.

What remains:
- The GPU forward checks of the adapters (3 checkpoints each, one GPU of a debug partition).
- The fixture job on the cluster.
- The receipts R06, R08, R12-R14 and R17.
- Done at the merge: the covariance kernels (`pod_eig`, `ridge_multi`, `cov_multi`) and the INFO-EXT estimators have one
  implementation, `pdeobs.bench.classical` (part A); `bench.analyses.e125` imports the kernels and
  `bench.analyses.info_ext` calls the estimators, their score and s_train.
