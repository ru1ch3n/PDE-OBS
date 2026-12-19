# Changelog

## Unreleased (October 2026 revision; no tagged release yet)

- `pdeobs.bench` phase 3 (November 2026; merge of the fragments `src/pdeobs/bench/_fragments/p3a.json` ... `p3d.json`;
  guide `docs/bench.md`, part pages `docs/bench_p3a.md` ... `bench_p3d.md`). No existing module changes behaviour.
  - Part 3a: the October checkpoint loader `bench.load` (callable module: `B.load(key, checkpoint, ...)`,
    `load_run`, `load_rev_real`; fail-closed digest, strict load, V4 normaliser guard, `fft` auto / native / cufft_compat),
    the receipt R05 helpers `bench.load_receipts`, command line `bench.cli_p3a` (`load`, `load-replay`, `r05-sample`).
    Cards M03 (October FNO) and M04 (Voronoi-CNN; the upstream README's academic-use condition repeated) become `bench`.
  - Part 3b: M12 `method:retrieval_obs` (+ `method:retrieval_obs_extended_bank`), the target-free
    REV-OVERLAP retrieval predictor `bench.forecast.retrieval_obs`; T09 `bench.health` (monitors, completion gate, pathology
    detectors, failure policy); executable suites `e5compose` (diagnostic arms only) and `v2eval7_prefix_pass250`
    (`bench.suites_p3`); the training mixture `mix:mixed_nine_views` (`bench.policies_p3`); command line `bench.cli_p3b`
    (`suite-plan`, `health`, `mixture`). M12 and T09 become `bench`; new keys `rule:retrieval_obs_dev`,
    `rule:completion_gate`.
  - Part 3c: the COST timing protocol `bench.analyses.cost` (A06) and the T7 / E4 confirmation
    statistics `bench.analyses.confirm` (A10), reached through `B.analyze("cost" | "t7_confirm" | "e4_rpb_paired", ...)`;
    command line `bench.cli_p3c` (`confirm`, `cost`). A06 and A10 become `bench`.
  - Part p3d: the x5 policies and choosers `bench.policies_x5` (T07), the x5 study aggregations
    `bench.analyses.x5` with `x5_static5`, `x5_fc5`, `x5_real5` (A13; `B.analyze("static5" | "forecast5" | "real5", ...)`),
    the October old-data results reader `bench.results_oct_old` (T02); command line `bench.cli_p3d` (`x5`, `oct-old`). T07
    and A13 become tier P, status `bench`; T02 becomes `results_only`; new keys `policy:x5f_nearest_fill`, `rule:x5b_recipe`.
  - After the merge no card or registry entry is `phase2` any more. The phase-3 receipts are planned: every phase-3 card says
    `receipt_status: planned (phase-3 cluster checks)` (plans in `reproduce/bench/receipts_p3a.md` ... `receipts_p3d.md`), so
    no number produced through a phase-3 module is yet a verified replay of a stored result.

- `pdeobs.measurements` (November 2026): interface for user-supplied measurement data. It keeps separate prediction
  inputs (`MeasurementInputs`), an optional evaluation reference (`EvaluationReference`) and provenance / grouping
  (`RecordTable`).
  - Target-free `predict`; `score` on a declared support with run-level aggregation.
  - Predictors: a PyTorch field model with a frozen normaliser (`TorchFieldPredictor`, `load_torch_predictor`) and the
    covariance reconstruction (`CovarianceFieldPredictor`, `fit_covariance`).
  - Coordinate-to-grid adapter; `.npz` packages with a JSON schema; command line `python -m pdeobs.measurements`.
  - Worked example: RealPDEBench Cylinder PIV (`pdeobs.measurements.realpdebench`; data not redistributed).
  - Examples in `examples/measurements/`, the replay of the completed REV-REAL evaluation in
    `reproduce/measurements/realpdebench_replay.py`, guide `docs/measurements.md`, tests `tests/test_measurements.py`.

- `pdeobs.revision.information` and `reproduce/october/analyze_information.py`: coverage and training-prior information
  measures of the observation layouts, per-record tables of the static V2 slices with the classical and the replayed
  network errors on the same masks, nested layouts on the two rough slices, deployment risk of the training layouts
  from the October per-record errors; `tests/test_revision_information.py`.
- `pdeobs.revision`: the October 2026 revision modules.
  - V2 data specification and generator, reference solvers and numerical checks.
  - V2 observation layouts: U / C / L / G, MXR3 / MXR6 / MXR2, nested sets, grid jitter.
  - Classical references.
  - Covariance-weighted reconstruction (`revision.covariance`).
  - Raw / observed / hidden error split (`revision.dc`).
  - Paired parent bootstrap (`revision.stats`).
  - RPB Poisson adapter (`revision.external.rpb`).
- `configs/paper/october/`: frozen data, observation, classical, recipe and control configurations exported from the runs.
  The historical `configs/paper/` files are unchanged.
- `docs/october_revision.md`: what the revision adds and shows; README entry point and citation
  (arXiv:2609.36521).
- `docs/public_release.md` / README: both dataset manifests at `ru1ch3n/PDE-OBS` resolve every entry to the
  new address (checked 2026-10-16).
- `THIRD_PARTY_NOTICES.md`: RPB attribution (not redistributed).
- `results/revision_october/`: run-level results of the revision (parts A and B) with manifests and a column legend.
- `reproduce/october/`: table rebuild, weights-inference replay (path C) and training reproduction (path D) from the public
  package, with `--set KEY=VALUE` recipe overrides for controlled variants.
- `pdeobs.revision.fftcompat`: cuFFT-compatible inverse real FFT for CPU replays of the FNO checkpoints.
- `docs/installation.md`: October release-candidate install check.
- `reproduce/october/score_method.py`: score any predictor (or the built-in zero / nearest / covariance references) on the
  V2 views and on converted RPB data with the revision's protocol (`--grid`: the 64^2 RPB view and the N8 resolution views);
  `rebuild_tables.py --latex`.
- `results/revision_october/final_analyses/` (E1-E5 outputs as JSON) and `paper_assets.json` (every main table bound to
  its data, models, protocol, scoring and result files).
- README rewritten as a researcher entry (current results, four reproduction levels, own method); the September grid
  is the historical layer; `docs/public_release.md` and `docs/reproducing_the_paper.md` state their scope.
- Hugging Face dataset `october2026/results/part-A/update_20261021/` and `part-B/update_20261021/`: the per-record files of the 2026-10-21 exports (E6 / E6ev, N7 confirmation of the P4 U1024 specialists, E5), beside the unchanged 2026-10-17 files (2026-10-26).
- Public deposits: the package points to the `ru1ch3n/PDE-OBS` dataset and model repositories (`configs/revision/public_deposits.yaml`, `results/public_deposits/release_map.json`, release metadata); review-archive names relabelled; receipt `results/public_deposits/relabel_receipt_20261026.json`; `results/revision_v2/access_check.json` regenerated (2026-10-26).
- Hugging Face `ru1ch3n/PDE-OBS`, `october2026/`: weights of the 663 scored October runs (the 12 E6 runs added 2026-10-21) and of
  the ten completed path D retrains (`october2026/retrains/`), the V2 data the code reads,
  and the run-level / per-record results (part B without its run-level export); `reproduce/october/README.md` and `results/revision_october/README.md`
  point there.
- Protocol enforcement of the October scripts (2026-10-28). `score_method.py` validates every prediction (shape, finite
  values), checks the record identities of every view against the split receipt, hands a custom predictor the task context
  only (`PREDICTOR_CONTEXT_KEYS`), reports `status` valid / partial / invalid (exit code 2) and refuses non-finite numbers
  in its report. `replay_inference.py` requires a stored score and the stored record count for every view of the suite,
  treats a non-finite difference as a failure, reports `status` agrees / disagrees / incomplete, and compares the
  per-record errors by identity with `--per-record`. `rebuild_tables.py` verifies the result files against the manifests
  and refuses conflicting repeated rows, non-finite means and two results feeding one cell (`--no-verify` for other inputs).
- `reproduce/october/hf_inventory.py` and `results/public_deposits/hf_inventory/`: inventory of both Hugging Face
  repositories at pinned commits (every path, size and digest), reconciled with every manifest they hold by the rules
  of each manifest schema (every entry present at its path with the recorded digest and size, view aggregates and shard
  digests recomputed, declared absences checked, the results manifests' committed files checked against the checkout);
  `release_bindings.json` binds the commits, file counts, bytes, manifest digests, inventory digests and the
  code-repository result files.
- Hugging Face `ru1ch3n/PDE-OBS-excluded-checkpoints` (2026-11-02, commit `76753bd`): weights-only archive of the 448 training runs the
  October release excluded on purpose (development screens, superseded plan blocks, failed and voided attempts, pipeline checks,
  pre-campaign experiments; no score in any table), with the exclusion class, ledger status and de-identified failure record per run
  and a root `manifest.json`. `reproduce/october/hf_inventory.py` lists and reconciles it as a third repository (`--kinds excluded`,
  `--excluded-revision`; a run over a subset of the repositories keeps the other repositories' records) and
  `results/public_deposits/hf_inventory/` holds its inventory at `76753bd` (2026-11-03: 1,395 files, every manifest entry verified).
  README, `docs/october_revision.md`, `docs/public_release.md` and `reproduce/october/README.md` name the archive; the model card of
  `ru1ch3n/PDE-OBS` points to it (2026-11-03).
- Hugging Face, `november2026/` (2026-12-17): the models of the November 2026 studies in `ru1ch3n/PDE-OBS` (STATIC-5,
  FORECAST-5, the PDE-FIND five-family baselines, REAL-5, four normaliser retrains, the DeepJEB demo, and the result-level
  RINO / PDE-FIND / KS-control models; one `models_manifest.part-<X>.json` per upload part, parts A-D), their development
  screens in `ru1ch3n/PDE-OBS-excluded-checkpoints` (`manifest.november2026.part-<X>.json`) and the generated native 1-D
  Kuramoto-Sivashinsky data in the dataset `ru1ch3n/PDE-OBS` (`november2026/ks1d/`, `data_manifest.part-A.json`). Every
  file was checked against its manifest without credentials after the upload. Third-party data (RPB, RealPDEBench,
  DeepJEB) is not redistributed; `THIRD_PARTY_NOTICES.md` and the cards name each source and licence.
- Hugging Face, `november2026/` (2026-12-19): the SDIFT pipeline weights were withdrawn. The upstream SDIFT code has no
  licence and `pdeobs.bench.sdift` lists the weights of SDIFT pipelines as never redistributed, yet 40 `ftm.pt` / `gpsd.pt`
  files had been uploaded under `november2026/results/sdift/` (parts A and C on 2026-12-17, part B on 2026-12-19; part B
  held only such files). They were deleted from the model repository and their stored files removed; `not_included` of
  `models_manifest.part-A.json` / `-B` / `-C` lists each with its SHA-256, size and the reason. The model card no longer
  lists SDIFT result groups. Every other November file is unchanged.
- `results/public_deposits/release_test_receipt_20261028.json`: receipt of the release test of 2026-10-28 (fresh virtual environments
  from the built wheel; public data, weights and per-record exports fetched without credentials): every step's exit code against its
  expectation, pytest 758 passed, the built-in scores equal to the 2026-10-27 values, both replays `agrees` with the per-record
  comparison, the negative cases, the voided-attempt check.
- `results/revision_october/exclusions.json`: the voided attempts, the duplicate classical rows and the unpublished part-B
  run-level export in machine-readable form, with the population rule for per-record aggregates and the 2026-10-28 check of
  the part-B per-record export (under the two voided run ids it holds the rows of the repeated attempts: 7 views x 1,800 rows,
  means equal to `runs_long.part-B.csv`); the per-record note of `manifest.part-B.json` states this now (its digest in
  `paper_assets.json` updated).

## 0.2.1 (2026-09-26)

See `RELEASE_NOTES_v0.2.1.md`.
