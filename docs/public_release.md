# Public release: data and trained checkpoints

This page records the data and model release inventory and verification procedure.
The 2026-09-26 archived report audited the original neutral-namespace deposits
after their de-identified re-emission (`results/revision_v2/access_check.json`,
`results/revision_v2/REPORT.md`, section 7). The current user-owned copies are
public and have the same file counts and byte-identical root manifests; on 2026-10-26 every
checkpoint digest of `results/public_deposits/release_map.json` (441), every digest of both release
manifests and the corpus summaries were verified against the copies without credentials, and the
package now points only at the copies (`configs/revision/public_deposits.yaml`, receipt
`results/public_deposits/relabel_receipt_20261026.json`). Both dataset manifests at the new address
resolve every entry to `huggingface.co/datasets/ru1ch3n/PDE-OBS` (336 and 13,440 entries,
checked 2026-10-16), so a manifest download no longer depends on the original deposit.
Historical audit records are retained unchanged.

| Resource | Location | Size |
|---|---|---|
| Physical records | `https://huggingface.co/datasets/ru1ch3n/PDE-OBS` | 3,360 shards, 244 GB with their verification sidecars under `data/`; `scrub-manifest.json` lists the rewritten files with their published digests; `summary.json` and `summary.quality.*` de-identified likewise (the correspondence to generation-time digests is `results/public_deposits/release_map.json` here) |
| Trained checkpoints | `https://huggingface.co/ru1ch3n/PDE-OBS` | 441 checkpoints (bytes unchanged) with de-identified training records, about 13 GB; `models_manifest.cluster-{A,B,C}.json` carry the published digests only (manifest v3); `results/public_deposits/release_map.json` binds them to the archived checkpoint identities |

These user-owned locations are public, not anonymous reviewer links. The
historical review-access configuration remains under `configs/revision/`.

## Records

The dataset repository holds the **complete factorial design**, not only the slice the paper
evaluates: seven PDE families x four boundary protocols x ten condition-field constructions, 2,000
records per combination divided 667/667/666 across the three physical regimes, at 128 x 128. The
paper's evaluated slice (one boundary and the `smooth_grf` construction per family, 14,000 records,
84 shards) is the subset under the seven `data/<family>/<paper boundary>/smooth_grf/` paths.

Files are the canonical HDF5 shards described in [Physical records, identities, and storage](data_schema.md),
unchanged from generation, with their `.sha256`, `.manifest.json`, `.metadata.json`, `.metadata.csv`
and `.quality.json` sidecars, plus the corpus-level `summary.json`, `summary.quality.json` and
`summary.quality.csv`.

Two checksum manifests are published beside the data, both the release-manifest v1 contract of
`src/pdeobs/download.py` (schema version 1, one entry per file with its SHA-256, byte size and
resolve URL). Each lists its shards **and** the `.manifest.json`, `.sha256` and `.quality.json`
sidecars, so a downloaded tree passes `api.load_dataset(..., verify=True)`:

| Manifest | Contents | Entries | Size |
|---|---|---:|---:|
| `release_manifest.json` | the paper-evaluated slice: one boundary and the `smooth_grf` construction per family, 14,000 records | 84 shards + 252 sidecars | 6.5 GB |
| `release_manifest_full.json` | the complete factorial design: 280 macrodomains, 560,000 records | 3,360 shards + 10,080 sidecars | 244 GB |

```bash
pdeobs download --tier full --output ./pdeobs-data \
  --manifest https://huggingface.co/datasets/ru1ch3n/PDE-OBS/resolve/main/release_manifest.json
```

The downloader validates the manifest's schema, status, tiers and digests before it fetches anything,
resumes interrupted files and verifies every file's SHA-256 on arrival; it has no default endpoint.
Every uploaded shard was checked against the `.sha256` sidecar written at generation time, and all
3,360 matched; one shard was then fetched through `pdeobs download` from its manifest entry and
accepted by `api.load_dataset(verify=True)`. The `.metadata.json` and `.metadata.csv` exports
(7.7 GB) are in the repository but not in the manifests: the loader does not need them, and every
record's metadata is also stored inside its shard.

## Checkpoints

The model repository holds the final checkpoint of every credited setting, laid out as
`models/<cluster-label>/<pde>/<method>/<train_view>/`, together with that attempt's training records
(`identity.json`, `completion.json`, `health.json`, `history.json`, `split_manifest.json`,
`factor_coverage.json`, `provenance.json`, `resolved.yaml`, the cohort protocol file, and
`checkpoints/training_config.json`). The three cluster labels stand for the machines the campaign ran
on and carry no institutional meaning.

Four properties matter when using them.

**Weights only.** Optimizer, gradient-scaler and RNG states were removed, about two thirds of each
file. The checkpoints support inference and rescoring, not exact continuation of training. The
removed keys are recorded per checkpoint in `models/models_manifest.<cluster-label>.json`.

**Anonymized metadata, unmodified parameters.** Every string naming a filesystem path, account, node,
host, scheduler job, partition, GPU identifier, interpreter or environment directory, run directory or
source-code revision was rewritten to a placeholder (`<ROOT_A>`, `<USER>`, `<NODE>`, `<JOB>`, `<PYTHON>`,
`<ENV>`, `<RUN>`, `<COMMIT-n>`), and raw scheduler records were reduced to their resource fields; model
parameters were not touched. Each manifest row records the SHA-256 of the released files only;
`results/public_deposits/release_map.json` in this repository binds each released checkpoint digest to
the original SHA-256 that the results index uses.

**Cohorts are not interchangeable.** Each row carries its training cohort, actual epochs and stop
reason. Any table that pools cohorts must say so per row, as `results/archived_campaign/results_long.csv`
does.

**Scoring provenance.** The metrics that accompany these checkpoints came from the campaign
evaluator, not from the strict scorer of [Scoring](scoring.md). Publishing the weights does not
convert an archived score into an independently rescored one.

## What is not published

The release manifests list all 441 released checkpoint files, and the release map in this
repository binds them to the original digests in the archive; all 441 bindings agree, including the
epoch-257 Heat/Transolver/random50 checkpoint absent from an older inventory.
The current prediction-verification preflight checks each actual stripped file
against its release digest before use; external availability remains distinct.

**No historical prediction arrays.** The campaign retained none. A separate
[prediction-verification exercise](prediction_verification.md) now exports new
arrays from the same checkpoints. A running verification is not a completed
all-model audit, and its artifacts do not silently replace the historical scores.

**Production consistency, not independent reference validation (September grid).** The
[hash-bound quality summary](../results/numerical_quality/README.md) reports
actual generation-time residual and consistency checks of the September corpus. No independent
reference-solution or grid-convergence study ships with that corpus. The October V2 data are
different: their labels are reference-qualified (`pdeobs.revision.reference`, `numchecks`), 48 test parents
per slice were re-solved on a finer route (final analysis E3,
`results/revision_october/final_analyses/e3_stored_vs_finer_targets.json`) and the resolution study N8 trains at
64^2 / 128^2 / 256^2; see [The October 2026 revision](october_revision.md).

**Excluded checkpoints are archived, not scored (2026-11-02).** The 448 training runs that the October release excluded
on purpose (128 development screens, 266 superseded plan blocks of the earlier plan stages H2 / H3 / H5 / H7 / P2, 34 failed
trainings, 8 pipeline checks and 12 pre-campaign experiments) are archived in the companion model repository
`ru1ch3n/PDE-OBS-excluded-checkpoints` (commit `76753bd`): per run a weights-only `weights.pt` in the format of the October
models (plus the intermediate `weights_dev_ep<N>.pt` files a development run kept), `model.json` with the exclusion class,
the queue-ledger status, the de-identified failure record and the original and released SHA-256, and `history.json`;
`manifest.json` at the repository root lists every file with its digest and the four voided attempts whose checkpoint files
were truncated and are therefore not included. None of these checkpoints contributes a score to the result tables (the
failed attempts appear there as failure rows only); the archive completes the campaign's record.

**November 2026 deposits (2026-12-17; SDIFT withdrawn 2026-12-19).** The models of the November 2026 studies are under
`november2026/` of `ru1ch3n/PDE-OBS`: run-level weights-only models (`models/<collection>/<run_id>/`: STATIC-5,
FORECAST-5, the PDE-FIND five-family baselines, REAL-5, four normaliser retrains; `models/deepjeb/`: the DeepJEB demo)
and the result-level models (`results/`: RINO, PDE-FIND encoders, KS controls), listed with their SHA-256 and size in
`models_manifest.part-<X>.json`, one per upload part (A-D). No SDIFT pipeline weights are published: the upstream SDIFT
code has no licence ([`pdeobs.bench.sdift`](bench_p2c.md)). The 40 SDIFT files (`ftm.pt` / `gpsd.pt`) uploaded under
`results/sdift/` on 2026-12-17 (parts A and C) and 2026-12-19 (part B, which held only such files) were withdrawn on
2026-12-19 and their stored files deleted; `not_included` of the part manifests lists each with its SHA-256, size and
the reason. The development screens of the November studies are under `november2026/` of
`ru1ch3n/PDE-OBS-excluded-checkpoints` (`manifest.november2026.part-<X>.json`). The generated native 1-D
Kuramoto-Sivashinsky data is `november2026/ks1d/` of the dataset `ru1ch3n/PDE-OBS` (`data_manifest.part-A.json`). After
the upload every file was checked against its manifest without credentials (LFS SHA-256 or git blob id and size). The
pinned-commit inventory below predates these deposits; the part manifests are their record. Third-party data (RPB,
RealPDEBench, DeepJEB) is not redistributed: download it from its source and convert it with the benchmark code;
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) and the repository cards name each source and licence.

## Inventory at pinned commits (2026-10-28; archive 2026-11-03)

`reproduce/october/hf_inventory.py` lists the three public repositories at pinned commits through the Hub API (every path with
its size, its LFS flag and its SHA-256, or the git blob identifier of a file stored outside LFS), reconciles every
manifest a repository holds with that listing by the rules of the manifest's schema, and writes
`results/public_deposits/hf_inventory/`: the inventory CSVs, `summary.json`, `reconciliation.json` and
`release_bindings.json`. The run of 2026-10-28:

| Repository | Commit | Files | Bytes | LFS files | Manifests reconciled |
|---|---|---:|---:|---:|---|
| dataset `ru1ch3n/PDE-OBS` | `2f76db9` (2026-10-27) | 58,441 | 287,353,808,021 | 9,770 | `release_manifest.json`, `release_manifest_full.json`, `scrub-manifest.json`, `october2026/data_manifest.part-{1,2}.json`, the results manifests of parts A and B and their `update_20261021/export_manifest.json` |
| model `ru1ch3n/PDE-OBS` | `ab1197f` (2026-10-21) | 8,501 | 17,731,853,244 | 1,114 | `models_manifest.cluster-{A,B,C}.json`, `scrub-manifest.json`, `october2026/models_manifest.part-{1,2,3}.json`, `october2026/retrains/manifest.json` |
| archive `ru1ch3n/PDE-OBS-excluded-checkpoints` | `76753bd` (2026-11-02; listed 2026-11-03) | 1,395 | 3,594,353,980 | 496 | `manifest.json` |

**Dataset.** Every entry of the nine manifests is present at its path with the recorded size, and every recorded
digest equals the repository's: 23,546 entries over 19,850 distinct files (280.7 GB), the LFS digests taken from the
Hub's records and the 10,080 sidecars listed by `release_manifest_full.json` hashed after download. The 25 views of the
data manifests agree in file count, bytes, shard count, file types and shard digest. The run-level export of part B,
declared not published by `update_20261021/export_manifest.json`, is absent. Of the four result files that
`manifest.part-A.json` and `manifest.part-B.json` also commit to this repository, both classical tables are verified
byte for byte and both run tables are superseded by the 2026-10-20 / 2026-10-21 updates recorded in this repository's
copies of the manifests (7,778 and 2,316 rows against 7,454 and 2,289 in the Hugging Face copies of 2026-10-17). The
files no manifest lists are the `.metadata.json` / `.metadata.csv` exports of the 3,360 September shards, the five
sidecars of each October shard (counted in the view aggregates), together 38,580 files and 6.6 GB, the nine manifests
and the two card files; nothing else.

**Model.** The 6,472 files under `models/` (441 weights-only checkpoints with their training records) are the entries
of the three cluster manifests, every digest verified, the 6,031 record files hashed after download. The 663 October
models (`october2026/models/`, three parts) have their `weights.pt` digest verified and their `model.json` and
`history.json` present; every run id a part declares as held by another part is found there. The ten retrains have
their weights digest verified and their records present. The 2,366 files rewritten by the de-identification
(`scrub-manifest.json`) are present. The files no manifest lists are the eight manifests and the two card files;
nothing else.

**Archive.** The 1,395 files of `ru1ch3n/PDE-OBS-excluded-checkpoints` at `76753bd`: the 1,392 entries of its root
`manifest.json` are all present with the recorded size and every recorded digest equals the repository's (496 LFS weights files
through the Hub's records, 896 JSON records hashed after download); the four runs the manifest declares `not_included` are
absent; its counts by class and by cohort agree with its entries. The files no manifest lists are the manifest itself, the card
and `.gitattributes` (3 files). The run of 2026-11-03 listed this repository only and kept the records of the two others.

`release_bindings.json` binds the three commits, their file counts and bytes, the digest of every manifest and of the three
inventory files, and the result files of this repository (recorded and checkout digests with row counts) in one
record. No problem was found.

## Licences

Code is MIT ([LICENSE](../LICENSE)). The dataset repository declares its own terms on its card; the
code licence does not cover the data. The upstream licences recorded for the adapted baselines
describe those repositories as inspected, not this release ([Methods card](methods_card.md)).
