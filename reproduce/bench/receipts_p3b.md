# pdeobs.bench phase 3b: receipt plan (M12, T09, O03 `mix:mixed_nine_views`, O15 `v2eval7_prefix_pass250`, F10 `e5compose`)

Status: a plan, written before any phase-3b run. Nothing here has been executed. The criteria are fixed now. A result that
misses one is a FAIL and stays recorded. A missing input is `not_found` (with the paths searched), never a pass. A pytest
skip is listed with its reason and is never a pass.

Code under check: the phase-3b change (new files only; `src/pdeobs/bench/_fragments/p3b.json` lists the edits
of shared files that the merge applies). The tolerance classes are those of `API_COVERAGE_AND_DESIGN.md` section 3.8:

| Class | Criterion |
|---|---|
| T0 | identical (labels, ids, eval ids, settings, counts, digests, verdicts, event lists) |
| T1 | float64 numpy: relative difference `|a - b| / max(|b|, 1e-300)` <= 1e-10 per value (expected 0.0 in the campaign's numpy / BLAS build) |
| T4 | not bitwise replayable (training): a retrain is a reproduction, never an equivalence receipt; no T4 step is planned here |

## 0. Rules of every receipt

- The receipt plan is frozen first: `B.freeze("replay_plan", <the step's criteria and sample as JSON>, <receipts>/P3B-<id>.plan.json,
  before="before any stored per-record file of the step is read")`. The runner refuses to start when the frozen plan is
  missing or changed (`B.require_frozen`).
- Replays go through `pdeobs.bench` only. Campaign roots are read only, and outputs go into new directories
  (`write_once_json`, `write_csv_gz_once`).
- Every record present on either side is compared: no missing or extra ids, and the same non-finite count.
- The receipt reports the maxima per metric.
- Negative controls (section 8) must fail where stated.
- Samples are chosen by identity: sha256 order of the run ids / sample ids, before the run.
- Receipts carry absolute paths and host names. Anything that may become public goes through `pdeobs.bench.rules.scrub`.

Placement (environment variables; the values are the cluster roots of the October, follow-up and expansion campaigns):

```
TREE=<git archive of the merged branch>     PY=<CPU venv python: numpy, scipy, torch (CPU), h5py, pyyaml, pytest>
PAPER=<follow-up root>/assets/paper_data     # the paper slice: <pde>/<boundary>/smooth_grf/<part>/shard_*.h5
RB=<follow-up root>/results                  # rev_overlap_v1/<pde>/{selection.json, retrieval_per_record.csv.gz, report.json}
OCT=<October campaign root>                 # runs/<run id>/{history.json, health.json, identity.json, completion.json, resolved.yaml, eval/}
IMP=<read-only import copy of the third account's October runs>   # runs/ (P6 / V4P6 runs trained there)
E5ROOT=<October root of the account that ran E5>                   # runs/E5compose__ns__ell0025__s<seed>/eval/e5compose/, runs/E5compose__ns__ell0025/e5.json
V2=<V2 store>                               # v2_ns_ell0025_ref128 and the P6 slices
REX=<expansion results root>                # static5/aggregate/<tag>/{aggregate.json, flags.csv, failures.csv, per_record/}
REC=<new receipts directory>
export PYTHONPATH=$TREE/src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
```

Device: every step is CPU only (`CUDA_VISIBLE_DEVICES` empty). There is no GPU step and no training. Costs are INFERRED.

| Receipt | Component | Replayed | Stored side | Sample | Class | CPU / memory / time |
|---|---|---|---|---|---|---|
| P3B-M1 | M12 | `retrieval_obs` + `select_on_dev` + scoring | `rev_overlap_v1/<pde>/selection.json`, `retrieval_per_record.csv.gz` | 4 families x 9 views x (t0, ext where stored) | T0 / T1 | 4 threads, 24 GB, 1-3 h |
| P3B-T1 | T09 | `health.check_stored_run` | `runs/<id>/health.json`, `completion.json` | every run with health.json (sha256 order; cap 600) | T0 | 1 thread, 2 GB, < 0.2 h |
| P3B-T2 | T09 | `health.detect_run` on the aggregate's own tables | STATIC-5 `flags.csv`, `aggregate.json` known_pathologies | every flagged / unflagged learned run of the aggregate | T0 | 1 thread, 4 GB, < 0.2 h |
| P3B-T3 | T09 | `health.replay_epoch_losses` | `health.json` events of kind sustained_loss_spike | runs with `loss_spike_scope: epoch` (sha256 order; cap 600) | T0 / T1 | 1 thread, 2 GB, < 0.2 h |
| P3B-S1 | O15 | `suites_p3.plan_prefix` + `check_plan_against_stored` | `runs/<P6 / V4P6 run>/eval/v2eval7_prefix_pass250/*.score.json` | all 42 runs (14 groups x 3 seeds) | T0 | 1 thread, 4 GB, < 0.3 h |
| P3B-S2 | F10 | `suites_p3.plan_e5` + `check_e5_against_stored` | `runs/E5compose__ns__ell0025__s<seed>/eval/e5compose/*.score.json` | 3 seeds x 9 blocks | T0 | 1 thread, 4 GB, < 0.1 h |
| P3B-O1 | O03 | `policies_p3.assignment`, `training_mask`, `study_config` | `results/mixed_pattern_study/receipts/<row>/stage-audit.json` | 5 rows; 300 training records per row for the masks | T0 | 2 threads, 4 GB, < 0.3 h |

## 1. P3B-M1: observation-only retrieval (M12) vs REV-OVERLAP stage D

Replayed:
- per (family, view, arm), the development choice `select_on_dev`: bank dev_train 1,500, queries dev_val 300, view masks
  from the paper seed chain;
- the test forecasts of the 200 test records in the campaign order, in one call, with the training bank of 1,800 (t0) or
  the extended bank (ext, only where `selection.json` holds an `ext` entry);
- the float64 relative L2, joint and per horizon.

Compared with the stored `selection.json` (the setting) and `retrieval_per_record.csv.gz` (columns pde, view, arm, sample_id,
regime, rel_l2_joint, h1, h2, h3, first_bank_row, first_distance; arms retrieval_t0, retrieval_ext).

Criteria:
- T0: mode, k, weight and bank_rows identical; the set of sample ids identical (200); first_bank_row identical for every
  record; 0 non-finite records;
- T1: dev_score and every entry of the candidate table <= 1e-10 relative; rel_l2_joint, h1, h2, h3 and first_distance
  <= 1e-10 relative per record. Expected 0.0: the same float64 operations on the same float32 data.

An arm without a stored setting is `not_found` (the extended bank was refused for that family), never a pass. An arm that
the bench refuses while the campaign stored it is a FAIL.

```
PDEOBS_PAPER_DATA=$PAPER PDEOBS_BENCH_REB_RESULTS=$RB $PY -m pytest -q -p no:cacheprovider -rs tests/test_bench_p3b_retrieval.py   # sample: heat R50 t0
$PY - "$PAPER" "$RB/rev_overlap_v1" "$REC/P3B-M1" <<'EOF'
import json, sys
from pathlib import Path
from pdeobs.bench.forecast import data as DA, retrieval_obs as RO
paper, stored, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
rec = {}
for fam in RO.FAMILIES:
    d = DA.load2d(fam, paper)
    for view in RO.VIEWS:
        rec[f"{fam}/{view}"] = RO.replay_rev_overlap(d, view, stored / fam, workdir=out / fam / view)
    del d
rec["pass"] = all(r["pass"] for k, r in rec.items() if k != "pass")
open(out / "P3B-M1.json", "x").write(json.dumps(rec, indent=1, default=str))
print(json.dumps({"pass": rec["pass"]}))
EOF
```

Cost: one family is about 2 GB of float32 trajectories. The extended development bank (18,000 x 16,384 float64) and its
square need about 4.7 GB, and the extended test bank about 5.7 GB. So 24 GB covers one family at a time.

## 2. P3B-T1: completion verdicts (T09) re-derived

- Replayed: `H.check_stored_run(run_dir)` for every `runs/<id>` holding `health.json` and `history.json`, under `$OCT/runs`
  and `$IMP/runs`. The batch size comes from `resolved.yaml` training.batch_size; the epochs, train_records and
  records_per_epoch from `identity.json`.
- Criterion (T0): the recomputed status, accepted flag, expected_optimizer_steps and epochs_completed equal health.json; the
  status equals completion.json.
- A run with `failure.json` and no health.json (a pathology under health_policy fail, e.g. the frozen RPB Voronoi runs,
  sustained_large_gradient) is counted as a kept failure. The step lists it with its stored error; it is neither a pass nor
  a fail of the gate.

```
for d in $(ls -d $OCT/runs/*/ $IMP/runs/*/ 2>/dev/null); do [ -f "$d/health.json" ] && echo "$d"; done | sort > $REC/P3B-T1.runs
$PY - $REC/P3B-T1.runs $REC/P3B-T1.json <<'EOF'
import hashlib, json, sys
from pathlib import Path
from pdeobs.bench import health as H
runs = sorted((Path(x.strip()) for x in open(sys.argv[1]) if x.strip()), key=lambda p: hashlib.sha256(p.name.encode()).hexdigest())[:600]
rows = [H.check_stored_run(p) for p in runs]
out = {"n": len(rows), "pass": all(r.get("pass") for r in rows), "fail": [r["run_dir"] for r in rows if not r.get("pass")], "rows": rows}
open(sys.argv[2], "x").write(json.dumps(out, indent=1, default=str)); print(json.dumps({k: out[k] for k in ("n", "pass")}))
EOF
PDEOBS_OCT_ROOT=$OCT $PY -m pytest -q -p no:cacheprovider -rs tests/test_bench_p3b_health.py -k stored_completion
```

## 3. P3B-T2: STATIC-5 pathology flags (T09) from the aggregate's own tables

- Replayed: `H.detect_run` over `per_record/<setting>__test.csv.gz` of the latest STATIC-5 aggregate (the path named by
  `static5/aggregate/latest.live.json`). Per learned (arm, seed): the per-view errors in the population order, the own views
  of the arm's policy, and the train-mean reference = the mean of the `classical|train_mean` vector of the view.
- Criteria (T0):
  - the set of (setting, arm, seed, flag) equals `flags.csv`;
  - `H.known_pathologies(flags_by_run)` gives the same `detected` lists and `all_expected_detected` values as
    `aggregate.json` "known_pathologies" for the five October runs;
  - the count of `pathology_flag` rows equals failures.csv.
- When: after the STATIC-5 aggregate is frozen (component A13 is bridged until then). Before that the step is
  `not_found`.

```
PDEOBS_BENCH_REX_RESULTS=$REX $PY -m pytest -q -p no:cacheprovider -rs tests/test_bench_p3b_health.py -k static5
```

## 4. P3B-T3: epoch-scope loss-spike events (T09)

- Replayed: `H.replay_epoch_losses([r["train_loss"] for r in history], resolved["training"])` for every run of P3B-T1
  whose resolved.yaml has `loss_spike_scope: epoch`.
- Criteria: the sustained_loss_spike events of health.json are compared with the replay. T0: the count and the epoch of
  every event. T1: loss, trailing_median and ratio. Runs on batch scope are listed, not replayed: the stored histories hold
  per-epoch values only.
- Expected: no event in a completed run (an event fails the gate).

## 5. P3B-S1: prefix-checkpoint blocks (O15, `suite:v2eval7_prefix_pass250`)

- Replayed: `S3.plan_prefix(dataset=<the run's slice>, parent_run_id=<run>)` and `SP.check_plan_against_stored` against
  `runs/<run>/eval/v2eval7_prefix_pass250/` under `$OCT` or `$IMP`, for the 42 runs `S3.PREFIX_RUN_GROUPS x
  {s1101, s1102, s1103}`. The expected ids and regimes come from `B.dataset(<slice>, root=$V2, part="test")`.
- Criteria (T0): block labels; eval ids `<run>__v2_test__prefix_pass250__<label>`; the 1,800 ids in order; expected_n;
  regimes.
- Optional (T0, when the checkpoint is kept): `torch.load(runs/<run>/checkpoints/prefix_pass250.pt, map_location="cpu")["epoch"]`
  equals `S3.prefix_epoch(250, n_train, 9000)` (50 for N 1,800, 150 for N 5,400).
- Deferred: the per-record errors need a predictor of the prefix state (`bench.load`, M03 / M04, still planned). That is
  T2-OCT, phase 3 proper.

```
PDEOBS_BENCH_V2_ROOT=$V2 PDEOBS_OCT_ROOT=$OCT PDEOBS_OCT_IMPORT_ROOT=$IMP $PY -m pytest -q -p no:cacheprovider -rs tests/test_bench_p3b_suites.py -k prefix   # one run per group
$PY - $V2 $REC/P3B-S1.json $OCT $IMP <<'EOF'
import json, os, sys
from pdeobs import bench as B
from pdeobs.bench import suites_p2 as SP, suites_p3 as S3
v2, out, roots = sys.argv[1], sys.argv[2], sys.argv[3:]
rows, cache = {}, {}
for g in S3.PREFIX_RUN_GROUPS:
    for s in S3.PREFIX_SEEDS:
        run = "%s__s%d" % (g, s)
        d = next((os.path.join(r, "runs", run, "eval", S3.PREFIX_SUITE) for r in roots if os.path.isdir(os.path.join(r, "runs", run, "eval", S3.PREFIX_SUITE))), None)
        if d is None:
            rows[run] = {"status": "not_found"}; continue
        p = S3.plan_prefix(dataset=SP.dataset_of_run(run)[0], parent_run_id=run)
        rs = cache.get(p.dataset) or cache.setdefault(p.dataset, B.dataset(p.dataset, root=v2, part="test"))
        rows[run] = SP.check_plan_against_stored(p, d, expected_ids=rs.ids, regime_of=rs.regime_of)
res = {"pass": all(r.get("pass") for r in rows.values() if r.get("status") != "not_found"), "not_found": [k for k, r in rows.items() if r.get("status") == "not_found"], "rows": rows}
open(out, "x").write(json.dumps(res, indent=1, default=str)); print(json.dumps({"pass": res["pass"], "not_found": len(res["not_found"])}))
EOF
```

## 6. P3B-S2: E5 composition blocks (F10, `suite:e5compose`; privileged diagnostic)

- Replayed: `S3.plan_e5(seed, reg=<e5.json selection.reg>)` and `S3.check_e5_against_stored` against
  `$E5ROOT/runs/E5compose__ns__ell0025__s<seed>/eval/e5compose/` for seeds 1101-1103. The ids and regimes come from
  `B.dataset("v2:ns_ell0025_ref128", root=$V2, part="test")`.
- Criteria (T0):
  - the 9 labels per seed;
  - eval ids `E5compose__ns__ell0025__s<seed>__v2_test__parent_last__<label>`;
  - the 1,800 ids in order; expected_n; regimes;
  - the plan's reg equals the stored selection (0.001 as recorded in the phase-2 plan);
  - `B.rank` refuses every arm.
- The E5 numbers (u0 errors, forecast means) are part C's receipt P2-C3. They are not repeated here.
- Where: on the account that ran E5. The step is `not_found` when `$E5ROOT` is not readable.

```
PDEOBS_BENCH_V2_ROOT=$V2 PDEOBS_BENCH_E5_ROOT=$E5ROOT $PY -m pytest -q -p no:cacheprovider -rs tests/test_bench_p3b_suites.py -k e5
```

## 7. P3B-O1: the nine-view training mixture (O03, `mix:mixed_nine_views`)

Steps:
- (a) Counts (T0). For the five stored rows (`results/mixed_pattern_study/receipts/<pde>__<method>/stage-audit.json`):
  - read the metadata of the 2,000 records of the slice (`BenchmarkDataset(...).metadata`; no field value is read);
  - split with `stable_split(..., 20260804, "<pde>|<boundary>|smooth_grf")`. Its test ids sha256 must equal the stored
    `test_sample_ids_sha256`;
  - `PL3.assignment(metadata, train)` must give the stored per_regime and total counts and
    records_without_regime_sample_index identically.
- (b) Masks (T0). For 300 training records per row (sha256 order of the sample ids):
  - `PL3.training_mask` digests (`pdeobs.revision.v2masks.mask_digest`) must equal
    `BenchmarkDataset(shards, mask={"protocol": PL3.MASK_SPEC}, mask_seed=20260804)._mask(...)` of the same records (the
    study's code path);
  - they must also equal the per-pattern paper mask of the record's component (`analyses.sub.paper_view_masks`);
  - the sha256 of `src/pdeobs/dataset.py` and `mask_specs.py` must equal `release_dataset_sha256` / `release_mask_specs_sha256`
    of study-authorization.json.
- (c) Configs (T0). `PL3.study_config` reproduces the stored config of the four fixed-500 rows from their frozen base
  (stage-audit config + diff). `PL3.check_study_config` accepts the settings-v3 row only with its recorded patch. This is
  already a synthetic test on the repository receipts.

```
PDEOBS_PAPER_DATA=$PAPER $PY -m pytest -q -p no:cacheprovider -rs tests/test_bench_p3b_policies.py      # (a) data test + (b, c) synthetic
sha256sum $TREE/src/pdeobs/dataset.py $TREE/src/pdeobs/mask_specs.py   # = 2bdae0ae... / 5b32812b... (study-authorization.json)
```

No retraining: a mixed row trained again is class T4 and is not a receipt.

## 8. Negative controls (each must FAIL its receipt)

- M1: `retrieval_per_record.csv.gz` copied with one rel_l2_joint changed by 1e-6 relative. Also a `selection.json` copy with
  k changed.
- M1 reference isolation: the predictions (digest of `RO.predict(...).values`) are unchanged when the targets are replaced
  by another record set; the scores change.
- T1: a health.json copy with optimizer_steps - 1, and one with accepted flipped.
- T2: a flags.csv copy with one flag removed.
- S1 / S2: a score.json copy with an eval id of another seed, and a per_record list with two ids swapped.
- O1: a stage-audit.json copy with one count moved between two components.

## 9. Not covered here (listed, never a pass)

- The per-record replay of the prefix states and of any network predictor (needs `bench.load`).
- The batch-scope health monitors (no per-batch records are stored).
- The S-MIX5 training and evaluation runs (tools/mixed_pattern_study; class T4 / bridge).
- The STATIC-5 flags before the STATIC-5 aggregate is frozen.
