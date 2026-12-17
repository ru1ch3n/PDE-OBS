"""Cost timing (component A06); analysis key ``cost``. ``run(config)`` dispatches on ``config["mode"]``.

What is ported is the timing PROTOCOL: the frozen definitions, the plans and task files, the timers (warm-up, synchronize,
repeats, medians, rounding) and the record layouts, plus readers of the stored timing records and of the PF5 stage
seconds. The numbers a timer produces are new environment records (tolerance class T5 of API_COVERAGE_AND_DESIGN.md 3.8):
they are never replayed and never compared as numbers. A receipt checks protocol identity (receipt R19): the definition, the
task files and work lists, the timers' structure in every output, the module digests every output records. Two
deterministic by-products are checked as such: the mean errors of the T8 classical study (equal to the N7 means, T1) and
the PF5 stage-seconds table (a reader of stored seconds, T0).

Studies
  T8 (October, decision D-0074; rev8k/costbench.py; cohort oct_v4)
    cls  CPU: centred POD of the 9,000 training fields (2,048 modes), then per confirmation record the covariance reference
         (cov_n1 at the N7 setting) and gappy POD (V4-D rank / reg): solve + reconstruction timed per record; U256 / C256 /
         U1024; mean error against the N7 mean                                  t8_classical
    gpu  one GPU task per GPU: the end-to-end predictor pass of every frozen seed-1101 U256 model at batch 32 with the fill
         cache cleared (cold) and filled (warm), and at batch 1 without loader workers; training GPU-seconds from the
         parent's receipt (attributed)                                           t8_gpu_model_cost, training_cost
  x5 COST (expansion 2026-11-10, Stage F; rex/x5cost.py, rex/stageF.py; cohort x5-20261110; frozen_cost.json first)
    pool       per model, view (U256, U1024) and batch (1, 32, 128): input (cold / warm fill cache), inference (prebuilt
               batches), whole (loader + prepare + forward + copy back); one warm-up, synchronize, medians over 3 repeats;
               batch 1 on 256 records without workers                    pool_model_cost, time_input, time_inference, time_whole
    classical  T8 cls + linear interpolation on the same records (CPU, BLAS threads 8)       t8_classical, interp_cost
    rino       layout cells (CPU), coefficient solve, coefficient map + decode, batches 1 / 128 / all     rino_cost
    sdift      observation operator, GP noise draw, posterior sampling, decode (16 / 64 parents, 8 draws): PROTOCOL AND
               PLUGIN HOOK ONLY. SDIFT has no licence; no SDIFT code is in PDE-OBS. sdift_cost times the user's own
               implementation of the four stages (SDIFTCostStages) and labels it bench.sdift.PLUGIN_LABEL. The campaign's
               SDIFT timings stay stored environment records (read_cost_record).
    pf5        encoder, closed-form refinement (CPU), decode (CPU), policy rollout, all test records in one call  pf5_cost
  PF5 stage seconds (pf5/aggregate.py, Table 5): the seconds the stage outputs recorded themselves  pf5_stage_seconds; the
    accounting rows (PF5_AGG_COSTS files) through read_accounting_rows, which drops account, user, job and node columns.

Port (tier P, verbatim; own code of the PDE-OBS authors; local copies of the campaign code, cited as file:line):
  rev8k/costbench.py  sha256 361da3fda081a2b9eb1298aeb7c086cd9a0c87cd859d9a1d9562372bcc0fa159 (196 lines): VIEWS 22, _q 25-27,
                      run_cls 30-80, _load_parent 83-124 (NOT ported: the campaign loader), run_gpu 127-169 (timing loop
                      149-165, training cost 146-148), main 172-192
  rex/x5cost.py       sha256 1543758fa288dee9defeeca94bf2d528010a2c97c2bc48c79de3b73d99be794b (318 lines): nvidia_smi 37-48,
                      cpu_info 51-65, env_info 68-85 (as public records: no host, job, partition, scratch path or GPU UUID),
                      load_parent 88-127 (NOT ported), _sync 130-132, time_input 135-144, prebuilt 147-158, time_inference
                      161-177, time_whole 180-203, run_pool 206-256 (per-model loop 234-251), run_classical 259-291, main
                      294-314
  rex/stageF.py       sha256 e586af778598ce08e0139ccc16aaf9f30d6f3cbd82ca71c447928119f76e3964 (1,638 lines): OVERLAP_FAMILIES
                      542, COST_VIEWS 1240, frozen_cost_def 1243-1265 (without its code receipt), COST_FORECASTERS 1281,
                      cost_parent_list 1284-1312 (the run lookup injected), step_cost_plan 1341-1400 (tasks 1361-1371, work
                      lists 1372-1389, estimate 1390-1392, lane 1396-1398), _sync / _timed 1403-1419, cost_rino 1422-1459,
                      cost_sdift 1462-1523 (protocol only), cost_pf5 1526-1563, step_cost_run 1566-1583, --pool-budget-s /
                      --pool-chunk defaults 1620-1621
  rex/stageD.py       sha256 905429936fe55830daf45945409ac0126ecce4de8ed076449829df8e91e5ae4a: SETTINGS 53-64, OCTOBER 70-72,
                      RINO_DATASETS 74-75, _rino_layout / _rino_cells_job 999-1009 (= bench.rino.layout_mask / cells_of at rep 0)
  rex/paths.py        sha256 ed61b3c415f2a4b40d2a2da287bd9217686ad392fd7b1e5f6167f117f43e074f: COHORT 35
  pf5/aggregate.py    sha256 32db61f2e8b4a603b24e646c7bda7e06e5427244faa0a78e7648437f978e7021 (592 lines): FAM2D / KS / SHORT
                      24-26, table5 348-363 (accounting rows 356-362), table5_stages 436-503, write_csv 539-549
  plan8k/make_t78.py  sha256 ca4ad76735d083035204806c2dc4c87a0e7257f21afb584b510b62292065243c: the T8 task files 24-37

Reused package code, never copied: bench.classical (pod_eig, cov_multi, rel, records), pdeobs.revision.classical
(gappy_coeffs, interp, rel), bench.rino (layout_mask, cells_of, coefficients_fixed, predict), bench.rino_store (stored_v1,
load_v2_static), bench.forecast (data.load2d / load_ks / view_masks, pdefind.solver_of / policy_forecast,
encoders.load_encoder / encode / refine_all / decode), bench.sdift.PLUGIN_LABEL, bench.rules (canonical_json, sha256_*,
scrub, write_once_json, code_sha).

Not ported (campaign machinery or a loader the bench does not have yet): the campaign's parent loaders
(costbench._load_parent, x5cost.load_parent: digest-checked checkpoint copies, the V4 normaliser guard), the lane and the
private SUPP_ROOT (cost_supp_root), and the network forward itself: the neural timers take the user's loader, prepare and
forward callables (October networks can be loaded with bench.load, phase 3a, and passed in as the loader). The x5 model list of the target root (rex.stageD.x5_models) is an input.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import io
import json
import math
import os
import platform
import re
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

COMPONENT = "A06"
CONTRACT = "pdeobs.bench.analyses.cost/1 (protocol port of rev8k/costbench.py, rex/x5cost.py, rex/stageF.py COST, pf5/aggregate.py Table 5)"
TOLERANCE = "T5"
LABEL = "environment record (class T5): timings are new measurements of this environment, never a replay of a stored number"
SOURCES = {
    "rev8k/costbench.py": "361da3fda081a2b9eb1298aeb7c086cd9a0c87cd859d9a1d9562372bcc0fa159",
    "rex/x5cost.py": "1543758fa288dee9defeeca94bf2d528010a2c97c2bc48c79de3b73d99be794b",
    "rex/stageF.py": "e586af778598ce08e0139ccc16aaf9f30d6f3cbd82ca71c447928119f76e3964",
    "rex/stageD.py": "905429936fe55830daf45945409ac0126ecce4de8ed076449829df8e91e5ae4a",
    "rex/paths.py": "ed61b3c415f2a4b40d2a2da287bd9217686ad392fd7b1e5f6167f117f43e074f",
    "pf5/aggregate.py": "32db61f2e8b4a603b24e646c7bda7e06e5427244faa0a78e7648437f978e7021",
    "plan8k/make_t78.py": "ca4ad76735d083035204806c2dc4c87a0e7257f21afb584b510b62292065243c",
}
# Stored artefacts of the two studies (file sha256 as stored; relative to $REX/results, $OCT and the PF5 results root)
STORED = {
    "stageF/frozen/frozen_cost.json": "83d3968b062470d6b73e1cee87b619f3d43489591680829c7b2c07aa2d999b26",
    "stageF/cost_plan/20261110T085936Z/cost_plan.json": "569845cb1a719428a5801cc2029f467924cc1c05247d3f410dd5a55deb035163",
    "stageF/cost_plan/20261110T085936Z/x5cost_pool__20261110T085936Z__c0.json": "4f1dcf6782625d5e7ae17f9af7f03f3c10350e1201220646748074cb2719bf1b",
    "stageF/cost_plan/20261110T085936Z/x5cost_pool__20261110T085936Z__c1.json": "156e7af5bc87225e8c862e52bf9126e83c6e586a63c473b14050707fc5200c1e",
    "stageF/cost_plan/20261110T085936Z/x5cost_classical__20261110T085936Z.json": "f7af1d82deced0e8d9f51ff5e4d401078e142cb77beeb8ad423a8071e067980b",
    "stageF/cost_plan/20261110T085936Z/worklist_gpu.json": "c0da7d46a0bf2b856fbb46a3f24c0322f75151c0f1ed63b61df594dec637ea5b",
    "stageF/cost_plan/20261110T085936Z/worklist_cpu.json": "4e5e07b02b7c459ba4357a2abc89a544132d125cd17217f034cc970b1adc761f",
    "stageF/cost_plan/20261110T085936Z/worklist_gpu_b.json": "fe5ca8af5d441a53945780df2070a0300fbd066b384e9b9e5280ba86b6b10848",
    "stageF/cost_plan/20261110T085936Z/worklist_cpu_pf5b.json": "5fb6d41e2f885e45fe1a62021ff152f1d88c0e21499b637b493ef7e3459ffebc",
    "stageF/cost/out/x5cost_pool__20261110T085936Z__c0.json": "f689a0c23c7283f9c6f74d41dc86330b97c37f5cd1975450f7cca67c582158ce",
    "stageF/cost/out/x5cost_pool__20261110T085936Z__c1.json": "18262352dd6d1b06f9116791b0820a66b235e28c15a7f82f4b92bb131eaa59c0",
    "stageF/cost/out/x5cost_classical__20261110T085936Z.json": "182b4dd5f37878fa3066339180cc591f37afb1228a5cd9c1f1500fd03cf217bc",
    "stageF/cost/out/cost_gpu_rino__20261110T234359Z.json": "b2dd71cb9c6f7814a4463756218086cb80cf1b605d4890b36aba186105348786",
    "stageF/cost/out/cost_gpu_sdift__20261110T234539Z.json": "8da776ec7e242cae51494de379a5c591e1e7ffc5db738bb3d1fdfa22c37b817a",
    "stageF/cost/out/cost_gpu_pf5__20261110T234859Z.json": "19676fc03bcfcf940d9331a41c0dfb8be41ce5275758fc81271375d2c98ac169",
    "stageF/cost/out/cost_cpu_rino__20261110T224142Z.json": "d463b312b1ebcc1f0a48647ed94beda32cd0963ad6aaf8a01dc43d91b11b0b29",
    "stageF/cost/out/cost_cpu_pf5__20261110T224211Z.json": "acae7e2d8f6b435537e6cbfe8a415cbe525f580c9d0fd80648180afbf55f0e3e",
    "stageF/cost/out/cost_cpu_pf5__20261110T231425Z.json": "e64f176b70d7d2c2a401e479dcd9d426ea85a7a35e8360910b6e057fb40796a1",
    "queue/tasks/T8cls__poisson__ell009.json": "48ea0cdf788c88f8f54eab4633ba39aad82a21ccaaf1f364a94d9617c8a407b1",
    "queue/tasks/T8cls__poisson__ell0025.json": "015119d06c79e432f6f7fec234938ce20c24df28d5cd4e7bb32eb5eb7bcd090b",
    "queue/tasks/T8cls__darcy__ell009.json": "fedae9c2ca5b0f99298eeba15fb4f25946a338fb057952464f40fe613d39e0ff",
    "queue/tasks/T8cls__darcy__ell0025.json": "cb4516fdf1748185d67d2f12bf2748af9fd4d2428bab9de435651626dac5a029",
    "queue/tasks/T8gpu__static.json": "6a5391af7ef6add0c1211119ce4a735ce38104b84abd94ad4ab3ecc0a1044da5",
    "aggregate/table5_stage_seconds.csv": "baf79e151aa212b401ce508f620a1a0f01831df2f9fe9de0f4981b83587b2860",
}
FROZEN_COST_FILE_SHA256 = STORED["stageF/frozen/frozen_cost.json"]
STORED_PLAN = "20261110T085936Z"

# ---------------------------------------------------------------------------------------------------------------- constants
COHORT_X5 = "x5-20261110"                                                    # rex/paths.py:35
COST_VIEWS = ("U256", "U1024")                                               # rex/stageF.py:1240
OVERLAP_FAMILIES = ("heat", "reaction_diffusion", "burgers", "navier_stokes", "kuramoto_sivashinsky")   # stageF.py:542
PF5_FAMILIES = OVERLAP_FAMILIES                                              # stageF.py:1535
KS = "kuramoto_sivashinsky"
PF5_SEED = 1101                                                              # stageF.py:1551, 1560
SETTINGS = {                                                                 # rex/stageD.py:53-64 (the fields COST uses)
    "PM": {"dataset_id": "v2_poisson_ell009_ref128", "key": "poisson", "ell": "ell009"},
    "PR": {"dataset_id": "v2_poisson_ell0025_ref128", "key": "poisson", "ell": "ell0025"},
    "DM": {"dataset_id": "v2_darcy_ell009_ref128", "key": "darcy", "ell": "ell009"},
    "DR": {"dataset_id": "v2_darcy_ell0025_ref128", "key": "darcy", "ell": "ell0025"},
    "RPB": {"dataset_id": "v2_poisson_rpb_ref128", "key": "poisson", "ell": "rpb"},
}
OCTOBER = (("V4C", "fno", "zero", ("PM", "PR", "DM", "DR")), ("RPB", "fno", "zero", ("RPB",)),          # rex/stageD.py:70-72
           ("P4", "voronoi_cnn", "voronoi", ("PM", "PR", "DM", "DR")), ("RPBn", "voronoi_cnn", "voronoi", ("RPB",)),
           ("V4C", "cno_classic", "zero", ("PM", "DR")), ("V4C", "senseiver", "points", ("PM", "DR")))
RINO_DATASETS = {"poisson_medium": ("poisson", "ell009", "PM"), "poisson_rough": ("poisson", "ell0025", "PR"),      # stageD.py:74-75
                 "darcy_medium": ("darcy", "ell009", "DM"), "darcy_rough": ("darcy", "ell0025", "DR")}
COST_FORECASTERS = ("P4__ns__ell009__fno__U256__s1101", "P4__ns__ell009__voronoi_cnn__U256__s1101")       # stageF.py:1281
POOL_BATCHES = (1, 32, 128)                                                  # stageF.py:1366; x5cost.py:214
POOL_BATCH1_RECORDS = 256                                                    # stageF.py:1366; x5cost.py:215
POOL_REPEATS = 3                                                             # stageF.py:1366; x5cost.py:216
POOL_LOADER_WORKERS = 2                                                      # stageF.py:1367; x5cost.py:213
POOL_SPLIT = "test"                                                          # stageF.py:1366
POOL_BUDGET_S = 2700.0                                                       # stageF.py:1620 (--pool-budget-s)
POOL_CHUNK = 10                                                              # stageF.py:1621 (--pool-chunk)
POOL_STAGES = ("input_cold", "input_warm", "inference", "whole_warm")        # x5cost.py:243-248
CLASSICAL_THREADS = 8                                                        # stageF.py:1368
CLASSICAL_SETTINGS = ("PM", "PR", "DM", "DR")                                # stageF.py:1369
CLASSICAL_VIEWS = ("U256", "C256", "U1024")                                  # stageF.py:1369; x5cost.py:277
RINO_SLICES = ("poisson_rough", "darcy_rough")                               # stageF.py:1428
RINO_SEED = 1101                                                             # stageF.py:1431
RINO_BATCH1_RECORDS = 256                                                    # stageF.py:1451
TIMED_REPEATS = 3                                                            # stageF.py:1409 (_timed)
SDIFT_BATCHES = (16, 64)                                                     # stageF.py:1491
SDIFT_PARENTS = 64                                                           # stageF.py:1462, 1623
SDIFT_SEED = 1101                                                            # stageF.py:1504
SDIFT_VIEW = "U256"                                                          # stageF.py:1489, 1496
SDIFT_DRAWS = 8                                                              # reb.sdift.N_DRAWS (INFERRED from the stored outputs: draws 8)
SDIFT_HEUN_STEPS = 20                                                        # reb.sdift.HEUN_STEPS (frozen_cost.json stages; stored heun_steps 20)
WORKLIST_GPU = (("rino", 15), ("sdift", 30), ("pf5", 30))                    # stageF.py:1373-1377 (minutes)
WORKLIST_CPU = (("classical", 45), ("rino", 40), ("pf5", 60))                # stageF.py:1381-1387 (minutes)
WORK_THREADS = 8
LANE = ("GPU: one debug-partition job, 1 GPU, <= 2 h, reb.lane --slots 1 on worklist_gpu.json (tasks that do not fit stay for the next job); "
        "CPU: one CPU-only job, reb.lane --slots 1 --only-prefix stageF__cost_cpu__ on worklist_cpu.json")          # stageF.py:1396-1398
X5COST_CMD = ("<campaign env> <campaign python> -m rex.x5cost <plan>/%s.json; rc=$?; rm -rf /tmp/rex-x5cost-$SLURM_JOB_ID; "
              "exit $rc")                                                    # stageF.py:1356-1360 (environment and paths as placeholders)
# T8 (rev8k/costbench.py; plan8k/make_t78.py)
T8_CLS_VIEWS = ("U256", "C256", "U1024")                                     # costbench.py:22
T8_GPU_VIEWS = ("U256", "U1024")                                             # costbench.py:149
T8_POD_MODES = 2048                                                          # costbench.py:48
T8_GPU_BATCH = 32                                                            # costbench.py:138
T8_LOADER_WORKERS = 2                                                        # costbench.py:136 (SUPP_LOADER_WORKERS default)
T8_PHASES = (("cold", 32, "workers"), ("warm", 32, "workers"), ("batch1", 1, 0))   # costbench.py:152
T8_THREADS = 8                                                               # make_t78.py:27
T8_N_TRAIN = 9000                                                            # make_t78.py:26
T8_SLICES = (("poisson", "ell009"), ("poisson", "ell0025"), ("darcy", "ell009"), ("darcy", "ell0025"))   # make_t78.py:24-25
# PF5 (pf5/aggregate.py:24-26)
FAM2D = ("heat", "burgers", "reaction_diffusion", "navier_stokes")
SHORT = {"heat": "heat", "burgers": "burgers", "reaction_diffusion": "rd", "navier_stokes": "ns"}
# accounting columns that identify accounts, users, jobs, nodes or paths: dropped by read_accounting_rows
IDENTIFYING_COLUMNS = ("account", "user", "username", "uid", "gid", "group", "jobid", "job_id", "jobidraw", "job", "jobname", "job_name",
                       "slurm_job_id", "array_job_id", "array_task_id", "nodelist", "node", "nodes", "host", "hostname", "partition", "qos",
                       "cluster", "reservation", "workdir", "submitline", "submit_line", "stdout", "stderr", "comment")
RULES = {"timings": "new environment records (T5): never replayed, never compared as numbers, never used to select or change a model",
         "warm_up": "one warm-up pass before every timed pass; torch.cuda.synchronize around GPU timings; medians over repeats",
         "mixed_jobs": "no method cost is derived from a mixed job: attributed GPU-hours (October receipts, follow-up lanes, PF5 mixed jobs) "
                       "stay labelled attributed / indicative",
         "sdift": "protocol and plugin hook only; no SDIFT code; a plugin timing carries bench.sdift.PLUGIN_LABEL",
         "privacy": "public records carry no host, job id, partition, account, scratch path or GPU UUID"}


# ---------------------------------------------------------------------------------------------------------------- definitions
def frozen_cost_def() -> dict[str, Any]:
    """rex/stageF.py:1243-1265: the frozen COST definition, verbatim, without its "code" receipt (module digest, utc, host,
    job, partition, argv: environment fields; the stored file's code receipt names rex/stageF.py by its sha256)."""
    return {"kind": "frozen_cost", "cohort": COHORT_X5,
            "hardware": "GPU parts: one NVIDIA RTX PRO 6000 Blackwell Server Edition GPU of a 1-GPU debug-partition job (<= 2 h) whose lane "
                        "runs the timing tasks one at a time (--slots 1); nothing else is scheduled on that GPU; nvidia-smi process "
                        "lists before and after every part. CPU parts: a CPU-only job whose lane runs one task at a time, BLAS threads 8, "
                        "CPU model recorded",
            "batches": {"pool_models": [1, 32, 128], "pool_batch1_records": 256, "rino": [1, 128, 1800], "sdift_parents_per_batch": [16, 64],
                        "pf5": "all test records of the family in one call (2D 200, KS 300)", "classical": "per record (T8 design, 600 confirmation parents)"},
            "stages": {"pool": ["input (loader alone: layout mask, nearest / Voronoi fill, collation; cold and warm fill cache)",
                                "inference (prepare + forward on prebuilt batches; for the V2 NS forecasters the forward is the 3-frame rollout)",
                                "whole (loader + prepare + forward + copy back)"],
                       "rino": ["layout cells (CPU)", "coefficient solve", "coefficient map (MLP) + decode (alpha @ basis)"],
                       "sdift": ["observation operator", "GP noise draw", "posterior sampling (20 Heun steps, guidance + message passing)", "decode"],
                       "pf5": ["encoder", "closed-form refinement (CPU)", "decode (CPU)", "rollout of the discovered dynamics with the frozen policy"],
                       "classical": ["POD fit", "covariance solve + reconstruction", "gappy POD", "linear interpolation"]},
            "population": "test split of each setting (V2 1,800 parents, RPB 256), frozen seed-1101 U256-trained checkpoints (and the "
                          "nearest-fill 2x2 arm), the same records and views (U256, U1024) for every method of a setting",
            "rules": ["one warm-up pass before every timed pass; torch.cuda.synchronize around GPU timings; medians over repeats",
                      "no method cost is derived from a mixed job (October attributed GPU-hours, follow-up lanes and PF5 mixed jobs stay "
                      "labelled as attributed or indicative)", "timings never select or change a model"],
            "not_covered": ["FORECAST-5 FNO / DeepONet / CNO on the old paper data (paper-data loader; not part of rex.x5cost)",
                            "the supervision control (FORECAST-5 session)"]}


FROZEN_KEYS = ("kind", "cohort", "hardware", "batches", "stages", "population", "rules", "not_covered")


def t8_protocol() -> dict[str, Any]:
    """The October T8 protocol (rev8k/costbench.py:1-14, 30-80, 127-169) as data. The study froze no definition file: its
    protocol is the module (sha256 in SOURCES) and the task files (t8_tasks); this record restates them."""
    return {"kind": "t8_cost", "cohort": "oct_v4", "module": "rev8k.costbench", "decision": "D-0074",
            "cls": {"device": "CPU-only task; BLAS threads = the task's threads (8; the module re-executes itself with OMP / MKL / "
                              "OPENBLAS_NUM_THREADS set)",
                    "population": "the 600 confirmation parents of each static slice (nothing selected or re-tuned)",
                    "fit": "centred POD of the 9,000 training fields: pod_eig at 2,048 modes, lam = s^2 / (N - 1)",
                    "per_record": ["covariance reference cov_n1 at the N7 setting: cov_multi(U[m], lam, z - mu[m], [reg]) then mu + U c",
                                   "gappy POD at the V4-D rank / reg: gappy_coeffs(U[:, :r], mu, z, m, reg) then mu + U_r c"],
                    "views": list(T8_CLS_VIEWS), "timer": "time.perf_counter around each record's solve + reconstruction",
                    "statistics": ["per_record_ms_median", "per_record_ms_p90", "total_s", "records", "distinct_masks", "observations_per_record",
                                   "load_s", "load_train_s", "fit_s", "stored_basis_mb"],
                    "check": "mean_error of each method against the N7 mean (n7_mean_error): deterministic, class T1"},
            "gpu": {"device": "one GPU evaluation task in a debug pool, one task per GPU; TF32 off",
                    "population": "the 600 confirmation parents; frozen seed-1101 U256-trained models",
                    "views": list(T8_GPU_VIEWS),
                    "phases": [{"phase": "cold", "batch": 32, "workers": T8_LOADER_WORKERS, "fill_cache": "cleared"},
                               {"phase": "warm", "batch": 32, "workers": T8_LOADER_WORKERS, "fill_cache": "filled by the cold pass"},
                               {"phase": "batch1", "batch": 1, "workers": 0}],
                    "timer": "torch.cuda.synchronize + time.perf_counter around the end-to-end predictor pass (rev8k.evalblock.predict_arrays: "
                             "loading, preprocessing incl. nearest fill, forward, copy back)",
                    "records": ["seconds (3 decimals)", "records", "ms_per_record (3 decimals)", "finite", "peak_gpu_mb"],
                    "training_cost": "gpu_seconds_attributed / devices / completed_epochs of the parent's receipt (attributed, indicative)"}}


def _t8_put(t: dict[str, Any]) -> dict[str, Any]:
    t.setdefault("package", "NEXT")                                       # make_t78.py:14
    t.setdefault("min_release_seq", 29)
    t.setdefault("max_attempts", 2)
    return t


def t8_tasks() -> list[dict[str, Any]]:
    """plan8k/make_t78.py:24-37: the four T8cls tasks and the T8gpu__static task, as the task files hold them. Parent roots
    are None (the campaign named a read-only import copy for the two Darcy Voronoi-CNN parents; a root is an environment
    field and never part of the protocol view)."""
    tasks = []
    for key in ("poisson", "darcy"):
        for ell in ("ell009", "ell0025"):
            tasks.append(_t8_put({"id": f"T8cls__{key}__{ell}", "kind": "cpu8k6", "module": "rev8k.costbench", "v2_stage": "NEXT_t8",
                                  "study": "cls", "pde": key, "dataset_id": f"v2_{key}_{ell}_ref128", "data": "v2", "n_train": T8_N_TRAIN,
                                  "threads": T8_THREADS, "cpu_only_job": True, "priority": 57, "est_hours": 0.4}))
    parents = []
    for key, ell, extra in (("poisson", "ell009", True), ("poisson", "ell0025", False), ("darcy", "ell009", False), ("darcy", "ell0025", True)):
        parents.append([f"V4C__{key}__{ell}__fno__U256__s1101", None])
        parents.append([f"P4__{key}__{ell}__voronoi_cnn__U256__s1101", None])
        if extra:
            parents.append([f"V4C__{key}__{ell}__cno_classic__U256__s1101", None])
            parents.append([f"V4C__{key}__{ell}__senseiver__U256__s1101", None])
    tasks.append(_t8_put({"id": "T8gpu__static", "kind": "train8k6", "module": "rev8k.costbench", "v2_stage": "NEXT_t8", "study": "gpu",
                          "gpu_eval": True, "parents": parents, "priority": 59, "est_hours": 0.4}))
    return tasks


# ---------------------------------------------------------------------------------------------------------------- protocol views
_STAMP = re.compile(r"\d{8}T\d{6}Z(?:-\d+-\d+)?")
_T8_CLS_KEYS = ("id", "module", "study", "pde", "dataset_id", "data", "n_train", "threads", "cpu_only_job")
_T8_GPU_KEYS = ("id", "module", "study", "gpu_eval", "parents")
_POOL_KEYS = ("id", "study", "cohort", "parents", "split", "batches", "batch1_records", "repeats", "loader_workers", "budget_s", "frozen_cost")
_CLS_KEYS = ("id", "study", "cohort", "threads", "datasets", "views", "frozen_cost")
_WORK_KEYS = ("tid", "cmd", "slots", "minutes", "threads", "cpu_only", "env")


def _nostamp(s: Any) -> Any:
    return _STAMP.sub("<stamp>", s) if isinstance(s, str) else s


def _is_path(tok: str) -> bool:
    return tok.startswith("/") or bool(re.match(r"^[A-Za-z]:[\\/]", tok))


def _norm_cmd(cmd: Any) -> Any:
    """A work-list command without its environment: the x5cost runs as '-m rex.x5cost <task id>', paths as <path>."""
    if not isinstance(cmd, str):
        return cmd
    if "-m rex.x5cost " in cmd:
        task = cmd.split("-m rex.x5cost ", 1)[1].split(";", 1)[0].strip()
        name = task.replace("\\", "/").rsplit("/", 1)[-1]
        return "-m rex.x5cost <plan>/" + _nostamp(name)
    return " ".join("<path>" if _is_path(t) else t for t in cmd.split())


def protocol_kind(obj: Any) -> str:
    """frozen_cost | cost_plan | x5_pool | x5_classical | t8_cls | t8_gpu | worklist."""
    if isinstance(obj, list):
        return "worklist"
    if not isinstance(obj, Mapping):
        raise TypeError("a protocol object is a JSON object or a work list")
    if obj.get("kind") == "frozen_cost":
        return "frozen_cost"
    if obj.get("kind") == "stageF_cost_plan":
        return "cost_plan"
    if obj.get("module") == "rev8k.costbench":
        return {"cls": "t8_cls", "gpu": "t8_gpu"}[obj.get("study")]
    if obj.get("study") == "pool" and "batches" in obj:
        return "x5_pool"
    if obj.get("study") == "classical" and "datasets" in obj:
        return "x5_classical"
    raise ValueError("not a COST protocol object (frozen_cost, cost_plan, x5 task, T8 task, work list)")


def protocol_view(obj: Any, kind: str | None = None) -> Any:
    """The protocol fields of a definition, plan, task file or work list: every environment field (roots, output paths,
    commands' environment and interpreter, the plan stamp, the definition's code receipt) is left out; the frozen
    definition is referenced by its file sha256. Two objects with equal views run the same protocol."""
    k = kind or protocol_kind(obj)
    if k == "frozen_cost":
        return {key: obj[key] for key in FROZEN_KEYS if key in obj}
    if k == "worklist":
        return [{key: (_nostamp(e.get(key)) if key == "tid" else _norm_cmd(e.get(key)) if key == "cmd" else e.get(key)) for key in _WORK_KEYS}
                for e in obj]
    if k == "cost_plan":
        return {"frozen": (obj.get("frozen") or {}).get("sha256"),
                "pool_parents_todo": [[str(p[0]), list(p[2]) if len(p) > 2 else None] for p in obj.get("pool_parents_todo") or []],
                "pool_parents_done_before": sorted(obj.get("pool_parents_done_before") or []),
                "pool_parents_missing": list(obj.get("pool_parents_missing") or []),
                "tasks": [_nostamp(t) for t in obj.get("tasks") or []], "estimate_s": obj.get("estimate_s"), "lane": obj.get("lane")}
    keys = {"t8_cls": _T8_CLS_KEYS, "t8_gpu": _T8_GPU_KEYS, "x5_pool": _POOL_KEYS, "x5_classical": _CLS_KEYS}[k]
    v = {key: obj.get(key) for key in keys}
    v["id"] = _nostamp(v["id"])
    if k == "t8_gpu":
        v["parents"] = [str(p[0]) for p in obj.get("parents") or []]
    if k == "x5_pool":
        v["parents"] = [[str(p[0]), list(p[2]) if len(p) > 2 else None] for p in obj.get("parents") or []]
    if k in ("x5_pool", "x5_classical"):
        v["frozen_cost"] = (obj.get("frozen_cost") or {}).get("sha256")
        v["datasets" if k == "x5_classical" else "batches"] = list(v.get("datasets" if k == "x5_classical" else "batches") or [])
    return v


def protocol_digest(obj: Any, kind: str | None = None) -> str:
    """sha256 of the canonical JSON of :func:`protocol_view` (bench.rules.canonical_json)."""
    from ..rules import canonical_json, sha256_text
    return sha256_text(canonical_json(protocol_view(obj, kind)))


# ---------------------------------------------------------------------------------------------------------------- plan
def pool_parents(locate: Callable[[str], str | None] | None = None, x5_models: Sequence[str] = ()) -> tuple[list, list]:
    """rex/stageF.py:1284-1312 with the run lookup injected: ([run, root, views] found, missing run ids) in the campaign's
    order: the two V2 NS medium forecasters (view U256), the October STATIC-5 models of OCTOBER (U256, U1024), then the x5
    models (``x5_models``: the U256-trained seed-1101 ids of the target root, rex.stageD.x5_models). ``locate(run)`` returns
    the root holding the completed run or None; without it every run counts as found (root None)."""
    found, missing = [], []

    def _try(rid: str, views: Sequence[str]) -> None:
        root = locate(rid) if locate is not None else None
        if locate is None or root is not None:
            found.append([rid, root, list(views)])
        else:
            missing.append(rid)
    for rid in COST_FORECASTERS:
        _try(rid, ["U256"])
    for cohort, tok, _fill, settings in OCTOBER:
        for st in settings:
            s = SETTINGS[st]
            _try("%s__%s__%s__%s__U256__s1101" % (cohort, s["key"], s["ell"], tok), COST_VIEWS)
    for rid in x5_models:
        _try(str(rid), COST_VIEWS)
    return found, missing


def cost_estimate(n_todo: int, n_tasks: int, pf5: bool = True) -> dict[str, int]:
    """rex/stageF.py:1390-1392 (seconds)."""
    est = {"rino_gpu_s": 300, "sdift_gpu_s": 1200, "pf5_gpu_s": 900 if pf5 else 0, "pool_gpu_s_per_parent": 200,
           "pool_gpu_s": 200 * n_todo + 120 * n_tasks, "classical_cpu_s": 1800, "rino_cpu_s": 1500, "pf5_cpu_s": 2400 if pf5 else 0}
    est["gpu_total_s"] = est["rino_gpu_s"] + est["sdift_gpu_s"] + est["pf5_gpu_s"] + est["pool_gpu_s"]
    return est


def cost_plan(parents: Sequence[Sequence[Any]], *, stamp: str = "<stamp>", done: Iterable[str] = (), missing: Sequence[str] = (),
              pool_budget_s: float = POOL_BUDGET_S, pool_chunk: int = POOL_CHUNK, pf5: bool = True, frozen: Mapping[str, Any] | None = None,
              out: str = "<out>") -> dict[str, Any]:
    """rex/stageF.py:1341-1400 without the file system: the pool tasks (``pool_chunk`` parents each), the classical task,
    the GPU and CPU work lists and the estimate. ``parents`` = [[run, root, views], ...] (pool_parents); runs in ``done``
    are left out; ``frozen`` = the {path, sha256} reference of the frozen definition file (freeze_cost; None = not frozen
    yet). Commands carry placeholders for the campaign environment, interpreter and paths (protocol_view ignores them)."""
    done = set(done)
    todo = [list(x) for x in parents if x[0] not in done]
    ref = dict(frozen) if frozen is not None else None
    chunk_n = max(1, int(pool_chunk))
    tasks = []
    for k in range(0, len(todo), chunk_n):
        tasks.append({"id": "x5cost_pool__%s__c%d" % (stamp, k // chunk_n), "study": "pool", "cohort": COHORT_X5, "out": str(out),
                      "parents": todo[k:k + chunk_n], "split": POOL_SPLIT, "batches": list(POOL_BATCHES), "batch1_records": POOL_BATCH1_RECORDS,
                      "repeats": POOL_REPEATS, "loader_workers": POOL_LOADER_WORKERS, "budget_s": float(pool_budget_s), "frozen_cost": ref})
    cls = {"id": "x5cost_classical__%s" % stamp, "study": "classical", "cohort": COHORT_X5, "out": str(out), "threads": CLASSICAL_THREADS,
           "datasets": [SETTINGS[st]["dataset_id"] for st in CLASSICAL_SETTINGS], "views": list(CLASSICAL_VIEWS), "frozen_cost": ref}
    pf5_flag = " --pf5-code <path>" if pf5 else ""
    gpu = [{"tid": "stageFgpu__cost__%s__rino" % stamp, "cmd": "@CUDA -m rex.stageF cost-gpu --part rino", "slots": 1, "minutes": 15, "threads": 8},
           {"tid": "stageFgpu__cost__%s__sdift" % stamp, "cmd": "@CUDA -m rex.stageF cost-gpu --part sdift", "slots": 1, "minutes": 30, "threads": 8}]
    if pf5:
        gpu.append({"tid": "stageFgpu__cost__%s__pf5" % stamp, "cmd": "@CUDA -m rex.stageF cost-gpu --part pf5" + pf5_flag, "slots": 1, "minutes": 30,
                    "threads": 8, "env": {"PF5_TORCH_THREADS": "8"}})
    for t in tasks:
        gpu.append({"tid": "stageFgpu__cost__%s" % t["id"], "cmd": X5COST_CMD % t["id"], "slots": 1,
                    "minutes": int(math.ceil(float(pool_budget_s) / 60.0)) + 15, "threads": 8})
    cpu = [{"tid": "stageF__cost_cpu__%s__classical" % stamp, "cmd": X5COST_CMD % cls["id"], "slots": 1, "minutes": 45, "threads": 8, "cpu_only": True},
           {"tid": "stageF__cost_cpu__%s__rino" % stamp, "cmd": "@CPU -m rex.stageF cost-cpu --part rino --threads 8", "slots": 1, "minutes": 40,
            "threads": 8, "cpu_only": True}]
    if pf5:
        cpu.append({"tid": "stageF__cost_cpu__%s__pf5" % stamp, "cmd": "@CPU -m rex.stageF cost-cpu --part pf5" + pf5_flag, "slots": 1, "minutes": 60,
                    "threads": 8, "cpu_only": True, "env": {"PF5_TORCH_THREADS": "8"}})
    plan = {"kind": "stageF_cost_plan", "frozen": ref, "pool_parents_todo": todo, "pool_parents_done_before": sorted(done),
            "pool_parents_missing": list(missing), "tasks": [t["id"] for t in tasks + [cls]], "estimate_s": cost_estimate(len(todo), len(tasks), pf5),
            "lane": LANE}
    files = {t["id"]: t for t in tasks + [cls]}
    plan_d = dict(plan, task_files=files, worklists={"gpu": gpu, "cpu": cpu})
    plan_d["protocol_sha256"] = {"plan": protocol_digest(plan, "cost_plan"), "tasks": {k: protocol_digest(v) for k, v in files.items()},
                                 "worklist_gpu": protocol_digest(gpu, "worklist"), "worklist_cpu": protocol_digest(cpu, "worklist"),
                                 "frozen_definition": protocol_digest(frozen_cost_def(), "frozen_cost")}
    return plan_d


def freeze_cost(path: str | Path) -> dict[str, Any]:
    """Write the frozen definition once (frozen_cost_def + a code receipt WITHOUT host, job or partition): the bench
    counterpart of 'python -m rex.stageF freeze --study cost'. Returns the {path, sha256} reference for cost_plan."""
    from ..rules import code_sha, sha256_file, utc, write_once_json
    rec = dict(frozen_cost_def(), code={"module": __name__, "module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                        "bench": code_sha(), "utc": utc(), "python": platform.python_version()})
    p = write_once_json(Path(path), rec)
    return {"path": str(p), "sha256": sha256_file(p)}


# ---------------------------------------------------------------------------------------------------------------- timers
def sync(device: Any) -> None:
    """rex/stageF.py:1403-1406 (rex/x5cost.py:130-132 on the GPU): torch.cuda.synchronize on a CUDA device, nothing on CPU."""
    if str(device).startswith("cuda"):
        import torch
        torch.cuda.synchronize()


def timed(fn: Callable[[], Any], device: Any = "cpu", repeats: int = TIMED_REPEATS) -> tuple[float, list[float], Any]:
    """rex/stageF.py:1409-1419: one warm-up call, then ``repeats`` timed calls, each closed by a synchronize; (median
    seconds, every timing rounded to 5 decimals, the last result)."""
    fn()
    sync(device)
    ts, out = [], None
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        out = fn()
        sync(device)
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), [round(x, 5) for x in ts], out


def time_input(loader: Iterable[Mapping[str, Any]], max_records: int = 0) -> dict[str, Any]:
    """rex/x5cost.py:135-144: the loader alone (layout mask, fill, collation) over its batches, stopping after
    ``max_records`` (0 = all); a batch's record count is len(batch['metadata'])."""
    t0 = time.perf_counter()
    n = 0
    for b in loader:
        n += len(b["metadata"])
        if max_records and n >= max_records:
            break
    dt = time.perf_counter() - t0
    return {"seconds": round(dt, 4), "records": n, "ms_per_record": round(1e3 * dt / max(n, 1), 4)}


def prebuilt(loader: Iterable[Any], prepare: Callable[[Any], Sequence[Any]], max_records: int = 0) -> tuple[list, int]:
    """rex/x5cost.py:147-158: the batches prepared once on the device (pdeobs.training.prepare_batch_with_context); the
    record count of a prepared batch is len(prepared[4]) (its metadata)."""
    out, n = [], 0
    for b in loader:
        out.append(prepare(b))
        n += len(out[-1][4])
        if max_records and n >= max_records:
            break
    return out, n


def time_inference(forward: Callable[[Sequence[Any]], Any], batches: Sequence[Sequence[Any]], n: int, repeats: int = POOL_REPEATS,
                   device: Any = "cuda") -> dict[str, Any]:
    """rex/x5cost.py:161-177: under torch.no_grad one warm-up forward of the first prebuilt batch, then ``repeats`` timed
    passes over every batch, each closed by a synchronize; median. ``forward(prepared)`` is the model call of the campaign
    (pdeobs.training._forward on (inputs, mask, target, geometry, metadata))."""
    import torch
    with torch.no_grad():
        forward(batches[0])                                                   # warm-up
        sync(device)
        times = []
        for _ in range(max(1, repeats)):
            t0 = time.perf_counter()
            for b in batches:
                forward(b)
            sync(device)
            times.append(time.perf_counter() - t0)
    med = statistics.median(times)
    return {"seconds_median": round(med, 4), "seconds_all": [round(x, 4) for x in times], "records": n,
            "ms_per_record": round(1e3 * med / max(n, 1), 4)}


def _to_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.float().cpu().numpy()                                       # x5cost.py:194
    return np.asarray(x)


def time_whole(loader: Callable[[], Iterable[Any]], prepare: Callable[[Any], Sequence[Any]], forward: Callable[[Sequence[Any]], Any],
               max_records: int = 0, repeats: int = POOL_REPEATS, device: Any = "cuda") -> dict[str, Any]:
    """rex/x5cost.py:180-203: loader + prepare + forward + copy back (.float().cpu().numpy()) with a FRESH loader per repeat
    (``loader()``), synchronized; median; ``finite`` = every prediction finite."""
    import torch
    times, n, finite = [], 0, True
    with torch.no_grad():
        for _ in range(max(1, repeats)):
            sync(device)
            t0 = time.perf_counter()
            n = 0
            for b in loader():
                prepared = prepare(b)
                pred = _to_numpy(forward(prepared))
                finite = finite and bool(np.isfinite(pred).all())
                n += len(prepared[4])
                if max_records and n >= max_records:
                    break
            sync(device)
            times.append(time.perf_counter() - t0)
    med = statistics.median(times)
    return {"seconds_median": round(med, 4), "seconds_all": [round(x, 4) for x in times], "records": n,
            "ms_per_record": round(1e3 * med / max(n, 1), 4), "finite": finite}


def pool_model_cost(loader: Callable[[int, int], Iterable[Any]], prepare: Callable[[Any], Sequence[Any]], forward: Callable[[Sequence[Any]], Any], *,
                    views: Sequence[str] = COST_VIEWS, set_view: Callable[[str], None] | None = None,
                    reset_fill_cache: Callable[[], None] | None = None, batches: Sequence[int] = POOL_BATCHES,
                    workers: int = POOL_LOADER_WORKERS, batch1_records: int = POOL_BATCH1_RECORDS, repeats: int = POOL_REPEATS,
                    device: Any = "cuda") -> dict[str, Any]:
    """rex/x5cost.py:234-251 for one loaded model: for every view (``set_view`` applies the layout: rev8k's apply_v2_protocol
    at rep 0) and batch size: input_cold (fill cache cleared by ``reset_fill_cache``), input_warm, inference on prebuilt
    batches, whole_warm (batch 1: one pass, otherwise ``repeats``); batch 1 runs without loader workers on the first
    ``batch1_records`` records; peak GPU memory per view. ``loader(batch, workers)`` returns a FRESH iterable of collated
    batches (rev8k.evalblock._loader). Returns the record's "views" section."""
    cuda = str(device).startswith("cuda")
    out = {}
    for v in views:
        if set_view is not None:
            set_view(v)
        if cuda:
            import torch
            torch.cuda.reset_peak_memory_stats()
        vr = {}
        for b in batches:
            wk = 0 if b == 1 else workers
            cap = batch1_records if b == 1 else 0
            if reset_fill_cache is not None:
                reset_fill_cache()
            r = {"input_cold": time_input(loader(b, wk), cap)}
            r["input_warm"] = time_input(loader(b, wk), cap)
            bl, n = prebuilt(loader(b, wk), prepare, cap)
            r["inference"] = time_inference(forward, bl, n, repeats, device)
            del bl
            r["whole_warm"] = time_whole(lambda b=b, wk=wk: loader(b, wk), prepare, forward, cap, 1 if b == 1 else repeats, device)
            vr["batch%d" % b] = r
        if cuda:
            import torch
            vr["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
        out[v] = vr
    return out


def t8_gpu_model_cost(predict_arrays: Callable[[int, int], Sequence[Any]], *, views: Sequence[str] = T8_GPU_VIEWS,
                      set_view: Callable[[str], None] | None = None, reset_fill_cache: Callable[[], None] | None = None,
                      workers: int = T8_LOADER_WORKERS, device: Any = "cuda") -> dict[str, Any]:
    """rev8k/costbench.py:149-165 for one loaded model: per view the end-to-end predictor pass ``predict_arrays(batch,
    workers)`` -> (ids, predictions, ...) (rev8k.evalblock.predict_arrays) at batch 32 cold (fill cache cleared), batch 32
    warm, batch 1 without workers; seconds and ms per record at 3 decimals, finite, peak GPU memory."""
    cuda = str(device).startswith("cuda")
    out = {}
    for v in views:
        if set_view is not None:
            set_view(v)
        r = {}
        for phase, batch, wk in (("cold", T8_GPU_BATCH, workers), ("warm", T8_GPU_BATCH, workers), ("batch1", 1, 0)):
            if phase == "cold" and reset_fill_cache is not None:
                reset_fill_cache()
            sync(device)
            t1 = time.perf_counter()
            res = predict_arrays(batch, wk)
            sync(device)
            dt = time.perf_counter() - t1
            ids, pred = res[0], res[1]
            r[phase] = {"seconds": round(dt, 3), "records": len(ids), "ms_per_record": round(1e3 * dt / max(len(ids), 1), 3),
                        "finite": bool(np.isfinite(_to_numpy(pred)).all())}
        if cuda:
            import torch
            r["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
            torch.cuda.reset_peak_memory_stats()
        out[v] = r
    return out


def training_cost(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """rev8k/costbench.py:146-148: the training cost recorded by the parent's receipt (attributed GPU-seconds, devices,
    epochs). Attributed: training jobs could share a GPU, so this is indicative, never a method cost of its own."""
    return {"train_gpu_seconds": receipt.get("gpu_seconds_attributed"), "train_devices": receipt.get("devices"),
            "train_epochs": receipt.get("completed_epochs"), "label": "attributed (indicative; no method cost is derived from a mixed job)"}


def _q(v: Sequence[float], q: float) -> float | None:
    """rev8k/costbench.py:25-27."""
    return float(np.quantile(np.asarray(v), q)) if v else None


def t8_classical(train: Any, confirm: Callable[[str], Any], settings: Mapping[str, Any], *, n7_views: Mapping[str, Any] | None = None,
                 views: Sequence[str] = T8_CLS_VIEWS, threads: int | None = T8_THREADS, task_id: str | None = None,
                 dataset_id: str | None = None) -> dict[str, Any]:
    """rev8k/costbench.py:30-80 (= rex x5cost 'classical' per slice): ``train`` = bench.classical.ClassicalRecords of the
    training split under U256 (or a callable returning them: then load_train_s is the loading time); ``confirm(view)`` ->
    ClassicalRecords of the confirmation split under the view; ``settings`` {cov_reg, gappy_rank, gappy_reg} = the N7
    setting (n7.json settings cov_n1_reg / gappy_rank / gappy_reg); ``n7_views`` = n7.json 'views' (n7_mean_error).
    Set the BLAS threads before Python starts (the campaign re-executed itself with them); ``threads`` is recorded."""
    from ...revision import classical as C
    from ..classical import cov_multi, pod_eig, rel
    reg, g_rank, g_reg = settings["cov_reg"], settings["gappy_rank"], settings["gappy_reg"]
    out = {"task": task_id, "study": "cls", "dataset_id": dataset_id, "threads": threads,
           "settings": {"cov_reg": reg, "gappy_rank": g_rank, "gappy_reg": g_reg}, "views": {}}
    t0 = time.time()
    tr = train() if callable(train) else train
    Xtr = tr.X
    out["load_train_s"] = round(time.time() - t0, 2)
    out["train_records"], out["state_dim"] = int(Xtr.shape[0]), int(np.prod(Xtr.shape[1:]))
    t0 = time.time()
    mu, U, s = pod_eig(Xtr, T8_POD_MODES)
    lam = (s ** 2 / (Xtr.shape[0] - 1))[:U.shape[1]]
    out["fit_s"] = round(time.time() - t0, 2)
    out["stored_basis_mb"] = round((U.nbytes + mu.nbytes + lam.nbytes) / 2 ** 20, 1)
    del Xtr, tr
    for v in views:
        t0 = time.time()
        R = confirm(v)
        X, M, Z = R.X, R.M, R.Z
        load_s = time.time() - t0
        tc, tg, ec, eg = [], [], [], []
        for j in range(len(X)):
            t1 = time.perf_counter()
            c = cov_multi(U[M[j]], lam, Z[j] - mu[M[j]], [reg])[0]
            u = mu + U @ c
            tc.append(time.perf_counter() - t1)
            ec.append(rel(u, X[j].astype(np.float64)))
            t1 = time.perf_counter()
            Ur = U[:, :g_rank]
            cg = C.gappy_coeffs(Ur, mu, Z[j], M[j], g_reg)
            ug = mu + Ur @ cg
            tg.append(time.perf_counter() - t1)
            eg.append(rel(ug, X[j].astype(np.float64)))
        masks = {np.packbits(np.asarray(m, dtype=bool)).tobytes() for m in M}
        ref = (n7_views or {}).get(v, {})
        out["views"][v] = {
            "records": len(X), "distinct_masks": len(masks), "observations_per_record": int(np.median([int(np.sum(m)) for m in M])),
            "load_s": round(load_s, 2),
            "cov": {"per_record_ms_median": 1e3 * _q(tc, 0.5), "per_record_ms_p90": 1e3 * _q(tc, 0.9), "total_s": float(np.sum(tc)),
                    "mean_error": float(np.mean(ec)), "n7_mean_error": ref.get("cov_n1", {}).get("mean")},
            "gappy": {"per_record_ms_median": 1e3 * _q(tg, 0.5), "per_record_ms_p90": 1e3 * _q(tg, 0.9), "total_s": float(np.sum(tg)),
                      "mean_error": float(np.mean(eg)), "n7_mean_error": ref.get("gappy_pod_ridge", {}).get("mean")}}
    return out


def interp_cost(confirm: Callable[[str], Any], *, views: Sequence[str] = CLASSICAL_VIEWS) -> dict[str, Any]:
    """rex/x5cost.py:276-289: linear interpolation (pdeobs.revision.classical.interp, nearest fallback) on the same
    confirmation records: per-record time, mean error, mean fallback fraction."""
    from ...revision import classical as PC
    interp = {}
    for v in views:
        R = confirm(v)
        X, M, Z = R.X, R.M, R.Z
        side = int(round(X[0].size ** 0.5))
        tt, errs, fb = [], [], []
        for j in range(len(X)):
            t1 = time.perf_counter()
            u, frac = PC.interp(Z[j], M[j], shape=(side, side))
            tt.append(time.perf_counter() - t1)
            errs.append(PC.rel(u, np.asarray(X[j], dtype=np.float64).reshape(-1)))
            fb.append(frac)
        interp[v] = {"records": len(X), "per_record_ms_median": 1e3 * float(np.median(tt)), "per_record_ms_p90": 1e3 * float(np.quantile(tt, 0.9)),
                     "total_s": float(np.sum(tt)), "mean_error": float(np.mean(errs)), "fallback_fraction_mean": float(np.mean(fb))}
    return interp


def t8_accuracy_check(cls_record: Mapping[str, Any]) -> dict[str, Any]:
    """The deterministic part of a T8 classical record: every view's mean_error equals its n7_mean_error (the same
    estimator on the same records as N7; stored records: equal to the last bit). Reported per view and method."""
    rows, ok = [], True
    for v, r in sorted((cls_record.get("views") or {}).items()):
        for meth in ("cov", "gappy"):
            m = r.get(meth) or {}
            a, b = m.get("mean_error"), m.get("n7_mean_error")
            same = a is not None and b is not None and float(a) == float(b)
            rel = None if a is None or b is None else abs(float(a) - float(b)) / max(abs(float(b)), 1e-12)
            ok = ok and same
            rows.append({"view": v, "method": meth, "mean_error": a, "n7_mean_error": b, "rel": rel, "identical": same})
    return {"rows": rows, "status": "pass" if rows and ok else ("fail" if rows else "not_found")}


# ---------------------------------------------------------------------------------------------------------------- RINO / SDIFT / PF5
def rino_cost(basis: Any, X: np.ndarray, parents: Sequence[str], net: Mapping[str, Any], lam: float, *, pde: str, device: Any = "cpu",
              views: Sequence[str] = COST_VIEWS, task_id: str | None = None, batch1_records: int = RINO_BATCH1_RECORDS,
              repeats: int = TIMED_REPEATS, grid: int = 128, threads: int | None = None) -> dict[str, Any]:
    """rex/stageF.py:1444-1458 for one slice: per view the layout cells of every parent (CPU; bench.rino.layout_mask +
    cells_of = rex.stageD._rino_cells_job at rep 0), then for batch 1 (the first 256 records), 128 and all records the
    coefficient solve (bench.rino.coefficients_fixed) and the coefficient map + decode (bench.rino.predict), each through
    :func:`timed`. ``basis`` and ``net`` on ``device`` (rino_inputs)."""
    from ..rino import cells_of, coefficients_fixed, layout_mask, predict
    if threads:
        import torch
        torch.set_num_threads(int(threads))                                  # stageF.py:1426
    rec = {"task": task_id, "atoms": int(basis.shape[0]), "records": len(X), "views": {}}
    for v in views:
        t0 = time.perf_counter()
        cells = [cells_of(layout_mask(v, pde, p, n=grid)) for p in parents]
        vr = {"cells_ms_per_record": round(1e3 * (time.perf_counter() - t0) / len(X), 4)}
        for b in (1, 128, len(X)):
            n = len(X) if b > 1 else batch1_records
            xs, cs = X[:n], cells[:n]
            ts, all_s, alpha = timed(lambda: coefficients_fixed(basis, xs, cs, lam, device, batch=b), device, repeats)
            tm, all_m, _ = timed(lambda: predict(net, basis, alpha, device, batch=b), device, repeats)
            vr["batch%d" % b] = {"records": n, "solve_ms_per_record": round(1e3 * ts / n, 4), "map_and_decode_ms_per_record": round(1e3 * tm / n, 4),
                                 "solve_s_all": all_s, "map_s_all": all_m}
        rec["views"][v] = vr
    return rec


def rino_inputs(reb_results: str | Path, v2_store: str | Path, dataset: str, *, device: Any = "cpu", seed: int = RINO_SEED,
                weights_only: bool = True) -> dict[str, Any]:
    """The stored rev_rino_v1 U256 configuration of seed 1101 (bench.rino_store.stored_v1: final/<task>.pt and its
    dictionary; the campaign read the recipe from choice.json and the basis through reb.rino.load_basis, INFERRED equal) and
    the slice's test fields (bench.rino_store.load_v2_static): the arguments of :func:`rino_cost`."""
    from ..rino import DATASETS_V1, v1_tid
    from ..rino_store import load_v2_static, stored_v1
    model = stored_v1(reb_results, dataset, "U256", int(seed), weights_only=weights_only)
    data, _info = load_v2_static(v2_store, dataset, splits=("test",))
    net = dict(model.net)
    net["model"] = net["model"].to(device).eval()
    return {"basis": model.basis.to(device), "X": data["test"]["X"], "parents": data["test"]["parents"], "net": net, "lam": model.lam,
            "pde": DATASETS_V1[dataset][0], "task_id": v1_tid(dataset, "U256", int(seed))}


@runtime_checkable
class SDIFTCostStages(Protocol):
    """The user's OWN implementation of the four SDIFT inference stages that the COST protocol times; never the upstream
    code (SDIFT has no licence; bench.sdift). observation(rows, parents, view) -> (operator, observed values) builds the
    layouts, the observation operator and the observed values; draw_noise(seed, parents, draw) the GP noise of one draw;
    sample(operator, observed, noise) the posterior sample; decode(sample) the fields."""

    name: str

    def observation(self, rows: Sequence[Any], parents: Sequence[str], view: str) -> tuple[Any, Any]: ...

    def draw_noise(self, seed: int, parents: Sequence[str], draw: int) -> Any: ...

    def sample(self, operator: Any, observed: Any, noise: Any) -> Any: ...

    def decode(self, sample: Any) -> Any: ...


def sdift_cost(plugin: Any, rows: Sequence[Any], parents: Sequence[str], *, device: Any = "cuda", batches: Sequence[int] = SDIFT_BATCHES,
               draws: int = SDIFT_DRAWS, seed: int = SDIFT_SEED, view: str = SDIFT_VIEW) -> dict[str, Any]:
    """rex/stageF.py:1488-1521 with the stages supplied by a plugin (:class:`SDIFTCostStages`): per batch of 16 / 64
    parents the observation operator (once), then per draw the noise, the posterior sample and the decode, each closed by
    a synchronize; medians over the draws (the first includes warm-up), in ms per parent. The record carries the plugin's
    name and bench.sdift.PLUGIN_LABEL: it is not the campaign SDIFT and inherits none of its results or labels."""
    from ..sdift import PLUGIN_LABEL
    missing = [m for m in ("observation", "draw_noise", "sample", "decode") if not callable(getattr(plugin, m, None))]
    if missing:
        raise TypeError(f"an SDIFT cost plugin implements observation / draw_noise / sample / decode; missing {missing}")
    rec = {"plugin": str(getattr(plugin, "name", type(plugin).__name__)), "label": PLUGIN_LABEL, "parents": len(rows), "view": view,
           "draws": int(draws), "batches": {}}
    for b in batches:
        sel, pars = list(rows[:b]), list(parents[:b])
        sync(device)
        t0 = time.perf_counter()
        A, y = plugin.observation(sel, pars, view)
        sync(device)
        t_op = time.perf_counter() - t0
        t_noise, t_samp, t_dec = [], [], []
        for dr in range(int(draws)):
            t1 = time.perf_counter()
            noise = plugin.draw_noise(seed, pars, dr)
            sync(device)
            t2 = time.perf_counter()
            x = plugin.sample(A, y, noise)
            sync(device)
            t3 = time.perf_counter()
            plugin.decode(x)
            sync(device)
            t4 = time.perf_counter()
            t_noise.append(t2 - t1)
            t_samp.append(t3 - t2)
            t_dec.append(t4 - t3)
        rec["batches"]["parents%d" % b] = {"operator_ms_per_parent": round(1e3 * t_op / b, 3),
                                            "noise_ms_per_parent_draw": round(1e3 * statistics.median(t_noise) / b, 3),
                                            "sampling_ms_per_parent_draw": round(1e3 * statistics.median(t_samp) / b, 3),
                                            "decode_ms_per_parent_draw": round(1e3 * statistics.median(t_dec) / b, 3),
                                            "sampling_s_all_draws": [round(x, 4) for x in t_samp],
                                            "note": "medians over the %d draws (the first includes warm-up); per record-view: %d draws" % (int(draws), int(draws))}
    return rec


def _pf5_time(d: Mapping[str, Any], solver: Any, u0: np.ndarray, m: np.ndarray, shape: Sequence[int], view: str, *, support: Any, centres: Any,
              weights: Any, policy: Mapping[str, Any], net: Mapping[str, Any], device: Any, seed: int) -> dict[str, Any]:
    from ..forecast.encoders import decode, encode, refine_all
    from ..forecast.pdefind import policy_forecast
    n = len(d["test"])
    te, _, c0 = timed(lambda: encode(net, u0, m, device), device, 1)
    tr, _, c1 = timed(lambda: refine_all(net, c0, u0, m, np.asarray(net["tau2"])), "cpu", 1)
    tdc, _, u1 = timed(lambda: decode(net, c1, shape), "cpu", 1)
    tro, _, _ = timed(lambda: policy_forecast(d, solver, u1, support, centres, weights, policy, m, u0), device, 1)
    return {"records": n, "view": view, "policy": policy.get("chosen"), "seed": seed,
            "ms_per_record": {"encoder": round(1e3 * te / n, 4), "refinement_cpu": round(1e3 * tr / n, 4),
                              "decode_cpu": round(1e3 * tdc / n, 4), "rollout": round(1e3 * tro / n, 4)}}


def pf5_cost_family(d: Mapping[str, Any], *, support: Any, centres: Any, weights: Any, policy: Mapping[str, Any], net: Mapping[str, Any],
                    device: Any = "cpu", seed: int = PF5_SEED) -> dict[str, Any]:
    """rex/stageF.py:1545-1562 for one loaded family (bench.forecast.data.load2d / load_ks): the family solver
    (bench.forecast.pdefind.solver_of), the test records' frame 0, the view (KU64 for KS, R50 otherwise), the frozen
    seed-1101 encoder ``net`` (encoders.load_encoder), the stored discovery support and training coefficients, the frozen
    policy; encoder (device), closed-form refinement (CPU), decode (CPU) and the policy rollout (device) over every test
    record in one call, each with one warm-up (:func:`timed`, repeats 1)."""
    from ..forecast.data import view_masks
    from ..forecast.pdefind import solver_of
    solver = solver_of(d, device)
    test = d["test"]
    u0 = d["traj"][test, 0].astype(np.float64)
    shape = d["traj"].shape[2:]
    view = "KU64" if d["family"] == KS else "R50"
    m = view_masks(d, test, view)
    return _pf5_time(d, solver, u0, m, shape, view, support=support, centres=centres, weights=weights, policy=policy, net=net, device=device,
                     seed=seed)


def pf5_cost(families: Mapping[str, Mapping[str, Any]], *, device: Any = "cpu", seed: int = PF5_SEED) -> dict[str, Any]:
    """rex/stageF.py:1526-1563 over the five families (OVERLAP_FAMILIES order). families[family] = {"data_root" (2-D paper
    data root) | "ks_root" (the KS store), "repo" (optional), "family_dir" (results/<family>: policy.json,
    encoder_final_s1101.pt), "disc_dir" (discovery.json + train_coefs.npz; the REV-PDEFIND directory for Heat / Burgers)}.
    A family whose inputs fail is recorded as {"error": ...} (the source's rule) and the others continue."""
    from ..forecast.data import load2d, load_ks, view_masks
    from ..forecast.encoders import load_encoder
    from ..forecast.pdefind import solver_of
    out = {}
    for fam in PF5_FAMILIES:
        if fam not in families:
            continue
        spec = families[fam]
        try:
            d = load_ks(spec["ks_root"]) if fam == KS else load2d(fam, spec["data_root"], spec.get("repo"))
            fam_dir = Path(spec["family_dir"])
            disc_dir = Path(spec.get("disc_dir") or fam_dir)
            disc = _read_json(disc_dir / "discovery.json")
            support = disc["final"]["support"]
            coefs = np.load(disc_dir / "train_coefs.npz")
            centres, weights = coefs["centres"], coefs["weights"]
            policy = _read_json(fam_dir / "policy.json")
            solver = solver_of(d, device)
            test = d["test"]
            u0 = d["traj"][test, 0].astype(np.float64)
            shape = d["traj"].shape[2:]
            view = "KU64" if fam == KS else "R50"
            m = view_masks(d, test, view)
            net = load_encoder(fam_dir / ("encoder_final_s%d.pt" % int(seed)), device)
        except Exception as exc:  # noqa: BLE001 - recorded; the other families continue (stageF.py:1552-1554)
            out[fam] = {"error": repr(exc)[:300]}
            continue
        out[fam] = _pf5_time(d, solver, u0, m, shape, view, support=support, centres=centres, weights=weights, policy=policy, net=net,
                             device=device, seed=int(seed))
    return out


# ---------------------------------------------------------------------------------------------------------------- PF5 stage seconds
def _read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def pf5_stage_seconds(results: str | Path, roots: Sequence[str | Path] = (), old: str | Path | None = None) -> list[dict[str, Any]]:
    """pf5/aggregate.py:436-503 (table5_stages), verbatim: the wall-clock seconds the stage outputs recorded themselves
    (discovery, integral variant, encoder development, evaluation, baselines, KS data, KS 1-D networks) and the campaign
    trainings' last-epoch seconds (PF5*/progress.json of the campaign run roots). ``results`` = the PF5 results root,
    ``old`` = the REV-PDEFIND directory of Heat / Burgers (PF5_AGG_OLD; '' when unset, as the source), ``roots`` = the
    campaign run roots (PF5_AGG_CAMPAIGN_RUNS). A reader of stored numbers: deterministic (T0)."""
    R = Path(results)
    old = Path(old) if old is not None else Path("")
    rows: list[dict[str, Any]] = []

    def add(fam, stage, item, sec, src, n=None):
        if isinstance(sec, (int, float)) and math.isfinite(sec):
            rows.append({"family": fam, "stage": stage, "item": item, "seconds": float(sec), "records": n, "source": src})

    def J(p):
        try:
            return json.load(open(p))
        except Exception:  # noqa: BLE001 - the source's rule: an unreadable stage output is absent
            return None
    for fam in FAM2D + (KS,):
        reused = fam in ("heat", "burgers")
        coh = "rev_pdefind_v1 (reused)" if reused else "pf5-20261109"
        j = J((old if reused else R) / fam / "discovery.json") or {}
        for rn, rec in sorted((j.get("dev") or {}).items()):
            add(fam, "discovery: recipe search on development records", rn, rec.get("seconds"), coh, rec.get("records"))
            add(fam, "discovery: development rollout of the recipe", rn, rec.get("dev_rollout_seconds"), coh)
        add(fam, "discovery: final fit on all training records", j.get("chosen"), (j.get("final") or {}).get("seconds"), coh, (j.get("final") or {}).get("records"))
        for an, a in sorted((j.get("discovery_arms") or {}).items()):
            add(fam, "discovery: labelled sensitivity arm", an, (a or {}).get("seconds"), coh)
        iv = J(R / fam / "integral_variant.json") or {}
        add(fam, "integral refit variant (development subset)", iv.get("rows"), iv.get("seconds"), "pf5-20261109", iv.get("n"))
        ed = J(R / fam / "encoder_dev.json") or {}
        for en, e in sorted(ed.items()):
            if isinstance(e, dict):
                add(fam, "encoder development training (300 epochs, 1,500 / 300 development records)", en, e.get("seconds"),
                    coh if reused else "pf5-20261109")
        ev = J(R / fam / "evaluate_summary.json") or {}
        enc = [v for k, v in ev.items() if k.startswith("encoder_seconds|")]
        hyb = [v.get("seconds_rollout") for k, v in ev.items() if isinstance(v, dict) and "|encoder_refine|discovered_policy|" in k]
        n = next((v.get("n") for v in ev.values() if isinstance(v, dict) and v.get("n")), None)
        if enc and n:
            add(fam, "inference: encoder + closed-form refinement, per record (mean over views x seeds)", "hybrid", float(np.mean(enc)) / n, "pf5-20261109", n)
        if hyb and n:
            add(fam, "inference: rollout of the discovered dynamics with the policy, per record (mean over views x seeds)", "hybrid",
                float(np.mean([x for x in hyb if x is not None])) / n, "pf5-20261109", n)
        add(fam, "evaluation job total (all views, arms, seeds, diagnostics)", "evaluate", ev.get("seconds_total"), "pf5-20261109")
        bs = J(R / fam / "baselines_summary.json") or {}
        add(fam, "baselines: covariance fill + latent linear + retrieval + persistence (all views)", "baselines", bs.get("seconds_total"), "pf5-20261109")
    qp = sorted(R.glob("*/ks_qualification.json"))
    q = (J(qp[0]) if qp else None) or {}
    add(KS, "KS data: numerical qualification (development parents)", "ks_qualification", q.get("seconds"), "pf5-20261109")
    gp = sorted(R.glob("*/pf5_ks_v1_receipt.json"))
    g = (J(gp[0]) if gp else None) or {}
    add(KS, "KS data: generation of 2,400 parents", "pf5_ks_v1", g.get("seconds"), "pf5-20261109")
    for meth in ("fno", "deeponet"):
        dv = J(R / KS / ("neural_%s" % meth) / "dev.json") or {}
        for k, v in sorted(dv.items()):
            if isinstance(v, dict):
                add(KS, "KS native 1D %s: learning-rate development training" % meth, k, v.get("seconds"), "pf5-20261109")
        fs = J(R / KS / ("neural_%s" % meth) / "final_summary.json") or {}
        for k, v in sorted(fs.items()):
            if k.startswith("train_seconds|"):
                add(KS, "KS native 1D %s: formal training (seed)" % meth, k.split("|")[1], v, "pf5-20261109")
    for root in roots:
        for p in sorted(glob.glob(str(Path(root) / "PF5*" / "progress.json"))):
            pj = J(p) or {}
            cj = J(Path(p).with_name("completion.json")) or {}
            if pj.get("epoch_seconds") is not None:
                rows.append({"family": {v: k for k, v in SHORT.items()}.get(Path(p).parent.name.split("__")[1], Path(p).parent.name.split("__")[1]),
                             "stage": "campaign training: last-epoch seconds (trainings sharing one GPU)",
                             "item": Path(p).parent.name, "seconds": float(pj["epoch_seconds"]), "records": None, "source": "progress.json",
                             "epochs": cj.get("epochs") or pj.get("epoch"), "slices": cj.get("slices")})
    return rows


def stage_seconds_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    """pf5/aggregate.py:539-549 (write_csv) as text: the columns in order of first appearance, csv.DictWriter (CRLF
    lines; None as an empty field; floats by repr) - the bytes of table5_stage_seconds.csv."""
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=keys)
    w.writeheader()
    for r in rows:
        w.writerow(r)
    return buf.getvalue()


def check_stage_seconds(rows: Sequence[Mapping[str, Any]], stored_csv: str | Path) -> dict[str, Any]:
    """The recomputed stage-seconds rows against the stored table5_stage_seconds.csv: identical bytes (sha256), else the
    rows that differ (T0)."""
    data = stage_seconds_csv(rows).encode("utf-8")
    stored = Path(stored_csv).read_bytes()
    out = {"rows": len(rows), "sha256": hashlib.sha256(data).hexdigest(), "stored_sha256": hashlib.sha256(stored).hexdigest()}
    out["identical"] = out["sha256"] == out["stored_sha256"]
    if not out["identical"]:
        got = list(csv.reader(io.StringIO(data.decode("utf-8"), newline="")))
        want = list(csv.reader(io.StringIO(stored.decode("utf-8"), newline="")))
        out["stored_rows"] = max(len(want) - 1, 0)
        out["first_differences"] = [{"line": i + 1, "got": g, "stored": s} for i, (g, s) in enumerate(zip(got, want)) if g != s][:10]
    out["status"] = "pass" if out["identical"] else "fail"
    return out


def read_accounting_rows(files: Iterable[str | Path]) -> dict[str, Any]:
    """pf5/aggregate.py:356-362 (the cost rows of PF5 Table 5: JSON files {"rows": [...]} of accounting rows, PF5_AGG_COSTS,
    copied as they are; an unreadable file is a missing item) with one bench rule: identifying columns
    (IDENTIFYING_COLUMNS: account, user, job id / name, node, partition, paths ...) are dropped and the remaining text goes
    through bench.rules.scrub, so no account name, job id, host or path reaches an output. The stored PF5 aggregate had no
    accounting file (its table5_cost.csv holds no row)."""
    from ..rules import scrub
    rows, missing, dropped, n = [], [], {}, 0
    for cf in files:
        n += 1
        try:
            src = _read_json(cf).get("rows", [])
        except Exception as exc:  # noqa: BLE001 - the source's rule: a missing item, reported
            missing.append(scrub("cost file %s: %r" % (Path(cf).name, exc)))
            continue
        for r in src:
            keep = {}
            for k, v in dict(r).items():
                if str(k).strip().lower().replace(" ", "_") in IDENTIFYING_COLUMNS:
                    dropped[str(k)] = dropped.get(str(k), 0) + 1
                else:
                    keep[k] = v
            rows.append(scrub(keep))
    return {"files": n, "rows": rows, "missing": missing, "dropped_columns": dropped,
            "label": "accounting record (attributed core / GPU hours; indicative)"}


# ---------------------------------------------------------------------------------------------------------------- stored records
_FAILED = re.compile(r"\.failed-\d+")


def _public_name(name: str) -> str:
    """A stored file name without a job id (x5cost_pool__..__c1.failed-<job>.json)."""
    return _FAILED.sub(".failed-<job>", str(name))


def record_kind(rec: Mapping[str, Any]) -> str:
    """x5cost_pool | x5cost_classical | stageF_cost | t8_cls | t8_gpu | frozen_cost | cost_plan | unknown."""
    if rec.get("kind") in ("frozen_cost", "stageF_cost"):
        return str(rec["kind"])
    if rec.get("kind") == "stageF_cost_plan":
        return "cost_plan"
    if "task_file_sha256" in rec and rec.get("study") in ("pool", "classical"):
        return "x5cost_" + str(rec["study"])
    if rec.get("study") == "cls" and "views" in rec:
        return "t8_cls"
    if rec.get("study") == "gpu" and "models" in rec:
        return "t8_gpu"
    return "unknown"


_ENV_KEEP = ("python", "torch", "cuda", "gpu", "cudnn", "module", "module_sha256", "rex", "utc", "gpus_env", "numpy")
_CPU_KEEP = ("model", "cpu_count", "affinity", "threads_env")
_CODE_KEEP = ("rex", "module", "module_sha256", "utc", "python", "argv")


def _smi_public(s: Any) -> Any:
    """nvidia-smi snapshot (x5cost.py:37-48) without the GPU UUID: per GPU name, driver, memory total; the number of
    compute processes (0 = nothing else on the GPU)."""
    if not isinstance(s, Mapping):
        return s
    gpus = []
    for line in s.get("gpus") or []:
        p = [x.strip() for x in str(line).split(",")]
        gpus.append({"name": p[1] if len(p) > 1 else None, "driver": p[3] if len(p) > 3 else None, "memory_total": p[6] if len(p) > 6 else None})
    apps = s.get("apps")
    return {"gpus": gpus, "compute_processes": len(apps) if isinstance(apps, list) else apps}


def public_environment(rec: Mapping[str, Any]) -> dict[str, Any]:
    """The environment of a stored record without host, job, partition, scratch paths or GPU UUIDs."""
    env = rec.get("env") or {}
    out: dict[str, Any] = {}
    if env:
        out["env"] = {k: env[k] for k in _ENV_KEEP if k in env}
    if rec.get("cpu"):
        out["cpu"] = {k: rec["cpu"][k] for k in _CPU_KEEP if k in rec["cpu"]}
    if rec.get("code"):
        out["code"] = {k: rec["code"][k] for k in _CODE_KEEP if k in rec["code"]}
    for k in ("nvidia_smi_before", "nvidia_smi_after"):
        if rec.get(k) is not None:
            out[k] = _smi_public(rec[k])
    for k in ("device", "torch", "loader_workers", "batch", "k_per_gpu", "threads"):          # T8 records
        if k in rec and record_kind(rec).startswith("t8"):
            out[k] = rec[k]
    from ..rules import scrub
    return scrub(out)


def _errors(x: Any, path: str = "") -> list[list[str]]:
    from ..rules import scrub
    out = []
    if isinstance(x, Mapping):
        for k, v in x.items():
            if k == "error":
                out.append([path or "/", scrub(str(v))[:300]])
            else:
                out += _errors(v, f"{path}/{k}")
    return out


def _stages(view_rec: Mapping[str, Any]) -> dict[str, Any]:
    out = {}
    for bk, r in sorted(view_rec.items()):
        if not bk.startswith("batch") or not isinstance(r, Mapping):
            continue
        out[bk] = {st: {"records": (r.get(st) or {}).get("records"), "timings": len((r.get(st) or {}).get("seconds_all") or [])} for st in sorted(r)}
    return out


def record_protocol(rec: Mapping[str, Any]) -> dict[str, Any]:
    """The protocol a stored timing record actually ran (structure, stage keys, repeats seen, module digests), no number."""
    k = record_kind(rec)
    env, code = rec.get("env") or {}, rec.get("code") or {}
    if k == "x5cost_pool":
        res = rec.get("result") or {}
        models = {}
        for pid, m in (res.get("models") or {}).items():
            if not isinstance(m, Mapping) or "error" in m or "skipped" in m:
                models[pid] = {"error": isinstance(m, Mapping) and "error" in m, "skipped": isinstance(m, Mapping) and "skipped" in m}
                continue
            models[pid] = {"views": {v: _stages(vr) for v, vr in sorted((m.get("views") or {}).items())}, "split": m.get("split")}
        return {"kind": k, "x5cost_module_sha256": env.get("module_sha256"), "task_file_sha256": rec.get("task_file_sha256"),
                "batches": res.get("batches"), "loader_workers": res.get("loader_workers"), "batch1_records": res.get("batch1_records"),
                "repeats": res.get("repeats"), "models": models}
    if k == "x5cost_classical":
        sl = {}
        for ds, s in ((rec.get("result") or {}).get("slices") or {}).items():
            sl[ds] = {"error": True} if "error" in s else {"views": sorted(s.get("views") or {}), "interp_views": sorted(s.get("interp") or {}),
                                                            "threads": s.get("threads"), "settings": s.get("settings")}
        return {"kind": k, "x5cost_module_sha256": env.get("module_sha256"), "task_file_sha256": rec.get("task_file_sha256"), "slices": sl}
    if k == "stageF_cost":
        res, part = rec.get("result") or {}, rec.get("part")
        st: dict[str, Any] = {}
        for name, r in res.items():
            if not isinstance(r, Mapping) or "error" in r or "skipped" in r:
                st[name] = {"error": isinstance(r, Mapping) and "error" in r, "skipped": isinstance(r, Mapping) and "skipped" in r}
            elif part == "rino":
                st[name] = {"views": {v: {bk: len((x or {}).get("solve_s_all") or []) for bk, x in sorted(vr.items()) if bk.startswith("batch")}
                                      for v, vr in sorted((r.get("views") or {}).items())}}
            elif part == "sdift":
                st[name] = {"view": r.get("view"), "draws": r.get("draws"), "heun_steps": r.get("heun_steps"),
                            "batches": {bk: len((x or {}).get("sampling_s_all_draws") or []) for bk, x in sorted((r.get("batches") or {}).items())}}
            else:
                st[name] = {"view": r.get("view"), "seed": r.get("seed"), "records": r.get("records"), "stages": sorted(r.get("ms_per_record") or {})}
        return {"kind": k, "part": part, "device": rec.get("device"), "stageF_module_sha256": code.get("module_sha256"),
                "x5cost_module_sha256": env.get("module_sha256"), "parts": st}
    if k == "t8_cls":
        return {"kind": k, "views": sorted(rec.get("views") or {}), "settings": rec.get("settings"), "threads": rec.get("threads"),
                "train_records": rec.get("train_records")}
    if k == "t8_gpu":
        return {"kind": k, "batch": rec.get("batch"), "loader_workers": rec.get("loader_workers"),
                "models": {pid: ({"error": True} if "error" in m else {v: sorted(x for x in vr if x != "peak_gpu_mb") for v, vr in sorted((m.get("views") or {}).items())})
                           for pid, m in (rec.get("models") or {}).items()}}
    return {"kind": k}


def _strip_paths(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {k: ("<path>" if k in ("root", "supp_root", "supp_local", "out", "path") and isinstance(v, str) else _strip_paths(v)) for k, v in x.items()}
    if isinstance(x, list):
        return [_strip_paths(v) for v in x]
    return x


def read_cost_record(path: str | Path) -> dict[str, Any]:
    """A stored timing record (a rex.x5cost output, a Stage F cost part, a T8 cost_cls / cost_gpu file) as a public
    environment record: the result (labelled LABEL), the protocol it ran (record_protocol), the module digests, the
    environment without host / job / partition / paths / GPU UUIDs (public_environment), the errors it recorded."""
    from ..rules import scrub, sha256_file
    p = Path(path)
    rec = _read_json(p)
    kind = record_kind(rec)
    if kind.startswith(("x5cost", "stageF")):
        result = rec.get("result")
    else:
        result = {k: v for k, v in rec.items() if k not in ("utc",)}
    return {"file": _public_name(p.name), "sha256": sha256_file(p), "kind": kind, "task": rec.get("task"), "protocol": record_protocol(rec),
            "environment": public_environment(rec), "errors": _errors(result), "result": scrub(_strip_paths(result)), "label": LABEL}


# ---------------------------------------------------------------------------------------------------------------- R19 checks
def _item(name: str, ok: bool | None, **kw: Any) -> dict[str, Any]:
    return dict({"item": name, "status": "pass" if ok else ("not_found" if ok is None else "fail")}, **kw)


def check_task_output(rec: Mapping[str, Any], task: Mapping[str, Any] | None = None, *, task_file_sha256: str | None = None) -> dict[str, Any]:
    """Protocol identity of one rex.x5cost output with its task (T5): the x5cost module digest, the task file digest, the
    batches / workers / batch-1 cap / repeats of the task, the parents and views timed, every pool stage present with
    ``repeats`` timings (whole_warm at batch 1: one), batch-1 records within the cap. Errors are listed (a failed model is
    an error record, never a pass of that model)."""
    pr = record_protocol(rec)
    problems = []
    if pr.get("x5cost_module_sha256") != SOURCES["rex/x5cost.py"]:
        problems.append("x5cost module digest %s" % pr.get("x5cost_module_sha256"))
    if task_file_sha256 is not None and rec.get("task_file_sha256") != task_file_sha256:
        problems.append("task_file_sha256 differs from the task file")
    errs = []
    if pr["kind"] == "x5cost_pool" and task is not None:
        for key in ("batches", "loader_workers", "batch1_records", "repeats"):
            if key == "batches":
                differs = list(pr.get(key) or []) != list(task.get(key) or [])
            else:
                differs = pr.get(key) != task.get(key)
            if differs:
                problems.append(f"{key}: record {pr.get(key)!r}, task {task.get(key)!r}")
        want = {str(p[0]): list(p[2]) for p in task.get("parents") or []}
        if set(pr["models"]) != set(want):
            problems.append("models %s vs task parents %s" % (sorted(pr["models"]), sorted(want)))
        for pid, m in pr["models"].items():
            if m.get("error") or m.get("skipped"):
                errs.append(pid)
                continue
            if sorted(m["views"]) != sorted(want.get(pid, [])):
                problems.append(f"{pid}: views {sorted(m['views'])}")
            for v, st in m["views"].items():
                if sorted(st) != sorted("batch%d" % b for b in task["batches"]):
                    problems.append(f"{pid}/{v}: batches {sorted(st)}")
                for bk, stages in st.items():
                    if sorted(stages) != sorted(POOL_STAGES):
                        problems.append(f"{pid}/{v}/{bk}: stages {sorted(stages)}")
                        continue
                    b = int(bk[5:])
                    if stages["inference"]["timings"] != int(task["repeats"]):
                        problems.append(f"{pid}/{v}/{bk}: inference timings {stages['inference']['timings']}")
                    if stages["whole_warm"]["timings"] != (1 if b == 1 else int(task["repeats"])):
                        problems.append(f"{pid}/{v}/{bk}: whole timings {stages['whole_warm']['timings']}")
                    if b == 1 and any((stages[s]["records"] or 0) > int(task["batch1_records"]) for s in POOL_STAGES):
                        problems.append(f"{pid}/{v}/{bk}: batch-1 records above the cap")
    if pr["kind"] == "x5cost_classical" and task is not None:
        if sorted(pr["slices"]) != sorted(task.get("datasets") or []):
            problems.append("slices %s vs task datasets" % sorted(pr["slices"]))
        for ds, s in pr["slices"].items():
            if s.get("error"):
                errs.append(ds)
            elif s["views"] != sorted(task.get("views") or []) or s["interp_views"] != sorted(task.get("views") or []):
                problems.append(f"{ds}: views {s['views']} / {s['interp_views']}")
    return {"kind": pr["kind"], "task": rec.get("task"), "problems": problems, "errors": errs, "status": "pass" if not problems else "fail"}


def check_stagef_output(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Protocol identity of one Stage F cost part (T5): the rex/stageF.py and rex/x5cost.py digests, the part's structure:
    RINO views U256 / U1024 at batch 1 / 128 / all with 3 timings each; SDIFT view U256, 8 draws, parents16 / parents64 with
    8 sampling timings; PF5 the five families' four stages, view R50 (KU64 for KS), seed 1101."""
    pr = record_protocol(rec)
    problems, errs = [], []
    if pr.get("stageF_module_sha256") != SOURCES["rex/stageF.py"]:
        problems.append("stageF module digest %s" % pr.get("stageF_module_sha256"))
    if pr.get("x5cost_module_sha256") != SOURCES["rex/x5cost.py"]:
        problems.append("x5cost module digest %s" % pr.get("x5cost_module_sha256"))
    for name, s in (pr.get("parts") or {}).items():
        if s.get("error") or s.get("skipped"):
            errs.append(name)
            continue
        if pr["part"] == "rino":
            if name not in RINO_SLICES or sorted(s["views"]) != sorted(COST_VIEWS):
                problems.append(f"rino {name}: views {sorted(s['views'])}")
            for v, bks in s["views"].items():
                if not ({"batch1", "batch128"} <= set(bks)) or len(bks) != 3 or any(n != TIMED_REPEATS for n in bks.values()):
                    problems.append(f"rino {name}/{v}: batches {bks}")
        elif pr["part"] == "sdift":
            if s["view"] != SDIFT_VIEW or s["draws"] != SDIFT_DRAWS or s["batches"] != {"parents%d" % b: SDIFT_DRAWS for b in SDIFT_BATCHES}:
                problems.append(f"sdift {name}: {s}")
        elif pr["part"] == "pf5":
            if name not in PF5_FAMILIES or s["view"] != ("KU64" if name == KS else "R50") or s["seed"] != PF5_SEED or \
                    s["stages"] != sorted(("encoder", "refinement_cpu", "decode_cpu", "rollout")):
                problems.append(f"pf5 {name}: {s}")
    return {"kind": "stageF_cost", "part": pr.get("part"), "device": pr.get("device"), "problems": problems, "errors": errs,
            "status": "pass" if not problems else "fail"}


def check_t8_output(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Protocol identity of a stored T8 record (T5) and, for cost_cls, the deterministic accuracy check (T1)."""
    pr = record_protocol(rec)
    problems = []
    acc = None
    if pr["kind"] == "t8_cls":
        if pr["views"] != sorted(T8_CLS_VIEWS):
            problems.append(f"views {pr['views']}")
        if pr.get("train_records") != T8_N_TRAIN:
            problems.append(f"train_records {pr.get('train_records')}")
        acc = t8_accuracy_check(rec)
        if acc["status"] != "pass":
            problems.append("mean_error differs from the N7 mean")
    elif pr["kind"] == "t8_gpu":
        if pr.get("batch") != T8_GPU_BATCH:
            problems.append(f"batch {pr.get('batch')}")
        for pid, m in pr["models"].items():
            if m.get("error"):
                continue
            if sorted(m) != sorted(T8_GPU_VIEWS) or any(ph != sorted(p[0] for p in T8_PHASES) for ph in m.values()):
                problems.append(f"{pid}: {m}")
    return {"kind": pr["kind"], "problems": problems, "accuracy": acc, "status": "pass" if not problems else "fail"}


def _sha(p: Path) -> str:
    from ..rules import sha256_file
    return sha256_file(p)


def check_protocol(*, rex_results: str | Path | None = None, plan: str = STORED_PLAN, oct_root: str | Path | None = None,
                   pf5_results: str | Path | None = None, pf5_old: str | Path | None = None, pf5_roots: Sequence[str | Path] = (),
                   pf5_stage_csv: str | Path | None = None) -> dict[str, Any]:
    """Receipt R19 (COST protocol identity, class T5) on the stored artefacts, read only:
      frozen   $REX/results/stageF/frozen/frozen_cost.json: protocol_view == frozen_cost_def(); file sha256 as stored; its
               code receipt names rex/stageF.py by the ported sha256
      plan     results/stageF/cost_plan/<plan>/: every task file and the two original work lists equal (protocol_view) to the
               ones cost_plan rebuilds from the plan's own parent list; the October part of the parent list equal to
               pool_parents (with the plan's missing ids); the declared re-run work lists (entries with a "note") listed
      outputs  results/stageF/cost/out/*.json: check_task_output (with the plan's task file) / check_stagef_output
      t8       $OCT/queue/tasks/T8*.json == t8_tasks() (protocol_view); $OCT/runs/T8cls__*/cost_cls.json and
               runs/T8gpu__static/cost_gpu.json: check_t8_output (incl. the T1 accuracy check)
      pf5      pf5_stage_seconds(results, roots, old) vs the stored table5_stage_seconds.csv (T0, bytes)
    A missing input is not_found (never a pass). No timing is compared."""
    items: list[dict[str, Any]] = []
    if rex_results is not None:
        R = Path(rex_results) / "stageF"
        fp = R / "frozen" / "frozen_cost.json"
        if fp.is_file():
            fr = _read_json(fp)
            same = protocol_view(fr, "frozen_cost") == frozen_cost_def()
            items.append(_item("frozen_cost.json", same and (fr.get("code") or {}).get("module_sha256") == SOURCES["rex/stageF.py"],
                               file_sha256=_sha(fp), stored_sha256=FROZEN_COST_FILE_SHA256, file_identical=_sha(fp) == FROZEN_COST_FILE_SHA256,
                               protocol_identical=same, protocol_sha256=protocol_digest(fr, "frozen_cost"),
                               bench_protocol_sha256=protocol_digest(frozen_cost_def(), "frozen_cost")))
        else:
            items.append(_item("frozen_cost.json", None, path="results/stageF/frozen/frozen_cost.json"))
        pd = R / "cost_plan" / plan
        tasks: dict[str, dict] = {}
        task_sha: dict[str, str] = {}
        if (pd / "cost_plan.json").is_file():
            cp = _read_json(pd / "cost_plan.json")
            worklists = {p.name: _read_json(p) for p in sorted(pd.glob("worklist*.json"))}
            gpu0 = worklists.get("worklist_gpu.json") or []
            pf5 = any("--part pf5" in str(e.get("cmd")) for e in gpu0)
            rebuilt = cost_plan(cp.get("pool_parents_todo") or [], stamp=plan, done=cp.get("pool_parents_done_before") or [],
                                missing=cp.get("pool_parents_missing") or [], pf5=pf5, frozen=cp.get("frozen"))
            items.append(_item("cost_plan.json", protocol_view(cp, "cost_plan") == protocol_view(rebuilt, "cost_plan"), file_sha256=_sha(pd / "cost_plan.json"),
                               protocol_sha256=protocol_digest(cp, "cost_plan"), bench_protocol_sha256=rebuilt["protocol_sha256"]["plan"]))
            found, missing = pool_parents(lambda rid: None if rid in set(cp.get("pool_parents_missing") or []) else "<root>",
                                          [m for m in cp.get("pool_parents_missing") or [] if str(m).startswith("X5")])
            items.append(_item("pool parent list (October part)", [x[0] for x in found] == [p[0] for p in cp.get("pool_parents_todo") or []]
                               and missing == list(cp.get("pool_parents_missing") or []), found=len(found), missing=len(missing)))
            for tid in cp.get("tasks") or []:
                tp = pd / ("%s.json" % tid)
                if not tp.is_file():
                    items.append(_item("task " + tid, None))
                    continue
                t = _read_json(tp)
                tasks[tid], task_sha[tid] = t, _sha(tp)
                want = rebuilt["task_files"].get(tid)
                items.append(_item("task " + tid, want is not None and protocol_view(t) == protocol_view(want), file_sha256=task_sha[tid],
                                   protocol_sha256=protocol_digest(t), bench_protocol_sha256=None if want is None else protocol_digest(want)))
            for name, wl in worklists.items():
                if name in ("worklist_gpu.json", "worklist_cpu.json"):
                    want = rebuilt["worklists"]["gpu" if "gpu" in name else "cpu"]
                    items.append(_item(name, protocol_view(wl, "worklist") == protocol_view(want, "worklist"), file_sha256=_sha(pd / name),
                                       protocol_sha256=protocol_digest(wl, "worklist"), bench_protocol_sha256=protocol_digest(want, "worklist")))
                else:
                    orig = protocol_view(rebuilt["worklists"]["gpu" if "gpu" in name else "cpu"], "worklist")
                    plain = [e for e in wl if not e.get("note")]
                    items.append(_item(name + " (declared re-run)", all(v in orig for v in protocol_view(plain, "worklist")), file_sha256=_sha(pd / name),
                                       declared_changes=[{"tid": _nostamp(e.get("tid")), "note": e.get("note"), "cmd": _norm_cmd(e.get("cmd"))}
                                                         for e in wl if e.get("note")]))
        else:
            items.append(_item("cost_plan " + plan, None))
        od = R / "cost" / "out"
        for p in sorted(od.glob("*.json")) if od.is_dir() else []:
            rec = _read_json(p)
            kind = record_kind(rec)
            if kind.startswith("x5cost"):
                tid = rec.get("task")
                chk = check_task_output(rec, tasks.get(tid), task_file_sha256=task_sha.get(tid))
            elif kind == "stageF_cost":
                chk = check_stagef_output(rec)
            else:
                continue
            items.append(_item("output " + _public_name(p.name), chk["status"] == "pass", file_sha256=_sha(p), check=chk))
    if oct_root is not None:
        O = Path(oct_root)
        for t in t8_tasks():
            tp = O / "queue" / "tasks" / ("%s.json" % t["id"])
            if not tp.is_file():
                items.append(_item("T8 task " + t["id"], None))
                continue
            st = _read_json(tp)
            items.append(_item("T8 task " + t["id"], protocol_view(st) == protocol_view(t), file_sha256=_sha(tp),
                               protocol_sha256=protocol_digest(st), bench_protocol_sha256=protocol_digest(t)))
        for t in t8_tasks():
            op = O / "runs" / t["id"] / ("cost_%s.json" % t["study"])
            if not op.is_file():
                items.append(_item("T8 output " + t["id"], None))
                continue
            chk = check_t8_output(_read_json(op))
            items.append(_item("T8 output " + t["id"], chk["status"] == "pass", file_sha256=_sha(op), check=chk))
    if pf5_results is not None:
        if pf5_stage_csv is None or not Path(pf5_stage_csv).is_file():
            items.append(_item("PF5 table5_stage_seconds.csv", None))
        else:
            chk = check_stage_seconds(pf5_stage_seconds(pf5_results, pf5_roots, pf5_old), pf5_stage_csv)
            items.append(_item("PF5 table5_stage_seconds.csv", chk["identical"], check=chk))
    statuses = {i["status"] for i in items}
    status = "fail" if "fail" in statuses else ("pass" if statuses == {"pass"} else ("not_found" if statuses <= {"not_found"} else "partial"))
    return {"receipt": "R19", "class": TOLERANCE, "items": items, "status": status,
            "counts": {s: sum(1 for i in items if i["status"] == s) for s in ("pass", "fail", "not_found")}}


# ---------------------------------------------------------------------------------------------------------------- environment
def environment(device: Any = "cpu") -> dict[str, Any]:
    """The environment record of a NEW timing (rex/x5cost.py:51-85 without host, job, partition or paths): Python, numpy,
    torch / CUDA / GPU name when available, CPU model, CPU count and affinity, the BLAS thread variables, this module's
    digest."""
    rec: dict[str, Any] = {"python": platform.python_version(), "numpy": np.__version__, "module": __name__,
                           "module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "device": str(device)}
    try:
        import torch
        cuda = torch.cuda.is_available()
        rec.update(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if cuda else None,
                   cudnn=torch.backends.cudnn.version() if cuda else None)
    except Exception as exc:  # noqa: BLE001 - a CPU study may run without torch
        rec["torch"] = "unavailable: %s" % type(exc).__name__
    model = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    rec["cpu"] = {"model": model, "cpu_count": os.cpu_count(), "affinity": affinity,
                  "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}
    return rec


# ---------------------------------------------------------------------------------------------------------------- entry
def run(config: Mapping[str, Any]) -> dict[str, Any]:
    """Analysis entry; config["mode"]:
      protocol      (default) the frozen definition, the T8 protocol and task files, their protocol digests
      plan          cost_plan(parents | the October list of pool_parents, stamp, done, missing, pool_budget_s, pool_chunk, pf5,
                    frozen)
      check         receipt R19: check_protocol(rex_results, plan, oct_root, pf5_results, pf5_old, pf5_roots, pf5_stage_csv)
      read          read_cost_record of every path in "paths" (public environment records)
      stages        pf5_stage_seconds(pf5_results, pf5_roots, pf5_old) [+ check against pf5_stage_csv] and the accounting rows
                    of "cost_files" (read_accounting_rows)
      t8_classical  a NEW T8 classical timing (CPU): "root" (V2 store), "dataset" (v2:<pde>_<ell>_ref128), "n7" (n7.json: the
                    setting and the N7 means) or "settings", "views", "interp" (also time linear interpolation)
    Every report carries LABEL; timings are environment records (T5)."""
    mode = str(config.get("mode", "protocol"))
    base = {"analysis": "cost", "component": COMPONENT, "contract": CONTRACT, "tolerance": TOLERANCE, "label": LABEL, "sources": dict(SOURCES),
            "rules": RULES, "mode": mode}
    if mode == "protocol":
        fd = frozen_cost_def()
        tasks = t8_tasks()
        return dict(base, frozen_cost=fd, frozen_cost_protocol_sha256=protocol_digest(fd, "frozen_cost"), stored_frozen_cost_sha256=FROZEN_COST_FILE_SHA256,
                    t8=t8_protocol(), t8_tasks=tasks, t8_task_protocol_sha256={t["id"]: protocol_digest(t) for t in tasks})
    if mode == "plan":
        if config.get("parents") is not None:
            parents = [[p[0], p[1] if len(p) > 2 else None, p[-1]] if len(p) != 3 else list(p) for p in config["parents"]]
            missing = list(config.get("missing") or [])
        else:
            parents, missing = pool_parents(None, config.get("x5_models") or ())
        plan = cost_plan(parents, stamp=str(config.get("stamp", "<stamp>")), done=config.get("done") or (), missing=missing,
                         pool_budget_s=float(config.get("pool_budget_s", POOL_BUDGET_S)), pool_chunk=int(config.get("pool_chunk", POOL_CHUNK)),
                         pf5=bool(config.get("pf5", True)), frozen=config.get("frozen"))
        return dict(base, plan=plan)
    if mode == "check":
        rep = check_protocol(rex_results=config.get("rex_results"), plan=str(config.get("plan", STORED_PLAN)), oct_root=config.get("oct_root"),
                             pf5_results=config.get("pf5_results"), pf5_old=config.get("pf5_old"), pf5_roots=config.get("pf5_roots") or (),
                             pf5_stage_csv=config.get("pf5_stage_csv"))
        return dict(base, check=rep, status=rep["status"])
    if mode == "read":
        return dict(base, records=[read_cost_record(p) for p in config.get("paths") or []])
    if mode == "stages":
        rows = pf5_stage_seconds(config["pf5_results"], config.get("pf5_roots") or (), config.get("pf5_old"))
        out = dict(base, rows=rows, csv_sha256=hashlib.sha256(stage_seconds_csv(rows).encode("utf-8")).hexdigest())
        if config.get("pf5_stage_csv"):
            out["check"] = check_stage_seconds(rows, config["pf5_stage_csv"])
            out["status"] = out["check"]["status"]
        if config.get("cost_files"):
            out["accounting"] = read_accounting_rows(config["cost_files"])
        return out
    if mode == "t8_classical":
        from .. import classical as CL
        from ..data import dataset
        key = str(config["dataset"])
        root = config["root"]
        n7 = _read_json(config["n7"]) if config.get("n7") else None
        st = dict(config.get("settings") or {})
        if n7 is not None and not st:
            s = n7["settings"]
            st = {"cov_reg": s["cov_n1_reg"], "gappy_rank": s["gappy_rank"], "gappy_reg": s["gappy_reg"]}
        conf = dataset(key, root=root, part="confirm", repo_root=config.get("repo_root"))
        views = tuple(config.get("views") or T8_CLS_VIEWS)
        rec = t8_classical(lambda: CL.records(dataset(key, root=root, part="train", repo_root=config.get("repo_root")), "U256"),
                           lambda v: CL.records(conf, v), st, n7_views=(n7 or {}).get("views"), views=views,
                           threads=config.get("threads", T8_THREADS), task_id=config.get("task_id"), dataset_id=key)
        if config.get("interp"):
            rec["interp"] = interp_cost(lambda v: CL.records(conf, v), views=views)
        return dict(base, environment=environment("cpu"), record=rec, accuracy=t8_accuracy_check(rec))
    raise KeyError(f"unknown cost mode {mode!r}; modes: protocol, plan, check, read, stages, t8_classical")


__all__ = ["CLASSICAL_SETTINGS", "CLASSICAL_THREADS", "CLASSICAL_VIEWS", "COHORT_X5", "COMPONENT", "CONTRACT", "COST_FORECASTERS", "COST_VIEWS",
           "FROZEN_COST_FILE_SHA256", "FROZEN_KEYS", "IDENTIFYING_COLUMNS", "LABEL", "LANE", "OCTOBER", "OVERLAP_FAMILIES", "PF5_FAMILIES", "PF5_SEED",
           "POOL_BATCH1_RECORDS", "POOL_BATCHES", "POOL_BUDGET_S", "POOL_CHUNK", "POOL_LOADER_WORKERS", "POOL_REPEATS", "POOL_SPLIT", "POOL_STAGES",
           "RINO_BATCH1_RECORDS", "RINO_DATASETS", "RINO_SLICES", "RULES", "SDIFTCostStages", "SDIFT_BATCHES", "SDIFT_DRAWS", "SDIFT_HEUN_STEPS",
           "SDIFT_PARENTS", "SDIFT_SEED", "SDIFT_VIEW", "SETTINGS", "SOURCES", "STORED", "STORED_PLAN", "T8_CLS_VIEWS", "T8_GPU_BATCH", "T8_GPU_VIEWS",
           "T8_LOADER_WORKERS", "T8_N_TRAIN", "T8_PHASES", "T8_POD_MODES", "T8_SLICES", "T8_THREADS", "TIMED_REPEATS", "TOLERANCE", "check_protocol",
           "check_stage_seconds", "check_stagef_output", "check_t8_output", "check_task_output", "cost_estimate", "cost_plan", "environment",
           "freeze_cost", "frozen_cost_def", "interp_cost", "pf5_cost", "pf5_cost_family", "pf5_stage_seconds", "pool_model_cost", "pool_parents",
           "prebuilt", "protocol_digest", "protocol_kind", "protocol_view", "public_environment", "read_accounting_rows", "read_cost_record",
           "record_kind", "record_protocol", "rino_cost", "rino_inputs", "run", "sdift_cost", "stage_seconds_csv", "sync", "t8_accuracy_check",
           "t8_classical", "t8_gpu_model_cost", "t8_protocol", "t8_tasks", "time_inference", "time_input", "time_whole", "timed", "training_cost"]
