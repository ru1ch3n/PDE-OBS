"""pdeobs.bench phase 3c: cost timing (component A06; bench.analyses.cost), tolerance class T5 (protocol identity).

Synthetic tests (CPU; numpy / scipy, torch where a timer needs torch.no_grad): the frozen definition and its protocol view,
the pool parent list and the plan against the stored plan's values (parent order, chunks, minutes, estimate), protocol
identity of plans (same plan -> same protocol digest, whatever the stamp, roots, output paths and commands' environment;
a changed batch, cap, repeat or budget -> another digest), the T8 task files, the timers' warm-up / repeat / cap rules,
the SDIFT plugin hook and its label, the T8 classical study's deterministic mean errors, the PF5 stage-seconds reader and
the bytes of its CSV, the accounting reader's privacy rule, the public view of a stored record, and the R19 check on a
synthetic stored tree (incl. negative controls). No timing number is ever asserted.

Data-gated tests (receipt R19; skip without their variables): PDEOBS_BENCH_REX_RESULTS (the expansion results root, read
only: stageF/frozen, stageF/cost_plan/20261110T085936Z, stageF/cost/out), PDEOBS_BENCH_OCT_ROOT (the October root: the T8
task files and outputs), PDEOBS_PF5_RESULTS + PDEOBS_PF5_AGG_RUNS (':'-separated campaign run roots of the PF5 aggregate)
+ PDEOBS_REV_PDEFIND (the REV-PDEFIND results directory) for the stage-seconds table. Skips are not passes."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from pdeobs.bench.analyses import cost as K
from pdeobs.bench.rules import sha256_file

# the pool parents of the stored plan (results/stageF/cost_plan/20261110T085936Z/cost_plan.json, pool_parents_todo, in order)
STORED_TODO = ["V4C__poisson__ell009__fno__U256__s1101", "V4C__poisson__ell0025__fno__U256__s1101", "V4C__darcy__ell009__fno__U256__s1101",
               "V4C__darcy__ell0025__fno__U256__s1101", "RPB__poisson__rpb__fno__U256__s1101", "P4__poisson__ell009__voronoi_cnn__U256__s1101",
               "P4__poisson__ell0025__voronoi_cnn__U256__s1101", "P4__darcy__ell009__voronoi_cnn__U256__s1101",
               "P4__darcy__ell0025__voronoi_cnn__U256__s1101", "RPBn__poisson__rpb__voronoi_cnn__U256__s1101",
               "V4C__poisson__ell009__cno_classic__U256__s1101", "V4C__darcy__ell0025__cno_classic__U256__s1101",
               "V4C__poisson__ell009__senseiver__U256__s1101", "V4C__darcy__ell0025__senseiver__U256__s1101"]
X5F = ["X5F__RPB__poisson__rpb__fno__U256__s1101__nearest", "X5F__V4C__darcy__ell0025__fno__U256__s1101__nearest",
       "X5F__V4C__darcy__ell009__fno__U256__s1101__nearest", "X5F__V4C__poisson__ell0025__fno__U256__s1101__nearest",
       "X5F__V4C__poisson__ell009__fno__U256__s1101__nearest"]
STAMP = "20261110T085936Z"


def _w(p: Path, obj) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------------------------------------------- definitions
def test_frozen_definition_protocol_view_and_digest():
    fd = K.frozen_cost_def()
    assert tuple(fd) == K.FROZEN_KEYS and fd["cohort"] == K.COHORT_X5
    assert fd["batches"]["pool_models"] == list(K.POOL_BATCHES) and fd["batches"]["pool_batch1_records"] == K.POOL_BATCH1_RECORDS
    assert fd["batches"]["rino"] == [1, 128, 1800] and fd["batches"]["sdift_parents_per_batch"] == list(K.SDIFT_BATCHES)
    stored_like = dict(fd, code={"module": "__main__", "module_sha256": K.SOURCES["rex/stageF.py"], "host": "h", "job": "1", "partition": "p",
                                 "utc": "2026-11-10T08:59:21Z"})
    assert K.protocol_kind(stored_like) == "frozen_cost"
    assert K.protocol_view(stored_like) == fd and K.protocol_digest(stored_like) == K.protocol_digest(fd)   # the code receipt is environment
    changed = json.loads(json.dumps(fd))
    changed["batches"]["pool_models"] = [1, 64, 128]
    assert K.protocol_digest(changed) != K.protocol_digest(fd)
    with pytest.raises(ValueError):
        K.protocol_kind({"study": "other"})


def test_t8_tasks_equal_the_task_files_and_roots_are_not_protocol():
    tasks = K.t8_tasks()
    assert [t["id"] for t in tasks] == ["T8cls__poisson__ell009", "T8cls__poisson__ell0025", "T8cls__darcy__ell009", "T8cls__darcy__ell0025", "T8gpu__static"]
    assert tasks[0] == {"id": "T8cls__poisson__ell009", "kind": "cpu8k6", "module": "rev8k.costbench", "v2_stage": "NEXT_t8", "study": "cls",
                        "pde": "poisson", "dataset_id": "v2_poisson_ell009_ref128", "data": "v2", "n_train": 9000, "threads": 8, "cpu_only_job": True,
                        "priority": 57, "est_hours": 0.4, "package": "NEXT", "min_release_seq": 29, "max_attempts": 2}   # = queue/tasks/T8cls__poisson__ell009.json
    gpu = tasks[-1]
    assert [p[0] for p in gpu["parents"]] == [
        "V4C__poisson__ell009__fno__U256__s1101", "P4__poisson__ell009__voronoi_cnn__U256__s1101", "V4C__poisson__ell009__cno_classic__U256__s1101",
        "V4C__poisson__ell009__senseiver__U256__s1101", "V4C__poisson__ell0025__fno__U256__s1101", "P4__poisson__ell0025__voronoi_cnn__U256__s1101",
        "V4C__darcy__ell009__fno__U256__s1101", "P4__darcy__ell009__voronoi_cnn__U256__s1101", "V4C__darcy__ell0025__fno__U256__s1101",
        "P4__darcy__ell0025__voronoi_cnn__U256__s1101", "V4C__darcy__ell0025__cno_classic__U256__s1101", "V4C__darcy__ell0025__senseiver__U256__s1101"]
    relocated = dict(gpu, parents=[[p[0], "/import/copy" if "darcy" in p[0] and "voronoi" in p[0] else None] for p in gpu["parents"]], priority=1)
    assert K.protocol_digest(relocated) == K.protocol_digest(gpu)
    assert K.protocol_digest(dict(tasks[0], threads=4)) != K.protocol_digest(tasks[0])
    pr = K.t8_protocol()
    assert pr["gpu"]["views"] == ["U256", "U1024"] and [p["phase"] for p in pr["gpu"]["phases"]] == ["cold", "warm", "batch1"]
    assert pr["cls"]["views"] == ["U256", "C256", "U1024"]


# ---------------------------------------------------------------------------------------------------------------- plan
def test_pool_parent_list_reproduces_the_stored_plan():
    gone = set(K.COST_FORECASTERS) | set(X5F)
    found, missing = K.pool_parents(lambda rid: None if rid in gone else "<root>", X5F)
    assert [f[0] for f in found] == STORED_TODO and all(f[2] == ["U256", "U1024"] for f in found)
    assert missing == list(K.COST_FORECASTERS) + X5F                               # = the stored pool_parents_missing
    everything, none = K.pool_parents()
    assert len(everything) == 16 and none == [] and everything[0] == [K.COST_FORECASTERS[0], None, ["U256"]]


def test_cost_plan_by_hand_equals_the_stored_values():
    parents = [[r, "/root/a", ["U256", "U1024"]] for r in STORED_TODO]
    plan = K.cost_plan(parents, stamp=STAMP, frozen={"path": "/x/frozen_cost.json", "sha256": K.FROZEN_COST_FILE_SHA256})
    assert plan["tasks"] == ["x5cost_pool__%s__c0" % STAMP, "x5cost_pool__%s__c1" % STAMP, "x5cost_classical__%s" % STAMP]
    c0, c1 = plan["task_files"]["x5cost_pool__%s__c0" % STAMP], plan["task_files"]["x5cost_pool__%s__c1" % STAMP]
    assert len(c0["parents"]) == 10 and len(c1["parents"]) == 4 and c1["parents"][0][0] == "V4C__poisson__ell009__cno_classic__U256__s1101"
    assert (c0["batches"], c0["batch1_records"], c0["repeats"], c0["loader_workers"], c0["budget_s"], c0["split"], c0["cohort"]) == \
        ([1, 32, 128], 256, 3, 2, 2700.0, "test", "x5-20261110")
    assert c0["frozen_cost"]["sha256"] == K.FROZEN_COST_FILE_SHA256
    cls = plan["task_files"]["x5cost_classical__%s" % STAMP]
    assert cls["datasets"] == ["v2_poisson_ell009_ref128", "v2_poisson_ell0025_ref128", "v2_darcy_ell009_ref128", "v2_darcy_ell0025_ref128"]
    assert cls["views"] == ["U256", "C256", "U1024"] and cls["threads"] == 8
    gpu, cpu = plan["worklists"]["gpu"], plan["worklists"]["cpu"]
    assert [e["minutes"] for e in gpu] == [15, 30, 30, 60, 60] and [e["minutes"] for e in cpu] == [45, 40, 60]
    assert all(e["slots"] == 1 and e["threads"] == 8 for e in gpu + cpu) and all(e.get("cpu_only") for e in cpu)
    assert plan["estimate_s"] == {"rino_gpu_s": 300, "sdift_gpu_s": 1200, "pf5_gpu_s": 900, "pool_gpu_s_per_parent": 200, "pool_gpu_s": 3040,
                                  "classical_cpu_s": 1800, "rino_cpu_s": 1500, "pf5_cpu_s": 2400, "gpu_total_s": 5440}   # = the stored cost_plan.json
    assert plan["lane"] == K.LANE
    no = K.cost_plan(parents, pf5=False)
    assert [e["tid"].rsplit("__", 1)[-1] for e in no["worklists"]["gpu"]][:2] == ["rino", "sdift"] and len(no["worklists"]["gpu"]) == 4
    assert no["estimate_s"]["pf5_gpu_s"] == 0 and len(no["worklists"]["cpu"]) == 2
    done = K.cost_plan(parents, done=STORED_TODO[:10])
    assert done["pool_parents_done_before"] == sorted(STORED_TODO[:10]) and len(done["tasks"]) == 2


def test_same_plan_same_protocol_digest():
    ref = {"sha256": "ab" * 32}
    p1 = K.cost_plan([[r, "/a", ["U256", "U1024"]] for r in STORED_TODO], stamp=STAMP, out="/out/a", frozen=dict(ref, path="/a/f.json"))
    p2 = K.cost_plan([[r, "/elsewhere", ["U256", "U1024"]] for r in STORED_TODO], stamp="20991231T000000Z", out="/b", frozen=dict(ref, path="/b/f.json"))
    d1, d2 = p1["protocol_sha256"], p2["protocol_sha256"]
    assert d1["plan"] == d2["plan"] and d1["worklist_gpu"] == d2["worklist_gpu"] and d1["worklist_cpu"] == d2["worklist_cpu"]
    assert list(d1["tasks"].values()) == list(d2["tasks"].values()) and d1["frozen_definition"] == K.protocol_digest(K.frozen_cost_def())
    p3 = K.cost_plan([[r, "/a", ["U256", "U1024"]] for r in STORED_TODO], stamp=STAMP, frozen=dict(ref, path="/a/f.json"), pool_budget_s=3600.0)
    assert p3["protocol_sha256"]["worklist_gpu"] != d1["worklist_gpu"] and list(p3["protocol_sha256"]["tasks"].values())[0] != list(d1["tasks"].values())[0]
    p4 = K.cost_plan([[r, "/a", ["U256", "U1024"]] for r in STORED_TODO], stamp=STAMP, frozen={"path": "/a/f.json", "sha256": "cd" * 32})
    assert p4["protocol_sha256"]["plan"] != d1["plan"]                             # another frozen definition file
    p5 = K.cost_plan([[r, "/a", ["U256", "U1024"]] for r in STORED_TODO], stamp=STAMP, frozen=dict(ref, path="/a/f.json"), pool_chunk=5)
    assert p5["protocol_sha256"]["plan"] != d1["plan"] and len(p5["tasks"]) == 4    # three pool tasks of at most 5 parents
    t = json.loads(json.dumps(p1["task_files"]["x5cost_pool__%s__c0" % STAMP]))
    for key, val in (("repeats", 5), ("batch1_records", 128), ("batches", [1, 32]), ("loader_workers", 0)):
        assert K.protocol_digest(dict(t, **{key: val})) != K.protocol_digest(t), key
    assert K.protocol_digest(dict(t, out="/new/out", parents=[[p[0], "/new/root", p[2]] for p in t["parents"]])) == K.protocol_digest(t)


def test_commands_ids_and_file_names_are_normalised():
    cmd = ("PYTHONDONTWRITEBYTECODE=1 SUPP_ROOT=/l/a PYTHONPATH=/l/b:/l/c /opt/py/bin/python3 -m rex.x5cost "
           "/l/cost_plan/%s/x5cost_pool__%s__c0.json; rc=$?; rm -rf /tmp/rex-x5cost-$SLURM_JOB_ID; exit $rc" % (STAMP, STAMP))
    assert K._norm_cmd(cmd) == "-m rex.x5cost <plan>/x5cost_pool__<stamp>__c0.json" == K._norm_cmd(K.X5COST_CMD % ("x5cost_pool__%s__c0" % STAMP))
    assert K._norm_cmd("@CUDA -m rex.stageF cost-gpu --part pf5 --pf5-code /l/pf5/code") == "@CUDA -m rex.stageF cost-gpu --part pf5 --pf5-code <path>"
    assert K._nostamp("stageFgpu__cost__%s__rino" % STAMP) == "stageFgpu__cost__<stamp>__rino"
    assert K._public_name("x5cost_pool__%s__c1.failed-424242.json" % STAMP) == "x5cost_pool__%s__c1.failed-<job>.json" % STAMP


# ---------------------------------------------------------------------------------------------------------------- timers
def test_timed_and_loader_timers_follow_the_campaign_rules():
    calls = []
    med, all_s, out = K.timed(lambda: calls.append(1) or len(calls), "cpu", 3)
    assert len(calls) == 4 and out == 4 and len(all_s) == 3 and med >= 0.0          # one warm-up, then the repeats
    loader = [{"metadata": [0] * 4} for _ in range(5)]
    r = K.time_input(iter(loader), 6)
    assert r["records"] == 8 and set(r) == {"seconds", "records", "ms_per_record"}  # whole batches until the cap is reached
    assert K.time_input(iter(loader))["records"] == 20
    bl, n = K.prebuilt(iter(loader), lambda b: (None, None, None, None, b["metadata"]), 0)
    assert n == 20 and len(bl) == 5
    assert K.training_cost({"gpu_seconds_attributed": 6479.6, "devices": ["G"], "completed_epochs": 250})["train_gpu_seconds"] == 6479.6


def test_pool_model_cost_structure_on_cpu():
    pytest.importorskip("torch")
    seen = {"views": [], "reset": 0}

    def loader(b, wk):
        return iter([{"metadata": list(range(min(b, 300 - s)))} for s in range(0, 300, b)])

    def reset():
        seen["reset"] += 1
    rec = K.pool_model_cost(loader, lambda b: ("x", "m", "t", "g", b["metadata"]), lambda p: np.zeros(len(p[4])), views=("U256", "U1024"),
                            set_view=seen["views"].append, reset_fill_cache=reset, device="cpu")
    assert seen["views"] == ["U256", "U1024"] and seen["reset"] == 6
    for v in ("U256", "U1024"):
        assert sorted(rec[v]) == ["batch1", "batch128", "batch32"]                  # no peak memory on CPU
        for bk, b in (("batch1", 1), ("batch32", 32), ("batch128", 128)):
            r = rec[v][bk]
            assert sorted(r) == sorted(K.POOL_STAGES)
            assert len(r["inference"]["seconds_all"]) == 3 and len(r["whole_warm"]["seconds_all"]) == (1 if b == 1 else 3)
            assert r["whole_warm"]["finite"] is True
            assert r["input_cold"]["records"] == r["inference"]["records"] == r["whole_warm"]["records"] == (256 if b == 1 else 300)


def test_t8_gpu_phases_on_cpu():
    calls, resets = [], []

    def predict_arrays(batch, workers):
        calls.append((batch, workers))
        return list(range(600)), np.zeros((600, 4)), None
    rec = K.t8_gpu_model_cost(predict_arrays, set_view=lambda v: None, reset_fill_cache=lambda: resets.append(1), device="cpu")
    assert calls == [(32, 2), (32, 2), (1, 0)] * 2 and len(resets) == 2
    assert set(rec) == {"U256", "U1024"} and sorted(rec["U256"]) == ["batch1", "cold", "warm"]
    assert rec["U256"]["cold"]["records"] == 600 and rec["U256"]["cold"]["finite"] is True


class _Stages:
    name = "toy_sdift_stages"

    def __init__(self):
        self.n = {"observation": 0, "draw_noise": 0, "sample": 0, "decode": 0}

    def observation(self, rows, parents, view):
        self.n["observation"] += 1
        return np.eye(2), np.ones(len(rows))

    def draw_noise(self, seed, parents, draw):
        self.n["draw_noise"] += 1
        return np.random.default_rng([seed, draw]).standard_normal(len(parents))

    def sample(self, operator, observed, noise):
        self.n["sample"] += 1
        return observed + 0.0 * noise

    def decode(self, sample):
        self.n["decode"] += 1
        return sample


def test_sdift_cost_times_a_plugin_and_labels_it():
    from pdeobs.bench.sdift import PLUGIN_LABEL
    p = _Stages()
    assert isinstance(p, K.SDIFTCostStages)
    rec = K.sdift_cost(p, list(range(64)), ["par%d" % k for k in range(64)], device="cpu")
    assert p.n == {"observation": 2, "draw_noise": 16, "sample": 16, "decode": 16}
    assert rec["label"] == PLUGIN_LABEL and rec["plugin"] == "toy_sdift_stages" and rec["draws"] == 8 and rec["view"] == "U256"
    assert set(rec["batches"]) == {"parents16", "parents64"} and len(rec["batches"]["parents16"]["sampling_s_all_draws"]) == 8
    assert rec["batches"]["parents64"]["note"] == "medians over the 8 draws (the first includes warm-up); per record-view: 8 draws"   # the stored text
    with pytest.raises(TypeError, match="decode"):
        K.sdift_cost(object(), [0], ["a"], device="cpu")


# ---------------------------------------------------------------------------------------------------------------- T8 classical
def _records(n, side, k, seed):
    from pdeobs.bench.classical import ClassicalRecords
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, side)
    fields = np.stack([np.sin(2 * np.pi * (a * x[:, None] + b * x[None, :])) for a, b in rng.random((n, 2))]).astype(np.float32)
    masks = np.zeros((n, side, side), dtype=bool)
    for i in range(n):
        masks[i].flat[rng.choice(side * side, k, replace=False)] = True
    return ClassicalRecords.from_arrays(fields, masks, ["r%03d" % i for i in range(n)])


def test_t8_classical_mean_errors_are_the_reference_arithmetic():
    from pdeobs.bench.classical import cov_multi, pod_eig, rel
    from pdeobs.revision.classical import gappy_coeffs
    train = _records(40, 8, 16, 1)
    conf = {v: _records(6, 8, 32 if v == "U1024" else 16, 2 + j) for j, v in enumerate(K.T8_CLS_VIEWS)}
    st = {"cov_reg": 1e-6, "gappy_rank": 8, "gappy_reg": 1e-2}
    mu, U, s = pod_eig(train.X, K.T8_POD_MODES)                                     # the N7 means, recomputed independently
    lam = (s ** 2 / (train.X.shape[0] - 1))[:U.shape[1]]
    n7 = {}
    for v, R in conf.items():
        ec = [rel(mu + U @ cov_multi(U[R.M[j]], lam, R.Z[j] - mu[R.M[j]], [st["cov_reg"]])[0], R.X[j].astype(np.float64)) for j in range(len(R))]
        eg = [rel(mu + U[:, :8] @ gappy_coeffs(U[:, :8], mu, R.Z[j], R.M[j], st["gappy_reg"]), R.X[j].astype(np.float64)) for j in range(len(R))]
        n7[v] = {"cov_n1": {"mean": float(np.mean(ec))}, "gappy_pod_ridge": {"mean": float(np.mean(eg))}}
    rec = K.t8_classical(lambda: train, conf.__getitem__, st, n7_views=n7, task_id="T8cls__toy", dataset_id="toy")
    assert rec["train_records"] == 40 and rec["state_dim"] == 64 and sorted(rec["views"]) == sorted(K.T8_CLS_VIEWS)
    assert rec["settings"] == st and rec["threads"] == K.T8_THREADS
    for v in K.T8_CLS_VIEWS:
        r = rec["views"][v]
        assert r["records"] == 6 and r["distinct_masks"] == 6 and r["observations_per_record"] == (32 if v == "U1024" else 16)
        assert r["cov"]["mean_error"] == r["cov"]["n7_mean_error"] and r["gappy"]["mean_error"] == r["gappy"]["n7_mean_error"]
    assert K.t8_accuracy_check(rec)["status"] == "pass"
    rec["views"]["U256"]["cov"]["n7_mean_error"] *= 1 + 1e-12
    assert K.t8_accuracy_check(rec)["status"] == "fail"
    chk = K.check_t8_output(dict(rec, train_records=9000))
    assert chk["kind"] == "t8_cls" and chk["status"] == "fail" and chk["accuracy"]["status"] == "fail"
    pytest.importorskip("scipy")
    it = K.interp_cost(conf.__getitem__, views=("U256",))
    assert set(it["U256"]) == {"records", "per_record_ms_median", "per_record_ms_p90", "total_s", "mean_error", "fallback_fraction_mean"}
    assert it["U256"]["records"] == 6 and 0.0 <= it["U256"]["fallback_fraction_mean"] <= 1.0 and np.isfinite(it["U256"]["mean_error"])


# ---------------------------------------------------------------------------------------------------------------- PF5 readers
def test_pf5_stage_seconds_reader_and_csv_bytes(tmp_path):
    R, old, runs = tmp_path / "pf5", tmp_path / "rev_pdefind_v1", tmp_path / "runs"
    _w(old / "heat" / "discovery.json", {"dev": {"A": {"seconds": 10.1, "records": 1500, "dev_rollout_seconds": 2.5}}, "chosen": "A",
                                         "final": {"seconds": 20.7, "records": 1800}})
    _w(R / "reaction_diffusion" / "evaluate_summary.json", {"encoder_seconds|R50|s1101": 4.0, "encoder_seconds|H|s1101": 6.0,
                                                            "R50|encoder_refine|discovered_policy|s1101": {"seconds_rollout": 8.0, "n": 200},
                                                            "seconds_total": 99.5})
    _w(R / "kuramoto_sivashinsky" / "neural_fno" / "final_summary.json", {"train_seconds|1101": 33.0, "other": 1})
    _w(runs / "PF5__heat__fno__R50__s1101" / "progress.json", {"epoch_seconds": 3.5, "epoch": 10})
    _w(runs / "PF5__heat__fno__R50__s1101" / "completion.json", {"epochs": 500, "slices": 2})
    rows = K.pf5_stage_seconds(R, [runs], old)
    assert len(rows) == 8
    assert rows[0] == {"family": "heat", "stage": "discovery: recipe search on development records", "item": "A", "seconds": 10.1, "records": 1500,
                       "source": "rev_pdefind_v1 (reused)"}
    assert rows[2]["stage"] == "discovery: final fit on all training records" and rows[2]["records"] == 1800
    assert rows[3]["family"] == "reaction_diffusion" and rows[3]["seconds"] == 0.025 and rows[4]["seconds"] == 0.04 and rows[5]["seconds"] == 99.5
    assert rows[6] == {"family": "kuramoto_sivashinsky", "stage": "KS native 1D fno: formal training (seed)", "item": "1101", "seconds": 33.0,
                       "records": None, "source": "pf5-20261109"}
    assert rows[7] == {"family": "heat", "stage": "campaign training: last-epoch seconds (trainings sharing one GPU)", "item": "PF5__heat__fno__R50__s1101",
                       "seconds": 3.5, "records": None, "source": "progress.json", "epochs": 500, "slices": 2}
    text = K.stage_seconds_csv(rows)
    lines = text.split("\r\n")
    assert lines[0] == "family,stage,item,seconds,records,source,epochs,slices" and text.endswith("\r\n")
    assert lines[1] == "heat,discovery: recipe search on development records,A,10.1,1500,rev_pdefind_v1 (reused),,"
    assert lines[4].startswith('reaction_diffusion,"inference: encoder + closed-form refinement, per record')
    stored = tmp_path / "table5_stage_seconds.csv"
    stored.write_bytes(text.encode("utf-8"))
    assert K.check_stage_seconds(rows, stored)["status"] == "pass"
    stored.write_bytes(text.replace("10.1", "10.2").encode("utf-8"))
    chk = K.check_stage_seconds(rows, stored)
    assert chk["status"] == "fail" and chk["first_differences"][0]["line"] == 2


def test_accounting_rows_drop_identifying_columns(tmp_path):
    f = _w(tmp_path / "acct.json", {"rows": [{"JobID": "123", "Account": "acct_x", "User": "someone", "NodeList": "node-1", "JobName": "jn",
                                              "Elapsed": "00:10:00", "AllocTRES": "gres/gpu=1", "family": "heat", "stage": "encoder"}]})
    out = K.read_accounting_rows([f, tmp_path / "missing" / "nofile.json"])
    assert out["files"] == 2 and out["rows"] == [{"Elapsed": "00:10:00", "AllocTRES": "gres/gpu=1", "family": "heat", "stage": "encoder"}]
    assert out["dropped_columns"] == {"JobID": 1, "Account": 1, "User": 1, "NodeList": 1, "JobName": 1}
    assert len(out["missing"]) == 1 and "nofile.json" in out["missing"][0] and str(tmp_path) not in out["missing"][0]


# ---------------------------------------------------------------------------------------------------------------- stored records
def _pool_record(task):
    def stages(b):
        n = 256 if b == 1 else 1800
        return {"input_cold": {"seconds": 0.1, "records": n, "ms_per_record": 0.1}, "input_warm": {"seconds": 0.1, "records": n, "ms_per_record": 0.1},
                "inference": {"seconds_median": 0.1, "seconds_all": [0.1] * 3, "records": n, "ms_per_record": 0.1},
                "whole_warm": {"seconds_median": 0.1, "seconds_all": [0.1] * (1 if b == 1 else 3), "records": n, "ms_per_record": 0.1, "finite": True}}
    models = {p[0]: {"root": "/lustre/x/root", "method": "fno", "split": "test",
                     "views": {v: dict({"batch%d" % b: stages(b) for b in (1, 32, 128)}, peak_gpu_mb=10.0) for v in p[2]}} for p in task["parents"]}
    return {"task": task["id"], "study": "pool", "cohort": "x5-20261110",
            "env": {"python": "3.13.5", "job": "jobid-777", "partition": "queue-x", "supp_root": "/lustre/x/sr", "host": "node-7",
                    "module_sha256": K.SOURCES["rex/x5cost.py"], "gpu": "GPU NAME"},
            "cpu": {"model": "CPU", "cpu_count": 64, "affinity": 16, "host": "node-7", "threads_env": {}},
            "nvidia_smi_before": {"gpus": ["0, GPU NAME, GPU-aaaa-bbbb, 600.1, 0 %, 3 MiB, 97887 MiB"], "apps": []},
            "task_file_sha256": "cd" * 32, "result": {"models": models, "batches": [1, 32, 128], "loader_workers": 2, "batch1_records": 256, "repeats": 3}}


def test_stored_pool_record_public_view_and_protocol_check(tmp_path):
    plan = K.cost_plan([[r, "/root", ["U256", "U1024"]] for r in STORED_TODO[:3]], stamp=STAMP)
    task = plan["task_files"]["x5cost_pool__%s__c0" % STAMP]
    rec = _pool_record(task)
    chk = K.check_task_output(rec, task, task_file_sha256="cd" * 32)
    assert chk["status"] == "pass" and chk["errors"] == [] and chk["kind"] == "x5cost_pool"
    assert K.check_task_output(rec, task, task_file_sha256="ef" * 32)["status"] == "fail"
    bad = json.loads(json.dumps(rec))
    bad["result"]["repeats"] = 5
    assert K.check_task_output(bad, task)["status"] == "fail"
    first = STORED_TODO[0]
    bad = json.loads(json.dumps(rec))
    bad["result"]["models"][first]["views"]["U256"]["batch32"]["inference"]["seconds_all"] = [0.1]
    assert K.check_task_output(bad, task)["status"] == "fail"
    bad = json.loads(json.dumps(rec))
    bad["env"]["module_sha256"] = "00" * 32
    assert K.check_task_output(bad, task)["status"] == "fail"
    bad = json.loads(json.dumps(rec))
    bad["result"]["models"][first] = {"error": "FileNotFoundError('checkout not found under /lustre/a/b')"}
    chk = K.check_task_output(bad, task)
    assert chk["status"] == "pass" and chk["errors"] == [first]                      # a failed model is listed, never a pass of that model
    p = tmp_path / ("x5cost_pool__%s__c0.failed-424242.json" % STAMP)
    p.write_text(json.dumps(bad), encoding="utf-8")
    pub = K.read_cost_record(p)
    text = json.dumps(pub)
    assert pub["file"] == "x5cost_pool__%s__c0.failed-<job>.json" % STAMP and pub["kind"] == "x5cost_pool" and pub["label"] == K.LABEL
    for secret in ("node-7", "jobid-777", "queue-x", "/lustre", "GPU-aaaa-bbbb", "failed-424242"):
        assert secret not in text, secret
    assert pub["environment"]["nvidia_smi_before"] == {"gpus": [{"name": "GPU NAME", "driver": "600.1", "memory_total": "97887 MiB"}], "compute_processes": 0}
    assert pub["errors"] and pub["protocol"]["models"][first]["error"] is True


def test_stagef_part_protocol_check():
    def part(name, result):
        return {"kind": "stageF_cost", "part": name, "device": "cuda", "env": {"module_sha256": K.SOURCES["rex/x5cost.py"]},
                "code": {"module_sha256": K.SOURCES["rex/stageF.py"], "host": "h", "job": "1"}, "result": result}
    batches = {"batch%d" % b: {"records": 256 if b == 1 else 1800, "solve_ms_per_record": 0.1, "map_and_decode_ms_per_record": 0.1,
                               "solve_s_all": [0.1] * 3, "map_s_all": [0.1] * 3} for b in (1, 128, 1800)}
    rino = part("rino", {s: {"task": s + "__RINO__U256__s1101", "atoms": 64, "records": 1800,
                             "views": {v: dict({"cells_ms_per_record": 0.1}, **batches) for v in K.COST_VIEWS}} for s in K.RINO_SLICES})
    assert K.check_stagef_output(rino)["status"] == "pass"
    bad = json.loads(json.dumps(rino))
    bad["code"]["module_sha256"] = "00" * 32
    assert K.check_stagef_output(bad)["status"] == "fail"
    sd = part("sdift", {"ns_medium": {"view": "U256", "draws": 8, "heun_steps": 20, "batches": {"parents16": {"sampling_s_all_draws": [1.0] * 8},
                                                                                              "parents64": {"sampling_s_all_draws": [1.0] * 8}}},
                        "ns_rough": {"error": "x"}})
    chk = K.check_stagef_output(sd)
    assert chk["status"] == "pass" and chk["errors"] == ["ns_rough"]
    ms = {"encoder": 0.1, "refinement_cpu": 1.0, "decode_cpu": 0.1, "rollout": 1.0}
    pf = part("pf5", {"heat": {"records": 200, "view": "R50", "policy": "P1", "seed": 1101, "ms_per_record": ms},
                      "kuramoto_sivashinsky": {"records": 300, "view": "KU64", "policy": "P1", "seed": 1101, "ms_per_record": ms}})
    assert K.check_stagef_output(pf)["status"] == "pass"
    pf["result"]["kuramoto_sivashinsky"]["view"] = "R50"                              # KS is timed on KU64
    assert K.check_stagef_output(pf)["status"] == "fail"


def _stored_tree(tmp_path):
    """A stored COST tree in the campaign layout: the frozen file with its code receipt, the plan folder (cost_plan.json, task
    files, the two work lists with real-looking environments and paths, one declared re-run list) and one output."""
    R = tmp_path / "rex_results" / "stageF"
    fp = _w(R / "frozen" / "frozen_cost.json", dict(K.frozen_cost_def(), code={"rex": "rex/1", "module": "__main__", "module_sha256": K.SOURCES["rex/stageF.py"],
                                                                                "host": "h1", "job": "1", "partition": "p", "utc": "u", "argv": ["freeze"]}))
    ref = {"path": "/l/results/stageF/frozen/frozen_cost.json", "sha256": sha256_file(fp)}
    plan = K.cost_plan([[r, "/l/oct", ["U256", "U1024"]] for r in STORED_TODO], stamp=STAMP, missing=list(K.COST_FORECASTERS) + X5F, frozen=ref,
                       out="/l/results/stageF/cost/out")
    pd = R / "cost_plan" / STAMP
    cp = {k: plan[k] for k in ("kind", "frozen", "pool_parents_todo", "pool_parents_done_before", "pool_parents_missing", "tasks", "estimate_s", "lane")}
    cp.update(supp_root={"path": "/l/sr", "files": []}, worklists={"gpu": "/l/wg.json", "cpu": "/l/wc.json"}, code={"module_sha256": K.SOURCES["rex/stageF.py"]})
    _w(pd / "cost_plan.json", cp)
    for tid, t in plan["task_files"].items():
        _w(pd / f"{tid}.json", t)

    def real(cmd):
        return (cmd.replace("<campaign env>", "SUPP_ROOT=/l/sr PYTHONPATH=/l/code").replace("<campaign python>", "/l/py/bin/python3")
                .replace("<plan>", "/l/plan").replace("<path>", "/l/pf5/code"))
    _w(pd / "worklist_gpu.json", [dict(e, cmd=real(e["cmd"])) for e in plan["worklists"]["gpu"]])
    _w(pd / "worklist_cpu.json", [dict(e, cmd=real(e["cmd"])) for e in plan["worklists"]["cpu"]])
    _w(pd / "worklist_cpu_pf5b.json", [dict(e, tid=e["tid"] + "b", cmd=real(e["cmd"]) + " --pf5-results /l/mirror", note="declared change")
                                       for e in plan["worklists"]["cpu"] if e["tid"].endswith("__pf5")])
    task = plan["task_files"]["x5cost_pool__%s__c1" % STAMP]
    rec = dict(_pool_record(task), task_file_sha256=sha256_file(pd / ("%s.json" % task["id"])))
    _w(R / "cost" / "out" / ("%s.json" % task["id"]), rec)
    return tmp_path / "rex_results", pd


def test_r19_protocol_check_on_a_synthetic_stored_tree(tmp_path):
    rex, pd = _stored_tree(tmp_path)
    rep = K.check_protocol(rex_results=rex, plan=STAMP)
    st = {i["item"]: i["status"] for i in rep["items"]}
    assert rep["status"] == "pass", st
    assert st["frozen_cost.json"] == "pass" and st["cost_plan.json"] == "pass" and st["pool parent list (October part)"] == "pass"
    assert st["worklist_gpu.json"] == st["worklist_cpu.json"] == st["worklist_cpu_pf5b.json (declared re-run)"] == "pass"
    assert st["output x5cost_pool__%s__c1.json" % STAMP] == "pass" and sum(1 for k in st if k.startswith("task ")) == 3
    decl = next(i for i in rep["items"] if i["item"].startswith("worklist_cpu_pf5b"))
    assert decl["declared_changes"][0]["note"] == "declared change" and "<path>" in decl["declared_changes"][0]["cmd"]
    frozen = next(i for i in rep["items"] if i["item"] == "frozen_cost.json")
    assert frozen["protocol_identical"] and not frozen["file_identical"]               # another code receipt: another file, the same protocol
    tp = pd / ("x5cost_pool__%s__c0.json" % STAMP)
    t = json.loads(tp.read_text(encoding="utf-8"))
    t["batch1_records"] = 128                                                       # a changed protocol must fail
    tp.write_text(json.dumps(t), encoding="utf-8")
    assert K.check_protocol(rex_results=rex, plan=STAMP)["status"] == "fail"
    assert K.check_protocol(rex_results=tmp_path / "nothing")["status"] == "not_found"


def test_run_modes_protocol_plan_and_freeze(tmp_path):
    rep = K.run({})
    assert rep["mode"] == "protocol" and rep["frozen_cost"] == K.frozen_cost_def() and rep["stored_frozen_cost_sha256"] == K.FROZEN_COST_FILE_SHA256
    assert set(rep["t8_task_protocol_sha256"]) == {t["id"] for t in K.t8_tasks()} and rep["label"] == K.LABEL
    rep = K.run({"mode": "plan", "stamp": "S"})
    assert rep["plan"]["tasks"] == ["x5cost_pool__S__c0", "x5cost_pool__S__c1", "x5cost_classical__S"] and len(rep["plan"]["pool_parents_todo"]) == 16
    rep = K.run({"mode": "plan", "parents": [[r, ["U256", "U1024"]] for r in STORED_TODO]})
    assert len(rep["plan"]["tasks"]) == 3 and rep["plan"]["pool_parents_todo"][0] == [STORED_TODO[0], None, ["U256", "U1024"]]
    with pytest.raises(KeyError):
        K.run({"mode": "nope"})
    ref = K.freeze_cost(tmp_path / "frozen_cost.json")
    d = json.loads(Path(ref["path"]).read_text(encoding="utf-8"))
    assert K.protocol_view(d) == K.frozen_cost_def() and not {"host", "job", "partition"} & set(d["code"]) and ref["sha256"] == sha256_file(ref["path"])
    with pytest.raises(FileExistsError):
        K.freeze_cost(tmp_path / "frozen_cost.json")


# ---------------------------------------------------------------------------------------------------------------- data-gated (R19)
def _env_dir(var: str) -> Path:
    v = os.environ.get(var)
    if not v or not os.path.isdir(v):
        pytest.skip(f"{var} not set: data-gated test skipped")
    return Path(v)


def test_r19_stored_x5_cost_protocol_identity():
    rex = _env_dir("PDEOBS_BENCH_REX_RESULTS")
    rep = K.check_protocol(rex_results=rex, plan=K.STORED_PLAN)
    st = {i["item"]: i for i in rep["items"]}
    assert rep["status"] in ("pass", "partial"), json.dumps([i for i in rep["items"] if i["status"] == "fail"], default=str)[:4000]
    assert st["frozen_cost.json"]["status"] == "pass" and st["frozen_cost.json"]["file_identical"]
    assert st["cost_plan.json"]["status"] == "pass" and st["pool parent list (October part)"]["status"] == "pass"
    for tid in ("x5cost_pool__%s__c0" % STAMP, "x5cost_pool__%s__c1" % STAMP, "x5cost_classical__%s" % STAMP):
        assert st["task " + tid]["status"] == "pass" and st["task " + tid]["file_sha256"] == K.STORED["stageF/cost_plan/%s/%s.json" % (STAMP, tid)]


def test_r19_stored_t8_protocol_identity():
    root = _env_dir("PDEOBS_BENCH_OCT_ROOT")
    rep = K.check_protocol(oct_root=root)
    found = [i for i in rep["items"] if i["status"] != "not_found"]
    if not found:
        pytest.skip("no T8 task file or output in this root")
    assert rep["status"] in ("pass", "partial"), json.dumps([i for i in rep["items"] if i["status"] == "fail"], default=str)[:4000]
    for i in found:
        if i["item"].startswith("T8 task "):
            assert i["file_sha256"] == K.STORED["queue/tasks/%s.json" % i["item"][len("T8 task "):]]


def test_r19_pf5_stage_seconds_table():
    res = _env_dir("PDEOBS_PF5_RESULTS")
    runs = [r for r in os.environ.get("PDEOBS_PF5_AGG_RUNS", "").split(":") if r]
    old = os.environ.get("PDEOBS_REV_PDEFIND")
    if not runs or not old:
        pytest.skip("PDEOBS_PF5_AGG_RUNS / PDEOBS_REV_PDEFIND not set: the stage table needs the aggregate's inputs")
    stored = res / "aggregate" / "table5_stage_seconds.csv"
    if not stored.is_file():
        pytest.skip(f"{stored} missing")
    chk = K.check_stage_seconds(K.pf5_stage_seconds(res, runs, old), stored)
    assert chk["stored_sha256"] == K.STORED["aggregate/table5_stage_seconds.csv"]
    assert chk["status"] == "pass", chk
