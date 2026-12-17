"""pdeobs.bench.policies: training policies as configuration objects with the exact sampling rules (synthetic; no data).

Campaign fixture: with PDEOBS_CAMPAIGN_CODE (October code: supp/, rev8k/; PDEOBS_CAMPAIGN_STACK optional) the campaign's
supp.data.apply_v2_protocol / apply_protocol mask functions, PassSampler, parameter_channel and train_noise_fn run in a
separate process on the same identities. Data test: with PDEOBS_BENCH_V2_ROOT a one-epoch CPU smoke training of a mixture
policy on 8 records (a reproduction smoke test, not a result)."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from pdeobs import bench as B
from pdeobs.bench import noise as N
from pdeobs.bench import policies as PL
from pdeobs.revision import v2masks as VM

V2 = os.environ.get("PDEOBS_BENCH_V2_ROOT")
CODE = os.environ.get("PDEOBS_CAMPAIGN_CODE")
PARENTS = [f"rev8k-v2/poisson/{g}/{k:05d}" for g in ("low", "medium", "high") for k in range(5)]

# campaign task files (<workspace>/PDE-OBS/experiments/supp-20261001/build/bundle/tasks), policy fields only
TASKS = {
    "N3GJ2": {"id": "N3GJ2__poisson__ell0025__fno__s1101", "data": "v2", "dataset_id": "v2_poisson_ell0025_ref128", "pde": "poisson",
              "method": "fno", "seed": 1101, "protocol": "GJ2_K256", "v4_norm": "train_scalar", "n_train": 9000},
    "E6": {"id": "E6__poisson__ell0025__fno__GJ2__nearest__s1101", "data": "v2", "dataset_id": "v2_poisson_ell0025_ref128", "pde": "poisson",
           "method": "fno", "seed": 1101, "protocol": "GJ2_K256", "v4_norm": "train_scalar", "fill_input": "nearest", "n_train": 9000},
    "V4P6": {"id": "V4P6__poisson__ell0025__fno__MXR3_K256__N1800__s1101", "data": "v2", "dataset_id": "v2_poisson_ell0025_ref128",
             "pde": "poisson", "method": "fno", "seed": 1101, "protocol": "MXR3_K256", "v4_norm": "train_scalar", "n_train": 1800,
             "records_per_epoch": 9000, "prefix_pass": 250},
    "P7": {"id": "P7__darcy__ell0025__fno__MXR3_K256__noise__s1101", "data": "v2", "dataset_id": "v2_darcy_ell0025_ref128", "pde": "darcy",
           "method": "fno", "seed": 1101, "protocol": "MXR3_K256", "n_train": 9000, "train_noise": {"levels": [0.0, 0.01, 0.05], "relative_to": "s_train"}},
    "N8": {"id": "N8__ns__ell0025__fno__C256__g256__s1101", "data": "v2", "dataset_id": "v2_ns_ell0025_ref128", "pde": "navier_stokes",
           "method": "fno", "seed": 1101, "protocol": "C256", "v4_norm": "train_scalar", "n_train": 9000, "grid": 256},
    "V4E": {"id": "V4E__ns__ell0025__fno__full_nuprovided__s1101", "data": "v2", "dataset_id": "v2_ns_ell0025_ref128", "pde": "navier_stokes",
            "method": "fno", "seed": 1101, "protocol": "U16384", "param_channel": "supplied", "v4_norm": "train_scalar", "n_train": 9000},
    "RPB": {"id": "RPB__poisson__rpb__fno__MXR2_K256__s1101", "data": "v2", "dataset_id": "v2_poisson_rpb_ref128", "pde": "poisson",
            "method": "fno", "seed": 1101, "protocol": "MXR2_K256", "v4_norm": "train_scalar", "n_train": 1024, "grid": 64},
    "H2": {"id": "H2__heat__fno__old_heat__MXR3__hidden__clean__s1101__zero_mask_geometry", "data": "paper", "pde": "heat", "method": "fno",
           "seed": 1101, "protocol": "MXR3"},
    "H0": {"id": "H0dev__burgers__fno__lr1e-3__s9101", "data": "paper", "pde": "burgers", "method": "fno", "seed": 9101, "protocol": "R50", "split": "dev"},
}


def test_policies_from_every_campaign_task_family_round_trip():
    want = {"N3GJ2": ("augmentation", "v2aug:GJ2_K256"), "E6": ("augmentation", "v2aug:GJ2_K256"), "V4P6": ("mixture", "mix:MXR3_K256"),
            "P7": ("mixture", "mix:MXR3_K256"), "N8": ("specialist", "v2:C256"), "V4E": ("full_state", "v2:U16384"),
            "RPB": ("mixture", "mix:MXR2_K256"), "H2": ("mixture", "mix:old_MXR3"), "H0": ("specialist", "paper:R50")}
    for name, task in TASKS.items():
        p = PL.from_task(task)
        assert (p.kind, p.observation) == want[name], name
        back = p.to_task()
        for k, v in back.items():
            if k == "protocol":
                assert v == task["protocol"], name
            else:
                assert task.get(k) == v, (name, k)
    assert PL.from_task(TASKS["E6"]).fill == "nearest" and PL.from_task(TASKS["V4P6"]).train_size == 1800
    assert PL.from_task(TASKS["RPB"]).train_size is None and PL.from_task(TASKS["N8"]).grid == 256
    assert PL.from_task(TASKS["P7"]).noise.levels == (0.0, 0.01, 0.05) and PL.from_task(TASKS["V4E"]).param_channel == "supplied"
    assert PL.from_task(TASKS["H0"]).split == "dev" and PL.from_task(TASKS["H2"]).data == "paper"


def test_policy_contract_refusals():
    with pytest.raises(B.Unavailable):
        PL.policy("mixture", "mix:old_MXC2")                         # declared, never executed
    with pytest.raises(ValueError):
        PL.policy("specialist", "v2aug:GJ2_K256")
    with pytest.raises(ValueError):
        PL.policy("mixture", "mix:MXR3_K256", loss="nmse")          # nmse needs the training-set normaliser
    with pytest.raises(ValueError):
        PL.policy("mixture", "mix:MXR3_K256", records_per_epoch=9000)
    with pytest.raises(ValueError):
        PL.policy("full_state", "v2:U256")
    assert PL.policy("v2aug:GJ2_K256").kind == "augmentation" and PL.policy("v2:U16384").kind == "full_state"
    p = PL.policy("mixture", "mix:MXR3_K256", noise=[0.0, 0.01, 0.05], normaliser="train_scalar", loss="nmse")
    assert p.to_task()["train_noise"]["levels"] == [0.0, 0.01, 0.05] and p.to_task()["v4_loss"] == "nmse"


def test_run_ids_and_public_recipes():
    r = PL.parse_run("V4P6__poisson__ell0025__fno__MXR3_K256__N1800__s1101")
    assert r["protocol"] == "MXR3_K256" and r["modifiers"]["n_train"] == 1800 and r["seed"] == 1101
    assert PL.parse_run("E6__ns__ell009__fno__MXR6__nearest__s1101")["protocol"] == "MXR6_K256_K1024"
    assert PL.parse_run("N3GJ2__poisson__ell0025__fno__s1101")["protocol"] == "GJ2_K256"
    v = PL.parse_run("V4E__ns__ell0025__fno__partial_nuhidden__s1101")
    assert v["protocol"] == "MXR3_K256" and v["modifiers"]["param_channel"] == "hidden"
    assert PL.parse_run("N8__ns__ell0025__fno__C256__g256__s1101")["grid"] == 256
    rec = PL.recipe_of("V4C__poisson__ell009__fno__MXR3_K256__s1102")
    assert rec["v4_norm"] == "train_scalar" and rec["protocol"] == "MXR3_K256" and rec["seed"] == 1102 and rec["lr"] == 0.0003
    pol = PL.from_run_id("E6__poisson__ell0025__fno__GJ2__nearest__s1101")
    assert pol.kind == "augmentation" and pol.fill == "nearest" and pol.normaliser == "train_scalar"
    assert PL.cohort_of(rec) == "oct_v4" and PL.cohort_of({"seed": 1104}) == "oct_posthoc" and PL.cohort_of({"lr": 3e-4}, 1101) == "oct_v2"
    with pytest.raises(B.Unavailable):
        PL.recipe_of("V4P6__poisson__ell0025__fno__MXR3_K256__N1800__s1101")   # not in recipes.yaml: use the task file
    spec = PL.run_spec(task=TASKS["V4P6"])
    assert spec.policy.records_per_epoch == 9000 and spec.cohort == "oct_v4" and spec.seed == 1101


def test_mixture_layouts_follow_the_v2_rule_with_full_list_positions():
    regimes = {p: p.split("/")[2] for p in PARENTS}
    by = {}
    for p, g in regimes.items():
        by.setdefault(g, []).append(p)
    pol = PL.policy("mixture", "mix:MXR3_K256")
    pos = PL.mixture_positions("MXR3_K256", "poisson", by)
    assert pos == VM.mixture_positions(by, "poisson", 3)
    for epoch in (0, 1, 4):
        got = PL.epoch_masks(pol, "poisson", PARENTS, epoch, positions=pos)
        for p, m in zip(PARENTS, got):
            assert np.array_equal(m, VM.mixture_mask("MXR3_K256", "poisson", p, pos[p], epoch, n=128)[0])
    keep = PARENTS[::2]
    sub = PL.mixture_positions("MXR3_K256", "poisson", by, keep=keep)
    assert sub == {p: pos[p] for p in keep}                          # a nested subset keeps the full-list ranks
    assert PL.mixture_receipt(pos, "MXR3_K256")["records"] == len(PARENTS)
    aug = PL.policy("augmentation", "v2aug:GJ2_K256")
    a0 = PL.epoch_masks(aug, "poisson", PARENTS[:2], 0)
    a1 = PL.epoch_masks(aug, "poisson", PARENTS[:2], 1)
    assert np.array_equal(a0[1], VM.n3_mask("GJ2_K256", "poisson", PARENTS[1], 0, n=128)[0]) and not np.array_equal(a0[0], a1[0])
    spec = PL.epoch_masks(PL.policy("specialist", "v2:L256"), "poisson", PARENTS[:3], 7)
    assert all(np.array_equal(m, VM.protocol_mask("L256", "poisson", p, rep=0, n=128)) for p, m in zip(PARENTS[:3], spec))
    full = PL.epoch_masks(PL.policy("full_state", "v2:U16384"), "navier_stokes", ["rev8k-v2/ns/low/00001"], 0)
    assert full.all()


def test_pass_schedule_visits_every_record_once_per_pass():
    pytest.importorskip("torch")
    n, per, seed = 10, 4, 1101
    draws = [d for e in range(5) for d in PL.pass_schedule(n, per, seed, e)]
    assert len(draws) == 20
    for p in (0, 1):
        assert sorted(i for i, q in draws if q == p) == list(range(n))
    assert PL.pass_schedule(n, per, seed, 3) == PL.pass_schedule(n, per, seed, 3) and PL.pass_schedule(n, per, seed, 3) != PL.pass_schedule(n, per, seed + 1, 3)
    s = PL.PassSampler(n, per, seed)
    s.set_epoch(3)
    assert list(s) == PL.pass_schedule(n, per, seed, 3) and len(s) == per
    import torch
    g = torch.Generator()
    g.manual_seed(N.h64("p6_pass_order", seed, 0))
    assert [i for i, q in PL.pass_schedule(n, n, seed, 0)] == torch.randperm(n, generator=g).tolist()


def test_noise_parameter_channel_and_lr_rules():
    pol = PL.policy("mixture", "mix:MXR3_K256", noise=[0.0, 0.01, 0.05])
    assert PL.train_noise_draw(pol, "darcy", "rid", 5, 2.0) == N.p7_train_draw("darcy", "rid", 5, 2.0, (0.0, 0.01, 0.05))
    assert PL.train_noise_draw(PL.policy("mixture", "mix:MXR3_K256"), "darcy", "rid", 5, 2.0) == (0.0, 0)
    sup = PL.parameter_channel("navier_stokes", True)
    logs = np.log([0.02, 0.008, 0.0025])
    v = sup({"resolution": [8, 8], "regime": "medium"})
    assert v.shape == (8, 8) and np.allclose(v, (math.log(0.008) - logs.mean()) / logs.std())
    assert not PL.parameter_channel("navier_stokes", False)({"resolution": [8, 8]}).any()
    with pytest.raises(ValueError):
        PL.parameter_channel("heat", True)({"resolution": [8, 8], "parameters": {"diffusivity": 0.03}})
    assert PL.h0_lr_rule({3e-4: 0.2, 1e-3: 0.2})["learning_rate"] == 1e-3          # an exact tie keeps 1e-3
    assert PL.h0_lr_rule({3e-4: 0.1, 1e-3: 0.2})["learning_rate"] == 3e-4
    with pytest.raises(ValueError):
        PL.h0_lr_rule({1e-3: 0.1})
    r = PL.v2_dev_lr_rule({"1e-3": 0.3, "3e-4": 0.3, "1e-4": None})
    assert r["chosen_lr"] == 1e-3 and r["status"] == "FROZEN"                       # tie -> larger LR; failed = unsuitable
    assert PL.v2_dev_lr_rule({"1e-3": None, "3e-4": None, "1e-4": None})["status"].startswith("BLOCKED")
    assert PL.input_fill(PL.policy("v2:U256"), {"method": "voronoi_cnn", "adapter": "rev8k"}, "poisson") == "euclid"
    assert PL.input_fill(PL.policy("v2:U256", fill="nearest"), {"method": "fno"}, "navier_stokes") == "torus"
    assert PL.input_fill(PL.policy("v2:U256"), {"method": "fno"}, "poisson") is None


def test_old_data_and_piv_mixtures():
    m0, i0 = PL.old_mixture_mask("MXR3", "heat", "seed-G/heat/periodic/rough_grf/low/7", 1, 0)
    assert i0["mix_component"] == "H" and i0["mask_id"].endswith(":bank")
    assert np.array_equal(m0, PL.paper_mask("H", (128, 128), sample_id="seed-G/heat/periodic/rough_grf/low/7"))
    m1, i1 = PL.old_mixture_mask("MXR3", "heat", "seed-G/heat/periodic/rough_grf/low/7", 1, 1)
    assert i1["mix_component"] == "CL" and i1["mask_id"].endswith(":resampled")
    _, f3 = PL.old_mixture_mask("MXF3", "heat", "x", 4, 9)
    assert f3["mix_component"] == "H"                                              # MXF3: j mod 3, fixed over epochs
    pos = PL.old_mixture_positions([("a", "low"), ("b", "low"), ("c", "high")], "heat")
    assert set(pos) == {"a", "b", "c"}
    support = np.zeros((64, 128), dtype=bool)
    support[4:60, 10:120] = True
    from pdeobs.measurements.realpdebench import layout_cells
    for epoch in (0, 1, 2):
        cells, info = PL.piv_mixture_cells("3093/20", epoch, support)
        assert info["rep"] == (0 if epoch == 0 else 1 + epoch)
        assert np.array_equal(cells, layout_cells(info["component"], "3093/20", support, info["rep"]))
    comps = {PL.piv_mixture_cells("3093/20", e, support)[1]["component"] for e in (0, 1)}
    assert comps == {"U256", "C256"}


@pytest.mark.skipif(not CODE or not os.path.isdir(os.path.join(CODE or "", "supp")),
                    reason="PDEOBS_CAMPAIGN_CODE (October campaign code with supp/) not set: campaign fixture skipped")
def test_sampling_rules_equal_the_campaign_functions(tmp_path):
    from pdeobs.revision.v2masks import mask_digest
    prog = r"""
import json, sys
import numpy as np
from supp import data as D
from pdeobs.revision.v2masks import mask_digest
parents = json.loads(sys.argv[1])
class DS: pass
out = {}
ds = DS(); ds.metadata = [{"parent_id": p, "regime": p.split("/")[2], "sample_id": p + "/ell0025"} for p in parents]
D.apply_v2_protocol(ds, "MXR3_K256", pde="poisson")
out["mix"] = {str(e): [mask_digest(ds.supp_mask_fn(md, (128, 128), e)[0]) for md in ds.metadata] for e in (0, 1, 3)}
ds2 = DS(); ds2.metadata = ds.metadata[::2]; ds2.supp_v2_all_parents = {g: [p for p in parents if p.split("/")[2] == g] for g in ("low", "medium", "high")}
D.apply_v2_protocol(ds2, "MXR3_K256", pde="poisson")
out["nested_positions"] = ds2.supp_mixture_positions
D.apply_v2_protocol(ds, "GJ2_K256", pde="poisson")
out["gj2"] = {str(e): [mask_digest(ds.supp_mask_fn(md, (128, 128), e)[0]) for md in ds.metadata[:4]] for e in (0, 2)}
ds3 = DS(); ds3.metadata = [{"sample_id": "seed-G/heat/periodic/rough_grf/%s/%d" % (g, k), "regime": g} for g in ("low", "high") for k in range(4)]
D.apply_protocol(ds3, "MXR3", pde="heat", campaign={})
out["old"] = {str(e): [mask_digest(ds3.supp_mask_fn(md, (128, 128), e)[0]) for md in ds3.metadata] for e in (0, 1, 2)}
out["old_positions"] = ds3.supp_mixture_positions
s = D.PassSampler(10, 4, 1101); s.set_epoch(3); out["pass"] = [list(x) for x in s]
out["param"] = D.parameter_channel("navier_stokes", True)({"resolution": [4, 4], "regime": "high"}).tolist()
out["noise"] = list(D.train_noise_fn("darcy", 2.0)({"sample_id": "rid"}, 5))
print(json.dumps(out))
"""
    paths = [CODE, os.environ.get("PDEOBS_CAMPAIGN_STACK", ""), os.environ.get("PYTHONPATH", "")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(x for x in paths if x))
    res = subprocess.run([sys.executable, "-c", prog, json.dumps(PARENTS)], capture_output=True, text=True, env=env, timeout=600)
    assert res.returncode == 0, res.stderr[-2000:]
    camp = json.loads(res.stdout.strip().splitlines()[-1])
    by = {}
    for p in PARENTS:
        by.setdefault(p.split("/")[2], []).append(p)
    pos = PL.mixture_positions("MXR3_K256", "poisson", by)
    pol = PL.policy("mixture", "mix:MXR3_K256")
    for e in (0, 1, 3):
        assert [mask_digest(m) for m in PL.epoch_masks(pol, "poisson", PARENTS, e, positions=pos)] == camp["mix"][str(e)]
    assert PL.mixture_positions("MXR3_K256", "poisson", by, keep=PARENTS[::2]) == camp["nested_positions"]
    for e in (0, 2):
        assert [mask_digest(m) for m in PL.epoch_masks(PL.policy("v2aug:GJ2_K256"), "poisson", PARENTS[:4], e)] == camp["gj2"][str(e)]
    md3 = [("seed-G/heat/periodic/rough_grf/%s/%d" % (g, k), g) for g in ("low", "high") for k in range(4)]
    opos = PL.old_mixture_positions(md3, "heat")
    assert opos == camp["old_positions"]
    for e in (0, 1, 2):
        assert [mask_digest(PL.old_mixture_mask("MXR3", "heat", s, opos[s], e)[0]) for s, _ in md3] == camp["old"][str(e)]
    assert [list(x) for x in PL.pass_schedule(10, 4, 1101, 3)] == camp["pass"]
    assert PL.parameter_channel("navier_stokes", True)({"resolution": [4, 4], "regime": "high"}).tolist() == camp["param"]
    assert list(PL.train_noise_draw(PL.policy("mixture", "mix:MXR3_K256", noise=[0.0, 0.01, 0.05]), "darcy", "rid", 5, 2.0)) == camp["noise"]


@pytest.mark.skipif(not V2 or not os.path.isdir(V2 or ""), reason="PDEOBS_BENCH_V2_ROOT not set: no V2 store")
def test_one_epoch_cpu_smoke_training_of_a_mixture_policy(tmp_path):
    pytest.importorskip("torch")
    from pdeobs.bench.data import repo_root_default
    run = PL.run_spec("P4__poisson__ell009__fno__MXR3_K256__s1101")
    assert run.policy.kind == "mixture" and run.cohort == "oct_v2"
    rec = PL.train(run, data_root=V2, out=tmp_path / "run", device="cpu", workers=0, repo_root=repo_root_default(), max_train=8, epochs=1)
    assert rec["status"] == "completed", {k: rec[k] for k in ("status", "error", "optimizer_steps", "expected_optimizer_steps")}
    assert rec["smoke"] and rec["optimizer_steps"] == rec["expected_optimizer_steps"] == 1
    assert rec["mixture"]["protocol"] == "MXR3_K256" and rec["mixture"]["records"] == 8
    assert json.loads((tmp_path / "run" / "completion.json").read_text())["checkpoint_sha256"] == rec["checkpoint_sha256"]
    with pytest.raises(FileExistsError):
        PL.train(run, data_root=V2, out=tmp_path / "run", device="cpu", workers=0, repo_root=repo_root_default(), max_train=8, epochs=1)
