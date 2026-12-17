"""pdeobs.bench observation operators, suites, noise and thinning (synthetic; no data needed).

The optional campaign fixture (receipt R02) runs the October seed function in a separate process when
PDEOBS_CAMPAIGN_CODE points at the campaign code directory (the one holding supp/ and rev8k/); otherwise it is skipped."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from pdeobs import bench as B
from pdeobs.bench import noise as N
from pdeobs.bench import suites as S
from pdeobs.bench import thin as T
from pdeobs.revision import v2masks as VM

PARENTS = [f"rev8k-v2/poisson/{g}/{3300 + k:05d}" for g in ("low", "medium", "high") for k in range(4)]


def test_v2_labels_use_the_campaign_spelling():
    assert B.observation("v2:c256").name == "C256"
    assert B.observation("v2:gt1x_k256").name == "GT1x_K256"
    assert B.observation("v2:gj2_k256_r1").name == "GJ2_K256_r1"
    assert B.observation("mix:mxr6_k256_k1024").name == "MXR6_K256_K1024"
    assert B.observation("v2aug:GJ2_K256").training_only
    with pytest.raises(B.BenchKeyError):
        B.observation("v2:GJ2_K256")             # a training augmentation is not a test layout
    with pytest.raises(B.BenchKeyError):
        B.observation("U256")                    # namespace required
    assert B.observation("ks1d:KU64").name == "KU64"        # phase 2, part B: routed to bench.forecast.ks1d


@pytest.mark.parametrize("proto", ["U256", "C256", "L256", "G256", "U1024", "C1024", "L1024"])
def test_v2_masks_equal_the_public_layouts(proto):
    blk = B.masks(B.observation(f"v2:{proto}", rep=1), pde="poisson", parents=PARENTS)
    for p, m, d in zip(PARENTS, blk.masks, blk.digests):
        ref = VM.protocol_mask(proto, "poisson", p, rep=1, n=128)
        assert np.array_equal(m, ref)
        assert d == VM.mask_digest(ref)
        assert not m[[0, -1], :].any() and not m[:, [0, -1]].any()      # the Dirichlet ring is never observed
    assert blk.counts.tolist() == [int(proto[1:])] * len(PARENTS)


def test_layouts_belong_to_the_parent_and_nest_across_counts():
    rids = [f"{PARENTS[0]}/{ell}" for ell in ("ell022", "ell009", "ell0025")]
    blk = B.masks("v2:C256", pde="poisson", parents=[PARENTS[0]] * 3, record_ids=rids)
    assert np.array_equal(blk.masks[0], blk.masks[1]) and np.array_equal(blk.masks[1], blk.masks[2])
    other = B.masks("v2:C256", pde="poisson", parents=[PARENTS[1]])
    assert not np.array_equal(blk.masks[0], other.masks[0])
    prev = None
    for k in S.N5_K:
        m = B.masks(B.observation(f"v2:U{k}", rep=2), pde="poisson", parents=[PARENTS[3]]).masks[0]
        if prev is not None:
            assert (m | prev).sum() == m.sum()                                     # the smaller set is contained
        prev = m


def test_grid_perturbations_and_augmentation():
    fixed = B.masks("v2:GJ2_K256_r1", pde="poisson", parents=PARENTS[:3])
    assert all(np.array_equal(fixed.masks[0], m) for m in fixed.masks)          # one realization shared by every parent
    ref, _ = VM.n3_mask("GJ2_K256_r1", "poisson", "", 0, n=128)
    assert np.array_equal(fixed.masks[0], ref)
    aug0 = B.masks("v2aug:GJ2_K256", pde="poisson", parents=PARENTS[:2], epoch=0)
    aug1 = B.masks("v2aug:GJ2_K256", pde="poisson", parents=PARENTS[:2], epoch=1)
    assert not np.array_equal(aug0.masks[0], aug0.masks[1]) and not np.array_equal(aug0.masks[0], aug1.masks[0])
    with pytest.raises(ValueError):
        B.masks("v2:GT2x_K256", pde="poisson", parents=PARENTS[:1], n=64)      # refused, never clipped


def test_mixture_masks_follow_the_v2_rule():
    regimes = {p: p.split("/")[2] for p in PARENTS}
    for epoch in (0, 1, 2):
        blk = B.masks("mix:MXR3_K256", pde="poisson", parents=PARENTS, regimes=regimes, epoch=epoch)
        by = {}
        for p, g in regimes.items():
            by.setdefault(g, []).append(p)
        pos = VM.mixture_positions(by, "poisson", 3)
        for p, m in zip(PARENTS, blk.masks):
            ref, info = VM.mixture_mask("MXR3_K256", "poisson", p, pos[p], epoch, n=128)
            assert np.array_equal(m, ref)
    with pytest.raises(ValueError):
        B.masks("mix:MXR3_K256", pde="poisson", parents=PARENTS)                # the training list is required
    with pytest.raises(B.Unavailable):
        B.masks("mix:old_MXR3", pde="poisson", parents=PARENTS)
    assert B.observe.old_mixture_component("MXF3", 4, 7) == "H" and B.observe.old_mixture_component("MXR3", 1, 1) == "CL"


def test_api_namespaces_round_trip_with_an_unchanged_observation_id():
    from pdeobs.api.observation import make_observation
    for key, api in (("paper:R50", make_observation("paper:R50")), ("paper:cl", make_observation("paper:CL")),
                     ("general:random", make_observation("random", ratio=0.3))):
        spec = B.observation(key, ratio=0.3) if key.startswith("general") else B.observation(key)
        assert spec.observation_id == api.observation_id
        assert spec.to_api().observation_id == api.observation_id
        assert B.ObservationSpec.from_api(api).observation_id == api.observation_id
    with pytest.raises(ValueError):
        B.observation("v2:C256").to_api()
    with pytest.raises(ValueError):
        B.masks("paper:R50", pde="poisson", parents=PARENTS)                    # mask bank masks come from the dataset


def test_piv_layouts_equal_the_measurement_adapter():
    from pdeobs.measurements.layouts import availability
    from pdeobs.measurements.realpdebench import layout_cells
    support = np.zeros((64, 128), dtype=bool)
    support[4:60, 10:120] = True
    keys = ["3093/40", "3093/41", "5062/40"]
    for view in ("U256", "C256", "G256"):
        blk = B.masks(B.observation(f"piv:{view}"), pde="piv", parents=["3093", "3093", "5062"], record_ids=keys, support=support)
        ref = availability([layout_cells(view, k, support, 0) for k in keys], (64, 128))
        assert np.array_equal(blk.masks, ref) and not (blk.masks & ~support).any()


def test_suite_view_counts_match_the_campaign_definitions():
    assert len(B.suite("n2noise").views) == 36
    assert len(B.suite("v2noise14").views) == 14
    assert len(B.suite("n3geom").views) == 15
    assert len(B.suite("n5nested").views) == 18
    assert B.suite("v2eval7").labels() == [f"{v}__rep0" for v in S.V2_EVAL_VIEWS]
    assert len(B.suite("rino30").views) == 30
    assert "U256__noise0.001__q2" in B.suite("n2noise").labels()
    # the x5 RPB rules on 64^2 (rex.stageD counts 18 / 10 / 27): GT2 refused, GJ3 a bin-capped duplicate, L256 absent
    x5 = S.x5_views("poisson", 64)
    assert (len(x5["x5nested"]), len(x5["x5geom"]), len(x5["x5noise"])) == (18, 10, 27)
    labels = [v["label"] for v in x5["x5geom"]]
    assert "GT2x_K256" not in labels and not any(lab.startswith("GJ3") for lab in labels)
    assert B.suite("v2eval7", grid=64).labels() == [f"{v}__rep0" for v in S.RPB_EVAL7]
    with pytest.raises(ValueError):
        B.suite("n7confirm")
    assert B.suite("n7confirm", views=[("U256", 0), ("C256", 1)]).population == "confirm"
    assert B.suite("ks_primary").labels() == ["KU64", "KL64", "KC64"]       # phase 2, part B: bench.forecast.ks1d.suite


def test_noise_seed_rule_and_visible_only_draw():
    h = int.from_bytes(hashlib.sha256("n2_test_noise|poisson|rid|U256|0.01|2".encode()).digest()[:8], "big") % (2 ** 63)
    assert N.n2_seed("poisson", "rid", "U256", 0.01, 2) == h
    assert N.p7_test_seed("poisson", "rid", "U256", 0.01) == N.h64("p7_test_noise", "poisson", "rid", "U256", 0.01)
    seeds = {N.n2_seed("poisson", "rid", v, lev, q) for v in ("U256", "C256") for lev in N.N2_LEVELS for q in N.NOISE_REPS}
    assert len(seeds) == 18
    rng = np.random.default_rng(0)
    obs = rng.standard_normal((16, 16, 1)).astype(np.float32)
    mask = np.zeros((16, 16), dtype=bool)
    mask[rng.integers(0, 16, 30), rng.integers(0, 16, 30)] = True
    noisy = N.add_visible_noise(obs, mask, 0.1, 1234)
    assert np.array_equal(noisy[~mask], obs[~mask])
    expect = obs.copy()
    expect[mask] += (0.1 * np.random.default_rng(1234).standard_normal((int(mask.sum()), 1))).astype(np.float32)
    assert np.array_equal(noisy, expect)
    assert np.array_equal(N.add_visible_noise(obs, mask, 0.0, 1234), obs)
    sd, seed = N.p7_train_draw("poisson", "rid", 3, 2.0)
    assert sd in (0.0, 0.02, 0.1) and seed == N.h64("p7_train_noise", "poisson", "rid", 3)


def test_s_train_is_the_population_sd_of_the_training_values(tmp_path):
    rng = np.random.default_rng(1)
    fields = [rng.standard_normal((8, 8)) * (1 + k) + k for k in range(5)]
    got = N.s_train_merge(fields)
    allv = np.concatenate([f.ravel() for f in fields])
    assert got["n_values"] == allv.size and abs(got["s_train"] - allv.std()) < 1e-12 and abs(got["mean"] - allv.mean()) < 1e-12
    p = N.noise_scale_path(tmp_path, "v2_poisson_ell009_ref128")
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"s_train": 0.5}), encoding="utf-8")
    assert N.read_noise_scale(tmp_path, "v2_poisson_ell009_ref128")["s_train"] == 0.5
    p.write_text(json.dumps({"s_train": -1}), encoding="utf-8")
    with pytest.raises(ValueError):
        N.read_noise_scale(p)


def test_thinning_is_a_deterministic_uniform_subset_with_the_marginal_property():
    acquired = VM.protocol_mask("U1024", "poisson", PARENTS[0], rep=0, n=128)
    a = T.thin_mask(acquired, 256, dataset="v2_poisson_ell0025_ref128", parent=PARENTS[0], source_view="U1024", draw=0)
    b = T.thin_mask(acquired, 256, dataset="v2_poisson_ell0025_ref128", parent=PARENTS[0], source_view="U1024", draw=0)
    c = T.thin_mask(acquired, 256, dataset="v2_poisson_ell0025_ref128", parent=PARENTS[0], source_view="U1024", draw=1)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert a.sum() == 256 and not (a & ~acquired).any()
    with pytest.raises(ValueError):
        T.thin_mask(acquired, 2000, dataset="d", parent="p", source_view="U1024", draw=0)
    chk = T.uniformity_check(trials=40000)
    assert chk["dof"] == 14 and chk["chi2"] < 45.0          # 1 / C(6, 2) for every 2-set (chi-square, 14 dof)
    assert T.rebuttal_seed64("a", 1) == int.from_bytes(hashlib.sha256("a\x1f1".encode()).digest()[:8], "little") >> 1


def test_noise_seeds_equal_the_campaign_function_in_a_separate_process():
    code = os.environ.get("PDEOBS_CAMPAIGN_CODE")
    if not code or not os.path.isdir(os.path.join(code, "supp")):
        pytest.skip("PDEOBS_CAMPAIGN_CODE (October campaign code with supp/) not set: campaign fixture skipped")
    cases = [("poisson", f"rev8k-v2/poisson/low/{3300 + k:05d}/ell0025", v, lev, q) for k in range(3) for v in ("U256", "C256")
             for lev in N.N2_LEVELS for q in N.NOISE_REPS]
    prog = ("import json,sys; from supp.data import _h64; cases=json.loads(sys.argv[1]); "
            "print(json.dumps([_h64('n2_test_noise', p, s, v, float(l), int(q)) for p, s, v, l, q in cases]))")
    # supp.data imports pdeobs: the campaign stack when PDEOBS_CAMPAIGN_STACK is given, else the tree under test (the seed
    # function itself does not depend on it)
    paths = [code, os.environ.get("PDEOBS_CAMPAIGN_STACK", ""), os.environ.get("PYTHONPATH", "")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in paths if p))
    out = subprocess.run([sys.executable, "-c", prog, json.dumps(cases)], capture_output=True, text=True, env=env, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    stored = json.loads(out.stdout.strip().splitlines()[-1])
    assert stored == [N.n2_seed(*c) for c in cases]
