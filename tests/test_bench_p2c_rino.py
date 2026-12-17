"""pdeobs.bench.rino / rino_store (component M07, the RINO labelled adaptation).

* Synthetic tests: CPU, tiny grids, deterministic, a few seconds in total; the torch tests skip without torch.
* Campaign fixtures (receipt R08 building blocks): reb.rino / reb.common / rex.rino_qual run in a separate process through the
  campaign bridge (pdeobs.bench.adapters.campaign); numpy arrays cross bit for bit as npz. Torch-based campaign functions are
  called inside one builtins.eval expression in the campaign process, which turns the numpy inputs into tensors and the results
  back into numpy. Both sides run with one torch thread; equality is bitwise (same code path, same machine and torch build).
  Set PDEOBS_REBUTTAL_CODE (holds reb/), PDEOBS_REX_CODE (holds rex/) and optionally PDEOBS_REBUTTAL_STACK (holds pdeobs/;
  without it the subprocess imports this tree's pdeobs, whose revision/v2masks.py, contracts.py and v2spec.py are identical to
  the follow-up tree 2416fd9). Without them the fixtures skip.
* Data-gated replays (a sample of receipt R08): PDEOBS_BENCH_REB_RESULTS (holds rev_rino_v1/), PDEOBS_BENCH_V2_ROOT (holds
  v2_<pde>_<ell>_ref128/), optional PDEOBS_BENCH_NOISE_ROOT (holds config/v2_noise_scale/), PDEOBS_BENCH_REX_RESULTS (holds
  stageA_rino/). Criterion: class T2, <= 1e-6 absolute per record, same records, same non-finite records.
Skipped tests are not passes.
"""
from __future__ import annotations

import csv
import dataclasses
import gzip
import json
import os
from pathlib import Path

import numpy as np
import pytest

from pdeobs import bench as B
from pdeobs.bench import noise as N
from pdeobs.bench import rino as RN
from pdeobs.bench import rino_store as RS
from pdeobs.bench.adapters import campaign as CB
from pdeobs.revision import v2masks as VM

PARENTS = [f"rev8k-v2/poisson/{g}/{3300 + k:05d}" for g in ("low", "medium", "high") for k in range(2)]
COLUMNS = ["task", "view", "noise", "sample_id", "regime", "rel_l2"]


@pytest.fixture
def torch1():
    torch = pytest.importorskip("torch")
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield torch
    finally:
        torch.set_num_threads(n)


def _toy_model(torch, n=8, q=3, seed=0, **kw):
    dic = RN.Dictionary(RN.grid_coords(n), "cpu")
    for s in range(q):
        dic.add(RN.make_atom(2, 8, 2, 5.0, seed + s))
    torch.manual_seed(seed)
    net = {"model": RN.CoefficientMap(q), "am": torch.zeros(q), "asd": torch.ones(q), "gm": torch.zeros(q), "gs": torch.ones(q)}
    rec = {"atoms": q, "omega0": 5.0, "hidden": 8, "layers": 2, "lam": 1e-5}
    return RN.RinoModel(basis=dic.basis, net=net, recipe=rec, pde="poisson", dictionary=dic, **kw)


def _write_rows(path, header, rows):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)


def _campaign_rows(tid, ids, regimes, value=lambda v, lev, sid: 0.25):
    """Rows in the order and spelling of reb/rino.py:618, 627 (clean views, then the noise blocks; csv floats as repr)."""
    rows = [[tid, v, "", sid, reg, value(v, None, sid)] for v in RN.TEST_VIEWS + RN.JITTER_VIEWS for sid, reg in zip(ids, regimes)]
    rows += [[tid, v, lev, sid, reg, value(v, lev, sid)] for v in RN.TEST_VIEWS for lev in RN.NOISE_LEVELS for sid, reg in zip(ids, regimes)]
    return rows


# ---------------------------------------------------------------------------------------------------------------- labels and recipes
def test_labels_metadata_catalogue_and_no_fetch_code():
    assert RN.DISPLAY_NAME_V2 == "RINO, PDE-OBS task adaptation (v2 dictionary), fidelity limits stated"
    assert RN.VERDICT_V1 == "adaptation_with_fidelity_gap" and RN.VERDICT_V2 == "pending"
    assert RN.PUBLICATION_STATUS == "unpublished: PI decision 3 open"
    assert "R1" in RN.FIDELITY_NOTE and "download" in RN.FIDELITY_NOTE and "no fetch code" in RN.FIDELITY_NOTE
    lab = RN.labels("v1", stored=True)
    assert lab["method_status"] == "labelled_adaptation" and lab["permissions"] == ("P-STAT", "P-FULLFIELD-TRAIN") and lab["cohort"] == "rev"
    assert lab["verdict"] == "adaptation_with_fidelity_gap" and lab["display_name"] == RN.DISPLAY_NAME_V1
    assert RN.labels("v2", stored=True)["cohort"] == "x5" and RN.labels("v2", stored=True)["evaluation_status"] == RN.STORED_STATUS
    assert RN.labels("v2")["cohort"] is None and RN.labels("v2")["evaluation_status"] == RN.RETRAINED_STATUS
    for kw in ({"grid": 64}, {"dataset": "rpb:poisson_rpb_ref128"}, {"resampled": True}):
        new = RN.labels("v2", stored=True, **kw)
        assert new["evaluation_status"] == "new, not evaluated" and new["cohort"] is None
    with pytest.raises(ValueError):
        RN.labels("v3")
    card = B.describe("M07")                                     # the catalogue card this module serves
    assert card.method_status == RN.METHOD_STATUS and tuple(card.permissions) == RN.PERMISSIONS and set(card.cohorts) == {"rev", "x5"}
    assert "R08" in card.receipts
    for key in RN.METHOD_KEYS.values():
        e = B.describe(key)
        assert e.component == "M07" and e.method_status == RN.METHOD_STATUS
    d = B.describe(RN.DIAG_KEY)
    assert d.component == "M07" and d.method_status == "privileged_diagnostic"
    for mod in (RN, RS):                                         # R1 stays open: no fetch code anywhere
        src = Path(mod.__file__).read_text(encoding="utf-8")
        for token in ("urllib", "urlopen", "requests", "http://", "https://", "wget", "curl ", "socket"):
            assert token not in src, (mod.__name__, token)


def test_v1_recipes_are_frozen_declarative_objects():
    r1 = RN.RECIPES_V1["R1"]
    assert r1.to_dict() == {"atoms": 64, "omega0": 20.0, "hidden": 100, "layers": 2, "lam": 1e-5} and "reb/rino.py:24" in r1.source
    assert [RN.RECIPES_V1[k].atoms for k in ("R1", "R2", "R3", "R4")] == [64, 128, 256, 512]
    assert [RN.RECIPES_V1[k].omega0 for k in ("R1", "R2", "R3", "R4")] == [20.0, 20.0, 35.0, 35.0]
    assert [RN.RECIPES_V1[k].lam for k in ("R1", "R2", "R3", "R4")] == [1e-5, 1e-5, 1e-4, 1e-3]
    with pytest.raises(dataclasses.FrozenInstanceError):
        r1.atoms = 128
    with pytest.raises(TypeError):
        RN.RECIPES_V1["R5"] = r1
    d = r1.to_dict()
    d["atoms"] = 1
    assert RN.RECIPES_V1["R1"].atoms == 64
    assert dict(RN.CHOSEN_V1) == {"poisson_rough": "R1", "darcy_rough": "R1"}
    assert RN.growth_recipe(35.0) == {"hidden": 100, "layers": 2, "omega0": 35.0, "lam": 1e-5}
    assert RN.STORED_DICTIONARIES_V1 == ((1101, 20.0, 128), (1101, 35.0, 512), (1102, 20.0, 64), (1103, 20.0, 64))
    assert (RN.ATOM_STEPS, RN.ATOM_LR, RN.PROJ_EVERY, RN.BATCH_REAL, RN.MAP_EPOCHS, RN.MAP_BATCH, RN.MAP_LR) == (1500, 5e-4, 25, 2048, 400, 64, 1e-3)


def test_v2_search_space_and_recorded_choices():
    assert RN.D2_NAMES == ("v1_stored", "c0_v1", "c1_long", "c2_full", "c3_wide", "c4_deep", "c5_deep_w30", "c6_deep_w10")
    assert RN.D2_CAND["c6_deep_w10"].cfg() == {"hidden": 256, "layers": 3, "omega0": 10.0, "steps": 6000, "lr": 5e-4, "schedule": "cosine",
                                                "batch": 0, "lr_min_ratio": 0.01}
    assert RN.D2_CAND["c0_v1"].cfg() == {"hidden": 100, "layers": 2, "omega0": 20.0, "steps": 1500, "lr": 5e-4, "schedule": "constant",
                                          "batch": 2048, "lr_min_ratio": 1.0}
    assert RN.D2_CAND["v1_stored"].stored and RN.D2_GROWN == RN.D2_NAMES[1:]
    assert (RN.D2_SEED, RN.D2_Q_SEARCH, RN.D2_Q_MAX, RN.D2_LAM) == (1101, 64, 128, 1e-5)
    assert RN.SEARCH_V2.chosen["poisson_medium"] == RN.SEARCH_V2.chosen["poisson_rough"] == "c6_deep_w10"
    assert RN.SEARCH_V2.chosen["darcy_medium"] is None and RN.SEARCH_V2.chosen["darcy_rough"] is None and "STATE.md" in RN.SEARCH_V2.chosen_source
    with pytest.raises(TypeError):
        RN.SEARCH_V2.chosen["darcy_rough"] = "c4_deep"
    assert RN.SEARCH_V2.candidates_for("darcy_medium")[0] == "c0_v1" and RN.SEARCH_V2.candidates_for("darcy_rough")[0] == "v1_stored"
    assert RN.SEARCH_V2.r6.q == (16, 32, 48, 64, 96, 128) and RN.SEARCH_V2.r6.incumbent == (64, 1e-5)
    assert RN.v2_recipe("c6_deep_w10", 64, 1e-4).to_dict() == {"atoms": 64, "omega0": 10.0, "hidden": 256, "layers": 3, "lam": 1e-4,
                                                               "dictionary": "x5v2:c6_deep_w10"}
    assert RN.x5b_tid("darcy_medium", "MXR3_K256", 1102) == "x5v2__darcy__ell009__RINO__MXR3_K256__s1102"
    assert RN.v1_tid("poisson_rough", "U256", 1101) == "poisson_rough__RINO__U256__s1101"
    assert RN.DATASET_KEYS["poisson_medium"] == "v2:poisson_ell009_ref128" and RN.SETTING_KEY["darcy_rough"] == "DR"
    c = RN.D2_CAND["c1_long"].cfg()
    assert RN.d2_lr(c, 0) == pytest.approx(5e-4) and RN.d2_lr(c, 5999) == pytest.approx(5e-6)
    assert RN.d2_lr(RN.D2_CAND["c0_v1"].cfg(), 17) == 5e-4


# ---------------------------------------------------------------------------------------------------------------- grid, layouts, views
def test_grid_coords_and_grid_status():
    c = RN.grid_coords(4)
    assert c.shape == (16, 2) and c.dtype == np.float32
    assert np.allclose(c[0], [0.125, 0.125]) and np.allclose(c[1], [0.125, 0.375]) and np.allclose(c[4], [0.375, 0.125])
    assert RN.grid_coords().shape == (128 * 128, 2) and RN.grid_coords(64).shape == (64 * 64, 2)
    assert RN.grid_status(128)["new_not_evaluated"] is False
    st = RN.grid_status(64)
    assert st["new_not_evaluated"] is True and st["evaluation_status"] == "new, not evaluated"


def test_rino_views_are_the_30_campaign_blocks_and_new_elsewhere():
    v = RN.rino_views("poisson", 128)
    assert v["blocks"] == 30 and v["clean"] == list(RN.TEST_VIEWS) and v["jitter"] == list(RN.JITTER_VIEWS) and not v["new_not_evaluated"]
    assert RS.BLOCK_LABELS == tuple(B.suite("rino30").labels())                     # the rino30 suite of phase 1
    assert ["%s__noise%s" % (a, b) for a, b in v["noise"]] == list(RS.BLOCK_LABELS[16:])
    v64 = RN.rino_views("poisson", 64)
    assert v64["evaluation_status"] == "new, not evaluated"
    assert "L256" not in v64["clean"] and "L1024" not in v64["clean"] and {"U256", "C256", "G256", "U1024", "C1024"} <= set(v64["clean"])
    assert not any(j.startswith("GJ3") for j in v64["jitter"]) and "GJ1_K256_r0" in v64["jitter"] and "GJ2_K256_r2" in v64["jitter"]


def test_layout_cells_are_the_v2_layouts_and_n_aware():
    for view in ("U256", "C256", "L256", "G256", "U1024", "GJ2_K256_r1"):
        cells = RN.layout_cells(view, "poisson", PARENTS)
        assert len(cells) == len(PARENTS)
        for p, c in zip(PARENTS, cells):
            ref = VM.n3_mask(view, "poisson", "", 0, n=128)[0] if view.startswith("GJ") else VM.protocol_mask(view, "poisson", p, rep=0, n=128)
            assert np.array_equal(c, np.flatnonzero(ref.ravel())) and np.array_equal(c, RN.cells_of(RN.layout_mask(view, "poisson", p)))
    c64 = RN.layout_cells("U256", "poisson", PARENTS[:2], n=64)
    assert all(len(c) == 256 and c.max() < 64 * 64 for c in c64)
    assert np.array_equal(c64[0], np.flatnonzero(VM.protocol_mask("U256", "poisson", PARENTS[0], rep=0, n=64).ravel()))
    with pytest.raises(ValueError):
        RN.layout_cells("L256", "poisson", PARENTS[:1], n=64)                      # refused on 64^2, never clipped
    regimes = [p.split("/")[2] for p in PARENTS]
    pos = RN.mixture_positions("MXR3_K256", "poisson", PARENTS, regimes)
    for epoch in (0, 1):
        cells = RN.mixture_cells("MXR3_K256", "poisson", PARENTS, pos, epoch)
        for p, c in zip(PARENTS, cells):
            assert np.array_equal(c, np.flatnonzero(VM.mixture_mask("MXR3_K256", "poisson", p, pos[p], epoch, n=128)[0].ravel()))
    first = RN.training_cells("MXR3_K256", "poisson", PARENTS, regimes)
    assert all(np.array_equal(a, b) for a, b in zip(first, RN.mixture_cells("MXR3_K256", "poisson", PARENTS, pos, 0)))


# ---------------------------------------------------------------------------------------------------------------- numerics
def test_projection_identities(torch1):
    torch = torch1
    g = torch.Generator().manual_seed(0)
    basis = torch.randn(5, 300, dtype=torch.float64, generator=g)
    c = torch.randn(5, dtype=torch.float64, generator=g)
    u = c @ basis
    idx = torch.arange(0, 300, 3)
    assert torch.allclose(RN.project(basis[:, idx], u[idx], 1e-12), c, atol=1e-8)          # exact span member, tiny ridge
    perm = torch.randperm(len(idx), generator=g)
    ref = RN.project(basis[:, idx], u[idx], 1e-4)
    assert torch.allclose(RN.project(basis[:, idx[perm]], u[idx[perm]], 1e-4), ref, atol=1e-12)    # point order does not matter
    dup = torch.cat([idx, idx])                                                                  # K-normalised: every point twice
    assert torch.allclose(RN.project(basis[:, dup], u[dup], 1e-3), RN.project(basis[:, idx], u[idx], 1e-3), atol=1e-12)
    U = torch.randn(4, 300, dtype=torch.float64, generator=g)
    one = torch.stack([RN.project(basis[:, idx], U[k, idx], 1e-3) for k in range(4)])
    assert torch.allclose(RN.project(basis[:, idx], U[:, idx], 1e-3), one, atol=1e-12)            # one point set, many realisations
    assert torch.allclose(RN.project(torch.stack([basis[:, idx]] * 4), U[:, idx], 1e-3), one, atol=1e-12)   # a batch of clouds
    assert float(RN.project(basis[:, idx], u[idx], 1e6).abs().max()) < 1e-4                      # the ridge shrinks to zero


def test_coefficients_read_supplied_values_only_and_the_noise_order(torch1):
    torch = torch1
    rng = np.random.default_rng(1)
    basis = torch.as_tensor(rng.normal(size=(4, 64)))
    X = rng.normal(size=(5, 64)).astype(np.float32)
    cells = [np.sort(rng.choice(64, 20, replace=False)) for _ in range(5)]
    a = RN.coefficients_fixed(basis, X, cells, 1e-3)
    assert a.dtype == torch.float32 and tuple(a.shape) == (5, 4)
    mut = X.copy()
    for i, c in enumerate(cells):
        mut[i, np.setdiff1d(np.arange(64), c)] = 1e6
    assert torch.equal(a, RN.coefficients_fixed(basis, mut, cells, 1e-3))                        # hidden values never enter
    obs = RN.observed_only(X, cells)
    assert np.isnan(obs).sum() == 5 * 44 and torch.equal(a, RN.coefficients_any(basis, obs, cells, 1e-3))
    mixed = cells[:3] + [c[:12] for c in cells[3:]]
    am = RN.coefficients_any(basis, X, mixed, 1e-3)                                              # grouped by K, record order kept
    assert torch.allclose(am[3], RN.coefficients_fixed(basis, X[3:4], [mixed[3]], 1e-3)[0], rtol=0, atol=1e-6)
    assert torch.allclose(am[0], a[0], rtol=0, atol=1e-6)
    with pytest.raises(ValueError):
        RN.coefficients_fixed(basis, X, mixed, 1e-3)                                             # unequal K inside a batch
    nz = RN.noise_draws("poisson", [f"r{i}" for i in range(5)], "U256", 0.01, 2.0, [len(c) for c in cells])
    assert RN.noise_draws is N.rino_noise_draws and nz[0].dtype == np.float64
    I = torch.as_tensor(np.stack(cells))  # noqa: E741
    u = torch.as_tensor(X, dtype=torch.float64).gather(1, I) + torch.as_tensor(np.stack(nz), dtype=torch.float64)
    ref = RN.project(basis[:, I].permute(1, 0, 2), u, 1e-3).float()                              # float64 draw after the upcast
    assert torch.equal(RN.coefficients_fixed(basis, X, cells, 1e-3, noise=nz), ref)


def test_dictionary_atoms_and_resolution_independence(torch1):
    torch = torch1
    a, b = RN.make_atom(2, 16, 2, 10.0, 5), RN.make_atom(2, 16, 2, 10.0, 5)
    x = torch.as_tensor(RN.grid_coords(8))
    assert torch.equal(a(x), b(x)) and not torch.equal(a(x), RN.make_atom(2, 16, 2, 10.0, 6)(x))
    assert torch.equal(a.linears[0].bias, torch.zeros(16)) and float(a.linears[0].weight.abs().max()) <= 10.0 * 3.0 ** 0.5
    dic = RN.Dictionary(RN.grid_coords(8), "cpu")
    for s in (1, 2, 3):
        dic.add(RN.make_atom(2, 16, 3, 20.0, s))
    assert tuple(dic.basis.shape) == (3, 64) and dic.basis.dtype == torch.float64
    assert torch.allclose(dic.basis.pow(2).mean(1), torch.ones(3, dtype=torch.float64), atol=1e-12)    # unit mean square
    assert torch.equal(dic.evaluate(RN.grid_coords(8)), dic.basis)                                   # same points: the stored basis
    for k, atom in enumerate(dic.atoms):
        assert torch.equal(RN.atom_values(atom, dic.coords), dic.basis[k])                         # atom_values = Dictionary.add
    assert tuple(dic.evaluate(RN.grid_coords(4)).shape) == (3, 16)                                  # off-grid query


def test_growth_and_map_training_are_deterministic_on_a_tiny_grid(torch1):
    torch = torch1
    rng = np.random.default_rng(2)
    coords = RN.grid_coords(8)
    X = torch.as_tensor(rng.normal(size=(12, 64)))
    rec = {"hidden": 8, "layers": 2, "omega0": 5.0, "lam": 1e-5}
    g1 = RN.grow_dictionary(X, coords, 3, rec, 11, "cpu", None, steps=20, batch=8)
    g2 = RN.grow_dictionary(X, coords, 3, rec, 11, "cpu", None, steps=20, batch=8)
    assert torch.equal(g1["dictionary"].basis, g2["dictionary"].basis) and tuple(g1["dictionary"].basis.shape) == (3, 64)
    assert [h["atoms"] for h in g1["hist"]] == [3] and 0.0 < g1["hist"][0]["train_recon_rel_l2"] <= 1.0
    basis = g1["dictionary"].basis
    tr = {"X": rng.normal(size=(12, 64)).astype(np.float32), "parents": [f"syn/p{k:02d}" for k in range(12)], "regimes": ["low", "medium", "high"] * 4}
    m1 = RN.train_map(basis, tr, "U16", "poisson", {"lam": 1e-5}, 1101, "cpu", None, 3, n=8)
    m2 = RN.fit_map(basis, tr, "U16", "poisson", {"atoms": 3, "omega0": 5.0, "hidden": 8, "layers": 2, "lam": 1e-5}, 1101, epochs=3)
    for p1, p2 in zip(m1["model"].state_dict().values(), m2["model"].state_dict().values()):
        assert torch.equal(p1, p2)
    assert m1["history"] == m2["history"] and len(m1["history"]) == 3 and m2["grid"] == 8 and m2["reproduction_class"] == "T4"
    assert m1["params"] == 3 * 100 + 100 + 2 * (100 * 100 + 100) + 100 * 3 + 3
    model = RN.model_from_fit(g1["dictionary"], m2, pde="poisson", protocol="U16")
    assert model.labels()["evaluation_status"] == "new, not evaluated" and model.labels()["cohort"] is None
    for pop in ("test", "validation", "confirm"):
        with pytest.raises(B.PopulationError):
            RN.fit_map(basis, tr, "U16", "poisson", {"lam": 1e-5}, 1101, epochs=1, population=pop)
    fd = RN.fit_dictionary_v1(rng.normal(size=(12, 64)), 5.0, q_max=2, n=8)
    assert tuple(fd["dictionary"].basis.shape) == (2, 64) and fd["labels"]["evaluation_status"] == "new, not evaluated"


def test_d2_growth_resumes_exactly_and_loads_bit_for_bit(torch1, tmp_path):
    torch = torch1
    X = np.random.default_rng(3).normal(size=(12, 64)).astype(np.float32)
    coords = RN.grid_coords(8)
    for batch in (0, 6):
        cfg = {"hidden": 8, "layers": 3, "omega0": 10.0, "steps": 30, "lr": 1e-3, "schedule": "cosine", "batch": batch, "lr_min_ratio": 0.01}
        one = RN.d2_grow(X, coords, 4, cfg, 1101)
        ck = tmp_path / f"d2_{batch}.pt"
        RN.d2_grow(X, coords, 2, cfg, 1101, ckpt=ck)
        resumed = RN.d2_grow(X, coords, 4, cfg, 1101, ckpt=ck)
        assert torch.allclose(one["basis"], resumed["basis"], rtol=0, atol=1e-12)                  # per-atom seeds (rex test tolerance)
        assert len(one["atom_log"]) == 4 and len(one["atom_log"][0]["loss_by_tenth"]) == 10 and one["hist"][-1]["atoms"] == 4
        dic, info = RS.load_dictionary(ck, 4)
        assert torch.equal(dic.basis, RS.basis_from_d2_file(ck, 4))                                 # Dictionary.add = atom_values
        assert torch.allclose(dic.basis, one["basis"], rtol=0, atol=1e-6)
        assert (info["grid"], info["hidden"], info["layers"], info["omega0"]) == (8, 8, 3, 10.0) and info["format"].startswith("d2_grow")
        with pytest.raises(RuntimeError):                                                           # another configuration never continues
            RN.d2_grow(X, coords, 4, dict(cfg, hidden=16), 1101, ckpt=ck)
    fd = RN.fit_dictionary(X, RN.DictionaryCandidate("tiny", 8, 3, 10.0, 30, 1e-3, "cosine", 0, 0.01), n=8, q_max=2)
    assert fd["labels"]["evaluation_status"] == "new, not evaluated" and fd["reproduction_class"] == "T4" and fd["candidate"] == "tiny"
    with pytest.raises(B.PopulationError):
        RN.fit_dictionary(X, "c6_deep_w10", population="validation")
    with pytest.raises(ValueError):
        RN.fit_dictionary(X, "v1_stored", n=8)


def test_coefficient_map_size(torch1):
    torch = torch1
    m = RN.CoefficientMap(64)
    assert sum(p.numel() for p in m.parameters()) == 49600                  # 64-128-128-128-64, the r5 record 'params' of the R1 maps
    assert list(m.state_dict()) == ["0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias", "6.weight", "6.bias"]
    assert tuple(m(torch.zeros(3, 64)).shape) == (3, 64) and RN.CoefficientMap(4)[0].out_features == 100


def test_scorer_rejects_nonfinite_like_the_campaign():
    t = np.ones((2, 4), dtype=np.float32)
    p = np.ones((2, 4))
    p[1, 2] = np.nan
    with pytest.raises(ValueError):
        RN.per_record_rel_l2(p, t)
    out, st = RS._score_block(p, t)
    assert out[0] == 0.0 and np.isnan(out[1]) and st["n_nonfinite"] == 1                    # kept, never dropped
    j, h = RN.per_record_rel_l2(np.full((2, 4), 2.0), t)
    assert np.allclose(j, 1.0) and h is None


# ---------------------------------------------------------------------------------------------------------------- choices and diagnostics
def test_selection_rules_and_choices_read_validation_only():
    assert RN.develop_score({"U256": 0.2}, {"U256": 0.3, "C256": 0.5, "L256": 0.6}) == pytest.approx(0.4)
    assert RN.choose_v1_recipe({"R2": 0.4, "R1": 0.4, "R3": 0.5}) == "R1"                     # ties by recipe name
    assert RN.choose_v1_recipe({"R1": 0.4105, "R2": 0.4748, "R3": 0.6272, "R4": 0.5735}) == "R1"   # PR development scores
    assert RN.cell_name(64, 1e-5) == "q064_lam1e-05"
    t = {RN.cell_name(q, lam): {"q": q, "lam": lam, "s1": q / 100 + lam} for q in RN.R6_Q for lam in RN.R6_LAM}
    s = RN.r6_shortlist(t)
    assert s[:4] == ["q016_lam1e-05", "q016_lam1e-04", "q016_lam1e-03", "q032_lam1e-05"] and s[4] == "q064_lam1e-05" and len(s) == 5
    assert RN.r6_final_score({"U256": 0.2}, {"U256": 0.3, "C256": None, "L256": 0.6}) is None
    table = {"a": {"q": 32, "lam": 1e-4}, "b": {"q": 16, "lam": 1e-3}}
    assert RN.r6_choose({"a": 0.4, "b": 0.4}, table) == "b" and RN.r6_choose({"a": None}, table) is None
    assert RN.d2_choose({"c4_deep": 0.09, "c3_wide": 0.09, "c1_long": 0.1}) == "c3_wide" and RN.d2_choose({"c3_wide": float("nan")}) is None
    rules = RN.selection_rules("darcy_medium")
    assert all(r.population == "validation" for r in rules.values()) and rules["rule:rino_v2_dictionary"].candidates[0] == "c0_v1"
    picked = B.select(rules["rule:rino_v1_develop"], {"R1": 0.41, "R2": 0.47, "R3": 0.63, "R4": 0.57}, population="validation")
    assert picked["selected"] == "R1"
    with pytest.raises(B.PopulationError):
        B.select(rules["rule:rino_v1_develop"], {"R1": 0.4, "R2": 0.5, "R3": 0.6, "R4": 0.7}, population="test")


def test_diagnostics_are_privileged_and_validation_only(torch1):
    torch = torch1
    rng = np.random.default_rng(4)
    Q_, _ = np.linalg.qr(rng.normal(size=(64, 4)))
    basis = torch.as_tensor(Q_.T.copy() * 8.0)                                      # unit mean-square rows
    X = rng.normal(size=(6, 4)) @ basis.numpy()
    fl = RN.projection_floor(basis, X, 1e-12)
    assert fl["key"] == "diag:rino_projection_floor" and fl["method_status"] == "privileged_diagnostic" and fl["mean"] < 1e-8
    for pop in ("test", "train", "confirm", "ood"):
        with pytest.raises(B.PopulationError):
            RN.projection_floor(basis, X, 1e-5, population=pop)
    pod = RN.pod_floor(rng.normal(size=(40, 64)), X, q_list=(4,))
    assert pod["method_status"] == "privileged_diagnostic" and pod["errors"][4].shape == (6,)
    with pytest.raises(B.PopulationError):
        RN.pod_floor(rng.normal(size=(40, 64)), X, population="test")
    cells = [np.arange(64)] * 3
    w = RN.solve_wellposedness(basis, cells, 1e-5, every=1)
    assert w["full_rank_share"] == 1.0 and w["overdetermined_share"] == 1.0 and w["lambda_min_G"]["median"] == pytest.approx(1.0)
    c = torch.as_tensor(rng.normal(size=(6, 4)))
    comp = RN.ledger_components(basis, c.numpy() @ basis.numpy(), c, c, c)
    assert np.allclose(comp["e_proj"], 0.0, atol=1e-12) and np.allclose(comp["e_map"], 0.0) and np.allclose(comp["e_final"], 0.0, atol=1e-12)
    assert RN.limiting_term({"e_final": 0.06, "e_proj": 0.05, "e_map": 0.03, "e_coef": 0.03})["limit"] == "dictionary floor"
    assert RN.limiting_term({"e_final": 0.2, "e_proj": 0.1, "e_map": 0.17, "e_coef": 0.04})["limit"] == "map"
    assert RN.mean_rel([0.1, float("nan"), 0.3]) == pytest.approx(0.2)


# ---------------------------------------------------------------------------------------------------------------- predictor and model
def test_predictor_is_target_free_labelled_and_grid_aware(torch1):
    torch = torch1
    model = _toy_model(torch, n=8, q=3)
    rng = np.random.default_rng(5)
    vals = rng.normal(size=(3, 8, 8, 1)).astype(np.float32)
    avail = np.zeros((3, 8, 8), dtype=bool)
    flat = avail.reshape(3, -1)
    for i in range(3):
        flat[i, rng.choice(64, 16, replace=False)] = True
    inp = B.FieldInputs(values=vals, available=avail, ids=["a", "b", "c"], pde="poisson")
    pred = B.predict(RN.predictor(model), inp)
    assert pred.values.shape == (3, 8, 8, 1) and pred.values.dtype == np.float32 and pred.provenance["reference_used"] is False
    card = pred.predictor
    assert card["method_status"] == "labelled_adaptation" and tuple(card["permissions"]) == RN.PERMISSIONS
    assert card["display_name"] == RN.DISPLAY_NAME_V2 and card["evaluation_status"] == "new, not evaluated" and card["cohort"] is None
    X = np.where(avail, vals[..., 0], np.nan).reshape(3, 64).astype(np.float32)
    direct = model.predict_cells(X, [np.flatnonzero(a.ravel()) for a in avail])
    assert direct.dtype == np.float64 and np.array_equal(pred.values.reshape(3, 64), direct.astype(np.float32))
    vals2 = vals.copy()
    vals2[~avail] = 1e6
    pred2 = B.predict(RN.predictor(model), B.FieldInputs(values=vals2, available=avail, ids=["a", "b", "c"], pde="poisson"))
    assert np.array_equal(pred.values, pred2.values)                                       # hidden values never enter
    bad = X.copy()
    bad[0, np.flatnonzero(avail[0].ravel())[0]] = np.nan
    with pytest.raises(B.BenchContractError):
        model.predict_cells(bad, [np.flatnonzero(a.ravel()) for a in avail])               # a non-finite coefficient stops the call
    inp4 = B.FieldInputs(values=vals[:, :4, :4], available=np.ones((3, 4, 4), dtype=bool), ids=["a", "b", "c"], pde="poisson")
    with pytest.raises(B.BenchContractError):
        B.predict(RN.predictor(model), inp4)                                               # another grid is refused ...
    p4 = B.predict(RN.predictor(model, grid=4), inp4)                                      # ... unless asked for: new, not evaluated
    assert p4.values.shape == (3, 4, 4, 1) and p4.predictor["evaluation_status"] == "new, not evaluated"
    assert model.on_grid(4).provenance["resampled"]["to_grid"] == 4 and model.on_grid(8) is model
    fc = B.FieldInputs(values=vals, available=avail, ids=["a", "b", "c"], pde="poisson", task="forecast", horizon=3)
    with pytest.raises(B.BenchContractError):
        B.predict(RN.predictor(model), fc)                                                 # static recovery only


def test_store_loaders_round_trip_and_refuse_mismatches(torch1, tmp_path):
    torch = torch1
    root = tmp_path / "results"
    base = root / "rev_rino_v1" / "poisson_rough"
    (base / "final").mkdir(parents=True)
    atoms = [RN.make_atom(2, 100, 2, 20.0, s) for s in range(3)]
    torch.save({"atoms": [a.state_dict() for a in atoms], "hist": [], "rng": torch.get_rng_state(), "recipe": RN.growth_recipe(20.0), "seed": 1101},
               base / "dictionary_s1101_w20.pt")
    torch.manual_seed(0)
    m = RN.CoefficientMap(3)
    rec = {"atoms": 3, "omega0": 20.0, "hidden": 100, "layers": 2, "lam": 1e-5}
    mp = {"model": m.state_dict(), "am": torch.zeros(3), "asd": torch.ones(3), "gm": torch.zeros(3), "gs": torch.ones(3), "recipe": rec,
          "dictionary": "dictionary_s1101_w20.pt", "history": [0.5], "params": 20903}
    torch.save(mp, base / "final" / "poisson_rough__RINO__U256__s1101.pt")
    torch.save(dict(mp, dictionary="dictionary_s1101_w35.pt"), base / "final" / "poisson_rough__RINO__C256__s1101.pt")
    model = RS.stored_v1(root, "poisson_rough", "U256", 1101)
    ref = RN.Dictionary(RN.grid_coords(), "cpu")
    for a in atoms:
        ref.add(a)
    assert torch.equal(model.basis, ref.basis) and (model.q, model.grid, model.lam, model.version) == (3, 128, 1e-5, "v1")
    assert model.labels()["cohort"] == "rev" and model.labels()["evaluation_status"] == RN.STORED_STATUS
    assert model.provenance["audit_match"]["poisson_rough/final/poisson_rough__RINO__U256__s1101.pt"] is False   # not the audited file
    assert len(model.provenance["map"]["sha256"]) == 64
    with pytest.raises(B.BenchContractError):
        RS.stored_v1(root, "poisson_rough", "C256", 1101)                                   # names another dictionary
    with pytest.raises(ValueError):
        RS.load_dictionary(base / "dictionary_s1101_w20.pt", 5)                            # fewer atoms than asked
    torch.save({"atoms": []}, tmp_path / "odd.pt")
    with pytest.raises(B.BenchContractError):
        RS.load_dictionary(tmp_path / "odd.pt", 1)                                         # unknown layout
    # x5B layout: the map records its dictionary file (absolute cluster path + sha256), relocated below the given root
    rex = tmp_path / "rex_results"
    d2 = rex / "stageA_rino" / "d2" / "poisson_rough" / "v2" / "final"
    fin = rex / "stageA_rino" / "x5b" / "v2" / "final"
    d2.mkdir(parents=True)
    fin.mkdir(parents=True)
    cfg = {"hidden": 8, "layers": 3, "omega0": 10.0, "steps": 10, "lr": 1e-3, "schedule": "cosine", "batch": 0, "lr_min_ratio": 0.01}
    dpath = d2 / "dictionary_tiny_s1101.pt"
    RN.d2_grow(np.random.default_rng(6).normal(size=(12, 64)).astype(np.float32), RN.grid_coords(8), 2, cfg, 1101, ckpt=dpath)
    recorded = "/lustre/cluster/scratch/someone/pdeobs-expansion-20261110/rex/results/stageA_rino/d2/poisson_rough/v2/final/dictionary_tiny_s1101.pt"
    rec2 = {"omega0": 10.0, "hidden": 8, "layers": 3, "dictionary": "x5v2:tiny", "atoms": 2, "lam": 1e-5}
    tid = RN.x5b_tid("poisson_rough", "U256", 1101)
    torch.manual_seed(1)
    m2 = RN.CoefficientMap(2)
    good = {"model": m2.state_dict(), "am": torch.zeros(2), "asd": torch.ones(2), "gm": torch.zeros(2), "gs": torch.ones(2), "recipe": rec2,
            "dictionary": {"path": recorded, "bytes": dpath.stat().st_size, "sha256": RS.sha256_file(dpath)}, "history": [], "params": 1}
    torch.save(good, fin / (tid + ".pt"))
    mx = RS.stored_x5b(rex, "poisson_rough", "U256", 1101)
    assert mx.grid == 8 and mx.version == "v2" and mx.q == 2
    assert mx.labels()["evaluation_status"] == "new, not evaluated" and mx.labels()["cohort"] is None       # off the 128 grid
    tid2 = RN.x5b_tid("poisson_rough", "C256", 1101)
    torch.save(dict(good, dictionary=dict(good["dictionary"], sha256="0" * 64)), fin / (tid2 + ".pt"))
    with pytest.raises(B.BenchContractError):
        RS.stored_x5b(rex, "poisson_rough", "C256", 1101)                                  # the dictionary changed after training
    (fin / ("reuse_%s.json" % RN.x5b_tid("poisson_rough", "L256", 1101))).write_text("{}", encoding="utf-8")
    with pytest.raises(B.BenchContractError):
        RS.stored_x5b(rex, "poisson_rough", "L256", 1101)                                  # a reuse note: rev_rino_v1 is the source


# ---------------------------------------------------------------------------------------------------------------- per-record readers
def test_per_record_reader_on_tiny_synthetic_files(tmp_path):
    ids = ["rev8k-v2/poisson/low/03300/ell0025", "rev8k-v2/poisson/medium/03301/ell0025"]
    regs = ["low", "medium"]
    tid = "poisson_rough__RINO__U256__s1101"
    f1 = tmp_path / f"per_record_{tid}.csv.gz"

    def value(v, lev, sid):
        return float("nan") if (v == "C256" and lev is None and sid == ids[1]) else 0.25
    _write_rows(f1, COLUMNS, _campaign_rows(tid, ids, regs, value))
    t = RS.read_per_record(f1, expect_records=2)
    assert len(t) == 60 and t.source["complete"] and t.source["blocks"] == 30 and t.source["n_nonfinite"] == 1
    lab = t.labels()
    assert lab["cohort"] == ["rev"] and lab["method"] == ["rino_v1"] and lab["method_status"] == ["labelled_adaptation"]
    assert lab["permissions"] == [("P-STAT", "P-FULLFIELD-TRAIN")] and lab["part"] == ["test"]
    row = t.filter(view="U256__noise0.01").rows[0]
    assert (row["policy"], row["seed"], row["dataset"]) == ("specialist:U256", 1101, "v2:poisson_ell0025_ref128")
    assert (row["regime"], row["metric"], row["sample_id"]) == ("low", "rel_l2", ids[0])
    failed = [r for r in t.rows if r["status"] == "failed"]
    assert len(failed) == 1 and failed[0]["view"] == "C256" and np.isnan(failed[0]["value"])     # kept, never dropped
    assert t.filter(view="GJ3_K256_r2").values() == {ids[0]: 0.25, ids[1]: 0.25}
    tid2 = "x5v2__darcy__ell009__RINO__MXR3_K256__s1102"
    f2 = tmp_path / f"per_record_{tid2}.csv.gz"
    _write_rows(f2, COLUMNS, _campaign_rows(tid2, ids, regs))
    t2 = RS.read_per_record(f2)
    assert t2.labels()["cohort"] == ["x5"] and t2.labels()["method"] == ["rino_v2"]
    assert t2.rows[0]["policy"] == "mixture:MXR3_K256" and t2.rows[0]["dataset"] == "v2:darcy_ell009_ref128" and t2.rows[0]["seed"] == 1102

    def bad(name, header, rows, **kw):
        p = tmp_path / "bad" / name
        p.parent.mkdir(exist_ok=True)
        if p.exists():
            p.unlink()
        _write_rows(p, header, rows)
        with pytest.raises(ValueError):
            RS.read_per_record(p, **kw)
    good = _campaign_rows(tid, ids, regs)
    bad(f"per_record_{tid}.csv.gz", COLUMNS[:5], [r[:5] for r in good])                       # unknown header
    bad("per_record_poisson_smooth__RINO__U256__s1101.csv.gz", COLUMNS, good)                  # unknown run id layout
    bad(f"per_record_{tid}.csv.gz", COLUMNS, good + [["poisson_rough__RINO__C256__s1101"] + good[0][1:]])   # a row of another run
    bad(f"per_record_{tid}.csv.gz", COLUMNS, good + [good[0]])                                 # repeated record
    bad(f"per_record_{tid}.csv.gz", COLUMNS, good + [[tid, "U512", "", "x", "low", 0.1]])     # unknown view
    bad(f"per_record_{tid}.csv.gz", COLUMNS, good + [[tid, "GJ1_K256_r0", 0.01, "x", "low", 0.1]])   # noise on a jitter view
    bad(f"per_record_{tid}.csv.gz", COLUMNS, good + [[tid, "U256", 0.02, "x", "low", 0.1]])   # unknown noise level
    bad(f"per_record_{tid}.csv.gz", COLUMNS, [r[:4] + ["extreme"] + r[5:] for r in good])     # unknown regime
    partial = [r for r in good if r[1] != "GJ3_K256_r2"]
    bad(f"per_record_{tid}.csv.gz", COLUMNS, partial)                                          # a missing block
    p = tmp_path / "bad" / f"per_record_{tid}.csv.gz"
    assert RS.read_per_record(p, require_complete=False).source["missing_blocks"] == ["GJ3_K256_r2"]
    with pytest.raises(ValueError):
        RS.task_info("poisson_rough__FNO__U256__s1101")
    assert RS.task_info(tid2)["setting"] == "DM"


# ---------------------------------------------------------------------------------------------------------------- replay and receipt
def test_replay_and_receipt_on_a_synthetic_stored_configuration(torch1, tmp_path):
    torch = torch1
    tid = "poisson_rough__RINO__U256__s1101"
    model = _toy_model(torch, n=128, q=4, version="v1", run_id=tid, stored=True, dataset="poisson_rough")
    rng = np.random.default_rng(7)
    ids = [f"rev8k-v2/poisson/{g}/{3300 + k:05d}/ell0025" for k, g in enumerate(("low", "medium", "high", "low"))]
    parents = [i.rsplit("/", 1)[0] for i in ids]
    regimes = [i.split("/")[2] for i in ids]
    X = (rng.normal(size=(4, 4)) @ model.basis.numpy() + 0.05 * rng.normal(size=(4, 128 * 128))).astype(np.float32)
    test = {"ids": ids, "parents": parents, "regimes": regimes, "X": X}
    rep = RS.replay_config(model, test, s_train=1.3)
    assert list(rep["blocks"]) == list(RS.BLOCK_LABELS) and all(len(v) == 4 and np.isfinite(v).all() for v in rep["blocks"].values())
    cells = RN.layout_cells("C256", "poisson", parents)
    direct = RN.per_record_rel_l2(RN.predict(model.net, model.basis, RN.coefficients_any(model.basis, RN.observed_only(X, cells), cells, 1e-5)), X)[0]
    assert np.array_equal(rep["blocks"]["C256"], direct)                                     # the ported loop, record by record
    nz = RN.noise_draws("poisson", ids, "L1024", 0.05, 1.3, [1024] * 4)
    cl = RN.layout_cells("L1024", "poisson", parents)
    noisy = RN.per_record_rel_l2(RN.predict(model.net, model.basis, RN.coefficients_fixed(model.basis, RN.observed_only(X, cl), cl, 1e-5, noise=nz)), X)[0]
    assert np.array_equal(rep["blocks"]["L1024__noise0.05"], noisy)
    assert rep["labels"]["cohort"] == "rev" and rep["block_keys"]["L1024__noise0.05"] == ("L1024", 0.05)
    f = tmp_path / "stored" / f"per_record_{tid}.csv.gz"
    assert RS.write_per_record(f, rep) == 120
    with pytest.raises(FileExistsError):
        RS.write_per_record(f, rep)
    stored = RS.read_per_record(f, expect_records=4)
    rec = RS.compare_with_stored(rep, stored)
    assert rec["pass"] and rec["bitwise"] and rec["blocks_compared"] == 30 and rec["max_abs_diff"] == 0.0 and rec["class"] == "T2"
    moved = B.PerRecordTable(rows=[dict(r, value=r["value"] + 1e-3) if (r["view"] == "L256" and r["sample_id"] == ids[2]) else r for r in stored.rows])
    neg = RS.compare_with_stored(rep, moved)                                                  # negative control: a perturbed stored value
    assert not neg["pass"] and not neg["blocks"]["L256"]["pass"] and neg["blocks"]["U256"]["pass"]
    assert neg["blocks"]["L256"]["max_abs_diff"] == pytest.approx(1e-3, rel=1e-6)
    short = B.PerRecordTable(rows=[r for r in stored.rows if not (r["view"] == "G256" and r["sample_id"] == ids[0])])
    miss = RS.compare_with_stored(rep, short)
    assert not miss["pass"] and miss["blocks"]["G256"]["missing"] == 1
    tbl = RS.replay_table(rep)
    assert len(tbl) == 120 and tbl.labels()["method_status"] == ["labelled_adaptation"] and tbl.source["kind"] == "replay"
    plan = RS.r08_plan(["poisson_rough__RINO__U256__s1101", "darcy_rough__RINO__C256__s1102"], [RN.x5b_tid("darcy_medium", "U256", 1101)],
                       n_full={"rev": 1, "x5": 0})
    assert len(plan["full"]) == 1 and len(plan["one_block"]) == 2 and all(len(p["blocks"]) == 1 for p in plan["one_block"])
    assert RS.r08_plan(["a", "b"], [], n_full={"rev": 1})["full"] == RS.r08_plan(["b", "a"], [], n_full={"rev": 1})["full"]   # identity order


def test_rpb_grid_results_are_labelled_new_not_evaluated(torch1):
    torch = torch1
    model = _toy_model(torch, n=64, q=3, version="v2", stored=True, dataset="rpb:poisson_rpb_ref128")
    rng = np.random.default_rng(8)
    ids = [f"rpb/poisson/low/{k:04d}" for k in range(3)]
    test = {"ids": ids, "parents": ids, "regimes": ["low"] * 3, "X": rng.normal(size=(3, 64 * 64)).astype(np.float32)}
    rep = RS.replay_config(model, test, s_train=1.0)
    views = RN.rino_views("poisson", 64)
    assert set(rep["blocks"]) == set(views["clean"] + views["jitter"] + ["%s__noise%s" % (v, lev) for v, lev in views["noise"]])
    assert rep["labels"]["evaluation_status"] == "new, not evaluated" and rep["labels"]["cohort"] is None
    assert all(r["cohort"] is None for r in RS.replay_table(rep).rows)
    assert RN.predictor(model).card["evaluation_status"] == "new, not evaluated"


# ---------------------------------------------------------------------------------------------------------------- campaign fixtures
def _bundle(name):
    try:
        return CB.from_env(name, allow_tree_pdeobs=True)
    except CB.BundleMissing as exc:
        pytest.skip(str(exc))


_PRE = ("(T := __import__('torch')), T.set_num_threads(1), (R := __import__('reb.rino', fromlist=['_'])), "
        "(C := __import__('reb.common', fromlist=['_'])), ")
_PRE_REX = _PRE + "(Q := __import__('rex.rino_qual', fromlist=['_'])), "


def _campaign(b, body, *, rex=False, **names):
    """Evaluate ``body`` in the campaign process: T = torch (1 thread), R = reb.rino, C = reb.common, Q = rex.rino_qual."""
    return CB.call(b, "builtins:eval", "(" + (_PRE_REX if rex else _PRE) + body + ")[-1]", names).value


def test_fixture_ported_sources_are_the_deployed_ones():
    """T0: the deployed reb / rex modules are the local copies this port was made from (RN.SOURCES). A failure flags a version
    gap between the port and the deployed bundle (re-check the ported functions), not by itself a port error."""
    b = _bundle("rex")
    got = _campaign(b, "{k: __import__('hashlib').sha256(open(m.__file__, 'rb').read()).hexdigest() for k, m in "
                       "(('reb/rino.py', R), ('reb/common.py', C), ('rex/rino_qual.py', Q))}", rex=True)
    assert got == dict(RN.SOURCES), {k: (got.get(k), v) for k, v in RN.SOURCES.items() if got.get(k) != v}


def test_fixture_reb_constants_layouts_noise_and_scorer():
    b = _bundle("reb")
    views = list(RN.TEST_VIEWS + RN.JITTER_VIEWS)
    ids = [p + "/ell0025" for p in PARENTS]
    rng = np.random.default_rng(12)
    t = rng.normal(size=(5, 30)).astype(np.float32)
    p = rng.normal(size=(5, 30))
    got = _campaign(b, "dict(recipes=R.RECIPES, consts=[R.DICT_MAX, R.ATOM_STEPS, R.ATOM_LR, R.PROJ_EVERY, R.BATCH_REAL, R.MAP_EPOCHS, R.MAP_BATCH, "
                       "R.MAP_LR], views=[R.TEST_VIEWS, R.TRAIN_PROTOCOLS, R.JITTER_VIEWS, R.NOISE_LEVELS], datasets=R.DATASETS, seeds=C.FORMAL_SEEDS, "
                       "eps=C.EPS, grids={n: R.grid_coords(n) for n in (128, 64, 16)}, cells={v: R.layout_cells(v, 'poisson', parents) for v in views}, "
                       "noise=R.noise_draws('poisson', ids, 'C256', 0.05, 1.7, [5, 9, 3, 1, 7, 2]), "
                       "h=R.h64('p7_test_noise', 'poisson', ids[0], 'U256', 0.01), score=C.per_record_rel_l2(p, t)[0])",
                    parents=PARENTS, views=views, ids=ids, p=p, t=t)
    assert got["recipes"] == {k: r.to_dict() for k, r in RN.RECIPES_V1.items()}
    assert got["consts"] == [RN.DICT_MAX, RN.ATOM_STEPS, RN.ATOM_LR, RN.PROJ_EVERY, RN.BATCH_REAL, RN.MAP_EPOCHS, RN.MAP_BATCH, RN.MAP_LR]
    assert got["views"] == [tuple(RN.TEST_VIEWS), RN.TRAIN_PROTOCOLS, tuple(RN.JITTER_VIEWS), tuple(RN.NOISE_LEVELS)]
    assert got["datasets"] == dict(RN.DATASETS_V1) and tuple(got["seeds"]) == RN.FORMAL_SEEDS and got["eps"] == RN.EPS
    for n, g in got["grids"].items():
        assert g.dtype == np.float32 and np.array_equal(g, RN.grid_coords(n))
    for v, cl in got["cells"].items():
        mine = RN.layout_cells(v, "poisson", PARENTS)
        assert len(cl) == len(mine) and all(np.array_equal(x, y) for x, y in zip(cl, mine)), v
    mine = RN.noise_draws("poisson", ids, "C256", 0.05, 1.7, [5, 9, 3, 1, 7, 2])
    assert all(np.array_equal(x, y) for x, y in zip(got["noise"], mine)) and got["h"] == N.h64("p7_test_noise", "poisson", ids[0], "U256", 0.01)
    assert np.array_equal(got["score"], RN.per_record_rel_l2(p, t)[0])


def test_fixture_projection_coefficients_conditioning_and_decoding_equal_reb_rino(torch1):
    torch = torch1
    b = _bundle("reb")
    rng = np.random.default_rng(13)
    basis = rng.normal(size=(6, 400))
    X = rng.normal(size=(300, 400)).astype(np.float32)                          # 300 records: three batches of 128
    cells = [np.sort(rng.choice(400, 40 if i % 2 else 64, replace=False)) for i in range(300)]
    eq = [np.sort(rng.choice(400, 50, replace=False)) for _ in range(300)]
    nz = RN.noise_draws("poisson", [f"r{i}" for i in range(300)], "U256", 0.01, 2.0, [50] * 300)
    torch.manual_seed(0)
    m = RN.CoefficientMap(6)
    sd = {k: v.numpy() for k, v in m.state_dict().items()}
    am, gm = (rng.normal(size=6).astype(np.float32) for _ in range(2))
    asd, gs = (rng.uniform(0.5, 1.5, size=6).astype(np.float32) for _ in range(2))
    Bt = torch.as_tensor(basis)
    alpha = RN.coefficients_any(Bt, X, cells, 1e-5)
    got = _campaign(b, "(B_ := T.as_tensor(basis)), (M := R.CoefficientMap(6)), M.load_state_dict({k: T.as_tensor(v) for k, v in sd.items()}), "
                       "dict(single=R.project(B_[:, T.as_tensor(eq[0])], T.as_tensor(X[0, eq[0]].astype('float64')), 1e-5).numpy(), "
                       "many=R.project(B_[:, T.as_tensor(eq[0])], T.as_tensor(X[:7][:, eq[0]].astype('float64')), 1e-4).numpy(), "
                       "anyk=R.coefficients_any(B_, X, cells, 1e-5, 'cpu').numpy(), noisy=R.coefficients_fixed(B_, X, eq, 1e-3, 'cpu', noise=nz).numpy(), "
                       "cond=R.conditioning(B_, eq, 1e-5, every=7), dec=R.predict({'model': M, 'am': T.as_tensor(am), 'asd': T.as_tensor(asd), "
                       "'gm': T.as_tensor(gm), 'gs': T.as_tensor(gs)}, B_, T.as_tensor(alpha), 'cpu'))",
                    basis=basis, X=X, cells=cells, eq=eq, nz=nz, sd=sd, am=am, asd=asd, gm=gm, gs=gs, alpha=alpha.numpy())
    i0 = torch.as_tensor(eq[0])
    net = {"model": m, "am": torch.as_tensor(am), "asd": torch.as_tensor(asd), "gm": torch.as_tensor(gm), "gs": torch.as_tensor(gs)}
    mine = {"single": RN.project(Bt[:, i0], torch.as_tensor(X[0, eq[0]].astype("float64")), 1e-5).numpy(),
            "many": RN.project(Bt[:, i0], torch.as_tensor(X[:7][:, eq[0]].astype("float64")), 1e-4).numpy(), "anyk": alpha.numpy(),
            "noisy": RN.coefficients_fixed(Bt, X, eq, 1e-3, noise=nz).numpy(), "dec": RN.predict(net, Bt, alpha)}
    for k, v in mine.items():
        assert np.array_equal(got[k], v), k
    assert got["cond"] == RN.conditioning(Bt, eq, 1e-5, every=7)


def test_fixture_atoms_dictionary_and_growth_equal_reb_rino(torch1):
    torch = torch1
    b = _bundle("reb")
    X = np.random.default_rng(14).normal(size=(12, 64))
    rec = {"hidden": 8, "layers": 2, "omega0": 5.0, "lam": 1e-5}
    got = _campaign(b, "(D := R.Dictionary(R.grid_coords(8), 'cpu')), [D.add(R.make_atom(2, 16, 3, 20.0, s)) for s in (3, 4, 5)], "
                       "(G := R.grow_dictionary(T.as_tensor(X), R.grid_coords(8), 3, rec, 11, 'cpu', lambda m: None, steps=30, batch=8)), "
                       "dict(atom={k: v.numpy() for k, v in R.make_atom(2, 16, 3, 10.0, 7).state_dict().items()}, basis=D.basis.numpy(), "
                       "off=D.evaluate(R.grid_coords(4)).numpy(), grown=G['dictionary'].basis.numpy(), "
                       "hist=[[h['atoms'], h['train_recon_rel_l2']] for h in G['hist']], norm=R.normalised(T.linspace(-1.0, 2.0, 50)).numpy())",
                    X=X, rec=rec)
    dic = RN.Dictionary(RN.grid_coords(8), "cpu")
    for s in (3, 4, 5):
        dic.add(RN.make_atom(2, 16, 3, 20.0, s))
    g = RN.grow_dictionary(torch.as_tensor(X), RN.grid_coords(8), 3, rec, 11, "cpu", None, steps=30, batch=8)
    assert all(np.array_equal(got["atom"][k], v.numpy()) for k, v in RN.make_atom(2, 16, 3, 10.0, 7).state_dict().items())
    assert np.array_equal(got["basis"], dic.basis.numpy()) and np.array_equal(got["off"], dic.evaluate(RN.grid_coords(4)).numpy())
    assert np.array_equal(got["grown"], g["dictionary"].basis.numpy())
    assert got["hist"] == [[h["atoms"], h["train_recon_rel_l2"]] for h in g["hist"]]
    assert np.array_equal(got["norm"], RN.normalised(torch.linspace(-1.0, 2.0, 50)).numpy())


@pytest.mark.parametrize("proto", ["U256", "MXR3_K256"])
def test_fixture_map_training_equals_reb_rino(torch1, proto):
    torch = torch1
    b = _bundle("reb")
    rng = np.random.default_rng(15)
    basis = rng.normal(size=(4, 128 * 128))
    basis /= np.sqrt((basis ** 2).mean(1, keepdims=True))
    X = (rng.normal(size=(6, 4)) @ basis + 0.1 * rng.normal(size=(6, 128 * 128))).astype(np.float32)
    tr = {"X": X, "parents": PARENTS, "regimes": [p.split("/")[2] for p in PARENTS]}
    got = _campaign(b, "(O := R.train_map(T.as_tensor(basis), tr, proto, 'poisson', rec, 1101, 'cpu', lambda m: None, 3)), "
                       "dict(state={k: v.numpy() for k, v in O['model'].state_dict().items()}, am=O['am'].numpy(), asd=O['asd'].numpy(), "
                       "gm=O['gm'].numpy(), gs=O['gs'].numpy(), history=O['history'], params=O['params'])",
                    basis=basis, tr=tr, proto=proto, rec={"lam": 1e-5})
    mine = RN.train_map(torch.as_tensor(basis), tr, proto, "poisson", {"lam": 1e-5}, 1101, "cpu", None, 3)
    assert all(np.array_equal(got["state"][k], v.numpy()) for k, v in mine["model"].state_dict().items())
    for k in ("am", "asd", "gm", "gs"):
        assert np.array_equal(got[k], mine[k].numpy()), k
    assert got["history"] == mine["history"] and got["params"] == mine["params"]


def test_fixture_v2_constants_digests_and_label_equal_rex():
    b = _bundle("rex")
    got = _campaign(b, "dict(cands=Q.D2_CANDIDATES, keys=Q.D2_KEYS, d2=[Q.D2_SEED, Q.D2_Q_SEARCH, Q.D2_Q_MAX, Q.D2_LAM, Q.D2_PROJ_EVERY], "
                       "r6=[Q.R6_Q, Q.R6_LAM, Q.R6_SHORTLIST, Q.R6_INCUMBENT, Q.R6_SEED, Q.R6_EPOCHS], r4q=Q.R4_Q, x5=[Q.X5B_PROTOCOLS, Q.X5B_RECIPE], "
                       "setting=Q.SETTING_KEY, all=Q.ALL_DATASETS, ds=Q.DATASETS, grow=Q.GROW_LAM, dicts=Q.DICTS, rlam=Q.RECIPE_LAM, r1=Q.R1, "
                       "seeds=Q.SEEDS, protos=Q.PROTOCOLS, views=Q.VIEWS, dev=Q.DEV_VIEWS, counts=Q.STATIC_COUNTS, expected=Q.EXPECTED, "
                       "label=all(name in __import__('inspect').getsource(f) for f in (Q.step_x5b, Q.step_r7v2)))", rex=True, name=RN.DISPLAY_NAME_V2)
    assert tuple(n for n, _ in got["cands"]) == RN.D2_NAMES and tuple(got["keys"]) == RN.D2_KEYS
    for (name, cfg), c in zip(got["cands"], RN.D2_CANDIDATES):
        assert {k: cfg[k] for k in RN.D2_KEYS} == c.cfg() and (("source" in cfg) == (c.stored is not None)), name
    assert got["d2"] == [RN.D2_SEED, RN.D2_Q_SEARCH, RN.D2_Q_MAX, RN.D2_LAM, RN.D2_PROJ_EVERY]
    assert got["r6"] == [RN.R6_Q, RN.R6_LAM, RN.R6_SHORTLIST, RN.R6_INCUMBENT, RN.R6_SEED, RN.R6_EPOCHS]
    assert got["r4q"] == RN.R4_Q and got["x5"] == [RN.X5B_PROTOCOLS, RN.X5B_RECIPE]
    assert got["setting"] == dict(RN.SETTING_KEY) and got["all"] == dict(RN.DATASETS_V2) and got["ds"] == dict(RN.DATASETS_V1)
    assert got["grow"] == RN.GROW_LAM and tuple(got["dicts"]) == RN.STORED_DICTIONARIES_V1
    assert got["rlam"] == {(r.omega0, r.atoms): r.lam for r in RN.RECIPES_V1.values()} and got["r1"] == RN.RECIPES_V1["R1"].to_dict()
    assert tuple(got["seeds"]) == RN.FORMAL_SEEDS and tuple(got["protos"]) == RN.TRAIN_PROTOCOLS and tuple(got["views"]) == tuple(RN.TEST_VIEWS)
    assert tuple(got["dev"]) == RN.DEV_VIEWS and got["counts"] == dict(RN.STATIC_COUNTS)
    assert {k: got["expected"][k] for k in RS.AUDITED_V1_DIGESTS} == RS.AUDITED_V1_DIGESTS
    assert got["label"] is True


def test_fixture_v2_growth_and_dictionary_files_equal_rex(torch1, tmp_path):
    b = _bundle("rex")
    X = np.random.default_rng(16).normal(size=(12, 64)).astype(np.float32)
    for batch in (0, 6):
        cfg = {"hidden": 8, "layers": 3, "omega0": 10.0, "steps": 30, "lr": 5e-4, "schedule": "cosine", "batch": batch, "lr_min_ratio": 0.01}
        ck = tmp_path / f"d2_{batch}.pt"
        mine = RN.d2_grow(X, RN.grid_coords(8), 3, cfg, 1101, ckpt=ck)
        got = _campaign(b, "(G := Q.d2_grow(X, R.grid_coords(8), 3, cfg, 1101, 'cpu', lambda m: None)), "
                           "dict(basis=G['basis'].numpy(), atoms=[{k: v.numpy() for k, v in sd.items()} for sd in G['atoms']], "
                           "log=[[a['atom'], a['loss_by_tenth'], a['loss_over_residual_energy_by_tenth'], a['late_rel_drop']] for a in G['atom_log']], "
                           "hist=[[h['atoms'], h['train_recon_rel_l2']] for h in G['hist']], file=Q.d2_basis_from_file(path, 3).numpy(), "
                           "lr=[Q.d2_lr(cfg, i) for i in range(30)])", rex=True, X=X, cfg=cfg, path=str(ck))
        assert np.array_equal(got["basis"], mine["basis"].numpy())
        assert all(np.array_equal(got["atoms"][i][k], v.numpy()) for i, sd in enumerate(mine["atoms"]) for k, v in sd.items())
        assert got["log"] == [[a["atom"], a["loss_by_tenth"], a["loss_over_residual_energy_by_tenth"], a["late_rel_drop"]] for a in mine["atom_log"]]
        assert got["hist"] == [[h["atoms"], h["train_recon_rel_l2"]] for h in mine["hist"]]
        dic, _ = RS.load_dictionary(ck, 3)
        assert np.array_equal(got["file"], dic.basis.numpy()) and np.array_equal(got["file"], RS.basis_from_d2_file(ck, 3).numpy())
        assert got["lr"] == [RN.d2_lr(cfg, i) for i in range(30)]


def test_fixture_diagnostics_and_rules_equal_rex(torch1):
    torch = torch1
    b = _bundle("rex")
    rng = np.random.default_rng(17)
    Q_, _ = np.linalg.qr(rng.normal(size=(64, 4)))
    basis = Q_.T.copy() * 8.0
    X = rng.normal(size=(9, 64))
    cells = [np.sort(rng.choice(64, 20, replace=False)) for _ in range(9)]
    alpha, gamma, coef, cl, co = (rng.normal(size=(9, 4)) for _ in range(5))
    gs = rng.uniform(0.5, 2.0, size=4)
    Y = rng.normal(size=(30, 5)) @ rng.normal(size=(5, 40))
    mu = rng.normal(size=40)
    U, _ = np.linalg.qr(rng.normal(size=(40, 6)))
    a_tr = rng.normal(size=(50, 3))
    g_tr = a_tr @ rng.normal(size=(3, 2)) + 0.1
    torch.manual_seed(1)
    m = RN.CoefficientMap(4)
    sd = {k: v.numpy() for k, v in m.state_dict().items()}
    am, gm = (rng.normal(size=4).astype(np.float32) for _ in range(2))
    asd, gsm = (rng.uniform(0.5, 1.5, size=4).astype(np.float32) for _ in range(2))
    a32 = rng.normal(size=(9, 4)).astype(np.float32)
    table = {RN.cell_name(q, lam): {"q": q, "lam": lam, "s1": float(rng.uniform())} for q in RN.R6_Q for lam in RN.R6_LAM}
    floors = {"c1_long": 0.1, "c3_wide": 0.09, "c4_deep": 0.09, "c6_deep_w10": None}
    lim = {"e_final": 0.2, "e_proj": 0.1, "e_map": 0.17, "e_coef": 0.04}
    got = _campaign(b, "(M := R.CoefficientMap(4)), M.load_state_dict({k: T.as_tensor(v) for k, v in sd.items()}), "
                       "dict(floor=Q.projection_errors(T.as_tensor(basis), X, 1e-5), "
                       "ledger=Q.ledger_components(basis, X, alpha, gamma, coef, cl, co, gs=gs), "
                       "well=Q.solve_wellposedness(T.as_tensor(basis), cells, 1e-5, every=2), "
                       "svd=Q.randomized_svd(Y, 5, oversample=10, iters=2, seed=0), sub=Q.subspace_errors(U[:, :3], Y, mu=mu), "
                       "aug=Q.mean_augmented(mu, U, 4), lin=Q.apply_linear(Q.linear_map(a_tr, g_tr), a_tr).numpy(), "
                       "obs=Q.observed_only(X.astype('float32'), cells), "
                       "mapc=Q.map_coefficients({'model': M, 'am': T.as_tensor(am), 'asd': T.as_tensor(asd), "
                       "'gm': T.as_tensor(gm), 'gs': T.as_tensor(gsm)}, T.as_tensor(a32)).numpy(), short=Q.r6_shortlist(table), "
                       "final=Q.r6_final_score({'U256': 0.2}, {'U256': 0.3, 'C256': 0.5, 'L256': 0.6}), "
                       "choose=Q.r6_choose({'q016_lam1e-05': 0.4, 'q032_lam1e-04': 0.4}, table), d2=Q.d2_choose(floors), "
                       "cands=Q.d2_candidates_for('darcy_medium'), lim=Q.limiting_term(lim), tid=Q.x5b_tid('darcy_medium', 'MXR3_K256', 1102), "
                       "cell=Q.cell_name(64, 1e-5), meanrel=Q.mean_rel([0.1, float('nan'), 0.3]))", rex=True,
                    sd=sd, basis=basis, X=X, alpha=alpha, gamma=gamma, coef=coef, cl=cl, co=co, gs=gs, cells=cells, Y=Y, U=U, mu=mu, a_tr=a_tr, g_tr=g_tr,
                    am=am, asd=asd, gm=gm, gsm=gsm, a32=a32, table=table, floors=floors, lim=lim)
    Bt = torch.as_tensor(basis)
    assert np.array_equal(got["floor"], RN.projection_errors(Bt, X, 1e-5))
    led = RN.ledger_components(basis, X, alpha, gamma, coef, cl, co, gs=gs)
    assert set(got["ledger"]) == set(led) and all(np.array_equal(got["ledger"][k], led[k]) for k in led)
    assert got["well"] == RN.solve_wellposedness(Bt, cells, 1e-5, every=2)
    s, V = RN.randomized_svd(Y, 5, oversample=10, iters=2, seed=0)
    assert np.array_equal(got["svd"][0], s) and np.array_equal(got["svd"][1], V)
    assert np.array_equal(got["sub"], RN.subspace_errors(U[:, :3], Y, mu=mu)) and np.array_equal(got["aug"], RN.mean_augmented(mu, U, 4))
    assert np.array_equal(got["lin"], RN.apply_linear(RN.linear_map(a_tr, g_tr), a_tr).numpy())
    assert np.array_equal(got["obs"], RN.observed_only(X.astype("float32"), cells), equal_nan=True)
    net = {"model": m, "am": torch.as_tensor(am), "asd": torch.as_tensor(asd), "gm": torch.as_tensor(gm), "gs": torch.as_tensor(gsm)}
    assert np.array_equal(got["mapc"], RN.map_coefficients(net, torch.as_tensor(a32)).numpy())
    assert got["short"] == RN.r6_shortlist(table) and got["final"] == RN.r6_final_score({"U256": 0.2}, {"U256": 0.3, "C256": 0.5, "L256": 0.6})
    assert got["choose"] == RN.r6_choose({"q016_lam1e-05": 0.4, "q032_lam1e-04": 0.4}, table) and got["d2"] == RN.d2_choose(floors)
    assert got["cands"] == RN.d2_candidates_for("darcy_medium") and got["lim"] == RN.limiting_term(lim)
    assert got["tid"] == RN.x5b_tid("darcy_medium", "MXR3_K256", 1102) and got["cell"] == RN.cell_name(64, 1e-5)
    assert got["meanrel"] == RN.mean_rel([0.1, float("nan"), 0.3])


# ---------------------------------------------------------------------------------------------------------------- data-gated (receipt R08 sample)
def _env(*names):
    vals = [os.environ.get(n) for n in names]
    missing = [n for n, v in zip(names, vals) if not v or not os.path.isdir(v)]
    if missing:
        pytest.skip("data-gated RINO replay: set %s" % ", ".join(missing))
    return vals


@pytest.fixture(scope="module")
def pr_test_split():
    pytest.importorskip("h5py")
    (v2,) = _env("PDEOBS_BENCH_V2_ROOT")
    data, info = RS.load_v2_static(v2, "poisson_rough", splits=("test",))
    return data["test"]


def _s_train_pr():
    root = os.environ.get("PDEOBS_BENCH_NOISE_ROOT")
    return RS.s_train_of(root, "poisson", "ell0025")["s_train"] if root and os.path.isdir(root) else None


def test_stored_rev_rino_v1_files_are_the_audited_ones():
    (reb,) = _env("PDEOBS_BENCH_REB_RESULTS")
    aud = RS.verify_audited(reb)
    assert aud["all_match"] and len(aud["matched"]) == len(RS.AUDITED_V1_DIGESTS), aud


def _receipt_summary(rec):
    return {"pass": rec["pass"], "bitwise": rec["bitwise"], "max_abs_diff": rec["max_abs_diff"],
            "blocks": {b: (s["max_abs_diff"], s["missing"], s["extra"], s["pass"]) for b, s in rec["blocks"].items()}}


def test_stored_rev_rino_v1_replay_equals_the_stored_per_record_errors(torch1, request):
    (reb,) = _env("PDEOBS_BENCH_REB_RESULTS")
    tid = RN.v1_tid("poisson_rough", "U256", 1101)
    model = RS.stored_v1(reb, "poisson_rough", "U256", 1101)                    # the stored R1 dictionary prefix and map, no regrowth
    assert (model.q, model.lam, model.grid) == (64, 1e-5, 128) and model.labels()["cohort"] == "rev"
    assert all(model.provenance["audit_match"].values()), model.provenance["audit_match"]
    stored = RS.read_per_record(Path(reb) / "rev_rino_v1" / "poisson_rough" / "final" / f"per_record_{tid}.csv.gz", expect_records=1800)
    test = request.getfixturevalue("pr_test_split")
    s_train = _s_train_pr()
    rep = RS.replay_config(model, test, s_train=s_train, views=["U256", "C256", "GJ1_K256_r0"],
                           noise_views=["U256"] if s_train is not None else [], levels=(0.01,))
    rec = RS.compare_with_stored(rep, stored)
    assert rec["pass"], _receipt_summary(rec)


def test_stored_x5b_replay_equals_the_stored_per_record_errors(request):
    torch = pytest.importorskip("torch")
    (rex,) = _env("PDEOBS_BENCH_REX_RESULTS")
    tid = RN.x5b_tid("poisson_rough", "U256", 1101)
    f = Path(rex) / "stageA_rino" / "x5b" / "v2" / "final" / f"per_record_{tid}.csv.gz"
    if not f.is_file():
        pytest.skip("%s not written yet (the x5B test stage runs after r7v2)" % f.name)
    # Class T2 replays in the stored environment. The x5B test stage ran on CPU (rex/rino_qual.py require_cpu_job) at --threads 6
    # (torch threads and OMP / OPENBLAS / MKL 6; its done record states them); this test used to replay at one torch thread and
    # two BLAS threads (max |difference| 1e-5 .. 1e-4). The replay now runs at the recorded thread counts - here when this process
    # has the recorded BLAS threads, else in a child pytest that has them - on the map and dictionary the done record names.
    done = json.loads((f.parent / "done" / f"{tid}.json").read_text(encoding="utf-8"))
    blas = str(done["env"]["omp_threads"])
    want = {"OMP_NUM_THREADS": blas, "OPENBLAS_NUM_THREADS": blas, "MKL_NUM_THREADS": blas}
    if not all(os.environ.get(k) == v for k, v in want.items()):
        import subprocess
        import sys
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", request.node.nodeid],
                           cwd=str(request.config.rootpath), env=dict(os.environ, **want), capture_output=True, text=True)
        out = r.stdout + r.stderr
        assert r.returncode == 0 and "1 passed" in out and "skipped" not in out, out[-6000:]
        return
    n0 = torch.get_num_threads()
    torch.set_num_threads(int(done["env"]["torch_threads"]))
    try:
        model = RS.stored_x5b(rex, "poisson_rough", "U256", 1101, reb_results=os.environ.get("PDEOBS_BENCH_REB_RESULTS"))
        assert model.grid == 128 and model.labels()["cohort"] == "x5" and model.version == "v2"
        assert model.provenance["map"]["sha256"] == done["inputs"]["map"]["sha256"]
        assert model.provenance["dictionary"]["sha256"] == done["inputs"]["dictionary"]["sha256"]
        stored = RS.read_per_record(f, expect_records=1800)
        test = request.getfixturevalue("pr_test_split")
        s_train = _s_train_pr()
        rep = RS.replay_config(model, test, s_train=s_train, views=["U256", "C256"], noise_views=["U256"] if s_train is not None else [],
                               levels=(0.05,))
    finally:
        torch.set_num_threads(n0)
    rec = RS.compare_with_stored(rep, stored)
    assert rec["pass"], _receipt_summary(rec)
    part = RS.read_x5b_results(rex, datasets=["poisson_rough"], protocols=["U256"], seeds=[1101])
    assert part.source["present"] == [tid] and len(part) == 30 * 1800
