"""pdeobs.bench phase 2c: the thinning study SUB (component A04 with the O10 arms; diag:static_projection secondary) and the
OVERLAP nearest-state audit (component A05, with the M12 retrieval core).

Synthetic tests: small arrays, CPU, deterministic; numpy and the public tree, torch / scipy where a function needs them.
Campaign fixtures run the reb / rex functions in a separate process through pdeobs.bench.adapters.campaign; they are skipped
unless PDEOBS_REBUTTAL_CODE (reb), PDEOBS_REBUTTAL_STACK (the tree the follow-up used; needed where pdeobs.revision.stats is
imported) and PDEOBS_REX_CODE (rex) are set. Data-gated replays read stored results and are skipped unless
PDEOBS_BENCH_REB_RESULTS (follow-up results root: rev_sub_v1/, rev_overlap_v1/), PDEOBS_BENCH_REX_RESULTS (expansion results
root: stageF/) and, for the V2 mask digests, PDEOBS_BENCH_V2_ROOT (the V2 store) are set."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from pdeobs import bench as B
from pdeobs.bench import thin as T
from pdeobs.bench.adapters import campaign as CB
from pdeobs.bench.analyses import overlap as OV
from pdeobs.bench.analyses import sub as SUB
from pdeobs.revision.stats import ParentResamples, paired_difference

REG3 = ("high", "low", "medium")
PAR = [f"rev8k-v2/poisson/{g}/{3300 + k:05d}" for g in ("low", "medium", "high") for k in range(2)]


# ---------------------------------------------------------------------------------------------------------------- helpers
def ids_regimes(n=12):
    ids = ["seed-G/poisson/dirichlet/rough_grf/%s/%05d" % (REG3[j % 3], j) for j in range(n)]
    return ids, {i: REG3[j % 3] for j, i in enumerate(ids)}


def write_rows(path, model, arms, regimes, hor=None):
    """A per-record file in the rev_sub_v1 layout."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(SUB.PER_RECORD_HEAD)
        for arm, vals in arms.items():
            for sid, e in vals.items():
                h = list((hor or {}).get(arm, {}).get(sid, ("", "", "")))
                w.writerow([model, arm, "", "", sid, regimes[sid], e, *h])


def old_model_arms(ids, dense_errors, thin_errors, train=1.0, ens_shift=-0.05):
    arms = {"direct_R50": {s: train + 0.01 * j for j, s in enumerate(ids)}}
    for v, e in dense_errors.items():
        arms["direct_%s" % v] = {s: e + 0.01 * j for j, s in enumerate(ids)}
        for d in range(8):
            arms["thin_%s_to_R50__d%d" % (v, d)] = {s: thin_errors[v] + 0.01 * j + 0.001 * d for j, s in enumerate(ids)}
        arms["ens8_%s_to_R50" % v] = {s: thin_errors[v] + ens_shift + 0.01 * j for j, s in enumerate(ids)}
    return arms


def v2_model_arms(ids):
    v2 = {"direct_U256": {s: 0.5 + 0.01 * j for j, s in enumerate(ids)}, "direct_U1024": {s: 0.7 + 0.01 * j for j, s in enumerate(ids)},
          "direct_U4096": {s: 0.48 + 0.01 * j for j, s in enumerate(ids)}}
    for v, e in (("U1024", 0.55), ("U4096", 0.52)):
        for d in range(8):
            v2["thin_%s_to_256__d%d" % (v, d)] = {s: e + 0.01 * j + 0.001 * d for j, s in enumerate(ids)}
        v2["ens8_%s_to_256" % v] = {s: e - 0.02 + 0.01 * j for j, s in enumerate(ids)}
    return v2


def rev_sub_root(tmp_path):
    """The synthetic REV-SUB root of rex tests/test_stageF.py::test_step_sub_end_to_end (validated there on the cluster)."""
    ids, reg = ids_regimes()
    src = tmp_path / "rev_sub_v1"
    write_rows(src / "per_record" / "grid__poisson__fno__R50.csv.gz", "m", old_model_arms(ids, {"R65": 1.5, "R80": 1.2}, {"R65": 1.1, "R80": 1.4}), reg)
    write_rows(src / "per_record" / "grid__poisson__fno__R65.csv.gz", "s", {"direct_R65": {s: 0.9 for s in ids}}, reg)
    v2 = v2_model_arms(ids)
    write_rows(src / "per_record" / "v2__V4C__poisson__ell0025__fno__U256__s1101.csv.gz", "v", v2, reg)
    write_rows(src / "per_record" / "v2__V4D__poisson__ell0025__fno__U1024__s1101.csv.gz", "r",
               {"direct_U256": v2["direct_U256"], "direct_U1024": {s: 0.45 for s in ids}, "direct_U4096": v2["direct_U4096"]}, reg)
    (src / "analysis.json").write_text(json.dumps({"models": {"grid__poisson__fno__R50": {"thin_R65": {"verdict": "partial", "repair_fraction": 0.8}}}}))
    (src / "blocks").mkdir()
    (src / "blocks" / "grid__poisson__fno__R50.json").write_text(json.dumps({"agreement_with_20260925_verification": {"direct_R50": {"max_rel_diff": 2e-7}}}))
    return src, ids, reg, v2


def toy_predictor(expected, target, count, *, channels_last):
    """A deterministic stand-in for a forward pass: depends on the layout only through the retained mask."""
    pos = {s: k for k, s in enumerate(expected)}

    def predict(table, arm):
        ids = list(reversed(expected))                       # any order: every arm is aligned by id
        out = []
        for s in ids:
            m = np.asarray(table[s], dtype=np.float32)
            extra = m[..., None] if channels_last else m[None]
            out.append(target[pos[s]] * np.float32(1.0 + 0.02 * (float(m.sum()) / count - 1.0)) + np.float32(0.01) * extra)
        return ids, np.stack(out).astype(np.float32)
    return predict


def close(a, b, tol=1e-12, path=""):
    """Recursive equality: floats within tol * max(1, |b|) (tol 0: exact), everything else equal."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), (path, sorted(set(a) ^ set(b)) if isinstance(b, dict) else b)
        for k in a:
            close(a[k], b[k], tol, f"{path}/{k}")
    elif isinstance(a, (list, tuple)) and not isinstance(a, str):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), (path, a, b)
        for i, (x, y) in enumerate(zip(a, b)):
            close(x, y, tol, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert a is not None and b is not None, (path, a, b)
        if math.isnan(a) or math.isnan(b):
            assert math.isnan(a) and math.isnan(b), (path, a, b)
        else:
            assert abs(a - b) <= tol * max(1.0, abs(b)), (path, a, b)
    else:
        assert a == b, (path, a, b)


def bundle(name, *, stack=False):
    try:
        b = CB.from_env(name)
    except CB.BundleMissing as exc:
        pytest.skip(str(exc))
    if stack and not b.stack:
        pytest.skip("PDEOBS_REBUTTAL_STACK not set: this campaign call imports pdeobs.revision.stats from the follow-up tree")
    return b


def results(var, *parts):
    root = os.environ.get(var)
    if not root:
        pytest.skip("%s not set: data replay skipped" % var)
    p = Path(root).joinpath(*parts)
    if not p.exists():
        pytest.skip("%s missing" % p)
    return p


# ================================================================================================================ SUB (synthetic)
def test_per_record_rel_l2_alignment_and_failures():
    rng = np.random.default_rng(0)
    p = rng.standard_normal((4, 3, 5, 5, 1)).astype(np.float32)
    t = rng.standard_normal((4, 3, 5, 5, 1)).astype(np.float32)
    joint, hor = SUB.per_record_rel_l2(p, t)
    pp, tt = p.astype(np.float64), t.astype(np.float64)
    ref = np.array([np.linalg.norm((pp[k] - tt[k]).ravel()) / np.linalg.norm(tt[k].ravel()) for k in range(4)])
    np.testing.assert_allclose(joint, ref, rtol=1e-13, atol=0)
    href = np.array([[np.linalg.norm((pp[k, h] - tt[k, h]).ravel()) / np.linalg.norm(tt[k, h].ravel()) for h in range(3)] for k in range(4)])
    np.testing.assert_allclose(hor, href, rtol=1e-13, atol=0)
    j2, h2 = SUB.per_record_rel_l2(p[:, 0], t[:, 0])                    # 4-D (static): no horizons
    assert h2 is None and j2.shape == (4,)
    z, _ = SUB.per_record_rel_l2(np.ones((1, 2, 2)), np.zeros((1, 2, 2)))
    assert z[0] == 2.0 / 1e-12                                            # the 1e-12 floor of the denominator
    bad = p.copy()
    bad[1, 0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite prediction values in 1 records"):
        SUB.per_record_rel_l2(bad, t)                                     # a failed prediction is never a poor finite score
    with pytest.raises(ValueError, match="shape mismatch"):
        SUB.per_record_rel_l2(p[:3], t)
    assert SUB.align_by_id(["a", "b", "c"], ["c", "a", "b"], np.array([3.0, 1.0, 2.0])).tolist() == [1.0, 2.0, 3.0]
    for wrong in (["a", "b"], ["a", "a", "b"], ["a", "b", "d"]):
        with pytest.raises(ValueError):
            SUB.align_by_id(["a", "b", "c"], wrong, np.zeros(len(wrong)))


def test_suite_arms_plans_and_task_denominator():
    g = SUB.suite("suite:sub_grid")
    labels = [a["label"] for a in g["arms"]]
    assert labels[:5] == ["direct_R50", "direct_R65", "direct_R80", "thin_R65_to_R50__d0", "proj_R65__d0"]
    assert len(labels) == 3 + 2 * (8 + 8 + 1) and labels[-1] == "ens8_R80_to_R50" and g["count"] == 8192 and g["contract"] == T.THIN_CONTRACT
    assert all(a["diag"] == "diag:static_projection" and a["method_status"] == "privileged_diagnostic" for a in g["arms"] if a["kind"] == "proj")
    v = SUB.suite("sub_v2", static=False)
    assert [a["label"] for a in v["arms"]][:4] == ["direct_U256", "direct_U1024", "direct_U4096", "thin_U1024_to_256__d0"]
    assert len(v["arms"]) == 3 + 2 * 9 and v["count"] == 256 and not any(a["kind"] == "proj" for a in v["arms"])
    assert [a.label for a in SUB.plan_arms("grid", static=True, train_view="R80")] == ["direct_R80"]           # specialists: own view
    assert [a.label for a in SUB.plan_arms("v2", static=False, thin=False)] == ["direct_U256", "direct_U1024", "direct_U4096"]
    assert SUB.panel_views("new", grid=64)["sources"] == ("U1024", "U2048") and SUB.panel_views("v2")["sources"] == ("U1024", "U4096")
    with pytest.raises(KeyError):
        SUB.suite("sub_other")
    ids = SUB.task_ids()
    assert len(ids) == 246 and len(set(ids)) == 246 and len(SUB.all_runs()) == 45
    assert SUB.parse_run("N5MXR6__ns__ell009__fno__s1103")["protocol"] == "MXR6_K256_K1024"


def test_thinned_masks_reuse_bench_thin_with_the_campaign_labels():
    from pdeobs.revision import v2masks as VM
    ids = [p + "/ell0025" for p in PAR]
    par = dict(zip(ids, PAR))
    acq = {s: VM.protocol_mask("U1024", "poisson", par[s], rep=0, n=128) for s in ids}
    tm = SUB.thinned_masks(acq, 256, dataset=SUB.PO, source_view="U1024", draw=3, parents=par)
    for s in ids:
        ref = T.thin_mask(acq[s], 256, dataset=SUB.PO, parent=par[s], source_view="U1024", draw=3)
        assert np.array_equal(tm[s], ref) and tm[s].sum() == 256 and not (tm[s] & ~acq[s]).any()
    assert SUB.masks_digest(tm, ids) == hashlib.sha256("".join(T.mask_hash(tm[s]) for s in ids).encode()).hexdigest()
    assert SUB.masks_digest(tm, ids) != SUB.masks_digest(tm, ids[::-1])          # the stored digest follows the expected order
    sid = "seed-A/heat/periodic/smooth_grf/low/00001"
    grid = SUB.thinned_masks({sid: np.ones((128, 128), dtype=bool)}, 8192, dataset=SUB.thin_dataset_label("grid", pde="heat"),
                             source_view="R80", draw=0)
    ref = T.thin_mask(np.ones((128, 128), dtype=bool), 8192, dataset="old_heat", parent=sid, source_view="R80", draw=0)
    assert np.array_equal(grid[sid], ref)                                           # grid panel: the sample id is the parent
    assert SUB.thin_dataset_label("v2", dataset_id=SUB.NS) == SUB.NS
    with pytest.raises(ValueError):
        SUB.thin_dataset_label("grid")
    with pytest.raises(RuntimeError):
        SUB.check_acquired({"a": np.zeros((128, 128), dtype=bool)}, "U1024", "v2")
    with pytest.raises(RuntimeError):
        SUB.check_acquired({"a": np.zeros((128, 128), dtype=bool)}, "R65", "grid")


def test_grid_layouts_follow_the_dataset_seed_chain_and_the_frozen_counts():
    from pdeobs.masks import generate_mask
    from pdeobs.registry import MASK_REGISTRY
    from pdeobs.schema import derive_seed
    ids = ["seed-A/heat/periodic/smooth_grf/low/%05d" % k for k in range(3)]
    lay = SUB.grid_layouts(ids)
    for v in ("R50", "R65", "R80"):
        assert all(int(m.sum()) == SUB.VIEW_COUNT[v] for m in lay[v].values())
        SUB.check_acquired(lay[v], v, "grid")
    proto = MASK_REGISTRY.resolve_name("random_3pct")
    ref = generate_mask(proto, (128, 128), seed=derive_seed(SUB.CAMPAIGN_SEED, "mask", ids[1], proto), ratio=0.65)
    assert np.array_equal(lay["R65"][ids[1]], ref) and not np.array_equal(lay["R65"][ids[0]], lay["R65"][ids[1]])


def test_evaluate_model_v2_panel_rows_blocks_ensemble_and_projection():
    from pdeobs.revision import v2masks as VM
    expected = [p + "/ell0025" for p in PAR]
    par = dict(zip(expected, PAR))
    reg = {s: s.split("/")[2] for s in expected}
    lay = {"U%d" % k: {s: VM.protocol_mask("U%d" % k, "poisson", par[s], rep=0, n=128) for s in expected} for k in (256, 1024, 4096)}
    target = np.random.default_rng(5).standard_normal((len(expected), 1, 128, 128)).astype(np.float32)
    predict = toy_predictor(expected, target, 256, channels_last=False)
    kw = dict(expected=expected, regime=reg, panel="v2", model_id="toy", layouts=lay, static=True, dataset=SUB.PO, parents=par)
    out = SUB.evaluate_model(predict, (expected, target), **kw)
    rows = out["rows"]
    arms = list(dict.fromkeys(r[1] for r in rows))
    assert arms == [a.label for a in SUB.plan_arms("v2", static=True)]
    assert len(rows) == len(expected) * len(arms) and all(r[5] == reg[r[4]] for r in rows) and out["population"]["n"] == len(expected)
    for d in (0, 7):
        tm = SUB.thinned_masks(lay["U1024"], 256, dataset=SUB.PO, source_view="U1024", draw=d, parents=par)
        assert out["blocks"]["thin_U1024_to_256__d%d" % d]["mask_digest"] == SUB.masks_digest(tm, expected)
    preds = []
    for d in range(8):
        tm = SUB.thinned_masks(lay["U4096"], 256, dataset=SUB.PO, source_view="U4096", draw=d, parents=par)
        ids, p = predict(tm, "any")
        preds.append(SUB.align_by_id(expected, ids, p))
    joint, _ = SUB.per_record_rel_l2(SUB.ensemble_prediction(preds), target)        # float64 sum in draw order, / 8, float32
    assert out["blocks"]["ens8_U4096_to_256"]["mean"] == float(joint.mean())
    assert [r[6] for r in rows if r[1] == "ens8_U4096_to_256"] == [float(x) for x in joint]
    pj, _ = SUB.per_record_rel_l2(np.where(np.stack([lay["U4096"][s] for s in expected])[:, None], target, preds[2]), target)
    assert [r[6] for r in rows if r[1] == "proj_U4096__d2"] == [float(x) for x in pj]   # secondary: acquired values written back
    assert len({out["blocks"]["thin_U1024_to_256__d%d" % d]["mean"] for d in range(8)}) > 1

    def predict3(table, arm):
        ids, p = predict(table, arm)
        return ids, p, SUB.align_by_id(ids, expected, target)
    again = SUB.evaluate_model(predict3, **kw)
    assert again["rows"] == rows and again["blocks"]["direct_U256"]["prediction_sha256"] == out["blocks"]["direct_U256"]["prediction_sha256"]

    def failing(table, arm):
        ids, p = predict(table, arm)
        p = p.copy()
        p[0, 0, 0, 0] = np.nan
        return ids, p
    with pytest.raises(ValueError, match="non-finite"):
        SUB.evaluate_model(failing, (expected, target), **kw)


def test_evaluate_model_grid_panel_and_specialists():
    ids = ["seed-A/poisson/dirichlet/smooth_grf/%s/%05d" % (g, k) for k, g in enumerate(("low", "medium", "high"))]
    reg = {s: s.split("/")[4] for s in ids}
    lay = SUB.grid_layouts(ids)
    target = np.random.default_rng(6).standard_normal((3, 128, 128, 1)).astype(np.float32)
    predict = toy_predictor(ids, target, 8192, channels_last=True)
    out = SUB.evaluate_model(predict, (ids, target), expected=ids, regime=reg, panel="grid", model_id="poisson/fno/random_50pct", layouts=lay,
                             static=True, dataset=SUB.thin_dataset_label("grid", pde="poisson"))
    assert list(dict.fromkeys(r[1] for r in out["rows"])) == [a.label for a in SUB.plan_arms("grid", static=True)]
    tm = SUB.thinned_masks(lay["R80"], 8192, dataset="old_poisson", source_view="R80", draw=5)
    assert out["blocks"]["thin_R80_to_R50__d5"]["mask_digest"] == SUB.masks_digest(tm, ids)
    got_ids, p5 = predict(tm, "any")
    proj = np.where(np.stack([lay["R80"][s] for s in ids])[..., None], target, SUB.align_by_id(ids, got_ids, p5))   # channels last
    assert [r[6] for r in out["rows"] if r[1] == "proj_R80__d5"] == [float(x) for x in SUB.per_record_rel_l2(proj, target)[0]]
    assert all(r[7:] == ["", "", ""] for r in out["rows"])                       # static: no horizons
    spec = SUB.evaluate_model(predict, (ids, target), expected=ids, regime=reg, panel="grid", model_id="poisson/fno/random_65pct", layouts=lay,
                              static=True, dataset="old_poisson", train_view="R65")
    assert sorted(spec["blocks"]) == ["direct_R65"] and len(spec["rows"]) == 3


def test_verdict_rules_on_constructed_cases():
    ids, reg = ids_regimes(12)
    res = ParentResamples(ids, reg, boot=200, seed=0)
    A = {s: 1.0 + 0.01 * j for j, s in enumerate(ids)}
    D = {s: A[s] + 0.5 for s in ids}

    def case(thin, dense=D):
        return SUB.verdict(res, {"direct_R50": A, "direct_R65": dense, "thin_single_R65": thin}, "direct_R50", "direct_R65", "thin_single_R65")
    full = case(dict(A))                                             # thin == train density: interval of thin - train is [0, 0]
    assert full["verdict"] == "full" and full["repair_fraction"] == 1.0
    partial = case({s: A[s] + 0.1 for s in ids})                     # resolved repair, resolved remaining gap
    assert partial["verdict"] == "partial" and abs(partial["repair_fraction"] - 0.8) < 1e-9
    none = case(dict(D))                                             # thin == dense: no resolved repair
    assert none["verdict"] == "none" and none["repair_fraction"] == 0.0
    better = case(dict(A), {s: A[s] - 0.1 for s in ids})             # dense better than the training density: nothing to repair
    assert better["verdict"] == "no_gap" and better["repair_fraction"] is None
    noisy = case(dict(A), {s: A[s] + (0.31 if j % 2 == 0 else -0.3) for j, s in enumerate(ids)})
    assert noisy["dense_minus_train_density"]["mean_diff"] > SUB.BAND and noisy["verdict"] == "no_gap"   # point gap, interval holds 0
    assert set(full) == {"thin_minus_train_density", "dense_minus_thin", "dense_minus_train_density", "verdict", "repair_fraction"}


def test_boot_ratio_bounds_equal_a_direct_computation_on_the_same_resamples():
    ids, reg = ids_regimes(15)
    res = ParentResamples(ids, reg, boot=300, seed=0)
    rng = np.random.default_rng(2)
    A = rng.random(15)
    D = A + 0.5 + 0.05 * rng.random(15)
    Tt = A + 0.1 * rng.random(15)
    got = SUB.boot_ratio(res, D, Tt, D, A)
    bn = np.nanmean(D[res.R], axis=1) - np.nanmean(Tt[res.R], axis=1)
    bd = np.nanmean(D[res.R], axis=1) - np.nanmean(A[res.R], axis=1)
    r = bn / bd
    lo, hi = np.quantile(r[np.isfinite(r)], [0.025, 0.975])
    assert got == [float(lo), float(hi)]
    us = SUB.boot_ratio(res, Tt, A, D, A)                            # unrepaired share = 1 - repair fraction per resample
    assert abs(us[0] - (1.0 - got[1])) < 1e-12 and abs(us[1] - (1.0 - got[0])) < 1e-12
    assert SUB.boot_ratio(res, A, A, A, A) == [None, None]           # 0 / 0 on every resample: nothing finite


def test_sub_cell_kinds_flags_and_missing_arms():
    """The cell construction of rex tests/test_stageF.py::test_sub_cell_kinds_kept_apart (port: identical arithmetic)."""
    ids, reg = ids_regimes()
    arms = old_model_arms(ids, {"R65": 1.5, "R80": 1.2}, {"R65": 1.1, "R80": 1.4})
    spec = {s: 0.9 + 0.01 * j for j, s in enumerate(ids)}
    c = SUB.sub_cell(arms, reg, "grid", "R65", spec, boot=200)
    assert c["historical_verdict"] == "partial" and c["draws"] == 8
    assert abs(c["E_dense"] - c["E_train"] - 0.5) < 1e-9
    assert abs(c["repair_fraction"] + c["unrepaired_share"] - 1.0) < 1e-12 and 0.7 < c["repair_fraction"] < 0.85
    assert c["E_ens8"] < c["E_thin_single"] and c["E_dense_trained"] < c["E_thin_single"]
    assert c["flags"]["specialist_better_than_thin"] and not c["flags"]["thinning_hurts"]
    assert c["repair_fraction_ci95"][0] - 1e-9 <= c["repair_fraction"] <= c["repair_fraction_ci95"][1] + 1e-9
    res = ParentResamples(ids, reg, boot=200, seed=0)
    per_rec, _ = SUB.single_draw_mean(arms, "thin_R65_to_R50", sorted(reg))
    assert c["paired"]["thin_minus_dense_trained"] == paired_difference(res, res.vector(per_rec), res.vector(spec))   # the shared resamples
    h = SUB.sub_cell(arms, reg, "grid", "R80", None, boot=200)
    assert h["historical_verdict"] == "none" and h["flags"]["thinning_hurts"] and h["flags"]["thin_worse_than_train_density"]
    assert h["E_dense_trained"] is None and "thin_minus_dense_trained" not in h["paired"]
    no_gap = old_model_arms(ids, {"R65": 0.98}, {"R65": 1.05})
    n = SUB.sub_cell(no_gap, reg, "grid", "R65", None, boot=200)
    assert n["historical_verdict"] == "no_gap" and n["repair_fraction"] is None and n["unrepaired_share_ci95"] == [None, None]
    assert SUB.sub_cell({"direct_R50": arms["direct_R50"]}, reg, "grid", "R65", None, boot=200) is None
    assert "not equivalence" in c["reading"] or c["historical_verdict"] != "full"


def test_task_labels_and_dense_trained_reference_matching():
    g = SUB.parse_sub_task("grid__poisson__fno__R50")
    assert (g["panel"], g["pde_or_slice"], g["method"], g["train_view"]) == ("grid", "poisson", "fno", "R50")
    x = SUB.parse_sub_task("v2__X5F__V4C__poisson__ell0025__fno__U256__s1101__nearest")
    assert (x["panel"], x["cohort"], x["pde_or_slice"], x["method"], x["fill"], x["seed"]) == ("new", "X5F/V4C", "V4C__poisson__ell0025", "fno",
                                                                                               "nearest", "s1101")
    refs = {"v2__V4D__poisson__ell0025__fno__U1024__s1101": {"direct_U1024": {"a": 1.0}},
            "v2__P4__poisson__ell0025__voronoi_cnn__U1024__s1102": {"direct_U1024": {"a": 2.0}}}
    rid, arm = SUB.dense_trained_ref("v2__V4C__poisson__ell0025__fno__U256__s1101", "v2", "U1024", {}, refs)
    assert rid == "v2__V4D__poisson__ell0025__fno__U1024__s1101" and arm == {"a": 1.0}
    assert SUB.dense_trained_ref("v2__V4C__poisson__ell0025__fno__U256__s1102", "v2", "U1024", {}, refs)[0] is None     # the seed must match
    nf = SUB.dense_trained_ref("v2__X5F__V4C__poisson__ell0025__fno__U256__s1101__nearest", "new", "U1024", {}, refs)
    assert nf[0] is None and "input fill" in nf[1]                                                                       # the fill must match
    lab = SUB.task_labels("v2__P4__ns__ell009__fno__U256__s1102")
    assert lab["dataset"] == "v2:ns_ell009_ref128" and lab["permissions"] == ("P-FCST",) and lab["seed"] == 1102 and lab["cohort"] == "rev"
    assert SUB.task_labels("v2__X5F__V4C__poisson__ell0025__fno__U256__s1101__nearest")["cohort"] == "x5"
    assert SUB.is_specialist("seed__heat__fno__R80__s1101") and not SUB.is_specialist("grid__heat__fno__R50")


def test_historical_analysis_summary_rows_and_tally(tmp_path):
    ids, reg = ids_regimes(12)
    arms = old_model_arms(ids, {"R65": 1.5, "R80": 1.2}, {"R65": 1.1, "R80": 1.4})
    for d in range(8):
        arms["proj_R65__d%d" % d] = {s: 0.9 + 0.001 * d for s in ids}
    root = tmp_path / "rev_sub_v1"
    p = root / "per_record" / "grid__poisson__fno__R50.csv.gz"
    write_rows(p, "m", arms, reg, {"direct_R50": {s: (0.1, 0.2, 0.3) for s in ids}})
    write_rows(root / "per_record" / "grid__poisson__fno__R65.csv.gz", "s", {"direct_R65": {s: 0.9 for s in ids}}, reg)
    a = SUB.analyse(p, "old", boot=200)
    res = ParentResamples(sorted(reg), reg, boot=200, seed=0)
    per_rec, per_draw = SUB.single_draw_mean(arms, "thin_R65_to_R50", sorted(reg))
    assert len(per_draw) == 8 and a["arms"]["thin_single_R65"]["draw_sd"] == float(np.std(per_draw, ddof=1))
    assert a["ens8_minus_single_R65"] == paired_difference(res, res.vector(arms["ens8_R65_to_R50"]), res.vector(per_rec))
    assert a["thin_R65"] == SUB.verdict(res, dict(arms, thin_single_R65=per_rec), "direct_R50", "direct_R65", "thin_single_R65")
    np.testing.assert_allclose(a["arms"]["direct_R50"]["mean_h"], [0.1, 0.2, 0.3], rtol=1e-14)
    assert a["arms"]["proj_single_R65"]["label"].startswith("secondary") and a["records"] == 12
    hist = SUB.aggregate_historical(root, boot=200)
    assert hist["models"]["grid__poisson__fno__R65"]["specialist"] is True
    assert [r[:2] for r in hist["rows"]] == [["grid__poisson__fno__R50", "R65"], ["grid__poisson__fno__R50", "R80"]]
    assert [r[-1] for r in hist["rows"]] == ["partial", "none"] and hist["rows"][0][7] == a["arms"]["proj_single_R65"]["mean"]
    assert hist["tally"] == {"grid|R65": {"partial": 1}, "grid|R80": {"none": 1}}
    s = tmp_path / "summary.csv"
    with open(s, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(SUB.SUMMARY_HEAD)
        w.writerows(hist["rows"])
    back = SUB.read_summary_csv(s)
    assert [[row[k] for k in SUB.SUMMARY_HEAD] for row in back] == hist["rows"] and back[0]["cohort_key"] == "rev"


def test_stage_f_cells_end_to_end_on_synthetic_rev_sub_files(tmp_path):
    src, ids, reg, v2 = rev_sub_root(tmp_path)
    new = tmp_path / "sub_thin" / "x5-20261110"
    xid = "v2__X5F__V4C__poisson__ell0025__fno__U256__s1101__nearest"
    write_rows(new / "per_record" / (xid + ".csv.gz"), "n", v2, reg)
    rep = SUB.run({"rev_sub_root": str(src), "new_cohort_dirs": [str(new)], "boot": 200})
    json.dumps(rep, allow_nan=False)
    assert rep["analysis"] == "sub" and rep["cells"] == 6 and rep["nonfinite_outputs"] == 0
    assert rep["tally"] == {"rev_sub_v1|grid|partial": 1, "rev_sub_v1|grid|none": 1, "rev_sub_v1|v2|partial": 1, "rev_sub_v1|v2|no_gap": 1,
                            "x5-20261110|new|partial": 1, "x5-20261110|new|no_gap": 1}          # cohorts are never pooled
    assert rep["checks"]["verdict_mismatches"] == [] and rep["checks"]["max_abs_rf_vs_analysis"] < 0.02
    assert rep["checks"]["grid_direct_arms_max_rel_diff_vs_20260925_verification"] == 2e-7
    by = {(r[0], r[8]): dict(zip(SUB.SUB_HEAD, r)) for r in rep["rows"]}
    assert by[("v2__V4C__poisson__ell0025__fno__U256__s1101", "U1024")]["dense_trained_ref"] == "v2__V4D__poisson__ell0025__fno__U1024__s1101"
    assert by[("v2__V4C__poisson__ell0025__fno__U256__s1101", "U4096")]["dense_trained_ref"] == ""
    assert by[(xid, "U1024")]["dense_trained_ref"] == "" and by[(xid, "U1024")]["cohort"] == "x5-20261110"   # the input fill must match
    assert by[("grid__poisson__fno__R50", "R80")]["thinning_hurts"] is True
    assert by[("grid__poisson__fno__R50", "R65")]["dense_trained_ref"] == "grid__poisson__fno__R65"
    assert rep["flags"]["thinning_hurts"] == 3                       # grid R80, v2 U4096 of rev_sub_v1, and its x5 twin (kept apart)
    assert len(rep["missing"]) == 16 and not any(m["cell"].startswith(xid + "|") for m in rep["missing"])
    assert {c["cohort_key"] for c in rep["cell_records"]} == {"rev", "x5"}
    assert set(rep["seed_level"]) == {"V4C__poisson__ell0025|fno|zero|U1024", "V4C__poisson__ell0025|fno|nearest|U1024"}
    assert rep["historical"]["tally"] == {"grid|R65": {"partial": 1}, "grid|R80": {"none": 1}, "v2|U1024": {"partial": 1}, "v2|U4096": {"no_gap": 1}}
    assert rep["coverage"]["total"] == 246 and rep["coverage"]["done"] == 0                  # no claim markers in the synthetic root
    assert rep["coverage"]["per_record_files"] == 4                                          # the four files carry REV-SUB task ids
    p = tmp_path / "sub_cells.csv"
    with open(p, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(SUB.SUB_HEAD)
        w.writerows(rep["rows"])
    back = SUB.read_sub_cells(p)
    assert len(back) == len(rep["rows"])
    for row, r in zip(back, rep["rows"]):
        for k, v in zip(SUB.SUB_HEAD, r):
            assert row[k] == v, (k, row[k], v)
    assert {row["cohort_key"] for row in back} == {"rev", "x5"}
    with pytest.raises(ValueError):
        SUB.run({})


def test_per_record_reader_labels_cohorts_and_diagnostics(tmp_path):
    ids, reg = ids_regimes(4)
    arms = {"direct_R50": {s: 0.5 for s in ids}, "proj_R65__d0": {s: 0.4 for s in ids}}
    arms["direct_R50"][ids[1]] = float("nan")
    p = tmp_path / "grid__poisson__fno__R50.csv.gz"
    write_rows(p, "poisson/fno/random_50pct", arms, reg, {"direct_R50": {s: (0.1, 0.2, 0.3) for s in ids}})
    t = SUB.read_sub_per_record(p, horizons=True)
    assert t.distinct("cohort") == ["rev"] and t.distinct("dataset") == ["paper:poisson"] and t.distinct("method") == ["fno"]
    assert t.filter(view="proj_R65__d0").distinct("method_status") == ["privileged_diagnostic"]
    direct = t.filter(view="direct_R50", metric="rel_l2_joint")
    assert len(direct) == 4 and sum(r["status"] == "failed" for r in direct.rows) == 1      # kept, counted, never dropped
    assert set(direct.values()) == set(ids) and len(t.filter(view="direct_R50", metric="rel_l2_h2")) == 4
    assert t.distinct("permissions") == [("P-STAT",)]
    q = tmp_path / "v2__X5F__V4C__poisson__ell0025__fno__U256__s1101__nearest.csv.gz"
    write_rows(q, "x", {"direct_U256": {s: 0.3 for s in ids}}, reg)
    x5 = SUB.read_sub_per_record(q)
    assert x5.distinct("cohort") == ["x5"] and x5.distinct("seed") == [1101] and x5.distinct("dataset") == ["v2:poisson_ell0025_ref128"]
    assert x5.distinct("policy") == ["train:U256|fill:nearest"]
    ns = tmp_path / "v2__P4__ns__ell009__fno__U256__s1102.csv.gz"
    write_rows(ns, "y", {"direct_U256": {s: 0.3 for s in ids}}, reg)
    assert SUB.read_sub_per_record(ns).distinct("permissions") == [("P-FCST",)]
    dup = tmp_path / "grid__heat__fno__R50.csv.gz"
    with gzip.open(dup, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(SUB.PER_RECORD_HEAD)
        w.writerow(["m", "direct_R50", "", "", ids[0], reg[ids[0]], 0.1, "", "", ""])
        w.writerow(["m", "direct_R50", "", "", ids[0], reg[ids[0]], 0.2, "", "", ""])
    with pytest.raises(ValueError, match="repeated"):
        SUB.read_sub_per_record(dup)
    with pytest.raises(B.PoolingError):
        B.rank({"diag:static_projection": (0.4, {"cohort": "rev", "method_status": "privileged_diagnostic"})})


def test_write_per_record_is_write_once_and_reads_back(tmp_path):
    rows = [["m", "direct_R50", "R50", "", "a", "low", 0.25, "", "", ""], ["m", "thin_R65_to_R50__d0", "R65", 0, "a", "low", 0.5, 0.1, 0.2, 0.3]]
    p = tmp_path / "per_record" / "grid__poisson__fno__R50.csv.gz"
    assert SUB.write_per_record(p, rows) == 2
    arms, hor, reg = SUB.read_rows(p)
    assert arms["direct_R50"]["a"] == 0.25 and hor["thin_R65_to_R50__d0"]["a"] == (0.1, 0.2, 0.3) and reg == {"a": "low"}
    with pytest.raises(FileExistsError):
        SUB.write_per_record(p, rows)


def test_agreement_and_replay_statistics():
    a = SUB.agreement({"x": 1.0, "y": 2.0, "z": 3.0}, {"x": 1.0, "y": 2.2})
    assert a["compared"] == 2 and a["missing"] == 1 and abs(a["max_rel_diff"] - abs(2.0 - 2.2) / 2.2) < 1e-15
    r = SUB.replay_statistics(["x", "y"], [1.0, 2.0], {"x": 1.0, "y": 2.2})
    assert r["records"] == 2 and abs(r["mean_signed_diff"] + 0.1) < 1e-15 and r["max_rel_diff"] == a["max_rel_diff"]


def test_dropping_semantics_and_the_fft_context():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(3)
    X = rng.standard_normal((2, 3, 8, 5)) + 1j * rng.standard_normal((2, 3, 8, 5))   # imaginary parts in the kx = 0 and Nyquist bins
    xt = torch.as_tensor(X)
    got = SUB.irfft2_drop(xt, s=(8, 8), norm="ortho")
    np.testing.assert_allclose(got.numpy(), np.fft.irfftn(X, s=(8, 8), axes=(-2, -1), norm="ortho"), rtol=0, atol=1e-12)
    assert torch.equal(SUB.irfft2_drop(xt, s=(8, 8)), torch.fft.irfft2(xt, s=(8, 8)))        # other calls go to the native routine
    from pdeobs.revision.fftcompat import irfft2_cufft
    assert float((irfft2_cufft(xt, s=(8, 8), norm="ortho") - got).abs().max()) > 1e-6         # the two semantics differ
    before = torch.fft.irfft2
    with SUB.dropping_semantics():
        assert torch.fft.irfft2 is SUB.irfft2_drop
    assert torch.fft.irfft2 is before
    with SUB.fft_context("grid"):
        assert torch.fft.irfft2 is SUB.irfft2_drop
    with SUB.fft_context("v2", "cuda"):
        assert torch.fft.irfft2 is before
    assert torch.fft.irfft2 is before


# ================================================================================================================ OVERLAP (synthetic)
def brute_nearest(Q, Bk, btraj, qtraj, subset, els, variant):
    """Plain loops over frames, elements, signs and every allowed shift (rex tests/test_stageF.py::brute_nearest)."""
    shape = Q.shape[1:]
    axes = tuple(range(len(shape)))
    best = np.full(len(Q), np.inf)
    nsh = int(np.prod(shape))
    for i, q in enumerate(Q):
        qn = np.sqrt((q * q).sum())
        for f in range(len(Bk)):
            if not subset[f] or btraj[f] == qtraj[i]:
                continue
            if variant == "raw":
                cands = [(lambda x: x, (1,), [0])]
            elif variant == "translations":
                cands = [(fn, (1,), sh) for n, fn, s, sh in els if n == "id"]
            else:
                cands = [(fn, s, sh) for n, fn, s, sh in els]
            for fn, signs, shifts in cands:
                w0 = fn(Bk[f])
                for t in (range(nsh) if shifts is None else shifts):
                    w = np.roll(w0, np.unravel_index(int(t), shape), axis=axes)
                    if variant == "group_scale":
                        a = (q * w).sum() / (w * w).sum()
                        best[i] = min(best[i], np.sqrt(((q - a * w) ** 2).sum()) / qn)
                    else:
                        for s in signs:
                            best[i] = min(best[i], np.sqrt(((q - s * w) ** 2).sum()) / qn)
    return best


@pytest.mark.parametrize("family,shape", [("heat", (8, 8)), ("burgers", (8, 8)), ("navier_stokes", (8, 8)), ("kuramoto_sivashinsky", (16,))])
def test_fft_shift_distances_equal_a_brute_force_loop(family, shape):
    pytest.importorskip("torch")
    rng = np.random.default_rng(7)
    nq, ntraj, nt = 5, 4, 3
    Q = rng.standard_normal((nq,) + shape)
    Bk = rng.standard_normal((ntraj * nt,) + shape)
    btraj = np.repeat(np.arange(10, 10 + ntraj), nt)
    bframe = np.tile(np.arange(nt), ntraj)
    qtraj = np.array([10, 11, 99, 98, 97])                     # queries 0 / 1 own bank trajectories 10 / 11: never a match
    els = OV.family_elements(family, shape)
    if family != "kuramoto_sivashinsky":                       # a planted symmetric copy of query 2 in an allowed frame
        n, fn, signs, sh = els[-1]
        t = 0 if sh is None else int(sh[0])
        Bk[7] = signs[0] * np.roll(fn(Q[2]), np.unravel_index(t, shape), axis=(0, 1))
    subsets = {"all": np.ones(len(Bk), dtype=bool), "exposed": bframe < 2}
    res = OV.overlap_search(Q, Bk, btraj, qtraj, subsets, family, device="cpu", q_chunk=2, b_chunk=5, raw_chunk=7)
    variants = ["raw", "translations", "group"] + (["group_scale"] if family == "heat" else [])
    assert sorted(k for k in res if k != "_elements") == sorted((v, s) for v in variants for s in subsets)
    for v in variants:
        for s in subsets:
            r = res[(v, s)]
            ref = brute_nearest(Q, Bk, btraj, qtraj, subsets[s], els, v)
            got = np.array([OV.exact_distance(Q[i], Bk[int(r["frame"][i])], (lambda x: x) if int(r["element"][i]) < 0 else els[int(r["element"][i])][1],
                                              int(r["sign"][i]), int(r["shift"][i]), "scale" if v == "group_scale" else "l2") for i in range(nq)])
            np.testing.assert_allclose(got, ref, rtol=0, atol=1e-10)
            for i in range(nq):
                assert btraj[int(r["frame"][i])] != qtraj[i] and subsets[s][int(r["frame"][i])]
    if family != "kuramoto_sivashinsky":
        g = res[("group", "all")]
        assert int(g["frame"][2]) == 7 and OV.exact_distance(Q[2], Bk[7], els[int(g["element"][2])][1], int(g["sign"][2]), int(g["shift"][2])) < 1e-12


def test_navier_stokes_group_respects_the_forcing_and_the_other_groups():
    els = OV.family_elements("navier_stokes", (32, 32))
    assert [e[0] for e in els] == ["id", "rot180", "transpose", "antitranspose"] and [e[2] for e in els] == [(1,), (1,), (-1,), (-1,)]
    f = OV.ns_forcing(32, 32)
    for name, fn, signs, sh in els:
        assert len(sh) == 32
        for t in sh:
            np.testing.assert_allclose(np.roll(signs[0] * fn(f), np.unravel_index(int(t), (32, 32)), axis=(0, 1)), f, atol=1e-12)
    assert sorted(int(t) for t in els[0][3]) == sorted(ty * 32 + tx for ty in range(32) for tx in range(32) if (tx + ty) % 32 == 0)
    assert len(OV.family_elements("heat", (8, 8))) == 8 and all(e[2] == (1, -1) and e[3] is None for e in OV.family_elements("heat", (8, 8)))
    assert [e[0] for e in OV.family_elements("burgers", (8, 8))] == ["id", "transpose", "rot180", "antitranspose"]
    ks = OV.family_elements("kuramoto_sivashinsky", (16,))
    x = np.arange(16.0)
    assert [e[0] for e in ks] == ["id", "flip"] and np.array_equal(ks[1][1](x), np.roll(x[::-1], 1)) and ks[1][1](x)[0] == 0.0
    with pytest.raises(ValueError):
        OV.family_elements("poisson", (8, 8))


def test_exact_distance_cliffs_delta_and_two_sample_on_known_inputs():
    rng = np.random.default_rng(1)
    q = rng.standard_normal((6, 6))
    v = -np.roll(np.rot90(q, 1), (2, 3), axis=(0, 1))
    els = dict((n, fn) for n, fn, _s, _sh in OV.family_elements("heat", (6, 6)))
    assert min(OV.exact_distance(q, v, els["rot270"], s, t) for s in (1, -1) for t in range(36)) < 1e-12
    assert OV.exact_distance(q, 3.0 * q, lambda x: x, 1, 0, "scale") < 1e-12
    assert OV.cliffs_delta([1, 2, 3], [1, 2, 3]) == 0.0 and OV.cliffs_delta([5, 6], [1, 2]) == 1.0 and OV.cliffs_delta([1], [2]) == -1.0
    assert OV.cliffs_delta([1, 2], [2]) == -0.5                                  # ties count zero
    a, b = rng.standard_normal(30), rng.standard_normal(40)
    assert abs(OV.cliffs_delta(a, b) - float(np.sign(a[:, None] - b[None, :]).mean())) < 1e-12
    pytest.importorskip("scipy")
    x = np.linspace(0.1, 1.0, 30)
    st = OV.two_sample(x, x.copy(), ["a"] * 30, ["a"] * 30, boot=200)
    assert st["median_diff"] == 0.0 and st["ks_statistic"] == 0.0 and st["ks_p"] == 1.0 and st["cliffs_delta"] == 0.0
    assert st["median_diff_ci95"][0] <= 0.0 <= st["median_diff_ci95"][1] and st["by_regime"]["a"]["n_dev"] == 30
    far = OV.two_sample(x, x + 10.0, boot=100)
    assert far["ks_statistic"] == 1.0 and far["cliffs_delta"] == 1.0 and far["share_test_below_dev_q01"] == 0.0
    assert abs(far["median_diff"] - 10.0) < 1e-12 and far["cliffs_delta_boot"] == 100


def test_exact_hashes_detect_planted_duplicates():
    rng = np.random.default_rng(10)
    traj = rng.standard_normal((10, 5, 6, 6, 1)).astype(np.float32)
    train, test = np.arange(7), np.arange(7, 10)
    traj[8, 0] = traj[2, 3]                                       # a test initial state equals a stored training frame
    traj[9, 4] = traj[1, 0]                                       # a later test frame equals a training frame
    traj[3, 1] = traj[4, 2]                                       # a duplicate inside the bank
    au = OV.exact_audit(traj, train, test)
    assert au["hash_hits_u0"] == 1 and au["numerically_equal_hits_u0"] == 1
    assert au["hits"][0] == {"test_index": 8, "train_index": 2, "train_frame": 3, "numerically_equal": True}
    assert au["hash_hits_later_test_frames"] == 1 and au["bank_frames"] == 35 and au["duplicate_bank_frames"] == 1
    assert au["test_duplicates_among_themselves"] == 0
    assert OV.frame_hash(traj[8, 0]) == hashlib.sha256(np.asarray(traj[2, 3], dtype="<f4").tobytes()).hexdigest()


def test_near_blocked_equals_a_brute_force_search():
    rng = np.random.default_rng(13)
    q, bank = rng.standard_normal((4, 20)), rng.standard_normal((11, 20))
    nb = OV.near_blocked(q, bank, block=3)
    for i in range(4):
        d = np.sqrt(((q[i] - bank) ** 2).sum(1)) / np.sqrt((q[i] ** 2).sum())
        c = bank @ q[i] / (np.linalg.norm(bank, axis=1) * np.linalg.norm(q[i]))
        assert nb["arg"][i] == int(np.argmin(d)) and abs(nb["raw"][i] - d.min()) < 1e-12
        assert nb["cos_arg"][i] == int(np.argmax(c)) and abs(nb["cos_best"][i] - c.max()) < 1e-12


def paper_family(n=30, nt=5, h=6, seed=4):
    rng = np.random.default_rng(seed)
    traj = rng.standard_normal((n, nt, h, h, 1)).astype(np.float32)
    metas = [{"sample_id": "seed-H/heat/periodic/smooth_grf/%s/%05d" % (REG3[k % 3], k), "regime": REG3[k % 3], "seed": 1000 + k} for k in range(n)]
    return traj, metas


def test_development_bands_edges_and_assignment():
    dev_all = np.linspace(0.1, 1.0, 50)
    b = OV.development_bands(dev_all, dev_all + 0.1, ["low"] * 25 + ["high"] * 25)
    edges = OV.band_edges(b)
    assert edges[0] == 0.0 and edges[1] == OV.TOL_EXACT and edges[-1] == float("inf") and edges == sorted(edges) and len(edges) == 7
    assert OV.band_index(0.0, edges) == 0 and OV.band_index(5.0, edges) == len(edges) - 2
    assert b["q"]["0.5"] == float(np.quantile(dev_all, 0.5)) and set(b["dev_by_regime"]) == {"high", "low"} and b["dev_min"] == 0.1


def test_near_state_audit_freezes_bands_first_and_finds_a_planted_copy(tmp_path):
    pytest.importorskip("scipy")
    traj, metas = paper_family()
    train, test = np.arange(24), np.arange(24, 30)
    dev_train, dev_val = np.arange(18), np.arange(18, 24)
    OV.check_partition(train, dev_train, dev_val, test)
    traj[26, 0] = traj[3, 2]
    out = OV.near_state_audit(traj, metas, train, dev_train, dev_val, test, pde="heat", bands_out=tmp_path / "bands.json")
    assert json.loads((tmp_path / "bands.json").read_text(encoding="utf-8"))["q"] == out["bands"]["q"]
    row = {r[1]: r for r in out["rows"]}[metas[26]["sample_id"]]
    assert row[3] == 0.0 and row[8] == metas[3]["sample_id"] and row[9] == 2 and row[14] == 0
    assert sum(out["near"]["counts_all_frames"]) == len(test) and out["near"]["quantiles_all"]["0"] == 0.0
    assert set(out["near"]) >= {"ks_same_bank", "ks_test_vs_dev_control", "match_frame_hist_all", "limit"}
    with pytest.raises(FileExistsError):                          # the frozen bands are written once
        OV.near_state_audit(traj, metas, train, dev_train, dev_val, test, pde="heat", bands_out=tmp_path / "bands.json")
    with pytest.raises(RuntimeError):
        OV.check_partition(train, dev_train[:-1], dev_val, test)


def test_retrieval_reads_observed_cells_only_and_selects_on_development_only():
    traj, metas = paper_family(n=20, nt=6, h=6, seed=8)
    train, test = np.arange(14), np.arange(14, 20)
    dev_train, dev_val = np.arange(10), np.arange(10, 14)
    masks = np.random.default_rng(9).random((20, 6, 6)) < 0.5
    sel = OV.select_on_dev(traj, dev_train, dev_val, masks[dev_val], False)
    assert len(sel["table"]) == 22 and sel["dev_parents"] == 4 and sel["bank_rows"] == 10
    assert sel["dev_score"] == min(sel["table"].values())
    assert "%s|%d|%s" % (sel["mode"], sel["k"], sel["weight"]) == min(sorted(sel["table"]), key=sel["table"].get)
    errs = []
    for j in dev_val:
        m = masks[j].ravel()
        d = [float(((traj[i, 0, ..., 0].ravel().astype(np.float64) - traj[j, 0, ..., 0].ravel()) ** 2 * m).sum() / m.sum()) for i in dev_train]
        best = dev_train[int(np.argmin(d))]
        errs.append(float(SUB.per_record_rel_l2(traj[best, 1:4].astype(np.float64)[None], traj[j, 1:4][None])[0][0]))
    assert abs(sel["table"]["raw|1|uniform"] - float(np.mean(errs))) < 1e-12
    other = traj.copy()
    other[test] = 99.0
    assert OV.select_on_dev(other, dev_train, dev_val, masks[dev_val], False) == sel          # test rows are never read
    bank = OV.Bank(traj, train, False)
    st = traj[test, 0].reshape(len(test), -1).astype(np.float64)
    fm = OV.flat_masks(masks[test], 1)
    hidden = st.copy()
    hidden[~fm] = -7.0
    for x, y in zip(bank.discrepancy(st, fm), bank.discrepancy(hidden, fm)):                  # hidden values take no part
        assert np.array_equal(x, y)
    out = OV.retrieve(traj, bank, test, masks[test], sel)
    assert [o[0] for o in out] == [int(j) for j in test] and all(np.isfinite(o[1]) and len(o[2]) == 3 for o in out)
    ext = OV.Bank(traj, train, True)
    assert ext.x.shape[0] == len(train) * 3 and ext.future([ext.x.shape[0] - 1]).shape == (1, 3, 6, 6, 1)
    view = OV.retrieval_view(traj, dev_train, dev_val, test, masks[dev_val], masks[test], bank, ext)
    assert view["selection"]["t0"] == sel and set(view["per_arm"]) == {"retrieval_t0", "retrieval_ext"} and view["per_arm"]["retrieval_t0"] == out
    assert len(OV.train_mean_future(traj, train, test)) == len(test) and all(o[3] >= 0 for o in OV.oracle_arm(traj, bank, test))


def test_overlap_statistics_round_trip_through_stored_distance_rows(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    traj, metas = paper_family(n=24, nt=5, h=8, seed=11)
    train, test = np.arange(18), np.arange(18, 24)
    data = OV.family_data_2d(traj, metas, train, np.arange(12), np.arange(12, 18), test)
    assert data["Q"].shape == (12, 8, 8) and data["B"].shape == (90, 8, 8) and data["q_part"] == ["dev"] * 6 + ["test"] * 6
    assert set(data["subsets"]) == {"train1800_all", "train1800_exposed", "devtrain1500_all", "devtrain1500_exposed"}
    res = OV.overlap_search(data["Q"], data["B"], data["bank_traj"], data["q_traj"], data["subsets"], "burgers", q_chunk=4, b_chunk=16)
    st = OV.overlap_statistics(data, res, "burgers", boot=60)
    assert st["max_abs_search_minus_exact_distance"] < 1e-9 and len(st["rows"]) == 12 * 4 * 3
    assert all(r[8] != r[2] for r in st["rows"] if r[1] == "dev")          # a development query never matches its own trajectory
    assert all(v["unmatched_queries"] == 0 for v in st["statistics"].values())
    p = tmp_path / "distances.csv.gz"
    with gzip.open(p, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(OV.DISTANCES_HEAD)
        w.writerows(st["rows"])
    again = OV.statistics_from_distances(OV.read_distance_rows(p), frames=5, boot=60)
    assert again["nearest_frame_index"] == st["nearest_frame_index"]
    assert again["statistics"] == {k: {kk: vv for kk, vv in v.items() if kk != "unmatched_queries"} for k, v in st["statistics"].items()}
    rep = OV.run({"distances": str(p), "frames": 5, "boot": 60})
    json.dumps(rep, allow_nan=False)
    assert rep["mode"] == "distances" and set(rep["statistics"]) == set(again["statistics"]) and rep["family"] == "burgers"
    table = OV.read_distances(p)
    assert table.distinct("part") == ["dev_val", "test"] and "devtrain1500_exposed|group" in table.distinct("view")


def test_ks_family_data_and_a_planted_parity_image():
    pytest.importorskip("torch")
    u = np.random.default_rng(12).standard_normal((12, 4, 16))
    ids = ["k%02d" % i for i in range(12)]
    split = ["train"] * 6 + ["validation"] * 3 + ["test"] * 3
    u[9, 0] = -np.roll(u[2, 1][::-1], 1)                        # the parity image (x, u) -> (-x, -u) of training frame (2, 1)
    data = OV.family_data_ks(u, ids, split, frame_dt=0.5)
    assert data["Q"].shape == (6, 16) and data["B"].shape == (24, 16) and data["q_part"] == ["dev"] * 3 + ["test"] * 3
    assert set(data["subsets"]) == {"train1800_all", "train1800_exposed"} and data["receipt"]["frame_dt"] == 0.5
    res = OV.overlap_search(data["Q"], data["B"], data["bank_traj"], data["q_traj"], data["subsets"], "kuramoto_sivashinsky", q_chunk=2, b_chunk=5)
    g = res[("group", "train1800_all")]
    q = data["q_ids"].index("k09")
    els = OV.family_elements("kuramoto_sivashinsky", (16,))
    assert int(g["frame"][q]) == 2 * 4 + 1 and els[int(g["element"][q])][0] == "flip" and int(g["sign"][q]) == -1
    assert OV.exact_distance(data["Q"][q], data["B"][int(g["frame"][q])], els[1][1], int(g["sign"][q]), int(g["shift"][q])) < 1e-12
    with pytest.raises(RuntimeError):
        OV.family_data_ks(u, ids, ["train"] * 12)


def test_lineage_time_offsets_and_overlap_readers(tmp_path):
    metas = [{"sample_id": "s%d" % k, "seed": k % 7, "regime": "low", "stored_time_values": [0.0, 0.1, 0.2, 0.3, 0.4]} for k in range(10)]
    assert OV.split_lineage(metas, [0, 1, 2, 3, 4], [5, 6, 7, 8, 9]) == {"generator_seed_overlap_train_test": 3, "distinct_seeds_train": 5,
                                                                         "distinct_seeds_test": 5, "sample_id_overlap": 0}
    to = OV.time_offsets(metas, range(10))
    assert to["distinct_time_grids"] == 1 and to["distinct_offset_patterns"] == 1 and to["uniform_within_record"] is True
    assert OV.extended_bank_allowed(to, to, 15) and not OV.extended_bank_allowed(to, to, 4)
    assert OV.time_offsets([{"sample_id": "x"}], [0])["distinct_time_grids"] is None
    p = tmp_path / "retrieval_per_record.csv.gz"
    with gzip.open(p, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(OV.RETRIEVAL_HEAD)
        w.writerow(["heat", "R50", "retrieval_t0", "a", "low", 0.2, 0.1, 0.2, 0.3, 5, 0.01])
        w.writerow(["heat", "any", "oracle_full_t0", "a", "low", 0.3, 0.1, 0.2, 0.3, 7, 0.02])
        w.writerow(["heat", "any", "train_mean_future", "a", "low", 0.9, 0.8, 0.9, 1.0, -1, ""])
    t = OV.read_retrieval(p)
    assert t.filter(method="retrieval_obs").distinct("method_status") == ["reference"]
    assert t.filter(method="retrieval_obs").distinct("permissions") == [("P-FCST",)]
    orc = t.filter(method="diag:oracle_full_u0")
    assert orc.distinct("method_status") == ["privileged_diagnostic"] and orc.distinct("permissions") == [("P-ORACLE",)]
    with pytest.raises(B.PoolingError):
        B.rank({"diag:oracle_full_u0": (0.3, {"cohort": "rev", "method_status": "privileged_diagnostic"})})
    q = tmp_path / "near_states.csv.gz"
    with gzip.open(q, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(OV.NEAR_STATES_HEAD)
        w.writerow(["heat", "a", "low", 0.3, 0.3, 0.9, 1.0, 0.95, "b", 3, "low", 0.35, 2, 0.4, 3])
    ns = OV.read_near_states(q)
    assert len(ns) == 8 and ns.filter(metric="raw_all").values() == {"a": 0.3} and ns.distinct("cohort") == ["rev"]
    assert set(OV.frozen_definition()["groups"]) == set(OV.OVERLAP_FAMILIES) and "missing" in SUB.frozen_definition()


# ================================================================================================================ campaign fixtures (bridge)
def test_fixture_thinned_masks_and_scorer_equal_reb():
    b = bundle("reb")
    from pdeobs.revision import v2masks as VM
    acq = VM.protocol_mask("U4096", "poisson", PAR[0], rep=0, n=128)
    for d in (0, 7):
        got = CB.call(b, "reb.thin:thin_mask", acq, 256, dataset=SUB.PO, parent=PAR[0], source_view="U4096", draw=d).value
        assert np.array_equal(got, T.thin_mask(acq, 256, dataset=SUB.PO, parent=PAR[0], source_view="U4096", draw=d))      # T0
    rng = np.random.default_rng(21)
    p = rng.standard_normal((5, 3, 6, 6, 1)).astype(np.float32)
    t = rng.standard_normal((5, 3, 6, 6, 1)).astype(np.float32)
    joint, hor = CB.call(b, "reb.common:per_record_rel_l2", p, t).value
    mine = SUB.per_record_rel_l2(p, t)
    assert np.array_equal(joint, mine[0]) and np.array_equal(hor, mine[1])                                              # bitwise


def test_fixture_historical_analysis_equals_reb_sub_aggregate(tmp_path):
    b = bundle("reb", stack=True)
    ids, reg = ids_regimes(12)
    arms = old_model_arms(ids, {"R65": 1.5, "R80": 1.2}, {"R65": 1.1, "R80": 1.4})
    for d in range(8):
        arms["proj_R80__d%d" % d] = {s: 1.0 + 0.002 * d + 0.01 * j for j, s in enumerate(ids)}
    p = tmp_path / "per_record" / "grid__poisson__fno__R50.csv.gz"
    write_rows(p, "m", arms, reg, {"direct_R50": {s: (0.1, 0.2, 0.3) for s in ids}})
    got = CB.call(b, "reb.sub_aggregate:analyse", str(p), "old").value
    close(got, SUB.analyse(p, "old"), 0.0)                                       # identical arithmetic: exact
    v2 = tmp_path / "per_record" / "v2__V4C__poisson__ell0025__fno__U256__s1101.csv.gz"
    write_rows(v2, "v", v2_model_arms(ids), reg)
    close(CB.call(b, "reb.sub_aggregate:analyse", str(v2), "v2").value, SUB.analyse(v2, "v2"), 0.0)


def test_fixture_sub_cell_equals_rex():
    b = bundle("rex", stack=True)
    ids, reg = ids_regimes()
    arms = old_model_arms(ids, {"R65": 1.5, "R80": 1.2}, {"R65": 1.1, "R80": 1.4})
    spec = {s: 0.9 + 0.01 * j for j, s in enumerate(ids)}
    for dense, sp in (("R65", spec), ("R80", None)):
        got = CB.call(b, "rex.stageF:sub_cell", arms, reg, "grid", dense, sp, boot=200).value
        close(got, SUB.sub_cell(arms, reg, "grid", dense, sp, boot=200), 0.0)
    v2 = v2_model_arms(ids)
    close(CB.call(b, "rex.stageF:sub_cell", v2, reg, "v2", "U4096", None).value, SUB.sub_cell(v2, reg, "v2", "U4096", None), 0.0)
    for tid in ("v2__X5F__V4C__poisson__ell0025__fno__U256__s1101__nearest", "seed__heat__deeponet__R50__s1102", "v2__N5MXR6__ns__ell009__fno__s1103"):
        assert CB.call(b, "rex.stageF:parse_sub_task", tid).value == SUB.parse_sub_task(tid)


def test_fixture_step_sub_equals_rex_end_to_end(tmp_path):
    b = bundle("rex", stack=True)
    src, _ids, _reg, _v2 = rev_sub_root(tmp_path)
    root = tmp_path / "rex_root"
    CB.run_module(b, "rex.stageF", ["freeze", "--study", "sub"], env={"REX_ROOT": str(root)}, workdir=tmp_path / "w_freeze")
    CB.run_module(b, "rex.stageF", ["sub", "--sub-root", str(src)], env={"REX_ROOT": str(root)}, workdir=tmp_path / "w_sub")
    out = next(p for p in (root / "results" / "stageF" / "sub").iterdir() if (p / "sub_cells.csv").exists())
    stored = SUB.read_sub_cells(out / "sub_cells.csv")
    summary = json.loads((out / "sub_summary.json").read_text(encoding="utf-8"))
    mine = SUB.run({"rev_sub_root": str(src), "historical": False})
    assert len(stored) == mine["cells"] == summary["cells"]
    for row, r in zip(stored, mine["rows"]):
        for k, v in zip(SUB.SUB_HEAD, r):
            close(row[k], v if k not in SUB._STR_COLS else ("" if v is None else str(v)), 0.0, k)
    for key in ("tally", "flags", "flag_cells", "full_cells_with_unrepaired_bound", "full_cells_bound_le_010", "full_cells_max_bound",
                "seed_level", "missing", "population"):
        close(mine[key], summary[key], 0.0, key)
    close(mine["checks"], summary["checks"], 0.0, "checks")


def test_fixture_overlap_search_and_statistics_equal_rex():
    b = bundle("rex")
    pytest.importorskip("torch")
    rng = np.random.default_rng(31)
    for family, shape in (("heat", (8, 8)), ("navier_stokes", (8, 8)), ("kuramoto_sivashinsky", (16,))):
        Q = rng.standard_normal((5,) + shape)
        Bk = rng.standard_normal((12,) + shape)
        btraj = np.repeat(np.arange(10, 14), 3)
        qtraj = np.array([10, 11, 99, 98, 97])
        subsets = {"all": np.ones(12, dtype=bool), "exposed": np.tile(np.arange(3), 4) < 2}
        kw = dict(device="cpu", q_chunk=2, b_chunk=5, raw_chunk=7)
        got = CB.call(b, "rex.stageF:overlap_search", Q, Bk, btraj, qtraj, subsets, family, **kw).value
        mine = OV.overlap_search(Q, Bk, btraj, qtraj, subsets, family, **kw)
        assert set(got) == set(mine) and got["_elements"] == mine["_elements"]
        for key, r in mine.items():
            if key != "_elements":
                for kk, arr in r.items():
                    assert np.array_equal(got[key][kk], arr), (family, key, kk)                                       # bitwise
    f = OV.ns_forcing(16, 16)
    assert np.array_equal(CB.call(b, "rex.stageF:ns_forcing", 16, 16).value, f)
    g = np.rot90(f, 2)
    assert np.array_equal(CB.call(b, "rex.stageF:allowed_shifts", f, g).value, OV.allowed_shifts(f, g))
    x, y = rng.standard_normal(40), rng.standard_normal(30)
    assert CB.call(b, "rex.stageF:cliffs_delta", x, y).value == OV.cliffs_delta(x, y)


def test_fixture_two_sample_equals_rex():
    b = bundle("rex", stack=True)
    pytest.importorskip("scipy")
    rng = np.random.default_rng(32)
    dev, test = rng.random(40), rng.random(35) + 0.05
    dreg, treg = [REG3[i % 3] for i in range(40)], [REG3[i % 3] for i in range(35)]
    close(CB.call(b, "rex.stageF:two_sample", dev, test, dreg, treg, boot=200).value, OV.two_sample(dev, test, dreg, treg, boot=200), 0.0)


def test_fixture_near_states_hashes_and_retrieval_selection_equal_reb():
    b = bundle("reb")
    rng = np.random.default_rng(33)
    q, bank = rng.standard_normal((6, 30)), rng.standard_normal((17, 30))
    got = CB.call(b, "reb.overlap:near_blocked", q, bank, block=4).value
    for k, arr in OV.near_blocked(q, bank, block=4).items():
        assert np.array_equal(got[k], arr), k
    traj = rng.standard_normal((10, 5, 6, 6, 1)).astype(np.float32)
    traj[8, 0] = traj[2, 3]
    close(CB.call(b, "reb.overlap:exact_audit", traj, np.arange(7), np.arange(7, 10)).value, OV.exact_audit(traj, np.arange(7), np.arange(7, 10)), 0.0)
    traj2, _ = paper_family(n=20, nt=6, h=6, seed=34)
    masks = rng.random((4, 6, 6)) < 0.5
    for ext in (False, True):
        got = CB.call(b, "reb.overlap:select_on_dev", traj2, np.arange(10), np.arange(10, 14), masks, ext).value
        close(got, OV.select_on_dev(traj2, np.arange(10), np.arange(10, 14), masks, ext), 0.0)


# ================================================================================================================ data-gated replays
def test_data_rev_sub_v1_verdicts_and_repair_fractions_replay():
    """R12 (T1): per panel the first analysed thinned model of rev_sub_v1, recomputed from its stored per-record file."""
    root = results("PDEOBS_BENCH_REB_RESULTS", "rev_sub_v1")
    models = json.loads((root / "analysis.json").read_text(encoding="utf-8"))["models"]
    picks = []
    for prefix in ("grid__", "seed__", "v2__"):
        cands = sorted(t for t, m in models.items() if t.startswith(prefix) and any(k.startswith("thin_") for k in m)
                       and (root / "per_record" / (t + ".csv.gz")).exists())
        picks += cands[:1]
    assert picks, "no analysed thinned model in rev_sub_v1/analysis.json"
    for tid in picks:
        a = SUB.analyse(root / "per_record" / (tid + ".csv.gz"), "v2" if tid.startswith("v2__") else "old")
        stored = models[tid]
        for key in [k for k in stored if k.startswith(("thin_", "ens8_minus_single_"))]:
            close(a[key], stored[key], 1e-12, "%s/%s" % (tid, key))                   # verdicts, repair fractions, intervals
        close(a["arms"], stored["arms"], 1e-12, "%s/arms" % tid)


def test_data_rev_sub_v1_tally_and_summary_replay():
    """R12 (T1): reb.sub_aggregate over every stored per-record file (B 2000; CPU about 1-3 min) against tally.json and
    summary.csv."""
    root = results("PDEOBS_BENCH_REB_RESULTS", "rev_sub_v1")
    hist = SUB.aggregate_historical(root)
    assert hist["tally"] == json.loads((root / "tally.json").read_text(encoding="utf-8"))
    stored = SUB.read_summary_csv(root / "summary.csv")
    assert len(stored) == len(hist["rows"])
    for row, r in zip(stored, hist["rows"]):
        for k, v in zip(SUB.SUMMARY_HEAD, r):
            close(row[k], v, 1e-12, "%s/%s/%s" % (r[0], r[1], k))


def test_data_thinned_mask_digests_equal_the_stored_blocks_grid():
    """R12 (T0): the thinned-mask block digests of one grid model equal the mask_digest stored in
    rev_sub_v1/blocks/<task>.json for all 2 x 8 thinned arms (acquired masks from the paper seed chain, ids only)."""
    root = results("PDEOBS_BENCH_REB_RESULTS", "rev_sub_v1")
    grid = sorted(p.name[:-7] for p in (root / "per_record").glob("grid__*__R50.csv.gz"))
    assert grid, "no grid R50 per-record file"
    tid = grid[0]
    pde = tid.split("__")[1]
    arms, _hor, _reg = SUB.read_rows(root / "per_record" / (tid + ".csv.gz"))
    expected = list(arms["direct_R50"])                                     # the stored row order is the expected order
    blocks = json.loads((root / "blocks" / (tid + ".json")).read_text(encoding="utf-8"))["blocks"]
    lay = SUB.grid_layouts(expected, views=("R65", "R80"))
    for v in ("R65", "R80"):
        SUB.check_acquired(lay[v], v, "grid")
        for d in range(8):
            tm = SUB.thinned_masks(lay[v], SUB.VIEW_COUNT["R50"], dataset="old_" + pde, source_view=v, draw=d)
            assert SUB.masks_digest(tm, expected) == blocks["thin_%s_to_R50__d%d" % (v, d)]["mask_digest"], (tid, v, d)


def test_data_thinned_mask_digests_equal_the_stored_blocks_v2():
    """R12 (T0): the same for one V2 model (Poisson rough P4 Voronoi U256 s1101; parents from the V2 test split)."""
    root = results("PDEOBS_BENCH_REB_RESULTS", "rev_sub_v1")
    v2root = results("PDEOBS_BENCH_V2_ROOT")
    from pdeobs.revision import v2masks as VM
    run = "P4__poisson__ell0025__voronoi_cnn__U256__s1101"
    arms, _hor, _reg = SUB.read_rows(root / "per_record" / ("v2__%s.csv.gz" % run))
    expected = list(arms["direct_U256"])
    ds = B.dataset("v2:poisson_ell0025_ref128", root=v2root, part="test")
    parent = dict(zip(ds.ids, ds.parent_ids))
    blocks = json.loads((root / "blocks" / ("v2__%s.json" % run)).read_text(encoding="utf-8"))["blocks"]
    for src in SUB.SOURCES:
        acq = {s: VM.protocol_mask("U%d" % src, "poisson", parent[s], rep=0, n=128) for s in expected}
        for d in range(8):
            tm = SUB.thinned_masks(acq, SUB.K, dataset=SUB.PO, source_view="U%d" % src, draw=d, parents=parent)
            assert SUB.masks_digest(tm, expected) == blocks["thin_U%d_to_256__d%d" % (src, d)]["mask_digest"], (run, src, d)


def test_data_stagef_sub_cells_replay():
    """R12 / R04 (T1): three stored stage F cells (first grid, seed and V2 task of rev_sub_v1) recomputed from the stored
    per-record files: every column of sub_cells.csv."""
    reb = results("PDEOBS_BENCH_REB_RESULTS", "rev_sub_v1")
    sub_dir = results("PDEOBS_BENCH_REX_RESULTS", "stageF", "sub")
    runs = sorted(d for d in sub_dir.iterdir() if (d / "sub_cells.csv").exists())
    if not runs:
        pytest.skip("no stageF/sub/<utc>/sub_cells.csv")
    stored = SUB.read_sub_cells(runs[-1] / "sub_cells.csv")
    want = []
    for kind in ("grid", "seed", "v2"):
        rows = [r for r in stored if r["panel"] == kind and r["cohort"] == SUB.HISTORICAL]
        want += sorted({r["task"] for r in rows})[:1]
    files = SUB.task_files(reb)
    keep = set(want)
    for t in want:                                                   # the specialists of the wanted grid / seed tasks
        p = t.split("__")
        if p[0] in ("grid", "seed"):
            keep |= {"__".join(p[:3] + [v] + p[4:]) for v in ("R65", "R80")}
    keep |= {t for t, _p, _c in files if t.startswith("v2__") and SUB.parse_sub_task(t)["protocol"] in ("U1024", "U4096")}   # candidate references
    spec, refs, models = SUB.classify_tasks([f for f in files if f[0] in keep])
    analysis = json.loads((reb / "analysis.json").read_text(encoding="utf-8"))
    out = SUB.stagef_cells([m for m in models if m[0] in want], spec, refs, analysis)
    mine = {(r[0], r[8]): r for r in out["rows"]}
    checked = 0
    for row in stored:
        key = (row["task"], row["dense_view"])
        if key not in mine:
            continue
        for k, v in zip(SUB.SUB_HEAD, mine[key]):
            close(row[k], v if k not in SUB._STR_COLS else ("" if v is None else str(v)), 1e-12, "%s/%s" % (key, k))
        checked += 1
    assert checked == 2 * len(want)


def test_data_overlap_statistics_replay():
    """R13 (T1): per family, the stored stage F statistics of the raw / group cells recomputed from the stored per-query
    distances (distances.csv.gz) with the same resamples; the devtrain1500 raw cell against rev_overlap_v1 ks_same_bank."""
    pytest.importorskip("scipy")
    ov = results("PDEOBS_BENCH_REX_RESULTS", "stageF", "overlap")
    reb = os.environ.get("PDEOBS_BENCH_REB_RESULTS")
    checked = 0
    for fam in OV.OVERLAP_FAMILIES:
        d = ov / fam
        if not ((d / "summary.json").exists() and (d / "distances.csv.gz").exists()):
            continue
        summ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        frames = len(next(iter(summ["nearest_frame_index"].values()))["hist"]) if summ.get("nearest_frame_index") else None
        keys = [k for k in ("train1800_all|raw", "train1800_all|group", "devtrain1500_all|raw") if k in summ["statistics"]]
        out = OV.statistics_from_distances(OV.read_distance_rows(d / "distances.csv.gz"), frames=frames, keys=keys)
        for k in keys:
            close(out["statistics"][k], {kk: vv for kk, vv in summ["statistics"][k].items() if kk != "unmatched_queries"}, 1e-12, "%s/%s" % (fam, k))
            for part in ("dev", "test"):
                fk = "%s|%s" % (k, part)
                if fk in summ["nearest_frame_index"]:
                    close(out["nearest_frame_index"][fk], summ["nearest_frame_index"][fk], 0.0, fk)
        if reb and fam != "kuramoto_sivashinsky" and (Path(reb) / "rev_overlap_v1" / fam / "report.json").exists():
            rep = OV.historical_replay(out["statistics"], Path(reb) / "rev_overlap_v1" / fam / "report.json")["replay"]
            for name in ("median_test_same_bank", "median_dev_control"):
                mine, old = rep[name]
                assert abs(mine - old) <= 1e-10 * max(1.0, abs(old)), (fam, name, mine, old)
            assert abs(rep["ks_statistic"][0] - rep["ks_statistic"][1]) <= 1e-12, (fam, rep["ks_statistic"])
        checked += 1
    if not checked:
        pytest.skip("no stage F overlap family with summary.json and distances.csv.gz")


def test_data_rev_overlap_near_states_replay():
    """R13 (T1): the stored near-state quantiles and band counts of rev_overlap_v1 recomputed from near_states.csv.gz and bands.json."""
    reb = results("PDEOBS_BENCH_REB_RESULTS", "rev_overlap_v1")
    checked = 0
    for pde in ("heat", "reaction_diffusion", "burgers", "navier_stokes"):
        d = reb / pde
        if not all((d / f).exists() for f in ("near_states.csv.gz", "report.json", "bands.json")):
            continue
        t = OV.read_near_states(d / "near_states.csv.gz")
        near = json.loads((d / "report.json").read_text(encoding="utf-8"))["near"]
        bands = json.loads((d / "bands.json").read_text(encoding="utf-8"))
        vals = {m: [r["value"] for r in t.rows if r["metric"] == m] for m in ("raw_all", "raw_exposed", "raw_t0", "amp_all", "cos_all", "cos_best_all")}
        for m, key in (("raw_all", "quantiles_all"), ("raw_exposed", "quantiles_exposed"), ("raw_t0", "quantiles_t0"), ("amp_all", "quantiles_amp_all"),
                       ("cos_all", "quantiles_cos_all"), ("cos_best_all", "quantiles_cos_best_all")):
            close(OV.quant(vals[m]), near[key], 1e-12, "%s/%s" % (pde, key))
        edges = OV.band_edges(bands)
        assert np.histogram(vals["raw_all"], bins=edges)[0].tolist() == near["counts_all_frames"], pde
        assert np.histogram(vals["raw_exposed"], bins=edges)[0].tolist() == near["counts_exposed"], pde
        checked += 1
    if not checked:
        pytest.skip("no rev_overlap_v1/<pde> with near_states.csv.gz, report.json and bands.json")
