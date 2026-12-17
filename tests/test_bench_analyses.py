"""pdeobs.bench phase-1 analyses: deployment risk, transfer cost D / C, information measures (synthetic)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from pdeobs import bench as B
from pdeobs.bench.analyses import deploy as DP
from pdeobs.bench.analyses import info as INF
from pdeobs.bench.analyses import transfer as TR
from pdeobs.revision.stats import ParentResamples, matched_offpattern

IDS = [f"rev8k-v2/poisson/{g}/{k:05d}/ell0025" for g in ("low", "medium", "high") for k in range(10)]
REG = {i: i.split("/")[2] for i in IDS}


def _per(rng, offsets):
    per = {}
    for proto, off in offsets.items():
        for s in DP.SEEDS:
            per[(proto, s)] = {w: {i: float(off.get(w, 0.3) + 0.01 * rng.random()) for i in IDS} for w in DP.DESTINATIONS["v2"]}
    return per


def test_deploy_risk_uses_declared_weights_on_common_records():
    per_dest = {"U256": {"a": 1.0, "b": 2.0}, "C256": {"a": 3.0, "b": 4.0, "c": 9.0}}
    r = DP.deploy_risk(per_dest, {"U256": 0.5, "C256": 0.5})
    assert r == {"a": 2.0, "b": 3.0}
    with pytest.raises(ValueError):
        DP.deploy_risk(per_dest, {"U256": 0.5, "C256": 0.6})


def test_matrix_stats_population_policies_collection_and_pairing():
    rng = np.random.default_rng(0)
    offs = {"U256": {"U256": 0.1}, "C256": {"C256": 0.1}, "L256": {"L256": 0.1}, "MXR3_K256": {"U256": 0.12, "C256": 0.12, "L256": 0.12}}
    per = _per(rng, offs)
    w = DP.WEIGHTINGS["equal"]["v2"]
    out = DP.matrix_stats(per, list(offs), "MXR3_K256", w, REG, DP.SEEDS, {d: d for d in w}, boot=200)
    assert out["population"]["n"] == len(IDS) and out["policies"] == list(offs)
    for p in offs:
        manual = [np.mean([sum(w[d] * per[(p, s)][d][i] for d in w) for i in IDS]) for s in DP.SEEDS]
        assert np.allclose(out["risks"][p]["per_seed"], manual, rtol=0, atol=1e-14)
    assert out["summary"]["mixed_lowest_seed_mean"] is True and out["collection"]["seed_mean"] < out["risks"]["MXR3_K256"]["seed_mean"]
    pc = out["paired_vs_mixed"]["U256 minus MXR3_K256"]["seed_mean"]
    assert pc["n"] == len(IDS) and pc["mean_diff"] > 0
    del per[("L256", 1102)][("U256")][IDS[0]]                        # a missing record leaves the common population
    out2 = DP.matrix_stats(per, list(offs), "MXR3_K256", w, REG, DP.SEEDS, None, boot=200)
    assert out2["population"]["n"] == len(IDS) - 1


def test_validation_selected_policy_uses_validation_risks_only():
    v = {"U256": [{"U256": {"a": 0.1}, "C256": {"a": 0.5}, "L256": {"a": 0.5}}] * 3,
         "MXR3_K256": [{"U256": {"a": 0.2}, "C256": {"a": 0.2}, "L256": {"a": 0.2}}] * 3}
    sel = DP.validation_selected(v, DP.WEIGHTINGS["equal"]["v2"])
    assert sel["selected"] == "MXR3_K256"


def test_deploy_analysis_entry_and_write_once_report(tmp_path):
    rng = np.random.default_rng(1)
    offs = {"U256": {"U256": 0.1}, "C256": {"C256": 0.1}, "L256": {"L256": 0.1}, "MXR3_K256": {}}
    per = _per(rng, offs)
    cfg = {"kind": "v2", "protocols": list(offs), "per": {f"{p}|{s}": v for (p, s), v in per.items()}, "regimes": REG, "boot": 100}
    rep = B.analyze("deploy", cfg, out=tmp_path / "deploy")
    assert set(rep["results"]) == {"equal", "skew_U256"}
    assert json.loads((tmp_path / "deploy" / "report.json").read_text(encoding="utf-8"))["analysis"] == "deploy"
    with pytest.raises(FileExistsError):
        B.analyze("deploy", cfg, out=tmp_path / "deploy")
    # every analysis entry is served since the phase-3 merge (cost: p3c; static5 / forecast5 / real5: p3d): none is planned any
    # more, so the refusal is checked on a key that has a catalogue entry but no bench implementation (A09, served by the
    # public pdeobs.revision numcheck CLI)
    from pdeobs.bench import analyses as AN
    assert [e.key for e in B.list_entries("analyses") if e.status == "phase2"] == []
    assert {"cost", "t7_confirm", "e4_rpb_paired", "static5", "forecast5", "real5"} <= set(AN.EXECUTABLE)
    with pytest.raises(KeyError, match="no bench implementation"):
        B.analyze("numchecks", {})


def test_transfer_dc_equals_the_revision_statistic():
    rng = np.random.default_rng(3)
    lay = ("U256", "C256", "L256")
    errors = {(p, q): {i: float(0.1 + (0.05 if p != q else 0.0) + 0.01 * rng.random()) for i in IDS} for p in lay for q in lay}
    out = TR.transfer_dc(errors, lay, REG, boot=300, seed=0)
    res = ParentResamples(IDS, REG, boot=300, seed=0)
    ref = matched_offpattern({c: res.vector(v) for c, v in errors.items()}, list(lay), res)
    for k in ("D", "C", "C_over_D", "C_over_D_ci95", "C_minus_D", "C_minus_D_ci95"):
        assert out[k] == ref[k]
    assert out["C_over_D"] > 1 and out["population"]["n"] == len(IDS)


def test_information_measures_match_the_dense_formula_and_are_monotone():
    from pdeobs.revision.information import dense_posterior_risk
    rng = np.random.default_rng(4)
    n, r = 12, 10
    Q, _ = np.linalg.qr(rng.standard_normal((n * n, r)))
    lam = np.sort(rng.random(r))[::-1] + 0.1
    order = rng.permutation(n * n)
    prev = None
    for k in (4, 8, 16, 32):
        mask = np.zeros(n * n, dtype=bool)
        mask[order[:k]] = True
        out = INF.layout_information(mask.reshape(n, n), Q, lam, sigma=0.05)
        dense = dense_posterior_risk(Q, lam, np.flatnonzero(mask), 0.05)
        assert abs(out["posterior_risk"] - dense) < 1e-9 * max(1.0, dense)
        assert 0.0 <= out["information_share"] <= 1.0 and out["K"] == k
        if prev is not None:
            assert out["posterior_risk"] <= prev + 1e-12                   # nested sensors never increase the risk
        prev = out["posterior_risk"]
