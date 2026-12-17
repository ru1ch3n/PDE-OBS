"""Mathematical and numerical checks of pdeobs.revision.information and reproduce/october/analyze_information.py on synthetic arrays."""
from __future__ import annotations

import numpy as np
import pytest

from pdeobs.revision import information as F


def _analysis():
    import importlib.util
    import pathlib
    path = pathlib.Path(__file__).resolve().parents[1] / "reproduce" / "october" / "analyze_information.py"
    spec = importlib.util.spec_from_file_location("analyze_information_for_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def basis(d=64, r=12, seed=0, decay=0.8):
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.normal(size=(d, r)))
    lam = decay ** np.arange(r) * 3.0
    return U, lam


def test_empty_observation_gives_zero_information():
    U, lam = basis()
    L = F.Layout(U, lam, np.zeros(0, dtype=int))
    assert L.posterior_risk(0.1) == pytest.approx(L.prior_risk())
    assert L.posterior_risk_noiseless() == pytest.approx(L.prior_risk())


def test_full_noiseless_observation_leaves_no_modelled_risk():
    U, lam = basis()
    L = F.Layout(U, lam, np.arange(U.shape[0]))
    assert L.posterior_risk_noiseless() == pytest.approx(0.0, abs=1e-9)
    assert L.posterior_risk(1e-7) < 1e-9


def test_sensor_order_changes_neither_risk_nor_prediction():
    U, lam = basis()
    rng = np.random.default_rng(1)
    idx = rng.choice(U.shape[0], 9, replace=False)
    perm = rng.permutation(idx)
    a, b = F.Layout(U, lam, idx), F.Layout(U, lam, perm)
    assert a.posterior_risk(0.05) == pytest.approx(b.posterior_risk(0.05), rel=1e-12)
    mu = rng.normal(size=U.shape[0])
    x = rng.normal(size=U.shape[0])
    np.testing.assert_allclose(a.predict(mu, U, x[idx], 0.01), b.predict(mu, U, x[perm], 0.01), atol=1e-10)


@pytest.mark.parametrize("sigma", [1e-3, 1e-2, 1e-1, 1.0])
def test_nested_sensors_never_increase_the_posterior_risk(sigma):
    U, lam = basis(d=128, r=40)
    order = np.random.default_rng(2).permutation(128)
    prev = np.inf
    for K in (0, 2, 4, 8, 16, 32, 64, 128):
        cur = F.Layout(U, lam, order[:K]).posterior_risk(sigma)
        assert cur <= prev * (1 + 1e-10)
        prev = cur


def test_more_noise_never_decreases_the_posterior_risk():
    U, lam = basis()
    L = F.Layout(U, lam, np.arange(0, 64, 5))
    vals = [L.posterior_risk(s) for s in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)]
    assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:]))


@pytest.mark.parametrize("K", [5, 12, 30, 64])
def test_low_rank_path_equals_the_dense_formula(K):
    U, lam = basis()
    idx = np.random.default_rng(K).choice(U.shape[0], K, replace=False)
    for sigma in (1e-2, 0.3):
        low = F.Layout(U, lam, idx).posterior_risk(sigma)
        assert low == pytest.approx(F.dense_posterior_risk(U, lam, idx, sigma), rel=1e-9)


def test_region_weight_counts_only_the_evaluation_region():
    U, lam = basis(d=64, r=10)
    U = U.copy()
    region = np.ones(64, dtype=bool)
    region[[0, 63]] = False
    U[~region] = 0.0
    U, _ = np.linalg.qr(U)
    g, energy = F.weight_diag(U, lam, region)
    assert energy < 1e-20
    idx = np.arange(1, 60, 7)
    low = F.Layout(U, lam, idx, g=g).posterior_risk(0.05)
    assert low == pytest.approx(F.dense_posterior_risk(U, lam, idx, 0.05, region), rel=1e-9)


def test_monte_carlo_mean_squared_error_equals_the_theory_under_the_declared_prior():
    U, lam = basis(d=128, r=24)
    rng = np.random.default_rng(3)
    idx = rng.choice(128, 16, replace=False)
    sigma = 0.1
    L = F.Layout(U, lam, idx)
    mu = np.zeros(128)
    err = []
    for _ in range(4000):
        x = U @ (np.sqrt(lam) * rng.standard_normal(24))
        z = x[idx] + sigma * rng.standard_normal(16)
        err.append(((L.predict(mu, U, z, sigma * sigma) - x) ** 2).sum())
    assert float(np.mean(err)) == pytest.approx(L.posterior_risk(sigma), rel=0.05)


def test_prediction_reads_only_the_observed_values():
    U, lam = basis()
    idx = np.arange(0, 64, 6)
    L = F.Layout(U, lam, idx)
    x = np.random.default_rng(4).normal(size=64)
    y = x.copy()
    hidden = np.setdiff1d(np.arange(64), idx)
    y[hidden] += 100.0
    mu = np.zeros(64)
    np.testing.assert_array_equal(L.predict(mu, U, x[idx], 0.01), L.predict(mu, U, y[idx], 0.01))


def test_a_uniform_layout_can_hold_less_information_than_a_clustered_one():
    """Sensors on the nodes of the leading mode see nothing of it; the code must not assume that uniform layouts win."""
    d = 128
    t = np.arange(d) / d
    U = np.stack([np.sin(2 * np.pi * 8 * t), np.cos(2 * np.pi * 3 * t)], 1)
    U, _ = np.linalg.qr(U)
    lam = np.array([100.0, 0.01])
    uniform = np.arange(0, d, 8)
    clustered = np.arange(3, 3 + 2 * len(uniform), 2)
    a = F.Layout(U, lam, uniform).posterior_risk(0.01)
    b = F.Layout(U, lam, clustered).posterior_risk(0.01)
    assert a > 10 * b


def test_geometry_matches_brute_force_and_adding_a_sensor_never_hurts():
    rng = np.random.default_rng(5)
    h, w = 24, 24
    region = np.ones((h, w), dtype=bool)
    region[[0, -1], :] = False
    region[:, [0, -1]] = False
    order = rng.permutation(np.flatnonzero(region))
    prev = np.inf
    for K in (4, 8, 16, 32):
        m = np.zeros(h * w, dtype=bool)
        m[order[:K]] = True
        m = m.reshape(h, w)
        g = F.geometry(m, False, region, boundary=True)
        ys, xs = np.nonzero(m)
        yy, xx = np.nonzero(region)
        d2 = ((yy[:, None] - ys[None, :]) ** 2 + (xx[:, None] - xs[None, :]) ** 2).min(1).astype(float)
        assert g["q2"] == pytest.approx(d2.mean())
        assert g["fill_distance_max"] == pytest.approx(np.sqrt(d2.max()))
        assert g["K"] == K
        assert g["q2_with_boundary"] <= g["q2"] + 1e-12
        assert g["q2"] <= prev + 1e-12
        prev = g["q2"]


def test_geometry_uses_the_torus_for_periodic_families():
    m = np.zeros((16, 16), dtype=bool)
    m[0, 0] = True
    r = np.ones((16, 16), dtype=bool)
    assert F.geometry(m, True, r)["fill_distance_max"] == pytest.approx(np.sqrt(8 ** 2 + 8 ** 2))
    assert F.geometry(m, False, r)["fill_distance_max"] == pytest.approx(np.sqrt(15 ** 2 + 15 ** 2))


def test_noise_field_is_shared_by_nested_layouts_and_depends_on_identity():
    a = F.noise_field("d", "p", 0, 100)
    np.testing.assert_array_equal(a, F.noise_field("d", "p", 0, 100))
    assert not np.array_equal(a, F.noise_field("d", "q", 0, 100))
    assert not np.array_equal(a, F.noise_field("d", "p", 1, 100))


def test_parent_subset_is_deterministic_balanced_and_blind_to_errors():
    ids = ["s%03d" % i for i in range(90)]
    parents = ["p%03d" % i for i in range(90)]
    regimes = ["a", "b", "c"] * 30
    k1 = F.select_parents(ids, parents, regimes, "x", per_regime=10)
    assert k1 == F.select_parents(ids, parents, regimes, "x", per_regime=10)
    assert len(k1) == 30
    assert all(sum(regimes[i] == r for i in k1) == 10 for r in "abc")
    assert k1 != F.select_parents(ids, parents, regimes, "y", per_regime=10)


def test_within_parent_fit_ignores_parent_levels_and_scores_out_of_sample():
    rng = np.random.default_rng(6)
    groups = np.repeat(np.arange(200), 5)
    x = rng.normal(size=(1000, 1))
    y = 2.5 * x[:, 0] + rng.normal(size=200)[groups] * 10 + 0.01 * rng.normal(size=1000)
    beta = F.fit_within_parent(x, y, groups)
    assert beta[0] == pytest.approx(2.5, abs=0.01)
    r2, sr, st = F.within_parent_r2(x, y, groups, beta)
    assert r2 > 0.999
    assert sr.shape == st.shape == (200,)
    r0, _, _ = F.within_parent_r2(x, y, groups, np.zeros(1))
    assert r0 == pytest.approx(0.0, abs=1e-12)


def test_concordance_counts_agreeing_pairs_and_skips_ties():
    a = np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0], [3.0, 2.0, 1.0]])
    b = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    c = F.concordance(a, b)
    assert c[0] == 1.0 and np.isnan(c[1]) and c[2] == 0.0


def test_deployment_risk_uses_declared_weights_on_common_records():
    deploy_risk = _analysis().deploy_risk
    per = {"U256": {"a": 1.0, "b": 2.0}, "C256": {"a": 3.0, "b": 4.0}, "L256": {"a": 5.0}}
    r = deploy_risk(per, {"U256": 0.5, "C256": 0.25, "L256": 0.25})
    assert set(r) == {"a"}
    assert r["a"] == pytest.approx(0.5 + 0.75 + 1.25)
    with pytest.raises(ValueError):
        deploy_risk(per, {"U256": 0.5, "C256": 0.25})


def test_classical_settings_come_from_the_128_grid_task_only(tmp_path):
    import csv
    classical_selection = _analysis().classical_selection
    d = tmp_path / "results" / "revision_october"
    d.mkdir(parents=True)
    head = ["task", "dataset_id", "view", "method", "mean", "selection"]
    rows = [["V4cls__poisson__ell0025", "v2_poisson_ell0025_ref128", "U256", "gappy_pod_ridge", "0.2", '{"gappy": {"rank": 32, "reg": 0.01}, "cov": {"reg": 1e-06}}'],
            ["V4cls__poisson__ell0025__g64", "v2_poisson_ell0025_ref128", "U256", "gappy_pod_ridge", "0.1", '{"gappy": {"rank": 64, "reg": 0.01}, "cov": {"reg": 1e-06}}']]
    for part, body in (("A", rows), ("B", [])):
        with open(d / ("classical_long.part-%s.csv" % part), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(body)
    s = classical_selection(tmp_path, "v2_poisson_ell0025_ref128")
    assert s["selection"]["U256"]["gappy"]["rank"] == 32
    assert s["stored"][("U256", "gappy_pod_ridge")] == 0.2


def test_report_values_are_finite_or_null():
    import json
    finite_json = _analysis().finite_json
    x = finite_json({"a": np.float64(1.5), "b": [float("nan"), np.int64(3)], "c": {"d": float("inf")}})
    assert x == {"a": 1.5, "b": [None, 3], "c": {"d": None}}
    json.dumps(x, allow_nan=False)


def test_october_rule_ridge_reproduces_the_package_estimator():
    from pdeobs.revision.covariance import CovarianceReconstructor
    rng = np.random.default_rng(7)
    X = rng.normal(size=(200, 12)) @ rng.normal(size=(12, 64))
    rec = CovarianceReconstructor(rank=10).fit(X)
    mask = np.zeros(64, dtype=bool)
    mask[rng.choice(64, 15, replace=False)] = True
    x = X[0]
    reg = 1e-3
    L = F.Layout(rec.U, rec.lam, np.flatnonzero(mask))
    ridge = reg * L.trace_sc() / 15
    np.testing.assert_allclose(L.predict(rec.mu, rec.U, x[mask], ridge), rec.predict(x[mask], mask, reg=reg), atol=1e-8)


def test_break_even_weight_is_the_crossing_of_the_two_linear_risks():
    B = _analysis().break_even_weight
    v = {"U": 0.1, "C": 0.8, "L": 0.6}
    m = {"U": 0.2, "C": 0.4, "L": 0.4}
    w = B(v, m, "U")
    assert 0.0 < w < 1.0
    rv = w * v["U"] + (1 - w) * (v["C"] + v["L"]) / 2
    rm = w * m["U"] + (1 - w) * (m["C"] + m["L"]) / 2
    assert rv == pytest.approx(rm)
    assert B({"U": 0.3, "C": 0.8, "L": 0.6}, m, "U") is None  # not lower even when the whole deployment is its own view
    assert B({"U": 0.1, "C": 0.3, "L": 0.3}, m, "U") == 0.0  # lower at every weight


def test_panel_reads_every_coverage_column_and_calibration_reports_them():
    m = _analysis()
    LAYOUTS, Panel, calibration, design = m.LAYOUTS, m.Panel, m.calibration, m.design
    rows = []
    for s in ("a", "b"):
        for j, v in enumerate(LAYOUTS):
            rows.append({"sample_id": s, "parent_id": "p" + s, "regime": "r", "protocol": v, "mask_sha256": "x", "K": str(256 + j), "q2": str(10.0 + j), "q2_with_boundary": str(9.0 + j), "fill_distance_max": str(5.0 + j), "fill_distance_max_with_boundary": str(4.0 + j), "nearest_distance_p50": str(2.0 + j), "nearest_distance_p90": str(3.0 + j), "posterior_risk": "0.1", "posterior_risk_noiseless": "0.05", "prior_risk": "1.0", "tail_variance": "0.01"})
    P = Panel(rows, LAYOUTS)
    P.classical_eval = {}
    d = design(P, "interp")
    assert {"M0", "M1", "M2", "M12", "M1_boundary", "M1_fill", "M1_p50", "M1_p90"} <= set(d)
    assert np.allclose(d["M1_p90"][1][:, 0], np.log(3.0))
    c = calibration(P)
    assert c["U256"]["nearest_distance_p50"] == 2.0
    assert c["C256"]["nearest_distance_p90"] == 4.0
    assert c["L256"]["q2_with_boundary"] == 11.0
    assert c["G256"]["fill_distance_max_with_boundary"] == 7.0


def test_seed_definition_is_pinned():
    """The noise fields and the parent subsets depend on this construction; a change would change every recorded result."""
    assert F.info_seed("rev_info_noise", "v2_poisson_ell0025_ref128", "p0001", 0) == 872525496699742873
    assert F.info_seed("rev_info_mono", "Poisson rough", "p0001") == 3733083036261839954
    assert F.INFO_SEED_DEFINITION.startswith("sha256(")


def test_cli_requires_the_data_root_for_data_steps(tmp_path, monkeypatch):
    m = _analysis()
    monkeypatch.delenv("PDEOBS_INFO_DATA_ROOT", raising=False)
    monkeypatch.delenv("PDEOBS_INFO_MODELS_ROOT", raising=False)
    with pytest.raises(SystemExit):
        m.main(["fit", "--out", str(tmp_path / "o"), "--repo", str(tmp_path)])
    with pytest.raises(SystemExit):
        m.main(["neural", "--out", str(tmp_path / "o"), "--repo", str(tmp_path), "--data-root", str(tmp_path), "--run", "x"])
