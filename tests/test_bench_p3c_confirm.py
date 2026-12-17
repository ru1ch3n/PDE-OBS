"""pdeobs.bench phase 3c: confirmation and paired statistics (component A10; bench.analyses.confirm): T7 (rev8k/n7stats.py)
and E4 (rev8k/rpbstats.py).

Synthetic tests (CPU, numpy only, a few seconds): hand-checkable per-record tables (constant paired differences, known
means and ratios), the campaign's Slice / paired (verbatim copies below) against the E06 engine the port uses, bootstrap
determinism and the T7 seed rule, the population guards (duplicated ids, incomplete blocks, changed denominators), the C1
table round trip and its negative control, the E4 sections, and the published E4 file's bootstrap against the ported
defaults (the file is in the repository).

Campaign fixtures (skip without PDEOBS_CAMPAIGN_CODE, the directory holding supp/ and rev8k/): a synthetic October root is
written into tmp_path, the campaign modules rev8k.n7stats / rev8k.rpbstats run on it in a separate process
(bench.adapters.campaign, SUPP_ROOT = the synthetic root) and their t7.json / e4.json must equal the bench outputs exactly.

Data-gated tests (receipt R04; skip without their variables): PDEOBS_BENCH_OCT_ROOT (the October root, read only), with
optionally PDEOBS_BENCH_T7_TASK (the T7 task file; default the single queue/tasks/T7stats__*.json of the root),
PDEOBS_BENCH_T7_JSON (the stored t7.json; default runs/<task id>/t7.json), PDEOBS_BENCH_T7_C1_CSV (the audit table
label_t7_c1_1425.csv), PDEOBS_BENCH_E4_JSON (the stored e4.json; default runs/E4stats__poisson__rpb/e4.json). Skips are not
passes."""
from __future__ import annotations

import copy
import glob
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from pdeobs.bench.analyses import confirm as C
from pdeobs.bench.data import PopulationError
from pdeobs.bench.records import PerRecordTable

REPO = Path(__file__).resolve().parents[1]
FINAL = REPO / "results" / "revision_october" / "final_analyses"
SL = ("poisson", "ell009")
IDS = ["p%02d" % k for k in range(12)]
REG = {i: ("low", "medium", "high")[k // 4] for k, i in enumerate(IDS)}
COV = {i: 0.01 * (k + 1) for k, i in enumerate(IDS)}
LABS = ("U256__q0", "C256__q0", "L256__q0")
MID = "P4__poisson__ell009__fno__%s"


# ---------------------------------------------------------------------------------------------------------------- campaign copies
class _CampaignSlice:
    """rev8k/n7stats.py:94-114, verbatim (the reference the port must equal)."""

    def __init__(self, ids, regime, boot, seed):
        self.ids = sorted(ids)
        self.pos = {i: k for k, i in enumerate(self.ids)}
        g = np.asarray([str(regime.get(i)) for i in self.ids])
        rng = np.random.default_rng(seed)
        groups = [np.flatnonzero(g == r) for r in sorted(set(g))]
        self.groups = {str(r): int(len(x)) for r, x in zip(sorted(set(g)), groups)}
        self.R = np.concatenate([rng.choice(x, size=(boot, len(x)), replace=True) for x in groups], axis=1)

    def vec(self, rec):
        v = np.full(len(self.ids), np.nan)
        for i, e in rec.items():
            k = self.pos.get(i)
            if k is not None:
                v[k] = e
        return v


def _campaign_paired(S, a, b):
    """rev8k/n7stats.py:133-149, verbatim."""
    d = a - b
    ok = np.isfinite(d)
    if not ok.any():
        return {"n": 0}
    with np.errstate(invalid="ignore"):
        bm = np.nanmean(d[S.R], axis=1)
    lo, hi = np.nanquantile(bm, [0.025, 0.975])
    return {"n": int(ok.sum()), "mean_diff": float(np.nanmean(d)), "ci95": [float(lo), float(hi)],
            "median_diff": float(np.nanmedian(d)), "share_b_better": float((d[ok] > 0).mean())}


def _t7_inputs():
    """One static slice, 12 parents (4 per regime); cov_n1 = 0.01 (k + 1); the U / C / L specialists err by cov + 0.25 on their
    own view and cov + 0.5 off it, the MXR3 mixture by cov + 0.3; the training mean errs by 1.0 everywhere."""
    nn = {SL: {}}
    for proto in ("U256", "C256", "L256", "MXR3_K256"):
        labs = {}
        for lab in LABS:
            v = lab.split("__")[0]
            d = 0.3 if proto == "MXR3_K256" else (0.25 if v == proto else 0.5)
            labs[lab] = {i: COV[i] + d for i in IDS}
        nn[SL][MID % proto] = {"s1101": labs}
    cl = {SL: {"cov_n1": {lab: dict(COV) for lab in LABS}, "train_mean": {lab: {i: 1.0 for i in IDS} for lab in LABS}}}
    return nn, {SL: dict(REG)}, cl, {SL: dict(REG)}


def _t7(**kw):
    nn, rn, cl, rc = _t7_inputs()
    return C.t7_statistics(nn, rn, cl, rc, boot=kw.pop("boot", 2000), boot_seed=kw.pop("boot_seed", 20261015), task_id="T7stats__test", **kw)


# ---------------------------------------------------------------------------------------------------------------- kernels
def test_describe_by_hand():
    d = C.describe([0.5, 1.0, 2.0, float("nan")], [1.0, 1.0, 1.0, 1.0])
    assert d["n"] == 3 and d["missing_or_nonfinite"] == 1 and d["median"] == 1.0 and d["max"] == 2.0
    assert d["mean"] == pytest.approx(3.5 / 3, rel=1e-15) and d["p90"] == pytest.approx(1.8, rel=1e-15) and d["p95"] == pytest.approx(1.9, rel=1e-15)
    assert d["failure_rate"] == pytest.approx(2 / 3, rel=1e-15)                    # rel L2 >= 1 is a failure (n7stats.py:28)
    assert d["skill_mu"] == pytest.approx(1.0 - 3.5 / 3, rel=1e-14)                # Skill_mu against the training-mean predictor
    assert C.describe([float("nan"), float("inf")]) == {"n": 0}
    assert "skill_mu" not in C.describe([0.2, 0.4])


def test_resamples_equal_the_campaign_slice_and_are_deterministic():
    reg = dict(REG)
    reg.pop("p05")                                                                  # an id without a regime: the campaign's 'None' stratum
    for boot, seed in ((50, 0), (2000, 20261015)):
        S, R = _CampaignSlice(IDS, reg, boot, seed), C.resamples(IDS, reg, boot, seed)
        assert np.array_equal(S.R, R.R) and S.ids == R.ids and S.groups == R.regimes
        assert np.array_equal(R.R, C.resamples(IDS, reg, boot, seed).R)             # same ids, regimes, B, seed -> the same matrix
    assert not np.array_equal(C.resamples(IDS, REG, 200, 1).R, C.resamples(IDS, REG, 200, 2).R)
    rpb = ["rpb/%03d" % k for k in range(10)]
    assert np.array_equal(_CampaignSlice(rpb, {i: "rpb" for i in rpb}, 300, 5).R, C.e4_resamples(rpb, 300, 5).R)   # rpbstats.py:73


def test_paired_and_vectors_equal_the_campaign_functions():
    rng = np.random.default_rng(4)
    a = {i: float(x) for i, x in zip(IDS, rng.random(12))}
    b = {i: float(x) for i, x in zip(IDS, rng.random(12))}
    b["p02"] = float("nan")                                                         # a non-finite record stays in the population
    del a["p07"]                                                                    # a missing record is NaN, never imputed
    S, R = _CampaignSlice(IDS, REG, 500, 9), C.resamples(IDS, REG, 500, 9)
    assert np.array_equal(S.vec(a), R.vector(a), equal_nan=True)
    want = _campaign_paired(S, S.vec(a), S.vec(b))
    assert C.paired(R, R.vector(a), R.vector(b)) == want and want["n"] == 10
    d = C.paired(R, R.vector({i: COV[i] + 0.25 for i in IDS}), R.vector(COV))     # constant difference: degenerate interval
    assert d["n"] == 12 and d["share_b_better"] == 1.0
    assert d["mean_diff"] == pytest.approx(0.25, abs=1e-12) and d["ci95"] == pytest.approx([0.25, 0.25], abs=1e-12)


def test_t7_seed_rule_reproduces_the_stored_slice_seeds():
    got = C.t7_slice_seeds(["poisson__ell009", ("darcy", "ell0025"), "ns__ell009", "darcy__ell009", "poisson__ell0025"], 20261015)
    assert got == {tuple(k.split("__")): v for k, v in C.T7_STORED_SEEDS.items()}
    assert sum(C.T7_C1_BY_SLICE.values()) == C.T7_C1_COMPARISONS == 1425


# ---------------------------------------------------------------------------------------------------------------- T7
def test_t7_statistics_by_hand():
    t7 = _t7()
    k = "poisson__ell009"
    assert t7["study"] == "t7" and t7["bootstrap"] == {"B": 2000, "seed": 20261015, "scheme": C.T7_SCHEME}
    assert t7["slices"] == {k: {"parents": 12, "regimes": {"high": 4, "low": 4, "medium": 4}}}
    assert t7["C3"] == t7["C4"] == t7["C5"] == "not in this account"
    s = t7["summary"][k]["U256__q0"]
    assert s["cov_n1"]["mean"] == pytest.approx(0.065, rel=1e-12) and s["cov_n1"]["skill_mu"] == pytest.approx(0.935, rel=1e-12)
    assert s["train_mean"]["failure_rate"] == 1.0 and s["train_mean"]["skill_mu"] == pytest.approx(0.0, abs=1e-15)
    assert s[MID % "U256"]["s1101"]["mean"] == pytest.approx(0.315, rel=1e-12)
    c1 = t7["C1"][k]
    assert c1["comparisons"] == 12 and c1["covariance_better_ci_excludes_0"] == 12 and c1["not_excluding"] == []
    p = c1["paired"]["C256__q0"][MID % "U256"]["s1101"]                             # U256 specialist off its view: cov + 0.5
    assert p["n"] == 12 and p["share_b_better"] == 1.0 and p["mean_diff"] == pytest.approx(0.5, abs=1e-12)
    assert p["ci95"] == pytest.approx([0.5, 0.5], abs=1e-12) and p["median_diff"] == pytest.approx(0.5, abs=1e-12)
    c2 = t7["C2"][k]["P4__fno"]["s1101"]
    m = 0.065
    assert c2["D3_C3"]["num"] == pytest.approx(m + 0.5, rel=1e-12) and c2["D3_C3"]["den"] == pytest.approx(m + 0.25, rel=1e-12)
    assert c2["D3_C3"]["ratio"] == pytest.approx((m + 0.5) / (m + 0.25), rel=1e-12)
    assert c2["D3_C3"]["gap"] == pytest.approx(0.25, abs=1e-12) and c2["D3_C3"]["gap_ci95"] == pytest.approx([0.25, 0.25], abs=1e-12)
    lo, hi = c2["D3_C3"]["ratio_ci95"]
    assert lo <= c2["D3_C3"]["ratio"] <= hi
    assert c2["MX3_vs_D3"]["ratio"] == pytest.approx((m + 0.3) / (m + 0.25), rel=1e-12)
    assert c2["MX3_vs_C3"]["ratio"] == pytest.approx((m + 0.3) / (m + 0.5), rel=1e-12)
    assert c2["U256->C256"]["mean_diff"] == pytest.approx(0.25, abs=1e-12) and set(c2) == {
        "D3_C3", "MX3_vs_D3", "MX3_vs_C3", "U256->C256", "U256->L256", "C256->U256", "C256->L256", "L256->U256", "L256->C256"}


def test_t7_is_deterministic_and_filters_keep_the_populations():
    a, b = _t7(), _t7()
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    c = _t7(boot_seed=20261016)
    # The synthetic errors are discrete (cov = 0.01 (k + 1)), so a percentile interval can be identical for two seeds; the
    # seed is checked where it acts: the recorded seed and the resample draws themselves.
    assert a["bootstrap"]["seed"] == 20261015 and c["bootstrap"]["seed"] == 20261016
    v = np.linspace(0.0, 1.0, len(IDS)) ** 2
    m15 = C.resamples(IDS, REG, 2000, 20261015).boot_mean(C.resamples(IDS, REG, 2000, 20261015).vector(dict(zip(sorted(IDS), v))))
    m16 = C.resamples(IDS, REG, 2000, 20261016).boot_mean(C.resamples(IDS, REG, 2000, 20261016).vector(dict(zip(sorted(IDS), v))))
    assert not np.array_equal(m15, m16)
    e = _t7(exclude_models=[MID % "MXR3_K256"])
    assert e["C1"]["poisson__ell009"]["comparisons"] == 9 and "MX3_vs_D3" not in e["C2"]["poisson__ell009"]["P4__fno"]["s1101"]
    assert e["slices"] == a["slices"]
    f = _t7(slice_seeds={"poisson__ell009": 20261015})                              # an explicit seed equal to the rule
    assert json.dumps(f, sort_keys=True) == json.dumps(a, sort_keys=True)
    with pytest.raises(ValueError, match="no seed"):
        _t7(slice_seeds={"darcy__ell009": 1})


def test_population_guards_refuse_duplicates_gaps_and_changed_denominators():
    nn, rn, cl, rc = _t7_inputs()
    rep = C.t7_population_checks(nn, rn, cl, rc, expected_n=12, per_regime=4)
    assert rep["poisson__ell009"]["status"] == "pass" and rep["poisson__ell009"]["regimes"] == {"high": 4, "low": 4, "medium": 4}
    with pytest.raises(PopulationError, match="changed denominator"):
        C.t7_population_checks(nn, rn, cl, rc)                                      # the declared 600 confirmation parents
    with pytest.raises(PopulationError, match="regime counts"):
        C.t7_population_checks(nn, rn, cl, rc, expected_n=12, per_regime=5)
    gap = copy.deepcopy(nn)
    del gap[SL][MID % "U256"]["s1101"]["C256__q0"]["p03"]
    with pytest.raises(PopulationError, match="miss records"):
        C.t7_population_checks(gap, rn, cl, rc, expected_n=12, per_regime=4)
    rep = C.t7_population_checks(gap, rn, cl, rc, expected_n=12, per_regime=4, require_complete=False)
    assert rep["poisson__ell009"]["incomplete"] == [[str((MID % "U256", "s1101", "C256__q0")), 1]]
    with pytest.raises(PopulationError, match="outside"):
        C.check_blocks({"b": {"p00": 1.0, "zz": 2.0}}, ["p00"], what="t")
    t = PerRecordTable()
    for _ in range(2):
        t.add(run_id="N7ev__" + MID % "U256" + "__s1101", view="U256__q0", sample_id="p00", metric="rel_l2", value=0.1, regime="low")
    with pytest.raises(PopulationError, match="twice"):
        C.t7_inputs_from_tables(t)
    nn2, rn2, _, _ = C.t7_inputs_from_tables(t, strict=False)                       # the campaign's last-value-wins
    assert nn2 == {SL: {MID % "U256": {"s1101": {"U256__q0": {"p00": 0.1}}}}} and rn2 == {SL: {"p00": "low"}}


def test_t7_tables_route_equals_the_dict_route():
    nn, rn, cl, rc = _t7_inputs()
    tn, tc = PerRecordTable(), PerRecordTable()
    for mid, seeds in nn[SL].items():
        for sd, labs in seeds.items():
            for lab, rec in labs.items():
                for i, e in rec.items():
                    tn.add(run_id="N7ev__%s__%s" % (mid, sd), view=lab, sample_id=i, metric="rel_l2", value=e)
    for meth, labs in cl[SL].items():
        for lab, rec in labs.items():
            for i, e in rec.items():
                tc.add(run_id="N7cls__poisson__ell009", method=meth, view=lab.split("__")[0], sample_id=i, metric="rel_l2", value=e)
    got = C.t7_inputs_from_tables(tn, tc, regimes=REG)                               # the October exports carry no regime column
    assert got == (nn, rn, cl, rc)


def test_c1_table_round_trip_and_negative_control(tmp_path):
    rows = C.t7_c1_rows(_t7())
    assert len(rows) == 12 and [r["seed"] for r in rows] == ["s1101"] * 12
    assert rows == sorted(rows, key=lambda r: (r["slice"], r["view"], r["model"], r["seed"]))
    p = C.write_t7_c1_csv(rows, tmp_path / "c1.csv")
    with pytest.raises(FileExistsError):
        C.write_t7_c1_csv(rows, p)
    stored = C.read_t7_c1_csv(p)
    cmp = C.compare_t7_c1(rows, stored)
    assert cmp["status"] == "pass" and cmp["exact"] == 12 and cmp["missing"] == 0 and cmp["extra"] == 0
    bad = [dict(r) for r in rows]
    bad[3]["ci_lo"] = bad[3]["ci_lo"] * (1 + 1e-9)                                  # a perturbed stored value must fail
    q = C.write_t7_c1_csv(bad, tmp_path / "bad.csv")
    cmp = C.compare_t7_c1(rows, C.read_t7_c1_csv(q))
    assert cmp["status"] == "fail" and len(cmp["over_gate"]) == 1 and cmp["over_gate"][0]["column"] == "ci_lo"
    cmp = C.compare_t7_c1(rows[1:], stored)                                         # a stored comparison not recomputed
    assert cmp["status"] == "fail" and cmp["missing"] == 1
    cmp = C.compare_t7_c1(rows, {k: v for k, v in list(stored.items())[1:]})        # an extra comparison: reported, not gated
    assert cmp["status"] == "pass" and cmp["extra"] == 1
    text = p.read_text(encoding="utf-8").splitlines()
    (tmp_path / "dup.csv").write_text("\n".join(text + [text[1]]) + "\n", encoding="utf-8")
    with pytest.raises(PopulationError, match="repeats"):
        C.read_t7_c1_csv(tmp_path / "dup.csv")
    (tmp_path / "hdr.csv").write_text("a,b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        C.read_t7_c1_csv(tmp_path / "hdr.csv")


def test_compare_sections_gates_statistics_and_reports_records():
    a = _t7()
    stored = json.loads(json.dumps(dict(a, seconds=1.5)))
    cmp = C.compare_sections(a, stored, gated=C.T7_SECTIONS)
    assert cmp["status"] == "pass" and "seconds" not in cmp["sections"] and cmp["sections"]["C1"]["identical"]
    stored["C2"]["poisson__ell009"]["P4__fno"]["s1101"]["D3_C3"]["ratio"] *= 1 + 1e-9
    assert C.compare_sections(a, stored, gated=C.T7_SECTIONS)["status"] == "fail"
    stored = json.loads(json.dumps(a))
    stored["problems"] = [["x", "receipt", "missing"]]                              # a file-system record: reported, not gated
    cmp = C.compare_sections(a, stored, gated=C.T7_SECTIONS)
    assert cmp["status"] == "pass" and not cmp["sections"]["problems"]["gated"]


# ---------------------------------------------------------------------------------------------------------------- E4
EIDS = ["rpb/%03d" % k for k in range(10)]
EC = {i: 0.1 + 0.01 * k for k, i in enumerate(EIDS)}


def _e4_inputs():
    def plus(d):
        return {i: EC[i] + d for i in EIDS}
    neural = {("fno", "U256"): {"s1101": {"U256": plus(0.2), "C256": plus(0.4)}},
              ("fno", "C256"): {"s1101": {"U256": plus(0.45), "C256": plus(0.15)}},
              ("fno", "MXR2_K256"): {"s1101": {"U256": plus(0.25), "C256": plus(0.2)}},
              ("voronoi_cnn+norm", "U256"): {"s1101": {"U256": plus(0.3)}}}
    return neural, {"covariance": {"U256": dict(EC), "C256": dict(EC)}}


def test_e4_population_by_hand():
    neural, cls = _e4_inputs()
    res = C.e4_population(neural, cls, boot=500, seed=3)
    assert res["parents"] == 10
    assert set(res["summary"]) == {"fno__U256", "fno__C256", "fno__MXR2_K256", "voronoi_cnn+norm__U256", "covariance"}
    assert res["summary"]["covariance"]["U256"]["mean"] == pytest.approx(0.145, rel=1e-12)
    ms = res["mixture_vs_specialist"]
    assert set(ms) == {"fno__on_U256", "fno__on_C256"}                              # no RPBn mixture: no Voronoi entry
    assert ms["fno__on_U256"]["s1101"]["mean_diff"] == pytest.approx(-0.05, abs=1e-12) and ms["fno__on_U256"]["s1101"]["share_b_better"] == 0.0
    assert ms["fno__on_C256"]["s1101"]["mean_diff"] == pytest.approx(-0.05, abs=1e-12)
    nc = res["neural_vs_classical"]
    assert set(nc) == {"fno__U256__vs__covariance", "fno__C256__vs__covariance", "fno__MXR2_K256__vs__covariance",
                       "voronoi_cnn+norm__U256__vs__covariance"}
    assert nc["fno__U256__vs__covariance"]["s1101"]["C256"]["mean_diff"] == pytest.approx(0.4, abs=1e-12)
    R = C.e4_resamples(EIDS, 500, 3)
    want = C.paired(R, R.vector(neural[("fno", "U256")]["s1101"]["U256"]), R.vector(neural[("voronoi_cnn+norm", "U256")]["s1101"]["U256"]))
    assert res["fno_vs_voronoi_norm"] == {"U256": {"s1101": {"U256": want}}}            # FNO vs Voronoi-CNN + normaliser, same protocol
    assert want["mean_diff"] == pytest.approx(-0.1, abs=1e-12)
    assert C.e4_population({}, {}) == "no records"
    out = C.e4_statistics({"id_test": (neural, cls)}, boot=500, seed=3)
    assert out["bootstrap"] == {"B": 500, "seed": 3, "scheme": C.E4_SCHEME} and set(out["populations"]) == {"id_test"}
    assert C.e4_population_checks(neural, cls, what="E4 id_test", expected_n=10)["status"] == "pass"
    bad = dict(neural)
    bad[("fno", "U256")] = {"s1101": {"U256": {EIDS[0]: 0.3}}}
    with pytest.raises(PopulationError, match="miss records"):
        C.e4_population_checks(bad, cls, what="E4", expected_n=10)


def test_e4_tables_route_maps_run_ids_like_the_campaign():
    t = PerRecordTable()
    for rid, view in (("RPB__poisson__rpb__fno__U256__s1101", "U256__rep0"), ("RPBn__poisson__rpb__voronoi_cnn__MXR2_K256__s1102", "C256__rep0"),
                      ("RPBood__RPB__poisson__rpb__fno__U256__s1101", "U256__rep0"), ("V4C__poisson__ell009__fno__U256__s1101", "U256__rep0")):
        t.add(run_id=rid, view=view, sample_id="rpb/000", metric="rel_l2", value=0.5)
    assert C.e4_inputs_from_table(t, "id_test") == {("fno", "U256"): {"s1101": {"U256": {"rpb/000": 0.5}}},
                                                    ("voronoi_cnn+norm", "MXR2_K256"): {"s1102": {"C256": {"rpb/000": 0.5}}}}
    assert C.e4_inputs_from_table(t, "ood") == {("fno", "U256"): {"s1101": {"U256": {"rpb/000": 0.5}}}}
    v4 = {"test_ids": ["a", "b"], "per_record": {"U256": {"cov_linear": {"raw": [0.1, None]}, "other": {"raw": [1, 2]}}}}
    cls = C.e4_classical(v4)
    assert set(cls) == {"covariance"} and cls["covariance"]["U256"]["a"] == 0.1 and math.isnan(cls["covariance"]["U256"]["b"])


def test_published_e4_carries_the_ported_defaults():
    p = FINAL / C.E4_PUBLISHED
    if not p.is_file():
        pytest.skip(f"{p} is not in this tree")
    from pdeobs.bench.rules import sha256_file
    pub = C.published_e4(p)
    assert sha256_file(p) == C.STORED["e4_rpb_paired_bootstrap.json"]
    assert pub["bootstrap"] == {"B": C.E4_BOOT_DEFAULT, "seed": C.E4_SEED_DEFAULT, "scheme": C.E4_SCHEME}
    assert set(pub["populations"]) == {"id_test", "ood"} and all(v["parents"] == C.E4_EXPECTED_N for v in pub["populations"].values())
    want = {k: pub[k] for k in ("bootstrap", "populations")}
    assert C.compare_sections(want, want, gated=("bootstrap", "populations"))["status"] == "pass"
    t = C.e4_task(None)
    assert (t["id"], t["boot"], t["boot_seed"]) == (C.E4_TASK_ID, 2000, 20261016)


def test_run_entries_require_the_task_and_dispatch():
    with pytest.raises(ValueError, match="task"):
        C.run({"analysis": "t7_confirm", "root": "x"})
    with pytest.raises(KeyError):
        C.run({"analysis": "nope"})
    assert C.t7_task({"id": "T7stats__x"})["boot"] == C.T7_BOOT_DEFAULT and C.t7_task({"id": "x"})["boot_seed"] == C.T7_SEED_DEFAULT


# ---------------------------------------------------------------------------------------------------------------- campaign fixtures
def _bundle():
    from pdeobs.bench.adapters import campaign as CB
    try:
        return CB, CB.from_env("oct")
    except CB.BundleMissing as exc:
        pytest.skip(str(exc))


def _wjson(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding="utf-8")


def _october_root(root: Path) -> dict:
    """A synthetic October root in the campaign layout: N7ev score files (static Poisson medium with the U / C / L / MXR3
    specialists of two seeds; Poisson rough G256 / GJ2 jitter and shift labels; NS medium nested U64 / U128), task files and
    receipts (one missing: a recorded problem), one invalid block, the N7cls per-record file; and the E4 layout (RPB / RPBn
    v2eval7 blocks, RPBood blocks, the two V4cls RPB results)."""
    rng = np.random.default_rng(20261113)
    def ids_of(tag, n=9):
        return [f"{tag}/{k:04d}" for k in range(n)]
    def regs(ids):
        return {i: ("low", "medium", "high")[k % 3] for k, i in enumerate(ids)}
    def block(ids, reg, scale):
        return {"valid": True, "seconds": 1.25, "per_record": [[i, float(scale * (0.5 + rng.random())), reg[i]] for i in ids]}
    plan = {}
    pm = ids_of("poisson/ell009")
    pr = ids_of("poisson/ell0025")
    nm = ids_of("ns/ell009")
    for ids, runs, labels in (
            (pm, [f"P4__poisson__ell009__fno__{p}__s{s}" for p in ("U256", "C256", "L256", "MXR3_K256") for s in (1101, 1102)],
             ("U256__q0", "C256__q0", "L256__q0", "U1024__q0")),
            (pr, ["V4D__poisson__ell0025__fno__G256__s1101", "N3GJ2__poisson__ell0025__fno__s1101"],
             ("G256__q0", "GJ1_K256__q0", "GJ1_K256__q1", "GJ2_K256__q0", "GTx1_K256__q0")),
            (nm, ["P4__ns__ell009__fno__U256__s1101", "N5MXR6__ns__ell009__fno__s1101"], ("U64__q0", "U64__q1", "U128__q0"))):
        reg = regs(ids)
        for k, rid in enumerate(runs):
            for lab in labels:
                _wjson(root / "runs" / f"N7ev__{rid}" / "eval" / "n7confirm" / f"{lab}.score.json", block(ids, reg, 0.2 + 0.1 * k))
            if k:                                                                   # the first run of each group has no task file
                _wjson(root / "queue" / "tasks" / f"N7ev__{rid}.json", {"id": f"N7ev__{rid}", "parent_root": None})
                _wjson(root / "runs" / rid / "receipt.json", {"gpu_seconds_attributed": 100.0 + k, "devices": ["fixture"], "parameter_count": 7,
                                                              "completed_epochs": 3, "optimizer_steps": 30})
    _wjson(root / "runs" / "N7ev__P4__poisson__ell009__fno__U256__s1101" / "eval" / "n7confirm" / "C1024__q0.score.json", {"valid": False, "reason": "fixture"})
    reg = regs(pm)
    _wjson(root / "runs" / "N7cls__poisson__ell009" / "n7_per_record.json",
           {v: {"ids": pm, "regime": [reg[i] for i in pm], "cov_n1": [float(0.05 * (0.5 + rng.random())) for _ in pm],
                "gappy_pod_ridge": [float(0.3 * (0.5 + rng.random())) for _ in pm], "train_mean": [float(0.9 + 0.2 * rng.random()) for _ in pm]}
            for v in ("U256", "C256", "L256")})
    plan["t7_task"] = root / "queue" / "tasks" / "T7stats__fixture.json"
    _wjson(plan["t7_task"], {"id": "T7stats__fixture", "boot": 300, "boot_seed": 7})
    rid = ids_of("rpb", 8)
    for pop, suite, prefix in (("id", "v2eval7", ""), ("ood", "rpbood", "RPBood__")):
        for fam, model in (("RPB", "fno"), ("RPBn", "voronoi_cnn")):
            for proto in ("U256", "C256", "MXR2_K256"):
                for view in ("U256", "C256", "U1024"):
                    _wjson(root / "runs" / f"{prefix}{fam}__poisson__rpb__{model}__{proto}__s1101" / "eval" / suite / f"{view}__rep0.score.json",
                           {"valid": True, "per_record": [[i, float(0.3 + rng.random()), "rpb"] for i in rid]})
        _wjson(root / "runs" / ("V4cls__poisson__rpb" + ("__ood" if pop == "ood" else "")) / "v4_classical.json",
               {"test_ids": rid, "per_record": {v: {m: {"raw": [round(float(0.2 + rng.random()), 7) for _ in rid]} for m in C.E4_CLS}
                                                for v in ("U256", "C256", "U1024")}})
    plan["e4_task"] = root / "queue" / "tasks" / "E4stats__fixture.json"
    _wjson(plan["e4_task"], {"id": "E4stats__fixture", "boot": 300, "boot_seed": 11})
    return plan


def test_fixture_t7_and_e4_equal_the_campaign_modules(tmp_path):
    CB, b = _bundle()
    root = tmp_path / "oct"
    plan = _october_root(root)
    env = {"SUPP_ROOT": str(root), "NCLASSICAL_REEXEC": "1", "OMP_NUM_THREADS": "1"}
    CB.run_module(b, "rev8k.n7stats", [str(plan["t7_task"])], workdir=tmp_path / "n7", env=env)
    CB.run_module(b, "rev8k.rpbstats", [str(plan["e4_task"])], workdir=tmp_path / "e4", env=env)
    t7 = json.loads((root / "runs" / "T7stats__fixture" / "t7.json").read_text(encoding="utf-8"))
    e4 = json.loads((root / "runs" / "E4stats__fixture" / "e4.json").read_text(encoding="utf-8"))
    t7.pop("seconds")
    e4.pop("seconds")
    got7 = json.loads(json.dumps(C.t7_from_root(root, plan["t7_task"])))
    got4 = json.loads(json.dumps(C.e4_from_root(root, plan["e4_task"])))
    assert got7 == t7                                                               # every section, bit for bit
    assert got4 == e4
    assert t7["problems"] and t7["C3"] != "not in this account" and t7["C4"] != "not in this account" and t7["C1"]["poisson__ell009"]["comparisons"] > 0
    assert C.t7_c1_rows(got7) == C.t7_c1_rows(t7)
    rep = C.run({"analysis": "t7_confirm", "root": str(root), "task": str(plan["t7_task"]), "expected_n": 9, "per_regime": 3,
                 "stored_t7": str(root / "runs" / "T7stats__fixture" / "t7.json")})
    assert rep["status"] == "pass" and rep["comparison"]["t7_json"]["status"] == "pass"
    rep = C.run({"analysis": "e4_rpb_paired", "root": str(root), "task": str(plan["e4_task"]), "expected_n": 8, "published": False,
                 "stored_e4": str(root / "runs" / "E4stats__fixture" / "e4.json")})
    assert rep["status"] == "pass"


# ---------------------------------------------------------------------------------------------------------------- data-gated (R04)
def _oct_root() -> Path:
    v = os.environ.get("PDEOBS_BENCH_OCT_ROOT")
    if not v or not os.path.isdir(v):
        pytest.skip("PDEOBS_BENCH_OCT_ROOT not set: data-gated test skipped")
    return Path(v)


def test_r04_t7_from_the_stored_per_record_files():
    root = _oct_root()
    task = os.environ.get("PDEOBS_BENCH_T7_TASK")
    if not task:
        found = sorted(glob.glob(str(root / "queue" / "tasks" / "T7stats__*.json")))
        if len(found) != 1:
            pytest.skip(f"PDEOBS_BENCH_T7_TASK not set and {len(found)} T7 task files in the root")
        task = found[0]
    tid = C.t7_task(task)["id"]
    stored = os.environ.get("PDEOBS_BENCH_T7_JSON") or str(root / "runs" / tid / "t7.json")
    cfg = {"analysis": "t7_confirm", "root": str(root), "task": task}
    if os.path.isfile(stored):
        cfg.update(stored_t7=stored, exclude_models="not_in_stored")
    if os.environ.get("PDEOBS_BENCH_T7_C1_CSV"):
        cfg["stored_c1_csv"] = os.environ["PDEOBS_BENCH_T7_C1_CSV"]
    rep = C.run(cfg)
    if not rep["comparison"]:
        pytest.skip("no stored T7 result to compare with (t7.json / label_t7_c1_1425.csv)")
    assert rep["status"] == "pass", json.dumps(rep["comparison"], default=str)[:4000]
    if "c1_csv" in rep["comparison"]:
        c = rep["comparison"]["c1_csv"]
        assert c["stored"] == C.T7_C1_COMPARISONS and c["missing"] == 0 and c["exact"] == C.T7_C1_COMPARISONS and c["stored_by_slice"] == C.T7_C1_BY_SLICE


def test_r04_e4_from_the_stored_per_record_files():
    root = _oct_root()
    cfg = {"analysis": "e4_rpb_paired", "root": str(root)}
    stored = os.environ.get("PDEOBS_BENCH_E4_JSON") or str(root / "runs" / C.E4_TASK_ID / "e4.json")
    if os.path.isfile(stored):
        cfg["stored_e4"] = stored
    rep = C.run(cfg)
    assert "published" in rep["comparison"], "the published e4_rpb_paired_bootstrap.json is missing from this tree"
    assert rep["status"] == "pass", json.dumps(rep["comparison"], default=str)[:4000]
    assert {k: v["n"] for k, v in rep["population_checks"].items()} == {"id_test": C.E4_EXPECTED_N, "ood": C.E4_EXPECTED_N}
