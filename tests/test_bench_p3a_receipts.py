"""pdeobs.bench phase 3, part A: the R05 helpers of ``pdeobs.bench.load_receipts`` (synthetic and committed tables; no
model, no data, no torch).

  sample      the identity rule (sha256 order of run ids, s1101 + one other seed, a stored perturbation suite preferred,
              post-hoc seeds and invalid runs never sampled, the evaluation-id preference, the availability filter); the
              sample of the committed run-level tables results/revision_october/runs_long.part-{A,B}.csv (golden list;
              skipped only when the results folder is not part of the checkout)
  stored      score.json directories and the October per-record export
  criteria    the tolerance class decided from the card and the devices; the negative control
  freeze      the sample frozen before any replay (bench.rules)
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import types
from pathlib import Path

import pytest

from pdeobs.bench import load_receipts as R

ROOT = Path(__file__).resolve().parents[1]
COLS = ["run_id", "cohort", "method", "suite", "view", "valid", "parent_run_id", "n", "mean"]


def _sha(t):
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def _rows():
    rows = []

    def own(rid, method, views=("U256__rep0", "C256__rep0"), valid=True):
        for v in views:
            rows.append({"run_id": rid, "cohort": rid.split("__")[0], "method": method, "suite": "v2eval7", "view": v,
                         "valid": "True" if valid else "False", "parent_run_id": "", "n": 1800, "mean": 0.1})

    def ev(rid, parent, suite, views):
        for v in views:
            rows.append({"run_id": rid, "cohort": rid.split("__")[0], "method": "", "suite": suite, "view": v, "valid": "True",
                         "parent_run_id": parent, "n": 1800, "mean": 0.2})
    a, b, c, d = ("P4__poisson__ell009__fno__U256", "P4__poisson__ell009__fno__C256", "P4__poisson__ell009__fno__L256",
                  "P4__poisson__ell009__fno__MXR3_K256")
    for s in (1101, 1102, 1103, 1104):
        own(f"{a}__s{s}", "fno")
    for s in (1101, 1102):
        own(f"{b}__s{s}", "fno")
    own(f"{c}__s1101", "fno")
    own(f"{d}__s1102", "fno")
    own("P4__poisson__ell009__fno__G256__s1101", "fno", valid=False)          # an invalid run is never sampled
    ev(f"N2ev__n2noise__{a}__s1101", f"{a}__s1101", "n2noise", ("U256__noise0.01__q0",))
    ev(f"N2ev__n2noise__{a}__s1102", f"{a}__s1102", "n2noise", ("U256__noise0.01__q0",))
    ev(f"N2ev__n2noise__{b}__s1101", f"{b}__s1101", "n2noise", ("U256__noise0.01__q0",))
    g = "V4D__poisson__ell0025__fno__G256"
    own(f"{g}__s1101", "fno")
    own(f"{g}__s1102", "fno")
    ev(f"E2ev__n3geom__{g}__s1101", f"{g}__s1101", "n3geom", ("G256", "U256"))
    ev(f"N3ev__n3geom__{g}__s1101", f"{g}__s1101", "n3geom", ("G256", "U256"))
    ev(f"E2ev__n3geom__{g}__s1102", f"{g}__s1102", "n3geom", ("G256",))
    r = "RPB__poisson__rpb__fno__C256"
    own(f"{r}__s1101", "fno")
    ev(f"RPBood__{r}__s1101", f"{r}__s1101", "rpbood", ("C1024__q0", "U256__q0", "C1024__q0"))
    return rows


def _write(tmp_path, rows, name):
    p = tmp_path / name
    with open(p, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    return p


def _entry(sample, cohort, method):
    return next(e for e in sample["entries"] if (e["cohort"], e["method"]) == (cohort, method))


def test_identity_helpers():
    assert R.seed_of("P4__ns__ell009__fno__U256__s1102") == 1102 and R.seed_of("N7ev__x") is None
    assert R.config_of("N3GJ2__poisson__ell0025__fno__s1101") == "N3GJ2__poisson__ell0025__fno"
    assert R.views_of_labels(["C1024__q0", "U256__q2", "C1024__q0"]) == [["C1024", 0], ["U256", 2]]
    with pytest.raises(ValueError):
        R.views_of_labels(["U256__rep0"])
    assert R.sha256_text("x") == _sha("x")


def test_r05_sample_rule_on_a_synthetic_table(tmp_path):
    rows = _rows()
    pa = _write(tmp_path, rows[: len(rows) // 2], "runs_long.part-A.csv")
    pb = _write(tmp_path, rows[len(rows) // 2:], "runs_long.part-B.csv")
    s = R.r05_sample({"A": pa, "B": pb}, cohorts=("P4", "V4D", "RPB", "V4C"))
    assert s["schema"] == R.SAMPLE_SCHEMA and [x[0] for x in s["inputs"]] == ["A", "B"] and "Sample rule" not in s["rule"]
    p4 = _entry(s, "P4", "fno")
    a, b = "P4__poisson__ell009__fno__U256", "P4__poisson__ell009__fno__C256"
    chosen = min((a, b), key=lambda c: _sha(f"{c}__s1101"))           # only A and C256 have a stored perturbation suite
    assert p4["configuration"] == chosen and p4["preferred_pool"] == "with a stored perturbation suite" and p4["candidates"] == 3
    second = min([f"{chosen}__s{x}" for x in ((1102, 1103) if chosen == a else (1102,))], key=_sha)
    assert [r["run_id"] for r in p4["runs"]] == [f"{chosen}__s1101", second]
    assert all(r["seed"] not in (1104, 1105) for r in p4["runs"]) and p4["perturbation_suite"] == "n2noise"
    first = p4["runs"][0]["suites"]
    assert first[0] == {"suite": "v2eval7", "stored_run_id": f"{chosen}__s1101", "part": first[0]["part"], "blocks": 2}
    assert first[1]["suite"] == "n2noise" and first[1]["stored_run_id"] == f"N2ev__n2noise__{chosen}__s1101"
    v4d = _entry(s, "V4D", "fno")
    g = "V4D__poisson__ell0025__fno__G256"
    assert v4d["perturbation_suite"] == "n3geom"
    s1101, s1102 = v4d["runs"]
    assert s1101["suites"][1]["stored_run_id"] == f"N3ev__n3geom__{g}__s1101" and s1101["suites"][1]["alternatives"] == [f"E2ev__n3geom__{g}__s1101"]
    assert s1102["suites"][1]["stored_run_id"] == f"E2ev__n3geom__{g}__s1102"
    rpb = _entry(s, "RPB", "fno")
    assert rpb["runs"][0]["suites"][1]["views"] == [["C1024", 0], ["U256", 0]] and len(rpb["runs"]) == 1
    assert _entry(s, "V4C", "fno")["status"] == "no stored v2eval7 run"
    assert _entry(s, "P4", "voronoi_cnn")["runs"] == []
    ex = R.r05_sample({"A": pa, "B": pb}, cohorts=("P4",), methods=("fno",), exclude=[f"{chosen}__s1101"])
    other = b if chosen == a else a
    assert _entry(ex, "P4", "fno")["configuration"] == other and ex["excluded"] == [f"{chosen}__s1101"]
    same = R.r05_sample(R.read_runs_long([pa, pb]), cohorts=("P4", "V4D", "RPB", "V4C"))
    assert same["entries"] == s["entries"]


EXPECTED = {   # the R05 sample of the committed tables (part A sha256 a0a4ffe8..., part B 95fadf7e...): run ids and stored ids
    ("P4", "fno"): [("P4__ns__ell009__fno__U1024__s1101", "n5nested", "N5ev__n5nested__P4__ns__ell009__fno__U1024__s1101"),
                    ("P4__ns__ell009__fno__U1024__s1102", "n5nested", "N5ev__n5nested__P4__ns__ell009__fno__U1024__s1102")],
    ("P4", "voronoi_cnn"): [("P4__ns__ell009__voronoi_cnn__U256__s1101", "n5nested", "N5ev__n5nested__P4__ns__ell009__voronoi_cnn__U256__s1101"),
                            ("P4__ns__ell009__voronoi_cnn__U256__s1103", "n5nested", "N5ev__n5nested__P4__ns__ell009__voronoi_cnn__U256__s1103")],
    ("V4C", "fno"): [("V4C__ns__ell0025__fno__MXR3_K256__s1101", "v2noise14", "V4P7nev__V4C__ns__ell0025__fno__MXR3_K256__s1101"),
                     ("V4C__ns__ell0025__fno__MXR3_K256__s1103", "v2noise14", "V4P7nev__V4C__ns__ell0025__fno__MXR3_K256__s1103")],
    ("V4C", "voronoi_cnn"): [],
    ("V4D", "fno"): [("V4D__poisson__ell0025__fno__G256__s1101", "n3geom", "N3ev__n3geom__V4D__poisson__ell0025__fno__G256__s1101"),
                     ("V4D__poisson__ell0025__fno__G256__s1102", "n3geom", "N3ev__n3geom__V4D__poisson__ell0025__fno__G256__s1102")],
    ("V4D", "voronoi_cnn"): [("V4D__poisson__ell0025__voronoi_cnn__G256__s1101", "n3geom", "N3ev__n3geom__V4D__poisson__ell0025__voronoi_cnn__G256__s1101"),
                             ("V4D__poisson__ell0025__voronoi_cnn__G256__s1102", "n3geom", "N3ev__n3geom__V4D__poisson__ell0025__voronoi_cnn__G256__s1102")],
    ("N3GJ2", "fno"): [("N3GJ2__poisson__ell0025__fno__s1101", "n3geom", "N3ev__n3geom__N3GJ2__poisson__ell0025__fno__s1101"),
                       ("N3GJ2__poisson__ell0025__fno__s1103", "n3geom", "N3ev__n3geom__N3GJ2__poisson__ell0025__fno__s1103")],
    ("N3GJ2", "voronoi_cnn"): [("N3GJ2__poisson__ell0025__voronoi_cnn__s1101", "n3geom", "N3ev__n3geom__N3GJ2__poisson__ell0025__voronoi_cnn__s1101"),
                               ("N3GJ2__poisson__ell0025__voronoi_cnn__s1103", "n3geom", "N3ev__n3geom__N3GJ2__poisson__ell0025__voronoi_cnn__s1103")],
    ("N5MXR6", "fno"): [("N5MXR6__ns__ell009__fno__s1101", "n5nested", "N5ev__n5nested__N5MXR6__ns__ell009__fno__s1101"),
                        ("N5MXR6__ns__ell009__fno__s1102", "n5nested", "N5ev__n5nested__N5MXR6__ns__ell009__fno__s1102")],
    ("N5MXR6", "voronoi_cnn"): [],
    ("N8", "fno"): [("N8__poisson__ell0025__fno__U256__g256__s1101", None, None), ("N8__poisson__ell0025__fno__U256__g256__s1102", None, None)],
    ("N8", "voronoi_cnn"): [("N8__ns__ell0025__voronoi_cnn__C256__g64__s1101", None, None), ("N8__ns__ell0025__voronoi_cnn__C256__g64__s1102", None, None)],
    ("RPB", "fno"): [("RPB__poisson__rpb__fno__MXR2_K256__s1101", "rpbood", "RPBood__RPB__poisson__rpb__fno__MXR2_K256__s1101"),
                     ("RPB__poisson__rpb__fno__MXR2_K256__s1103", "rpbood", "RPBood__RPB__poisson__rpb__fno__MXR2_K256__s1103")],
    ("RPB", "voronoi_cnn"): [],
    ("RPBn", "fno"): [],
    ("RPBn", "voronoi_cnn"): [("RPBn__poisson__rpb__voronoi_cnn__MXR2_K256__s1101", "rpbood", "RPBood__RPBn__poisson__rpb__voronoi_cnn__MXR2_K256__s1101"),
                              ("RPBn__poisson__rpb__voronoi_cnn__MXR2_K256__s1102", "rpbood", "RPBood__RPBn__poisson__rpb__voronoi_cnn__MXR2_K256__s1102")],
    ("E6", "fno"): [("E6__poisson__ell0025__fno__G256__nearest__s1101", "n3geom", "E6ev__n3geom__E6__poisson__ell0025__fno__G256__nearest__s1101"),
                    ("E6__poisson__ell0025__fno__G256__nearest__s1103", "n3geom", "E6ev__n3geom__E6__poisson__ell0025__fno__G256__nearest__s1103")],
    ("E6", "voronoi_cnn"): [],
}


def test_r05_sample_of_the_committed_tables():
    res = ROOT / "results" / "revision_october"
    if not (res / "runs_long.part-A.csv").exists():
        pytest.skip("results/revision_october is not part of this checkout")
    s = R.r05_sample({"A": res / "runs_long.part-A.csv", "B": res / "runs_long.part-B.csv"})
    manifest = json.loads((res / "manifest.part-A.json").read_text(encoding="utf-8"))
    assert dict(s["inputs"])["A"] == manifest["committed_files"]["runs_long.part-A.csv"]["sha256"]
    got = {}
    for e in s["entries"]:
        got[(e["cohort"], e["method"])] = [(r["run_id"], r["suites"][1]["suite"] if len(r["suites"]) > 1 else None,
                                            r["suites"][1]["stored_run_id"] if len(r["suites"]) > 1 else None) for r in e["runs"]]
    assert got == EXPECTED
    rpb = _entry(s, "RPB", "fno")["runs"][0]["suites"][1]
    assert rpb["views"] == [["C1024", 0], ["C256", 0], ["G256", 0], ["U1024", 0], ["U256", 0]]
    assert {e["loader"] for e in s["entries"] if e["cohort"] == "N8"} == {"identity task (load_run)"}
    import yaml
    cohorts = yaml.safe_load((ROOT / "configs" / "paper" / "october" / "recipes.yaml").read_text(encoding="utf-8"))["cohorts"]
    assert set(R.RECIPE_COHORTS) == set(cohorts)


def test_stored_errors_from_score_json_and_the_october_export(tmp_path):
    d = tmp_path / "eval" / "n2noise"
    d.mkdir(parents=True)
    (d / "U256__noise0.01__q0.score.json").write_text(json.dumps({"valid": True, "per_record": [["a", 0.5, "low"], ["b", None, "high"]]}),
                                                     encoding="utf-8")
    (d / "C256__noise0.01__q0.score.json").write_text(json.dumps({"valid": False, "reason": "non-finite"}), encoding="utf-8")
    v, src = R.stored_errors(d, run_id="x", label="U256__noise0.01__q0")
    assert v["a"] == 0.5 and v["b"] != v["b"] and src["stored_valid"]
    v, src = R.stored_errors(d, run_id="x", label="C256__noise0.01__q0")
    assert v == {} and src["stored_valid"] is False
    assert R.stored_errors(d, run_id="x", label="L256__noise0.01__q0")[0] is None
    exp = tmp_path / "v2eval7.csv.gz"
    with gzip.open(exp, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run_id", "view", "sample_id", "error"])
        w.writerows([["RUN", "U256__rep0", "a", "0.25"], ["RUN", "U256__rep0", "b", "0.5"], ["OTHER", "U256__rep0", "a", "9"]])
    cache: dict = {}
    v, src = R.stored_errors(exp, run_id="RUN", label="U256__rep0", cache=cache)
    assert v == {"a": 0.25, "b": 0.5} and src["found"] and len(cache) == 1
    assert R.stored_errors(exp, run_id="RUN", label="C256__rep0", cache=cache)[0] is None


def test_negative_control_and_tolerance_classes():
    rep = {"a": 0.1, "b": 0.2}
    nc = R.negative_control(rep, dict(rep))
    assert nc["ran"] and nc["detected"] and nc["T2_OCT_after"] is False
    assert R.negative_control(rep, {"a": 0.0})["ran"] is False
    vor = types.SimpleNamespace(card={"architecture": {"spectral": False}, "device": "cuda:0"})
    assert R.tolerance_class(vor)["class"] == "T2-OCT"
    fno_cpu = types.SimpleNamespace(card={"architecture": {"spectral": True}, "device": "cpu", "trained_on": ["NVIDIA H200"]})
    c = R.tolerance_class(fno_cpu)
    assert c["class"] == "T3" and c["gated"] is False and c["trained_on"] == ["NVIDIA H200"]
    fno_gpu = types.SimpleNamespace(card={"architecture": {"spectral": True}, "device": "cuda:0"})
    assert R.tolerance_class(fno_gpu, trained_device="no such GPU type")["class"] == "T3"
    assert R.tolerance_class(fno_gpu)["class"] == "T3"                              # unknown training device: never gated


def test_freeze_sample_is_written_once(tmp_path):
    from pdeobs.bench.rules import require_frozen
    s = R.r05_sample(_rows(), cohorts=("P4",), methods=("fno",))
    fr = R.freeze_sample(s, tmp_path / "frozen_r05.json", classes={"P4__poisson__ell009__fno__U256__s1101": "T3"})
    got = require_frozen(tmp_path / "frozen_r05.json", kind="replay_plan")
    assert got.sha256 == fr.sha256 and got.rule["receipt"] == "R05" and "T2-OCT" in got.rule["criteria"]
    with pytest.raises(FileExistsError):
        R.freeze_sample(s, tmp_path / "frozen_r05.json")


def test_command_line_sample(tmp_path, capsys):
    from pdeobs.bench import cli_p3a
    pa = _write(tmp_path, _rows(), "runs_long.part-A.csv")
    assert cli_p3a.main(["r05-sample", "--runs-long", f"A={pa}", "--out", str(tmp_path / "sample.json")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out == json.loads((tmp_path / "sample.json").read_text(encoding="utf-8"))
    assert _entry(out, "P4", "fno")["status"] == "sampled"
