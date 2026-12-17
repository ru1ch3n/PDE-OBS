"""pdeobs.bench.suites_p3: executable plans of suite:v2eval7_prefix_pass250 (O15) and suite:e5compose (F10, privileged
diagnostic arms only).

Synthetic tests (no data): labels, eval ids, checkpoint tags, mask definitions and the prefix epoch from campaign task fields;
the prefix plan run end to end on a fake V2 record set (score layout and the T0 identity check); the E5 plan's arms, its
refusal as an observation-layout plan, its identity check on a constructed stored directory, its run through
bench.analyses.e125 on a stored per-record export, and the ranking refusal. Data tests: PDEOBS_BENCH_V2_ROOT (V2 store) with
PDEOBS_OCT_ROOT and / or PDEOBS_OCT_IMPORT_ROOT (October roots whose runs/ hold P6__* / V4P6__* runs with
eval/v2eval7_prefix_pass250/) for the prefix plans, and with PDEOBS_BENCH_E5_ROOT (the October root holding
runs/E5compose__ns__ell0025__s<seed>/eval/e5compose/) for the E5 plans: T0 identity with the stored blocks. Skips are not
passes."""
from __future__ import annotations

import csv
import glob
import gzip
import json
import os
from dataclasses import replace

import numpy as np
import pytest

from pdeobs import bench as B
from pdeobs.bench import suites as S
from pdeobs.bench import suites_p2 as P
from pdeobs.bench import suites_p3 as S3
from pdeobs.bench.analyses import e125 as E

DS = "v2:poisson_ell0025_ref128"
RUN = "P6__poisson__ell0025__voronoi_cnn__MXR3_K256__N1800__s1101"
# fields of the campaign task file P6__poisson__ell0025__voronoi_cnn__MXR3_K256__N1800__s1101.json (build/bundle/tasks)
P6_TASK = {"id": RUN, "kind": "train8k6", "module": "supp.train", "package": "P6", "data": "v2", "dataset_id": "v2_poisson_ell0025_ref128",
           "pde": "poisson", "method": "voronoi_cnn", "protocol": "MXR3_K256", "seed": 1101, "epochs": 250, "lr": 0.0001, "n_train": 1800,
           "records_per_epoch": 9000, "prefix_pass": 250, "formal_eval": "v2eval7", "batch_size": 4}
E5_TASK = {"id": "E5compose__ns__ell0025", "kind": "train8k6", "module": "rev8k.e5compose", "dataset_id": "v2_ns_ell0025_ref128",
           "pde": "navier_stokes", "data": "v2", "views": ["U256", "C256", "L256", "U1024"], "seeds": [1101, 1102, 1103]}
E5_LABELS = ["true_full", "U256__cov", "U256__nearest", "C256__cov", "C256__nearest", "L256__cov", "L256__nearest", "U1024__cov", "U1024__nearest"]


class _FakeV2:
    """A minimal V2Dataset stand-in (as tests/test_bench_p2a_suites.py): stored fields, per-record metadata, the layout hook."""

    def __init__(self, fields, pde, ids):
        self.f = fields
        self.pde = pde
        self.metadata = [{"sample_id": i, "parent_id": i.rsplit("/", 1)[0], "regime": i.split("/")[2]} for i in ids]
        self.layout_fn = None
        self.fill = None
        self.epoch = 0

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, i):
        md = dict(self.metadata[i])
        t = self.f[i][..., None].astype(np.float32)
        if self.layout_fn is None:
            m, info = np.ones(t.shape[:2], dtype=bool), {}
        else:
            m, info = self.layout_fn(md, t.shape[:2], self.epoch)
        md.update(info)
        return {"observations": np.where(m[..., None], t, 0.0).astype(np.float32), "mask": m[..., None].astype(np.float32), "target": t,
                "metadata": md}


def _fake_records(side, n=6, seed=0):
    from pdeobs.bench.data import RecordSet
    rng = np.random.default_rng(seed)
    ids = sorted(f"rev8k-v2/poisson/{('low', 'medium', 'high')[k % 3]}/{3300 + k:05d}/ell0025" for k in range(n))
    fields = rng.standard_normal((n, side, side)).astype(np.float32)
    h = _FakeV2(fields, "poisson", ids)
    return RecordSet(key=DS, part="test", ids=ids, parent_ids=[i.rsplit("/", 1)[0] for i in ids], regimes=[i.split("/")[2] for i in ids], grid=side,
                     pde="poisson", task="recovery", receipt={"sample_ids_sha256": "x" * 64, "view": "v2_poisson_ell0025_ref128"}, handle=h), fields


def test_prefix_plan_is_the_v2eval7_plan_of_the_prefix_state():
    p = S3.plan_prefix(dataset=DS, parent_run_id=RUN)
    v7 = P.plan("v2eval7", dataset=DS, parent_run_id=RUN)
    assert p.suite == "v2eval7_prefix_pass250" == S3.PREFIX_SUITE and p.labels() == v7.labels() == [f"{v}__rep0" for v in S.V2_EVAL_VIEWS]
    assert [dict(b.mask_definition) for b in p.blocks] == [dict(b.mask_definition) for b in v7.blocks]
    assert p.eval_id == RUN and p.checkpoint_tag == "__prefix_pass250" and v7.checkpoint_tag == ""
    assert (p.expected_n, p.population, p.part) == (1800, "v2_test", "test") and p.sha256() != v7.sha256()
    assert S3.plan_prefix(dataset=DS).eval_id == "bench__v2eval7_prefix_pass250"
    with pytest.raises(P.PlanError):
        S3.plan_prefix(dataset=DS, prefix_pass=100)                 # only the 250-pass state was saved and evaluated
    assert len(S3.PREFIX_RUN_GROUPS) == 14 and len(S3.PREFIX_RUN_GROUPS) * len(S3.PREFIX_SEEDS) == 42
    assert RUN.rsplit("__", 1)[0] in S3.PREFIX_RUN_GROUPS


def test_prefix_epoch_and_plans_from_task_files():
    assert S3.prefix_epoch(250, 1800, 9000) == 50 and S3.prefix_epoch(250, 5400, 9000) == 150
    with pytest.raises(P.PlanError):
        S3.prefix_epoch(250, 1000, 9000)                            # 250 x 1000 / 9000 is not a whole number of epochs
    p = S3.plan_prefix_from_task(P6_TASK)
    assert p.dataset == DS and p.eval_id == RUN and "prefix epoch 50 = 250 passes x 1800 records / 9000 records per epoch" in p.notes
    big = S3.plan_prefix_from_task(dict(P6_TASK, id=RUN.replace("N1800", "N5400"), n_train=5400))
    assert "prefix epoch 150 = 250 passes x 5400 records / 9000 records per epoch" in big.notes
    v4 = S3.plan_from_task(dict(P6_TASK, id="V4P6__ns__ell0025__fno__MXR3_K256__N1800__s1102", dataset_id="v2_ns_ell0025_ref128", pde="navier_stokes"))
    assert v4.dataset == "v2:ns_ell0025_ref128" and v4.pde == "navier_stokes" and v4.suite == S3.PREFIX_SUITE
    for bad in (dict(P6_TASK, formal_eval=None), {k: v for k, v in P6_TASK.items() if k != "prefix_pass"},
                {k: v for k, v in P6_TASK.items() if k != "records_per_epoch"}):
        with pytest.raises(P.PlanError):
            S3.plan_prefix_from_task(bad)


def test_prefix_plan_runs_with_the_campaign_score_layout(tmp_path):
    rs, _ = _fake_records(32)
    p = S3.plan_prefix(dataset=DS, grid=32, parent_run_id=RUN)
    assert p.labels() == ["U256__rep0", "C256__rep0", "G256__rep0"]
    run = S3.run_plan(p, B.zero_fill(), records=rs, out=tmp_path / "bench", allow_partial=True)
    sj = run["scores"]["C256__rep0"]
    assert sj["eval_id"] == RUN + "__v2_test__prefix_pass250__C256__rep0" and run["summary"]["suite"] == S3.PREFIX_SUITE
    stored = tmp_path / "bench" / "eval" / S3.PREFIX_SUITE
    assert (stored / "summary.json").is_file() and [e[0] for e in sj["per_record"]] == rs.ids
    chk = P.check_plan_against_stored(replace(p, expected_n=len(rs.ids)), stored, expected_ids=rs.ids, regime_of=rs.regime_of)
    assert chk["pass"]
    own = P.plan("v2eval7", dataset=DS, grid=32, parent_run_id=RUN)              # the terminal state's ids differ (no tag)
    assert not P.check_plan_against_stored(replace(own, expected_n=len(rs.ids)), stored, expected_ids=rs.ids)["pass"]
    with pytest.raises(P.PlanError):
        S3.run_plan(p)                                                             # the prefix state's predictor is required
    with pytest.raises(P.PlanError):
        S3.run_plan(own, B.zero_fill(), records=rs)                               # other suites run through suites_p2


def test_e5_plan_arms_eval_ids_and_mask_definitions():
    e = S3.plan_e5(1101)
    assert e.labels() == E5_LABELS and e.eval_id == "E5compose__ns__ell0025__s1101" and e.checkpoint_tag == "__parent_last"
    assert e.block_eval_id("U256__cov") == "E5compose__ns__ell0025__s1101__v2_test__parent_last__U256__cov"
    assert (e.dataset, e.part, e.population, e.expected_n, e.pde, e.grid) == ("v2:ns_ell0025_ref128", "test", "v2_test", 1800, "navier_stokes", 128)
    assert e.parent_run_id == "V4E__ns__ell0025__fno__full_nuhidden__s1101"
    assert e.arms[0].mask_definition == {"view": "U16384", "u0": "true"}
    assert e.arms[1].mask_definition == {"view": "U256", "u0": "cov", "fed_as": "U16384", "reg": None}
    assert e.arms[2].mask_definition == {"view": "U256", "u0": "nearest", "fed_as": "U16384", "reg": None}
    r = S3.plan_e5(1101, reg=1e-3)
    assert r.arms[1].mask_definition["reg"] == 1e-3 and r.arms[2].mask_definition["reg"] is None and r.sha256() != e.sha256()
    assert {a.diag for a in e.arms} == {"diag:true_u0_fullstate", "diag:e5_compose_cov", "diag:e5_compose_nearest"}
    assert all(a.to_dict()["method_status"] == "privileged_diagnostic" and not a.to_dict()["ranked"] for a in e.arms)
    assert e.arms[0].permissions == ("P-ORACLE",) and e.arms[1].permissions == ("P-FCST", "P-FCST+u0")
    with pytest.raises(P.PlanError):
        S3.plan_e5(1101, reg=2e-3)                                   # not on the validation grid
    assert any("new, not evaluated" in n for n in S3.plan_e5(1104).notes) and not any("new" in n for n in r.notes)
    assert e.to_dict()["labels"]["ranked"] is False and e.to_dict()["rank"] == 2048
    t = S3.plan_e5_from_task(E5_TASK, 1102)
    assert t.eval_id.endswith("__s1102") and t.labels() == E5_LABELS and S3.plan_from_task(E5_TASK, seed=1103).seed == 1103
    for bad, seed in ((E5_TASK, 1104), (dict(E5_TASK, dataset_id="v2_ns_ell009_ref128"), 1101), (dict(E5_TASK, module="rev8k.evalsuite"), 1101)):
        with pytest.raises(P.PlanError):
            S3.plan_e5_from_task(bad, seed)
    with pytest.raises(P.PlanError):
        S3.plan_from_task(E5_TASK)                                   # three seeds: give one
    assert S3.plan("suite:e5compose", seed=1101).labels() == E5_LABELS
    for bad in (lambda: S3.plan("e5compose"), lambda: S3.plan("n2noise", dataset=DS)):
        with pytest.raises(P.PlanError):
            bad()


def test_e5_arms_are_never_ranked_and_never_run_as_layouts():
    e = S3.plan_e5(1101, reg=1e-3)
    entries = {"%s@%s" % (a.diag, a.label): (0.1 * (k + 1), {"cohort": "oct_v4", "method_status": "privileged_diagnostic"}) for k, a in enumerate(e.arms)}
    with pytest.raises(B.PoolingError):
        B.rank(entries)
    with pytest.raises(P.PlanError):
        S3.run_plan(e, B.zero_fill())
    with pytest.raises(P.PlanError):
        S3.run_e5_plan(P.plan("v2eval7", dataset="v2:ns_ell0025_ref128"))
    assert not hasattr(e, "blocks")                                  # suites_p2.run_plan cannot iterate an E5 plan


def test_e5_identity_check_on_a_constructed_stored_directory(tmp_path):
    e = replace(S3.plan_e5(1101, reg=1e-3), expected_n=6)
    ids = sorted(f"rev8k-v2/ns/{('low', 'medium', 'high')[k % 3]}/{3300 + k:05d}/ell0025" for k in range(6))
    reg = {i: i.split("/")[2] for i in ids}
    d = tmp_path / "runs" / "E5compose__ns__ell0025__s1101" / "eval" / "e5compose"
    d.mkdir(parents=True)
    for label in e.labels():
        (d / f"{label}.score.json").write_text(json.dumps({"valid": True, "expected_n": 6, "per_record": [[i, 0.1, reg[i]] for i in ids],
                                                            "eval_id": e.block_eval_id(label)}))
    chk = S3.check_e5_against_stored(e, d, expected_ids=ids, regime_of=reg)
    assert chk["pass"] and chk["labels_equal"] and len(chk["blocks"]) == 9
    (d / "U256__cov.score.json").write_text(json.dumps({"valid": True, "expected_n": 6, "per_record": [[i, 0.1, reg[i]] for i in ids],
                                                         "eval_id": "E5compose__ns__ell0025__s1102__v2_test__parent_last__U256__cov"}))
    assert not S3.check_e5_against_stored(e, d, expected_ids=ids, regime_of=reg)["pass"]


def test_run_e5_plan_on_a_stored_per_record_export(tmp_path):
    e = S3.plan_e5(1101)
    path = tmp_path / "e5compose.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run_id", "view", "sample_id", "error"])
        for k, label in enumerate(E5_LABELS):
            for j in range(4):
                w.writerow(["E5compose__ns__ell0025__s1101", label, "rev8k-v2/ns/low/%05d/ell0025" % j, repr(0.1 * (k + 1) + 0.01 * j)])
    rep = S3.run_e5_plan(e, per_record=path, published=False)
    assert rep["pass"] and rep["checks"]["labels_equal"] and rep["ranked"] is False and rep["plan_sha256"] == e.sha256()
    blocks = rep["e5"]["e5"]["forecast"]["1101"]
    assert blocks["true_full"]["mean"] == pytest.approx(np.mean([0.1, 0.11, 0.12, 0.13]), abs=1e-15)
    with pytest.raises(B.PoolingError):
        B.rank({k: (v[0], v[1]) for k, v in rep["e5"]["rank_entries"].items()})
    partial = tmp_path / "partial.csv.gz"
    with gzip.open(partial, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run_id", "view", "sample_id", "error"])
        w.writerow(["E5compose__ns__ell0025__s1101", "true_full", "a", "0.1"])
    assert not S3.run_e5_plan(e, per_record=partial, published=False)["pass"]   # missing blocks are reported, never a pass


def test_declared_suites_and_description():
    s = S3.suite("suite:v2eval7_prefix_pass250")
    assert s.key == S3.PREFIX_SUITE and s.labels() == [f"{v}__rep0" for v in S.V2_EVAL_VIEWS] and s.population == "test"
    e5 = S3.suite("e5compose")
    assert e5.labels() == E5_LABELS and e5.views[0].observation == "v2:U16384" and e5.views[1].observation == "v2:U256"
    with pytest.raises(P.PlanError):
        S3.suite("n2noise")
    d = S3.describe()
    assert d["suites"] == list(S3.SUITES) and d["e5compose"]["ranked"] is False and d["e5compose"]["arms"] == E.E5_ARMS
    json.dumps(d)


def _oct_roots():
    return [r for r in (os.environ.get("PDEOBS_OCT_ROOT"), os.environ.get("PDEOBS_OCT_IMPORT_ROOT")) if r and os.path.isdir(os.path.join(r, "runs"))]


@pytest.mark.skipif(not (os.environ.get("PDEOBS_BENCH_V2_ROOT") and _oct_roots()),
                    reason="PDEOBS_BENCH_V2_ROOT and PDEOBS_OCT_ROOT / PDEOBS_OCT_IMPORT_ROOT not set: stored prefix blocks not checked")
def test_data_prefix_plans_equal_the_stored_prefix_blocks():
    """Receipt sample (T0): one stored prefix evaluation per run group (s1101), labels / eval ids / ids / regimes."""
    found = 0
    for group in S3.PREFIX_RUN_GROUPS:
        for root in _oct_roots():
            d = os.path.join(root, "runs", group + "__s1101", "eval", S3.PREFIX_SUITE)
            if not glob.glob(os.path.join(d, "*.score.json")):
                continue
            run = group + "__s1101"
            p = S3.plan_prefix(dataset=P.dataset_of_run(run)[0], parent_run_id=run)
            rs = B.dataset(p.dataset, root=os.environ["PDEOBS_BENCH_V2_ROOT"], part="test")
            chk = P.check_plan_against_stored(p, d, expected_ids=rs.ids, regime_of=rs.regime_of)
            assert chk["pass"], (run, [k for k, b in chk["blocks"].items() if not b["pass"]])
            found += 1
            break
    if not found:
        pytest.skip("no stored eval/v2eval7_prefix_pass250 block found")


@pytest.mark.skipif(not (os.environ.get("PDEOBS_BENCH_V2_ROOT") and os.environ.get("PDEOBS_BENCH_E5_ROOT")),
                    reason="PDEOBS_BENCH_V2_ROOT and PDEOBS_BENCH_E5_ROOT not set: stored E5 blocks not checked")
def test_data_e5_plans_equal_the_stored_e5_blocks():
    """Receipt (T0): the three seeds' stored E5 blocks against their plans (labels, eval ids, population order, regimes)."""
    rs = B.dataset(E.E5_DATASET, root=os.environ["PDEOBS_BENCH_V2_ROOT"], part="test")
    found = 0
    for sd in E.E5_SEEDS:
        d = os.path.join(os.environ["PDEOBS_BENCH_E5_ROOT"], "runs", "%s__s%d" % (E.E5_TASK, sd), "eval", "e5compose")
        if not os.path.isdir(d):
            continue
        chk = S3.check_e5_against_stored(S3.plan_e5(sd), d, expected_ids=rs.ids, regime_of=rs.regime_of)
        assert chk["pass"], (sd, [k for k, b in chk["blocks"].items() if not b["pass"]])
        found += 1
    if not found:
        pytest.skip("no runs/E5compose__ns__ell0025__s<seed>/eval/e5compose under PDEOBS_BENCH_E5_ROOT")
