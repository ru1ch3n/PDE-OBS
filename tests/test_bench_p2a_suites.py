"""pdeobs.bench.suites_p2: executable evaluation plans of the n2noise / n3geom / n4shift / n5nested / x5 suites (synthetic).

Campaign fixture: with PDEOBS_CAMPAIGN_CODE (October code: supp/, rev8k/; PDEOBS_CAMPAIGN_STACK optional) the labels, mask
and noise definitions of rev8k.evalsuite.views_of are compared with the plans in a separate process; with PDEOBS_REX_CODE
(the rex bundle) also rex.x5suite.views_x5. Data tests: PDEOBS_BENCH_V2_ROOT (V2 store) and PDEOBS_OCT_ROOT (the October
campaign root with runs/<eval id>/eval/<suite>/*.score.json) for the T0 identity of plans with stored evaluation blocks."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from pdeobs import bench as B
from pdeobs.bench import suites as S
from pdeobs.bench import suites_p2 as P
from pdeobs.revision import v2masks as VM

V2 = os.environ.get("PDEOBS_BENCH_V2_ROOT")
OCT = os.environ.get("PDEOBS_OCT_ROOT")
CODE = os.environ.get("PDEOBS_CAMPAIGN_CODE")
REX = os.environ.get("PDEOBS_REX_CODE")
DS = "v2:poisson_ell0025_ref128"


def _frozen_rpb():
    return {"record": {"kind": "frozen_rpb_geometry", "views": S.x5_views("poisson", 64), "geometry": {"gj3_policy": "drop_if_bin_capped"}},
            "path": "frozen_rpb_geometry.json", "sha256": "f" * 64}


def test_plans_reuse_the_declared_suites_and_the_campaign_definitions():
    n2 = P.plan("n2noise", dataset=DS, parent_run_id="V4C__poisson__ell0025__fno__MXR3_K256__s1101", noise_record={"s_train": 0.5})
    assert n2.labels() == B.suite("n2noise").labels() and len(n2.blocks) == 36
    assert n2.eval_id == "N2ev__n2noise__V4C__poisson__ell0025__fno__MXR3_K256__s1101" and n2.checkpoint_tag == "__parent_last"
    b = n2.blocks[5]
    assert b.noise_definition == {"kind": "gaussian on visible input values only", "sd_over_s_train": b.noise_level, "s_train": 0.5,
                                  "sd": b.noise_level * 0.5, "realization": b.noise_rep, "draw": "per (record, view, level, realization), paired across methods"}
    assert b.mask_definition == {"contract": VM.MASK_CONTRACT, "layout_owner": "parent", "view": b.proto, "replica": 0}
    assert n2.expected_n == 1800 and n2.population == "v2_test" and n2.s_train == 0.5
    g = P.plan("n3geom", dataset=DS)
    assert [x.label for x in g.blocks] == [lab for lab, _ in S.N3_VIEWS]
    assert {x.mask_definition["layout_owner"] for x in g.blocks if x.proto != "U256"} == {"grid (shared by every parent)"}
    assert all(x.clean for x in g.blocks)
    n5 = P.plan("n5nested", dataset="v2:ns_ell009_ref128")
    assert len(n5.blocks) == 18 and n5.blocks[4].rep == 1 and n5.pde == "navier_stokes"
    s = P.plan("n4shift", dataset=DS, parent_run_id="P4__poisson__ell0025__voronoi_cnn__MXR3_K256__s1101")
    assert s.dataset == "v2:poisson_ell009_ref128" and s.source_dataset == DS
    assert s.blocks[0].mask_definition["construction_shift"] == "v2_poisson_ell0025_ref128 -> v2_poisson_ell009_ref128"
    with pytest.raises(P.PlanError):
        P.plan("n4shift", dataset="v2:ns_ell009_ref128")
    with pytest.raises(P.PlanError):
        P.plan("n2noise", dataset=DS)                                   # the frozen s_train of the evaluated slice is required
    v7 = P.plan("v2eval7", dataset="rpb:poisson_rpb_ref128", parent_run_id="RPB__poisson__rpb__fno__U256__s1101")
    assert v7.labels() == [f"{v}__rep0" for v in S.RPB_EVAL7] and v7.expected_n == 256 and v7.eval_id.startswith("RPB__")
    conf = P.plan("n7confirm", dataset=DS, views=[("U256", 0), ("C256", 1)], parent_run_id="V4C__poisson__ell0025__fno__U256__s1101")
    assert conf.part == "confirm" and conf.population == "v2_confirm" and conf.expected_n == 600 and conf.labels() == ["U256__q0", "C256__q1"]
    ood = P.plan("rpbood", dataset="rpb:poisson_rpb_ref128", views=[("U256", 0)], parent_run_id="RPB__poisson__rpb__fno__U256__s1101")
    assert ood.population == "rpb_ood" and ood.eval_id == "RPBood__RPB__poisson__rpb__fno__U256__s1101"
    v14 = P.plan("v2noise14", dataset=DS, noise_record={"s_train": 0.25, "record_sha256": "r"})
    assert len(v14.blocks) == 14 and v14.blocks[1].noise_rule == "p7" and v14.blocks[1].noise_definition["s_train_record"] == "r"
    with pytest.raises(B.Unavailable):
        P.plan("old9", dataset=DS)
    again = P.plan("n2noise", dataset=DS, parent_run_id="V4C__poisson__ell0025__fno__MXR3_K256__s1101", noise_record={"s_train": 0.5})
    assert again.sha256() == n2.sha256() and P.plan("n2noise", dataset=DS, noise_record={"s_train": 0.5}).sha256() != n2.sha256()


def test_x5_plans_take_the_frozen_views_and_refuse_a_changed_declaration():
    fz = _frozen_rpb()
    nest = P.plan("x5nested", dataset="rpb:poisson_rpb_ref128", frozen_geometry=fz, parent_run_id="RPB__poisson__rpb__fno__U256__s1101")
    geo = P.plan("x5geom", dataset="rpb:poisson_rpb_ref128", frozen_geometry=fz)
    noise = P.plan("x5noise", dataset="rpb:poisson_rpb_ref128", frozen_geometry=fz, noise_record={"s_train": 0.1}, noise_declaration={"s_train": 0.1})
    assert (len(nest.blocks), len(geo.blocks), len(noise.blocks)) == (18, 10, 27)
    assert nest.eval_id == "X5Dev__x5nested__RPB__poisson__rpb__fno__U256__s1101" and nest.frozen["sha256"] == "f" * 64
    assert nest.blocks[0].mask_definition["nested"] == "prefix of the per-parent U ordering"
    assert geo.blocks[0].mask_definition["layout_owner"] == "grid (shared by every parent)" and geo.blocks[-1].mask_definition["layout_owner"] == "parent"
    assert noise.blocks[0].noise_definition["draw"].endswith("(n2_test_noise)") and noise.blocks[0].rep == 0
    with pytest.raises(P.PlanError):
        P.plan("x5noise", dataset="rpb:poisson_rpb_ref128", frozen_geometry=fz, noise_record={"s_train": 0.1}, noise_declaration={"s_train": 0.2})
    bad = {"record": dict(fz["record"], views=dict(fz["record"]["views"], x5geom=fz["record"]["views"]["x5geom"][:-1])), "path": None, "sha256": None}
    with pytest.raises(P.PlanError):
        P.plan("x5geom", dataset="rpb:poisson_rpb_ref128", frozen_geometry=bad)
    with pytest.raises(P.PlanError):
        P.plan("x5geom", dataset="rpb:poisson_rpb_ref128")
    assert P.plan("x5eval7", dataset="rpb:poisson_rpb_ref128").labels() == [f"{v}__rep0" for v in S.RPB_EVAL7]


def test_plans_from_campaign_task_files_and_eval_ids():
    t = {"id": "N4ev__n4shift__P4__darcy__ell0025__voronoi_cnn__MXR3_K256__s1101", "module": "rev8k.evalsuite", "suite": "n4shift",
         "parent_run_id": "P4__darcy__ell0025__voronoi_cnn__MXR3_K256__s1101", "test_dataset_id": "v2_darcy_ell009_ref128"}
    p = P.plan_from_task(t)
    assert p.dataset == "v2:darcy_ell009_ref128" and p.eval_id == t["id"] and p.checkpoint_tag == "__parent_last"
    r = P.plan_from_task({"id": "RPBood__RPB__poisson__rpb__fno__C256__s1101", "suite": "rpbood", "parent_run_id": "RPB__poisson__rpb__fno__C256__s1101",
                          "views": [["U256", 0], ["C256", 0], ["U1024", 0], ["C1024", 0], ["G256", 0]]})
    assert r.part == "ood" and r.labels()[0] == "U256__q0" and r.grid == 64
    n = P.plan_from_task({"id": "P7nev__P4__poisson__ell0025__voronoi_cnn__MXR3_K256__s1101", "module": "rev8k.evalnoise",
                          "parent_run_id": "P4__poisson__ell0025__voronoi_cnn__MXR3_K256__s1101"}, noise_record={"s_train": 0.3})
    # rev8k/evalnoise.py names the blocks of an evaluation-only noise task after the PARENT run (it passes the parent's task to
    # evalblock.v2_noise); the stored ids are <parent>__v2_test__parent_last__<label> (P2-A5 (b), c164)
    assert n.suite == "v2noise14" and n.eval_id == "P4__poisson__ell0025__voronoi_cnn__MXR3_K256__s1101" and n.checkpoint_tag == "__parent_last"
    e = P.plan_from_eval_id("E6ev__n5nested__E6__ns__ell009__fno__MXR6__nearest__s1101")
    assert e.dataset == "v2:ns_ell009_ref128" and e.suite == "n5nested"
    assert P.dataset_of_run("N8__ns__ell0025__fno__C256__g256__s1101") == ("v2:ns_ell0025_ref128", 256)
    assert P.dataset_of_run("N3GJ2__poisson__ell0025__fno__s1101") == ("v2:poisson_ell0025_ref128", 128)
    with pytest.raises(P.PlanError):
        P.plan_from_eval_id("N7ev__V4C__poisson__ell0025__fno__U256__s1101")


class _FakeV2:
    """A minimal V2Dataset stand-in: stored fields, per-record metadata and the layout hook of revision.data.apply_layout."""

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
        if self.layout_fn is None:      # as V2Dataset._mask: no layout applied yet -> the base mask (run_plan reads the targets first)
            m, info = np.ones(t.shape[:2], dtype=bool), {}
        else:
            m, info = self.layout_fn(md, t.shape[:2], self.epoch)
        md.update(info)
        return {"observations": np.where(m[..., None], t, 0.0).astype(np.float32), "mask": m[..., None].astype(np.float32), "target": t,
                "metadata": md}


def _fake_records(side, n=6, seed=0, part="test"):
    from pdeobs.bench.data import RecordSet
    rng = np.random.default_rng(seed)
    ids = sorted(f"rev8k-v2/poisson/{('low', 'medium', 'high')[k % 3]}/{3300 + k:05d}/ell0025" for k in range(n))
    fields = rng.standard_normal((n, side, side)).astype(np.float32)
    h = _FakeV2(fields, "poisson", ids)
    return RecordSet(key=DS, part=part, ids=ids, parent_ids=[i.rsplit("/", 1)[0] for i in ids], regimes=[i.split("/")[2] for i in ids], grid=side,
                     pde="poisson", task="recovery", receipt={"sample_ids_sha256": "x" * 64, "view": "v2_poisson_ell0025_ref128"}, handle=h), fields


def test_run_plan_writes_the_campaign_score_layout(tmp_path):
    rs, fields = _fake_records(32)
    p = P.plan("v2eval7", dataset=DS, grid=32, parent_run_id="V4C__poisson__ell0025__fno__U256__s1101")
    assert p.labels() == ["U256__rep0", "C256__rep0", "G256__rep0"]
    run = P.run_plan(p, B.zero_fill(), records=rs, out=tmp_path / "bench", allow_partial=True, labels={"cohort": "oct_v4"})
    assert run["summary"]["all_valid"] and set(run["scores"]) == set(p.labels())
    sj = run["scores"]["C256__rep0"]
    assert [e[0] for e in sj["per_record"]] == rs.ids and [e[2] for e in sj["per_record"]] == rs.regimes
    masks = np.stack([VM.protocol_mask("C256", "poisson", q, rep=0, n=32) for q in rs.parent_ids])
    n = len(rs.ids)
    pr = np.where(masks, fields, 0.0).astype(np.float32).astype(np.float64)       # the October rev8k-strict-v1 arithmetic
    t = fields.astype(np.float32).astype(np.float64)
    want = np.sqrt(((pr - t) ** 2).reshape(n, -1).sum(1)) / np.maximum(np.sqrt((t ** 2).reshape(n, -1).sum(1)), 1e-12)
    assert [e for _, e, _ in sj["per_record"]] == [float(x) for x in want]
    assert "dc" in sj and len(sj["per_record_dc"]) == len(rs.ids) and abs(sj["dc"]["mean"]["obs"]) < 1e-12
    import hashlib
    contract_mask = hashlib.sha256(np.packbits(masks).tobytes()).hexdigest()
    assert run["contracts"]["C256__rep0"]["mask_sha256"] == contract_mask
    assert json.loads((tmp_path / "bench/eval/v2eval7/summary.json").read_text())["plan_sha256"] == p.sha256()
    t3 = B.read_score_json(tmp_path / "bench/eval/v2eval7/C256__rep0.score.json", run_id=p.eval_id, view="C256__rep0")
    assert t3.values() == {i: e for i, e, _ in sj["per_record"]}
    cmp = P.compare_with_stored(run["scores"], tmp_path / "bench/eval/v2eval7")
    assert cmp["pass"] and cmp["max_scaled_diff"] == 0.0
    chk = P.check_plan_against_stored(replace(p, expected_n=len(rs.ids)), tmp_path / "bench/eval/v2eval7", expected_ids=rs.ids, regime_of=rs.regime_of)
    assert chk["labels_equal"] and all(b["ids_equal"] and b["regimes_equal"] for b in chk["blocks"].values())
    assert sj["contract_sha256"] == hashlib.sha256(json.dumps(run["contracts"]["C256__rep0"], sort_keys=True).encode()).hexdigest()
    with pytest.raises(FileExistsError):
        P.run_plan(p, B.zero_fill(), records=rs, out=tmp_path / "bench", allow_partial=True)
    with pytest.raises(P.PlanError):
        P.run_plan(p, B.zero_fill(), records=rs)                       # 6 records, the population has 1800


def test_noisy_blocks_carry_no_dc_split_and_change_only_visible_values():
    rs, fields = _fake_records(72, n=3, seed=1)
    p = P.plan("n2noise", dataset=DS, grid=72, noise_record={"s_train": 0.5})
    small = replace(p, blocks=tuple(b for b in p.blocks if b.label in ("U256__noise0.05__q1", "L256__noise0.01__q0")), expected_n=3)
    run = P.run_plan(small, B.zero_fill(), records=rs)
    assert set(run["scores"]) == {"U256__noise0.05__q1", "L256__noise0.01__q0"} and all("dc" not in s for s in run["scores"].values())
    op = B.observation("v2:U256")
    clean = B.inputs(rs, op)
    _, pert = B.perturb(op, noise=B.NoiseSpec(0.05, 1, "n2", s_train=0.5))
    noisy = B.inputs(rs, op, perturbation=pert)
    d = noisy.values[noisy.available] - clean.values[clean.available]
    assert np.array_equal(clean.available, noisy.available) and np.all(d != 0)


@pytest.mark.skipif(not CODE or not os.path.isdir(os.path.join(CODE or "", "rev8k")),
                    reason="PDEOBS_CAMPAIGN_CODE (October campaign code with rev8k/ and supp/) not set: campaign fixture skipped")
def test_plan_definitions_equal_rev8k_evalsuite_views_of():
    prog = r"""
import json, sys
from rev8k.evalsuite import views_of
out = {}
for suite, extra in (("n2noise", {}), ("n3geom", {}), ("n4shift", {"test_dataset_id": "v2_poisson_ell009_ref128"}), ("n5nested", {}),
                     ("n7confirm", {"views": [["U256", 0], ["C256", 1]]})):
    task = dict({"suite": suite}, **extra)
    ptask = {"pde": "poisson", "dataset_id": "v2_poisson_ell0025_ref128"}
    out[suite] = [[v[0], v[1], (v[3] if len(v) > 3 else "clean")] for v in views_of(task, ptask, 0.5 if suite == "n2noise" else None)]
print(json.dumps(out))
"""
    paths = [CODE, os.environ.get("PDEOBS_CAMPAIGN_STACK", ""), os.environ.get("PYTHONPATH", "")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(x for x in paths if x))
    res = subprocess.run([sys.executable, "-c", prog], capture_output=True, text=True, env=env, timeout=600)
    assert res.returncode == 0, res.stderr[-2000:]
    camp = json.loads(res.stdout.strip().splitlines()[-1])
    plans = {"n2noise": P.plan("n2noise", dataset=DS, noise_record={"s_train": 0.5}), "n3geom": P.plan("n3geom", dataset=DS),
             "n4shift": P.plan("n4shift", dataset=DS, test_dataset="v2:poisson_ell009_ref128"), "n5nested": P.plan("n5nested", dataset=DS),
             "n7confirm": P.plan("n7confirm", dataset=DS, views=[("U256", 0), ("C256", 1)])}
    for suite, rows in camp.items():
        mine = [[b.label, dict(b.mask_definition), b.noise_definition if isinstance(b.noise_definition, str) else dict(b.noise_definition)]
                for b in plans[suite].blocks]
        assert mine == rows, suite


@pytest.mark.skipif(not (CODE and REX and os.path.isdir(os.path.join(REX or "", "rex"))),
                    reason="PDEOBS_CAMPAIGN_CODE and PDEOBS_REX_CODE (rex bundle) not set: x5 campaign fixture skipped")
def test_x5_plan_definitions_equal_rex_x5suite():
    views = S.x5_views("poisson", 64)
    prog = r"""
import json, sys
from rex.x5suite import views_x5
views = json.loads(sys.argv[1])
out = {}
for suite in ("x5nested", "x5geom"):
    task = {"suite": suite, "x5_views": views[suite], "x5_frozen": {"sha256": "f" * 64}}
    out[suite] = [[v[0], v[1]] for v in views_x5(task, {"pde": "poisson", "grid": 64})]
print(json.dumps(out))
"""
    paths = [REX, CODE, os.environ.get("PDEOBS_CAMPAIGN_STACK", ""), os.environ.get("PYTHONPATH", "")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(x for x in paths if x))
    res = subprocess.run([sys.executable, "-c", prog, json.dumps(views)], capture_output=True, text=True, env=env, timeout=600)
    assert res.returncode == 0, res.stderr[-2000:]
    camp = json.loads(res.stdout.strip().splitlines()[-1])
    for suite, rows in camp.items():
        mine = [[b.label, dict(b.mask_definition)] for b in P.plan(suite, dataset="rpb:poisson_rpb_ref128", frozen_geometry=_frozen_rpb()).blocks]
        assert mine == rows, suite


@pytest.mark.skipif(not V2 or not os.path.isdir(V2 or ""), reason="PDEOBS_BENCH_V2_ROOT not set: no V2 store")
def test_run_plan_on_the_v2_store_scores_every_record():
    p = P.plan("n3geom", dataset=DS)
    small = replace(p, blocks=p.blocks[:2])
    run = P.run_plan(small, B.nearest_fill(), root=V2)
    assert run["summary"]["all_valid"] and all(s["n"] == 1800 for s in run["scores"].values())
    assert all("dc" in s for s in run["scores"].values())


@pytest.mark.skipif(not (OCT and V2 and os.path.isdir(os.path.join(OCT or "", "runs"))),
                    reason="PDEOBS_OCT_ROOT and PDEOBS_BENCH_V2_ROOT not set: stored-block identity check skipped")
def test_plans_equal_the_stored_evaluation_blocks():
    import glob
    found = 0
    for prefix in ("N2ev__n2noise__", "N3ev__n3geom__", "N4ev__n4shift__", "N5ev__n5nested__"):
        dirs = sorted(glob.glob(os.path.join(OCT, "runs", prefix + "*")))
        dirs = [d for d in dirs if glob.glob(os.path.join(d, "eval", "*", "*.score.json"))]
        if not dirs:
            continue
        eid = os.path.basename(dirs[0])
        suite = eid.split("__")[1]
        rec = None
        if suite == "n2noise":
            ds_id = P.dataset_id_of(P.dataset_of_run("__".join(eid.split("__")[2:]))[0])
            rec = os.path.join(OCT, "config", "v2_noise_scale", ds_id + ".json")
        p = P.plan_from_eval_id(eid, noise_record=rec)
        records = B.dataset(p.dataset, root=V2, part=p.part)
        chk = P.check_plan_against_stored(p, os.path.join(dirs[0], "eval", suite), expected_ids=records.ids, regime_of=records.regime_of)
        assert chk["pass"], (eid, {k: v for k, v in chk.items() if k != "blocks"}, [k for k, b in chk["blocks"].items() if not b["pass"]][:5])
        found += 1
    if not found:
        pytest.skip("no stored evaluation blocks found under PDEOBS_OCT_ROOT/runs")
