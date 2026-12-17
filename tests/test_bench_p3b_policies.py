"""pdeobs.bench.policies_p3: the S-MIX5 nine-view training mixture mix:mixed_nine_views (component O03).

Synthetic tests (no data): the spec, the per-record component rule against its formula, the masks against the package's own
mixture path (pdeobs.dataset.BenchmarkDataset._spec_mask, the study's code) and against the per-pattern paper masks, the
assignment counts, the study config against the stored receipts of results/mixed_pattern_study (in this repository), the
training-only refusal. Data test (skipped unless PDEOBS_PAPER_DATA, the paper data root with
<pde>/<boundary>/smooth_grf/*/shard_*.h5, is set): the per-regime component counts of the five stored study rows recomputed
from the record metadata (T0; no field values are read). Skips are not passes."""
from __future__ import annotations

import copy
import json
import os
import types
from pathlib import Path

import numpy as np
import pytest

from pdeobs.bench import policies_p3 as PL3
from pdeobs.bench.inputs import BenchContractError

RECEIPTS = Path(__file__).resolve().parents[1] / "results" / "mixed_pattern_study" / "receipts"
FIXED500_ROWS = ("heat__deeponet", "helmholtz__deeponet", "helmholtz__fno", "navier_stokes__ufno_2d")
VIEW_LABEL = {"random_50pct": "R50", "random_65pct": "R65", "random_80pct": "R80", "block_observed_50pct": "BL", "line_sensors_50pct": "LI",
              "horizontal_lines_50pct": "H", "vertical_lines_50pct": "V", "boundary_band_50pct": "BD", "clustered_50pct": "CL"}


def _json(row, name):
    return json.loads((RECEIPTS / row / name).read_text(encoding="utf-8"))


def _row(row):
    """(pde, method, identity) of a receipt directory <pde>__<method> (stage-audit.json carries no identity field)."""
    pde, method = row.split("__")
    return pde, method, "%s/%s/%s" % (pde, method, PL3.TRAINING_VIEW)


def records(n=27, pde="heat", boundary="periodic", missing_index=()):
    out = []
    for k in range(n):
        reg = ("low", "medium", "high")[k % 3]
        md = {"sample_id": "seed-G/%s/%s/smooth_grf/%s/%05d" % (pde, boundary, reg, k), "pde": pde, "boundary": boundary, "setting": "smooth_grf",
              "regime": reg, "regime_sample_index": k // 3}
        if k in missing_index:
            del md["regime_sample_index"]
        out.append(md)
    return out


def test_spec_matches_the_stored_study_and_the_nine_views():
    sp = PL3.spec()
    auth = _json("heat__deeponet", "study-authorization.json")
    assert auth["mask_spec"] == PL3.MASK_SPEC and auth["mask_seed"] == PL3.MASK_SEED and auth["base_view"] == PL3.BASE_VIEW
    assert auth["training_view"] == PL3.TRAINING_VIEW and auth["study_id"] == PL3.STUDY_ID and auth["protocols"] == PL3.PROTOCOLS
    assert [c["component_id"] for c in auth["mask_components"]] == [c.base_id for c in sp.components]
    assert len(sp.components) == 9 and sp.cycle == tuple(range(9)) and sp.is_mixture
    stored = _json("heat__deeponet", "stage-audit.json")["mask_assignment"]["total"]
    assert set(stored) == {c.base_id for c in sp.components} and sum(stored.values()) == 1800
    views = PL3.components_match_views()
    assert set(views.values()) == set(VIEW_LABEL) and views["random_3pct-ratio-0.65"] == "random_65pct"
    assert views["line_sensors-num_lines-64-orientation-horizontal"] == "horizontal_lines_50pct"
    from pdeobs.mask_specs import is_mask_spec
    assert is_mask_spec(PL3.MASK_SPEC.strip().lower())            # BenchmarkDataset._mask routes the stored spec to _spec_mask


def test_component_rule_equals_its_formula_and_the_dataset_path():
    from pdeobs.dataset import BenchmarkDataset
    from pdeobs.schema import derive_seed
    fake = types.SimpleNamespace(mask_seed=PL3.MASK_SEED)
    for k, md in enumerate(records(n=12)):
        off = derive_seed(PL3.MASK_SEED, "mask_mixture", PL3.MASK_SPEC, md["pde"], md["boundary"], md["setting"], md["regime"])
        c = PL3.select_component(PL3.stratum_of(md), md["regime_sample_index"])
        assert c["selection_seed"] == off and c["cycle_position"] == c["index"] == (md["regime_sample_index"] + off) % 9
        m, info = PL3.training_mask(md, shape=(128, 128), dataset_index=k)
        md_ds = dict(md)
        m_ds = BenchmarkDataset._spec_mask(fake, np.zeros((128, 128, 1), dtype=np.float32), md_ds, dataset_index=k,
                                           requested=PL3.MASK_SPEC.strip().lower(), options={})
        assert np.array_equal(m, np.asarray(m_ds, dtype=bool))                       # the study's own code path, bitwise
        assert {key: md_ds[key] for key in info} == info and info["mask_component_id"] == c["component_id"]


def test_each_record_sees_its_per_pattern_sensors():
    from pdeobs.bench.analyses.sub import paper_view_masks
    from pdeobs.bench.policies import PAPER_VIEWS
    views = PL3.components_match_views()
    for md in records(n=18):
        m, info = PL3.training_mask(md)
        label = VIEW_LABEL[views[info["mask_component_id"]]]
        want = paper_view_masks([md["sample_id"]], PAPER_VIEWS[label][1], (128, 128))[0]
        assert np.array_equal(m, want), (md["sample_id"], label)


def test_assignment_counts_and_the_fixed_mixture():
    mds = records(n=30, missing_index=(4,))
    train = list(range(24))
    a = PL3.assignment(mds, train)
    assert a["training_records"] == 24 and a["records_without_regime_sample_index"] == 1 and sum(a["total"].values()) == 24
    want: dict = {}
    for k, pos in enumerate(train):
        md = mds[pos]
        c = PL3.select_component(PL3.stratum_of(md), int(md.get("regime_sample_index", k)))
        want.setdefault(md["regime"], {}).setdefault(c["component_id"], 0)
        want[md["regime"]][c["component_id"]] += 1
    assert a["per_regime"] == want and a["field_records_touched"] == a["test_records_touched"] == 0
    e0 = PL3.epoch_masks(mds[:6], 0)
    assert e0.shape == (6, 128, 128) and np.array_equal(e0, PL3.epoch_masks(mds[:6], 7))      # fixed over the epochs
    blk = PL3.mask_block(mds[:6])
    assert blk.spec.key == PL3.KEY and blk.record_ids == [m["sample_id"] for m in mds[:6]] and np.array_equal(blk.masks, e0)
    assert blk.block_digest == PL3.mask_block(mds[:6], epoch=3).block_digest
    with pytest.raises(ValueError):
        PL3.training_mask({"sample_id": "x", "regime": "low"})                      # no position and no dataset index


@pytest.mark.parametrize("row", FIXED500_ROWS)
def test_study_config_reproduces_the_stored_row_config(row):
    sa = _json(row, "stage-audit.json")
    cfg, diff = sa["config"], sa["diff_vs_frozen_base_view"]
    assert set(diff) == {"name", "data.mask"}
    base = copy.deepcopy(cfg)
    for key, pair in diff.items():
        node = base
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = pair["frozen"]
    pde, method, _ = _row(row)
    assert _json(row, "identity.json")["pde"] == pde and _json(row, "identity.json")["method"] == method
    snapshot = copy.deepcopy(base)
    assert PL3.study_config(base, pde=pde, method=method, epochs=cfg["training"]["epochs"]) == cfg
    assert base == snapshot and base["data"]["mask"] == PL3.BASE_VIEW_MASK      # the base config is not modified
    chk = PL3.check_study_config(cfg, base)
    assert chk["pass"] and chk["diff"] == diff
    with pytest.raises(ValueError):
        PL3.study_config(cfg, pde=pde, method=method, epochs=cfg["training"]["epochs"])     # the study config is not a base row


def test_the_settings_v3_row_differs_only_by_its_recorded_patch():
    sa = _json("poisson__ufno_2d", "stage-audit.json")
    cfg, diff = sa["config"], sa["diff_vs_frozen_base_view"]
    base = copy.deepcopy(cfg)
    for key, pair in diff.items():
        node = base
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = pair["frozen"]
    assert sa["protocol"] == PL3.SETTINGS_V3
    row = next(r for r in PL3.ROWS if r["identity"] == _row("poisson__ufno_2d")[2])
    assert row["protocol"] == PL3.SETTINGS_V3 and PL3.check_study_config(cfg, base, training_patch=row["training_patch"])["pass"]
    assert not PL3.check_study_config(cfg, base)["pass"]          # without the recorded patch the extra keys are refused


def test_policy_object_is_training_only():
    pol = PL3.policy()
    assert pol.key == "mix:mixed_nine_views" and pol.training_only and not pol.epoch_dependent and pol.component == "O03" and pol.cohort == "s_mix5"
    with pytest.raises(BenchContractError):
        pol.as_test_input()
    d = PL3.describe()
    assert d["spec"] == PL3.MASK_SPEC and len(d["rows"]) == 6 and set(d["protocols"]) == {PL3.FIXED500, PL3.SETTINGS_V3}
    stored_rows = {_row(r.name)[2] for r in RECEIPTS.iterdir() if (r / "stage-audit.json").is_file()}
    assert len(stored_rows) == 5 and stored_rows <= {r["identity"] for r in PL3.ROWS}
    for r in RECEIPTS.iterdir():
        if (r / "stage-audit.json").is_file():
            want = next(x for x in PL3.ROWS if x["identity"] == _row(r.name)[2])
            assert _json(r.name, "stage-audit.json")["protocol"] == want["protocol"], r.name
    json.dumps(d, default=str)


@pytest.mark.skipif(not os.environ.get("PDEOBS_PAPER_DATA"), reason="PDEOBS_PAPER_DATA not set: stored component counts not recomputed")
def test_data_component_counts_equal_the_stored_stage_audits():
    """O03 receipt (T0): the per-regime component counts of every stored row from the metadata of its 2,000 records."""
    from pdeobs.bench.analyses.sub import BOUNDARY
    from pdeobs.dataset import BenchmarkDataset
    from pdeobs.one_setting import stable_split
    checked = 0
    for p in sorted(RECEIPTS.glob("*/stage-audit.json")):
        sa = json.loads(p.read_text(encoding="utf-8"))
        pde = _row(p.parent.name)[0]
        base = Path(os.environ["PDEOBS_PAPER_DATA"]) / pde / BOUNDARY[pde] / "smooth_grf"
        shards = sorted(base.glob("*/shard_*.h5"))
        if len(shards) != 12:
            pytest.skip("expected 12 shards under %s" % base)
        ds = BenchmarkDataset(shards, task="recovery", filters={"pde": pde, "boundary": BOUNDARY[pde], "setting": "smooth_grf"})
        train, _test, receipt = stable_split(ds.metadata, PL3.MASK_SEED, "%s|%s|smooth_grf" % (pde, BOUNDARY[pde]))
        stored = sa["mask_assignment"]
        assert receipt["test_sample_ids_sha256"] == stored["test_sample_ids_sha256"], p
        got = PL3.assignment(ds.metadata, train)
        assert got["per_regime"] == stored["per_regime"] and got["total"] == stored["total"], p
        assert got["records_without_regime_sample_index"] == stored["records_without_regime_sample_index"]
        checked += 1
    assert checked == 5
