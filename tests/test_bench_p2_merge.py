"""The phase-2 merge of pdeobs.bench (synthetic; no data): the three fragments (src/pdeobs/bench/_fragments/p2a.json, p2b.json,
p2c.json) are applied to the catalogue, the registries, the routing, the analysis dispatcher and the command line, and the
covariance kernels that parts A and C ported from the same campaign lines have one implementation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pdeobs import bench as B
from pdeobs.bench import catalog as K

FRAG = Path(__file__).resolve().parents[1] / "src" / "pdeobs" / "bench" / "_fragments"
# cards a fragment leaves outside bench on purpose (bridges, results-only, still planned). The phase-3 merge (fragments
# p3a-p3d) serves M03 / M04 (p3a), M12 / T09 (p3b), A06 / A10 (p3c), T07 / A13 (p3d) and makes T02 results_only (p3d); their
# merged state is checked by tests/test_bench_p3{a,b,c,d}_fragment.py
STAY = {"F05": "results_only"}


def _frag(name):
    return json.loads((FRAG / f"{name}.json").read_text(encoding="utf-8"))


def test_phase2_cards_have_their_merged_status_and_a_planned_receipt():
    a, b, c = _frag("p2a"), _frag("p2b"), _frag("p2c")
    touched = {x["id"] for x in a["components"]} | set(b["catalog"]["cards"]) | {k for k, v in c["cards"].items() if "status" in v}
    for cid in sorted(touched):
        card = K.COMPONENTS[cid]
        assert card.status == STAY.get(cid, "bench"), cid
        if card.status == "bench":
            assert card.implementation.startswith(("pdeobs.bench", "pdeobs.measurements.regions")), cid
        assert card.receipt_status.startswith(("planned", "none planned", "verified c147 (layouts); planned")), (cid, card.receipt_status)
    for cid, want in STAY.items():
        assert K.COMPONENTS[cid].status == want, cid
    assert K.COMPONENTS["F04"].method_status == "unqualified" and K.COMPONENTS["M05"].availability == "adapter"


def test_entry_statuses_follow_the_owning_part():
    reg = K.REGISTRIES
    # part A serves the V2 dynamic references that part B listed as phase 2 (bench wins); part C serves E5
    for key in ("method:pod_affine_dynamics", "method:cov_affine_dynamics", "method:pod_persistence", "method:interp_persistence",
                "method:mean_future_trajectory"):
        assert reg["methods"].get(key).status == "bench", key
    for key in ("diag:e5_compose_cov", "diag:e5_compose_nearest", "diag:oracle_full_u0", "diag:oracle_full_u0_extended_bank",
                "diag:static_projection", "diag:rino_projection_floor"):
        e = reg["diagnostics"].get(key)
        assert e.status == "bench" and e.method_status == "privileged_diagnostic", key
    assert reg["methods"].get("method:deeponet_ar").status == "existing" and reg["methods"].get("method:cno_ar").status == "existing"
    ro = reg["methods"].get("method:retrieval_obs")                    # served since phase 3, part B (p3b.json)
    assert (ro.status, ro.method_status) == ("bench", "reference") and reg["methods"].get("method:sdift_local").status == "results_only"
    for key in ("suite:ks_primary", "suite:ks_supplementary", "suite:real_xw256", "suite:sub_grid", "suite:sub_v2"):
        assert reg["suites"].get(key).status == "bench", key
    assert reg["suites"].get("suite:e5compose").status == "bench" and reg["suites"].get("suite:v2eval7_prefix_pass250").status == "bench"
    assert reg["observations"].get("mix:old_mxc2").status == "status" and reg["observations"].get("piv:xw256").status == "bench"
    for key in ("rule:rino_v1_develop", "rule:rino_v2_dictionary"):
        assert reg["policies"].get(key).component == "M07", key
    assert {e.key for e in K.list_entries("grids")} == {"grid:regular_2d", "grid:periodic_2d", "grid:periodic_1d"}
    from pdeobs.bench.forecast.grids import GRID_KINDS
    assert {k for k, _ in GRID_KINDS.items()} == {e.key for e in K.list_entries("grids")}
    assert "PROVISIONAL" in reg["grids"].get("grid:periodic_1d").note
    with pytest.raises(K.Unavailable, match="results-only"):
        B.require("method:sdift_local")
    assert B.require("method:senseiver_v2").id == "M06" and B.require("analysis:overlap").id == "A05"


def test_the_kernels_of_parts_a_and_c_have_one_implementation():
    from pdeobs.bench import classical as CL
    from pdeobs.bench.analyses import e125 as E
    from pdeobs.bench.analyses import info_ext as IE
    for name in ("pod_eig", "ridge_multi", "cov_multi"):
        assert getattr(E, name) is getattr(CL, name), name
        assert getattr(E, name).__module__ == "pdeobs.bench.classical", name
    assert E.CHUNK == CL.CHUNK == 500
    from pdeobs.revision.information import Layout
    rng = np.random.default_rng(29)
    d, r = 90, 12
    U = np.linalg.qr(rng.standard_normal((d, r)))[0]
    lam = np.sort(rng.random(r))[::-1] + 0.05
    mu = rng.standard_normal(d)
    idx = np.sort(rng.choice(d, 20, replace=False))
    z, eps = rng.standard_normal(20), rng.standard_normal(20)
    L = Layout(U, lam, idx)
    got = IE.covariance_variants(L, mu, U, z, reg_cov=1e-3, sigma=0.02, eps_obs=eps)
    ref = CL.info_ext_predictions(L, mu, U, z, reg_cov=1e-3, sigma=0.02, eps_obs=eps)
    assert [n for n, _, _ in got] == ["cov_oct", "cov_pinv", "cov_fixed_noise"] and [s for _, _, s in got] == [0.0, 0.0, 0.02]
    assert all(np.allclose(p, ref[n], rtol=1e-12, atol=1e-14) for n, p, _ in got)          # the same three solves
    x = rng.standard_normal(d)
    region = rng.random(d) < 0.5
    assert IE.score(x + 0.1, x, region) == CL.info_ext_score(x + 0.1, x, region)
    X = rng.standard_normal((7, 9))
    assert IE.fit_prior.__module__ == "pdeobs.bench.analyses.info_ext" and CL.info_ext_s_train(X) == pytest.approx(X.std(), abs=1e-12)


def test_ks_keys_route_to_the_forecast_package():
    from pdeobs.bench.forecast import ks1d as KS
    assert B.observation("ks1d:KC64").name == "KC64" and B.observation("ks1d:KU64", draw=2).params["draw"] == 2
    assert B.observation("mix:ks_MXR3").name == "ks_MXR3"
    pids = KS.parent_ids("train")[:9]
    blk = B.masks("ks1d:KL64", pde="kuramoto_sivashinsky", parents=pids)
    assert blk.masks.shape == (9, 128) and np.array_equal(blk.masks, KS.masks("KL64", pids, 0))
    mix = B.masks("mix:ks_MXR3", pde="kuramoto_sivashinsky", parents=pids, epoch=2)
    assert np.array_equal(mix.masks, KS.mixture_masks(pids, 2))
    with pytest.raises(ValueError):
        B.masks("ks1d:KU64", pde="kuramoto_sivashinsky", parents=pids, record_ids=["x"] * 9)
    assert B.suite("suite:ks_supplementary").labels() == ["KU32", "KU96"]
    with pytest.raises(B.Unavailable, match="analyses.sub.suite"):
        B.suite("sub_grid")


def test_method_cards_exports_and_the_analysis_dispatcher():
    card = B.method("method:fno1d_ks")
    assert card["component"] == "F02" and "neural1d" in card["constructor"]
    assert B.method("method:cno1d_ks")["method_status"] == "unqualified"
    assert B.method("method:nearest_fill").name == "nearest_fill"
    assert B.forecast.ForecastPredictor is B.ForecastPredictor and issubclass(B.GateFailed, Exception)
    assert B.plan is B.suites_p2.plan and B.run_plan is B.suites_p2.run_plan and callable(B.classical.run_v4cls) and callable(B.policies.train)
    from importlib import import_module
    from pdeobs.bench import analyses as AN
    dispatch = _frag("p2c")["analyses"]["dispatch"]
    assert set(dispatch) <= set(AN.EXECUTABLE) and set(AN.PHASE1) <= set(AN.EXECUTABLE)
    for key, spec in dispatch.items():
        mod, fn = spec["entry"].split(":")
        assert mod == f"pdeobs.bench.analyses.{AN.ENTRIES[key][0]}" and callable(getattr(import_module(mod), fn)), key
        assert AN.ENTRIES[key][1] == (spec.get("config_set") or {}).get("analysis"), key
    with pytest.raises(ValueError):
        B.analyze("e1_rpb_ood", {"analysis": "e2_dc_transfer"})


def test_command_line_wiring(capsys):
    from pdeobs.bench import cli
    assert cli._delegated(["forecast", "describe"]) == ("forecast", ["describe"], [])
    assert cli._delegated(["--plugin", "json", "adapters", "--help"]) == ("adapters", ["--help"], ["json"])
    assert cli._delegated(["describe", "M05"]) is None
    assert cli.main(["forecast", "gate"]) == 3                       # the failed CNO1d gate (E-0010) exits 3
    assert cli.main(["adapters", "pins"]) == 0
    assert cli.main(["require", "method:cno_classic"]) == 0
    # A06 (p3c) and A13 (p3d) are served since the phase-3 merge; no analysis entry stays planned, so the "not executable" exit
    # is checked on a real remaining one: the results-only SDIFT entry (F05)
    assert cli.main(["require", "analysis:cost"]) == 0 and cli.main(["require", "analysis:static5"]) == 0
    assert cli.main(["require", "method:sdift_local"]) == 3
    assert cli.main(["policy", "--run", "V4C__poisson__ell009__fno__MXR3_K256__s1102"]) == 0
    out = capsys.readouterr().out
    assert "MXR3_K256" in out and "cno_classic" in out
