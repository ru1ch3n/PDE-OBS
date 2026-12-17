"""pdeobs.bench.forecast, part B, against the STORED campaign artefacts (cores of receipts R09-R11). Every test needs data
on the cluster and skips cleanly without it:

  PDEOBS_PF5_RESULTS     the pf5-20261109 results root (ks/, <family>/, kuramoto_sivashinsky/neural_*/)
  PDEOBS_X5_FC5          the FORECAST-5 results root <rex>/results/fc5 (ks_cno/, ks_ctrl/, compose_ks/)
  PDEOBS_PAPER_DATA      the paper data root (<pde>/periodic/smooth_grf/*/shard_*.h5) for the 2-D families
  PDEOBS_REV_PDEFIND     the rev_pdefind_v1 results root (Heat / Burgers discovery reused by pf5)
  PDEOBS_P2B_FULL=1      also the long checks (KS regeneration and qualification, KS discovery and policy, CNO gate retrain,
                         Heat hybrid / baselines on the 2-D data)
  PDEOBS_P2B_PROCESSES   optional: discovery worker processes (default: the CPUs of this process's affinity mask minus one)

Each check writes only into pytest's temporary directory. Tolerances: T0 identical; T1 1e-10; T2 1e-6 absolute (the KS
networks, encoders and rollouts were trained / evaluated on the CPU venv of the campaign)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

R = os.environ.get("PDEOBS_PF5_RESULTS")
X = os.environ.get("PDEOBS_X5_FC5")
PAPER = os.environ.get("PDEOBS_PAPER_DATA")
REV = os.environ.get("PDEOBS_REV_PDEFIND")
FULL = os.environ.get("PDEOBS_P2B_FULL") == "1"
needs_pf5 = pytest.mark.skipif(not (R and os.path.isdir(R)), reason="PDEOBS_PF5_RESULTS not set: stored PF5 artefacts unavailable")
needs_fc5 = pytest.mark.skipif(not (X and os.path.isdir(X)), reason="PDEOBS_X5_FC5 not set: stored FORECAST-5 artefacts unavailable")
needs_full = pytest.mark.skipif(not FULL, reason="PDEOBS_P2B_FULL != 1: long check skipped")
needs_paper = pytest.mark.skipif(not (PAPER and REV and os.path.isdir(PAPER)), reason="PDEOBS_PAPER_DATA / PDEOBS_REV_PDEFIND not set")
KSF = "kuramoto_sivashinsky"


def processes() -> int:
    """Discovery worker processes: PDEOBS_P2B_PROCESSES, else the CPUs this process may use minus one (the affinity mask of a
    Slurm job, not the node's core count). The results do not depend on it (pool.map keeps the order)."""
    if os.environ.get("PDEOBS_P2B_PROCESSES"):
        return max(1, int(os.environ["PDEOBS_P2B_PROCESSES"]))
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 2)
    return max(1, n - 1)


def ks_root():
    return Path(R) / "ks"


def ks_family():
    return Path(R) / KSF


@needs_pf5
def test_ks_store_matches_its_receipt():
    from pdeobs.bench.forecast import receipts as RC
    rec = RC.ks_store(ks_root())
    assert rec["pass"], rec


@needs_pf5
@pytest.mark.parametrize("method", ["fno1d", "deeponet1d"])
def test_ks_networks_replay_their_stored_scores(tmp_path, method):
    from pdeobs.bench.forecast import receipts as RC
    rec = RC.neural1d_replay(ks_root(), R, method, tmp_path / method)
    assert rec["pass"], rec


@needs_pf5
def test_ks_hybrid_replays_its_stored_scores(tmp_path):
    from pdeobs.bench.forecast import data as DA
    from pdeobs.bench.forecast import receipts as RC
    rec = RC.hybrid_replay(DA.load_ks(ks_root()), ks_family(), ks_family(), tmp_path / "hybrid")
    assert rec["pass"], rec


@needs_pf5
def test_ks_target_free_predictors_equal_the_campaign_path():
    from pdeobs.bench.forecast import data as DA
    from pdeobs.bench.forecast import receipts as RC
    d = DA.load_ks(ks_root())
    for view in ("KU64", "KC64"):
        rec = RC.target_free_equivalence(d, ks_family(), ks_family(), 1101, view)
        assert rec["pass"], rec


@needs_pf5
def test_ks_baselines_replay_their_stored_scores(tmp_path):
    from pdeobs.bench.forecast import data as DA
    from pdeobs.bench.forecast import receipts as RC
    rec = RC.baselines_replay(DA.load_ks(ks_root()), ks_family(), tmp_path / "baselines", views=["KU64", "KC64"])
    assert rec["pass"], rec


@needs_fc5
def test_ks_cno_gate_is_the_reported_failure():
    from pdeobs.bench.forecast import receipts as RC
    rec = RC.cno_gate(X)
    assert rec["pass"] and rec["gate_report"]["method_status"] == "unqualified", rec


@needs_pf5
@needs_fc5
def test_ks_control_composition_replays_its_stored_scores(tmp_path):
    from pdeobs.bench.forecast import receipts as RC
    rec = RC.ks_control_replay(ks_root(), R, X, tmp_path / "compose")
    assert rec["pass"], rec


@needs_pf5
@needs_full
def test_ks_regeneration_and_qualification(tmp_path):
    from pdeobs.bench.forecast import receipts as RC
    rec = RC.ks_regenerate(ks_root())
    assert rec["pass"], {k: v for k, v in rec.items() if k != "u"}
    q = RC.ks_qualification(ks_root(), tmp_path / "qual")
    assert q["pass"], q


@needs_pf5
@needs_full
def test_ks_discovery_and_policy_replay(tmp_path):
    from pdeobs.bench.forecast import data as DA
    from pdeobs.bench.forecast import receipts as RC
    d = DA.load_ks(ks_root())
    rec = RC.discovery_replay(d, ks_family(), tmp_path / "disc", processes=processes())
    assert rec["pass"], rec
    pol = RC.policy_replay(d, ks_family(), ks_family() / "policy.json", tmp_path / "policy")
    assert pol["pass"], pol


@needs_fc5
@needs_pf5
@needs_full
def test_ks_cno_gate_recomputed():
    from pdeobs.bench.forecast import receipts as RC
    rec = RC.cno_gate(X, ks_root(), retrain=True)
    assert rec["pass"] and rec["verdict_identical"], rec


@needs_pf5
@needs_paper
@needs_full
def test_heat_hybrid_baselines_and_reused_discovery(tmp_path):
    from pdeobs.bench.forecast import data as DA
    from pdeobs.bench.forecast import receipts as RC
    d = DA.load2d("heat", PAPER)
    fam = Path(R) / "heat"
    assert RC.encoder_digests("heat", fam)["pass"]
    rec = RC.hybrid_replay(d, Path(REV) / "heat", fam, tmp_path / "hybrid")
    assert rec["pass"], rec
    assert RC.target_free_equivalence(d, Path(REV) / "heat", fam, 1101, "R50")["pass"]
    assert RC.baselines_replay(d, fam, tmp_path / "baselines", views=["R50"])["pass"]
    disc = RC.discovery_replay(d, Path(REV) / "heat", tmp_path / "disc", cohort="rev_pdefind_v1", processes=processes())
    assert disc["pass"], disc
