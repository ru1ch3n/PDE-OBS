"""Forecasting components of :mod:`pdeobs.bench` (phase 2, part B): the native 1-D Kuramoto-Sivashinsky data and layouts,
the 1-D networks with their qualification gate, the PDE-FIND + initial-state-inference hybrid (2-D and 1-D), the
training-fitted forecasting references and the same-supervision full-state control.

    from pdeobs.bench import forecast as F
    ks   = F.ks1d.dataset(KS_ROOT, part="test")                     # pf5:ks_v1, grid kind periodic_1d (PROVISIONAL label)
    inp  = F.ks1d.inputs(ks, "ks1d:KU64")                           # target-free Inputs1D
    d    = F.data.load_ks(KS_ROOT)                                  # the campaign data dictionary (train / dev / test rows)
    hyb  = F.predictors.hybrid(d, DISC_DIR, FAMILY_DIR, seed=1101)  # stored discovery + policy + encoder
    pred = F.predictors.predict(hyb, inp)                           # float64 forecast, reference_used False
    rep  = B.score(pred, F.ks1d.targets(ks), scorer="pf5_joint_h3")
    F.neural1d.CNO1D_GATE_E0010                                     # the failed CNO1d gate, reported, never hidden

Modules
  grids        grid kinds behind a registry (grid:regular_2d, grid:periodic_2d, grid:periodic_1d)
  ks1d         D10 data (port of pf5/ks.py: generator, qualification, store), O13 layouts KU64 / KL64 / KC64 / KU32 / KU96 and
               the mixture mix:ks_MXR3, the 1-D record contract pdeobs-bench-ks1d/1 (Inputs1D, targets), suites ks_primary /
               ks_supplementary
  solvers1d    1-D library and ETDRK4 solver (pf5/lib1d.py)
  solvers2d    2-D libraries and integrating-factor RK4 solvers (pf5/lib2d.py; the REV-PDEFIND solver of reb/pdefind.py)
  data         the campaign data dictionaries (paper families, KS), paper view masks, the covariance initial state
  pdefind      F01 discovery (TrainSTRidge, consensus support, recipes A-D), K-means prior, policies P1-P3, integral variant
  encoders     F01 observation-to-state encoders, POD targets, closed-form refinement, encoder recipes E1-E4
  evaluate     F01 / F10 campaign evaluation (hybrid, covariance + discovered dynamics, labelled privileged arms)
  baselines    F07 latent-linear, F08 retrieval, F09 persistence (pf5/baselines.py)
  neural1d     F02 / F03 / F04 (1-D): FNO1d, DeepONet1d, CompactCNO1d, the H0 rule and the qualification gate
  control      F06 full-state control: KS FNO1d control, compose_ks, compose2d with the replay gates
  predictors   the bench contract: target-free predictors, inputs and targets, method cards
  receipts     checks against the stored campaign artefacts (cores of receipts R09, R10, R11), each writing a new directory
  retrieval_obs  M12 (phase 3, part B): the REV-OVERLAP observation-only retrieval as a target-free forecast predictor
               (method:retrieval_obs, method:retrieval_obs_extended_bank; numpy core in bench.analyses.overlap)

Sources: the five-family study code pf5 (bundle pf5_c26b64208ead), the follow-up code reb (bundle reb_d2f5b82a8252) and the
expansion module rex/fc5.py; each module names its source files, git blob ids and line ranges. Nothing third-party is
vendored (the PDE-FIND repository has no licence; only the published algorithms are implemented).
"""
from __future__ import annotations

from . import (baselines, common, control, data, encoders, evaluate, grids, ks1d, neural1d, pdefind, predictors, receipts, retrieval_obs,
               solvers1d, solvers2d)
from .grids import GRID_KINDS, KS_GRID_KIND, Grid, grid_kind
from .neural1d import CNO1D_GATE_E0010, GateFailed
from .predictors import METHODS, ForecastPredictor, method_card, predict

FORECAST_VERSION = "pdeobs-bench-forecast/1"
COMPONENTS = {"D10": "ks1d", "O13": "ks1d", "F01": "pdefind, encoders, evaluate, solvers1d, solvers2d", "F02": "neural1d (1-D); predictors.fno_ar_campaign (2-D replay)",
              "F03": "neural1d (1-D)", "F04": "neural1d (1-D, unqualified)", "F06": "control", "F07": "baselines", "F08": "baselines",
              "F09": "baselines", "F10": "evaluate, control, predictors (diag: arms)", "M12": "retrieval_obs"}

__all__ = ["CNO1D_GATE_E0010", "COMPONENTS", "FORECAST_VERSION", "ForecastPredictor", "GRID_KINDS", "GateFailed", "Grid", "KS_GRID_KIND", "METHODS",
           "baselines", "common", "control", "data", "encoders", "evaluate", "grid_kind", "grids", "ks1d", "method_card", "neural1d", "pdefind",
           "predict", "predictors", "receipts", "retrieval_obs", "solvers1d", "solvers2d"]
