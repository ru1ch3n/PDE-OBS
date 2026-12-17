"""pdeobs.bench: one documented interface to every PDE-OBS component (API ``pdeobs-bench/1``, phases 1, 2 and 3).

    from pdeobs import bench as B

    B.describe("O08"); B.require("method:cno_classic")          # every component has a catalogue card
    ds   = B.dataset("v2:poisson_ell0025_ref128", root=V2, part="test")
    op   = B.observation("v2:C256", rep=0)
    inp  = B.inputs(ds, op)                                     # target-free FieldInputs
    pred = B.predict(B.from_callable(my_fn), inp)               # no target argument exists
    rep  = B.score(pred, B.targets(ds), scorer="rev8k_strict_v1")   # only with a separately supplied reference
    res  = B.resamples(ds.ids, ds.regime_of, preset_key="st5_frozen")
    cmp  = B.paired(table_a, table_b, res)                      # d = a - b (positive: b better), labels carried

Principles (inherited from pdeobs.measurements): additive only (no existing module changes behaviour); inputs and
targets are different objects; selection APIs refuse evaluation populations and the sealed confirmation set refuses any
fit; rules are frozen before the data they judge; cohort, method status and permission labels travel with every number
and aggregates refuse cross-cohort pooling and the ranking of privileged diagnostics; failures stay in the population.
Command line: ``python -m pdeobs.bench --help``. Guide: ``docs/bench.md``.

Phase 2 (docs/bench_p2a.md, bench_p2b.md, bench_p2c.md):
  B.classical, B.suites_p2 (B.plan, B.run_plan), B.policies   part A: classical references, evaluation plans, training policies
  B.forecast (B.ForecastPredictor, B.GateFailed)              part B: KS 1-D data and networks, PDE-FIND hybrid, references
  from pdeobs.bench import rino, rino_store, sdift            part C (not imported eagerly): RINO, SDIFT readers
  from pdeobs.bench.adapters import cno, senseiver, campaign  part C: fail-closed adapters and the internal campaign bridge
  pdeobs.measurements.regions                                 XW256 near-wake exclusion (part A)

Phase 3 (docs/bench_p3a.md, bench_p3b.md, bench_p3c.md, bench_p3d.md):
  B.load (B.load(key, checkpoint, ...) == B.load.load(...); B.load.load_run, ...)   part A: October FNO / Voronoi-CNN checkpoints
  from pdeobs.bench import load_receipts, cli_p3a             part A (not imported eagerly): receipt R05 helpers
  B.health, B.suites_p3, B.policies_p3, B.forecast.retrieval_obs   part B: health checks, two suites, S-MIX5 mixture, M12
  from pdeobs.bench.analyses import cost, confirm             part C (not imported eagerly): B.analyze("cost" | "t7_confirm" | ...)
  B.policies_x5, B.results_oct_old                            part D: x5 choosers, October old-data results reader
  B.analyze("static5" | "forecast5" | "real5", config)        part D: x5 study aggregations (pdeobs.bench.analyses.x5)
"""
from __future__ import annotations

API_VERSION = "pdeobs-bench/1"

from .analyses import analyze  # noqa: E402
from .catalog import (COMPONENTS, PERMISSIONS, REGISTRIES, STUDY_COMPONENTS, Card, Entry, Unavailable, catalog_markdown, cards,  # noqa: E402
                      counts, describe, list_cards, list_entries, require)
from .data import (DatasetSpec, PopulationError, RecordSet, check_selection_population, dataset, dev_partition, measured)  # noqa: E402
from .evaluate import ScoreReport, score  # noqa: E402
from .inputs import BenchContractError, FieldInputs, Prediction, Targets, inputs, targets  # noqa: E402
from .keys import AliasNotice, AmbiguousKey, BenchKeyError  # noqa: E402
from .methods import Predictor, from_callable, method, nearest_fill, predict, zero_fill  # noqa: E402
from .observe import MaskBlock, NoiseSpec, ObservationSpec, PerturbationSpec, ThinSpec, masks, observation, perturb  # noqa: E402
from .records import PerRecordTable, PoolingError, read_grid_per_identity, read_october_per_record, read_rev_csv, read_score_json, read_table  # noqa: E402
from .rules import FrozenRule, SelectionRule, freeze, require_frozen, scrub, select, write_once_json  # noqa: E402
from .stats import PRESETS, matched_offpattern, paired, pf5_paired, preset, rank, resamples, seed_summary  # noqa: E402
from .suites import ObservationSuite, suite  # noqa: E402
from . import classical, policies, suites_p2  # noqa: E402  (phase 2, part A)
from .suites_p2 import plan, run_plan  # noqa: E402
from . import forecast  # noqa: E402  (phase 2, part B)
from .forecast import ForecastPredictor, GateFailed  # noqa: E402
from . import load  # noqa: E402  (phase 3, part A: a callable module; never 'from .load import load', which would shadow it)
from . import health, policies_p3, suites_p3  # noqa: E402  (phase 3, part B)
from . import policies_x5, results_oct_old  # noqa: E402  (phase 3, part D)


def per_record(path, *, layout: str = "auto", **kw) -> PerRecordTable:
    """Read a stored per-record file: ``layout`` auto | october | grid | rev | bench | score_json, or (phase 2, part C;
    explicit only) sdift | rino | sub."""
    p = str(path)
    if layout == "auto":
        layout = "grid" if p.endswith(".jsonl.gz") else "score_json" if p.endswith(".score.json") else "bench_or_october"
    if layout == "grid":
        return read_grid_per_identity(path, **kw)
    if layout == "score_json":
        return read_score_json(path, **kw)
    if layout == "rev":
        return read_rev_csv(path, **kw)
    if layout == "october":
        return read_october_per_record(path, **kw)
    if layout == "sdift":
        from .sdift import read_per_record as _read_sdift
        return _read_sdift(path, **kw)
    if layout == "rino":
        from .rino_store import read_per_record as _read_rino
        return _read_rino(path, **kw)
    if layout == "sub":
        from .analyses.sub import read_sub_per_record
        return read_sub_per_record(path, **kw)
    if layout == "bench":
        return read_table(path)
    try:
        return read_table(path)
    except ValueError:
        return read_october_per_record(path, **kw)


list = list_cards  # noqa: A001 - B.list(...) as in the design; the builtin is not used in this module

__all__ = ["API_VERSION", "AliasNotice", "AmbiguousKey", "BenchContractError", "BenchKeyError", "COMPONENTS", "Card", "DatasetSpec", "Entry",
           "FieldInputs", "ForecastPredictor", "FrozenRule", "GateFailed", "MaskBlock", "NoiseSpec", "ObservationSpec", "ObservationSuite",
           "PERMISSIONS", "PRESETS", "PerRecordTable", "PerturbationSpec", "PoolingError", "PopulationError", "Prediction", "Predictor",
           "REGISTRIES", "RecordSet", "STUDY_COMPONENTS", "ScoreReport", "SelectionRule", "Targets", "ThinSpec", "Unavailable", "analyze",
           "cards", "catalog_markdown", "check_selection_population", "classical", "counts", "dataset", "describe", "dev_partition",
           "forecast", "freeze", "from_callable", "health", "inputs", "list", "list_cards", "list_entries", "load", "masks",
           "matched_offpattern", "measured", "method", "nearest_fill", "observation", "paired", "per_record", "perturb", "pf5_paired", "plan",
           "policies", "policies_p3", "policies_x5", "predict", "preset", "rank", "read_grid_per_identity", "read_october_per_record",
           "read_rev_csv", "read_score_json", "read_table", "require", "require_frozen", "resamples", "results_oct_old", "run_plan", "score",
           "scrub", "seed_summary", "select", "suite", "suites_p2", "suites_p3", "targets", "write_once_json", "zero_fill"]
