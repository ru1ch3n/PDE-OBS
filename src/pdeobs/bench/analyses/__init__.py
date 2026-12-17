"""Analyses of :mod:`pdeobs.bench`.

Executable here:
  phase 1           ``transfer_dc`` (A11), ``deploy`` (A03), ``info`` (A01)
  phase 2, part C   ``sub`` (A04), ``overlap`` (A05), ``info_ext`` / ``info_fix`` (A02), ``e1_rpb_ood`` (A07),
                    ``e2_dc_transfer`` (A08), ``e5_compose`` (F10 privileged diagnostic arms)
  phase 3, part c   cost (A06), t7_confirm / e4_rpb_paired (A10)
  phase 3, part d   ``static5`` / ``forecast5`` / ``real5`` (A13: the x5 study aggregations STATIC-5 / FORECAST-5 / REAL-5)
Every other analysis key resolves to its catalogue card and raises :class:`~pdeobs.bench.catalog.Unavailable` with the
reason (or, for a key served outside bench such as ``numchecks``, a KeyError). The E1 / E2 / E5 entries share
``e125.run``, the T7 / E4 entries ``confirm.run`` and the x5 entries ``x5.run``; each dispatches on ``config["analysis"]``:
the key sets it, and a config naming another analysis is refused. Direct use: ``from pdeobs.bench.analyses import cost,
confirm`` (numpy only at import)."""
from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any, Mapping

PHASE1 = ("transfer_dc", "deploy", "info")
PHASE2 = ("sub", "overlap", "info_ext", "info_fix", "e1_rpb_ood", "e2_dc_transfer", "e5_compose")
# phase 3: part c (p3c.json: cost, t7_confirm, e4_rpb_paired) and part d (p3d.json: static5, forecast5, real5)
PHASE3 = ("cost", "t7_confirm", "e4_rpb_paired", "static5", "forecast5", "real5")
EXECUTABLE = PHASE1 + PHASE2 + PHASE3
# analysis key -> (module of pdeobs.bench.analyses, value of config["analysis"] the module dispatches on, or None)
ENTRIES: Mapping[str, tuple[str, str | None]] = {
    "transfer_dc": ("transfer", None), "deploy": ("deploy", None), "info": ("info", None),
    "sub": ("sub", None), "overlap": ("overlap", None), "info_ext": ("info_ext", None), "info_fix": ("info_fix", None),
    "e1_rpb_ood": ("e125", "e1_rpb_ood"), "e2_dc_transfer": ("e125", "e2_dc_transfer"), "e5_compose": ("e125", "e5_compose"),
    "cost": ("cost", None), "t7_confirm": ("confirm", "t7_confirm"), "e4_rpb_paired": ("confirm", "e4_rpb_paired"),
    "static5": ("x5", "static5"), "forecast5": ("x5", "forecast5"), "real5": ("x5", "real5"),
}


def analyze(key: str, config: Mapping[str, Any], *, out: str | Path | None = None) -> dict[str, Any]:
    """Run an analysis on a config mapping; with ``out`` (a NEW directory) the report is written once as report.json."""
    from ..catalog import require
    from ..rules import code_sha, utc, write_once_json
    name = key.split(":", 1)[1] if key.startswith("analysis:") else key
    if name not in EXECUTABLE:
        require(f"analysis:{name}")
        raise KeyError(f"analysis {name!r} has no bench implementation")
    module, selector = ENTRIES[name]
    cfg = dict(config)
    if selector is not None:
        if cfg.get("analysis", selector) != selector:
            raise ValueError(f"analysis {name!r}: the config names analysis {cfg.get('analysis')!r}")
        cfg["analysis"] = selector
    if out is not None:
        d = Path(out)
        if d.exists() and any(d.iterdir()):
            raise FileExistsError(f"{d} is not empty; analyses write into a new directory")
    run = import_module(f"{__name__}.{module}").run
    report = dict(run(cfg))
    report.update({"schema": "pdeobs-bench-analysis/1", "utc": utc(), "code": code_sha()})
    if out is not None:
        write_once_json(Path(out) / "report.json", report)
    return report


__all__ = ["ENTRIES", "EXECUTABLE", "PHASE1", "PHASE2", "PHASE3", "analyze"]
