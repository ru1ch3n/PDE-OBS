"""Datasets of :mod:`pdeobs.bench`: record sets with split receipts and population guards.

* ``v2:<pde>_<ell>_ref128`` and ``rpb:poisson_rpb_ref128`` go through the public October harness
  (:func:`pdeobs.revision.data.v2_config` / :func:`~pdeobs.revision.data.v2_split`), exactly as
  ``reproduce/october/score_method.py`` does: same records, same order (sorted sample ids), same receipt.
* ``paper:<pde>`` goes through :func:`pdeobs.api.load_dataset` (the documented API).
* ``measured:realpdebench_cylinder_piv`` goes through :mod:`pdeobs.measurements.realpdebench` (verified by c147).
* ``pf5:ks_v1`` (phase 2, part B) goes through :func:`pdeobs.bench.forecast.ks1d.dataset`: a ``KSRecords`` set of the 1-D
  Kuramoto-Sivashinsky store (grid kind ``grid:periodic_1d``, contract ``pdeobs-bench-ks1d/1``).

Populations. Selection (fit, choice of a setting) uses ``train``, ``validation``, ``dev_train`` or ``dev_val`` only;
``test``, ``confirm``, ``ood``, ``test_in`` and ``test_out`` are evaluation populations and are refused by every selection
API. ``confirm`` (the sealed V2 confirmation parents) additionally refuses any fit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .catalog import Unavailable
from .keys import BenchKeyError, split_key

SELECTION_POPULATIONS = ("train", "validation", "dev_train", "dev_val")
EVALUATION_POPULATIONS = ("test", "confirm", "ood", "test_in", "test_out")
SEALED_POPULATIONS = ("confirm",)
POPULATIONS = SELECTION_POPULATIONS + EVALUATION_POPULATIONS


class PopulationError(ValueError):
    """A population that the requested operation must not use (test-based selection, a fit on the sealed set, ...)."""


def check_selection_population(population: str) -> str:
    """Selection rules and fitted references may only read train / validation / dev_train / dev_val."""
    if population not in POPULATIONS:
        raise PopulationError(f"unknown population {population!r}; populations: {POPULATIONS}")
    if population not in SELECTION_POPULATIONS:
        raise PopulationError(f"population {population!r} is an evaluation population: no selection, fit or choice may use it "
                              f"(allowed: {SELECTION_POPULATIONS})")
    return population


def check_evaluation_population(population: str) -> str:
    if population not in POPULATIONS:
        raise PopulationError(f"unknown population {population!r}; populations: {POPULATIONS}")
    return population


def repo_root_default() -> Path:
    """The repository root that holds configs/ (the source checkout), or the current directory."""
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "configs" / "campaign").is_dir():
            return p
    return Path(".")


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    part: str = "test"
    grid: int | None = None
    task: str | None = None

    @property
    def namespace(self) -> str:
        return split_key(self.key)[0] or ""

    @property
    def label(self) -> str:
        return split_key(self.key)[1]


@dataclass
class RecordSet:
    """Records of one dataset part: ids (sorted), parent ids, regimes, the split receipt, grid and task.
    ``handle`` is the underlying loader object (a V2Dataset, a DatasetHandle, ...); bench never reads targets from it
    except through :func:`pdeobs.bench.inputs.targets`."""

    key: str
    part: str
    ids: list[str]
    parent_ids: list[str]
    regimes: list[str]
    grid: int
    pde: str
    task: str
    receipt: dict[str, Any]
    handle: Any = None
    recipe: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def regime_of(self) -> dict[str, str]:
        return dict(zip(self.ids, self.regimes))

    @property
    def parent_regime(self) -> dict[str, str]:
        return dict(zip(self.parent_ids, self.regimes))

    @property
    def sealed(self) -> bool:
        return self.part in SEALED_POPULATIONS

    def summary(self) -> dict[str, Any]:
        reg: dict[str, int] = {}
        for g in self.regimes:
            reg[g] = reg.get(g, 0) + 1
        return {"key": self.key, "part": self.part, "records": len(self.ids), "regimes": reg, "grid": self.grid, "pde": self.pde,
                "task": self.task, "receipt": self.receipt, "sealed": self.sealed}


V2_PDE = {"ns": "navier_stokes", "poisson": "poisson", "darcy": "darcy", "burgers": "burgers"}


def _v2_dataset_id(spec: DatasetSpec) -> tuple[str, str, str]:
    ns, label = spec.namespace, spec.label
    if ns == "rpb":
        if label != "poisson_rpb_ref128":
            raise BenchKeyError(f"{spec.key}: the RPB dataset key is rpb:poisson_rpb_ref128")
        return "v2_poisson_rpb_ref128", "poisson", "rpb"
    parts = label.split("_")
    if len(parts) != 3 or parts[2] != "ref128" or parts[0] not in V2_PDE:
        raise BenchKeyError(f"{spec.key}: V2 keys are v2:<poisson|darcy|ns>_<ell022|ell009|ell0025>_ref128")
    if parts[0] == "burgers":
        raise Unavailable(f"{spec.key}: V2 Burgers failed the numerical gate and was never used (status card D07)")
    return f"v2_{label}", V2_PDE[parts[0]], parts[1]


def dataset(spec: DatasetSpec | str, *, root: str | Path, part: str | None = None, grid: int | None = None, task: str | None = None,
            repo_root: str | Path | None = None, fill: str | None = None) -> RecordSet:
    """A record set. ``root`` is the V2 store (views ``<dataset_id>[__grid<N>][__t4]/``), the converted RPB store, the
    directory of canonical paper shards, or the KS store directory holding ``pf5_ks_v1.npz`` (``pf5:ks_v1`` returns a
    :class:`pdeobs.bench.forecast.ks1d.KSRecords`). ``part`` defaults to ``test``."""
    if isinstance(spec, str):
        spec = DatasetSpec(spec, part or "test", grid, task)
    elif part is not None or grid is not None or task is not None:
        spec = DatasetSpec(spec.key, part or spec.part, grid if grid is not None else spec.grid, task or spec.task)
    check_evaluation_population(spec.part)
    ns = spec.namespace
    if ns in ("v2", "rpb"):
        return _v2_records(spec, Path(root), repo_root, fill)
    if ns == "paper":
        return _paper_records(spec, Path(root))
    if ns == "measured":
        raise BenchKeyError(f"{spec.key}: measured data are read with bench.data.measured(...) (pdeobs.measurements)")
    if ns == "pf5":
        if spec.label == "ks_v1":
            # phase 2, part B (component D10): the KS store <root>/pf5_ks_v1.npz through bench.forecast.ks1d (KSRecords; parts
            # train / validation / test / dev_train / dev_val; grid kind grid:periodic_1d, 128 sites; forecast task)
            if spec.grid not in (None, 128):
                raise BenchKeyError(f"{spec.key}: the KS store has 128 periodic sites; grid={spec.grid} does not exist")
            if spec.task not in (None, "forecast"):
                raise BenchKeyError(f"{spec.key}: the KS records are a forecasting task (frame 0 -> frames 1-3)")
            from .forecast import ks1d
            return ks1d.dataset(root, spec.part)
        if spec.label == "paper_forecast_2d":
            raise BenchKeyError("pf5:paper_forecast_2d is the paper rollout view: use dataset('paper:<pde>', task='forecast')")
    raise BenchKeyError(f"unknown dataset key {spec.key!r} (python -m pdeobs.bench list --entries datasets)")


def _v2_records(spec: DatasetSpec, root: Path, repo_root, fill) -> RecordSet:
    from ..revision.data import input_setup, v2_config, v2_split
    dataset_id, pde, ell = _v2_dataset_id(spec)
    native = 64 if ell == "rpb" else 128
    grid = int(spec.grid or native)
    if ell == "rpb" and grid != 64:
        raise BenchKeyError("rpb:poisson_rpb_ref128 is stored on 64^2 (the 'ref128' in the id is the V2 naming); grid must be 64")
    if ell != "rpb" and grid != 128:
        from ..revision.v2spec import ADDON_ELL, ADDON_GRIDS
        if ell != ADDON_ELL or grid not in ADDON_GRIDS.get(pde, ()):
            raise BenchKeyError(f"{spec.key}: resolution views exist for {ADDON_ELL} Poisson / NS only, grids {ADDON_GRIDS}")
    if spec.part == "confirm" and ell == "rpb":
        raise BenchKeyError("RPB has no confirmation population; its parts are train / validation / test / ood")
    rec = {"id": f"bench__{dataset_id}", "pde": pde, "dataset_id": dataset_id, "method": "fno", "seed": 0, "grid": grid,
           "protocol": "U256", "n_train": 9000}
    if fill == "nearest":
        rec["fill_input"] = "nearest"
    rr = Path(repo_root) if repo_root is not None else repo_root_default()
    cfg = v2_config(rec, root, rr)
    cfg["training"]["device"] = "cpu"
    ds, receipt = v2_split(cfg, rec, spec.part)
    input_setup(rec, ds)
    ids, parents, regimes = [], [], []
    for md in ds.metadata:
        ids.append(str(md["sample_id"]))
        parents.append(str(md.get("parent_id", md["sample_id"])))
        regimes.append(str(md.get("regime", "all")))
    task = "forecast" if pde == "navier_stokes" else "recovery"
    return RecordSet(key=spec.key, part=spec.part, ids=ids, parent_ids=parents, regimes=regimes, grid=grid, pde=pde, task=task,
                     receipt=dict(receipt), handle=ds, recipe={"recipe": rec, "config": cfg})


def _paper_records(spec: DatasetSpec, root: Path) -> RecordSet:
    from ..api.data import load_dataset
    from .catalog import PAPER_PDES
    if spec.label not in PAPER_PDES:
        raise BenchKeyError(f"{spec.key}: paper keys are paper:<{'|'.join(PAPER_PDES)}>")
    handle = load_dataset(root)
    if handle.pde is not None and handle.pde != spec.label:
        raise BenchKeyError(f"{root} holds {handle.pde} records, not {spec.label}")
    task = spec.task or ("forecast" if handle.is_temporal else "recovery")
    receipt = {"sample_ids_sha256": handle.sample_ids_sha256, "records": handle.sample_count, "shards": len(handle.shards),
               "split": "pdeobs identity split (seed 20260804) via strict identity manifests; bench does not re-split"}
    return RecordSet(key=spec.key, part=spec.part, ids=[], parent_ids=[], regimes=[], grid=int(handle.resolution[0]), pde=spec.label,
                     task=task, receipt=receipt, handle=handle)


def measured(store: str | Path, *, part: str, view: str, rep: int = 0, runs: Sequence[str] | None = None):
    """(MeasurementInputs, EvaluationReference) of the RealPDEBench PIV case from the user's prepared store, through the
    documented measurement interface (pdeobs.measurements.realpdebench; verified by c147). The two objects stay separate."""
    from ..measurements import realpdebench as R
    check_evaluation_population(part)
    frames = R.load_prepared(store, part)
    support, info = R.load_support(store)
    index = None
    if runs is not None:
        want = {str(r) for r in runs}
        index = [i for i, r in enumerate(frames["run"]) if str(r) in want]
    return R.to_measurements(frames, part, view, support, info, rep=rep, index=index, store=str(store))


def dev_partition(records: Sequence[tuple[int, str, str]], family: str):
    """The executed development split (1,500 / 300 inside the 1,800 training records, seed 9101): revision.contracts."""
    from ..revision.contracts import dev_partition as _dev
    return _dev(records, family, any_count=False)


def regimes_from_ids(ids: Sequence[str]) -> dict[str, str]:
    """Regime of V2 / paper record ids from the path element (rev8k-v2/<pde>/<regime>/<ordinal>/<ell>; seed-G/.../<regime>/<i>)."""
    out = {}
    for i in ids:
        parts = str(i).split("/")
        g = next((p for p in parts if p in ("low", "medium", "high")), "all")
        out[str(i)] = g
    return out


__all__ = ["DatasetSpec", "EVALUATION_POPULATIONS", "POPULATIONS", "PopulationError", "RecordSet", "SEALED_POPULATIONS",
           "SELECTION_POPULATIONS", "check_evaluation_population", "check_selection_population", "dataset", "dev_partition", "measured",
           "regimes_from_ids", "repo_root_default"]
