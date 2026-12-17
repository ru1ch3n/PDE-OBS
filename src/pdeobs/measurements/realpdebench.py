"""RealPDEBench Cylinder, measured (PIV) branch: the worked integration example of the measurement interface.

Source: AI4Science-WestlakeU/RealPDEBench (Hugging Face dataset), ``cylinder/hf_dataset/real`` (Arrow shards) with the split
metadata ``cylinder/{in_dist_test,out_dist_test,remain}_params_real.json``; licence CC BY-NC 4.0. PDE-OBS does not
redistribute the data or any converted copy: files written by this module stay where the user writes them. The completed
REV-REAL evaluation used repository revision 0ae4426085d250787f96d5456bc0d30ce5f277d2.

The data (as inspected by REV-REAL): 92 water-tunnel runs, 3,990 frames each, velocity components ``u`` and ``v`` on a
64 x 128 grid. The source has no validity field; invalid PIV vectors were interpolated by the source, also through the
cylinder body. Units of the velocity are not stated in the source files inspected; the coordinate axes are stored by the
source and read by REV-REAL as metres (cylinder diameter D = 0.030).

Runs and splits (whole runs): run id = the source file name without ``.h5`` (the Reynolds number Re). The official
``in_dist`` test runs (10) form the primary test population; the official ``out_dist`` test runs (10, the source's
edge / extreme parameter list) the secondary one. Note that 8 of the 10 ``out_dist`` runs have Re inside the span of this
study's training runs (2,062-11,812); only Re 1,781 and 1,875 lie below it. The 72 ``remain`` runs are split by Re order:
validation = every seventh from position 3 (10 runs), training = the other 62. The source's own frame-level train /
validation / test windows of the ``remain`` runs share runs with training and are not used.

Frames: 20, 60, ..., 3980 of every run (stride 40, offset 20) = 100 frames per run: 6,200 training, 1,000 validation,
1,000 in_dist and 1,000 out_dist records. Record id = ``"<run>/<frame>"``.

Scoring support V: frozen from training-run statistics only (``support.npy`` / ``support.json`` written by REV-REAL's
prepare step): it excludes a disc of radius 0.75 D around the cylinder centre located from training statistics (values
interpolated through the body), the two outermost rows and columns (PIV window edge), and upstream cells whose temporal
variability exceeds 3x the upstream median (a laser-sheet shadow band); 6,909 of 8,192 cells remain. Observation
locations are drawn inside V. It is never recomputed from test runs.

Observation layouts: U<K> (uniform), C<K> (clustered), G<K> (lattice) inside V, K locations = 2K scalar readings (both
components at every location); one fixed layout per record at evaluation (repetition 0), with the generator seeded per
(layout kind, record id, repetition) exactly as in REV-REAL (:func:`layout_rng`).

Models of the completed study (checkpoints ``runs/<method>__<protocol>__s<seed>/last.pt``): the package's compact FNO
(2 -> 2 channels, geometry channel = V) and a normalised Voronoi-CNN (inputs 2 + mask + V, output 2); a per-channel
training normaliser is stored in every checkpoint under ``norm``. Classical reference: the covariance reconstruction on
the vector (u, v) restricted to V, rank 2048, ridge chosen on validation (``classical/summary.json``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .contract import Channel, EvaluationReference, GridSpec, MeasurementContractError, MeasurementInputs, RecordTable, Validity
from .layouts import availability, sample_cells
from .predictors import ARCHITECTURES, CovarianceFieldPredictor, fit_covariance, load_torch_predictor, register_architecture

CASE_ID = "realpdebench/cylinder/real"
SOURCE = {"repository": "AI4Science-WestlakeU/RealPDEBench (Hugging Face dataset)", "path": "cylinder/hf_dataset/real",
          "revision_used_by_rev_real": "0ae4426085d250787f96d5456bc0d30ce5f277d2", "licence": "CC BY-NC 4.0",
          "redistribution": "none: PDE-OBS does not redistribute the data or converted copies"}
H, W = 64, 128
DX, DY = 0.0025327452458441257, 0.0027259206399321556
X0, Y0 = 0.0028962907381355762, 0.006133321672677994
D = 0.030
STRIDE, OFFSET, FRAMES_STORED = 40, 20, 3990
FRAMES = tuple(range(OFFSET, FRAMES_STORED, STRIDE))
TEST_IN = ("3093", "3656", "4125", "4968", "5062", "5156", "5906", "7031", "8437", "9656")
TEST_OUT = ("1781", "1875", "2156", "2531", "11062", "11156", "11250", "11343", "11625", "11718")
PARTS = ("train", "validation", "test_in", "test_out")
VIEWS = ("U256", "C256", "U1024", "G256")
GRID = GridSpec(shape=(H, W), spacing=(DY, DX), origin=(Y0, X0), units="source axis units (read as metres by REV-REAL)", axis_order=("y", "x"))
CHANNELS = (Channel("u", "unspecified", "velocity component along the stored x axis, as stored by RealPDEBench (unit not stated in the source files)"),
            Channel("v", "unspecified", "velocity component along the stored y axis, as stored by RealPDEBench (unit not stated in the source files)"))
VALIDITY_NOTE = ("RealPDEBench Cylinder (measured branch) provides no validity field; invalid PIV vectors were interpolated by the source, "
                 "including through the cylinder body. Values are processed source fields, not individually verified measurements.")
REFERENCE_TYPE = "processed PIV velocity (u, v) as stored by RealPDEBench; invalid vectors interpolated by the source; no validity field"
SUPPORT_RULE = ("frozen from training-run statistics only (REV-REAL prepare step): excludes a disc of radius 0.75 D around the cylinder "
                "centre located from training statistics (values interpolated through the body), the two outermost rows and columns "
                "(PIV window edge) and upstream cells whose temporal variability exceeds 3x the upstream median (laser-sheet shadow "
                "band); never recomputed from test runs")


# ----------------------------------------------------------------------------------------------------------------------
# identities, splits, layouts
# ----------------------------------------------------------------------------------------------------------------------


def split_remain(remain_runs: Sequence[str]) -> dict[str, list[str]]:
    """The study's split of the source's ``remain`` runs: validation = every seventh run in Re order from position 3."""
    order = sorted((str(r) for r in remain_runs), key=int)
    val = order[3::7]
    return {"train": [r for r in order if r not in val], "validation": val}


def official_runs(raw_root: str | Path) -> dict[str, list[str]]:
    """Run ids of the source's split metadata files (``in_dist`` / ``out_dist`` test runs and ``remain`` runs)."""
    cyl = Path(raw_root) / "cylinder"
    out = {}
    for key, name in (("in_dist", "in_dist_test_params_real.json"), ("out_dist", "out_dist_test_params_real.json"), ("remain", "remain_params_real.json")):
        data = json.loads((cyl / name).read_text())
        out[key] = sorted((str(k).replace(".h5", "") for k in data), key=int)
    return out


def _seed64(*parts: Any) -> int:
    """The REV-REAL seed construction: SHA-256 of the labels joined by U+001F, first 8 bytes little-endian, >> 1."""
    txt = "\x1f".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(txt.encode("utf-8")).digest()[:8], "little") >> 1


def layout_rng(kind: str, key: str, rep: int = 0) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(_seed64("rev_real_layout", kind, key, int(rep))))


def parse_view(view: str) -> tuple[str, int]:
    if len(view) < 2 or view[0] not in "UCG" or not view[1:].isdigit():
        raise MeasurementContractError(f"unknown RealPDEBench view {view!r}; views are U<K>, C<K>, G<K> (e.g. {VIEWS})")
    return view[0], int(view[1:])


def layout_cells(view: str, key: str, support: np.ndarray, rep: int = 0) -> np.ndarray:
    kind, k = parse_view(view)
    return sample_cells(kind, k, support, layout_rng(kind, key, rep))


# ----------------------------------------------------------------------------------------------------------------------
# data access (compute storage only)
# ----------------------------------------------------------------------------------------------------------------------


def load_prepared(store: str | Path, part: str) -> dict[str, np.ndarray]:
    """Frames of one part from the REV-REAL prepared store (``<store>/<part>.npz``: u, v float32 (N, 64, 128), run, frame)."""
    if part not in PARTS:
        raise MeasurementContractError(f"part must be one of {PARTS}")
    with np.load(Path(store) / f"{part}.npz", allow_pickle=False) as d:
        out = {"u": d["u"], "v": d["v"], "run": d["run"].astype(str), "frame": d["frame"].astype(np.int64)}
    if out["u"].shape[1:] != (H, W):
        raise MeasurementContractError(f"unexpected frame shape {out['u'].shape[1:]}")
    return out


def load_source_frames(raw_root: str | Path, runs: Sequence[str], frames: Sequence[int] = FRAMES) -> dict[str, np.ndarray]:
    """The same frames read directly from the source's Arrow shards (needs ``pyarrow``); values are not transformed."""
    try:
        import pyarrow as pa
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise MeasurementContractError("reading the RealPDEBench Arrow shards needs the optional package 'pyarrow'") from exc
    want = {str(r) for r in runs}
    fr = np.asarray(frames, dtype=np.int64)
    got: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for p in sorted((Path(raw_root) / "cylinder/hf_dataset/real").glob("*.arrow")):
        with pa.memory_map(str(p), "r") as src:
            try:
                reader = pa.ipc.open_stream(src)
            except pa.ArrowInvalid:
                reader = pa.ipc.open_file(src)
            for batch in reader:
                table = batch.to_pydict()
                for i in range(batch.num_rows):
                    sim = str(table["sim_id"][i]).replace(".h5", "")
                    if sim not in want:
                        continue
                    t, h, w = int(table["shape_t"][i]), int(table["shape_h"][i]), int(table["shape_w"][i])
                    if (t, h, w) != (FRAMES_STORED, H, W):
                        raise MeasurementContractError(f"run {sim}: unexpected shape {(t, h, w)}")
                    u = np.frombuffer(table["u"][i], dtype=np.float32).reshape(t, h, w)
                    v = np.frombuffer(table["v"][i], dtype=np.float32).reshape(t, h, w)
                    got[sim] = (np.array(u[fr]), np.array(v[fr]))
    missing = sorted(want - set(got), key=int)
    if missing:
        raise MeasurementContractError(f"runs not found in the source shards: {missing}")
    order = [str(r) for r in runs]
    return {"u": np.concatenate([got[r][0] for r in order]), "v": np.concatenate([got[r][1] for r in order]),
            "run": np.repeat(np.asarray(order), len(fr)), "frame": np.tile(fr, len(order))}


def load_support(store: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """The frozen scoring support V and its construction record (``support.npy`` / ``support.json``)."""
    store = Path(store)
    support = np.load(store / "support.npy")
    if support.dtype != bool or support.shape != (H, W):
        raise MeasurementContractError("support.npy must be a (64, 128) boolean array")
    record = json.loads((store / "support.json").read_text())
    info = dict(record.get("support") or {})
    if info.get("cells_in_V") is not None and int(info["cells_in_V"]) != int(support.sum()):
        raise MeasurementContractError("support.npy does not match the cell count recorded in support.json")
    info.update({"rule": SUPPORT_RULE, "support_sha256": hashlib.sha256(np.ascontiguousarray(support).tobytes()).hexdigest(),
                 "frames_per_run": record.get("frames_per_run"), "records": record.get("records"), "split_runs": record.get("split_runs")})
    return support, info


def part_of_runs(split_runs: dict[str, Sequence[str]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for part, runs in split_runs.items():
        for r in runs:
            if out.setdefault(str(r), part) != part:
                raise MeasurementContractError(f"run {r} appears in two splits")
    return out


def to_measurements(frames: dict[str, np.ndarray], part: str, view: str, support: np.ndarray, support_info: dict[str, Any], *,
                    rep: int = 0, index: Sequence[int] | None = None, store: str | None = None) -> tuple[MeasurementInputs, EvaluationReference]:
    """Prediction inputs (the values at the layout locations only) and, separately, the evaluation reference."""
    idx = list(range(len(frames["u"]))) if index is None else list(index)
    runs = [str(frames["run"][i]) for i in idx]
    frs = [int(frames["frame"][i]) for i in idx]
    keys = [f"{r}/{f}" for r, f in zip(runs, frs)]
    full = np.stack([frames["u"][idx], frames["v"][idx]], axis=-1).astype(np.float32)
    cells = [layout_cells(view, k, support, rep) for k in keys]
    avail = availability(cells, (H, W))
    kind, k = parse_view(view)
    records = RecordTable(record_id=keys, run_id=runs, frame_id=frs, split=[part] * len(keys))
    provenance = {"case_id": CASE_ID, "source": SOURCE, "measurement_type": "planar PIV velocity (u, v), processed by the source",
                  "preprocessing": [f"frames {FRAMES[0]}, {FRAMES[1]}, ..., {FRAMES[-1]} of every run (stride {STRIDE}, offset {OFFSET}; "
                                    f"{len(FRAMES)} per run)", "values: unchanged float32 copies of the source arrays"],
                  "split_rule": "official in_dist / out_dist test runs; remain runs: validation every seventh in Re order from position 3",
                  "prepared_store": store}
    observation = {"layout": view, "kind": {"U": "uniform", "C": "clustered", "G": "lattice"}[kind], "locations_per_record": k,
                   "scalar_readings_per_record": 2 * k, "inside": "scoring support V", "repetition": int(rep),
                   "rule": "REV-REAL layout rule, generator seeded per (kind, record id, repetition)"}
    inputs = MeasurementInputs(values=np.where(avail[..., None], full, np.nan), available=avail, channels=CHANNELS, grid=GRID, records=records,
                               domain=support, validity=Validity("unknown", note=VALIDITY_NOTE), provenance=provenance, observation=observation)
    reference = EvaluationReference(values=full, channels=CHANNELS, grid=GRID, records=records, scoring_support=support,
                                    support_provenance=support_info, validity=Validity("unknown", note=VALIDITY_NOTE),
                                    reference_type=REFERENCE_TYPE, provenance=provenance)
    return inputs, reference


# ----------------------------------------------------------------------------------------------------------------------
# models of the completed study
# ----------------------------------------------------------------------------------------------------------------------


def _build_fno():
    from ..methods.neural import CompactFNO2d
    return CompactFNO2d(in_channels=2, out_channels=2, width=32, modes=12, layers=4, geometry_channels=1)


def _build_voronoi():
    import torch
    import torch.nn as nn
    from ..revision.models import VoronoiCNN

    class PIVVoronoiCNN(nn.Module):
        """Package Voronoi-CNN with two state channels in and out (filters 48, 7 hidden layers, kernel 7); the second
        state channel takes the second geometry slot of the input. Same layer layout as the REV-REAL model."""

        def __init__(self):
            super().__init__()
            base = VoronoiCNN(geometry_channels=2)
            net = list(base.net)
            out = net[-1]
            net[-1] = nn.Conv2d(out.in_channels, 2, out.kernel_size, padding=out.padding)
            self.net = nn.Sequential(*net)

        def forward(self, observations, mask=None, geometry=None):
            m = mask if mask.ndim == 4 else mask[:, None]
            g = geometry if geometry.ndim == 4 else geometry[:, None]
            return self.net(torch.cat([observations, m.to(observations.dtype), g.to(observations.dtype)], dim=1))
    return PIVVoronoiCNN()


GEOMETRY_SEMANTICS = "scoring-support indicator V (1 = inside the frozen support), the geometry channel used in training"
register_architecture("realpdebench_piv_fno", _build_fno, channels=CHANNELS, encoding="zero_fill", geometry=GEOMETRY_SEMANTICS,
                      description="REV-REAL compact FNO: 2 -> 2 channels, width 32, 12 modes, 4 layers, mask channel, geometry channel V")
register_architecture("realpdebench_piv_voronoi", _build_voronoi, channels=CHANNELS, encoding="nearest_fill", geometry=GEOMETRY_SEMANTICS,
                      description="REV-REAL normalised Voronoi-CNN: nearest-filled (u, v) + mask + V -> (u, v)")
METHOD_ARCHITECTURE = {"fno": "realpdebench_piv_fno", "voronoi": "realpdebench_piv_voronoi"}


def predictor_from_checkpoint(checkpoint: str | Path, support: np.ndarray, *, device: str = "cpu", batch_size: int = 32, fft: str = "native"):
    """A REV-REAL checkpoint (``last.pt``) as a :class:`TorchFieldPredictor`: architecture from its ``method`` entry, weights
    from ``model``, the frozen training normaliser from ``norm``; geometry channel and domain = V. For an FNO trained on an
    NVIDIA GPU (its run's ``completion.json`` names the device), ``fft='cufft_compat'`` reproduces that kernel on a CPU."""
    import torch
    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    method = payload.get("method") if isinstance(payload, dict) else None
    if method not in METHOD_ARCHITECTURE:
        raise MeasurementContractError(f"{checkpoint}: unknown or missing 'method' entry {method!r}; expected one of {sorted(METHOD_ARCHITECTURE)}")
    return load_torch_predictor(METHOD_ARCHITECTURE[method], str(checkpoint), geometry=np.asarray(support, dtype=np.float32), domain=support,
                                grid_shape=(H, W), device=device, batch_size=batch_size, fft=fft)


def covariance_predictor(store: str | Path, support: np.ndarray, reg: float, *, rank: int = 2048) -> CovarianceFieldPredictor:
    """The covariance reconstruction fitted on the TRAINING part of the prepared store (62 runs x 100 frames), restricted to V.
    ``reg`` must be the validation-selected value (REV-REAL ``classical/summary.json``: ``select|<view>`` -> ``cov.reg``)."""
    tr = load_prepared(store, "train")
    fields = np.stack([tr["u"], tr["v"]], axis=-1)
    return fit_covariance(fields, channels=CHANNELS, domain=support, reg=reg, rank=rank,
                          provenance={"fitted_on": "training part of the REV-REAL prepared store", "runs": int(len(set(tr["run"].tolist()))),
                                      "records": int(len(fields)), "reg_source": "validation selection of the REV-REAL classical step"})


# ----------------------------------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pdeobs.measurements.realpdebench",
                                 description="RealPDEBench Cylinder PIV -> PDE-OBS measurement packages (compute storage only; not redistributed)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    cv = sub.add_parser("convert", help="write inputs.npz (prediction inputs) and reference.npz (evaluation reference) for one part and view")
    cv.add_argument("--store", required=True, help="REV-REAL prepared store (train/validation/test_in/test_out .npz, support.npy, support.json)")
    cv.add_argument("--raw", default=None, help="optional: read the frames from the source Arrow shards under this RealPDEBench root instead")
    cv.add_argument("--part", required=True, choices=PARTS)
    cv.add_argument("--view", required=True)
    cv.add_argument("--runs", default=None, help="comma-separated run ids (default: all runs of the part)")
    cv.add_argument("--out", required=True)
    fc = sub.add_parser("fit-covariance", help="fit the covariance reconstruction on the training part and save it")
    fc.add_argument("--store", required=True)
    fc.add_argument("--reg", type=float, required=True, help="validation-selected ridge (REV-REAL classical/summary.json)")
    fc.add_argument("--rank", type=int, default=2048)
    fc.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    support, info = load_support(a.store)
    if a.cmd == "convert":
        runs = None if a.runs is None else [r.strip() for r in a.runs.split(",") if r.strip()]
        if a.raw:
            part_runs = (info.get("split_runs") or {}).get(a.part)
            frames = load_source_frames(a.raw, runs or part_runs)
        else:
            frames = load_prepared(a.store, a.part)
        index = None if runs is None else [i for i, r in enumerate(frames["run"]) if str(r) in set(runs)]
        if index is not None and not index:
            raise SystemExit(f"no records of runs {runs} in part {a.part}")
        inputs, reference = to_measurements(frames, a.part, a.view, support, info, index=index, store=str(a.store))
        out = Path(a.out)
        inputs.save(out / "inputs.npz")
        reference.save(out / "reference.npz")
        print(json.dumps({"inputs": str(out / "inputs.npz"), "reference": str(out / "reference.npz"), "summary": inputs.summary()}, default=str))
        return 0
    pred = covariance_predictor(a.store, support, a.reg, rank=a.rank)
    pred.save(a.out)
    print(json.dumps({"covariance": a.out, "describe": pred.describe()}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["CASE_ID", "CHANNELS", "FRAMES", "GRID", "METHOD_ARCHITECTURE", "SOURCE", "TEST_IN", "TEST_OUT", "VIEWS", "covariance_predictor",
           "layout_cells", "layout_rng", "load_prepared", "load_source_frames", "load_support", "official_runs", "predictor_from_checkpoint",
           "split_remain", "to_measurements"]
