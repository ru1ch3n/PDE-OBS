"""Kuramoto-Sivashinsky native 1-D data ``pf5:ks_v1`` (component D10), its observation layouts (O13) and the 1-D record
contract of :mod:`pdeobs.bench` (``pdeobs-bench-ks1d/1``, grid kind :data:`~.grids.KS_GRID_KIND`).

Port of ``pf5/ks.py`` (blob a735a9ec, cohort pf5-20261109), unchanged in arithmetic, seeds and constants:
  constants :26-35, parent_ids :38-39, initial_field :42-50, integrate :53-58, burn_in :61-64, upsample :67-72, rel :75-76,
  qualify :79-115, generate :118-141, load :144-148, mask :151-165, masks :168-169, mixture_masks :172-181.
The seed function is reb.common.seed64 (:func:`pdeobs.bench.thin.rebuttal_seed64`, already a phase-1 port).

Data. u_t + u u_x + u_xx + u_xxxx = 0 on [0, 22), 128 nodes x_j = 22 j / 128, float64, ETDRK4 (h = 0.025, 64-point complex
contour), 2/3 dealiasing. Initial field of a parent: sum over m = 1..8 of (a_m cos + b_m sin)(2 pi m x / 22) exp(-(m / 4)^2),
a_m, b_m ~ N(0, 1), scaled to RMS 1, from default_rng(seed64("pf5-ks-v1", parent id)); burn-in 100 time units inside the
parent, then 15 frames at the frozen spacing. 2,400 independent parents: train 1,800, validation 300, test 300; ids
``ks_v1/<split>/<index:05d>``; no trajectory, window or descendant crosses splits. Frame spacing (frozen by
:func:`qualify` before generation): the smallest dt in {0.5, 1, 2, 4} whose mean persistence error at the third frame on the
300 validation parents is at least 0.30 (the campaign record: dt = 1.0, persistence 0.271 at dt 0.5; error floor 1.05e-7).

Layouts (64 of 128 sites unless stated): KU = uniform random without replacement; KL = every second site, offset 0 or 1;
KC = 8 blocks of 8 contiguous sites: 8 of the 16 aligned 8-site segments, then one common cyclic shift in 0..7. Seeds
seed64("pf5-ks-mask-v1", parent, layout, draw); draw 0 = the evaluation masks, draw e = training epoch e of the balanced
mixture ``mix:ks_MXR3`` (parent j of a seeded permutation takes layout (j + epoch) mod 3; the permutation depends on the
length of the training list, so positions follow the order of that list, as in the campaign).

1-D record contract ``pdeobs-bench-ks1d/1``: a record is one parent; state (15, 128) float64 on the periodic_1d grid;
forecast task frame 0 -> frames 1, 2, 3; inputs :class:`Inputs1D` (values float64, NaN where not observed, shape (N, 128, 1),
availability (N, 128)); targets :class:`pdeobs.bench.Targets` (N, 3, 128, 1), task forecast. The values stay float64
because the stored states are float64 (the 2-D FieldInputs store float32, exact for the float32 paper data only).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import common as C
from . import solvers1d as K1
from .grids import KS_GRID_KIND, Grid, ks_grid

N = 128
LENGTH = 22.0
H_GEN = 0.025
BURN = 100.0
N_FRAMES = 15
DT_CANDIDATES = (0.5, 1.0, 2.0, 4.0)
SPLITS = {"train": 1800, "validation": 300, "test": 300}
LAYOUTS = {"KU64": ("uniform", 64), "KL64": ("lattice", 64), "KC64": ("clustered", 64), "KU32": ("uniform", 32), "KU96": ("uniform", 96)}
PRIMARY = ("KU64", "KL64", "KC64")
SUPPLEMENTARY = ("KU32", "KU96")
DATASET = "pf5_ks_v1"
DATASET_KEY = "pf5:ks_v1"
FAMILY = "kuramoto_sivashinsky"
KS_CONTRACT = "pdeobs-bench-ks1d/1"
MASK_CONTRACT = "pf5-ks-mask-v1 (seed64('pf5-ks-mask-v1', parent, layout, draw))"
MIXTURE_CONTRACT = "pf5-ks-mixture-v1 (permutation seed64('pf5-ks-mixture-v1'); layout (j + epoch) mod 3; draw = epoch)"
INITIAL_FIELD_RULE = ("sum over m = 1..8 of (a_m cos + b_m sin)(2 pi m x / 22) exp(-(m / 4)^2), a_m, b_m ~ N(0, 1), scaled to RMS 1")
CAMPAIGN_RECORD = {"frame_dt": 1.0, "persistence_frame3_dt0.5": 0.271, "error_floor_task_frames": 1.05e-7,
                   "file_sha256_prefix": "44963d36", "shape": [2400, 15, 128],
                   "note": "the file digest is not reproducible (zip time stamps); compare state_sha256 with the stored receipt",
                   "source": "pf5-20261109 STATE.md 02:51 (job f04 ks-qualify / ks-generate)"}
# the bench population names of the KS parts (pf5.discover.load_ks: dev_train = the 1,800 training parents, dev_val = validation)
PARTS = {"train": "train", "validation": "validation", "test": "test", "dev_train": "train", "dev_val": "validation"}


def parent_ids(split: str) -> list:
    return ["ks_v1/%s/%05d" % (split, i) for i in range(SPLITS[split])]


def initial_field(pid: str) -> np.ndarray:
    rng = np.random.default_rng(C.seed64("pf5-ks-v1", pid))
    x = np.arange(N) * LENGTH / N
    u = np.zeros(N)
    for m in range(1, 9):
        k = 2.0 * np.pi * m / LENGTH
        w = np.exp(-(m / 4.0) ** 2)
        u += w * (rng.normal() * np.cos(k * x) + rng.normal() * np.sin(k * x))
    return u / np.sqrt(np.mean(u ** 2))


def integrate(u0: np.ndarray, t: float, n_out: int, h: float = H_GEN, n: int = N, device: str = "cpu") -> np.ndarray:
    """Batched true-KS integration: u0 (B, n) -> (B, n_out, n) at times t, 2t, ..., n_out t (fixed step h)."""
    solver = K1.Solver(n, LENGTH, device)
    sup, cf = K1.true_support()
    steps = max(1, int(round(t / h)))  # fixed step h (the generator does not use the stability heuristic of discovered equations)
    return K1.rollout_np(solver, u0, sup, cf, t, n_frames=n_out, batch=4096, steps=steps)


def burn_in(pids: list, device: str = "cpu") -> np.ndarray:
    u0 = np.stack([initial_field(p) for p in pids])
    out = integrate(u0, BURN, 1, device=device)
    return out[:, 0]


def upsample(u: np.ndarray, n2: int) -> np.ndarray:
    uh = np.fft.rfft(u)
    full = np.zeros(u.shape[:-1] + (n2 // 2 + 1,), dtype=complex)
    full[..., :uh.shape[-1]] = uh
    full[..., uh.shape[-1] - 1] *= 0.5 if u.shape[-1] % 2 == 0 else 1.0  # split the Nyquist mode
    return np.fft.irfft(full, n=n2) * (n2 / u.shape[-1])


def rel(a, b):
    return np.linalg.norm((a - b).reshape(len(a), -1), axis=1) / np.maximum(np.linalg.norm(b.reshape(len(b), -1), axis=1), C.EPS)


def qualify(out_dir, device: str = "cpu") -> dict:
    """Development-only qualification on 32 parents of a separate 'qualification' split plus the frame-spacing rule on the 300
    validation parents (trajectories only; no model is fitted here). Writes ks_qualification.json once."""
    out_dir = Path(out_dir)
    t0 = time.time()
    rep = {"utc": C.utc(), "equation": "u_t + u u_x + u_xx + u_xxxx = 0", "length": LENGTH, "nodes": N, "h": H_GEN, "burn_in": BURN, "frames": N_FRAMES,
           "integrator": "ETDRK4, 64-point complex contour, 2/3 dealiasing, float64", "initial_field": INITIAL_FIELD_RULE}
    q = ["ks_v1/qualification/%05d" % i for i in range(32)]
    u0 = burn_in(q, device)
    rep["finite_after_burn_in"] = bool(np.isfinite(u0).all())
    rep["rms_after_burn_in"] = [float(np.sqrt(np.mean(u0 ** 2, axis=1)).min()), float(np.sqrt(np.mean(u0 ** 2, axis=1)).max())]
    checks = {}
    for dt in DT_CANDIDATES:
        a = integrate(u0, dt, N_FRAMES - 1, h=H_GEN)
        b = integrate(u0, dt, N_FRAMES - 1, h=H_GEN / 4)
        c = integrate(upsample(u0, 2 * N), dt, N_FRAMES - 1, h=H_GEN / 4, n=2 * N)[..., ::2]
        e_time = [float(rel(a[:, f], b[:, f]).max()) for f in range(N_FRAMES - 1)]
        e_grid = [float(rel(b[:, f], c[:, f]).max()) for f in range(N_FRAMES - 1)]
        e_total = [float(rel(a[:, f], c[:, f]).max()) for f in range(N_FRAMES - 1)]
        checks[str(dt)] = {"max_rel_h_vs_h4": e_time, "max_rel_128_vs_256": e_grid, "max_rel_total": e_total,
                           "task_frames_1_3_max_total": max(e_total[:3])}
    rep["refinement"] = checks
    v = parent_ids("validation")
    v0 = burn_in(v, device)
    pers = {}
    for dt in DT_CANDIDATES:
        tr = integrate(v0, dt, 3)
        pers[str(dt)] = {"persistence_frame%d" % (f + 1): float(rel(v0, tr[:, f]).mean()) for f in range(3)}
    rep["persistence_validation"] = pers
    chosen = next((dt for dt in DT_CANDIDATES if pers[str(dt)]["persistence_frame3"] >= 0.30), DT_CANDIDATES[-1])
    rep["frame_dt"] = chosen
    rep["rule"] = "smallest dt in %s with mean persistence error at the third frame >= 0.30 on the 300 validation parents" % (DT_CANDIDATES,)
    rep["error_floor_task_frames"] = checks[str(chosen)]["task_frames_1_3_max_total"]
    rep["failure_criteria"] = "non-finite value or max |u| > 50 in any stored frame: numerical failure, counted, never dropped silently"
    rep["seconds"] = round(time.time() - t0, 1)
    C.write_json_once(out_dir / "ks_qualification.json", rep)
    return rep


def generate_arrays(frame_dt: float, device: str = "cpu") -> dict:
    """The 2,400 x 15 x 128 states, ids and split labels of pf5_ks_v1 for a frozen frame spacing (pf5/ks.py:118-133),
    without writing anything; 'state_sha256' is the campaign's digest rule (pf5/ks.py:139)."""
    dt = float(frame_dt)
    data, ids, split = [], [], []
    fails = 0
    for s in SPLITS:
        pids = parent_ids(s)
        u0 = burn_in(pids, device)
        tr = integrate(u0, dt, N_FRAMES - 1)
        u = np.concatenate([u0[:, None], tr], axis=1)
        bad = ~np.isfinite(u).reshape(len(u), -1).all(1) | (np.abs(np.nan_to_num(u, nan=1e9)).reshape(len(u), -1).max(1) > 50)
        fails += int(bad.sum())
        data.append(u)
        ids += pids
        split += [s] * len(pids)
    u = np.concatenate(data).astype(np.float64)
    return {"u": u, "ids": ids, "split": split, "frame_dt": dt, "numerical_failures": fails, "state_sha256": C.sha256_array(u)}


def generate(out_dir, device: str = "cpu") -> dict:
    """Regenerate pf5_ks_v1.npz from its seeds with the frame spacing frozen in <out_dir>/ks_qualification.json. Writes the
    npz and its receipt once. The file digest differs between runs (zip time stamps); 'state_sha256' does not."""
    out_dir = Path(out_dir)
    qual = C.read_json(out_dir / "ks_qualification.json")
    path = out_dir / ("%s.npz" % DATASET)
    if path.exists():
        raise FileExistsError("%s exists; bench results are never overwritten" % path)
    t0 = time.time()
    g = generate_arrays(float(qual["frame_dt"]), device)
    np.savez_compressed(path, u=g["u"], ids=np.array(g["ids"]), split=np.array(g["split"]), frame_dt=g["frame_dt"], length=LENGTH)
    rec = {"utc": C.utc(), "dataset": DATASET, "path": str(path.name), "sha256": C.sha256_file(path), "shape": list(g["u"].shape),
           "frame_dt": g["frame_dt"], "splits": {s: SPLITS[s] for s in SPLITS}, "numerical_failures": g["numerical_failures"],
           "seconds": round(time.time() - t0, 1), "state_sha256": g["state_sha256"]}
    C.write_json_once(out_dir / ("%s_receipt.json" % DATASET), rec)
    return rec


def load(root) -> tuple:
    """(u (2400, 15, 128) float64, ids, {split: row indices}, frame_dt) of <root>/pf5_ks_v1.npz (pf5/ks.py:144-148)."""
    z = np.load(Path(root) / ("%s.npz" % DATASET))
    ids = [str(x) for x in z["ids"]]
    split = np.array([str(x) for x in z["split"]])
    return z["u"], ids, {s: np.flatnonzero(split == s) for s in SPLITS}, float(z["frame_dt"])


def compare_with_stored(generated: dict, stored_root) -> dict:
    """Receipt R10 core: a regenerated state array against the stored npz (T1: max |difference| <= 1e-12, or bitwise);
    ids, split labels and frame spacing must be identical (T0)."""
    u, ids, idx, dt = load(stored_root)
    z = np.load(Path(stored_root) / ("%s.npz" % DATASET))
    split = [str(x) for x in z["split"]]
    same_shape = tuple(u.shape) == tuple(generated["u"].shape)
    diff = float(np.max(np.abs(u - generated["u"]))) if same_shape else None
    return {"stored_state_sha256": C.sha256_array(np.asarray(u, dtype=np.float64)), "generated_state_sha256": generated["state_sha256"],
            "bitwise": bool(same_shape and C.sha256_array(np.asarray(u, dtype=np.float64)) == generated["state_sha256"]),
            "max_abs_diff": diff, "ids_identical": ids == list(generated["ids"]), "split_identical": split == list(generated["split"]),
            "frame_dt_identical": float(dt) == float(generated["frame_dt"]), "pass_T1": bool(same_shape and diff is not None and diff <= 1e-12
                                                                                              and ids == list(generated["ids"])
                                                                                              and split == list(generated["split"]))}


# ------------------------------------------------------------------------------------------------------------- layouts
def mask(layout: str, pid: str, draw: int = 0) -> np.ndarray:
    kind, m = LAYOUTS[layout]
    rng = np.random.default_rng(C.seed64("pf5-ks-mask-v1", pid, layout, int(draw)))
    out = np.zeros(N, dtype=bool)
    if kind == "uniform":
        out[rng.choice(N, m, replace=False)] = True
    elif kind == "lattice":
        out[int(rng.integers(0, 2))::2] = True
    else:
        seg = rng.choice(N // 8, m // 8, replace=False)
        shift = int(rng.integers(0, 8))
        idx = (seg[:, None] * 8 + np.arange(8)[None, :] + shift) % N
        out[idx.ravel()] = True
    if out.sum() != m:
        raise AssertionError("layout %s gave %d sites, expected %d" % (layout, int(out.sum()), m))
    return out


def masks(layout: str, pids, draw: int = 0) -> np.ndarray:
    return np.stack([mask(layout, p, draw) for p in pids])


def mixture_masks(pids, epoch: int) -> np.ndarray:
    """Balanced three-layout mixture: parent j of a seeded permutation takes layout (j + epoch) mod 3; epoch 0 = draw 0 masks."""
    order = np.random.default_rng(C.seed64("pf5-ks-mixture-v1")).permutation(len(pids))
    pos = np.empty(len(pids), dtype=int)
    pos[order] = np.arange(len(pids))
    out = np.zeros((len(pids), N), dtype=bool)
    for i, p in enumerate(pids):
        lay = PRIMARY[(int(pos[i]) + epoch) % 3]
        out[i] = mask(lay, p, epoch)
    return out


def mask_digest(m: np.ndarray) -> str:
    """Packed-bit SHA-256 of one mask (the rule of pdeobs.revision.v2masks.mask_digest / bench.thin.mask_hash)."""
    return hashlib.sha256(np.packbits(np.asarray(m, dtype=bool).ravel()).tobytes()).hexdigest()


def observation(key: str, *, draw: int = 0):
    """``ks1d:KU64`` / ``KL64`` / ``KC64`` / ``KU32`` / ``KU96`` (draw 0 = evaluation masks) or the training mixture
    ``mix:ks_MXR3`` as a :class:`pdeobs.bench.ObservationSpec`."""
    from ..keys import BenchKeyError
    from ..observe import ObservationSpec
    text = str(key).strip()
    ns, _, label = text.partition(":")
    ns = ns.strip().lower()
    if ns == "mix" and label.strip().lower() == "ks_mxr3":
        return ObservationSpec("mix", "ks_MXR3", {}, MIXTURE_CONTRACT)
    if ns != "ks1d":
        raise BenchKeyError("%r: KS layouts are ks1d:<KU64|KL64|KC64|KU32|KU96> or mix:ks_MXR3" % key)
    name = label.strip().upper()
    if name not in LAYOUTS:
        raise BenchKeyError("%r: KS layouts are %s" % (key, sorted(LAYOUTS)))
    return ObservationSpec("ks1d", name, {"draw": int(draw)}, MASK_CONTRACT)


@dataclass
class MaskBlock1D:
    masks: np.ndarray
    record_ids: list
    spec: Any
    epoch: int = 0

    @property
    def digests(self) -> list:
        return [mask_digest(m) for m in self.masks]

    @property
    def block_digest(self) -> str:
        h = hashlib.sha256()
        for r, d in sorted(zip(self.record_ids, self.digests)):
            h.update(("%s:%s\n" % (r, d)).encode())
        return h.hexdigest()

    def summary(self) -> dict:
        k = self.masks.reshape(len(self.masks), -1).sum(1)
        return {"observation": self.spec.to_dict(), "records": len(self.record_ids), "grid": KS_GRID_KIND, "epoch": int(self.epoch),
                "count": {"min": int(k.min()), "max": int(k.max())} if len(k) else None, "block_digest": self.block_digest}


def mask_block(spec, pids: Sequence[str], *, epoch: int = 0) -> MaskBlock1D:
    """Masks from identities only: a ks1d layout (its draw) or the mixture at ``epoch`` over the given training list."""
    spec = observation(spec) if isinstance(spec, str) else spec
    pids = [str(p) for p in pids]
    if spec.namespace == "mix":
        return MaskBlock1D(mixture_masks(pids, int(epoch)), pids, spec, int(epoch))
    return MaskBlock1D(masks(spec.name, pids, int(spec.params.get("draw", 0))), pids, spec, 0)


def suite(key: str):
    """``ks_primary`` (KU64, KL64, KC64) or ``ks_supplementary`` (KU32, KU96): the pf5 contract.yaml views, draw 0."""
    from ..suites import ObservationSuite, SuiteView
    k = str(key).split(":", 1)[-1].strip().lower()
    if k not in ("ks_primary", "ks_supplementary"):
        raise KeyError("KS suites are ks_primary and ks_supplementary")
    views = PRIMARY if k == "ks_primary" else SUPPLEMENTARY
    return ObservationSuite(k, tuple(SuiteView(v, "ks1d:%s" % v) for v in views), "test", MASK_CONTRACT,
                            "pf5 contract.yaml views.%s; pf5/ks.py LAYOUTS" % k, note="1-D layouts on grid %s, draw 0" % KS_GRID_KIND)


# --------------------------------------------------------------------------------------------- records, inputs, targets
@dataclass
class KSData:
    """The loaded pf5_ks_v1 store: u (2400, 15, 128) float64, ids, split row indices, frame spacing and a receipt."""

    u: np.ndarray
    ids: list
    rows: dict
    frame_dt: float
    receipt: dict
    grid: Grid = field(default_factory=ks_grid)


def load_data(root) -> KSData:
    root = Path(root)
    u, ids, rows, dt = load(root)
    path = root / ("%s.npz" % DATASET)
    receipt = {"dataset": DATASET, "file_sha256": C.sha256_file(path), "state_sha256": C.sha256_array(np.asarray(u)), "shape": list(u.shape),
               "frame_dt": dt, "splits": {s: int(len(v)) for s, v in rows.items()}, "contract": KS_CONTRACT, "grid": KS_GRID_KIND}
    rp = root / ("%s_receipt.json" % DATASET)
    if rp.exists():
        stored = C.read_json(rp)
        receipt["stored_receipt"] = {k: stored.get(k) for k in ("sha256", "state_sha256", "frame_dt", "numerical_failures")}
        receipt["state_matches_stored_receipt"] = stored.get("state_sha256") == receipt["state_sha256"]
    return KSData(u, ids, rows, dt, receipt)


@dataclass
class KSRecords:
    """Records of one KS part (the 1-D analogue of :class:`pdeobs.bench.RecordSet`); ``rows`` index ``data.u``."""

    key: str
    part: str
    ids: list
    parent_ids: list
    regimes: list
    rows: np.ndarray
    data: KSData
    pde: str = FAMILY
    task: str = "forecast"

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def grid(self) -> Grid:
        return self.data.grid

    @property
    def receipt(self) -> dict:
        return dict(self.data.receipt, part=self.part, sample_ids_sha256=C.ids_sha256(self.ids))

    @property
    def regime_of(self) -> dict:
        return dict(zip(self.ids, self.regimes))


def dataset(root_or_data, part: str = "test") -> KSRecords:
    """KS records of one part. Parts: train / validation / test; dev_train (= train) and dev_val (= validation) are the pf5
    development populations. No confirmation, OOD or measured parts exist for KS."""
    from ..data import PopulationError
    if part not in PARTS:
        raise PopulationError("KS parts are %s (dev_train = train, dev_val = validation)" % (sorted(PARTS),))
    data = root_or_data if isinstance(root_or_data, KSData) else load_data(root_or_data)
    rows = np.asarray(data.rows[PARTS[part]])
    ids = [data.ids[int(i)] for i in rows]
    return KSRecords(DATASET_KEY, part, ids, list(ids), ["ks"] * len(ids), rows, data)


def records_from_data_dict(d: dict, part: str = "test") -> KSRecords:
    """KS records of one part from the campaign data dictionary (:func:`~.data.load_ks`), sharing its arrays."""
    from ..data import PopulationError
    if part not in PARTS:
        raise PopulationError("KS parts are %s" % (sorted(PARTS),))
    rows_by = {"train": np.asarray(d["train"]), "validation": np.asarray(d["dev_val"]), "test": np.asarray(d["test"])}
    data = KSData(d["traj"], [str(m["sample_id"]) for m in d["metas"]], rows_by, float(d["dt"]), dict(d.get("receipt") or {}))
    rows = rows_by[PARTS[part]]
    ids = [data.ids[int(i)] for i in rows]
    return KSRecords(DATASET_KEY, part, ids, list(ids), ["ks"] * len(ids), rows, data)


ROLE_INPUTS = "pdeobs-bench-inputs/1"


@dataclass
class Inputs1D:
    """Target-free 1-D forecast inputs: observed values of frame 0 (float64, NaN where not observed; (N, X, 1)), availability
    (N, X), ids, the grid, the observation operator; horizon 3. Never a target."""

    values: np.ndarray
    available: np.ndarray
    ids: Sequence[str]
    parent_ids: Sequence[str] | None = None
    pde: str = FAMILY
    task: str = "forecast"
    horizon: int = 3
    grid: dict = field(default_factory=lambda: ks_grid().to_dict())
    observation: dict = field(default_factory=dict)
    perturbation: dict = field(default_factory=dict)
    context: list = field(default_factory=list)
    provenance: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        from ..inputs import BenchContractError
        v = np.asarray(self.values)
        if v.ndim == 2:
            v = v[..., None]
        if v.ndim != 3 or v.dtype.kind != "f":
            raise BenchContractError("1-D inputs must be floating (N, X, C), got %s %s" % (v.shape, v.dtype))
        a = np.asarray(self.available)
        if a.dtype != bool or a.shape != v.shape[:2]:
            raise BenchContractError("availability must be boolean (N, X) matching the values")
        if self.task != "forecast" or int(self.horizon) < 1:
            raise BenchContractError("KS inputs are forecast inputs with a positive horizon")
        if not np.isfinite(v[a]).all():
            raise BenchContractError("non-finite values at available locations")
        if (a.sum(1) == 0).any():
            raise BenchContractError("a record without any available location")
        self.values = np.where(a[..., None], v, np.nan).astype(np.float64)
        self.available = a
        ids = [str(i) for i in self.ids]
        if len(ids) != v.shape[0] or len(set(ids)) != len(ids):
            raise BenchContractError("inputs: record ids must be unique, one per record")
        self.ids = ids
        if self.parent_ids is not None:
            self.parent_ids = [str(p) for p in self.parent_ids]

    def __len__(self) -> int:
        return len(self.ids)

    def zero_filled(self) -> np.ndarray:
        """(N, X) float64 with 0 at hidden sites (the campaign multiplies hidden values by the 0 mask: same products)."""
        return np.where(self.available, self.values[..., 0], 0.0)

    def sha256(self) -> str:
        h = hashlib.sha256()
        h.update(json.dumps({"ids": list(self.ids), "task": self.task, "horizon": int(self.horizon), "observation": self.observation,
                             "grid": self.grid}, sort_keys=True, default=str).encode())
        h.update(np.ascontiguousarray(self.available).tobytes())
        h.update(np.ascontiguousarray(self.values[self.available]).tobytes())
        return h.hexdigest()

    def summary(self) -> dict:
        k = self.available.sum(1)
        return {"role": ROLE_INPUTS, "records": len(self.ids), "grid": self.grid, "task": self.task, "horizon": int(self.horizon),
                "locations_per_record": {"min": int(k.min()), "max": int(k.max())}, "observation": self.observation, "sha256": self.sha256()}

    def save(self, path) -> Path:
        from ..inputs import _write
        arrays = {"values": self.values, "available": self.available, "ids": np.asarray(self.ids, dtype=str)}
        if self.parent_ids is not None:
            arrays["parent_ids"] = np.asarray(self.parent_ids, dtype=str)
        meta = {"pde": self.pde, "task": self.task, "horizon": int(self.horizon), "grid": self.grid, "observation": self.observation,
                "perturbation": self.perturbation, "context": self.context, "provenance": self.provenance, "contract": KS_CONTRACT}
        return _write(path, ROLE_INPUTS, arrays, meta)

    @classmethod
    def load(cls, path) -> "Inputs1D":
        from ..inputs import BenchContractError, _read
        a, m = _read(path, ROLE_INPUTS)
        if (m.get("grid") or {}).get("kind") is None:
            raise BenchContractError("%s is not a 1-D inputs package (no grid kind)" % path)
        return cls(values=a["values"], available=a["available"], ids=a["ids"].tolist(),
                   parent_ids=a["parent_ids"].tolist() if "parent_ids" in a else None, pde=m.get("pde", FAMILY), task=m.get("task", "forecast"),
                   horizon=int(m.get("horizon", 3)), grid=m.get("grid"), observation=m.get("observation") or {},
                   perturbation=m.get("perturbation") or {}, context=m.get("context") or [], provenance=m.get("provenance") or {})


def inputs(records: KSRecords, spec) -> Inputs1D:
    """Target-free inputs of a KS record set under one layout (draw 0 unless the spec says otherwise): frame 0 observed at the
    layout's sites only. Training mixtures are refused (they are training-only)."""
    from ..inputs import BenchContractError
    spec = observation(spec) if isinstance(spec, str) else spec
    if spec.namespace != "ks1d":
        raise BenchContractError("%s: KS test inputs use a ks1d: layout; the mixture is training-only" % spec.key)
    m = masks(spec.name, records.parent_ids, int(spec.params.get("draw", 0)))
    u0 = np.asarray(records.data.u[records.rows, 0], dtype=np.float64)
    return Inputs1D(values=np.where(m, u0, np.nan)[..., None], available=m, ids=list(records.ids), parent_ids=list(records.parent_ids),
                    observation=spec.to_dict(), context=[{"sample_id": i} for i in records.ids],
                    provenance={"dataset": records.key, "part": records.part, "receipt": records.receipt})


def full_inputs(records: KSRecords) -> Inputs1D:
    """Every site of frame 0 observed (the complete true u0: a privileged input, only for diag: arms and the full-state control)."""
    u0 = np.asarray(records.data.u[records.rows, 0], dtype=np.float64)
    a = np.ones(u0.shape, dtype=bool)
    return Inputs1D(values=u0[..., None], available=a, ids=list(records.ids), parent_ids=list(records.parent_ids),
                    observation={"key": "ks1d:full", "namespace": "ks1d", "name": "full", "params": {}, "contract": "every site observed"},
                    context=[{"sample_id": i} for i in records.ids],
                    provenance={"dataset": records.key, "part": records.part, "receipt": records.receipt, "privileged": "complete true u0"})


def targets(records: KSRecords, frames: Sequence[int] = (1, 2, 3)):
    """Frames 1..3 of the records as :class:`pdeobs.bench.Targets` (N, 3, X, 1) float64, task forecast (separate object)."""
    from ..inputs import Targets
    t = np.asarray(records.data.u[records.rows][:, list(frames)], dtype=np.float64)
    return Targets(values=t[..., None], ids=list(records.ids), task="forecast",
                   provenance={"dataset": records.key, "part": records.part, "frames": list(frames), "receipt": records.receipt})


__all__ = ["BURN", "CAMPAIGN_RECORD", "DATASET", "DATASET_KEY", "DT_CANDIDATES", "FAMILY", "H_GEN", "INITIAL_FIELD_RULE", "Inputs1D",
           "KSData", "KSRecords", "KS_CONTRACT", "LAYOUTS", "LENGTH", "MASK_CONTRACT", "MIXTURE_CONTRACT", "MaskBlock1D", "N", "N_FRAMES",
           "PARTS", "PRIMARY", "SPLITS", "SUPPLEMENTARY", "burn_in", "compare_with_stored", "dataset", "full_inputs", "generate",
           "generate_arrays", "initial_field", "inputs", "integrate", "load", "load_data", "mask", "mask_block", "mask_digest", "masks",
           "mixture_masks", "observation", "parent_ids", "qualify", "records_from_data_dict", "rel", "suite", "targets", "upsample"]
