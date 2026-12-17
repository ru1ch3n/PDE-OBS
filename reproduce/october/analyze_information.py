"""Information analysis of observation layouts on the October V2 static slices: does coverage or a training-prior information score explain recovery error, does added information reach the fixed networks, and does a more uniform training layout lower a declared deployment risk. No neural training; the historical masks, the October covariance rule and the scorer are unchanged.

INFO-GEO   coverage Q2 (primary), fill distance, nearest-distance quantiles of every real mask of the seven V2 views; the known Dirichlet ring is a separate column, never part of K.
INFO-COV   training-prior posterior risk at the fixed noise sigma = 0.01 s_train (s_train: population standard deviation of the training values, one sigma per slice) and the noiseless pseudoinverse limit. Achieved errors on held-out PDE records: covariance under the October rule (validation-selected reg), covariance at the noise level with the same noise field, pseudoinverse covariance, interpolation, nearest fill, gappy POD, fixed networks.
INFO-MONO  Poisson rough and Darcy rough: 300 test parents (100 per regime, chosen by identity before any error is read), K = 64..4096 nested within each of reps 0, 1, 2. Same prior, sigma, evaluation region, and noise values on shared cells. Fixed networks replayed on the same masks.
INFO-TRAIN the V4-C / P4 matrices: R_deploy(v) = mean over w in (U256, C256, L256) of E(v, w), v in (U256, C256, L256, MXR3), per seed and paired over parents. Each destination stays visible.

Prediction of difficulty: M0 log K; M1 log K + log Q2; M2 log posterior risk (retained posterior risk + tail); M12 all three. y = log of the full-field squared error per (parent, layout). One intercept per parent, so only differences between layouts of one parent count. Slopes come from validation parents; the score is the share of the within-parent variation explained on test parents. Leave-one-family-out: slopes without that family, score on that family only. Fixed-K concordance needs no fit: within a parent, are two layouts of one K ordered the same way by the measure and by the error. Clean inputs pair with the noiseless risk, noisy inputs with the risk at their noise.

Steps, in this order: fit (training covariance of each slice), slice (Table A and Table B of one slice and split), mono (nested layouts of the two rough slices), neural (one October run replayed on the analysis masks), train (deployment risk from the October matrices), analyze (fits, concordance, tables and figures). Paths: --data-root holds the October V2 slices, --models-root the October model weights (<run>/weights.pt), --repo is this repository (results/revision_october), --out receives every output."""
from __future__ import annotations

import argparse
import csv
import glob
import gzip
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from pdeobs.revision import information as F
from pdeobs.revision.contracts import TRAIN_SEEDS
from pdeobs.storage import sha256_file

EPS = 1e-12


def data_root() -> Path:
    """October V2 data (one directory per slice, e.g. v2_poisson_ell0025_ref128); set by --data-root, read through the environment so that worker processes see it."""
    return Path(os.environ["PDEOBS_INFO_DATA_ROOT"])


def models_root() -> Path:
    """October model weights, <run>/weights.pt; set by --models-root."""
    return Path(os.environ["PDEOBS_INFO_MODELS_ROOT"])


def noise_config_root():
    """Optional directory with v2_noise_scale/<dataset>.json, recorded next to the fitted training scale; set by --noise-config-root."""
    p = os.environ.get("PDEOBS_INFO_NOISE_CONFIG_ROOT")
    return Path(p) if p else None


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def write_json(path, obj, indent=1) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-%d" % os.getpid())
    tmp.write_text(json.dumps(obj, indent=indent, sort_keys=False, allow_nan=False, default=_json_default))
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_csv_gz(path, header, rows) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-%d" % os.getpid())
    n = 0
    with gzip.open(tmp, "wt", encoding="utf-8", newline="", compresslevel=5) as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)
            n += 1
    os.replace(tmp, path)
    return n


def align_by_id(expected_ids, ids, values: np.ndarray) -> np.ndarray:
    """Align per-record arrays by identity; refuses missing, extra or repeated identities (never by row order)."""
    ids = [str(i) for i in ids]
    expected_ids = [str(i) for i in expected_ids]
    if len(set(ids)) != len(ids):
        raise ValueError("repeated identities in a block")
    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError("repeated identities in the expected population")
    if set(ids) != set(expected_ids):
        raise ValueError("identity mismatch: %d missing, %d extra" % (len(set(expected_ids) - set(ids)), len(set(ids) - set(expected_ids))))
    pos = {i: k for k, i in enumerate(ids)}
    return np.asarray(values)[[pos[i] for i in expected_ids]]


def env_receipt() -> dict:
    import platform
    import socket
    rec = {"host": socket.gethostname(), "python": platform.python_version(), "numpy": np.__version__, "utc": utc(), "job": os.environ.get("SLURM_JOB_ID"), "partition": os.environ.get("SLURM_JOB_PARTITION")}
    try:
        import torch
        rec["torch"] = torch.__version__
        rec["cuda"] = torch.version.cuda
        rec["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception as e:  # noqa: BLE001 - a CPU run may not need torch
        rec["torch"] = "unavailable: %s" % e
    return rec

def per_record_root():
    """The october2026/results folder of the dataset repository (part-A/update_20261021/per_record/v2eval7.csv.gz and the part-B counterpart); set by --per-record-root."""
    p = os.environ.get("PDEOBS_INFO_PER_RECORD_ROOT")
    return Path(p) if p else None


OCT_PER_RECORD = ("part-A/update_20261021/per_record/v2eval7.csv.gz", "part-B/update_20261021/per_record/v2eval7.csv.gz")


def read_oct(prefixes, files=OCT_PER_RECORD) -> dict:
    """{run: {view: {sample: error}}} of the October per-record exports for runs starting with one of the prefixes. View labels keep their replica suffix: U256__rep0."""
    root = per_record_root()
    if root is None:
        raise SystemExit("--per-record-root is required: the october2026/results folder of the dataset repository")
    out = defaultdict(lambda: defaultdict(dict))
    for name in files:
        p = root / name
        if not p.exists():
            raise SystemExit("missing October per-record export: %s" % p)
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                run = r.get("run_id", "")
                if run.startswith(prefixes):
                    out[run][r["view"]][r["sample_id"]] = float(r["error"])
    return out


def parse_run(run: str) -> dict:
    p = run.split("__")
    proto = "__".join(p[4:-1]) or {"N3GJ2": "GJ2_K256", "N5MXR6": "MXR6_K256_K1024"}.get(p[0], "")
    pde = {"ns": "navier_stokes"}.get(p[1], p[1])
    return {"cohort": p[0], "key": p[1], "pde": pde, "ell": p[2], "method": p[3], "protocol": proto, "seed": int(p[-1][1:]), "grid": 128, "dataset_id": "v2_%s_%s_ref128" % (p[1], p[2])}


def recipe_of(run: str, recipes_path: Path) -> dict:
    """The frozen recipe of a run. P7 (one change: the MXR6 protocol) reuses the frozen P4 recipe of its slice, as documented in results/revision_october/README.md; a nearest-fill suffix selects the input fill, not a recipe."""
    import yaml
    info = parse_run(run)
    groups = yaml.safe_load(open(recipes_path, encoding="utf-8"))["groups"]
    cohort = {"P7": "P4"}.get(info["cohort"], info["cohort"])
    for g in groups:
        if g["cohort"] == cohort and g["dataset_id"] == info["dataset_id"] and g["method"] == info["method"] and "recipe" in g:
            rec = dict(g["recipe"])
            proto = info["protocol"].replace("__nearest", "")
            rec.update(id=run, pde=info["pde"], dataset_id=info["dataset_id"], protocol=proto, seed=info["seed"], grid=rec.get("grid"))
            return rec
    raise SystemExit("no frozen recipe for %s" % run)


class CachedBase:
    """Keeps decoded HDF5 samples of the selected records in memory: every mask re-reads the same records."""

    def __init__(self, base):
        self.base = base
        self.cache = {}

    def __getitem__(self, i):
        s = self.cache.get(i)
        if s is None:
            s = self.base[i]
            self.cache[i] = s
        return s

    def __getattr__(self, name):
        return getattr(self.base, name)


def _layout_cells(layout: str, pde: str, parent: str, n: int = 128) -> np.ndarray:
    from pdeobs.revision import v2masks as VM
    if VM.N3_PROTO.match(layout):
        m, _ = VM.n3_mask(layout, pde, "", 0, n=n)
    else:
        m = VM.protocol_mask(layout, pde, parent, rep=0, n=n)
    return np.flatnonzero(np.asarray(m, dtype=bool).ravel())


def _spectrum(U: np.ndarray, lam: np.ndarray, idx: np.ndarray):
    """A = S U Lambda^(1/2). Singular values s (descending, length min(K, r)) and v = diag(Q^T Lambda Q) on those directions; the K x K Gram for K <= r."""
    sw = np.sqrt(lam)
    A = U[idx] * sw
    K, r = A.shape
    if K <= r:
        G = A @ A.T
        w, P = np.linalg.eigh(G)
        w, P = w[::-1], P[:, ::-1]
        w = np.maximum(w, 0.0)
        s = np.sqrt(w)
        pos = s > 0
        Q = np.zeros((r, K))
        Q[:, pos] = (A.T @ P[:, pos]) / s[pos]
    else:
        w, Q = np.linalg.eigh(A.T @ A)
        w, Q = w[::-1], Q[:, ::-1]
        w = np.maximum(w, 0.0)
        s = np.sqrt(w)
    v = (Q * Q * lam[:, None]).sum(0)
    return s, v


def _post_trace(s: np.ndarray, v: np.ndarray, lam: np.ndarray, sigma: float) -> float:
    s2 = s * s
    return float(lam.sum()) - float((s2 / (s2 + sigma * sigma) * v).sum())


def numeric_checks(U, lam, pde: str, parents, sigma0: float) -> dict:
    """On the fitted basis of a slice: direct K-space solve against the fast formula, sensor-order invariance, nested non-increase (U64 in U256 in U1024)."""
    rep = {"direct_vs_fast_max_rel": 0.0, "order_invariance_max_rel": 0.0, "nested_violations": 0, "nested_pairs": 0, "min_eig_scs": []}
    rng = np.random.default_rng(0)
    for parent in parents:
        for layout in ("U256", "C256"):
            idx = _layout_cells(layout, pde, parent)
            s, v = _spectrum(U, lam, idx)
            for rel in (1e-3, 1e-1):
                sig = rel * sigma0
                fast = _post_trace(s, v, lam, sig)
                A = U[idx] * np.sqrt(lam)
                G = A @ A.T + sig * sig * np.eye(len(idx))
                CS = (U * lam) @ U[idx].T
                sol = np.linalg.solve(G, CS.T)
                direct = float(lam.sum()) - float((sol * CS.T).sum())
                rep["direct_vs_fast_max_rel"] = max(rep["direct_vs_fast_max_rel"], abs(fast - direct) / max(abs(direct), 1e-300))
                perm = rng.permutation(idx)
                s2, v2 = _spectrum(U, lam, perm)
                rep["order_invariance_max_rel"] = max(rep["order_invariance_max_rel"], abs(_post_trace(s2, v2, lam, sig) - fast) / max(abs(fast), 1e-300))
            A0 = U[idx] * np.sqrt(lam)
            w0 = np.linalg.eigvalsh(A0 @ A0.T)
            rep["min_eig_scs"].append(float(w0[0] / max(float(w0[-1]), 1e-300)))
        prev = None
        for k in ("U64", "U256", "U1024"):
            idx = _layout_cells(k, pde, parent)
            if prev is not None and not set(prev.tolist()) <= set(idx.tolist()):
                raise RuntimeError("U<K> layouts are not nested for parent %s" % parent)
            s, v = _spectrum(U, lam, idx)
            cur = _post_trace(s, v, lam, 1e-3 * sigma0)
            if prev is not None:
                rep["nested_pairs"] += 1
                if cur > last * (1 + 1e-10):
                    rep["nested_violations"] += 1
            prev, last = idx, cur
    rep["min_eig_scs"] = float(min(rep["min_eig_scs"]))  # relative to the largest eigenvalue, before any clamp
    return rep


BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"


def set_style(plt):
    plt.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.unicode_minus": False, "axes.formatter.use_mathtext": True, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def embedded_fonts(path: Path) -> list:
    """Base font names of a matplotlib PDF, for the font check of the figures."""
    import re
    return sorted({x.decode("ascii", "replace") for x in re.findall(rb"/BaseFont\s*/([^\s/>]+)", path.read_bytes())})


LAYOUTS = ("U256", "C256", "L256", "G256", "U1024", "C1024", "L1024")
NESTED = (64, 128, 256, 512, 1024, 4096)
REPS = (0, 1, 2)
SLICES = (("poisson", "ell009", "Poisson medium"), ("poisson", "ell0025", "Poisson rough"), ("darcy", "ell009", "Darcy medium"), ("darcy", "ell0025", "Darcy rough"))
MONO_SLICES = (("poisson", "ell0025", "Poisson rough"), ("darcy", "ell0025", "Darcy rough"))
NOISE_REL = 0.01
RANK = 2048
GRID = 128
PROTOCOLS = ("U256", "C256", "L256", "MXR3_K256")
DESTINATIONS = ("U256", "C256", "L256")
VAL_FAMILIES = (("V4C", "fno"), ("P4", "voronoi_cnn"))
MONO_MODELS = {("poisson", "ell0025"): ("V4C__poisson__ell0025__fno__U256", "V4C__poisson__ell0025__fno__MXR3_K256", "V4D__poisson__ell0025__fno__U1024", "P4__poisson__ell0025__voronoi_cnn__U256", "P4__poisson__ell0025__voronoi_cnn__MXR3_K256", "P7__poisson__ell0025__voronoi_cnn__MXR6_K256_K1024", "E6__poisson__ell0025__fno__GJ2__nearest"),
               ("darcy", "ell0025"): ("V4C__darcy__ell0025__fno__U256", "V4C__darcy__ell0025__fno__MXR3_K256", "P4__darcy__ell0025__fno__U1024", "P4__darcy__ell0025__voronoi_cnn__U256", "P4__darcy__ell0025__voronoi_cnn__MXR3_K256", "P7__darcy__ell0025__voronoi_cnn__MXR6_K256_K1024", "P7__darcy__ell0025__fno__MXR3_K256__nearest")}
HEADER_A = ["dataset_id", "part", "sample_id", "parent_id", "regime", "grid", "protocol", "rep", "mask_sha256", "mask_shared", "K", "eligible_count", "q2", "fill_distance_max", "nearest_distance_p50", "nearest_distance_p90", "q2_with_boundary", "fill_distance_max_with_boundary", "prior_id", "retained_rank", "retained_variance_fraction", "noise_std", "prior_risk", "tail_variance", "posterior_risk", "information_fraction", "posterior_risk_noiseless", "information_fraction_noiseless", "numerical_rank"]
HEADER_B = ["dataset_id", "part", "sample_id", "parent_id", "regime", "protocol", "rep", "mask_sha256", "method", "training_protocol", "training_seed", "noise_std", "relative_l2", "squared_error", "squared_error_eval", "target_squared_norm", "evaluated_dimension", "status"]


def dataset_id(pde: str, ell: str) -> str:
    return "v2_%s_%s_ref128" % (pde, ell)


def load_split(pde: str, ell: str) -> dict:
    """Fields, identities and regimes of one V2 static slice by split, ordered by sample id, through the stored metadata. float64 (N, d). Regimes are grouping labels of the analysis, never an input of a predictor."""
    import h5py
    d = data_root() / dataset_id(pde, ell)
    rows = {"train": [], "validation": [], "test": []}
    for p in sorted(d.rglob("*.h5")):
        with h5py.File(p, "r") as f:
            md = [json.loads(x.decode() if isinstance(x, bytes) else x) for x in f["metadata"][()]]
            t = f["trajectory"]
            for k, m in enumerate(md):
                s = m.get("split")
                if s in rows:
                    rows[s].append((str(m["sample_id"]), str(m["parent_id"]), str(m["regime"]), np.asarray(t[k][-1], dtype=np.float64).ravel()))
    out = {}
    for s, r in rows.items():
        r.sort(key=lambda x: x[0])
        out[s] = {"ids": [x[0] for x in r], "parents": [x[1] for x in r], "regimes": [x[2] for x in r], "X": np.stack([x[3] for x in r])}
    if (len(out["train"]["ids"]), len(out["validation"]["ids"]), len(out["test"]["ids"])) != (9000, 900, 1800):
        raise RuntimeError("slice %s %s: unexpected counts" % (pde, ell))
    return out


def basis_path(out: Path, pde: str, ell: str) -> Path:
    return out / "basis" / ("%s_%s.npz" % (pde, ell))


def step_fit(a) -> dict:
    """The training covariance of each slice, from the training split only, cached for the worker steps. Same fit as the October reference (CovarianceReconstructor, 2048 modes)."""
    from pdeobs.revision.covariance import CovarianceReconstructor
    out = Path(a.out)
    rep = {}
    for pde, ell, label in SLICES:
        p = basis_path(out, pde, ell)
        if p.exists():
            rep[label] = "exists"
            continue
        t0 = time.time()
        X = load_split(pde, ell)["train"]["X"]
        rec = CovarianceReconstructor(rank=RANK).fit(X)
        cellvar = ((X - rec.mu) ** 2).sum(0) / (len(X) - 1)
        mean = float(X.mean())
        s_train = float(max((X * X).mean() - mean * mean, 0.0) ** 0.5)
        ncr = noise_config_root()
        cfg = read_json(ncr / "v2_noise_scale" / ("%s.json" % dataset_id(pde, ell))) if ncr else {}
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.stem + ".tmp.npz")
        np.savez(tmp, U=rec.U, lam=rec.lam, mu=rec.mu, cellvar=cellvar, s_train=s_train)
        tmp.replace(p)
        rep[label] = {"seconds": round(time.time() - t0, 1), "s_train": s_train, "s_train_config": cfg.get("s_train"), "rank": int(rec.U.shape[1]), "retained_variance_fraction": float(rec.lam.sum() / cellvar.sum())}
    write_json(out / "fit.json", rep)
    return rep


def classical_selection(repo: Path, ds: str) -> dict:
    """The validation-selected settings and stored means of the October classical table."""
    rows = []
    task = "V4cls__%s__%s" % tuple(ds.split("_")[1:3])  # the 128 x 128 task; the resolution studies of the same slice are the tasks ending in __g64 and __g256
    for part in ("A", "B"):
        with open(repo / ("results/revision_october/classical_long.part-%s.csv" % part), encoding="utf-8") as f:
            rows += [r for r in csv.DictReader(f) if r["dataset_id"] == ds and r["task"] == task]
    sel, stored = {}, {}
    for r in rows:
        stored[(r["view"], r["method"])] = float(r["mean"])
        if r.get("selection"):
            q = json.loads(r["selection"])
            if "cov" in q:
                sel[r["view"]] = q
    return {"selection": sel, "stored": stored}


def finite_json(x):
    """Plain JSON values: numpy scalars become numbers, non-finite numbers become null (a missing value is reported, never written as NaN)."""
    if isinstance(x, dict):
        return {str(k): finite_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite_json(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


_G: dict = {}


def score(pred: np.ndarray, x: np.ndarray, region: np.ndarray) -> tuple:
    if not np.isfinite(pred).all():
        return ("", "", "", "numerical_failure")
    e = pred - x
    sse = float((e * e).sum())
    return (sse ** 0.5 / max(float(np.linalg.norm(x)), EPS), sse, float((e[region] ** 2).sum()), "ok")


def table_a_row(g: dict, part: str, sid: str, parent: str, regime: str, protocol: str, rep: int, digest: str, shared: int, geo: dict, L: F.Layout) -> list:
    prior = L.prior_risk()
    post, post0 = L.posterior_risk(g["sigma"]), L.posterior_risk_noiseless()
    return [g["ds"], part, sid, parent, regime, GRID, protocol, rep, digest, shared, geo["K"], geo["eval_cells"], geo["q2"], geo["fill_distance_max"], geo["nearest_distance_p50"], geo["nearest_distance_p90"], geo["q2_with_boundary"], geo["fill_distance_max_with_boundary"], "%s:train:rank%d" % (g["ds"], RANK), L.r, g["retained"], g["sigma"], prior, g["tail"], post, 1.0 - post / prior, post0, 1.0 - post0 / prior, L.numerical_rank()]


def classical_rows(g: dict, part: str, sid: str, parent: str, regime: str, protocol: str, rep: int, digest: str, L: F.Layout, mask: np.ndarray, x: np.ndarray, eps: np.ndarray, reg_cov: float, gappy: dict | None) -> list:
    from pdeobs.revision.classical import gappy_coeffs, interp
    from pdeobs.revision.fill import nearest_fill
    m = mask.ravel()
    z = x[m]
    region, mu, U, sigma = g["region"], g["mu"], g["U"], g["sigma"]
    t2 = float((x * x).sum())
    preds = [("cov_oct", L.predict(mu, U, z, reg_cov * L.trace_sc() / max(L.K, 1)), 0.0), ("cov_pinv", L.predict(mu, U, z, None), 0.0), ("cov_fixed_noise", L.predict(mu, U, z + sigma * eps[m], sigma * sigma), sigma), ("interp", interp(z, m, (GRID, GRID))[0], 0.0), ("nearest", np.asarray(nearest_fill(x.reshape(GRID, GRID), mask, False), dtype=np.float64).ravel(), 0.0)]
    if gappy is not None:
        r = int(gappy["rank"])
        preds.append(("gappy", mu + U[:, :r] @ gappy_coeffs(U[:, :r], mu, z, m, float(gappy["reg"])), 0.0))
    rows = []
    for name, p, noise in preds:
        rel, sse, sse_e, status = score(p, x, region)
        rows.append([g["ds"], part, sid, parent, regime, protocol, rep, digest, name, "", "", noise, rel, sse, sse_e, t2, int(m.size), status])
    return rows


def _slice_work(job) -> tuple:
    from pdeobs.revision.v2masks import mask_digest, protocol_mask
    part, n = job
    g = _G
    P = g["parts"][part]
    sid, parent, regime, x = P["ids"][n], P["parents"][n], P["regimes"][n], P["X"][n]
    eps = F.noise_field(g["ds"], parent, 0, x.size)
    ra, rb = [], []
    for layout in LAYOUTS:
        if layout in g["fixed"]:
            mask, digest, geo, L = g["fixed"][layout]
            shared = 1
        else:
            mask = protocol_mask(layout, g["pde"], parent, rep=0, n=GRID)
            digest = mask_digest(mask)
            geo = F.geometry(mask, False, g["region2d"], boundary=True)
            L = F.Layout(g["U"], g["lam"], np.flatnonzero(mask.ravel()), g=g["g"])
            shared = 0
        ra.append(table_a_row(g, part, sid, parent, regime, layout, 0, digest, shared, geo, L))
        sel = g["sel"]["selection"].get(layout) or {}
        rb += classical_rows(g, part, sid, parent, regime, layout, 0, digest, L, mask, x, eps, float(sel["cov"]["reg"]), sel.get("gappy"))
    return ra, rb


def prepare_slice(pde: str, ell: str, a) -> dict:
    from pdeobs.revision.v2masks import eligible
    out = Path(a.out)
    b = np.load(basis_path(out, pde, ell))
    U, lam, mu, cellvar, s_train = b["U"], b["lam"], b["mu"], b["cellvar"], float(b["s_train"])
    region2d = eligible(pde, GRID)
    region = region2d.ravel()
    g_diag, energy = F.weight_diag(U, lam, region)
    if energy > 1e-12:  # the diagonal form of F^T W F needs modes that vanish on the known ring; otherwise score all cells and say so in the slice record
        g_diag = lam
        region = np.ones_like(region)
        region2d = np.ones_like(region2d)
    prior = float(g_diag.sum())
    total = float(cellvar[region].sum())
    return {"pde": pde, "ell": ell, "ds": dataset_id(pde, ell), "U": U, "lam": lam, "mu": mu, "g": g_diag, "region": region, "region2d": region2d, "sigma": NOISE_REL * s_train, "s_train": s_train, "tail": max(total - prior, 0.0), "retained": prior / total, "outside_energy": energy, "sel": classical_selection(Path(a.repo), dataset_id(pde, ell))}


def step_slice(a) -> dict:
    """Table A and the classical part of table B for validation, then test. The definitions are frozen in frozen_definition.json before the test part is read."""
    from pdeobs.revision.v2masks import mask_digest, protocol_mask
    out = Path(a.out)
    labels = {(p, e): lab for p, e, lab in SLICES}
    pde, ell = a.pde, a.ell
    t0 = time.time()
    data = load_split(pde, ell)
    del data["train"]
    g = prepare_slice(pde, ell, a)
    g["parts"] = data
    g["fixed"] = {}
    mask = protocol_mask("G256", pde, "", rep=0, n=GRID)
    g["fixed"]["G256"] = (mask, mask_digest(mask), F.geometry(mask, False, g["region2d"], boundary=True), F.Layout(g["U"], g["lam"], np.flatnonzero(mask.ravel()), g=g["g"]))
    _G.clear()
    _G.update(g)
    rep = {"slice": labels[(pde, ell)], "dataset_id": g["ds"], "sigma": g["sigma"], "s_train": g["s_train"], "tail_variance": g["tail"], "retained_variance_fraction": g["retained"], "outside_region_energy": g["outside_energy"], "parts": {}}
    rep["numeric_checks"] = numeric_checks(g["U"], g["lam"], pde, data["validation"]["parents"][:4], (float(g["lam"].sum()) / g["U"].shape[0]) ** 0.5)
    write_json(out / "frozen_definition.json", {"layouts": LAYOUTS, "nested": NESTED, "reps": REPS, "noise_rel": NOISE_REL, "rank": RANK, "pinv_tol": F.PINV_TOL, "primary_coverage": "q2", "region": "eligible cells, the same for every layout and K", "deployment_weights": {"U256": 1 / 3, "C256": 1 / 3, "L256": 1 / 3}, "information_sha256": sha256_file(Path(F.__file__)), "analysis_sha256": sha256_file(Path(__file__)), "utc": utc()})
    ctx = mp.get_context("fork")
    for part in a.parts:
        t1 = time.time()
        jobs = [(part, n) for n in range(len(data[part]["ids"]))]
        ra, rb = [], []
        with ctx.Pool(int(a.procs)) as pool:
            for x, y in pool.imap_unordered(_slice_work, jobs, chunksize=4):
                ra += x
                rb += y
        ra.sort(key=lambda r: (r[2], LAYOUTS.index(r[6])))
        rb.sort(key=lambda r: (r[2], LAYOUTS.index(r[5]), r[8]))
        write_csv_gz(out / ("tableA_%s_%s_%s.csv.gz" % (pde, ell, part)), HEADER_A, ra)
        write_csv_gz(out / ("tableB_%s_%s_%s.csv.gz" % (pde, ell, part)), HEADER_B, rb)
        mean = defaultdict(list)
        fails = defaultdict(int)
        for r in rb:
            if r[17] == "ok":
                mean[(r[5], r[8])].append(r[12])
            else:
                fails[(r[5], r[8])] += 1
        block = {"records": len(jobs), "seconds": round(time.time() - t1, 1), "failures": {"%s|%s" % k: v for k, v in fails.items()}}
        if part == "test":
            agree = {}
            for view in LAYOUTS:
                for stored_name, mine in (("cov_linear", "cov_oct"), ("gappy_pod_ridge", "gappy"), ("linear_interp_nearest_fallback", "interp")):
                    if (view, stored_name) in g["sel"]["stored"] and (view, mine) in mean:
                        m = float(np.mean(mean[(view, mine)]))
                        s = g["sel"]["stored"][(view, stored_name)]
                        agree["%s|%s" % (view, mine)] = {"replayed": m, "stored": s, "rel_diff": abs(m - s) / max(abs(s), EPS)}
            block["agreement_with_october_table"] = agree
            block["agreement_worst"] = max((v["rel_diff"] for v in agree.values()), default=None)
        rep["parts"][part] = block
    rep["seconds"] = round(time.time() - t0, 1)
    rep["env"] = env_receipt()
    write_json(out / ("slice_%s_%s.json" % (pde, ell)), rep)
    return {k: rep[k] for k in ("slice", "sigma", "retained_variance_fraction", "seconds")} | {"agreement_worst": rep["parts"].get("test", {}).get("agreement_worst")}


def _mono_work(job) -> tuple:
    from pdeobs.revision.v2masks import mask_digest, protocol_mask
    n, rep = job
    g = _G
    P = g["parts"]["test"]
    sid, parent, regime, x = P["ids"][n], P["parents"][n], P["regimes"][n], P["X"][n]
    eps = F.noise_field(g["ds"], parent, rep, x.size)
    ra, rb = [], []
    prev = None
    viol = {"pairs": 0, "nested_failures": 0, "posterior_risk_violations": 0, "noiseless_risk_violations": 0, "q2_violations": 0, "worst_noiseless_rel": 0.0, "worst_posterior_rel": 0.0}
    reg_cov = float(g["sel"]["selection"]["U256"]["cov"]["reg"])
    for K in NESTED:
        layout = "U%d" % K
        mask = protocol_mask(layout, g["pde"], parent, rep=rep, n=GRID)
        digest = mask_digest(mask)
        geo = F.geometry(mask, False, g["region2d"], boundary=True)
        L = F.Layout(g["U"], g["lam"], np.flatnonzero(mask.ravel()), g=g["g"])
        ra.append(table_a_row(g, "test", sid, parent, regime, layout, rep, digest, 0, geo, L))
        rb += classical_rows(g, "test", sid, parent, regime, layout, rep, digest, L, mask, x, eps, reg_cov, None)
        post, post0 = L.posterior_risk(g["sigma"]), L.posterior_risk_noiseless()
        if prev is not None:
            viol["pairs"] += 1
            if (prev["mask"] & ~mask).any():
                viol["nested_failures"] += 1
            rel = (post - prev["post"]) / max(prev["post"], EPS)
            rel0 = (post0 - prev["post0"]) / max(prev["post0"], EPS)
            viol["worst_posterior_rel"] = max(viol["worst_posterior_rel"], rel)
            viol["worst_noiseless_rel"] = max(viol["worst_noiseless_rel"], rel0)
            viol["posterior_risk_violations"] += int(rel > 1e-9)
            viol["noiseless_risk_violations"] += int(rel0 > 1e-6)
            viol["q2_violations"] += int(geo["q2"] > prev["q2"] * (1 + 1e-12))
        prev = {"mask": mask, "post": post, "post0": post0, "q2": geo["q2"]}
    return ra, rb, viol


def step_mono(a) -> dict:
    out = Path(a.out)
    pde, ell = a.pde, a.ell
    t0 = time.time()
    data = load_split(pde, ell)
    del data["train"], data["validation"]
    g = prepare_slice(pde, ell, a)
    g["parts"] = data
    P = data["test"]
    keep = F.select_parents(P["ids"], P["parents"], P["regimes"], g["ds"])
    _G.clear()
    _G.update(g)
    jobs = [(n, rep) for n in keep for rep in REPS]
    ra, rb = [], []
    tot = defaultdict(float)
    ctx = mp.get_context("fork")
    with ctx.Pool(int(a.procs)) as pool:
        for x, y, v in pool.imap_unordered(_mono_work, jobs, chunksize=2):
            ra += x
            rb += y
            for k, val in v.items():
                tot[k] = max(tot[k], val) if k.startswith("worst") else tot[k] + val
    ra.sort(key=lambda r: (r[2], r[7], r[10]))
    rb.sort(key=lambda r: (r[2], r[6], int(r[5][1:]), r[8]))
    write_csv_gz(out / ("mono_tableA_%s_%s.csv.gz" % (pde, ell)), HEADER_A, ra)
    write_csv_gz(out / ("mono_tableB_%s_%s.csv.gz" % (pde, ell)), HEADER_B, rb)
    rep = {"dataset_id": g["ds"], "parents": [P["parents"][n] for n in keep], "sample_ids": [P["ids"][n] for n in keep], "regime_counts": {r: sum(P["regimes"][n] == r for n in keep) for r in sorted(set(P["regimes"]))}, "reps": REPS, "K": NESTED, "sigma": g["sigma"], "checks": dict(tot), "seconds": round(time.time() - t0, 1), "env": env_receipt()}
    write_json(out / ("mono_%s_%s.json" % (pde, ell)), rep)
    return {"dataset_id": g["ds"], "checks": dict(tot), "seconds": rep["seconds"]}


def neural_task(a) -> dict:
    """Replay of one checkpoint on fixed masks: no training. Suite val7: the seven views on the 900 validation parents (slopes of the prediction models). Suite mono: U<K> x reps on the 300 INFO-MONO parents."""
    import torch
    from torch.utils.data import DataLoader
    from pdeobs.dataset import collate_benchmark
    from pdeobs.one_setting import subset_dataset
    from pdeobs.revision.data import input_setup, v2_config, v2_split
    from pdeobs.revision.models import build_model
    from pdeobs.revision.v2masks import eligible, mask_digest, protocol_mask
    from pdeobs.runner import _training_config
    from pdeobs.training import _forward, prepare_batch_with_context
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(int(a.threads))
    t0 = time.time()
    run, suite = a.run, a.suite
    repo = Path(a.repo)
    info = parse_run(run)
    recipe = recipe_of(run, repo / "configs/paper/october/recipes.yaml")
    if "__nearest" in run:
        recipe["fill_input"] = "nearest"
    cfg = v2_config(recipe, str(data_root()), str(repo))
    part = "validation" if suite == "val7" else "test"
    ds, receipt = v2_split(cfg, recipe, part)
    input_setup(recipe, ds)
    ids = [str(m["sample_id"]) for m in ds.metadata]
    parents = [str(m["parent_id"]) for m in ds.metadata]
    regimes = [str(m.get("regime")) for m in ds.metadata]
    if suite == "mono":
        keep = F.select_parents(ids, parents, regimes, info["dataset_id"])
        ds = subset_dataset(ds, keep)
    expected = [str(m["sample_id"]) for m in ds.metadata]
    parent = {str(m["sample_id"]): str(m["parent_id"]) for m in ds.metadata}
    regime = {str(m["sample_id"]): str(m.get("regime")) for m in ds.metadata}
    model = build_model(recipe, cfg)
    wp = models_root() / run / "weights.pt"
    payload = torch.load(wp, map_location="cpu", weights_only=True)
    state = dict(payload["model_state"] if "model_state" in payload else payload)
    state.pop("_metadata", None)
    model.load_state_dict(state)
    device = torch.device(a.device)
    model.to(device).eval()
    tconf = _training_config(cfg, Path(tempfile.gettempdir()) / "pdeobs-info", None)
    pde = recipe["pde"]
    region = eligible(pde, GRID).ravel()
    ds.base = CachedBase(ds.base)
    for i in ds.indices:
        ds.base[i]
    layouts = [(v, 0) for v in LAYOUTS] if suite == "val7" else [("U%d" % k, r) for r in REPS for k in NESTED]
    rows, blocks = [], {}
    for view, rep in layouts:
        table = {s: protocol_mask(view, pde, parent[s], rep=rep, n=GRID) for s in expected}

        def fn(md, spatial, epoch, table=table, view=view, rep=rep):
            return table[str(md["sample_id"])], {"mask_id": "info:%s:rep%d" % (view, rep), "mask_contract": "pdeobs.rev8k.v2.masks/1"}
        ds.layout_fn = fn
        got, preds, targets = [], [], []
        t1 = time.time()
        with torch.no_grad():
            for b in DataLoader(ds, batch_size=int(a.batch), shuffle=False, num_workers=int(a.workers), collate_fn=collate_benchmark):
                inputs, mask, target, geometry, metadata = prepare_batch_with_context(b, tconf, device)
                pred = _forward(model, inputs, mask, target, tconf, False, geometry, metadata)
                preds.append(pred.float().cpu().numpy())
                targets.append(target.float().cpu().numpy())
                got.extend(str(m.get("sample_id")) for m in metadata)
        pa = align_by_id(expected, got, np.concatenate(preds)).astype(np.float64)
        ta = align_by_id(expected, got, np.concatenate(targets)).astype(np.float64)
        e = (pa - ta).reshape(len(pa), -1)
        tn = (ta.reshape(len(ta), -1) ** 2).sum(1)
        ok = np.isfinite(e).all(1)
        vals = []
        for n, s in enumerate(expected):
            if ok[n]:
                sse = float((e[n] ** 2).sum())
                rel = sse ** 0.5 / max(tn[n] ** 0.5, EPS)
                vals.append(rel)
                rows.append([info["dataset_id"], part, s, parent[s], regime[s], view, rep, mask_digest(table[s]), run, info["protocol"], info["seed"], 0.0, rel, sse, float((e[n][region] ** 2).sum()) if e.shape[1] == region.size else "", float(tn[n]), int(e.shape[1]), "ok"])
            else:
                rows.append([info["dataset_id"], part, s, parent[s], regime[s], view, rep, mask_digest(table[s]), run, info["protocol"], info["seed"], 0.0, "", "", "", float(tn[n]), int(e.shape[1]), "numerical_failure"])
        blocks["%s|rep%d" % (view, rep)] = {"mean": float(np.mean(vals)) if vals else None, "n": len(vals), "failed": int((~ok).sum()), "seconds": round(time.time() - t1, 2)}
    out = Path(a.out) / "neural"
    write_csv_gz(out / ("%s__%s.csv.gz" % (suite, run)), HEADER_B, rows)
    rec = {"run": run, "suite": suite, "part": part, "receipt": receipt, "recipe": recipe, "weights_sha256": sha256_file(wp), "blocks": blocks, "rows": len(rows), "seconds": round(time.time() - t0, 1), "device": str(device), "env": env_receipt()}
    write_json(out / ("%s__%s.json" % (suite, run)), rec)
    return {"run": run, "suite": suite, "seconds": rec["seconds"], "U256": blocks.get("U256|rep0", {}).get("mean")}


def step_neural(a) -> dict:
    if a.device == "cpu":  # October checkpoints expect the large-batch cuFFT result (pdeobs.revision.fftcompat)
        from pdeobs.revision.fftcompat import cufft_c2r_on_cpu
        with cufft_c2r_on_cpu():
            return neural_task(a)
    return neural_task(a)


def deploy_risk(per_view: dict, weights: dict) -> dict:
    """R(v) per record = sum over destinations w of pi_w E(v, w). per_view: {w: {sample: error}}; only records present in every destination. Refuses weights that do not sum to one."""
    if abs(sum(weights.values()) - 1.0) > 1e-12:
        raise ValueError("weights must sum to one")
    ids = set.intersection(*[set(per_view[w]) for w in weights])
    return {s: float(sum(weights[w] * per_view[w][s] for w in weights)) for s in ids}


def break_even_weight(e_v: dict, e_m: dict, w: str):
    """Arithmetic on stored mean errors, labelled post hoc: the deployment weight on destination w, the rest split equally over the other destinations, above which model v has a lower risk than model m. None: v is not lower even at weight one. 0.0: v is lower at every weight."""
    rest = [x for x in e_v if x != w]
    a = e_v[w] - e_m[w]
    b = sum(e_v[x] - e_m[x] for x in rest) / len(rest)
    if a >= 0:
        return None
    return 0.0 if b <= 0 else b / (b - a)


def step_train(a) -> dict:
    """INFO-TRAIN: reanalysis of the stored per-record errors; nothing is trained or replayed. Same architecture, slice, budget, seed; destinations fixed; mean coverage of each training layout from table A."""
    from pdeobs.revision.stats import ParentResamples, paired_difference
    out = Path(a.out)
    prefixes = tuple("%s__%s__%s__" % (cohort, pde, ell) for pde, ell, _ in SLICES for cohort in ("V4C", "P4"))
    oct_runs = read_oct(prefixes)
    rows, rep = [], {}
    for pde, ell, label in SLICES:
        A = out / ("tableA_%s_%s_test.csv.gz" % (pde, ell))
        cover = defaultdict(list)
        regimes = {}
        if A.exists():
            with gzip.open(A, "rt", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    cover[r["protocol"]].append(float(r["q2"]))
                    regimes[r["sample_id"]] = r["regime"]
        q2 = {k: float(np.mean(v)) for k, v in cover.items()}
        for cohort, method in (("V4C", "fno"), ("P4", "fno"), ("P4", "voronoi_cnn"), ("V4C", "cno_classic"), ("V4C", "senseiver_v2")):
            per = {}
            for proto in PROTOCOLS:
                for s in TRAIN_SEEDS:
                    run = "%s__%s__%s__%s__%s__s%d" % (cohort, pde, ell, method, proto, s)
                    t = oct_runs.get(run)
                    if t and all(("%s__rep0" % w) in t for w in DESTINATIONS):
                        per[(proto, s)] = {w: t["%s__rep0" % w] for w in DESTINATIONS}
            protos = [p for p in PROTOCOLS if all((p, s) in per for s in TRAIN_SEEDS)]
            if len(protos) < 2:
                continue
            key = "%s|%s|%s" % (label, cohort, method)
            pi = {w: 1.0 / len(DESTINATIONS) for w in DESTINATIONS}
            block = {"protocols": protos, "complete_matrix": len(protos) == len(PROTOCOLS), "mean_q2_of_training_layout": {p: q2.get(p) for p in protos if p in q2}, "by_protocol": {}, "paired": {}}
            mean_rec = {}
            for p in protos:
                vals = []
                seed_rec = []
                for s in TRAIN_SEEDS:
                    r = deploy_risk(per[(p, s)], pi)
                    seed_rec.append(r)
                    v = float(np.mean(list(r.values())))
                    vals.append(v)
                    rows.append([label, cohort, method, p, s] + [float(np.mean(list(per[(p, s)][w].values()))) for w in DESTINATIONS] + [v])
                ids = sorted(set.intersection(*[set(r) for r in seed_rec]))
                mean_rec[p] = {i: float(np.mean([r[i] for r in seed_rec])) for i in ids}
                block["by_protocol"][p] = {"R_deploy_per_seed": vals, "R_deploy_mean": float(np.mean(vals)), "R_deploy_sd": float(np.std(vals, ddof=1)), "per_destination_mean": {w: float(np.mean([np.mean(list(per[(p, s)][w].values())) for s in TRAIN_SEEDS])) for w in DESTINATIONS}}
            ids = sorted(set.intersection(*[set(mean_rec[p]) for p in protos]))
            res = ParentResamples(ids, regimes, boot=2000, seed=0)
            for i, p1 in enumerate(protos):
                for p2 in protos[i + 1:]:
                    block["paired"]["%s minus %s" % (p1, p2)] = paired_difference(res, res.vector(mean_rec[p1]), res.vector(mean_rec[p2]))
            order = sorted(protos, key=lambda p: block["by_protocol"][p]["R_deploy_mean"])
            block["ranking"] = order
            sens = {}
            for w in DESTINATIONS:
                wt = {x: (0.5 if x == w else 0.25) for x in DESTINATIONS}
                sens["heavier_%s" % w] = sorted(protos, key=lambda p: float(np.mean([np.mean(list(deploy_risk(per[(p, s)], wt).values())) for s in TRAIN_SEEDS])))[0]
            block["best_under_skewed_weights"] = sens
            rep[key] = block
    write_csv_gz(out / "train_deploy.csv.gz", ["slice", "cohort", "method", "training_protocol", "seed", "E_U256", "E_C256", "E_L256", "R_deploy"], rows)
    write_json(out / "train_deploy.json", finite_json(rep))
    return {k: {"ranking": v["ranking"], "R": {p: round(v["by_protocol"][p]["R_deploy_mean"], 5) for p in v["protocols"]}} for k, v in rep.items()}


# ---------- analysis


def read_table(path: Path) -> list:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Panel:
    """Arrays over (parent, layout) of one slice and part, by sample identity."""

    def __init__(self, rowsA: list, layouts: tuple):
        self.layouts = layouts
        self.ids = sorted({r["sample_id"] for r in rowsA})
        self.pos = {s: n for n, s in enumerate(self.ids)}
        self.lpos = {v: j for j, v in enumerate(layouts)}
        self.regime = {r["sample_id"]: r["regime"] for r in rowsA}
        shape = (len(self.ids), len(layouts))
        self.f = {k: np.full(shape, np.nan) for k in ("K", "q2", "q2b", "h", "hb", "p50", "p90", "post", "post0", "prior", "tail")}
        self.identity = {}
        for r in rowsA:
            if r["protocol"] not in self.lpos:
                continue
            n, j = self.pos[r["sample_id"]], self.lpos[r["protocol"]]
            self.identity[(r["sample_id"], r["protocol"])] = (r["parent_id"], r["mask_sha256"])
            for key, col in (("K", "K"), ("q2", "q2"), ("q2b", "q2_with_boundary"), ("h", "fill_distance_max"), ("hb", "fill_distance_max_with_boundary"), ("p50", "nearest_distance_p50"), ("p90", "nearest_distance_p90"), ("post", "posterior_risk"), ("post0", "posterior_risk_noiseless"), ("prior", "prior_risk"), ("tail", "tail_variance")):
                self.f[key][n, j] = float(r[col])
        self.y = {}
        self.y_eval = {}
        self.norm2 = {}
        self.failed = defaultdict(int)

    def add(self, name: str, sample: str, layout: str, sse: float) -> None:
        if name not in self.y:
            self.y[name] = np.full((len(self.ids), len(self.layouts)), np.nan)
        if sample in self.pos and layout in self.lpos:
            self.y[name][self.pos[sample], self.lpos[layout]] = sse


def build_panel(out: Path, pde: str, ell: str, part: str) -> Panel:
    P = Panel(read_table(out / ("tableA_%s_%s_%s.csv.gz" % (pde, ell, part))), LAYOUTS)
    P.classical_eval = {}
    for r in read_table(out / ("tableB_%s_%s_%s.csv.gz" % (pde, ell, part))):
        P.norm2[r["sample_id"]] = float(r["target_squared_norm"])
        if r["status"] != "ok":
            P.failed[r["method"]] += 1
            continue
        P.add(r["method"], r["sample_id"], r["protocol"], float(r["squared_error"]))
        if r["protocol"] in P.lpos:
            P.classical_eval.setdefault(r["method"], np.full((len(P.ids), len(LAYOUTS)), np.nan))[P.pos[r["sample_id"]], P.lpos[r["protocol"]]] = float(r["squared_error_eval"])
    return P


def add_neural_test(P: Panel, oct_runs: dict, pde: str, ell: str) -> list:
    names = []
    for cohort, method in VAL_FAMILIES:
        for proto in PROTOCOLS:
            per_seed = []
            for s in TRAIN_SEEDS:
                t = oct_runs.get("%s__%s__%s__%s__%s__s%d" % (cohort, pde, ell, method, proto, s))
                if not t:
                    continue
                arr = np.full((len(P.ids), len(LAYOUTS)), np.nan)
                for view in LAYOUTS:
                    for sid, e in t.get("%s__rep0" % view, {}).items():
                        if sid in P.pos:
                            arr[P.pos[sid], P.lpos[view]] = e * e * max(P.norm2[sid], EPS ** 2)
                per_seed.append(arr)
            if per_seed:
                name = "%s_%s_%s" % (cohort, method, proto)
                P.y[name] = np.nanmean(per_seed, axis=0)
                names.append(name)
    return names


def write_neural_table(P: Panel, oct_runs: dict, out: Path, pde: str, ell: str) -> int:
    """Table B for the stored neural test errors, joined by identity to the masks of table A. The full-field squared error is recovered as e^2 max(||u||, floor)^2; a spatially weighted or hidden-region error cannot be recovered from these files and stays empty."""
    rows = []
    ds = dataset_id(pde, ell)
    for cohort, method in VAL_FAMILIES:
        for proto in PROTOCOLS:
            for s in TRAIN_SEEDS:
                run = "%s__%s__%s__%s__%s__s%d" % (cohort, pde, ell, method, proto, s)
                t = oct_runs.get(run)
                if not t:
                    continue
                for view in LAYOUTS:
                    for sid, e in t.get("%s__rep0" % view, {}).items():
                        if sid not in P.pos:
                            continue
                        parent, digest = P.identity[(sid, view)]
                        n2 = P.norm2[sid]
                        rows.append([ds, "test", sid, parent, P.regime[sid], view, 0, digest, run, proto, s, 0.0, e, e * e * max(n2, EPS ** 2), "", n2, GRID * GRID, "ok"])
    return write_csv_gz(out / ("tableB_neural_%s_%s_test.csv.gz" % (pde, ell)), HEADER_B, rows)


def add_neural_val(P: Panel, out: Path, pde: str, ell: str) -> list:
    names = []
    for cohort, method in VAL_FAMILIES:
        for proto in PROTOCOLS:
            per_seed = []
            for s in TRAIN_SEEDS:
                p = out / "neural" / ("val7__%s__%s__%s__%s__%s__s%d.csv.gz" % (cohort, pde, ell, method, proto, s))
                if not p.exists():
                    continue
                arr = np.full((len(P.ids), len(LAYOUTS)), np.nan)
                for r in read_table(p):
                    if r["status"] == "ok":
                        arr[P.pos[r["sample_id"]], P.lpos[r["protocol"]]] = float(r["squared_error"])
                per_seed.append(arr)
            if len(per_seed) == len(TRAIN_SEEDS):
                name = "%s_%s_%s" % (cohort, method, proto)
                P.y[name] = np.mean(per_seed, axis=0)
                names.append(name)
    return names


def design(P: Panel, target: str) -> dict:
    """Feature columns over (parent, layout). Clean inputs pair with the noiseless risk, noisy inputs with the risk at their noise."""
    risk = (P.f["post"] if target == "cov_fixed_noise" else P.f["post0"]) + P.f["tail"]
    logk, logq, logr = np.log(P.f["K"]), np.log(P.f["q2"]), np.log(np.maximum(risk, 1e-300))
    return {"M0": [logk], "M1": [logk, logq], "M2": [logr], "M12": [logk, logq, logr], "M1_boundary": [logk, np.log(P.f["q2b"])], "M1_fill": [logk, np.log(P.f["h"])], "M1_p50": [logk, np.log(P.f["p50"])], "M1_p90": [logk, np.log(P.f["p90"])]}


def stack(cols: list, y: np.ndarray, sel_layouts=None) -> tuple:
    n, L = y.shape
    groups = np.repeat(np.arange(n), L)
    X = np.stack([c.ravel() for c in cols], 1)
    yy = np.log(np.maximum(y, 1e-300)).ravel()
    ok = np.isfinite(yy) & np.isfinite(X).all(1)
    if sel_layouts is not None:
        ok &= np.tile(np.isin(np.arange(L), sel_layouts), n)
    return X[ok], yy[ok], groups[ok]


def predict_block(Pv: Panel, Pt: Panel, name: str, res) -> dict:
    """Slopes from validation parents, score on test parents, parent bootstrap of the differences between models."""
    out = {}
    dv, dt = design(Pv, name), design(Pt, name)
    parts = {}
    for m in ("M0", "M1", "M2", "M12", "M1_boundary", "M1_fill", "M1_p50", "M1_p90"):
        Xv, yv, gv = stack(dv[m], Pv.y[name])
        beta = F.fit_within_parent(Xv, yv, gv)
        Xt, yt, gt = stack(dt[m], Pt.y[name])
        r2, sr, st = F.within_parent_r2(Xt, yt, gt, beta)
        out[m] = {"slopes": beta.tolist(), "test_r2": r2}
        full_sr, full_st = np.full(len(Pt.ids), np.nan), np.full(len(Pt.ids), np.nan)
        full_sr[: len(sr)], full_st[: len(st)] = sr, st
        parts[m] = (full_sr, full_st)
        bs = 1.0 - res.boot_mean(full_sr) / res.boot_mean(full_st)
        out[m]["ci95"] = [float(x) for x in np.nanquantile(bs, [0.025, 0.975])]
    for a, b in (("M1", "M0"), ("M2", "M1"), ("M12", "M2"), ("M12", "M1")):
        d = (1.0 - res.boot_mean(parts[a][0]) / res.boot_mean(parts[a][1])) - (1.0 - res.boot_mean(parts[b][0]) / res.boot_mean(parts[b][1]))
        out["%s_minus_%s" % (a, b)] = {"diff": out[a]["test_r2"] - out[b]["test_r2"], "ci95": [float(x) for x in np.nanquantile(d, [0.025, 0.975])]}
    # fixed-K variant: layouts of one K only, so the K term cannot carry the score
    fixed = {}
    for label, idx in (("K256", [0, 1, 2, 3]), ("K1024", [4, 5, 6])):
        for feat, col in (("q2", dv["M1"][1]), ("risk", dv["M2"][0])):
            Xv, yv, gv = stack([col], Pv.y[name], idx)
            beta = F.fit_within_parent(Xv, yv, gv)
            coln = dt["M1"][1] if feat == "q2" else dt["M2"][0]
            Xt, yt, gt = stack([coln], Pt.y[name], idx)
            r2, _, _ = F.within_parent_r2(Xt, yt, gt, beta)
            fixed["%s|%s" % (label, feat)] = {"slope": float(beta[0]), "test_r2": r2}
    out["fixed_K_post_hoc"] = fixed
    fam = {"U": [0, 4], "C": [1, 5], "L": [2, 6], "G": [3]}
    for f, idx in fam.items():
        rest = [j for j in range(len(LAYOUTS)) if j not in idx]
        block = {}
        for m in ("M1", "M2"):
            Xv, yv, gv = stack(dv[m], Pv.y[name], rest)
            beta = F.fit_within_parent(Xv, yv, gv)
            yt = np.log(np.maximum(Pt.y[name], 1e-300))
            cols = np.stack(dt[m], 2)
            base_y = np.nanmean(yt[:, rest], axis=1, keepdims=True)
            base_x = np.nanmean(cols[:, rest], axis=1, keepdims=True)
            d = (yt - base_y)[:, idx].ravel()
            dh = ((cols - base_x)[:, idx] @ beta).ravel()
            ok = np.isfinite(d) & np.isfinite(dh)
            block[m] = {"r2": 1.0 - float(((d[ok] - dh[ok]) ** 2).sum()) / max(float((d[ok] ** 2).sum()), 1e-300), "mean_error_log": float((d[ok] - dh[ok]).mean())}
        out["leave_%s" % f] = block
    return out


def concordance_block(P: Panel, name: str, res) -> dict:
    out = {}
    y = P.y[name]
    risk = (P.f["post"] if name == "cov_fixed_noise" else P.f["post0"]) + P.f["tail"]
    for label, idx in (("K256", [0, 1, 2, 3]), ("K1024", [4, 5, 6])):
        for mname, meas in (("q2", P.f["q2"]), ("h", P.f["h"]), ("p50", P.f["p50"]), ("p90", P.f["p90"]), ("risk", risk)):
            c = F.concordance(meas[:, idx], y[:, idx])
            lo, hi = np.nanquantile(res.boot_mean(c), [0.025, 0.975])
            out["%s|%s" % (label, mname)] = {"mean": float(np.nanmean(c)), "ci95": [float(lo), float(hi)]}
    return out


def layout_means(P: Panel, name: str) -> dict:
    from scipy.stats import spearmanr
    y = P.y[name]
    rel = np.sqrt(y / np.array([[max(P.norm2.get(s, 0.0), EPS ** 2)] for s in P.ids]))
    risk = (P.f["post"] if name == "cov_fixed_noise" else P.f["post0"]) + P.f["tail"]
    mean = np.nanmean(rel, axis=0)
    q = np.nanmean(P.f["q2"], axis=0)
    r = np.nanmean(risk, axis=0)
    return {"mean_relative_l2": dict(zip(LAYOUTS, mean.tolist())), "spearman_q2": float(spearmanr(q, mean)[0]), "spearman_risk": float(spearmanr(r, mean)[0])}


def within_layout(P: Panel, name: str) -> dict:
    """Across parents of one layout and regime: do parents with worse coverage or more risk have larger relative error."""
    from scipy.stats import spearmanr
    y = P.y[name]
    norm = np.array([max(P.norm2.get(s, 0.0), EPS ** 2) for s in P.ids])
    reg = np.array([P.regime[s] for s in P.ids])
    risk = P.f["post0"] + P.f["tail"]
    out = {}
    for j, v in enumerate(LAYOUTS):
        if v == "G256":
            continue
        a, b = [], []
        for r in sorted(set(reg)):
            sel = reg == r
            e = y[sel, j] / norm[sel]
            ok = np.isfinite(e)
            if ok.sum() > 10:
                a.append(spearmanr(P.f["q2"][sel, j][ok], e[ok])[0])
                b.append(spearmanr(risk[sel, j][ok], e[ok])[0])
        out[v] = {"spearman_q2": float(np.nanmean(a)) if a else None, "spearman_risk": float(np.nanmean(b)) if b else None}
    return out


def calibration(P: Panel) -> dict:
    """Predicted against achieved squared error on held-out PDE records, per layout. Evidence on the data, unlike a check against draws from the prior itself."""
    out = {}
    for j, v in enumerate(LAYOUTS):
        tail = float(np.nanmean(P.f["tail"][:, j]))
        rec = {"K": float(np.nanmean(P.f["K"][:, j])), "q2": float(np.nanmean(P.f["q2"][:, j])), "fill_distance_max": float(np.nanmean(P.f["h"][:, j])), "prior_risk": float(np.nanmean(P.f["prior"][:, j])), "tail": tail, "posterior_risk_noise": float(np.nanmean(P.f["post"][:, j])), "posterior_risk_noiseless": float(np.nanmean(P.f["post0"][:, j])), "information_fraction_noise": float(1 - np.nanmean(P.f["post"][:, j]) / np.nanmean(P.f["prior"][:, j])), "information_fraction_noiseless": float(1 - np.nanmean(P.f["post0"][:, j]) / np.nanmean(P.f["prior"][:, j]))}
        rec.update({name: float(np.nanmean(P.f[key][:, j])) for name, key in (("nearest_distance_p50", "p50"), ("nearest_distance_p90", "p90"), ("q2_with_boundary", "q2b"), ("fill_distance_max_with_boundary", "hb"))})
        for name, risk in (("cov_fixed_noise", rec["posterior_risk_noise"]), ("cov_pinv", rec["posterior_risk_noiseless"]), ("cov_oct", rec["posterior_risk_noiseless"])):
            if name in P.classical_eval:
                e = float(np.nanmean(P.classical_eval[name][:, j]))
                rec["sse_%s" % name] = e
                rec["sse_over_risk_%s" % name] = e / max(risk + tail, 1e-300)
        out[v] = rec
    return out


def mono_analysis(out: Path, pde: str, ell: str, res_seed: int = 0) -> dict:
    from pdeobs.revision.stats import ParentResamples
    rowsA = read_table(out / ("mono_tableA_%s_%s.csv.gz" % (pde, ell)))
    ids = sorted({r["sample_id"] for r in rowsA})
    pos = {s: n for n, s in enumerate(ids)}
    regimes = {r["sample_id"]: r["regime"] for r in rowsA}
    res = ParentResamples(ids, regimes, boot=2000, seed=res_seed)
    shape = (len(ids), len(REPS), len(NESTED))
    kpos = {"U%d" % k: j for j, k in enumerate(NESTED)}
    fields = {k: np.full(shape, np.nan) for k in ("q2", "h", "I_noise", "I_noiseless", "post", "post0")}
    for r in rowsA:
        key = (pos[r["sample_id"]], int(r["rep"]), kpos[r["protocol"]])
        fields["q2"][key], fields["h"][key] = float(r["q2"]), float(r["fill_distance_max"])
        fields["I_noise"][key], fields["I_noiseless"][key] = float(r["information_fraction"]), float(r["information_fraction_noiseless"])
        fields["post"][key], fields["post0"][key] = float(r["posterior_risk"]), float(r["posterior_risk_noiseless"])
    errs = {}
    rels = {}
    fails = defaultdict(int)

    def add(name, rows):
        sse, rel = np.full(shape, np.nan), np.full(shape, np.nan)
        for r in rows:
            if r["status"] != "ok":
                fails[name] += 1
                continue
            key = (pos[r["sample_id"]], int(r["rep"]), kpos[r["protocol"]])
            sse[key], rel[key] = float(r["squared_error"]), float(r["relative_l2"])
        return sse, rel
    bymethod = defaultdict(list)
    for r in read_table(out / ("mono_tableB_%s_%s.csv.gz" % (pde, ell))):
        bymethod[r["method"]].append(r)
    for name, rows in bymethod.items():
        errs[name], rels[name] = add(name, rows)
    for base in MONO_MODELS[(pde, ell)]:
        ps, pr = [], []
        for s in TRAIN_SEEDS:
            p = out / "neural" / ("mono__%s__s%d.csv.gz" % (base, s))
            if p.exists():
                a, b = add(base, read_table(p))
                ps.append(a)
                pr.append(b)
        if len(ps) == len(TRAIN_SEEDS):
            errs[base], rels[base] = np.nanmean(ps, axis=0), np.nanmean(pr, axis=0)
    rep = {"curve": {"K": list(NESTED)}, "models": {}, "failures": dict(fails)}
    for k in ("q2", "h", "I_noise", "I_noiseless"):
        rep["curve"][k] = np.nanmean(fields[k], axis=(0, 1)).tolist()
    for name in errs:
        m = {"mean_relative_l2": np.nanmean(rels[name], axis=(0, 1)).tolist(), "steps": {}}
        logsse = np.log(np.maximum(errs[name], 1e-300))
        for j in range(len(NESTED) - 1):
            d = np.nanmean(logsse[:, :, j + 1] - logsse[:, :, j], axis=1)  # per parent, over reps
            dall = logsse[:, :, j + 1] - logsse[:, :, j]
            lo, hi = np.nanquantile(res.boot_mean(d), [0.025, 0.975])
            m["steps"]["%d->%d" % (NESTED[j], NESTED[j + 1])] = {"mean_log_sse_change": float(np.nanmean(d)), "ci95": [float(lo), float(hi)], "share_of_chains_improved": float(np.nanmean(dall < 0)), "information_rose_share": float(np.nanmean(fields["I_noise"][:, :, j + 1] >= fields["I_noise"][:, :, j]))}
        m["best_K"] = NESTED[int(np.nanargmin(m["mean_relative_l2"]))]
        m["steps_with_resolved_worsening"] = [k for k, v in m["steps"].items() if v["ci95"][0] > 0]
        rep["models"][name] = m
    rep["checks"] = read_json(out / ("mono_%s_%s.json" % (pde, ell)))["checks"]
    return rep


def neural_agreement(out: Path, oct_runs: dict) -> dict:
    """Replayed U256 and U1024 rep 0 on the INFO-MONO parents against the stored per-record errors of the same checkpoints."""
    worst = {}
    for p in glob.glob(str(out / "neural" / "mono__*.csv.gz")):
        run = Path(p).name[len("mono__"):-len(".csv.gz")]
        t = oct_runs.get(run)
        if not t:
            continue
        diff = 0.0
        n = 0
        for r in read_table(p):
            if r["rep"] == "0" and r["protocol"] in ("U256", "U1024") and r["status"] == "ok":
                e = t.get("%s__rep0" % r["protocol"], {}).get(r["sample_id"])
                if e is not None:
                    diff = max(diff, abs(float(r["relative_l2"]) - e) / max(e, EPS))
                    n += 1
        worst[run] = {"max_rel_diff": diff, "compared": n}
    return worst


def step_analyze(a) -> dict:
    from pdeobs.revision.stats import ParentResamples
    out = Path(a.out)
    prefixes = tuple("%s__%s__%s__" % (c, p, e) for p, e, _ in SLICES for c in ("V4C", "P4")) + ("V4D__poisson__ell0025__", "P7__poisson__ell0025__", "P7__darcy__ell0025__", "E6__poisson__ell0025__")
    oct_runs = read_oct(prefixes)
    rep = {"slices": {}}
    rows = []
    for pde, ell, label in SLICES:
        if not (out / ("tableA_%s_%s_test.csv.gz" % (pde, ell))).exists():
            continue
        Pv, Pt = build_panel(out, pde, ell, "validation"), build_panel(out, pde, ell, "test")
        add_neural_test(Pt, oct_runs, pde, ell)
        write_neural_table(Pt, oct_runs, out, pde, ell)
        add_neural_val(Pv, out, pde, ell)
        res = ParentResamples(Pt.ids, Pt.regime, boot=2000, seed=0)
        block = {"calibration_test": calibration(Pt), "calibration_validation": calibration(Pv), "targets": {}, "classical_failures": dict(Pt.failed)}
        for name in sorted(Pt.y):
            b = {"concordance": concordance_block(Pt, name, res), "layout": layout_means(Pt, name), "within_layout": within_layout(Pt, name)}
            if name in Pv.y:
                b["prediction"] = predict_block(Pv, Pt, name, res)
                pr = b["prediction"]
                rows.append([label, name, pr["M0"]["test_r2"], pr["M1"]["test_r2"], pr["M2"]["test_r2"], pr["M12"]["test_r2"], pr["M1_minus_M0"]["diff"], *pr["M1_minus_M0"]["ci95"], pr["M2_minus_M1"]["diff"], *pr["M2_minus_M1"]["ci95"], b["concordance"]["K256|q2"]["mean"], b["concordance"]["K256|risk"]["mean"], b["concordance"]["K1024|q2"]["mean"], b["concordance"]["K1024|risk"]["mean"], b["layout"]["spearman_q2"], b["layout"]["spearman_risk"], pr["M12_minus_M1"]["diff"], *pr["M12_minus_M1"]["ci95"], pr["M1_boundary"]["test_r2"], pr["M1_fill"]["test_r2"], pr["M1_p50"]["test_r2"], pr["M1_p90"]["test_r2"]])
            block["targets"][name] = b
        rep["slices"][label] = block
    with open(out / "summary_fixed_k.csv", "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["slice", "target", "layouts", "measure", "slope", "test_r2"])
        for lab, block in rep["slices"].items():
            for name, b in block["targets"].items():
                for key, v in (b.get("prediction") or {}).get("fixed_K_post_hoc", {}).items():
                    k, m = key.split("|")
                    w.writerow([lab, name, k, m, v["slope"], v["test_r2"]])
    with open(out / "summary_geo_cov.csv", "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["slice", "target", "r2_M0", "r2_M1", "r2_M2", "r2_M12", "M1_minus_M0", "lo", "hi", "M2_minus_M1", "lo2", "hi2", "concord_K256_q2", "concord_K256_risk", "concord_K1024_q2", "concord_K1024_risk", "spearman_layout_q2", "spearman_layout_risk", "M12_minus_M1", "lo3", "hi3", "r2_M1_boundary", "r2_M1_fill", "r2_M1_p50", "r2_M1_p90"])
        w.writerows(rows)
    rep["mono"] = {}
    for pde, ell, label in MONO_SLICES:
        if (out / ("mono_%s_%s.json" % (pde, ell))).exists():
            rep["mono"][label] = mono_analysis(out, pde, ell)
    rep["neural_replay_agreement"] = neural_agreement(out, oct_runs)
    if (out / "train_deploy.json").exists():
        rep["train"] = read_json(out / "train_deploy.json")
    rep = finite_json(rep)
    write_json(out / "analysis.json", rep)
    fig = {}
    try:
        fig = figures(out, rep)
    except Exception as e:  # noqa: BLE001 - the numbers stay even if a plot fails
        fig = {"figure_error": repr(e)[:400]}
    write_tables(out, rep)
    return {"slices": list(rep["slices"]), "mono": list(rep["mono"]), "rows": len(rows), "figures": fig}


def figures(out: Path, rep: dict) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    set_style(plt)
    done = {}
    labels = [lab for _, _, lab in SLICES if lab in rep["slices"]]
    if labels:
        fig, axes = plt.subplots(1, len(labels), figsize=(9.2, 2.6), squeeze=False)
        for ax, lab in zip(axes[0], labels):
            block = rep["slices"][lab]
            q = [block["calibration_test"][v]["q2"] for v in LAYOUTS]
            for name, col, mk, text in (("cov_oct", BLUE, "o", "covariance"), ("interp", AQUA, "s", "interpolation"), ("V4C_fno_U256", ORANGE, "x", "U256-trained FNO")):
                if name in block["targets"]:
                    y = [block["targets"][name]["layout"]["mean_relative_l2"][v] for v in LAYOUTS]
                    ax.scatter(q, y, s=14, marker=mk, color=col, linewidths=0.9, label=text)
            for rank, (x, v) in enumerate(sorted(zip(q, LAYOUTS))):
                ax.annotate(v, (x, 1.0 - 0.06 * (rank % 3)), xycoords=("data", "axes fraction"), fontsize=5, ha="center", va="top")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(lab)
            ax.set_xlabel("coverage $Q_2$ (cells$^2$)")
        axes[0][0].set_ylabel("relative $L_2$ error")
        handles, names = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, names, frameon=False, fontsize=7, loc="lower center", ncol=3)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(out / "figure_info_geo.pdf")
        fig.savefig(out / "figure_info_geo.png", dpi=200)
        done["geo"] = embedded_fonts(out / "figure_info_geo.pdf")
        fig, axes = plt.subplots(1, len(labels), figsize=(9.2, 2.6), squeeze=False)
        for ax, lab in zip(axes[0], labels):
            block = rep["slices"][lab]["calibration_test"]
            t = np.array([block[v]["tail"] for v in LAYOUTS])
            x = np.array([block[v]["posterior_risk_noise"] for v in LAYOUTS]) + t
            y = np.array([block[v].get("sse_cov_fixed_noise", np.nan) for v in LAYOUTS])
            x0 = np.array([block[v]["posterior_risk_noiseless"] for v in LAYOUTS]) + t
            y0 = np.array([block[v].get("sse_cov_oct", np.nan) for v in LAYOUTS])
            lo, hi = float(np.nanmin([x, y, x0, y0])) * 0.7, float(np.nanmax([x, y, x0, y0])) * 1.4
            ax.plot([lo, hi], [lo, hi], color="#888888", lw=0.7)
            ax.scatter(x, y, s=14, color=BLUE, label="noise $0.01\\,s_{train}$, same noise in the input")
            ax.scatter(x0, y0, s=14, marker="x", color=ORANGE, linewidths=0.9, label="clean input, October rule")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_title(lab)
            ax.set_xlabel("posterior risk + tail")
        axes[0][0].set_ylabel("achieved squared error")
        handles, names = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, names, frameon=False, fontsize=7, loc="lower center", ncol=2)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(out / "figure_info_cov.pdf")
        fig.savefig(out / "figure_info_cov.png", dpi=200)
        done["cov"] = embedded_fonts(out / "figure_info_cov.pdf")
    if rep.get("mono"):
        labs = list(rep["mono"])
        fig, axes = plt.subplots(2, len(labs), figsize=(9.2, 4.4), sharex=True, squeeze=False)
        style = {"cov_oct": (BLUE, "o", False, "covariance, October rule"), "nearest": (AQUA, "s", True, "nearest fill"), "interp": (AQUA, "s", False, "interpolation")}
        for col, lab in enumerate(labs):
            m = rep["mono"][lab]
            K = m["curve"]["K"]
            ax = axes[0][col]
            ax.plot(K, 1 - np.array(m["curve"]["I_noise"]), marker="o", ms=3, lw=1, color=BLUE, label="noise $0.01\\,s_{train}$")
            ax.plot(K, 1 - np.array(m["curve"]["I_noiseless"]), marker="x", ms=3, lw=1, color=ORANGE, label="noiseless limit")
            ax.set_yscale("log")
            ax.set_title(lab)
            ax.set_ylabel("remaining risk fraction")
            ax.legend(frameon=False, fontsize=7)
            ax = axes[1][col]
            for name, v in m["models"].items():
                if name in style:
                    c, mk, hollow, text = style[name]
                elif "fno" in name:
                    c, mk, hollow, text = ORANGE, ("^" if "U256" in name else ("v" if "MXR3" in name and "nearest" not in name else ("D" if "nearest" in name else "s"))), "MXR3" in name, name.split("__", 1)[0] + " " + name.split("__", 3)[3].replace("__", " ").replace("_K256", "")
                elif "voronoi" in name:
                    c, mk, hollow, text = AQUA, ("^" if "U256" in name else ("v" if "MXR3" in name else "D")), True, name.split("__", 1)[0] + " Voronoi " + name.split("__", 4)[4].replace("_K256", "")
                else:
                    continue
                ax.plot(K, v["mean_relative_l2"], lw=0.8, color=c, marker=mk, ms=3.5, mfc="none" if hollow else c, label=text)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xticks(K)
            ax.set_xticklabels([str(k) for k in K])
            ax.set_xlabel("sensors $K$ (nested)")
            ax.set_ylabel("relative $L_2$ error")
            ax.legend(frameon=False, fontsize=5, ncol=2)
        fig.tight_layout()
        fig.savefig(out / "figure_info_mono.pdf")
        fig.savefig(out / "figure_info_mono.png", dpi=200)
        done["mono"] = embedded_fonts(out / "figure_info_mono.pdf")
    if rep.get("train"):
        groups = [k for k in rep["train"] if k.split("|")[1:] in (["V4C", "fno"], ["P4", "voronoi_cnn"])]
        methods = (("V4C", "fno", "FNO (V4-C)"), ("P4", "voronoi_cnn", "Voronoi-CNN (P4)"))
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.6))
        marks = {"U256": ("o", BLUE, False), "C256": ("s", ORANGE, False), "L256": ("^", AQUA, False), "MXR3_K256": ("D", "#222222", True)}
        for ax, (coh, meth, title) in zip(axes, methods):
            labs = [lab for _, _, lab in SLICES if "%s|%s|%s" % (lab, coh, meth) in rep["train"]]
            for x, lab in enumerate(labs):
                b = rep["train"]["%s|%s|%s" % (lab, coh, meth)]["by_protocol"]
                for j, (p, (mk, c, hollow)) in enumerate(marks.items()):
                    if p in b:
                        ax.errorbar([x + (j - 1.5) * 0.14], [b[p]["R_deploy_mean"]], yerr=[b[p]["R_deploy_sd"]], fmt=mk, ms=4, color=c, mfc="none" if hollow else c, lw=0.7, label=p.replace("_K256", "") if x == 0 else None)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, fontsize=7)
            ax.set_yscale("log")
            ax.set_title(title)
            ax.grid(axis="y", color="#dddddd", lw=0.5)
            ax.set_axisbelow(True)
        axes[0].set_ylabel("$R_{deploy}$ (equal weights)")
        axes[0].legend(frameon=False, fontsize=7, title="trained on", title_fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "figure_info_train.pdf")
        fig.savefig(out / "figure_info_train.png", dpi=200)
        done["train"] = embedded_fonts(out / "figure_info_train.pdf")
        done["train_groups"] = len(groups)
    return done


def write_tables(out: Path, rep: dict) -> None:
    def fm(x, n=3):
        return "--" if x is None or not np.isfinite(x) else ("%.*f" % (n, x))
    lines = ["% machine-generated by reproduce/october/analyze_information.py", "\\begin{tabular}{llrrrrrrr}", "\\toprule", "slice & target & $R^2$ K & $R^2$ K+$Q_2$ & $R^2$ risk & $\\Delta_{Q_2}$ [95\\%] & $\\Delta_{risk}$ [95\\%] & conc.\\ $Q_2$ & conc.\\ risk \\\\", "\\midrule"]
    for lab, block in rep["slices"].items():
        for name, b in block["targets"].items():
            pr = b.get("prediction")
            if not pr:
                continue
            d1, d2 = pr["M1_minus_M0"], pr["M2_minus_M1"]
            lines.append("%s & %s & %s & %s & %s & %s [%s, %s] & %s [%s, %s] & %s & %s \\\\" % (lab, name.replace("_", "\\_"), fm(pr["M0"]["test_r2"]), fm(pr["M1"]["test_r2"]), fm(pr["M2"]["test_r2"]), fm(d1["diff"]), fm(d1["ci95"][0]), fm(d1["ci95"][1]), fm(d2["diff"]), fm(d2["ci95"][0]), fm(d2["ci95"][1]), fm(b["concordance"]["K256|q2"]["mean"], 2), fm(b["concordance"]["K256|risk"]["mean"], 2)))
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_info_predict.tex").write_text("\n".join(lines) + "\n")
    lines = ["% machine-generated by reproduce/october/analyze_information.py", "\\begin{tabular}{llrrrrrrrr}", "\\toprule", "slice & layout & $K$ & $Q_2$ & $h$ & $\\mathcal{I}_C$ (noise) & $\\mathcal{I}_C$ (noiseless) & SSE / risk (noise) & SSE / risk (October) \\\\", "\\midrule"]
    for lab, block in rep["slices"].items():
        for v, c in block["calibration_test"].items():
            lines.append("%s & %s & %d & %s & %s & %s & %s & %s & %s \\\\" % (lab, v, c["K"], fm(c["q2"], 1), fm(c["fill_distance_max"], 1), fm(c["information_fraction_noise"], 4), fm(c["information_fraction_noiseless"], 4), fm(c.get("sse_over_risk_cov_fixed_noise"), 2), fm(c.get("sse_over_risk_cov_oct"), 2)))
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_info_cov.tex").write_text("\n".join(lines) + "\n")
    lines = ["% machine-generated by reproduce/october/analyze_information.py", "\\begin{tabular}{llrrrrrrr}", "\\toprule", "slice & layout & $K$ & $Q_2$ & $h$ & $d_{50}$ & $d_{90}$ & $Q_2$ with ring & $h$ with ring \\\\", "\\midrule"]
    for lab, block in rep["slices"].items():
        for v, c in block["calibration_test"].items():
            lines.append("%s & %s & %d & %s & %s & %s & %s & %s & %s \\\\" % (lab, v, c["K"], fm(c["q2"], 1), fm(c["fill_distance_max"], 1), fm(c["nearest_distance_p50"], 1), fm(c["nearest_distance_p90"], 1), fm(c["q2_with_boundary"], 1), fm(c["fill_distance_max_with_boundary"], 1)))
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_info_geometry.tex").write_text("\n".join(lines) + "\n")
    if rep.get("mono"):
        lines = ["% machine-generated by reproduce/october/analyze_information.py", "\\begin{tabular}{ll" + "r" * len(NESTED) + "}", "\\toprule", "slice & quantity & " + " & ".join(str(k) for k in NESTED) + " \\\\", "\\midrule"]
        for lab, m in rep["mono"].items():
            lines.append("%s & $\\mathcal{I}_C$ (noise) & %s \\\\" % (lab, " & ".join(fm(x, 4) for x in m["curve"]["I_noise"])))
            for name, v in m["models"].items():
                lines.append("%s & %s & %s \\\\" % (lab, name.replace("_", "\\_"), " & ".join(fm(x, 4) for x in v["mean_relative_l2"])))
        lines += ["\\bottomrule", "\\end{tabular}"]
        (out / "table_info_mono.tex").write_text("\n".join(lines) + "\n")
    if rep.get("train"):
        lines = ["% machine-generated by reproduce/october/analyze_information.py", "\\begin{tabular}{lll" + "r" * 4 + "l}", "\\toprule", "slice & cohort & method & U256 & C256 & L256 & MXR3 & best \\\\", "\\midrule"]
        for key, b in rep["train"].items():
            lab, coh, meth = key.split("|")
            cells = [fm(b["by_protocol"].get(p, {}).get("R_deploy_mean"), 4) for p in PROTOCOLS]
            lines.append("%s & %s & %s & %s & %s \\\\" % (lab, coh, meth.replace("_", "\\_"), " & ".join(cells), b["ranking"][0].replace("_", "\\_")))
        lines += ["\\bottomrule", "\\end{tabular}"]
        (out / "table_info_train.tex").write_text("\n".join(lines) + "\n")
        lines = ["% machine-generated by reproduce/october/analyze_information.py", "\\begin{tabular}{llll" + "r" * 6 + "}", "\\toprule", "slice & cohort & method & trained on & $E_{U256}$ & $E_{C256}$ & $E_{L256}$ & $R$ & sd & $\\pi^*$ \\\\", "\\midrule"]
        for key, b in rep["train"].items():
            lab, coh, meth = key.split("|")
            mix = b["by_protocol"].get("MXR3_K256")
            for p, v in b["by_protocol"].items():
                e = v["per_destination_mean"]
                pi = break_even_weight(e, mix["per_destination_mean"], p) if mix and p != "MXR3_K256" else None
                lines.append("%s & %s & %s & %s & %s & %s & %s & %s & %s & %s \\\\" % (lab, coh, meth.replace("_", "\\_"), p.replace("_", "\\_"), fm(e["U256"], 4), fm(e["C256"], 4), fm(e["L256"], 4), fm(v["R_deploy_mean"], 4), fm(v["R_deploy_sd"], 4), fm(pi, 2)))
        lines += ["\\bottomrule", "\\end{tabular}"]
        (out / "table_info_train_destinations.tex").write_text("\n".join(lines) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fit", "slice", "mono", "neural", "train", "analyze"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--pde", default="poisson")
    ap.add_argument("--ell", default="ell0025")
    ap.add_argument("--parts", nargs="+", default=["validation", "test"])
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--run", default=None)
    ap.add_argument("--suite", default="val7", choices=["val7", "mono"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--data-root", default=os.environ.get("PDEOBS_INFO_DATA_ROOT"), help="October V2 data root (one directory per slice)")
    ap.add_argument("--models-root", default=os.environ.get("PDEOBS_INFO_MODELS_ROOT"), help="October model weights root (<run>/weights.pt), for the neural step")
    ap.add_argument("--noise-config-root", default=os.environ.get("PDEOBS_INFO_NOISE_CONFIG_ROOT"), help="optional; holds v2_noise_scale/<dataset>.json")
    ap.add_argument("--per-record-root", default=os.environ.get("PDEOBS_INFO_PER_RECORD_ROOT"), help="the october2026/results folder of the dataset repository, for the train and analyze steps")
    a = ap.parse_args(argv)
    for key, val in (("PDEOBS_INFO_DATA_ROOT", a.data_root), ("PDEOBS_INFO_MODELS_ROOT", a.models_root), ("PDEOBS_INFO_NOISE_CONFIG_ROOT", a.noise_config_root), ("PDEOBS_INFO_PER_RECORD_ROOT", a.per_record_root)):
        if val:
            os.environ[key] = str(Path(val).resolve())
    if a.step in ("fit", "slice", "mono", "neural") and not a.data_root:
        ap.error("--data-root is required for the %s step" % a.step)
    if a.step == "neural" and not a.models_root:
        ap.error("--models-root is required for the neural step")
    if a.step in ("train", "analyze") and not a.per_record_root:
        ap.error("--per-record-root is required for the %s step" % a.step)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    fn = {"fit": step_fit, "slice": step_slice, "mono": step_mono, "neural": step_neural, "train": step_train, "analyze": step_analyze}[a.step]
    print(json.dumps(fn(a), default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
