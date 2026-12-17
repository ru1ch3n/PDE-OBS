"""INFO-EXT (component A02, part 1 of 2): coverage, Gaussian risk, nested sets and the difficulty prediction of observation
layouts. A verbatim port of the follow-up study REV-INFO-EXT over :mod:`pdeobs.revision.information` (the information-measure module of
A01), which it extends and never copies. The INFO-fix corrections I1-I10 are :mod:`pdeobs.bench.analyses.info_fix`.

Components. A02 (this module: INFO-GEO, INFO-COV, INFO-MONO, prediction; INFO-fix in info_fix). M09: the INFO-EXT covariance
variants cov_oct / cov_pinv / cov_fixed_noise are analysis helpers here (:func:`covariance_variants`); the selection wrappers
of M08-M10 (V4cls, N1 cov_n1, N2 noise-aware) are :mod:`pdeobs.bench.classical`, which since the phase-2 merge also holds the
one implementation of the three estimators, their score and s_train (``covariance_variants``, ``score`` and ``fit_prior``
call it). A03: the INFO-TRAIN block (:func:`deploy_block`) reuses
:func:`pdeobs.bench.analyses.deploy.deploy_risk` (identical to REB:431-436).

Sources (own campaign code, read only; sha256 in :data:`SOURCES`; line numbers are REB unless marked):
  REB  reb/analyze_information.py (1,089 lines); reb/info.py (numeric checks); reb/information.py (= pdeobs.revision.information
       but for the seed helper: info_seed == reb.common.seed64); reb/common.py (EPS, FORMAL_SEEDS); reb/aggregate_rest.py (read_oct)
  B17  reproduce/october/analyze_information.py on the information-measure change 75f3de3 @75f3de3 (1,343 lines): the public twin of REB with the
       same arithmetic (pdeobs.revision.contracts.TRAIN_SEEDS == FORMAL_SEEDS).
  Not ported: the neural replays (REB:334-428, checkpoints and torch: campaign bridge only), figures and LaTeX (REB:894-1063);
  the process pools of REB:230-238 / 318-324 run serially here and the REB sort keys restore the row order.

Definitions (REB freezes them in frozen_definition.json before any test part is read, REB:229):
  INFO-GEO   Q2 (primary), fill distance h, nearest-distance p50 / p90 of every real mask over the eligible region (one region for
             every layout and K); the Dirichlet ring only in the *_with_boundary columns, never in K.
  INFO-COV   prior risk tr(W C); posterior risk at sigma = NOISE_REL x s_train (s_train: population SD of all training values about
             the global scalar mean, one sigma per slice); the noiseless pseudoinverse limit (PINV_TOL); tail = max(sum of the cell
             variances over the region - prior, 0). Achieved errors (table B): cov_oct (October rule: ridge reg x tr(S C S^T) / K,
             reg validation-selected), cov_fixed_noise (ridge sigma^2 on inputs + sigma x the noise field of the parent), cov_pinv,
             interp, nearest, gappy (validation-selected rank / reg).
  INFO-MONO  nested U<K>, K in NESTED, reps 0-2, 100 test parents per regime chosen by identity (F.select_parents); checks: nested
             masks, posterior risk (1e-9 relative), noiseless risk (1e-6), Q2 (1e-12).
  Prediction M0 log K; M1 + log Q2; M2 log(risk + tail); M12 all three (+ auxiliary M1 variants); y = log of the full-field SSE per
             (parent, layout); one intercept per parent; slopes from validation parents, R^2 on test parents with a parent
             bootstrap (B 2000, seed 0, regime strata); leave-one-family-out (U / C / L / G); fixed-K concordance (no fit).
Rules and labels. No choice reads test data: reg and the gappy rank are the October validation selection (classical_long
``selection``), the slopes come from validation panels (a panel of an evaluation population is refused). Failed predictions stay
as rows (status numerical_failure, empty values) and are counted. Means over training seeds use the formal seeds 1101-1103 only
(others are refused). :data:`LABELS` travel with every result (cohort ``rev``, study REV-INFO-EXT, target domains). Known
REV-INFO-EXT defects are reproduced, never repaired here, and named by the info_fix fix id: neural targets average the seeds
present (F2 / F8), the Senseiver run token (F5), between-layout Spearman without n and p (F3), within-layout risk always noiseless
(F11), classical targets on all cells (F10).
"""
from __future__ import annotations

import csv
import glob
import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from ..catalog import Unavailable

SOURCES = {
    "reb/analyze_information.py": "e00e924c595b132dfe7b62f1d95d03c81b10684467a55a680d68594d3224e458",
    "reb/info.py": "79d2acc34fb4612f1ef5d8fbb3fca7de506a62ba9bf93117ae2428e2c7a4f158",
    "reb/information.py": "cc7f25d69a676ac47c16975611e0f65d2afd331c5daf84723359b995b41f3a46",
    "reb/common.py": "62a8342d388128f12ec38ba30198a6982142923514b94038684fc3ab0b93115e",
    "reb/aggregate_rest.py": "6e5d57c07b97dcfb2442941a3a5f57627910babd7f4c8ea92ed5e4666fe12e1d",
    "75f3de3:reproduce/october/analyze_information.py": "09ef2481796939619bfea6174cc1228518c0f08cd5e05ff5a8d7f4c3eabd92b9",
}

LAYOUTS = ("U256", "C256", "L256", "G256", "U1024", "C1024", "L1024")                                   # REB:31
NESTED = (64, 128, 256, 512, 1024, 4096)                                                                # REB:32
REPS = (0, 1, 2)                                                                                        # REB:33
SLICES = (("poisson", "ell009", "Poisson medium"), ("poisson", "ell0025", "Poisson rough"), ("darcy", "ell009", "Darcy medium"),
          ("darcy", "ell0025", "Darcy rough"))                                                          # REB:34
MONO_SLICES = (("poisson", "ell0025", "Poisson rough"), ("darcy", "ell0025", "Darcy rough"))            # REB:35
NOISE_REL = 0.01                                                                                        # REB:36
RANK = 2048                                                                                             # REB:37
GRID = 128                                                                                              # REB:38
PROTOCOLS = ("U256", "C256", "L256", "MXR3_K256")                                                       # REB:39
DESTINATIONS = ("U256", "C256", "L256")                                                                 # REB:40
VAL_FAMILIES = (("V4C", "fno"), ("P4", "voronoi_cnn"))                                                  # REB:41
MONO_MODELS = {("poisson", "ell0025"): ("V4C__poisson__ell0025__fno__U256", "V4C__poisson__ell0025__fno__MXR3_K256",
                                        "V4D__poisson__ell0025__fno__U1024", "P4__poisson__ell0025__voronoi_cnn__U256",
                                        "P4__poisson__ell0025__voronoi_cnn__MXR3_K256",
                                        "P7__poisson__ell0025__voronoi_cnn__MXR6_K256_K1024", "E6__poisson__ell0025__fno__GJ2__nearest"),
               ("darcy", "ell0025"): ("V4C__darcy__ell0025__fno__U256", "V4C__darcy__ell0025__fno__MXR3_K256", "P4__darcy__ell0025__fno__U1024",
                                      "P4__darcy__ell0025__voronoi_cnn__U256", "P4__darcy__ell0025__voronoi_cnn__MXR3_K256",
                                      "P7__darcy__ell0025__voronoi_cnn__MXR6_K256_K1024", "P7__darcy__ell0025__fno__MXR3_K256__nearest")}  # REB:42-43
HEADER_A = ["dataset_id", "part", "sample_id", "parent_id", "regime", "grid", "protocol", "rep", "mask_sha256", "mask_shared", "K",
            "eligible_count", "q2", "fill_distance_max", "nearest_distance_p50", "nearest_distance_p90", "q2_with_boundary",
            "fill_distance_max_with_boundary", "prior_id", "retained_rank", "retained_variance_fraction", "noise_std", "prior_risk",
            "tail_variance", "posterior_risk", "information_fraction", "posterior_risk_noiseless", "information_fraction_noiseless",
            "numerical_rank"]                                                                           # REB:44
HEADER_B = ["dataset_id", "part", "sample_id", "parent_id", "regime", "protocol", "rep", "mask_sha256", "method", "training_protocol",
            "training_seed", "noise_std", "relative_l2", "squared_error", "squared_error_eval", "target_squared_norm", "evaluated_dimension",
            "status"]                                                                                   # REB:45
EPS = 1e-12                                                                                             # reb/common.py:16
FORMAL_SEEDS = (1101, 1102, 1103)                                                                       # reb/common.py:28
MODELS = ("M0", "M1", "M2", "M12", "M1_boundary", "M1_fill", "M1_p50", "M1_p90")                        # REB:652
K_SETS = (("K256", [0, 1, 2, 3]), ("K1024", [4, 5, 6]))                                                 # REB:668, 700
FAMILY_IDX = {"U": [0, 4], "C": [1, 5], "L": [2, 6], "G": [3]}                                          # REB:677
BOOT, BOOT_SEED = 2000, 0                                                                               # REB:495, 764, 854
TRAIN_FAMILIES = (("V4C", "fno"), ("P4", "fno"), ("P4", "voronoi_cnn"), ("V4C", "cno_classic"), ("V4C", "senseiver_v2"))   # REB:467
OCT_FILES = ("part-A/update_20261021/per_record/v2eval7.csv.gz", "part-B/update_20261021/per_record/v2eval7.csv.gz")   # aggregate_rest:17
ANALYZE_PREFIXES = tuple("%s__%s__%s__" % (c, p, e) for p, e, _ in SLICES for c in ("V4C", "P4")) + (
    "V4D__poisson__ell0025__", "P7__poisson__ell0025__", "P7__darcy__ell0025__", "E6__poisson__ell0025__")          # REB:843
TRAIN_PREFIXES = tuple("%s__%s__%s__" % (cohort, pde, ell) for pde, ell, _ in SLICES for cohort in ("V4C", "P4"))  # REB:454

METHOD_KEYS = {"cov_oct": "method:cov_linear", "cov_pinv": "method:cov_pinv", "cov_fixed_noise": "method:cov_fixed_noise",
               "interp": "method:linear_interp_nearest_fallback", "nearest": "method:nearest_fill", "gappy": "method:gappy_pod_ridge"}
LABELS = {"component": "A02", "study": "REV-INFO-EXT", "cohort": "rev", "permissions": ["P-STAT"],
          "methods": {k: {"key": v, "method_status": "reference"} for k, v in METHOD_KEYS.items()},
          "neural_targets": "stored October per-record test errors (v2eval7; cohorts oct_v2 / oct_v4; method status qualified), seed means",
          "domains": {"risk": "eligible region (W)", "classical": "squared_error over all cells; squared_error_eval (eligible) in calibration",
                      "neural": "all cells (stored full-field relative L2; no region error stored)"},
          "selection": "reg / gappy rank: October validation selection; prediction slopes: validation parents; no test-based choice",
          "defects_reproduced": {"F2/F8": "neural targets average the seeds present", "F3": "between-layout Spearman without n and p",
                                 "F5": "Senseiver run token absent from INFO-TRAIN", "F10": "classical prediction targets on all cells",
                                 "F11": "within-layout risk always noiseless"}}


def _F():
    try:
        from ...revision import information as F
    except ImportError as exc:  # pragma: no cover - present on this branch
        raise Unavailable("INFO-EXT needs pdeobs.revision.information (the information-measure change 75f3de3, A01); it is not in this tree") from exc
    return F


def _formal(seeds: Iterable[int]) -> tuple[int, ...]:
    """Seeds averaged into a mean: the formal seeds only (bench rule E07); 9101 and the post-hoc 1104 / 1105 are refused."""
    from ..records import PoolingError
    from ..stats import FORMAL_SEEDS as _FS
    out = tuple(int(s) for s in seeds)
    bad = [s for s in out if s not in _FS]
    if bad:
        raise PoolingError(f"seeds {bad} are outside the formal seeds {_FS}: development / post-hoc seeds never enter a mean")
    return out


def _selection_panel(P: "Panel", what: str, *, required: bool = False) -> None:
    """A fit reads a selection population (train / validation / dev_train / dev_val) only; a panel of an evaluation population
    (test, ood, ...) or of mixed parts is refused. ``required``: a panel without a known population is refused too."""
    from ..data import PopulationError, check_selection_population
    pop = getattr(P, "population", None)
    if pop is None:
        if required:
            raise PopulationError(f"{what}: the panel's population is unknown (rows without a 'part' column); a fit needs a selection population")
        return
    try:
        check_selection_population(pop)
    except PopulationError as exc:
        raise PopulationError(f"{what}: {exc}") from exc


def finite_json(x):
    """REB:121-131: plain JSON values; numpy scalars become numbers, non-finite numbers become null."""
    if isinstance(x, dict):
        return {str(k): finite_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite_json(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


# ---------------------------------------------------------------------------------------------------------------- data, prior
def dataset_id(pde: str, ell: str) -> str:
    """REB:48-49."""
    return "v2_%s_%s_ref128" % (pde, ell)


def load_split(store: str | Path, pde: str, ell: str, *, ids: Iterable[str] | None = None) -> dict:
    """REB:52-71: fields (float64, last frame, flattened), identities and regimes of one V2 static slice by split, ordered by sample
    id, from the stored metadata of ``<store>/v2_<pde>_<ell>_ref128/**/*.h5``. Regimes are grouping labels, never a predictor input.
    Without ``ids`` the split counts must be 9,000 / 900 / 1,800 (REB); with ``ids`` only those records are read (no count check)."""
    import h5py
    d = Path(store) / dataset_id(pde, ell)
    if not d.is_dir():
        raise FileNotFoundError(f"{d}: no V2 slice directory")
    want = None if ids is None else {str(i) for i in ids}
    rows = {"train": [], "validation": [], "test": []}
    for p in sorted(d.rglob("*.h5")):
        with h5py.File(p, "r") as f:
            md = [json.loads(x.decode() if isinstance(x, bytes) else x) for x in f["metadata"][()]]
            t = f["trajectory"]
            for k, m in enumerate(md):
                s = m.get("split")
                if s in rows and (want is None or str(m["sample_id"]) in want):
                    rows[s].append((str(m["sample_id"]), str(m["parent_id"]), str(m["regime"]), np.asarray(t[k][-1], dtype=np.float64).ravel()))
    out = {}
    for s, r in rows.items():
        r.sort(key=lambda x: x[0])
        out[s] = {"ids": [x[0] for x in r], "parents": [x[1] for x in r], "regimes": [x[2] for x in r],
                  "X": np.stack([x[3] for x in r]) if r else np.zeros((0, 0))}
    if want is None and (len(out["train"]["ids"]), len(out["validation"]["ids"]), len(out["test"]["ids"])) != (9000, 900, 1800):
        raise RuntimeError("slice %s %s: unexpected counts" % (pde, ell))
    return out


def fit_prior(train_fields: np.ndarray, rank: int = RANK) -> dict[str, Any]:
    """REB:78-101 (step_fit numerics; training split only): the rank-``rank`` training covariance through A01's
    :func:`pdeobs.bench.analyses.info.basis` (CovarianceReconstructor), the per-cell variances (ddof 1), s_train (population SD of all
    training values about the global scalar mean) and the retained variance fraction."""
    from ..classical import info_ext_s_train
    from .info import basis
    X = np.asarray(train_fields, dtype=np.float64).reshape(len(train_fields), -1)
    b = basis(X, rank)
    cellvar = ((X - b["mu"]) ** 2).sum(0) / (len(X) - 1)
    s_train = info_ext_s_train(X)               # REB:92-93; one implementation (pdeobs.bench.classical, part A)
    return {"U": b["U"], "lam": b["lam"], "mu": b["mu"], "cellvar": cellvar, "s_train": s_train, "rank": int(b["U"].shape[1]),
            "retained_variance_fraction": float(b["lam"].sum() / cellvar.sum())}


def save_prior(path: str | Path, prior: Mapping[str, Any]) -> Path:
    """REB:96-98 layout (npz: U, lam, mu, cellvar, s_train); write-once."""
    p = Path(path)
    if p.exists():
        raise FileExistsError(f"{p} exists; results are never overwritten")
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, U=prior["U"], lam=prior["lam"], mu=prior["mu"], cellvar=prior["cellvar"], s_train=prior["s_train"])
    return p


def load_prior(path: str | Path) -> dict[str, Any]:
    """A stored REV-INFO-EXT basis (``basis/<pde>_<ell>.npz``, REB:74-75, 196-197)."""
    with np.load(path, allow_pickle=False) as b:
        return {"U": b["U"], "lam": b["lam"], "mu": b["mu"], "cellvar": b["cellvar"], "s_train": float(b["s_train"])}


def classical_selection(ds: str, repo: str | Path | None = None) -> dict:
    """REB:104-118 (B17:351-365): the October validation selection and stored means of the exact 128 x 128 task V4cls__<pde>__<ell>
    (the resolution tasks end in __g64 / __g256 and are not read) from ``<repo>/results/revision_october/classical_long.part-{A,B}.csv``
    (default: this repository)."""
    from ..data import repo_root_default
    repo = Path(repo) if repo is not None else repo_root_default()
    rows = []
    task = "V4cls__%s__%s" % tuple(ds.split("_")[1:3])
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


def slice_context(pde: str, ell: str, prior: Mapping[str, Any], *, selection: Mapping[str, Any] | None = None, grid: int = GRID) -> dict:
    """REB:193-207 (prepare_slice): the scored region (eligible cells; all cells when the retained modes do not vanish on the ring,
    energy > 1e-12), diag(F^T W F), sigma = NOISE_REL x s_train, tail and retained fraction. ``selection`` is the output of
    :func:`classical_selection` (October validation selection); ``grid`` is 128 for V2."""
    from ...revision.v2masks import eligible
    F = _F()
    U, lam, mu, cellvar, s_train = prior["U"], prior["lam"], prior["mu"], prior["cellvar"], float(prior["s_train"])
    region2d = eligible(pde, grid)
    region = region2d.ravel()
    g_diag, energy = F.weight_diag(U, lam, region)
    if energy > 1e-12:  # the diagonal form of F^T W F needs modes that vanish on the known ring; otherwise score all cells
        g_diag = lam
        region = np.ones_like(region)
        region2d = np.ones_like(region2d)
    prior_risk = float(g_diag.sum())
    total = float(cellvar[region].sum())
    return {"pde": pde, "ell": ell, "ds": dataset_id(pde, ell), "U": U, "lam": lam, "mu": mu, "g": g_diag, "region": region,
            "region2d": region2d, "sigma": NOISE_REL * s_train, "s_train": s_train, "tail": max(total - prior_risk, 0.0),
            "retained": prior_risk / total, "outside_energy": energy,
            "sel": dict(selection) if selection is not None else {"selection": {}, "stored": {}}, "grid": int(grid)}


def slice_record(g: Mapping[str, Any]) -> dict:
    """The per-slice numbers REB records in slice_<pde>_<ell>.json (REB:227)."""
    return {"dataset_id": g["ds"], "sigma": g["sigma"], "s_train": g["s_train"], "tail_variance": g["tail"],
            "retained_variance_fraction": g["retained"], "outside_region_energy": g["outside_energy"]}


# ---------------------------------------------------------------------------------------------------------------- rows (tables A / B)
def score(pred: np.ndarray, x: np.ndarray, region: np.ndarray) -> tuple:
    """REB:137-142: (relative L2 over all cells, SSE over all cells, SSE over the region, status); a non-finite prediction is a
    failed row with empty values (kept, counted, never dropped). One implementation since the phase-2 merge:
    :func:`pdeobs.bench.classical.info_ext_score` (part A ported the same campaign lines byte for byte; EPS = 1e-12 in both)."""
    from ..classical import info_ext_score
    return info_ext_score(pred, x, region)


def table_a_row(g: Mapping[str, Any], part: str, sid: str, parent: str, regime: str, protocol: str, rep: int, digest: str, shared: int,
                geo: Mapping[str, Any], L) -> list:
    """REB:145-148 (rex/info_fix.py:1863-1868 is the same row with the grid of the context): one table-A row."""
    prior = L.prior_risk()
    post, post0 = L.posterior_risk(g["sigma"]), L.posterior_risk_noiseless()
    return [g["ds"], part, sid, parent, regime, int(g.get("grid", GRID)), protocol, rep, digest, shared, geo["K"], geo["eval_cells"], geo["q2"],
            geo["fill_distance_max"], geo["nearest_distance_p50"], geo["nearest_distance_p90"], geo["q2_with_boundary"],
            geo["fill_distance_max_with_boundary"], "%s:train:rank%d" % (g["ds"], RANK), L.r, g["retained"], g["sigma"], prior, g["tail"], post,
            1.0 - post / prior, post0, 1.0 - post0 / prior, L.numerical_rank()]


def covariance_variants(L, mu: np.ndarray, U: np.ndarray, z: np.ndarray, *, reg_cov: float, sigma: float, eps_obs: np.ndarray) -> list:
    """The INFO-EXT covariance variants (component M09; REB:158, first three entries), all from one layout eigendecomposition:
      cov_oct          the October rule, ridge reg_cov x tr(S C S^T) / K (reg_cov: the October validation selection)
      cov_pinv         the pseudoinverse limit (relative tolerance PINV_TOL)
      cov_fixed_noise  inputs z + sigma x eps_obs, ridge sigma^2 (the Gaussian conditional mean at the diagnostic noise)
    Returns [(name, prediction, noise_std)]. One implementation since the phase-2 merge: the three Layout solves are
    :func:`pdeobs.bench.classical.info_ext_predictions` (part A, the same REB:158 calls in the same order); this function only
    returns them in the table-B order with their noise levels."""
    from ..classical import info_ext_predictions
    p = info_ext_predictions(L, mu, U, z, reg_cov=reg_cov, sigma=sigma, eps_obs=eps_obs)
    return [("cov_oct", p["cov_oct"], 0.0), ("cov_pinv", p["cov_pinv"], 0.0), ("cov_fixed_noise", p["cov_fixed_noise"], sigma)]


def classical_rows(g: Mapping[str, Any], part: str, sid: str, parent: str, regime: str, protocol: str, rep: int, digest: str, L,
                   mask: np.ndarray, x: np.ndarray, eps: np.ndarray, reg_cov: float, gappy: Mapping[str, Any] | None) -> list:
    """REB:151-166 (rex/info_fix.py:1879-1897 with the grid of the context): table-B rows of the classical estimators of one record
    and layout (cov_oct, cov_pinv, cov_fixed_noise, interp, nearest and, with a selection, gappy)."""
    from ...revision.classical import gappy_coeffs, interp
    from ...revision.fill import nearest_fill
    n = int(g.get("grid", GRID))
    m = mask.ravel()
    z = x[m]
    region, mu, U, sigma = g["region"], g["mu"], g["U"], g["sigma"]
    t2 = float((x * x).sum())
    preds = covariance_variants(L, mu, U, z, reg_cov=reg_cov, sigma=sigma, eps_obs=eps[m]) + [
        ("interp", interp(z, m, (n, n))[0], 0.0), ("nearest", np.asarray(nearest_fill(x.reshape(n, n), mask, False), dtype=np.float64).ravel(), 0.0)]
    if gappy is not None:
        r = int(gappy["rank"])
        preds.append(("gappy", mu + U[:, :r] @ gappy_coeffs(U[:, :r], mu, z, m, float(gappy["reg"])), 0.0))
    rows = []
    for name, p, noise in preds:
        rel, sse, sse_e, status = score(p, x, region)
        rows.append([g["ds"], part, sid, parent, regime, protocol, rep, digest, name, "", "", noise, rel, sse, sse_e, t2, int(m.size), status])
    return rows


MaskFn = Callable[[str, str, int], np.ndarray]


def _mask(g: Mapping[str, Any], layout: str, parent: str, rep: int, mask_fn: MaskFn | None) -> np.ndarray:
    if mask_fn is not None:
        return np.asarray(mask_fn(layout, parent, rep), dtype=bool)
    from ...revision.v2masks import protocol_mask
    return protocol_mask(layout, g["pde"], parent, rep=rep, n=int(g.get("grid", GRID)))


def fixed_layouts(g: Mapping[str, Any], names: Sequence[str] = ("G256",), *, mask_fn: MaskFn | None = None) -> dict:
    """REB:223-224: layouts shared by every parent (G256), computed once: (mask, digest, geometry, Layout)."""
    from ...revision.v2masks import mask_digest
    F = _F()
    out = {}
    for name in names:
        mask = _mask(g, name, "", 0, mask_fn)
        out[name] = (mask, mask_digest(mask), F.geometry(mask, False, g["region2d"], boundary=True),
                     F.Layout(g["U"], g["lam"], np.flatnonzero(mask.ravel()), g=g["g"]))
    return out


def slice_rows(g: Mapping[str, Any], part: str, sid: str, parent: str, regime: str, x: np.ndarray, *, fixed: Mapping[str, Any] | None = None,
               layouts: Sequence[str] = LAYOUTS, mask_fn: MaskFn | None = None) -> tuple[list, list]:
    """REB:169-190 (_slice_work): table-A and table-B rows of one record over the layouts (rep 0). The noise field is drawn per
    (slice, parent, rep 0) (F.noise_field), so every layout of the parent reads the same values."""
    from ...revision.v2masks import mask_digest
    F = _F()
    fixed = {} if fixed is None else fixed
    eps = F.noise_field(g["ds"], parent, 0, x.size)
    ra, rb = [], []
    for layout in layouts:
        if layout in fixed:
            mask, digest, geo, L = fixed[layout]
            shared = 1
        else:
            mask = _mask(g, layout, parent, 0, mask_fn)
            digest = mask_digest(mask)
            geo = F.geometry(mask, False, g["region2d"], boundary=True)
            L = F.Layout(g["U"], g["lam"], np.flatnonzero(mask.ravel()), g=g["g"])
            shared = 0
        ra.append(table_a_row(g, part, sid, parent, regime, layout, 0, digest, shared, geo, L))
        sel = g["sel"]["selection"].get(layout) or {}
        rb += classical_rows(g, part, sid, parent, regime, layout, 0, digest, L, mask, x, eps, float(sel["cov"]["reg"]), sel.get("gappy"))
    return ra, rb


def slice_tables(g: Mapping[str, Any], part: str, records: Mapping[str, Sequence], *, layouts: Sequence[str] = LAYOUTS,
                 mask_fn: MaskFn | None = None) -> dict:
    """REB:210-265 (step_slice) for one part, serially: rows of every record sorted as REB:239-240, failures per (layout, method)
    and, for the test part, the agreement of the replayed means with the stored October means (REB:251-260)."""
    layouts = tuple(layouts)
    fixed = fixed_layouts(g, [v for v in layouts if v == "G256"], mask_fn=mask_fn)
    ra, rb = [], []
    for sid, parent, regime, x in zip(records["ids"], records["parents"], records["regimes"], records["X"]):
        a, b = slice_rows(g, part, str(sid), str(parent), str(regime), np.asarray(x, dtype=np.float64), fixed=fixed, layouts=layouts, mask_fn=mask_fn)
        ra += a
        rb += b
    ra.sort(key=lambda r: (r[2], layouts.index(r[6])))
    rb.sort(key=lambda r: (r[2], layouts.index(r[5]), r[8]))
    mean, fails = defaultdict(list), defaultdict(int)
    for r in rb:
        if r[17] == "ok":
            mean[(r[5], r[8])].append(r[12])
        else:
            fails[(r[5], r[8])] += 1
    block = {"records": len(records["ids"]), "failures": {"%s|%s" % k: v for k, v in fails.items()}}
    if part == "test":
        agree = {}
        for view in layouts:
            for stored_name, mine in (("cov_linear", "cov_oct"), ("gappy_pod_ridge", "gappy"), ("linear_interp_nearest_fallback", "interp")):
                if (view, stored_name) in g["sel"]["stored"] and (view, mine) in mean:
                    m = float(np.mean(mean[(view, mine)]))
                    s = g["sel"]["stored"][(view, stored_name)]
                    agree["%s|%s" % (view, mine)] = {"replayed": m, "stored": s, "rel_diff": abs(m - s) / max(abs(s), EPS)}
        block["agreement_with_october_table"] = agree
        block["agreement_worst"] = max((v["rel_diff"] for v in agree.values()), default=None)
    return {"rows_a": ra, "rows_b": rb, "block": block}


def mono_rows(g: Mapping[str, Any], sid: str, parent: str, regime: str, x: np.ndarray, rep: int, *, nested: Sequence[int] = NESTED,
              reg_cov: float | None = None, mask_fn: MaskFn | None = None, part: str = "test") -> tuple[list, list, dict]:
    """REB:268-300 (_mono_work): table-A / table-B rows of the nested U<K> chain of one test parent and replicate, and the
    monotonicity checks (nested masks; posterior risk 1e-9 relative; noiseless risk 1e-6; Q2 1e-12). ``reg_cov`` defaults to the
    October U256 selection of the slice (REB:278). The noise field is drawn per (slice, parent, rep): nested layouts keep the values
    of the cells they share."""
    from ...revision.v2masks import mask_digest
    F = _F()
    eps = F.noise_field(g["ds"], parent, rep, x.size)
    ra, rb = [], []
    prev = None
    viol = {"pairs": 0, "nested_failures": 0, "posterior_risk_violations": 0, "noiseless_risk_violations": 0, "q2_violations": 0,
            "worst_noiseless_rel": 0.0, "worst_posterior_rel": 0.0}
    reg_cov = float(g["sel"]["selection"]["U256"]["cov"]["reg"]) if reg_cov is None else float(reg_cov)
    for K in nested:
        layout = "U%d" % K
        mask = _mask(g, layout, parent, rep, mask_fn)
        digest = mask_digest(mask)
        geo = F.geometry(mask, False, g["region2d"], boundary=True)
        L = F.Layout(g["U"], g["lam"], np.flatnonzero(mask.ravel()), g=g["g"])
        ra.append(table_a_row(g, part, sid, parent, regime, layout, rep, digest, 0, geo, L))
        rb += classical_rows(g, part, sid, parent, regime, layout, rep, digest, L, mask, x, eps, reg_cov, None)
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


def merge_mono_checks(viols: Iterable[Mapping[str, float]]) -> dict:
    """REB:317-324: the slice totals of the per-chain checks (sums; maxima for the worst_* entries)."""
    tot = defaultdict(float)
    for v in viols:
        for k, val in v.items():
            tot[k] = max(tot[k], val) if k.startswith("worst") else tot[k] + val
    return dict(tot)


def sort_mono_rows(ra: list, rb: list) -> None:
    """REB:325-326: table A by (sample, rep, K); table B by (sample, rep, K, method)."""
    ra.sort(key=lambda r: (r[2], r[7], r[10]))
    rb.sort(key=lambda r: (r[2], r[6], int(r[5][1:]), r[8]))


def numeric_checks(U: np.ndarray, lam: np.ndarray, pde: str, parents: Sequence[str], sigma0: float, *, layouts: Sequence[str] = ("U256", "C256"),
                   nested: Sequence[str] = ("U64", "U256", "U1024"), n: int = GRID, mask_fn: MaskFn | None = None) -> dict:
    """reb/info.py:155-192 (B17:225-261; called by REB:228): direct K-space solve against the fast formula, sensor-order invariance
    (rng seed 0) and nested non-increase on the fitted basis. The fast formula is F.Layout(U, lam, idx) with the prior weights lam:
    the operations of reb/info.py:35-65 (spectrum, proxies['post_trace']) and B17:197-222 (_spectrum, _post_trace) exactly."""
    F = _F()
    g = {"pde": pde, "grid": n}

    def cells(layout, parent):
        return np.flatnonzero(_mask(g, layout, parent, 0, mask_fn).ravel())

    rep = {"direct_vs_fast_max_rel": 0.0, "order_invariance_max_rel": 0.0, "nested_violations": 0, "nested_pairs": 0, "min_eig_scs": []}
    rng = np.random.default_rng(0)
    for parent in parents:
        for layout in layouts:
            idx = cells(layout, parent)
            L = F.Layout(U, lam, idx)
            for rel in (1e-3, 1e-1):
                sig = rel * sigma0
                fast = L.posterior_risk(sig)
                A = U[idx] * np.sqrt(lam)
                G = A @ A.T + sig * sig * np.eye(len(idx))
                CS = (U * lam) @ U[idx].T
                sol = np.linalg.solve(G, CS.T)
                direct = float(lam.sum()) - float((sol * CS.T).sum())
                rep["direct_vs_fast_max_rel"] = max(rep["direct_vs_fast_max_rel"], abs(fast - direct) / max(abs(direct), 1e-300))
                perm = rng.permutation(idx)
                rep["order_invariance_max_rel"] = max(rep["order_invariance_max_rel"],
                                                      abs(F.Layout(U, lam, perm).posterior_risk(sig) - fast) / max(abs(fast), 1e-300))
            A0 = U[idx] * np.sqrt(lam)
            w0 = np.linalg.eigvalsh(A0 @ A0.T)
            rep["min_eig_scs"].append(float(w0[0] / max(float(w0[-1]), 1e-300)))
        prev, last = None, None
        for k in nested:
            idx = cells(k, parent)
            if prev is not None and not set(prev.tolist()) <= set(idx.tolist()):
                raise RuntimeError("U<K> layouts are not nested for parent %s" % parent)
            cur = F.Layout(U, lam, idx).posterior_risk(1e-3 * sigma0)
            if prev is not None:
                rep["nested_pairs"] += 1
                if cur > last * (1 + 1e-10):
                    rep["nested_violations"] += 1
            prev, last = idx, cur
    rep["min_eig_scs"] = float(min(rep["min_eig_scs"]))  # relative to the largest eigenvalue, before any clamp
    return rep


# ---------------------------------------------------------------------------------------------------------------- stored tables
def read_table(path: str | Path) -> list:
    """REB:515-517: rows of a csv.gz table as dicts (strings, as stored)."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def table_path(root: str | Path, kind: str, pde: str, ell: str, part: str | None = None) -> Path:
    """File names of a REV-INFO-EXT result directory: kind A / B (tableA / tableB_<pde>_<ell>_<part>), mono_A / mono_B, neural_B."""
    names = {"A": "tableA_%s_%s_%s.csv.gz", "B": "tableB_%s_%s_%s.csv.gz", "neural_B": "tableB_neural_%s_%s_%s.csv.gz",
             "mono_A": "mono_tableA_%s_%s.csv.gz", "mono_B": "mono_tableB_%s_%s.csv.gz"}
    if kind not in names:
        raise KeyError(f"unknown table kind {kind!r}; kinds: {sorted(names)}")
    fmt = names[kind]
    return Path(root) / (fmt % (pde, ell) if kind.startswith("mono") else fmt % (pde, ell, part or "test"))


def write_csv_gz(path: str | Path, header: Sequence[str], rows: Iterable[Sequence]) -> int:
    """reb/common.py:99-111 (csv.writer, gzip level 5, atomic rename) refusing an existing file (rex/info_fix.py:212-213)."""
    import os
    p = Path(path)
    if p.exists():
        raise FileExistsError(f"{p} exists; results are never overwritten")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp-%d" % os.getpid())
    n = 0
    with gzip.open(tmp, "wt", encoding="utf-8", newline="", compresslevel=5) as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)
            n += 1
    os.replace(tmp, p)
    return n


def table_b_records(rows: Iterable[Mapping[str, str]], *, metric: str = "relative_l2", cohort: str = "rev"):
    """Table-B rows as a labelled per-record table (schema pdeobs-per-record/1): view = '<protocol>__rep<rep>', method = the
    registry key of the classical estimator (cov_oct is the October rule = method:cov_linear) or the stored run id of a neural row,
    status 'failed' for a numerical_failure row (value NaN; kept, counted)."""
    from ..catalog import REGISTRIES
    from ..records import PerRecordTable
    t = PerRecordTable(source={"layout": "REV-INFO-EXT table B", "metric": metric})
    for r in rows:
        key = METHOD_KEYS.get(r["method"])
        ms = REGISTRIES["methods"].get(key).method_status if key else None
        seed = int(r["training_seed"]) if str(r.get("training_seed") or "").isdigit() else None
        t.add(run_id="%s__%s" % (r["dataset_id"], r["method"]), cohort=cohort, method=key or r["method"], method_status=ms,
              policy=("protocol:%s" % r["training_protocol"]) if r.get("training_protocol") else None, seed=seed, dataset=r["dataset_id"],
              part=r["part"], view="%s__rep%s" % (r["protocol"], r["rep"]), sample_id=r["sample_id"], parent_id=r["parent_id"], regime=r["regime"],
              metric=metric, value=r[metric], status="ok" if r["status"] == "ok" else "failed", permissions=("P-STAT",))
    return t


def summarize_table(rows: Sequence[Mapping[str, str]], kind: str) -> dict:
    """Counts, population digest and per-(protocol, method) means of the finite values of a stored table, with LABELS."""
    from ...revision.contracts import ids_sha256
    ids = sorted({r["sample_id"] for r in rows})
    out = {"kind": kind, "rows": len(rows), "population": {"n": len(ids), "ids_sha256": ids_sha256(ids)},
           "parts": sorted({r.get("part") for r in rows}, key=str), "labels": LABELS}
    if kind.endswith("B"):
        agg, fails = defaultdict(list), defaultdict(int)
        for r in rows:
            if r["status"] == "ok":
                agg["%s|%s" % (r["protocol"], r["method"])].append(float(r["relative_l2"]))
            else:
                fails["%s|%s" % (r["protocol"], r["method"])] += 1
        out["mean_relative_l2"] = {k: float(np.mean(v)) for k, v in sorted(agg.items())}
        out["failures"] = dict(sorted(fails.items()))
    else:
        agg = defaultdict(lambda: defaultdict(list))
        for r in rows:
            for col in ("q2", "fill_distance_max", "posterior_risk", "posterior_risk_noiseless", "information_fraction",
                        "information_fraction_noiseless"):
                agg[r["protocol"]][col].append(float(r[col]))
        out["means"] = {p: {c: float(np.mean(v)) for c, v in cols.items()} for p, cols in sorted(agg.items())}
    return out


def read_info_ext(root: str | Path) -> dict:
    """The stored files of a REV-INFO-EXT result directory (rev_info_ext_v1): sha256 and size of every table and record, the parsed
    small JSON records (frozen_definition, fit, slice_*, mono_*, train_deploy), with LABELS. Read only."""
    from ..rules import sha256_file
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"{root}: not a REV-INFO-EXT result directory")
    files, records = {}, {}
    for p in sorted(root.glob("*")) + sorted((root / "basis").glob("*.npz")) + sorted((root / "neural").glob("*.json")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            files[rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
            if p.suffix == ".json" and p.stat().st_size < (1 << 24) and not rel.startswith("neural/"):
                records[rel] = json.loads(p.read_text(encoding="utf-8"))
    return {"root": str(root), "files": files, "records": records, "labels": LABELS}


# ---------------------------------------------------------------------------------------------------------------- panels
class Panel:
    """REB:520-548 (rex/info_fix.py:489-522 adds domain / meta / sources; both sets of attributes are here): arrays over (parent,
    layout) of one slice and part, by sample identity. ``population`` is the part of the rows (validation, test, ...) when the rows
    hold exactly one; fits refuse a panel of an evaluation population."""

    def __init__(self, rowsA: Sequence[Mapping[str, str]], layouts: Sequence[str], *, population: str | None = None):
        self.layouts = tuple(layouts)
        self.ids = sorted({r["sample_id"] for r in rowsA})
        self.pos = {s: n for n, s in enumerate(self.ids)}
        self.lpos = {v: j for j, v in enumerate(self.layouts)}
        self.regime = {r["sample_id"]: r["regime"] for r in rowsA}
        shape = (len(self.ids), len(self.layouts))
        self.f = {k: np.full(shape, np.nan) for k in ("K", "q2", "q2b", "h", "hb", "p50", "p90", "post", "post0", "prior", "tail")}
        self.identity = {}
        for r in rowsA:
            if r["protocol"] not in self.lpos:
                continue
            n, j = self.pos[r["sample_id"]], self.lpos[r["protocol"]]
            self.identity[(r["sample_id"], r["protocol"])] = (r["parent_id"], r["mask_sha256"])
            for key, col in (("K", "K"), ("q2", "q2"), ("q2b", "q2_with_boundary"), ("h", "fill_distance_max"), ("hb", "fill_distance_max_with_boundary"),
                             ("p50", "nearest_distance_p50"), ("p90", "nearest_distance_p90"), ("post", "posterior_risk"),
                             ("post0", "posterior_risk_noiseless"), ("prior", "prior_risk"), ("tail", "tail_variance")):
                self.f[key][n, j] = float(r[col])
        self.y = {}
        self.y_eval = {}
        self.norm2 = {}
        self.failed = defaultdict(int)
        self.classical_eval = {}
        self.domain = {}
        self.meta = {}
        self.sources = []
        parts = sorted({str(r["part"]) for r in rowsA if r.get("part") not in (None, "")})
        self.population = population if population is not None else (parts[0] if len(parts) == 1 else ("mixed:" + "+".join(parts) if parts else None))

    def add(self, name: str, sample: str, layout: str, sse: float) -> None:
        if name not in self.y:
            self.y[name] = np.full((len(self.ids), len(self.layouts)), np.nan)
        if sample in self.pos and layout in self.lpos:
            self.y[name][self.pos[sample], self.lpos[layout]] = sse

    def nonfinite(self) -> dict:
        """Count of missing / non-finite cells per target (reported next to every analysis, never imputed)."""
        return {k: int((~np.isfinite(v)).sum()) for k, v in sorted(self.y.items())}


def build_panel(rowsA: Sequence[Mapping[str, str]], rowsB: Sequence[Mapping[str, str]], *, layouts: Sequence[str] = LAYOUTS) -> Panel:
    """REB:551-562: table A (geometry, risks) and table B (classical all-cell squared_error as targets; eligible-region
    squared_error_eval in classical_eval). Failed rows are counted per method, never imputed."""
    P = Panel(rowsA, layouts)
    for r in rowsB:
        P.norm2[r["sample_id"]] = float(r["target_squared_norm"])
        if r["status"] != "ok":
            P.failed[r["method"]] += 1
            continue
        P.add(r["method"], r["sample_id"], r["protocol"], float(r["squared_error"]))
        if r["protocol"] in P.lpos:
            arr = P.classical_eval.setdefault(r["method"], np.full((len(P.ids), len(P.layouts)), np.nan))
            arr[P.pos[r["sample_id"]], P.lpos[r["protocol"]]] = float(r["squared_error_eval"])
    return P


def build_panel_files(root: str | Path, pde: str, ell: str, part: str) -> Panel:
    """REB:551-562 reading ``tableA`` / ``tableB_<pde>_<ell>_<part>.csv.gz`` of a REV-INFO-EXT result directory."""
    P = build_panel(read_table(table_path(root, "A", pde, ell, part)), read_table(table_path(root, "B", pde, ell, part)))
    from ..rules import sha256_file
    P.sources = [{"path": str(table_path(root, k, pde, ell, part)), "sha256": sha256_file(table_path(root, k, pde, ell, part))} for k in ("A", "B")]
    return P


def read_oct(prefixes: Sequence[str], paths: Iterable[str | Path], *, missing: list | None = None) -> dict:
    """reb/aggregate_rest.py:22-34: {run: {view: {sample: error}}} of the October per-record exports for runs starting with a prefix;
    view labels keep their replica suffix (U256__rep0). A missing file is skipped as in REB (and listed in ``missing``)."""
    out = defaultdict(lambda: defaultdict(dict))
    prefixes = tuple(prefixes)
    for p in paths:
        if not Path(p).exists():
            if missing is not None:
                missing.append(str(p))
            continue
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                run = r.get("run_id", "")
                if run.startswith(prefixes):
                    out[run][r["view"]][r["sample_id"]] = float(r["error"])
    return out


def add_neural_test(P: Panel, oct_runs: Mapping, pde: str, ell: str, *, seeds: Sequence[int] = FORMAL_SEEDS) -> list:
    """REB:565-584: stored per-record test errors of the V4-C FNO / P4 Voronoi matrices as targets, SSE = e^2 max(||u||^2, EPS^2) over
    all cells, averaged (nanmean) over the formal seeds PRESENT (the REV-INFO-EXT rule; info_fix requires all three, F2 / F8)."""
    seeds = _formal(seeds)
    names = []
    for cohort, method in VAL_FAMILIES:
        for proto in PROTOCOLS:
            per_seed = []
            for s in seeds:
                t = oct_runs.get("%s__%s__%s__%s__%s__s%d" % (cohort, pde, ell, method, proto, s))
                if not t:
                    continue
                arr = np.full((len(P.ids), len(P.layouts)), np.nan)
                for view in LAYOUTS:
                    for sid, e in t.get("%s__rep0" % view, {}).items():
                        if sid in P.pos:
                            arr[P.pos[sid], P.lpos[view]] = e * e * max(P.norm2[sid], EPS ** 2)
                per_seed.append(arr)
            if per_seed:
                name = "%s_%s_%s" % (cohort, method, proto)
                P.y[name] = np.nanmean(per_seed, axis=0)
                P.domain[name] = "all cells (stored full-field error)"
                P.meta[name] = {"kind": "neural", "cohort": cohort, "method": method, "protocol": proto, "seeds_found": len(per_seed)}
                names.append(name)
    return names


def neural_table_rows(P: Panel, oct_runs: Mapping, pde: str, ell: str, *, seeds: Sequence[int] = FORMAL_SEEDS) -> list:
    """REB:587-605 (write_neural_table, rows only): table-B rows of the stored neural test errors joined by identity to the masks of
    table A; the full-field SSE is e^2 max(||u||^2, EPS^2); a region error cannot be recovered from these files and stays empty."""
    seeds = _formal(seeds)
    rows = []
    ds = dataset_id(pde, ell)
    for cohort, method in VAL_FAMILIES:
        for proto in PROTOCOLS:
            for s in seeds:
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
                        rows.append([ds, "test", sid, parent, P.regime[sid], view, 0, digest, run, proto, s, 0.0, e, e * e * max(n2, EPS ** 2), "", n2,
                                     GRID * GRID, "ok"])
    return rows


def add_neural_val(P: Panel, root: str | Path, pde: str, ell: str) -> list:
    """REB:608-626: validation SSE of the val7 replays (``<root>/neural/val7__<run>.csv.gz``), mean over the three formal seeds
    (all three required)."""
    names = []
    for cohort, method in VAL_FAMILIES:
        for proto in PROTOCOLS:
            per_seed = []
            for s in FORMAL_SEEDS:
                p = Path(root) / "neural" / ("val7__%s__%s__%s__%s__%s__s%d.csv.gz" % (cohort, pde, ell, method, proto, s))
                if not p.exists():
                    continue
                arr = np.full((len(P.ids), len(P.layouts)), np.nan)
                for r in read_table(p):
                    if r["status"] == "ok":
                        arr[P.pos[r["sample_id"]], P.lpos[r["protocol"]]] = float(r["squared_error"])
                per_seed.append(arr)
            if len(per_seed) == len(FORMAL_SEEDS):
                name = "%s_%s_%s" % (cohort, method, proto)
                P.y[name] = np.mean(per_seed, axis=0)
                names.append(name)
    return names


# ---------------------------------------------------------------------------------------------------------------- prediction
def design(P: Panel, target: str) -> dict:
    """REB:629-633: feature columns over (parent, layout); clean inputs pair with the noiseless risk, cov_fixed_noise with the risk
    at its noise; risk + tail."""
    risk = (P.f["post"] if target == "cov_fixed_noise" else P.f["post0"]) + P.f["tail"]
    logk, logq, logr = np.log(P.f["K"]), np.log(P.f["q2"]), np.log(np.maximum(risk, 1e-300))
    return {"M0": [logk], "M1": [logk, logq], "M2": [logr], "M12": [logk, logq, logr], "M1_boundary": [logk, np.log(P.f["q2b"])],
            "M1_fill": [logk, np.log(P.f["h"])], "M1_p50": [logk, np.log(P.f["p50"])], "M1_p90": [logk, np.log(P.f["p90"])]}


def stack(cols: Sequence[np.ndarray], y: np.ndarray, sel_layouts: Sequence[int] | None = None) -> tuple:
    """REB:636-644: (X, log y, parent group) over the finite (parent, layout) cells, optionally restricted to some layouts."""
    n, L = y.shape
    groups = np.repeat(np.arange(n), L)
    X = np.stack([c.ravel() for c in cols], 1)
    yy = np.log(np.maximum(y, 1e-300)).ravel()
    ok = np.isfinite(yy) & np.isfinite(X).all(1)
    if sel_layouts is not None:
        ok &= np.tile(np.isin(np.arange(L), sel_layouts), n)
    return X[ok], yy[ok], groups[ok]


def predict_block(Pv: Panel, Pt: Panel, name: str, res) -> dict:
    """REB:647-693: within-parent slopes of M0-M12 (+ auxiliary) from VALIDATION parents, test R^2 with parent-bootstrap intervals and
    model differences, the fixed-K variant (labelled post hoc by REB:666) and leave-one-family-out (U / C / L / G)."""
    F = _F()
    _selection_panel(Pv, "predict_block slopes")
    out = {}
    dv, dt = design(Pv, name), design(Pt, name)
    parts = {}
    for m in MODELS:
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
    # REB:666: added after the first look at the results, labelled post hoc: layouts of one K only, so the K term cannot carry the score
    fixed = {}
    for label, idx in K_SETS:
        for feat, col in (("q2", dv["M1"][1]), ("risk", dv["M2"][0])):
            Xv, yv, gv = stack([col], Pv.y[name], idx)
            beta = F.fit_within_parent(Xv, yv, gv)
            coln = dt["M1"][1] if feat == "q2" else dt["M2"][0]
            Xt, yt, gt = stack([coln], Pt.y[name], idx)
            r2, _, _ = F.within_parent_r2(Xt, yt, gt, beta)
            fixed["%s|%s" % (label, feat)] = {"slope": float(beta[0]), "test_r2": r2}
    out["fixed_K_post_hoc"] = fixed
    for f, idx in FAMILY_IDX.items():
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
            block[m] = {"r2": 1.0 - float(((d[ok] - dh[ok]) ** 2).sum()) / max(float((d[ok] ** 2).sum()), 1e-300),
                        "mean_error_log": float((d[ok] - dh[ok]).mean())}
        out["leave_%s" % f] = block
    return out


def concordance_block(P: Panel, name: str, res) -> dict:
    """REB:696-705: fixed-K concordance (no fit) of q2, h, p50, p90 and risk with the error, per parent, with parent intervals."""
    F = _F()
    out = {}
    y = P.y[name]
    risk = (P.f["post"] if name == "cov_fixed_noise" else P.f["post0"]) + P.f["tail"]
    for label, idx in K_SETS:
        for mname, meas in (("q2", P.f["q2"]), ("h", P.f["h"]), ("p50", P.f["p50"]), ("p90", P.f["p90"]), ("risk", risk)):
            c = F.concordance(meas[:, idx], y[:, idx])
            lo, hi = np.nanquantile(res.boot_mean(c), [0.025, 0.975])
            out["%s|%s" % (label, mname)] = {"mean": float(np.nanmean(c)), "ci95": [float(lo), float(hi)]}
    return out


def layout_means(P: Panel, name: str) -> dict:
    """REB:708-716: mean relative L2 per layout and the between-layout Spearman correlations with mean Q2 and mean risk (n = 7, no p:
    the F3 defect; info_fix.layout_means adds n and the exact p)."""
    from scipy.stats import spearmanr
    y = P.y[name]
    rel = np.sqrt(y / np.array([[max(P.norm2.get(s, 0.0), EPS ** 2)] for s in P.ids]))
    risk = (P.f["post"] if name == "cov_fixed_noise" else P.f["post0"]) + P.f["tail"]
    mean = np.nanmean(rel, axis=0)
    q = np.nanmean(P.f["q2"], axis=0)
    r = np.nanmean(risk, axis=0)
    return {"mean_relative_l2": dict(zip(LAYOUTS, mean.tolist())), "spearman_q2": float(spearmanr(q, mean)[0]),
            "spearman_risk": float(spearmanr(r, mean)[0])}


def within_layout(P: Panel, name: str) -> dict:
    """REB:719-739: across parents of one layout and regime (more than 10 finite parents), Spearman of Q2 and of the noiseless risk
    with the relative squared error, averaged over regimes."""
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
    """REB:742-755: per layout, mean geometry and risks, and the achieved eligible-region SSE of the linear estimators over the
    predicted risk + tail (held-out PDE records; not a check against draws from the prior)."""
    out = {}
    for j, v in enumerate(LAYOUTS):
        tail = float(np.nanmean(P.f["tail"][:, j]))
        rec = {"K": float(np.nanmean(P.f["K"][:, j])), "q2": float(np.nanmean(P.f["q2"][:, j])), "fill_distance_max": float(np.nanmean(P.f["h"][:, j])),
               "prior_risk": float(np.nanmean(P.f["prior"][:, j])), "tail": tail, "posterior_risk_noise": float(np.nanmean(P.f["post"][:, j])),
               "posterior_risk_noiseless": float(np.nanmean(P.f["post0"][:, j])),
               "information_fraction_noise": float(1 - np.nanmean(P.f["post"][:, j]) / np.nanmean(P.f["prior"][:, j])),
               "information_fraction_noiseless": float(1 - np.nanmean(P.f["post0"][:, j]) / np.nanmean(P.f["prior"][:, j]))}
        rec.update({name: float(np.nanmean(P.f[key][:, j])) for name, key in (("nearest_distance_p50", "p50"), ("nearest_distance_p90", "p90"),
                                                                             ("q2_with_boundary", "q2b"), ("fill_distance_max_with_boundary", "hb"))})
        for name, risk in (("cov_fixed_noise", rec["posterior_risk_noise"]), ("cov_pinv", rec["posterior_risk_noiseless"]),
                           ("cov_oct", rec["posterior_risk_noiseless"])):
            if name in P.classical_eval:
                e = float(np.nanmean(P.classical_eval[name][:, j]))
                rec["sse_%s" % name] = e
                rec["sse_over_risk_%s" % name] = e / max(risk + tail, 1e-300)
        out[v] = rec
    return out


# ---------------------------------------------------------------------------------------------------------------- INFO-MONO
def mono_analysis(rowsA: Sequence[Mapping[str, str]], rowsB: Sequence[Mapping[str, str]], *, neural: Mapping[str, Sequence[Sequence[Mapping]]] | None = None,
                  checks: Any = None, res_seed: int = 0, nested: Sequence[int] = NESTED, reps: Sequence[int] = REPS) -> dict:
    """REB:758-816 on rows: the INFO-MONO curves (Q2, h, information fractions), per-model mean relative L2 per K and the per-step mean
    change of log SSE with parent intervals (B 2000, seed ``res_seed``, regime strata). ``neural`` = {run base: [rows of each formal
    seed]} (a model enters only with all three seeds); ``checks`` = the stored chain checks (mono_<pde>_<ell>.json)."""
    from ...revision.stats import ParentResamples
    nested, reps = tuple(nested), tuple(reps)
    ids = sorted({r["sample_id"] for r in rowsA})
    pos = {s: n for n, s in enumerate(ids)}
    regimes = {r["sample_id"]: r["regime"] for r in rowsA}
    res = ParentResamples(ids, regimes, boot=BOOT, seed=res_seed)
    shape = (len(ids), len(reps), len(nested))
    kpos = {"U%d" % k: j for j, k in enumerate(nested)}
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
    for r in rowsB:
        bymethod[r["method"]].append(r)
    for name, rows in bymethod.items():
        errs[name], rels[name] = add(name, rows)
    for base, per_seed_rows in (neural or {}).items():
        ps, pr = [], []
        for rows in per_seed_rows:
            a, b = add(base, rows)
            ps.append(a)
            pr.append(b)
        if len(ps) == len(FORMAL_SEEDS):
            errs[base], rels[base] = np.nanmean(ps, axis=0), np.nanmean(pr, axis=0)
    rep = {"curve": {"K": list(nested)}, "models": {}, "failures": dict(fails)}
    for k in ("q2", "h", "I_noise", "I_noiseless"):
        rep["curve"][k] = np.nanmean(fields[k], axis=(0, 1)).tolist()
    for name in errs:
        m = {"mean_relative_l2": np.nanmean(rels[name], axis=(0, 1)).tolist(), "steps": {}}
        logsse = np.log(np.maximum(errs[name], 1e-300))
        for j in range(len(nested) - 1):
            d = np.nanmean(logsse[:, :, j + 1] - logsse[:, :, j], axis=1)  # per parent, over reps
            dall = logsse[:, :, j + 1] - logsse[:, :, j]
            lo, hi = np.nanquantile(res.boot_mean(d), [0.025, 0.975])
            rose = fields["I_noise"][:, :, j + 1] >= fields["I_noise"][:, :, j]
            m["steps"]["%d->%d" % (nested[j], nested[j + 1])] = {"mean_log_sse_change": float(np.nanmean(d)), "ci95": [float(lo), float(hi)],
                                                               "share_of_chains_improved": float(np.nanmean(dall < 0)),
                                                               "information_rose_share": float(np.nanmean(rose))}
        m["best_K"] = nested[int(np.nanargmin(m["mean_relative_l2"]))]
        m["steps_with_resolved_worsening"] = [k for k, v in m["steps"].items() if v["ci95"][0] > 0]
        rep["models"][name] = m
    rep["checks"] = checks
    return rep


def mono_analysis_files(root: str | Path, pde: str, ell: str, res_seed: int = 0) -> dict:
    """REB:758-816 reading ``mono_tableA`` / ``mono_tableB``, the INFO-MONO replays ``neural/mono__<run>__s<seed>.csv.gz`` of the
    MONO_MODELS of the slice and ``mono_<pde>_<ell>.json`` (its ``checks``) of a REV-INFO-EXT result directory."""
    root = Path(root)
    neural = {}
    for base in MONO_MODELS[(pde, ell)]:
        rows = [read_table(root / "neural" / ("mono__%s__s%d.csv.gz" % (base, s))) for s in FORMAL_SEEDS
                if (root / "neural" / ("mono__%s__s%d.csv.gz" % (base, s))).exists()]
        if rows:
            neural[base] = rows
    checks = json.loads((root / ("mono_%s_%s.json" % (pde, ell))).read_text())["checks"]
    return mono_analysis(read_table(table_path(root, "mono_A", pde, ell)), read_table(table_path(root, "mono_B", pde, ell)), neural=neural,
                         checks=checks, res_seed=res_seed)


def neural_agreement(root: str | Path, oct_runs: Mapping) -> dict:
    """REB:819-836: replayed U256 / U1024 rep 0 on the INFO-MONO parents against the stored per-record errors of the same checkpoints
    (max relative difference and the number compared)."""
    worst = {}
    for p in glob.glob(str(Path(root) / "neural" / "mono__*.csv.gz")):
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


# ---------------------------------------------------------------------------------------------------------------- INFO-TRAIN
def break_even_weight(e_v: Mapping[str, float], e_m: Mapping[str, float], w: str):
    """REB:439-446 (labelled post hoc): the deployment weight on destination w (the rest split equally) above which model v has a lower
    risk than model m; None: never; 0.0: at every weight."""
    rest = [x for x in e_v if x != w]
    a = e_v[w] - e_m[w]
    b = sum(e_v[x] - e_m[x] for x in rest) / len(rest)
    if a >= 0:
        return None
    return 0.0 if b <= 0 else b / (b - a)


def deploy_block(per: Mapping[tuple, Mapping[str, Mapping[str, float]]], protos: Sequence[str], regimes: Mapping[str, str], *,
                 seeds: Sequence[int] = FORMAL_SEEDS, rows: list | None = None, head: Sequence[Any] = ()) -> tuple[dict, list]:
    """REB:479-505 (= rex/info_fix.py:1059-1086): R_deploy(v) = mean over the destinations of E(v, w) with equal weights, per formal
    seed; paired parent bootstrap of the seed-mean records between every pair of protocols (B 2000, seed 0, regime strata); ranking
    and the best protocol under the skewed weights (0.5 / 0.25 / 0.25). ``rows`` receives the per-seed rows (head + protocol, seed,
    E per destination, R). Returns (block, population ids). Record means sum in the order of deploy_risk (a set, as in the campaign)."""
    from ...revision.stats import ParentResamples, paired_difference
    from .deploy import deploy_risk
    seeds = _formal(seeds)
    rows = [] if rows is None else rows
    pi = {w: 1.0 / len(DESTINATIONS) for w in DESTINATIONS}
    by, paired, mean_rec = {}, {}, {}
    for p in protos:
        vals, seed_rec = [], []
        for s in seeds:
            r = deploy_risk(per[(p, s)], pi)
            seed_rec.append(r)
            v = float(np.mean(list(r.values())))
            vals.append(v)
            rows.append(list(head) + [p, s] + [float(np.mean(list(per[(p, s)][w].values()))) for w in DESTINATIONS] + [v])
        ids = sorted(set.intersection(*[set(r) for r in seed_rec]))
        mean_rec[p] = {i: float(np.mean([r[i] for r in seed_rec])) for i in ids}
        by[p] = {"R_deploy_per_seed": vals, "R_deploy_mean": float(np.mean(vals)), "R_deploy_sd": float(np.std(vals, ddof=1)),
                 "per_destination_mean": {w: float(np.mean([np.mean(list(per[(p, s)][w].values())) for s in seeds])) for w in DESTINATIONS}}
    ids = sorted(set.intersection(*[set(mean_rec[p]) for p in protos]))
    res = ParentResamples(ids, regimes, boot=BOOT, seed=BOOT_SEED)
    for i, p1 in enumerate(protos):
        for p2 in protos[i + 1:]:
            paired["%s minus %s" % (p1, p2)] = paired_difference(res, res.vector(mean_rec[p1]), res.vector(mean_rec[p2]))
    sens = {}
    for w in DESTINATIONS:
        wt = {x: (0.5 if x == w else 0.25) for x in DESTINATIONS}
        sens["heavier_%s" % w] = sorted(protos, key=lambda p: float(np.mean([np.mean(list(deploy_risk(per[(p, s)], wt).values())) for s in seeds])))[0]
    return {"by_protocol": by, "paired": paired, "ranking": sorted(protos, key=lambda p: by[p]["R_deploy_mean"]), "best_under_skewed_weights": sens}, ids


def train_deploy(oct_runs: Mapping, tables_a: Mapping[tuple[str, str], Sequence[Mapping[str, str]]], *, slices: Sequence = SLICES,
                 families: Sequence[tuple[str, str]] = TRAIN_FAMILIES, seeds: Sequence[int] = FORMAL_SEEDS) -> tuple[dict, list]:
    """REB:449-509 (step_train): INFO-TRAIN from stored per-record errors (nothing trained or replayed). Run ids use the METHOD name,
    so the stored Senseiver runs (token 'senseiver') are not found: the F5 defect, reproduced (info_fix.i2_matrices repairs it).
    ``tables_a`` = {(pde, ell): rows of table A, test part} (mean Q2 of the training layouts, regimes); a missing table is allowed."""
    seeds = _formal(seeds)
    rows, rep = [], {}
    for pde, ell, label in slices:
        cover = defaultdict(list)
        regimes = {}
        for r in tables_a.get((pde, ell)) or ():
            cover[r["protocol"]].append(float(r["q2"]))
            regimes[r["sample_id"]] = r["regime"]
        q2 = {k: float(np.mean(v)) for k, v in cover.items()}
        for cohort, method in families:
            per = {}
            for proto in PROTOCOLS:
                for s in seeds:
                    run = "%s__%s__%s__%s__%s__s%d" % (cohort, pde, ell, method, proto, s)
                    t = oct_runs.get(run)
                    if t and all(("%s__rep0" % w) in t for w in DESTINATIONS):
                        per[(proto, s)] = {w: t["%s__rep0" % w] for w in DESTINATIONS}
            protos = [p for p in PROTOCOLS if all((p, s) in per for s in seeds)]
            if len(protos) < 2:
                continue
            key = "%s|%s|%s" % (label, cohort, method)
            block = {"protocols": protos, "complete_matrix": len(protos) == len(PROTOCOLS), "mean_q2_of_training_layout": {p: q2.get(p) for p in protos if p in q2}}
            b, _ = deploy_block(per, protos, regimes, seeds=seeds, rows=rows, head=[label, cohort, method])
            block.update(b)
            rep[key] = block
    return rep, rows


# ---------------------------------------------------------------------------------------------------------------- analysis
def analyze(root: str | Path, *, oct_runs: Mapping | None = None, slices: Sequence = SLICES, mono_slices: Sequence = MONO_SLICES) -> dict:
    """REB:839-891 (step_analyze) without figures, LaTeX or written files: per slice with a test table A, the validation and test
    panels, the stored neural test targets (``oct_runs``, read with :func:`read_oct`), the val7 validation targets, calibration,
    concordance, layout means, within-layout correlations and, for targets with validation errors, the prediction block; then
    INFO-MONO, the replay agreement and the stored INFO-TRAIN record. Returns {"analysis": finite_json(rep) (= REB analysis.json),
    "summary_geo_cov": rows, "summary_fixed_k": rows, "nonfinite": counts per target, "labels"}."""
    from ...revision.stats import ParentResamples
    root = Path(root)
    oct_runs = {} if oct_runs is None else oct_runs
    rep = {"slices": {}}
    rows, nonfinite = [], {}
    for pde, ell, label in slices:
        if not table_path(root, "A", pde, ell, "test").exists():
            continue
        Pv, Pt = build_panel_files(root, pde, ell, "validation"), build_panel_files(root, pde, ell, "test")
        add_neural_test(Pt, oct_runs, pde, ell)
        add_neural_val(Pv, root, pde, ell)
        res = ParentResamples(Pt.ids, Pt.regime, boot=BOOT, seed=BOOT_SEED)
        block = {"calibration_test": calibration(Pt), "calibration_validation": calibration(Pv), "targets": {}, "classical_failures": dict(Pt.failed)}
        for name in sorted(Pt.y):
            b = {"concordance": concordance_block(Pt, name, res), "layout": layout_means(Pt, name), "within_layout": within_layout(Pt, name)}
            if name in Pv.y:
                b["prediction"] = predict_block(Pv, Pt, name, res)
                pr = b["prediction"]
                rows.append([label, name, pr["M0"]["test_r2"], pr["M1"]["test_r2"], pr["M2"]["test_r2"], pr["M12"]["test_r2"], pr["M1_minus_M0"]["diff"],
                             *pr["M1_minus_M0"]["ci95"], pr["M2_minus_M1"]["diff"], *pr["M2_minus_M1"]["ci95"], b["concordance"]["K256|q2"]["mean"],
                             b["concordance"]["K256|risk"]["mean"], b["concordance"]["K1024|q2"]["mean"], b["concordance"]["K1024|risk"]["mean"],
                             b["layout"]["spearman_q2"], b["layout"]["spearman_risk"], pr["M12_minus_M1"]["diff"], *pr["M12_minus_M1"]["ci95"],
                             pr["M1_boundary"]["test_r2"], pr["M1_fill"]["test_r2"], pr["M1_p50"]["test_r2"], pr["M1_p90"]["test_r2"]])
            block["targets"][name] = b
        rep["slices"][label] = block
        nonfinite[label] = {"test": Pt.nonfinite(), "validation": Pv.nonfinite(), "test_population": Pt.population, "validation_population": Pv.population}
    fixed_rows = []
    for lab, block in rep["slices"].items():                                          # REB:864-871 (summary_fixed_k.csv)
        for name, b in block["targets"].items():
            for key, v in (b.get("prediction") or {}).get("fixed_K_post_hoc", {}).items():
                k, m = key.split("|")
                fixed_rows.append([lab, name, k, m, v["slope"], v["test_r2"]])
    rep["mono"] = {}
    for pde, ell, label in mono_slices:
        if (root / ("mono_%s_%s.json" % (pde, ell))).exists():
            rep["mono"][label] = mono_analysis_files(root, pde, ell)
    rep["neural_replay_agreement"] = neural_agreement(root, oct_runs)
    if (root / "train_deploy.json").exists():
        rep["train"] = json.loads((root / "train_deploy.json").read_text())
    return {"analysis": finite_json(rep), "summary_geo_cov": finite_json(rows), "summary_fixed_k": finite_json(fixed_rows),
            "nonfinite": nonfinite, "labels": LABELS}


SUMMARY_GEO_COV_HEADER = ["slice", "target", "r2_M0", "r2_M1", "r2_M2", "r2_M12", "M1_minus_M0", "lo", "hi", "M2_minus_M1", "lo2", "hi2",
                          "concord_K256_q2", "concord_K256_risk", "concord_K1024_q2", "concord_K1024_risk", "spearman_layout_q2",
                          "spearman_layout_risk", "M12_minus_M1", "lo3", "hi3", "r2_M1_boundary", "r2_M1_fill", "r2_M1_p50", "r2_M1_p90"]  # REB:874


# ---------------------------------------------------------------------------------------------------------------- entry
def _npz_records(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {"ids": [str(i) for i in z["ids"]], "parents": [str(i) for i in z["parents"]], "regimes": [str(i) for i in z["regimes"]],
                "X": np.asarray(z["X"], dtype=np.float64)}


def run(config: Mapping[str, Any]) -> dict[str, Any]:
    """Analysis entry (key ``info_ext``); config["step"]:
      "tables"   table A / B rows (REB step_slice; with "mono": the INFO-MONO rows of REB step_mono) of the records in config["records"]
                 (npz: ids, parents, regimes, X float64 (N, d)); prior from config["prior"] (a stored basis npz) or fitted on
                 config["train"] (npz with X; training split only); "pde", "ell", "part", "repo" (repository holding
                 results/revision_october for the October validation selection), "layouts"; "out_tables" (a NEW directory) writes
                 the csv.gz tables instead of returning the rows; "mono": {"reps": [...], "nested": [...]}
      "analyze"  REB step_analyze on a result directory: {"root", "per_record": [v2eval7 csv.gz paths]}
      "mono"     REB mono_analysis: {"root", "pde", "ell"}
      "train"    REB step_train: {"root" (test tables A), "per_record": [...]}
      "read"     stored files of a result directory: {"root"} and, with "pde", "ell", "part", "kind", one table summary"""
    step = config.get("step", "analyze")
    out: dict[str, Any] = {"analysis": "info_ext", "step": step, "labels": LABELS, "sources": SOURCES}
    if step == "tables":
        pde, ell, part = config["pde"], config["ell"], config.get("part", "test")
        prior = load_prior(config["prior"]) if config.get("prior") else fit_prior(_npz_records(config["train"])["X"], int(config.get("rank", RANK)))
        g = slice_context(pde, ell, prior, selection=classical_selection(dataset_id(pde, ell), config.get("repo")))
        recs = _npz_records(config["records"])
        out["slice"] = finite_json(slice_record(g))
        if config.get("numeric_checks"):                                              # REB:228 (validation parents [:4])
            out["numeric_checks"] = numeric_checks(g["U"], g["lam"], pde, recs["parents"][:4], (float(g["lam"].sum()) / g["U"].shape[0]) ** 0.5)
        if config.get("mono"):                                                        # REB:303-331 (step_mono), serial
            mono = config["mono"]
            keep = (_F().select_parents(recs["ids"], recs["parents"], recs["regimes"], g["ds"]) if mono.get("select", True)
                    else list(range(len(recs["ids"]))))                               # REB:312: 100 per regime by identity
            ra, rb, viols = [], [], []
            for n in keep:
                for rep in mono.get("reps", REPS):
                    a, b, v = mono_rows(g, recs["ids"][n], recs["parents"][n], recs["regimes"][n], recs["X"][n], int(rep),
                                        nested=tuple(mono.get("nested", NESTED)))
                    ra += a
                    rb += b
                    viols.append(v)
            sort_mono_rows(ra, rb)
            out["checks"] = merge_mono_checks(viols)
            block = {"records": len(keep), "parents": [recs["parents"][n] for n in keep], "sample_ids": [recs["ids"][n] for n in keep],
                     "regime_counts": {r: sum(recs["regimes"][n] == r for n in keep) for r in sorted(set(recs["regimes"]))}}
        else:
            tab = slice_tables(g, part, recs, layouts=tuple(config.get("layouts", LAYOUTS)))
            ra, rb, block = tab["rows_a"], tab["rows_b"], tab["block"]
        out["block"] = finite_json(block)
        if config.get("out_tables"):
            d = Path(config["out_tables"])
            if d.exists() and any(d.iterdir()):
                raise FileExistsError(f"{d} is not empty; tables are written into a new directory")
            kind = ("mono_A", "mono_B") if config.get("mono") else ("A", "B")
            out["tables"] = {"A": str(table_path(d, kind[0], pde, ell, part)), "B": str(table_path(d, kind[1], pde, ell, part)),
                             "rows_a": write_csv_gz(table_path(d, kind[0], pde, ell, part), HEADER_A, ra),
                             "rows_b": write_csv_gz(table_path(d, kind[1], pde, ell, part), HEADER_B, rb)}
        else:
            out.update(header_a=HEADER_A, rows_a=finite_json(ra), header_b=HEADER_B, rows_b=finite_json(rb))
        return out
    if step == "analyze":
        missing: list = []
        oct_runs = read_oct(ANALYZE_PREFIXES, config.get("per_record") or (), missing=missing)
        out.update(analyze(config["root"], oct_runs=oct_runs))
        out["per_record_missing"] = missing
        return out
    if step == "mono":
        out["mono"] = finite_json(mono_analysis_files(config["root"], config["pde"], config["ell"]))
        return out
    if step == "train":
        missing = []
        oct_runs = read_oct(TRAIN_PREFIXES, config.get("per_record") or (), missing=missing)
        tables = {(p, e): read_table(table_path(config["root"], "A", p, e, "test")) for p, e, _ in SLICES
                  if table_path(config["root"], "A", p, e, "test").exists()}
        rep, rows = train_deploy(oct_runs, tables)
        out.update(train=finite_json(rep), rows=finite_json(rows), per_record_missing=missing,
                   header=["slice", "cohort", "method", "training_protocol", "seed", "E_U256", "E_C256", "E_L256", "R_deploy"])
        return out
    if step == "read":
        out["stored"] = read_info_ext(config["root"])
        if config.get("pde"):
            kind = config.get("kind", "A")
            out["table"] = summarize_table(read_table(table_path(config["root"], kind, config["pde"], config["ell"], config.get("part"))), kind)
        return out
    raise ValueError(f"unknown info_ext step {step!r}; steps: tables, analyze, mono, train, read")


__all__ = ["ANALYZE_PREFIXES", "BOOT", "BOOT_SEED", "DESTINATIONS", "EPS", "FAMILY_IDX", "FORMAL_SEEDS", "GRID", "HEADER_A", "HEADER_B", "K_SETS",
           "LABELS", "LAYOUTS", "METHOD_KEYS", "MODELS", "MONO_MODELS", "MONO_SLICES", "NESTED", "NOISE_REL", "OCT_FILES", "PROTOCOLS", "Panel",
           "RANK", "REPS", "SLICES", "SOURCES", "SUMMARY_GEO_COV_HEADER", "TRAIN_FAMILIES", "TRAIN_PREFIXES", "VAL_FAMILIES", "add_neural_test", "add_neural_val", "analyze", "break_even_weight",
           "build_panel", "build_panel_files", "calibration", "classical_rows", "classical_selection", "concordance_block",
           "covariance_variants", "dataset_id", "deploy_block", "design", "finite_json", "fit_prior", "fixed_layouts", "layout_means",
           "load_prior", "load_split", "merge_mono_checks", "mono_analysis", "mono_analysis_files", "mono_rows", "neural_agreement",
           "neural_table_rows", "numeric_checks", "predict_block", "read_info_ext", "read_oct", "read_table", "run", "save_prior", "score",
           "slice_context", "slice_record", "slice_rows", "slice_tables", "sort_mono_rows", "stack", "summarize_table", "table_a_row",
           "table_b_records", "table_path", "train_deploy", "within_layout", "write_csv_gz"]
