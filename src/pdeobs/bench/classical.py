"""Classical references of the October V2 campaign with their selection rules (components M08, M09, M10; semantics of
the T08 rules ``rule:gappy_rank_reg`` / ``rule:cov_reg_grid``), ported from the campaign code with the same arithmetic.

Sources (own code; constants, loop orders, exception handling and reductions copied verbatim; file:line of the local
copies <workspace>/PDE-OBS/experiments/supp-20261001/code and .../followup_2026/code):

  rev8k/v2classical.py:30-135   P3 (D-0039): VIEWS_DEV / VIEWS_TEST, records, pod_eig, latent, affine_from_latent, energy,
                                 summarize; :158-180 the H1 selection rule; :183-212 the test loop
  rev8k/v4classical.py:33-95    V4cls (D-0061): RANKS, COV_RANK, COV_REGS, cov_coeffs (K-space Cholesky), coverage,
                                 masked_sv, part_errors; :109-172 basis and the two selection rules; :175-243 the test loop
  rev8k/nclassical.py:32-113    N1 / N2: ridge_multi, multi_solve, cov_multi, gappy_multi, summ; :156-162 noise_vec;
                                 :166-333 run_n1 (cov_n1); :337-427 run_n2 (noise-aware); :742-790 run_n7 (confirmation)
  reb/analyze_information.py:137-166  INFO-EXT linear estimators cov_oct / cov_pinv / cov_fixed_noise and their score
  pdeobs.revision.classical      the H1 kernels (gappy_coeffs, interp, static / dynamic predictions, rel), used unchanged

Arithmetic (the phase-1 S5 lesson: reproduce the campaign operation by operation):
  * targets are held in float32, the V2 storage dtype, exactly as the campaign's ``records`` did; every fit, solve and
    error is float64 computed from them (``X[j].astype(np.float64)``); observed values ``Z`` are float64 upcasts;
  * the POD basis is ``pod_eig`` (LAPACK syevr of the Gram matrix, or the covariance accumulated with dsyrk over record
    chunks of 500 when there are more rows than cells, as for the Navier-Stokes frames 1-3), never the SVD and never
    ``pdeobs.revision.covariance.pod_basis``; P3 computes it at rank 128, V4cls static at 2,048, V4cls dynamic at 512;
  * each estimator keeps its own solve: V4cls ``cov_linear`` the K-space Cholesky of ``cov_coeffs``; N1 / N2 / N7
    ``cov_multi`` (eigendecomposition of the smaller system); the N2 test ``covp`` (eigh of S C S^T); INFO-EXT the
    whitened eigendecomposition of :class:`pdeobs.revision.information.Layout`;
  * a choice is the first minimum in candidate order (``min(dict, key=dict.get)`` / ``np.argmin``); a failed solve
    scores ``inf`` in the selection (P3 catches FloatingPointError, V4cls also LinAlgError) and is never dropped.

Populations: a basis is fitted on ``train`` (or ``dev_train``) records only; every selection reads ``validation`` /
``dev_val`` records only (:func:`pdeobs.bench.data.check_selection_population`); test, confirmation and ood records enter
the scorer only. The sealed confirmation set is never fitted on.

Note on stored results: v4_classical.json / p3_classical.json store per-record errors rounded to 7 decimals (N1 / N2 /
N7: 8); the runners return the unrounded values (``per_record_full``) and the campaign's rounded copy (``per_record``).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .data import check_selection_population

CONTRACT = "pdeobs.bench.classical/1 (ports of rev8k.v2classical / rev8k.v4classical / rev8k.nclassical; reb.analyze_information)"
STATIC = ("poisson", "darcy", "helmholtz")
FIT_POPULATIONS = ("train", "dev_train")

# rev8k/v2classical.py:30-32
VIEWS_DEV = ("U256", "C256", "L256")
VIEWS_TEST = ("U256", "C256", "L256", "U1024", "C1024", "L1024", "G256")
CHUNK = 500
# rev8k/v4classical.py:33-36
V4_RANKS = (16, 32, 64, 128, 256, 512)
COV_RANK = 2048
COV_REGS = (1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1)
PARTS = 4
# rev8k/nclassical.py:32-40
N1_RANKS = (32, 128, 512, 2048)
N_REGS_COV = (1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
N2_REGS_GAPPY = (0.0, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0)
N2_LEVELS = (0.001, 0.01, 0.05)
N2_VIEWS = ("U256", "C256", "L256", "U1024")
N_TEST_VIEWS = ("U256", "C256", "L256", "G256", "U1024", "C1024", "L1024")
N1_SAMPLE_SIZES = (1800, 5400, 9000)
N1_SAMPLE_RANK = 1024
N2_VAL_TAG = "n2_val_noise"
N2_TEST_TAG = "n2_test_noise"
# reb/analyze_information.py:36-37
INFO_NOISE_REL = 0.01
INFO_RANK = 2048
EPS = 1e-12

STATIC_NAMES = {"gappy": "gappy_pod_ridge", "cov": "cov_linear", "interp": "linear_interp_nearest_fallback", "mean": "train_mean"}
DYNAMIC_NAMES = {"gappy": "pod_affine_dynamics", "cov": "cov_affine_dynamics", "interp": "interp_persistence", "mean": "mean_future_trajectory"}

# The declared selection rules (what is chosen, on which population, the objective and the tie rule).
RULES: Mapping[str, Mapping[str, Any]] = {
    "rule:p3_gappy": {"grid": "pdeobs.revision.classical.RANKS x REGS = (16, 32, 64, 128) x (0, 1e-8, 1e-6, 1e-4, 1e-2)",
                      "objective": "mean relative L2 over the validation records of U256 / C256 / L256 (static: gappy_pod_ridge; "
                                   "dynamic: pod_affine_dynamics, frames 1-3 jointly)",
                      "tie_break": "first minimum, rank-major order", "failures": "FloatingPointError -> inf",
                      "population": "validation", "source": "rev8k/v2classical.py:158-180"},
    "rule:gappy_rank_reg": {"grid": "V4_RANKS x REGS = (16, ..., 512) x (0, 1e-8, 1e-6, 1e-4, 1e-2)",
                            "objective": "the P3 objective over the views of VIEWS_DEV that exist on the grid",
                            "tie_break": "first minimum, rank-major order", "failures": "FloatingPointError / LinAlgError -> inf",
                            "population": "validation", "source": "rev8k/v4classical.py:129-148"},
    "rule:cov_reg_grid": {"grid": "COV_REGS = (1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1); lam = reg * trace(S C S^T) / K; 2,048 modes (static), "
                                  "the selected gappy rank (dynamic: covariance u0 + the selected affine map)",
                          "objective": "mean validation relative L2 over the views of VIEWS_DEV that exist on the grid",
                          "tie_break": "first minimum", "failures": "FloatingPointError / LinAlgError -> inf",
                          "population": "validation", "source": "rev8k/v4classical.py:149-172"},
    "rule:n1_cov_reg": {"grid": "N_REGS_COV = (1e-10, ..., 1.0) per prior (eigenvalue / isotropic of equal trace) x rank in "
                                "(32, 128, 512, 2048), plus the untruncated empirical covariance",
                        "objective": "mean validation relative L2 over U256 / C256 / L256", "tie_break": "first minimum (np.argmin)",
                        "population": "validation", "source": "rev8k/nclassical.py:191-214"},
    "rule:n2_noise_aware": {"grid": "covariance N_REGS_COV; gappy N2_REGS_GAPPY at the clean (V4cls) rank",
                            "objective": "mean validation relative L2 over U256 / C256 / L256 with the n2_val_noise draw (one "
                                         "realization) at the level", "tie_break": "first minimum (np.argmin)",
                            "population": "validation", "source": "rev8k/nclassical.py:360-379"},
}


# ---------------------------------------------------------------------------------------------------------------- kernels
def rel(p, t) -> float:
    """pdeobs.revision.classical.rel (float64 relative L2, floor 1e-12)."""
    from ..revision.classical import rel as _rel
    return _rel(p, t)


def summarize(v) -> dict:
    """rev8k/v2classical.py:130-135: finite values only (n, mean, median, p95, max)."""
    v = np.asarray([x for x in v if np.isfinite(x)], dtype=np.float64)
    if not v.size:
        return {"n": 0}
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)), "p95": float(np.quantile(v, 0.95)),
            "max": float(v.max())}


def summ(v) -> dict:
    """rev8k/nclassical.py:107-113 (None and non-finite values left out)."""
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=np.float64)
    if not v.size:
        return {"n": 0}
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)), "p95": float(np.quantile(v, 0.95)),
            "max": float(v.max())}


def _rows(X, frames, a, b):
    """rev8k/v2classical.py:65-69."""
    if frames is None:
        return X[a:b].astype(np.float64)
    return X[a:b, frames].reshape(-1, X.shape[-1]).astype(np.float64)


def pod_eig(X, r_max, frames=None):
    """rev8k/v2classical.py:72-97: centred POD of the state rows in float64 via syevr of the smaller of X X^T / X^T X;
    (mean, modes (HW, r_max), all singular values). More rows than cells: the covariance is accumulated with dsyrk over
    record chunks of CHUNK records."""
    import scipy.linalg as sl
    from scipy.linalg.blas import dsyrk
    N, d = X.shape[0], X.shape[-1]
    per = 1 if frames is None else len(range(*frames.indices(X.shape[1])))
    mu = X.mean(0, dtype=np.float64) if frames is None else X[:, frames].mean(axis=(0, 1), dtype=np.float64)
    if N * per <= d:
        Xc = _rows(X, frames, 0, N) - mu
        w, V = sl.eigh(Xc @ Xc.T, overwrite_a=True, check_finite=False, driver="evr")     # ascending
        w, V = w[::-1].clip(min=0), V[:, ::-1]
        s = np.sqrt(w)
        U = (Xc.T @ V[:, :r_max]) / np.where(s[:r_max] > 0, s[:r_max], 1.0)
    else:
        Cv = np.zeros((d, d), order="F")
        for a in range(0, N, CHUNK):
            B = _rows(X, frames, a, a + CHUNK) - mu
            Cv = dsyrk(1.0, B.T, beta=1.0, c=Cv, trans=0, lower=0, overwrite_c=1)       # upper triangle of sum B^T B
        w, V = sl.eigh(Cv, lower=False, overwrite_a=True, check_finite=False, driver="evr")
        del Cv
        w, V = w[::-1].clip(min=0), V[:, ::-1]
        s = np.sqrt(w)
        U = np.ascontiguousarray(V[:, :r_max])
    return mu, U, s


def latent(X, mu, U):
    """rev8k/v2classical.py:100-106: (X[:, 1:4] - mu) @ U over record chunks."""
    out = np.empty((X.shape[0], 3, U.shape[1]))
    for a in range(0, X.shape[0], CHUNK):
        out[a:a + CHUNK] = (X[a:a + CHUNK, 1:4].astype(np.float64) - mu) @ U
    return out


def affine_from_latent(C, reg):
    """rev8k/v2classical.py:109-120: latent affine map c' = c W + b on the 1->2 and 2->3 transitions (b unregularised)."""
    P = np.concatenate([C[:, 0], C[:, 1]])
    Q = np.concatenate([C[:, 1], C[:, 2]])
    r = C.shape[-1]
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    lam = reg * float(np.einsum("ij,ij->", Pc, Pc)) / r if reg > 0 else 0.0
    Aug = np.vstack([Pc, np.sqrt(lam) * np.eye(r)]) if lam > 0 else Pc
    Rhs = np.vstack([Qc, np.zeros((r, r))]) if lam > 0 else Qc
    W, *_ = np.linalg.lstsq(Aug, Rhs, rcond=None)
    b = Q.mean(0) - P.mean(0) @ W
    return W, b


def energy(s) -> dict:
    """rev8k/v2classical.py:123-127 (data complexity from all singular values)."""
    e = np.cumsum(s ** 2) / max(float(np.sum(s ** 2)), 1e-300)
    return {"pod_r95": int(np.searchsorted(e, 0.95) + 1), "pod_r99": int(np.searchsorted(e, 0.99) + 1),
            "pod_r999": int(np.searchsorted(e, 0.999) + 1),
            "pod_energy_at": {str(k): float(e[k - 1]) for k in (1, 4, 16, 64, 128, 256) if k <= len(e)}}


def cov_coeffs(SU, lam_vec, b, reg):
    """rev8k/v4classical.py:39-51: c = L (SU)^T (SU L (SU)^T + lam I)^-1 b, lam = reg * trace(G) / K (K-space Cholesky)."""
    import scipy.linalg as sl
    A = SU * lam_vec
    G = A @ SU.T
    K = G.shape[0]
    lam = reg * float(np.trace(G)) / K
    G[np.diag_indices(K)] += lam
    w = sl.solve(G, b, assume_a="pos", check_finite=False)
    c = lam_vec * (SU.T @ w)
    if not np.all(np.isfinite(c)):
        raise FloatingPointError("non-finite covariance coefficients")
    return c


def coverage(m, n, periodic) -> dict:
    """rev8k/v4classical.py:54-72: nearest-sensor distance quantiles, row / column coverage, convex hull area fraction."""
    from scipy import ndimage
    mm = m.reshape(n, n)
    if periodic:
        big = np.tile(mm, (3, 3))
        d = ndimage.distance_transform_edt(~big)[n:2 * n, n:2 * n]
    else:
        d = ndimage.distance_transform_edt(~mm)
    hid = d[~mm]
    out = {"dist_p50": float(np.median(hid)) if hid.size else 0.0, "dist_p90": float(np.quantile(hid, 0.9)) if hid.size else 0.0,
           "dist_max": float(hid.max()) if hid.size else 0.0, "rows": float(mm.any(1).mean()), "cols": float(mm.any(0).mean())}
    pts = np.argwhere(mm)
    try:
        from scipy.spatial import ConvexHull
        out["hull_area"] = float(ConvexHull(pts).volume) / float((n - 1) ** 2)
    except Exception:                        # collinear / too few points (the campaign rule)
        out["hull_area"] = 0.0
    return out


def masked_sv(U, m, r) -> dict:
    """rev8k/v4classical.py:75-79."""
    s = np.linalg.svd(U[m, :r], compute_uv=False)
    eff = int(np.sum(s > 1e-8 * s[0])) if s.size else 0
    cond = float(s[0] / s[-1]) if s.size and s[-1] > 0 and int(m.sum()) >= r else float("inf")
    return {"eff_rank": eff, "cond": cond, "sv_first": float(s[0]) if s.size else 0.0, "sv_last": float(s[-1]) if s.size else 0.0}


def part_errors(p, t, m, n) -> list:
    """rev8k/v4classical.py:82-95: relative hidden-cell error per block of a fixed PARTS x PARTS partition."""
    e = (p - t).reshape(n, n)
    tt = t.reshape(n, n)
    hid = ~m.reshape(n, n)
    b = n // PARTS
    out = []
    for i in range(PARTS):
        for j in range(PARTS):
            h = hid[i * b:(i + 1) * b, j * b:(j + 1) * b]
            num = float(np.sum(e[i * b:(i + 1) * b, j * b:(j + 1) * b][h] ** 2))
            den = float(np.sum(tt[i * b:(i + 1) * b, j * b:(j + 1) * b][h] ** 2))
            out.append(np.sqrt(num / den) if den > 0 else float("nan"))
    return out


def _psd_eig(G):
    """rev8k/nclassical.py:45-49."""
    import scipy.linalg as sl
    e, Q = sl.eigh(G, check_finite=False)
    return np.clip(e, 0.0, None), Q


def _apply(e, Q, qb, lam):
    """rev8k/nclassical.py:52-58: Q (Q^T b) / (e + lam); lam = 0: pseudo-inverse on the numerically non-zero eigenvalues."""
    if lam > 0:
        return Q @ (qb / (e + lam))
    keep = e > 1e-12 * max(float(e.max()), 1e-300)
    return Q @ np.where(keep, qb / np.where(keep, e, 1.0), 0.0)


def ridge_multi(A, b, lams) -> list:
    """rev8k/nclassical.py:61-72: argmin ||A c - b||^2 + lam ||c||^2 for every lam through the smaller symmetric system."""
    K, r = A.shape
    if r <= K:
        e, Q = _psd_eig(A.T @ A)
        qb = Q.T @ (A.T @ b)
        return [_apply(e, Q, qb, lam) for lam in lams]
    e, Q = _psd_eig(A @ A.T)
    qb = Q.T @ b
    return [A.T @ _apply(e, Q, qb, lam) for lam in lams]


def multi_solve(G0, b, regs):
    """rev8k/nclassical.py:75-81: w = (G0 + lam I)^-1 b, lam = reg * trace(G0) / K, every reg."""
    e, Q = _psd_eig(G0)
    t = float(np.trace(G0)) / G0.shape[0]
    qb = Q.T @ b
    return [_apply(e, Q, qb, reg * t) for reg in regs], t, e


def cov_multi(SU, w, b, regs) -> list:
    """rev8k/nclassical.py:84-91: covariance-weighted latent mean c = W^1/2 ridge(SU W^1/2, b, lam), every reg."""
    sw = np.sqrt(w)
    B = SU * sw
    t = float(np.einsum("ij,ij->", B, B)) / SU.shape[0]
    return [sw * c for c in ridge_multi(B, b, [reg * t for reg in regs])]


def gappy_multi(A, b, regs) -> list:
    """rev8k/nclassical.py:94-99: ridge gappy POD coefficients, lam = reg * trace(A^T A) / r, every reg."""
    t = float(np.einsum("ij,ij->", A, A)) / A.shape[1]
    return ridge_multi(A, b, [reg * t for reg in regs])


def covp_factory(mu, U, lam, m) -> Callable[[np.ndarray, float], np.ndarray]:
    """The N2 test-time covariance solve of one record (rev8k/nclassical.py:389-400): eigh of G0 = S C S^T once per record,
    then covp(z, reg) = mu + U (lam * (S U)^T Q (Q^T (z - mu_m)) / (e + reg * trace(G0) / K)) for every input and reg."""
    from scipy.linalg import eigh
    SU = U[m]
    A = SU * lam
    G0 = A @ SU.T
    e, Q = eigh(G0, check_finite=False)
    e = np.clip(e, 0.0, None)
    tr = float(np.trace(G0)) / G0.shape[0]

    def covp(zz, reg):
        return mu + U @ (lam * (SU.T @ (Q @ ((Q.T @ (zz - mu[m])) / (e + reg * tr)))))
    return covp


def h64(*parts) -> int:
    """supp.data._h64 (pdeobs.bench.noise.h64)."""
    from .noise import h64 as _h
    return _h(*parts)


def noise_vec(pde, sid, view, level, rep, n, tag=N2_TEST_TAG) -> np.ndarray:
    """rev8k/nclassical.py:156-162: rng(_h64(tag, pde, sample id, view, float(level), int(rep))).standard_normal((n, 1))[:, 0]
    over the visible cells in row-major order (``tag`` n2_test_noise at test, n2_val_noise for the N2 validation draw)."""
    seed = h64(tag, pde, str(sid), view, float(level), int(rep))
    return np.random.default_rng(seed).standard_normal((int(n), 1))[:, 0]


# ---------------------------------------------------------------------------------------------------------------- data
@dataclass
class ClassicalRecords:
    """The campaign's ``records`` tuple of one split under one layout (rev8k/v2classical.py:39-62): ``X`` float32 targets
    (N, HW) or, for dynamic families, (N, 4, HW) = u0 and frames 1-3; ``M`` flat boolean masks; ``Z`` the observed values
    (of the target, or of u0) as float64; ids and regimes in the split order (sorted sample ids)."""

    X: np.ndarray
    M: list
    Z: list
    ids: list
    regimes: list
    view: str = ""
    rep: int = 0
    part: str = "test"
    dynamic: bool = False
    pde: str = ""
    dataset: str = ""
    parents: list = field(default_factory=list)
    receipt: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def side(self) -> int:
        return int(round(self.X.shape[-1] ** 0.5))

    @classmethod
    def from_arrays(cls, fields: np.ndarray, masks: np.ndarray, ids: Sequence[str], *, regimes: Sequence[str] | None = None,
                    dynamic: bool = False, part: str = "test", view: str = "", rep: int = 0, pde: str = "", dataset: str = "",
                    parents: Sequence[str] | None = None) -> "ClassicalRecords":
        """From arrays: static fields (N, H, W[, 1]), dynamic (N, 4, H, W[, 1]) (u0 then frames 1-3); masks (N, H, W) bool."""
        f = np.asarray(fields, dtype=np.float32)
        n = f.shape[0]
        X = f.reshape(n, 4, -1) if dynamic else f.reshape(n, -1)
        M, Z = [], []
        mk = np.asarray(masks)
        for i in range(n):
            m = np.asarray(mk[i], dtype=np.float64).reshape(-1).astype(bool)
            M.append(m)
            Z.append((X[i][0] if dynamic else X[i])[m].astype(np.float64))
        ids = [str(i) for i in ids]
        return cls(X=X, M=M, Z=Z, ids=ids, regimes=[str(r) for r in (regimes or ["all"] * n)], view=view, rep=int(rep), part=part,
                   dynamic=bool(dynamic), pde=pde, dataset=dataset, parents=[str(p) for p in (parents or ids)])


def records(recordset, view: str, *, rep: int = 0) -> ClassicalRecords:
    """rev8k/v2classical.py:39-62 (rep 0) / rev8k/nclassical.py:722-739 (rep q) on a bench V2 / RPB record set: the layout
    of ``view`` (``revision.data.apply_layout``, the masks of the October harness), targets as stored (float32), observed
    values as float64. The input fill of the record set is switched off while reading (classical references read the
    observed target values themselves)."""
    from ..revision.data import apply_layout
    ds = recordset.handle
    if ds is None or not hasattr(ds, "layout_fn"):
        raise TypeError("records() needs a V2 / RPB record set from bench.data.dataset")
    dynamic = recordset.pde not in STATIC
    apply_layout(ds, view, pde=recordset.pde, rep=int(rep))
    saved, ds.fill = ds.fill, None
    X, M, Z, ids, reg, parents = None, [], [], [], [], []
    try:
        for i in range(len(ds)):
            s = ds[i]
            if dynamic:
                row = np.concatenate([np.asarray(s["initial_state"], dtype=np.float32).reshape(1, -1),
                                      np.asarray(s["target"], dtype=np.float32).reshape(3, -1)])
            else:
                row = np.asarray(s["target"], dtype=np.float32).reshape(-1)
            if X is None:
                X = np.empty((len(ds),) + row.shape, dtype=np.float32)
            X[i] = row
            m = np.asarray(s["mask"], dtype=np.float64).reshape(-1).astype(bool)
            M.append(m)
            Z.append((row[0] if dynamic else row)[m].astype(np.float64))
            md = s["metadata"]
            ids.append(str(md.get("sample_id") or md.get("parent_id")))
            reg.append(str(md.get("regime")))
            parents.append(str(md.get("parent_id", md.get("sample_id"))))
    finally:
        ds.fill = saved
    return ClassicalRecords(X=X, M=M, Z=Z, ids=ids, regimes=reg, view=view, rep=int(rep), part=recordset.part, dynamic=dynamic,
                            pde=recordset.pde, dataset=recordset.key, parents=parents, receipt=dict(recordset.receipt))


def nested_subset(recordset, n_train: int):
    """The nested training subset N = 1,800 / 5,400 of supp.data.v2_split (supp/data.py:393-402): per regime the parents
    whose ordinal (``regime_sample_index``) is in ``pdeobs.revision.v2spec.nested_train(pde, regime, N / 3)``; the full
    9,000 parents for N = 9,000. Returns a new record set (training population only)."""
    from copy import copy
    from ..one_setting import subset_dataset
    from ..revision.contracts import ids_sha256
    from ..revision.v2spec import nested_train
    if recordset.part != "train":
        raise ValueError("nested training subsets are drawn from the training split only")
    ds = recordset.handle
    full = len(recordset)
    if int(n_train) >= full:
        return recordset
    per = int(n_train) // 3
    allowed = {g: set(nested_train(recordset.pde, g, per)) for g in sorted(set(recordset.regimes))}
    keep = [k for k, md in enumerate(ds.metadata) if int(md["regime_sample_index"]) in allowed[str(md["regime"])]]
    sub = copy(recordset)
    sub.handle = subset_dataset(ds, keep)
    sub.ids = [recordset.ids[k] for k in keep]
    sub.parent_ids = [recordset.parent_ids[k] for k in keep]
    sub.regimes = [recordset.regimes[k] for k in keep]
    sub.receipt = dict(recordset.receipt, records=len(keep), n_train=int(n_train), sample_ids_sha256=ids_sha256(sub.ids),
                       rule="pdeobs.revision.v2spec.nested_train per regime (supp/data.py:393-402)")
    return sub


def _check_fit(rec: ClassicalRecords) -> None:
    if rec.part not in FIT_POPULATIONS:
        raise ValueError(f"a classical basis is fitted on {FIT_POPULATIONS} only, not on {rec.part!r}")


def _check_select(dev: Mapping[str, ClassicalRecords]) -> None:
    if not dev:
        raise ValueError("selection needs validation records")
    for v, r in dev.items():
        check_selection_population(r.part)


# ---------------------------------------------------------------------------------------------------------------- fits
@dataclass
class ClassicalFit:
    """A POD basis of the training targets (static: the solution; dynamic: frames 1-3) with the eigenvalues
    lam = s^2 / (rows - 1), the latent affine maps of the dynamic families and the training means."""

    mu: np.ndarray
    U: np.ndarray
    s: np.ndarray
    lam: np.ndarray
    dynamic: bool
    rows: int
    r_max: int
    records: int
    mean_field: np.ndarray | None = None
    mean_future: np.ndarray | None = None
    affine: dict = field(default_factory=dict)
    complexity: dict = field(default_factory=dict)
    receipt: dict = field(default_factory=dict)

    @property
    def side(self) -> int:
        return int(round(self.U.shape[0] ** 0.5))


def fit(train: ClassicalRecords, r_max: int, *, affine_ranks: Sequence[int] = (), affine_regs: Sequence[float] = ()) -> ClassicalFit:
    """pod_eig of the training targets (frames 1-3 for dynamic families) at ``r_max``, lam_all = s^2 / max(rows - 1, 1)
    (rev8k/v4classical.py:111-113), the training means, and the latent affine maps W[(r, reg)] (rev8k/v2classical.py:152-157)."""
    _check_fit(train)
    Xtr = train.X
    dyn = train.dynamic
    mu, U, s = pod_eig(Xtr, int(r_max), frames=slice(1, 4) if dyn else None)
    rows = Xtr.shape[0] * (3 if dyn else 1)
    lam_all = (s ** 2) / max(rows - 1, 1)
    W = {}
    if dyn:
        for r in affine_ranks:
            Lr = latent(Xtr, mu, U[:, :r])
            for g in affine_regs:
                W[(int(r), float(g))] = affine_from_latent(Lr, g)
            del Lr
    return ClassicalFit(mu=mu, U=U, s=s, lam=lam_all, dynamic=dyn, rows=rows, r_max=int(r_max), records=int(Xtr.shape[0]),
                        mean_field=None if dyn else Xtr.mean(0, dtype=np.float64),
                        mean_future=Xtr[:, 1:4].mean(0, dtype=np.float64) if dyn else None, affine=W, complexity=energy(s),
                        receipt={"part": train.part, "records": int(Xtr.shape[0]), "dataset": train.dataset,
                                 "sample_ids_sha256": train.receipt.get("sample_ids_sha256")})


# ---------------------------------------------------------------------------------------------------------------- selection
def select_gappy(f: ClassicalFit, dev: Mapping[str, ClassicalRecords], *, ranks: Sequence[int], regs: Sequence[float],
                 catch: tuple = (FloatingPointError,)) -> dict:
    """The H1 / P3 / V4cls gappy POD rule (rev8k/v2classical.py:158-180, rev8k/v4classical.py:129-148): every (rank, reg)
    scored by the mean relative L2 over the views of ``dev`` (in their order) and their records; a solve raising one of
    ``catch`` scores inf; the first minimum in rank-major order wins."""
    from ..revision import classical as C
    _check_select(dev)
    scores = {}
    for r in ranks:
        for g in regs:
            errs = []
            for v in dev:
                R = dev[v]
                for j in range(len(R.X)):
                    try:
                        if f.dynamic:
                            Wr, br = f.affine[(int(r), float(g))]
                            p = C.predict_dynamic("pod_affine_dynamics", f.mu, f.U[:, :r], Wr, br, R.Z[j], R.M[j], g)
                            errs.append(C.rel(p, R.X[j][1:4].astype(np.float64)))
                        else:
                            p = f.mu + f.U[:, :r] @ C.gappy_coeffs(f.U[:, :r], f.mu, R.Z[j], R.M[j], g)
                            errs.append(C.rel(p, R.X[j].astype(np.float64)))
                    except catch:
                        errs.append(float("inf"))
            scores[f"{r}|{g}"] = float(np.mean(errs))
    best = min(scores, key=scores.get)
    return {"scores": scores, "rank": int(best.split("|")[0]), "reg": float(best.split("|")[1]), "ranks": [int(r) for r in ranks],
            "regs": [float(g) for g in regs], "views": list(dev), "population": [dev[v].part for v in dev][0],
            "validation_records": int(len(next(iter(dev.values()))))}


def select_cov(f: ClassicalFit, dev: Mapping[str, ClassicalRecords], *, gappy_rank: int, gappy_reg: float,
               regs: Sequence[float] = COV_REGS, cov_rank: int = COV_RANK) -> dict:
    """The V4cls covariance rule (rev8k/v4classical.py:149-172): static, 2,048 modes; dynamic, the covariance-weighted u0
    in the selected gappy rank's POD space propagated by the selected affine map; first minimum over ``regs``."""
    from ..revision import classical as C
    _check_select(dev)
    cr = int(gappy_rank) if f.dynamic else int(cov_rank)
    Uc, lc = f.U[:, :cr], f.lam[:cr]
    Ur = f.U[:, :int(gappy_rank)]
    cov_scores = {}
    for g in regs:
        errs = []
        for v in dev:
            R = dev[v]
            for j in range(len(R.X)):
                try:
                    c = cov_coeffs(Uc[R.M[j]], lc, R.Z[j] - f.mu[R.M[j]], g)
                    if f.dynamic:
                        Wr, br = f.affine[(int(gappy_rank), float(gappy_reg))]
                        out = []
                        for _ in range(3):
                            c = c @ Wr + br
                            out.append(f.mu + Ur @ c)
                        errs.append(C.rel(np.stack(out), R.X[j][1:4].astype(np.float64)))
                    else:
                        errs.append(C.rel(f.mu + Uc @ c, R.X[j].astype(np.float64)))
                except (FloatingPointError, np.linalg.LinAlgError):
                    errs.append(float("inf"))
        cov_scores[str(g)] = float(np.mean(errs))
    return {"scores": cov_scores, "reg": float(min(cov_scores, key=cov_scores.get)), "cov_rank": cr, "regs": [float(g) for g in regs],
            "views": list(dev), "population": [dev[v].part for v in dev][0]}


def select_cov_multi(mu, U, w, dev: Mapping[str, ClassicalRecords], *, regs: Sequence[float] = N_REGS_COV, noise=None) -> dict:
    """The N1 / N7 covariance rule (rev8k/nclassical.py:191-214, :763-770) for one prior ``w`` on the modes ``U``: mean
    validation relative L2 per reg through :func:`cov_multi`; first minimum (np.argmin). ``noise(view, j, record)``
    optionally returns the noisy observed values (the N2 rule)."""
    _check_select(dev)
    errs = [[] for _ in regs]
    for v in dev:
        R = dev[v]
        for j in range(len(R.X)):
            m, t = R.M[j], R.X[j].astype(np.float64)
            z = R.Z[j] if noise is None else noise(v, j, R)
            for i, c in enumerate(cov_multi(U[m], w, z - mu[m], regs)):
                errs[i].append(rel(mu + U @ c, t))
    means = [float(np.mean(e)) for e in errs]
    i = int(np.argmin(means))
    return {"scores": dict(zip([str(r) for r in regs], means)), "reg": float(regs[i]), "regs": [float(r) for r in regs],
            "views": list(dev), "population": [dev[v].part for v in dev][0]}


# ---------------------------------------------------------------------------------------------------------------- P3 / V4cls
def _test_view_loop(f: ClassicalFit, R: ClassicalRecords, *, rank: int, regv: float, cov_reg: float | None, cov_rank: int,
                    diagnostics: bool, kept: Sequence[str], round_to: int = 7) -> tuple:
    """The test loop of one view (rev8k/v2classical.py:194-212 without cov_reg; rev8k/v4classical.py:185-243 with it)."""
    from ..revision import classical as C
    n = f.side
    dyn = f.dynamic
    periodic = R.pde not in STATIC
    Ur = f.U[:, :rank]
    cr = rank if dyn else cov_rank
    Uc, lc = f.U[:, :cr], f.lam[:cr]
    Wb = f.affine[(int(rank), float(regv))] if dyn else (None, None)
    names = DYNAMIC_NAMES if dyn else STATIC_NAMES
    cov_name, gp_name = names["cov"], names["gappy"]
    v4 = cov_reg is not None
    raw, dcs, fb, sse, sse_mu = {}, {}, [], {}, 0.0
    cov_rec, parts = [], {gp_name: [], cov_name: []}
    for j in range(len(R.X)):
        if dyn:
            preds, fr = C.dynamic_predictions(R.Z[j], R.M[j], f.mu, Ur, Wb[0], Wb[1], regv, f.mean_future, shape=(n, n))
            truth = R.X[j][1:4].astype(np.float64)
        else:
            preds, fr = C.static_predictions(R.Z[j], R.M[j], f.mu, Ur, regv, f.mean_field, shape=(n, n))
            truth = R.X[j].astype(np.float64)
        if v4:
            try:
                c = cov_coeffs(Uc[R.M[j]], lc, R.Z[j] - f.mu[R.M[j]], cov_reg)
                if dyn:
                    out = []
                    for _ in range(3):
                        c = c @ Wb[0] + Wb[1]
                        out.append(f.mu + Ur @ c)
                    preds[cov_name] = np.stack(out)
                else:
                    preds[cov_name] = f.mu + Uc @ c
            except (FloatingPointError, np.linalg.LinAlgError):
                preds[cov_name] = np.full_like(truth, np.nan)
        fb.append(fr)
        if v4:
            ref = f.mean_future if dyn else f.mean_field
            sse_mu += float(np.sum((ref - truth) ** 2))
        for k, p in preds.items():
            if v4:
                ok = bool(np.all(np.isfinite(p)))
                raw.setdefault(k, []).append(C.rel(p, truth) if ok else float("inf"))
                sse[k] = sse.get(k, 0.0) + (float(np.sum((p - truth) ** 2)) if ok else float("inf"))
                dcs.setdefault(k, []).append(float("nan") if dyn else (C.rel(C.data_consistent(p, R.Z[j], R.M[j]), truth) if ok else float("inf")))
            else:
                raw.setdefault(k, []).append(C.rel(p, truth))
                dcs.setdefault(k, []).append(float("nan") if dyn else C.rel(C.data_consistent(p, R.Z[j], R.M[j]), truth))
        if v4 and diagnostics:
            for k in parts:
                p = preds[k]
                if np.all(np.isfinite(p)):
                    parts[k].append(np.mean([part_errors(p[h], truth[h], R.M[j], n) for h in range(3)], axis=0) if dyn
                                    else part_errors(p, truth, R.M[j], n))
            cg = coverage(R.M[j], n, periodic)
            cg.update({f"sv_r{rank}": masked_sv(Ur, R.M[j], rank), "sv_r512": masked_sv(f.U[:, :512], R.M[j], 512)})
            cov_rec.append(cg)
    if v4:
        view = {k: {"raw": summarize(raw[k]), "dc": summarize(dcs[k]),
                    "skill_mu": (1.0 - sse[k] / sse_mu) if sse_mu > 0 and np.isfinite(sse[k]) else None} for k in raw}
    else:
        view = {k: {"raw": summarize(raw[k]), "dc": summarize(dcs[k])} for k in raw}
    view["interp_fallback_fraction"] = summarize(fb)
    keep = list(kept) if kept else list(raw)
    rounded = {k: {"raw": [round(x, round_to) for x in raw[k]], "dc": [None if not np.isfinite(x) else round(x, round_to) for x in dcs[k]]}
               for k in keep}
    full = {k: {"raw": list(raw[k]), "dc": list(dcs[k])} for k in raw}
    diag = None
    if v4 and diagnostics:
        diag = {"coverage_mean": {k: float(np.mean([c[k] for c in cov_rec])) for k in ("dist_p50", "dist_p90", "dist_max", "rows", "cols",
                                                                                      "hull_area")},
                "masked_basis": {key: {"eff_rank_mean": float(np.mean([c[key]["eff_rank"] for c in cov_rec])),
                                       "cond_median": float(np.median([c[key]["cond"] for c in cov_rec]))}
                                 for key in (f"sv_r{rank}", "sv_r512")},
                "hidden_error_4x4": {k: (np.nanmean(np.asarray(vv), axis=0).round(6).tolist() if vv else None) for k, vv in parts.items()}}
        # the per-record coverage list with the campaign's rounding (rev8k/v4classical.py:240-242)
        rounded["coverage"] = [{k: (round(c[k], 4) if isinstance(c[k], float) else
                                    {kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in c[k].items()})
                                for k in c} for c in cov_rec]
    return view, rounded, full, diag


def run_p3(train: ClassicalRecords, dev: Mapping[str, ClassicalRecords], test_loader: Callable[[str], ClassicalRecords], *,
           test_views: Sequence[str] = VIEWS_TEST) -> dict:
    """P3 calibration (rev8k/v2classical.py:138-226): basis at rank max(RANKS) = 128; the H1 rule on ``dev`` (the
    validation records of U256 / C256 / L256); every method on the test views. ``test_loader(view)`` returns the test
    records of one view (``lambda v: records(test_set, v)``). Same output keys as p3_classical.json, plus the unrounded
    per-record errors."""
    from ..revision import classical as C
    t0 = time.time()
    f = fit(train, max(C.RANKS), affine_ranks=C.RANKS if train.dynamic else (), affine_regs=C.REGS)
    sel = select_gappy(f, {v: dev[v] for v in VIEWS_DEV}, ranks=C.RANKS, regs=C.REGS, catch=(FloatingPointError,))
    rank, regv = sel["rank"], sel["reg"]
    views, per_record, per_full, ids_ref = {}, {}, {}, None
    for v in test_views:
        R = test_loader(v)
        ids_ref = ids_ref or R.ids
        if R.ids != ids_ref:
            raise AssertionError("test record order changed between views")
        views[v], per_record[v], per_full[v], _ = _test_view_loop(f, R, rank=rank, regv=regv, cov_reg=None, cov_rank=COV_RANK,
                                                                  diagnostics=False, kept=())
    return {"contract": "pdeobs.rev8k.v1.classical/1 on rev8k-v2 data (D-0039), replayed by " + CONTRACT, "dynamic": f.dynamic,
            "complexity": f.complexity, "selection": {"scores": sel["scores"], "rank": rank, "reg": regv, "views": sel["views"],
                                                      "rule": "mean validation error over U256/C256/L256 (H1 rule)"},
            "rules": {"gappy": RULES["rule:p3_gappy"]}, "fit": f.receipt, "views": views, "test_ids": ids_ref, "per_record": per_record,
            "per_record_full": per_full, "seconds": round(time.time() - t0, 1)}


def run_v4cls(train: ClassicalRecords, dev: Mapping[str, ClassicalRecords], test_loader: Callable[[str], ClassicalRecords], *,
              grid: int | None = None, diagnostics: bool = False) -> dict:
    """V4cls (rev8k/v4classical.py:98-259): basis at rank max(RANKS) (dynamic) or max(max(RANKS), COV_RANK) (static); the
    gappy rule then the covariance rule on ``dev`` restricted to the views that exist on the grid; every method on the
    test views that exist on the grid. ``diagnostics`` adds the coverage, masked-basis and 4 x 4 hidden-error records
    (``diagnostics`` and ``per_record[view]["coverage"]``; the campaign always computed them; they enter no error). Same
    output keys as v4_classical.json."""
    from ..revision import classical as C
    from .suites import feasible_views
    t0 = time.time()
    dyn = train.dynamic
    n = int(grid) if grid else int(round(train.X.shape[-1] ** 0.5))
    rmax = max(V4_RANKS) if dyn else max(max(V4_RANKS), COV_RANK)
    f = fit(train, rmax, affine_ranks=V4_RANKS if dyn else (), affine_regs=C.REGS)
    dev_views, dev_skip = feasible_views(VIEWS_DEV, train.pde, n)
    test_views, test_skip = feasible_views(VIEWS_TEST, train.pde, n)
    dev_used = {v: dev[v] for v in dev_views}
    gsel = select_gappy(f, dev_used, ranks=V4_RANKS, regs=C.REGS, catch=(FloatingPointError, np.linalg.LinAlgError))
    rank, regv = gsel["rank"], gsel["reg"]
    csel = select_cov(f, dev_used, gappy_rank=rank, gappy_reg=regv)
    names = DYNAMIC_NAMES if dyn else STATIC_NAMES
    kept = (names["gappy"], names["cov"], names["interp"], names["mean"])
    views, per_record, per_full, diag, ids_ref = {}, {}, {}, {}, None
    for v in test_views:
        R = test_loader(v)
        ids_ref = ids_ref or R.ids
        if R.ids != ids_ref:
            raise AssertionError("test record order changed between views")
        views[v], per_record[v], per_full[v], d = _test_view_loop(f, R, rank=rank, regv=regv, cov_reg=csel["reg"], cov_rank=COV_RANK,
                                                                  diagnostics=diagnostics, kept=kept)
        if d is not None:
            diag[v] = d
    return {"contract": "pdeobs.rev8k.v4.classical/1 (V4-D, D-0061) on rev8k-v2 data, replayed by " + CONTRACT, "dynamic": dyn,
            "complexity": f.complexity,
            "selection": {"gappy": {"scores": gsel["scores"], "rank": rank, "reg": regv, "ranks": list(V4_RANKS), "regs": list(C.REGS)},
                          "cov": {"scores": csel["scores"], "reg": csel["reg"], "cov_rank": csel["cov_rank"], "regs": list(COV_REGS)},
                          "views": list(dev_views), "rule": "mean validation error over U256/C256/L256 (P3 rule; views absent on the grid skipped)",
                          "grid": n, "skipped_views": {"dev": dev_skip, "test": test_skip},
                          "underdetermined_rule": "r > K: ridge (reg > 0) or declared minimum-norm lstsq (reg = 0)"},
            "rules": {"gappy": RULES["rule:gappy_rank_reg"], "cov": RULES["rule:cov_reg_grid"]}, "fit": f.receipt, "views": views,
            "diagnostics": diag if diagnostics else None, "test_ids": ids_ref, "per_record": per_record, "per_record_full": per_full,
            "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------------------------------------------- N1 / N2 / N7
def eig_prior(lam, r) -> np.ndarray:
    """N1 eigenvalue prior of the leading r modes (rev8k/nclassical.py:189)."""
    return lam[:r]


def iso_prior(lam, r) -> np.ndarray:
    """N1 isotropic prior of equal trace: a_r * r = trace(Lambda_r) (rev8k/nclassical.py:190)."""
    return np.full(r, float(lam[:r].sum()) / r)


def n1_basis(train: ClassicalRecords) -> dict:
    """The N1 / N2 / N7 basis (rev8k/nclassical.py:179-183): pod_eig at 2,048 modes, lam of the retained modes only,
    centred training fields Xc (float64) for the untruncated covariance."""
    _check_fit(train)
    if train.dynamic:
        raise ValueError("N1 / N2 / N7 are static studies")
    N = train.X.shape[0]
    mu, U, s = pod_eig(train.X, 2048)
    lam = (s ** 2 / (N - 1))[:U.shape[1]]
    return {"mu": mu, "U": U, "s": s, "lam": lam, "N": N}


def run_n1(train: ClassicalRecords, dev: Mapping[str, ClassicalRecords], test_loader: Callable[[str], ClassicalRecords], *,
           v4_selection: Mapping[str, Any], subsets: Mapping[int, ClassicalRecords] | None = None,
           n2_tests: Mapping[str, ClassicalRecords] | None = None, checks: Mapping[str, ClassicalRecords] | None = None) -> dict:
    """N1 covariance re-check (rev8k/nclassical.py:166-333) and the method ``cov_n1`` (eigenvalue prior, 2,048 modes, reg
    from N_REGS_COV on validation). ``v4_selection`` is the V4cls selection of the slice ({"gappy": {"rank", "reg"}, "cov":
    {"reg"}}: a stored v4_classical.json "selection" or :func:`run_v4cls` output). ``subsets`` {1800: records, 5400: records}
    (nested training subsets, :func:`nested_subset`) and ``n2_tests`` {view: test records of N2_VIEWS} add the sample-size
    study; ``checks`` {"U256" | "C256" | "U1024": validation records} adds the 48-parent input-permission checks."""
    from ..revision import classical as C
    t0 = time.time()
    g_rank, g_reg = int(v4_selection["gappy"]["rank"]), float(v4_selection["gappy"]["reg"])
    c_reg = float(v4_selection["cov"]["reg"])
    b0 = n1_basis(train)
    mu, U, lam, N = b0["mu"], b0["U"], b0["lam"], b0["N"]
    Xc = train.X.astype(np.float64) - mu
    out = {"study": "n1", "contract": CONTRACT, "v4_selection": {"gappy_rank": g_rank, "gappy_reg": g_reg, "cov_reg": c_reg},
           "lambda_convention": "lam = reg * trace(S C S^T) / K (mean prior variance at the observed cells, field units squared)",
           "regs": list(N_REGS_COV), "ranks": list(N1_RANKS), "train_records": N, "rules": {"cov": RULES["rule:n1_cov_reg"]}, "seconds": {}}
    prior = {}
    for r in N1_RANKS:
        prior[("eig", r)] = eig_prior(lam, r)
        prior[("iso", r)] = iso_prior(lam, r)
    _check_select(dev)
    errs = {k: [[] for _ in N_REGS_COV] for k in list(prior) + [("full", 0)]}
    for v in VIEWS_DEV:
        R = dev[v]
        for j in range(len(R.X)):
            m, z, t = R.M[j], R.Z[j], R.X[j].astype(np.float64)
            b = z - mu[m]
            SU = U[m]
            for (kind, r), w in prior.items():
                for i, c in enumerate(cov_multi(SU[:, :r], w, b, N_REGS_COV)):
                    errs[(kind, r)][i].append(rel(mu + U[:, :r] @ c, t))
            Bm = Xc[:, m]
            ws, _, _ = multi_solve(Bm.T @ Bm / (N - 1), b, N_REGS_COV)
            for i, x in enumerate(ws):
                errs[("full", 0)][i].append(rel(mu + Xc.T @ (Bm @ x) / (N - 1), t))
    sel = {}
    out["validation"] = {}
    for k, ll in errs.items():
        means = [float(np.mean(e)) for e in ll]
        i = int(np.argmin(means))
        sel[k] = N_REGS_COV[i]
        out["validation"][f"{k[0]}{k[1] or ''}"] = {"scores": dict(zip([str(r) for r in N_REGS_COV], means)), "reg": N_REGS_COV[i]}
    out["cov_n1"] = {"prior": "eig2048", "reg": sel[("eig", 2048)], "estimator": "cov_multi (latent eigendecomposition)"}
    out["seconds"]["select"] = round(time.time() - t0, 1)
    if checks:
        out["checks"] = _n1_checks(mu, U, lam, c_reg, train.pde, checks)
    res, per = {}, {}
    proj = {r: [] for r in N1_RANKS}
    proj_full = []
    for v in N_TEST_VIEWS:
        R = test_loader(v)
        e = {f"{k[0]}{k[1] or ''}": [] for k in prior}
        e.update({"full": [], "reported_cov2048": [], "reported_gappy": []})
        for j in range(len(R.X)):
            m, z, t = R.M[j], R.Z[j], R.X[j].astype(np.float64)
            b = z - mu[m]
            SU = U[m]
            for (kind, r), w in prior.items():
                c = cov_multi(SU[:, :r], w, b, [sel[(kind, r)]])[0]
                e[f"{kind}{r}"].append(rel(mu + U[:, :r] @ c, t))
            Bm = Xc[:, m]
            x = multi_solve(Bm.T @ Bm / (N - 1), b, [sel[("full", 0)]])[0][0]
            e["full"].append(rel(mu + Xc.T @ (Bm @ x) / (N - 1), t))
            e["reported_cov2048"].append(rel(mu + U @ cov_coeffs(SU, lam, b, c_reg), t))
            e["reported_gappy"].append(rel(mu + U[:, :g_rank] @ C.gappy_coeffs(U[:, :g_rank], mu, z, m, g_reg), t))
            if v == "U256":
                d = t - mu
                for r in N1_RANKS:
                    proj[r].append(float(np.linalg.norm(d - U[:, :r] @ (U[:, :r].T @ d)) / max(np.linalg.norm(t), 1e-12)))
        if v == "U256":
            Qx, _ = np.linalg.qr(Xc.T, mode="reduced")
            for j in range(len(R.X)):
                d = R.X[j].astype(np.float64) - mu
                proj_full.append(float(np.linalg.norm(d - Qx @ (Qx.T @ d)) / max(np.linalg.norm(R.X[j]), 1e-12)))
            del Qx
        res[v] = {k: summ(vv) for k, vv in e.items()}
        per[v] = {k: [round(x, 8) for x in vv] for k, vv in e.items()}
        out.setdefault("per_record_full", {})[v] = {k: list(vv) for k, vv in e.items()}
        out.setdefault("test_ids", R.ids)
    out["test"] = res
    out["per_record"] = per
    out["projection_residual"] = {str(r): summ(proj[r]) for r in N1_RANKS}
    out["projection_residual"]["full_train_span"] = summ(proj_full)
    out["seconds"]["test"] = round(time.time() - t0, 1)
    if subsets:
        out["sample_size_rank1024"] = _n1_sample_size(mu, U, lam, dev, subsets, n2_tests or {})
    out["seconds"]["total"] = round(time.time() - t0, 1)
    return out


def _n1_checks(mu, U, lam, c_reg, pde, checks: Mapping[str, ClassicalRecords]) -> dict:
    """rev8k/nclassical.py:216-259: the reported K-space solve against its Woodbury form, the residual, the condition
    number and the input-permission checks on 16 validation parents per regime (identity-chosen, rng 20261012)."""
    import scipy.linalg as sl
    from ..revision.v2spec import ordered_parents
    chk = {"views": {}}
    for v in ("U256", "C256", "U1024"):
        R = checks[v]
        check_selection_population(R.part)
        Xv, Mv, Zv, reg = R.X, R.M, R.Z, R.regimes
        pick = []
        for g in ("low", "medium", "high"):
            idx = [i for i, r in enumerate(reg) if r == g]
            order = ordered_parents("n1_check", pde, g, range(len(idx)))[:16]
            pick += [idx[o] for o in order]
        rows = []
        rng = np.random.default_rng(20261012)
        for j in pick:
            m, z, t = Mv[j], Zv[j], Xv[j].astype(np.float64)
            b = z - mu[m]
            SU = U[m]
            c1 = cov_coeffs(SU, lam, b, c_reg)
            p1 = mu + U @ c1
            G = (SU * lam) @ SU.T
            K = G.shape[0]
            lamv = c_reg * float(np.trace(G)) / K
            Hm = np.diag(1.0 / lam) + SU.T @ SU / lamv
            c2 = sl.solve(Hm, SU.T @ b / lamv, assume_a="pos", check_finite=False)
            p2 = mu + U @ c2
            wsol = sl.solve(G + lamv * np.eye(K), b, assume_a="pos", check_finite=False)
            resid = float(np.linalg.norm((G + lamv * np.eye(K)) @ wsol - b) / max(np.linalg.norm(b), 1e-300))
            cond = float(np.linalg.cond(G + lamv * np.eye(K)))
            t_mod = t.copy()
            t_mod[~m] = rng.standard_normal(int((~m).sum())) * float(t.std())
            p_hid = mu + U @ cov_coeffs(SU, lam, t_mod[m] - mu[m], c_reg)
            perm = rng.permutation(int(m.sum()))
            p_perm = mu + U @ cov_coeffs(SU[perm], lam, b[perm], c_reg)
            j2 = pick[(pick.index(j) + 1) % len(pick)]
            z2 = Xv[j2].astype(np.float64)[m]
            a = 0.3
            p_mix = mu + U @ cov_coeffs(SU, lam, a * z + (1 - a) * z2 - mu[m], c_reg)
            p_z2 = mu + U @ cov_coeffs(SU, lam, z2 - mu[m], c_reg)
            rows.append({"woodbury_rel_diff": rel(p2, p1), "kspace_residual": resid, "cond": cond,
                         "hidden_cells_changed_rel_diff": rel(p_hid, p1), "sensor_order_rel_diff": rel(p_perm, p1),
                         "affine_rel_diff": rel(p_mix, a * p1 + (1 - a) * p_z2), "error": rel(p1, t)})
        chk["views"][v] = {k: {"max": float(max(r[k] for r in rows)), "median": float(np.median([r[k] for r in rows]))} for k in rows[0]}
        chk["views"][v]["n"] = len(rows)
    return chk


def _n1_sample_size(mu, U, lam, dev, subsets, n2_tests) -> dict:
    """rev8k/nclassical.py:304-331: covariance fitted on the nested 1,800 / 5,400 / 9,000 training subsets at rank 1,024,
    eigenvalue prior, reg on validation (N_REGS_COV), test means on N2_VIEWS."""
    ss = {}
    for n in N1_SAMPLE_SIZES:
        if n == 9000:
            mu_n, U_n, lam_n = mu, U[:, :N1_SAMPLE_RANK], lam[:N1_SAMPLE_RANK]
        else:
            Rn = subsets[n]
            _check_fit(Rn)
            mu_n, U_n, s_n = pod_eig(Rn.X, N1_SAMPLE_RANK)
            lam_n = (s_n ** 2 / (Rn.X.shape[0] - 1))[:U_n.shape[1]]
        scores = [[] for _ in N_REGS_COV]
        for v in VIEWS_DEV:
            R = dev[v]
            for j in range(len(R.X)):
                cs = cov_multi(U_n[R.M[j]], lam_n, R.Z[j] - mu_n[R.M[j]], N_REGS_COV)
                for i, c in enumerate(cs):
                    scores[i].append(rel(mu_n + U_n @ c, R.X[j].astype(np.float64)))
        means = [float(np.mean(x)) for x in scores]
        rg = N_REGS_COV[int(np.argmin(means))]
        ss[str(n)] = {"reg": rg, "validation": means, "test": {}}
        for v, R in n2_tests.items():
            ss[str(n)]["test"][v] = summ([rel(mu_n + U_n @ cov_multi(U_n[R.M[j]], lam_n, R.Z[j] - mu_n[R.M[j]], [rg])[0], R.X[j].astype(np.float64))
                                          for j in range(len(R.X))])
    return ss


def run_n2(train: ClassicalRecords, dev: Mapping[str, ClassicalRecords], test_loader: Callable[[str], ClassicalRecords], *,
           v4_selection: Mapping[str, Any], s_train: float) -> dict:
    """N2 observation noise (rev8k/nclassical.py:337-427): the clean-fixed policy (the V4cls settings) and the noise-aware
    policy (reg re-chosen on validation with the n2_val_noise draw, one realization, at each level; gappy keeps its clean
    rank); test: clean once, 3 levels x 3 realizations of the n2_test_noise draw. ``s_train`` is the frozen training scale
    of the slice (:func:`pdeobs.bench.noise.read_noise_scale`). The method ``cov_noise_aware`` is the covariance with the
    noise-aware reg of its level."""
    t0 = time.time()
    pde = train.pde
    g_rank, g_reg = int(v4_selection["gappy"]["rank"]), float(v4_selection["gappy"]["reg"])
    c_reg = float(v4_selection["cov"]["reg"])
    b0 = n1_basis(train)
    mu, U, lam = b0["mu"], b0["U"], b0["lam"]
    Ug = U[:, :g_rank]
    out = {"study": "n2", "contract": CONTRACT, "s_train": float(s_train), "levels": list(N2_LEVELS), "realizations": 3,
           "policies": {"clean_fixed": {"cov_reg": c_reg, "gappy_rank": g_rank, "gappy_reg": g_reg}},
           "noise": "N(0, (level*s_train)^2) on the visible values only; test draws = rev8k.evalsuite n2noise; validation draws "
                    "tagged n2_val_noise (one realization)", "rules": {"noise_aware": RULES["rule:n2_noise_aware"]}, "seconds": {}}
    _check_select(dev)
    aware = {}
    for lev in N2_LEVELS:
        sc_c = [[] for _ in N_REGS_COV]
        sc_g = [[] for _ in N2_REGS_GAPPY]
        for v in VIEWS_DEV:
            R = dev[v]
            for j in range(len(R.X)):
                m, t = R.M[j], R.X[j].astype(np.float64)
                zn = R.Z[j] + lev * s_train * noise_vec(pde, R.ids[j], v, lev, 0, m.sum(), tag=N2_VAL_TAG)
                b = zn - mu[m]
                for i, c in enumerate(cov_multi(U[m], lam, b, N_REGS_COV)):
                    sc_c[i].append(rel(mu + U @ c, t))
                for i, c in enumerate(gappy_multi(Ug[m], b, N2_REGS_GAPPY)):
                    sc_g[i].append(rel(mu + Ug @ c, t))
        mc, mg = [float(np.mean(x)) for x in sc_c], [float(np.mean(x)) for x in sc_g]
        aware[lev] = {"cov_reg": N_REGS_COV[int(np.argmin(mc))], "gappy_reg": N2_REGS_GAPPY[int(np.argmin(mg))], "cov_scores": mc,
                      "gappy_scores": mg}
    out["policies"]["noise_aware"] = {str(k): v for k, v in aware.items()}
    out["seconds"]["select"] = round(time.time() - t0, 1)
    res, per, full = {}, {}, {}
    for v in N2_VIEWS:
        R = test_loader(v)
        clean = {"cov": [], "gappy": []}
        cell = {}
        snr = {lev: [] for lev in N2_LEVELS}
        for j in range(len(R.X)):
            m, z, t = R.M[j], R.Z[j], R.X[j].astype(np.float64)
            covp = covp_factory(mu, U, lam, m)
            Ag = Ug[m]

            def gapp(zz, reg):
                return mu + Ug @ gappy_multi(Ag, zz - mu[m], [reg])[0]
            clean["cov"].append(rel(covp(z, c_reg), t))
            clean["gappy"].append(rel(gapp(z, g_reg), t))
            for lev in N2_LEVELS:
                for q in (0, 1, 2):
                    nv = lev * s_train * noise_vec(pde, R.ids[j], v, lev, q, m.sum())
                    zn = z + nv
                    if q == 0:
                        snr[lev].append(float(np.linalg.norm(z) / max(np.linalg.norm(nv), 1e-300)))
                    for name, val_ in (("cov_clean_fixed", covp(zn, c_reg)),
                                       ("cov_noise_aware", covp(zn, aware[lev]["cov_reg"])),
                                       ("gappy_clean_fixed", gapp(zn, g_reg)), ("gappy_noise_aware", gapp(zn, aware[lev]["gappy_reg"]))):
                        cell.setdefault((name, lev, q), []).append(rel(val_, t))
        res[v] = {"clean": {k: summ(x) for k, x in clean.items()}, "snr": {str(l): summ(x) for l, x in snr.items()}, "noisy": {}}
        per[v] = {"clean": {k: list(x) for k, x in clean.items()}}
        full[v] = {"clean": {k: list(x) for k, x in clean.items()}}
        for (name, lev, q), x in sorted(cell.items()):
            base = clean["cov" if name.startswith("cov") else "gappy"]
            d = [a - b for a, b in zip(x, base)]
            res[v]["noisy"][f"{name}|{lev}|q{q}"] = dict(summ(x), paired_change_mean=float(np.mean(d)), paired_change_median=float(np.median(d)))
            per[v][f"{name}|{lev}|q{q}"] = [round(a, 8) for a in x]
            full[v][f"{name}|{lev}|q{q}"] = list(x)
        out.setdefault("test_ids", R.ids)
    out["test"] = res
    out["per_record"] = per
    out["per_record_full"] = full
    out["seconds"]["total"] = round(time.time() - t0, 1)
    return out


def run_n7(train: ClassicalRecords, dev: Mapping[str, ClassicalRecords], confirm_loader: Callable[[str], ClassicalRecords], *,
           v4_selection: Mapping[str, Any], views: Sequence[str] = N_TEST_VIEWS) -> dict:
    """N7 static confirmation (rev8k/nclassical.py:742-790): cov_reported (V4cls reg, K-space solve), cov_n1 (reg
    re-selected on validation over N_REGS_COV, eigenvalue prior, 2,048 modes), gappy POD (V4cls rank / reg) and the
    training mean, scored once on the sealed confirmation parents (``confirm_loader(view)``; never fitted on)."""
    from ..revision import classical as C
    t0 = time.time()
    g_rank, g_reg = int(v4_selection["gappy"]["rank"]), float(v4_selection["gappy"]["reg"])
    c_reg = float(v4_selection["cov"]["reg"])
    b0 = n1_basis(train)
    mu, U, lam = b0["mu"], b0["U"], b0["lam"]
    mean_field = train.X.mean(0, dtype=np.float64)
    sel = select_cov_multi(mu, U, lam, {v: dev[v] for v in VIEWS_DEV}, regs=N_REGS_COV)
    reg_n1 = sel["reg"]
    out = {"study": "n7", "contract": CONTRACT, "population": "v2_confirm (600 parents, split confirm)",
           "settings": {"cov_reported_reg": c_reg, "cov_n1_reg": reg_n1, "cov_n1_validation": list(sel["scores"].values()),
                        "gappy_rank": g_rank, "gappy_reg": g_reg}, "views": {}}
    per = {}
    for v in views:
        R = confirm_loader(v)
        if R.part != "confirm":
            raise ValueError("run_n7 scores the confirmation population")
        e = {"cov_reported": [], "cov_n1": [], "gappy_pod_ridge": [], "train_mean": []}
        for j in range(len(R.X)):
            t = R.X[j].astype(np.float64)
            b = R.Z[j] - mu[R.M[j]]
            e["cov_reported"].append(rel(mu + U @ cov_coeffs(U[R.M[j]], lam, b, c_reg), t))
            e["cov_n1"].append(rel(mu + U @ cov_multi(U[R.M[j]], lam, b, [reg_n1])[0], t))
            e["gappy_pod_ridge"].append(rel(mu + U[:, :g_rank] @ C.gappy_coeffs(U[:, :g_rank], mu, R.Z[j], R.M[j], g_reg), t))
            e["train_mean"].append(rel(mean_field, t))
        out["views"][v] = {k: summ(x) for k, x in e.items()}
        per[v] = {"ids": R.ids, "regime": R.regimes, **{k: [round(a, 8) for a in x] for k, x in e.items()}}
        out.setdefault("per_record_full", {})[v] = {k: list(x) for k, x in e.items()}
    out["per_record"] = per
    out["seconds"] = round(time.time() - t0, 1)
    return out


# ---------------------------------------------------------------------------------------------------------------- INFO-EXT
def info_ext_s_train(X) -> float:
    """reb/analyze_information.py:92-93: sqrt(max(mean(X^2) - mean(X)^2, 0)) over every training value (float64)."""
    X = np.asarray(X, dtype=np.float64)
    mean = float(X.mean())
    return float(max((X * X).mean() - mean * mean, 0.0) ** 0.5)


def info_ext_predictions(layout, mu, U, z, *, reg_cov: float, sigma: float, eps_obs: np.ndarray) -> dict:
    """The three INFO-EXT linear estimators of one record (reb/analyze_information.py:158) through
    :class:`pdeobs.revision.information.Layout` (training covariance on the retained modes):
      cov_oct          ridge = reg_cov * trace(S C S^T) / K (the October rule, reg_cov validation-selected by V4cls)
      cov_pinv         the pseudoinverse limit (relative tolerance PINV_TOL)
      cov_fixed_noise  the posterior mean at the fixed noise sigma (0.01 s_train), on z + sigma * eps at the observed cells
    ``eps_obs`` = ``pdeobs.revision.information.noise_field(dataset id, parent, rep, cells)[mask]``."""
    return {"cov_oct": layout.predict(mu, U, z, reg_cov * layout.trace_sc() / max(layout.K, 1)),
            "cov_pinv": layout.predict(mu, U, z, None),
            "cov_fixed_noise": layout.predict(mu, U, z + sigma * eps_obs, sigma * sigma)}


def info_ext_score(pred, x, region) -> tuple:
    """reb/analyze_information.py:137-142: (relative L2, squared error, squared error on the region, status); a non-finite
    prediction is a counted numerical failure ("" values), never a finite poor score."""
    if not np.isfinite(pred).all():
        return ("", "", "", "numerical_failure")
    e = pred - x
    sse = float((e * e).sum())
    return (sse ** 0.5 / max(float(np.linalg.norm(x)), EPS), sse, float((e[region] ** 2).sum()), "ok")


def info_ext_rows(basis: Mapping[str, np.ndarray], x: np.ndarray, mask: np.ndarray, *, dataset_id: str, parent: str, rep: int,
                  reg_cov: float, s_train: float, region: np.ndarray, gappy: Mapping[str, Any] | None = None) -> dict:
    """Every INFO-EXT classical prediction of one record (reb/analyze_information.py:151-166): cov_oct, cov_pinv,
    cov_fixed_noise, interp, nearest (and gappy at the V4cls rank / reg), each with :func:`info_ext_score`. ``basis`` holds
    U, lam, mu of ``CovarianceReconstructor(rank=2048).fit`` on the training split (bench.analyses.info.basis); the noise
    field is the record's parent's (rev_info_noise); sigma = 0.01 x s_train (:func:`info_ext_s_train`)."""
    from ..revision.classical import gappy_coeffs, interp
    from ..revision.fill import nearest_fill
    from ..revision.information import Layout, noise_field
    U, lam, mu = basis["U"], basis["lam"], basis["mu"]
    grid = int(round(x.size ** 0.5))
    m = np.asarray(mask, dtype=bool).ravel()
    xx = np.asarray(x, dtype=np.float64).ravel()
    z = xx[m]
    sigma = INFO_NOISE_REL * float(s_train)
    eps = noise_field(dataset_id, parent, int(rep), xx.size)
    L = Layout(U, lam, np.flatnonzero(m))
    preds = info_ext_predictions(L, mu, U, z, reg_cov=float(reg_cov), sigma=sigma, eps_obs=eps[m])
    noise = {"cov_oct": 0.0, "cov_pinv": 0.0, "cov_fixed_noise": sigma}
    preds["interp"] = interp(z, m, (grid, grid))[0]
    preds["nearest"] = np.asarray(nearest_fill(xx.reshape(grid, grid), m.reshape(grid, grid), False), dtype=np.float64).ravel()
    if gappy is not None:
        r = int(gappy["rank"])
        preds["gappy"] = mu + U[:, :r] @ gappy_coeffs(U[:, :r], mu, z, m, float(gappy["reg"]))
    reg = np.asarray(region, dtype=bool).ravel()
    return {name: {"score": info_ext_score(p, xx, reg), "noise_std": noise.get(name, 0.0)} for name, p in preds.items()}


# ---------------------------------------------------------------------------------------------------------------- fitted references
METHODS = ("cov_linear", "gappy_pod_ridge", "cov_n1", "cov_noise_aware", "cov_affine_dynamics", "pod_affine_dynamics")


@dataclass
class FittedReference:
    """A classical reference fitted on training records with its validation-selected setting. ``predict(z, m)`` returns
    the float64 prediction from the observed values only (static (HW,), dynamic (3, HW)); :meth:`predictor` wraps it in
    the bench predictor convention (bench.predict stores float32 predictions: errors then differ from the float64
    campaign errors at the float32 rounding level, about 1e-7 relative; use the runners above for exact replays)."""

    name: str
    fit: ClassicalFit | None
    selection: dict
    rule: str
    basis: dict = field(default_factory=dict)

    def predict(self, z: np.ndarray, m: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        m = np.asarray(m, dtype=bool).reshape(-1)
        if self.name == "cov_linear":
            f = self.fit
            Uc, lc = f.U[:, :COV_RANK], f.lam[:COV_RANK]
            return f.mu + Uc @ cov_coeffs(Uc[m], lc, z - f.mu[m], self.selection["cov"]["reg"])
        if self.name == "cov_affine_dynamics":
            f = self.fit
            r, g = self.selection["gappy"]["rank"], self.selection["gappy"]["reg"]
            Ur, lc = f.U[:, :r], f.lam[:r]
            Wr, br = f.affine[(int(r), float(g))]
            c = cov_coeffs(Ur[m], lc, z - f.mu[m], self.selection["cov"]["reg"])
            out = []
            for _ in range(3):
                c = c @ Wr + br
                out.append(f.mu + Ur @ c)
            return np.stack(out)
        if self.name in ("gappy_pod_ridge", "pod_affine_dynamics"):
            from ..revision import classical as C
            f = self.fit
            r, g = self.selection["gappy"]["rank"], self.selection["gappy"]["reg"]
            if f.dynamic:
                Wr, br = f.affine[(int(r), float(g))]
                return C.predict_dynamic("pod_affine_dynamics", f.mu, f.U[:, :r], Wr, br, z, m, g)
            return f.mu + f.U[:, :r] @ C.gappy_coeffs(f.U[:, :r], f.mu, z, m, g)
        if self.name in ("cov_n1", "cov_noise_aware"):
            b = self.basis
            mu, U, lam = b["mu"], b["U"], b["lam"]
            return mu + U @ cov_multi(U[m], lam, z - mu[m], [self.selection["reg"]])[0]
        raise ValueError(f"unknown fitted reference {self.name!r}")

    def predictor(self, *, cohort: str | None = "oct_v4"):
        from .methods import Predictor
        ref = self

        def fn(values, available, context):
            n = values.shape[0]
            out = []
            for i in range(n):
                z = values[i].reshape(available[i].size, -1)[available[i].reshape(-1), 0].astype(np.float64)
                p = ref.predict(z, available[i].reshape(-1))
                if p.ndim == 1:
                    out.append(p.reshape(values.shape[1:]))
                else:
                    out.append(p.reshape((p.shape[0],) + values.shape[1:]))
            return np.stack(out)
        return Predictor(self.name, fn, fill="zero", method_status="reference", permissions=("P-STAT",), cohort=cohort,
                         card={"component": "M09" if self.name in ("cov_n1", "cov_noise_aware") else "M08" if "cov" in self.name else "M10",
                               "rule": self.rule, "selection": self.selection,
                               "note": "bench.predict stores float32; the exact float64 errors come from the bench.classical runners"})


def fit_reference(name: str, train: ClassicalRecords, dev: Mapping[str, ClassicalRecords], *, grid: int | None = None,
                  level: float | None = None, s_train: float | None = None, v4_selection: Mapping[str, Any] | None = None) -> FittedReference:
    """Fit a classical reference on ``train`` and select its setting on ``dev`` (validation records by view):
      cov_linear / cov_affine_dynamics / gappy_pod_ridge / pod_affine_dynamics   the V4cls rules (rank 16-512, COV_REGS)
      cov_n1            the N1 / N7 rule (eigenvalue prior, 2,048 modes, N_REGS_COV)
      cov_noise_aware   the N2 rule at ``level`` (needs the frozen ``s_train`` of the slice)"""
    from ..revision import classical as C
    from .suites import feasible_views
    if name in ("cov_linear", "cov_affine_dynamics", "gappy_pod_ridge", "pod_affine_dynamics"):
        dyn = train.dynamic
        if name in ("cov_linear", "gappy_pod_ridge") and dyn or name in ("cov_affine_dynamics", "pod_affine_dynamics") and not dyn:
            raise ValueError(f"{name} does not apply to {'dynamic' if dyn else 'static'} records")
        n = int(grid) if grid else int(round(train.X.shape[-1] ** 0.5))
        rmax = max(V4_RANKS) if dyn else max(max(V4_RANKS), COV_RANK)
        f = fit(train, rmax, affine_ranks=V4_RANKS if dyn else (), affine_regs=C.REGS)
        dev_views, _ = feasible_views(VIEWS_DEV, train.pde, n)
        used = {v: dev[v] for v in dev_views}
        gsel = select_gappy(f, used, ranks=V4_RANKS, regs=C.REGS, catch=(FloatingPointError, np.linalg.LinAlgError))
        sel = {"gappy": {"rank": gsel["rank"], "reg": gsel["reg"], "scores": gsel["scores"]}}
        if "cov" in name:
            csel = select_cov(f, used, gappy_rank=gsel["rank"], gappy_reg=gsel["reg"])
            sel["cov"] = {"reg": csel["reg"], "scores": csel["scores"], "cov_rank": csel["cov_rank"]}
        rule = "rule:cov_reg_grid" if "cov" in name else "rule:gappy_rank_reg"
        return FittedReference(name, f, sel, rule)
    if name == "cov_n1":
        b = n1_basis(train)
        sel = select_cov_multi(b["mu"], b["U"], b["lam"], {v: dev[v] for v in VIEWS_DEV}, regs=N_REGS_COV)
        return FittedReference(name, None, sel, "rule:n1_cov_reg", basis=b)
    if name == "cov_noise_aware":
        if level is None or s_train is None:
            raise ValueError("cov_noise_aware needs the noise level and the frozen s_train of the slice")
        b = n1_basis(train)
        mu, U, lam = b["mu"], b["U"], b["lam"]
        lev = float(level)

        def noisy(v, j, R):
            return R.Z[j] + lev * float(s_train) * noise_vec(R.pde, R.ids[j], v, lev, 0, R.M[j].sum(), tag=N2_VAL_TAG)
        sel = select_cov_multi(mu, U, lam, {v: dev[v] for v in VIEWS_DEV}, regs=N_REGS_COV, noise=noisy)
        sel.update(level=lev, s_train=float(s_train))
        return FittedReference(name, None, sel, "rule:n2_noise_aware", basis=b)
    raise ValueError(f"unknown classical reference {name!r}; fitted references: {METHODS}")


__all__ = ["CHUNK", "COV_RANK", "COV_REGS", "CONTRACT", "ClassicalFit", "ClassicalRecords", "DYNAMIC_NAMES", "FittedReference", "INFO_NOISE_REL",
           "INFO_RANK", "METHODS", "N1_RANKS", "N1_SAMPLE_RANK", "N1_SAMPLE_SIZES", "N2_LEVELS", "N2_REGS_GAPPY", "N2_VIEWS", "N_REGS_COV",
           "N_TEST_VIEWS", "PARTS", "RULES", "STATIC_NAMES", "V4_RANKS", "VIEWS_DEV", "VIEWS_TEST", "affine_from_latent", "cov_coeffs",
           "cov_multi", "coverage", "covp_factory", "eig_prior", "energy", "fit", "fit_reference", "gappy_multi", "info_ext_predictions",
           "info_ext_rows", "info_ext_s_train", "info_ext_score", "iso_prior", "latent", "masked_sv", "multi_solve", "n1_basis",
           "nested_subset", "noise_vec", "part_errors", "pod_eig", "records", "rel", "ridge_multi", "run_n1", "run_n2", "run_n7",
           "run_p3", "run_v4cls", "select_cov", "select_cov_multi", "select_gappy", "summ", "summarize"]
