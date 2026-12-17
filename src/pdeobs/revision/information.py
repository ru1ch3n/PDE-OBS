"""Coverage and information measures of an observation layout on the October V2 slices. Pure numerics on masks and on the fitted training basis: nothing here reads a test field.

Coverage, for a set of sensors S on a grid and a fixed evaluation region (the same region for every layout and K):
    Q2(S) = mean over x in region of min_{s in S} d(x, s)^2      primary coverage measure
    h(S)  = max over x in region of min_{s in S} d(x, s)         largest coverage hole
Distances are in grid cells; periodic families use the torus distance. Nearest cells come from pdeobs.revision.fill.nearest_index. A known Dirichlet ring may be counted as a free constraint, always as separate columns and never in K.

Information, with C = U diag(lam) U^T the training covariance on the retained modes, F = U diag(lam)^(1/2), B = S F and a fixed noise sigma:
    C_post = C - C S^T (S C S^T + sigma^2 I)^-1 S C
    I_C(S) = 1 - tr(W C_post) / tr(W C)
C_post is the Gaussian conditional covariance. sigma is a fixed diagnostic noise: it does not depend on the layout and it is separate from the validation-selected ridge lam_reg = reg * tr(S C S^T) / K of the covariance reconstruction, which changes with S. The noiseless case is a separate pseudoinverse diagnostic with a stated numerical-rank tolerance. Variance outside the retained modes is reported as a tail and never counted as recovered."""
from __future__ import annotations

import hashlib

import numpy as np

PINV_TOL = 1e-6  # relative to the largest singular value; the Gram route resolves singular values only down to about 1e-8 of the largest
INFO_SEED_DEFINITION = "sha256(chr(31).join(str(p) for p in parts))[:8] little-endian, shifted right by one bit"


def info_seed(*parts) -> int:
    """Deterministic 63-bit seed of a tuple of labels for the noise fields and the parent subsets of this module; independent of the process, the machine and the Python hash seed. INFO_SEED_DEFINITION states the construction."""
    txt = "\x1f".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(txt.encode("utf-8")).digest()[:8], "little") >> 1


def geometry(mask: np.ndarray, periodic: bool, region: np.ndarray, boundary: bool = False) -> dict:
    """Coverage of one mask (H, W) over a boolean region. Depends on positions only."""
    from pdeobs.revision.fill import nearest_index
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    idx = nearest_index(m, periodic).ravel()
    yy, xx = np.divmod(np.arange(h * w), w)
    ny, nx = np.divmod(idx, w)
    dy, dx = np.abs(yy - ny), np.abs(xx - nx)
    if periodic:
        dy, dx = np.minimum(dy, h - dy), np.minimum(dx, w - dx)
    d2 = (dy * dy + dx * dx).astype(np.float64)
    sel = np.asarray(region, dtype=bool).ravel()
    d = np.sqrt(d2[sel])
    out = {"K": int(m.sum()), "eval_cells": int(sel.sum()), "q2": float(d2[sel].mean()), "fill_distance_max": float(d.max()), "nearest_distance_p50": float(np.percentile(d, 50)), "nearest_distance_p90": float(np.percentile(d, 90))}
    if boundary:
        db = np.minimum.reduce([yy, xx, h - 1 - yy, w - 1 - xx]).astype(np.float64)
        both = np.minimum(d2, db * db)[sel]
        out["q2_with_boundary"] = float(both.mean())
        out["fill_distance_max_with_boundary"] = float(np.sqrt(both.max()))
    return out


def weight_diag(U: np.ndarray, lam: np.ndarray, region: np.ndarray) -> tuple:
    """diag(F^T W F) for W = indicator of the region, and the size of the off-diagonal part. Retained modes that vanish outside the region make F^T W F diagonal."""
    sel = np.asarray(region, dtype=bool).ravel()
    out = U[~sel]
    energy = float((out * out).sum())
    g = ((U[sel] * U[sel]).sum(0)) * lam
    return g, energy


class Layout:
    """Eigendecomposition of one observation layout on the retained modes, through the smaller of the K x K / r x r systems, without forming the full covariance. Gives the posterior risk for any fixed noise, the noiseless limit, and the linear estimators that share it."""

    def __init__(self, U: np.ndarray, lam: np.ndarray, idx: np.ndarray, g: np.ndarray | None = None):
        self.lam = np.asarray(lam, dtype=np.float64)
        self.g = self.lam if g is None else np.asarray(g, dtype=np.float64)
        self.idx = np.asarray(idx, dtype=np.int64)
        self.sw = np.sqrt(self.lam)
        K, r = len(self.idx), U.shape[1]
        self.K = K
        self.r = r
        if K == 0:
            self.s = np.zeros(0)
            self.Q = np.zeros((r, 0))
            self.P = None
            self.v = np.zeros(0)
            self.A = np.zeros((0, r))
            return
        A = U[self.idx] * self.sw
        self.A = A
        if K <= r:
            w, P = np.linalg.eigh(A @ A.T)
            w, P = w[::-1].clip(min=0.0), P[:, ::-1]
            s = np.sqrt(w)
            pos = s > 0
            Q = np.zeros((r, K))
            Q[:, pos] = (A.T @ P[:, pos]) / s[pos]
            self.P = P
        else:
            w, Q = np.linalg.eigh(A.T @ A)
            w, Q = w[::-1].clip(min=0.0), Q[:, ::-1]
            s = np.sqrt(w)
            self.P = None
        self.s, self.Q = s, Q
        self.v = (Q * Q * self.g[:, None]).sum(0)

    def prior_risk(self) -> float:
        return float(self.g.sum())

    def posterior_risk(self, sigma: float) -> float:
        """tr(W C_post) on the retained modes for a strictly positive noise."""
        if sigma <= 0:
            raise ValueError("a positive noise is required; the noiseless case is posterior_risk_noiseless")
        s2 = self.s * self.s
        return self.prior_risk() - float((s2 / (s2 + sigma * sigma) * self.v).sum())

    def keep(self) -> np.ndarray:
        if self.K == 0:
            return np.zeros(0, dtype=bool)
        return self.s > PINV_TOL * max(float(self.s[0]), 1e-300)

    def posterior_risk_noiseless(self) -> float:
        """Pseudoinverse limit with the declared relative tolerance. A separate diagnostic; no information value in nats exists at zero noise."""
        return self.prior_risk() - float(self.v[self.keep()].sum())

    def numerical_rank(self) -> int:
        return int(self.keep().sum())

    def coefficients(self, b: np.ndarray, ridge: float | None) -> np.ndarray:
        """Whitened latent coefficients a (u_hat = mu + U diag(sw) a) for residual values b = z - mu[idx]; ridge = None is the pseudoinverse limit. The ridge enters as (B B^T + ridge I)^-1."""
        if self.K == 0:
            return np.zeros(self.r)
        s2 = self.s * self.s
        if ridge is None:
            keep = self.keep()
            div = np.where(keep, 1.0 / np.where(keep, s2, 1.0), 0.0)
        else:
            div = 1.0 / (s2 + float(ridge)) if ridge > 0 else np.where(s2 > 0, 1.0 / np.where(s2 > 0, s2, 1.0), 0.0)
        if self.P is not None:
            return self.Q @ (self.s * div * (self.P.T @ b))
        return self.Q @ (div * (self.Q.T @ (self.A.T @ b)))

    def predict(self, mu: np.ndarray, U: np.ndarray, z: np.ndarray, ridge: float | None) -> np.ndarray:
        """Conditional mean from the observed values z only."""
        a = self.coefficients(np.asarray(z, dtype=np.float64) - mu[self.idx], ridge)
        return mu + U @ (self.sw * a)

    def trace_sc(self) -> float:
        return float((self.s * self.s).sum())


def dense_posterior_risk(U: np.ndarray, lam: np.ndarray, idx: np.ndarray, sigma: float, region: np.ndarray | None = None) -> float:
    """The formula written out with full matrices, for small problems in the tests."""
    Cov = (U * lam) @ U.T
    d = Cov.shape[0]
    w = np.ones(d) if region is None else np.asarray(region, dtype=np.float64).ravel()
    if len(idx) == 0:
        return float((np.diag(Cov) * w).sum())
    S = np.zeros((len(idx), d))
    S[np.arange(len(idx)), idx] = 1.0
    G = S @ Cov @ S.T + sigma * sigma * np.eye(len(idx))
    post = Cov - Cov @ S.T @ np.linalg.solve(G, S @ Cov)
    return float((np.diag(post) * w).sum())


def noise_field(dataset_id: str, parent: str, rep: int, cells: int) -> np.ndarray:
    """One standard-normal value per cell of the grid for (slice, parent, rep). Every layout reads its noise from this field, so nested layouts keep the values of the cells they share."""
    return np.random.default_rng(info_seed("rev_info_noise", dataset_id, parent, rep)).standard_normal(cells)


def select_parents(ids, parents, regimes, name: str, per_regime: int = 100) -> list:
    """Positions of the deterministic subset, chosen before any error is read: within each regime the smallest info_seed(rev_info_mono, slice, parent)."""
    keep = []
    for reg in sorted(set(regimes)):
        rows = [n for n in range(len(ids)) if regimes[n] == reg]
        rows.sort(key=lambda n: (info_seed("rev_info_mono", name, parents[n]), parents[n]))
        keep += rows[:per_regime]
    return sorted(keep)


def fit_within_parent(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Least squares with one intercept per parent: both sides centred within the parent. X (n, p), y (n,), groups (n,) integer labels."""
    Xc, yc = demean(X, groups), demean(y[:, None], groups)[:, 0]
    return np.linalg.lstsq(Xc, yc, rcond=None)[0]


def demean(X: np.ndarray, groups: np.ndarray) -> np.ndarray:
    g = np.asarray(groups)
    n = int(g.max()) + 1
    cnt = np.bincount(g, minlength=n).astype(np.float64)
    out = np.empty_like(X, dtype=np.float64)
    for j in range(X.shape[1]):
        m = np.bincount(g, weights=X[:, j], minlength=n) / np.maximum(cnt, 1.0)
        out[:, j] = X[:, j] - m[g]
    return out


def within_parent_r2(X: np.ndarray, y: np.ndarray, groups: np.ndarray, beta: np.ndarray) -> tuple:
    """Out-of-sample share of the within-parent variation explained, and per-parent residual and total sums for the bootstrap."""
    g = np.asarray(groups)
    Xc, yc = demean(X, g), demean(y[:, None], g)[:, 0]
    res = yc - Xc @ beta
    n = int(g.max()) + 1
    sr = np.bincount(g, weights=res * res, minlength=n)
    st = np.bincount(g, weights=yc * yc, minlength=n)
    return 1.0 - float(sr.sum()) / max(float(st.sum()), 1e-300), sr, st


def concordance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per row (parent) of two (n, L) arrays: the share of layout pairs ordered the same way by a and b; ties in a do not count."""
    n, L = a.shape
    out = np.full(n, np.nan)
    iu, ju = np.triu_indices(L, 1)
    da, db = a[:, iu] - a[:, ju], b[:, iu] - b[:, ju]
    ok = (da != 0) & np.isfinite(da) & np.isfinite(db)
    agree = (np.sign(da) == np.sign(db)) & ok
    cnt = ok.sum(1)
    out[cnt > 0] = agree.sum(1)[cnt > 0] / cnt[cnt > 0]
    return out
