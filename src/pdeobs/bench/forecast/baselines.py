"""Training-fitted forecasting references of the five-family study (components F07 latent-linear, F08 retrieval, F09
persistence), for every family and view.

Port of ``pf5/baselines.py`` (blob 3bdb4b00), unchanged in arithmetic, grids and tie rules:
  PAPER_SUPP / RANKS_2D / RANKS_1D / RIDGES / RETRIEVAL :22-25, views_of :28-29, bases :32-40, fit_linear :43-55,
  predict_linear :58-62, retrieve_all :65-91, rows_out :94-101, step_baselines :104-158.

  latent_linear (pf5 name linear_ref)  covariance / POD initial state (Gaussian conditional mean of the training covariance,
        ridge chosen on development records of the same view) + latent linear dynamics: POD bases of the training frames 0
        and t, per-horizon ridge maps c_t = c_0 A_t fitted on complete training states (A_t = (G + lam tr(G) / r I)^-1
        c_0^T c_t); rank in {16, 32, 64} (KS) / {32, 64, 128, 256} (2-D) and ridge in {1e-6, 1e-4, 1e-2, 1e-1} chosen on
        development records with the development covariance initial state (bases of the development-training records),
        then refitted on all training records
  persistence  the covariance initial state held constant for the three target frames
  retrieval    observation-only nearest neighbours among the training initial states (mean squared distance on the observed
        cells, raw or after the best amplitude a = <b, z> / <b, b> on those cells); forecast = (weighted) mean of the
        neighbours' frames 1-3 (times the amplitude when scaled); (distance, k in {1, 4, 16}, uniform / inverse weights)
        chosen on development records (bank = development-training records) per view, then the bank of all training records
Ties: the first candidate in sorted order (tuples sorted numerically / lexicographically, as the campaign's
``min(sorted(...), key=...)``). No hidden value, parameter or future value of a development or test record enters a
prediction; the selection reads training and development records only.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import common as C
from . import data as DA

PAPER_SUPP = ("R65", "R80", "BL", "LI", "V", "BD")
RANKS_2D, RANKS_1D = (32, 64, 128, 256), (16, 32, 64)
RIDGES = (1e-6, 1e-4, 1e-2, 1e-1)
RETRIEVAL = [(dist, k, w) for dist in ("raw", "scaled") for k in (1, 4, 16) for w in ("uniform", "inverse")]
HEADER = ["family", "view", "method", "seed", "sample_id", "regime", "status", "rel_l2_joint", "h1", "h2", "h3", "u0_rel_l2"]
METHOD_KEYS = {"linear_ref": "method:latent_linear", "retrieval": "method:retrieval_traj", "persistence": "method:persistence_cov"}


def views_of(d):
    from . import ks1d as KS
    return (list(KS.PRIMARY) + ["KU32", "KU96"]) if d["dim"] == 1 else (list(DA.VIEWS) + list(PAPER_SUPP))


def bases(traj, rows, rmax):
    """POD bases (mean, leading rmax directions) of the complete training frames 0-3 of ``rows``, computed once."""
    out = []
    for t in (0, 1, 2, 3):
        X = traj[rows, t].reshape(len(rows), -1).astype(np.float64)
        mu = X.mean(0)
        _, s, vt = np.linalg.svd(X - mu, full_matrices=False)
        out.append((mu, vt[:rmax].T, X))
    return out


def fit_linear(B, r, lam):
    mu0, V0, X0 = B[0]
    U0 = V0[:, :r]
    c0 = (X0 - mu0) @ U0
    G = c0.T @ c0
    maps = []
    for t in (1, 2, 3):
        mut, Vt, Xt = B[t]
        Ut = Vt[:, :r]
        ct = (Xt - mut) @ Ut
        A = np.linalg.solve(G + lam * np.trace(G) / r * np.eye(r), c0.T @ ct)
        maps.append((mut, Ut, A))
    return mu0, U0, maps


def predict_linear(model, u_init):
    mu0, U0, maps = model
    c0 = (u_init.reshape(len(u_init), -1) - mu0) @ U0
    out = [(mut + (c0 @ A) @ Ut.T).reshape(u_init.shape) for mut, Ut, A in maps]
    return np.stack(out, 1)


def retrieve_all(bank0, bank_f, q0, masks, cfgs):
    """Every retrieval configuration (dist, k, w) at once. Per query record, the mean squared distance on its observed cells
    to every bank initial state, raw or after the best amplitude a = <b, z> / <b, b> on those cells, from two matrix-vector
    products with the full bank: sum_obs b^2 = (B * B) m and sum_obs b z = B (z * m). Hidden query values enter only as
    z * m = 0 (any finite placeholder gives the same distances)."""
    n = len(q0)
    B0 = bank0.reshape(len(bank0), -1)
    B2 = B0 * B0
    outs = {cfg: np.zeros((n,) + bank_f.shape[1:]) for cfg in cfgs}
    ones = np.ones(len(B0))
    for i in range(n):
        m = masks[i].ravel().astype(np.float64)
        z = q0[i].ravel() * m
        nm = max(float(m.sum()), 1.0)
        bb = B2 @ m
        bz = B0 @ z
        zz = float(z @ z)
        a_s = bz / np.maximum(bb, C.EPS)
        e = {"raw": (bb - 2.0 * bz + zz) / nm, "scaled": (a_s * a_s * bb - 2.0 * a_s * bz + zz) / nm}
        for cfg in cfgs:
            dist, k, w = cfg
            ee = e[dist]
            a = a_s if dist == "scaled" else ones
            nn = np.argsort(ee, kind="stable")[:k]
            wt = np.ones(len(nn)) if w == "uniform" else 1.0 / np.maximum(ee[nn], C.EPS)
            wt = wt / wt.sum()
            outs[cfg][i] = np.tensordot(wt * a[nn], bank_f[nn], axes=(0, 0))
    return outs


def rows_out(fam, view, method, ids, regimes, pred, tgt, u_rel):
    joint, hor, ok = C.score(pred, tgt)
    r = []
    for n in range(len(ids)):
        r.append([fam, view, method, "", ids[n], regimes[n], "ok" if ok[n] else "numerical_failure", joint[n] if ok[n] else "",
                  *(hor[n] if ok[n] else ["", "", ""]), "" if u_rel is None else float(u_rel[n])])
    return r, {"mean": float(np.nanmean(joint)) if ok.any() else None, "failed": int((~ok).sum()), "n": len(ids),
               "mean_h": [float(x) for x in np.nanmean(hor, axis=0)] if ok.any() else None}


def select_view(d, view: str, *, lin_dev=None, ranks=None) -> dict:
    """The development choices of one view (pf5/baselines.py:125-138): the covariance ridge (development-training fit,
    development-validation choice), the latent-linear (rank, ridge) and the retrieval (distance, k, weights)."""
    traj = d["traj"]
    dtr, dva = d["dev_train"], d["dev_val"]
    ranks = ranks or (RANKS_1D if d["dim"] == 1 else RANKS_2D)
    if lin_dev is None:
        B_dev = bases(traj, dtr, max(ranks))
        lin_dev = {(r, lam): fit_linear(B_dev, r, lam) for r in ranks for lam in RIDGES}
    tgt_v = traj[dva, 1:4].astype(np.float64)
    u0v = traj[dva, 0].astype(np.float64)
    u_dev, m_dev, info_dev = DA.cov_init(d, dtr, dva, view, select=(dtr, dva))
    sc = {}
    for key, model in lin_dev.items():
        p = predict_linear(model, u_dev)
        j, h, ok = C.score(p, tgt_v)
        sc[key] = float(np.nanmean(j)) if ok.all() else np.inf
    best = min(sorted(sc), key=lambda k: sc[k])
    bank0_dev, bankf_dev = traj[dtr, 0].astype(np.float64), traj[dtr, 1:4].astype(np.float64)
    rsel = {}
    outs_dev = retrieve_all(bank0_dev, bankf_dev, u0v, m_dev, RETRIEVAL)
    for cfg in RETRIEVAL:
        j, h, ok = C.score(outs_dev[cfg], tgt_v)
        rsel[cfg] = float(np.nanmean(j))
    del outs_dev
    rbest = min(sorted(rsel), key=lambda k: rsel[k])
    return {"cov_reg": info_dev["reg"], "cov_selection": info_dev.get("selection"), "linear": best, "linear_dev_score": sc[best],
            "retrieval": rbest, "retrieval_dev_score": rsel[rbest], "linear_scores": sc, "retrieval_scores": rsel}


def step_baselines(d, out, device: str = "cpu", *, views=None) -> dict:
    """Every view of a family (pf5/baselines.py:104-158). Writes per_record_baselines.csv.gz, baselines_summary.json and
    baselines_code.json once into ``out``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    traj, fam = d["traj"], d["family"]
    test, dtr, tr = d["test"], d["dev_train"], d["train"]
    ids = [str(d["metas"][int(j)]["sample_id"]) for j in test]
    regimes = [str(d["metas"][int(j)]["regime"]) for j in test]
    tgt = traj[test, 1:4].astype(np.float64)
    u0t = traj[test, 0].astype(np.float64)
    ranks = RANKS_1D if d["dim"] == 1 else RANKS_2D
    summary, rows = {}, []
    B_dev = bases(traj, dtr, max(ranks))
    B_fin = bases(traj, tr, max(ranks))
    lin_dev = {(r, lam): fit_linear(B_dev, r, lam) for r in ranks for lam in RIDGES}
    bank0, bankf = traj[tr, 0].astype(np.float64), traj[tr, 1:4].astype(np.float64)
    for view in (views or views_of(d)):
        tv = time.time()
        sel = select_view(d, view, lin_dev=lin_dev, ranks=ranks)
        best, rbest = sel["linear"], sel["retrieval"]
        # final: covariance fitted on all training records, ridge = the one chosen on development records above
        u_init, m, info = DA.cov_init(d, tr, test, view, reg_fixed=sel["cov_reg"])
        info["selection"] = sel["cov_selection"]
        u_rel = np.linalg.norm((u_init - u0t).reshape(len(test), -1), axis=1) / np.linalg.norm(u0t.reshape(len(test), -1), axis=1)
        lin = fit_linear(B_fin, *best)
        r1, s1 = rows_out(fam, view, "linear_ref", ids, regimes, predict_linear(lin, u_init), tgt, u_rel)
        r2, s2 = rows_out(fam, view, "persistence", ids, regimes, np.repeat(u_init[:, None], 3, 1), tgt, u_rel)
        r3, s3 = rows_out(fam, view, "retrieval", ids, regimes, retrieve_all(bank0, bankf, u0t, m, [rbest])[rbest], tgt, None)
        rows += r1 + r2 + r3
        summary[view] = {"linear_ref": s1, "persistence": s2, "retrieval": s3, "cov_u0_rel_mean": float(u_rel.mean()), "cov_reg": info["reg"],
                         "linear_choice": {"rank": best[0], "ridge": best[1], "dev_score": sel["linear_dev_score"]},
                         "retrieval_choice": {"distance": rbest[0], "k": rbest[1], "weights": rbest[2], "dev_score": sel["retrieval_dev_score"]},
                         "seconds": round(time.time() - tv, 1)}
    C.write_csv_gz_once(out / "per_record_baselines.csv.gz", HEADER, rows)
    summary["seconds_total"] = round(time.time() - t0, 1)
    C.write_json_once(out / "baselines_summary.json", summary)
    C.write_json_once(out / "baselines_code.json", {"retrieval": "retrieve_all: masked distances from two matrix-vector products with the full bank",
                                                    "covariance_ridge": "chosen once per view on development records, reused for the test fill",
                                                    "utc": C.utc(), "seconds_total": summary["seconds_total"], "port": "pdeobs.bench.forecast.baselines"})
    return {"family": fam, "views": [v for v in summary if v != "seconds_total"], "R50_or_KU64": summary.get("R50", summary.get("KU64"))}


class FittedReferences:
    """The three references of one (family, view), fitted on training / development records only (the campaign's choices),
    ready for target-free prediction: :meth:`forecast` takes frame-0 values whose hidden entries are never used and the
    view's masks. ``init`` is the covariance initial state shared by latent_linear and persistence."""

    def __init__(self, d, view: str):
        self.family, self.view, self.dim = d["family"], view, d["dim"]
        ranks = RANKS_1D if d["dim"] == 1 else RANKS_2D
        self.selection = select_view(d, view, ranks=ranks)
        self.linear = fit_linear(bases(d["traj"], d["train"], max(ranks)), *self.selection["linear"])
        self.bank0 = d["traj"][d["train"], 0].astype(np.float64)
        self.bankf = d["traj"][d["train"], 1:4].astype(np.float64)
        self._d = d

    def init(self, u0_observed: np.ndarray, masks: np.ndarray) -> np.ndarray:
        """Covariance initial state (all training records; the development-chosen ridge) from the observed values only."""
        u, _, _ = DA.cov_init(self._d, self._d["train"], np.arange(len(masks)), self.view, reg_fixed=self.selection["cov_reg"],
                              values=u0_observed, masks=masks)
        return u

    def forecast(self, method: str, u0_observed: np.ndarray, masks: np.ndarray) -> np.ndarray:
        if method in ("linear_ref", "latent_linear"):
            return predict_linear(self.linear, self.init(u0_observed, masks))
        if method in ("persistence", "persistence_cov"):
            return np.repeat(self.init(u0_observed, masks)[:, None], 3, 1)
        if method in ("retrieval", "retrieval_traj"):
            cfg = self.selection["retrieval"]
            return retrieve_all(self.bank0, self.bankf, np.asarray(u0_observed, dtype=np.float64), masks, [cfg])[cfg]
        raise KeyError("unknown reference %r (latent_linear, persistence_cov, retrieval_traj)" % method)


__all__ = ["FittedReferences", "HEADER", "METHOD_KEYS", "PAPER_SUPP", "RANKS_1D", "RANKS_2D", "RETRIEVAL", "RIDGES", "bases", "fit_linear",
           "predict_linear", "retrieve_all", "rows_out", "select_view", "step_baselines", "views_of"]
