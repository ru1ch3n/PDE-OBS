"""PDE-FIND + initial-state-inference hybrid (component F01): training-only equation discovery, the coefficient prior, the
frozen parameter policy and the named integral (trajectory-matching) variant, for the four paper temporal families (2-D)
and the native 1-D KS extension.

Own implementation of Rudy, Brunton, Proctor and Kutz (Science Advances 2017), Algorithms 1 and 2. The upstream PDE-FIND
repository carries no licence: nothing of it is used or redistributed (its burgers.mat fidelity file stays outside the
package).

Sources (read only; same arithmetic, seeds and constants):
  reb/pdefind.py   blob fc271bf7  RECIPES :37, PRIOR_K :43, stridge :62-86, train_stridge :89-116, prior_clusters :231-248,
                                  conditional_check :650-666, step_discover :571-629 (the REV-PDEFIND cohort)
  pf5/discover.py  blob 458d5a15  pool_map :34-39, time_derivative :66-79, design :82-85, term_names :88-89, _fit_one / _refit_one
                                  :92-101, discover :104-113, refit :116-120, solver_of :123-129, roll :132-135, truth_error :142-158,
                                  step_discover :164-225, step_integral :228-340, prior_of :343-347, obs_features :353-359,
                                  step_policy :401-456, prior_labels_of :459-464
  pf5/encoders.py  blob 0bb2be43  policy_forecast :204-219

Procedure (pf5 contract.yaml "discovery"): per-record TrainSTRidge on frames 0-3 of training records; consensus support
(inclusion >= 0.5); per-record least squares on it; derivative / threshold recipes A-D chosen by the development rollout
(lowest mean, no failed development record); final refit on all training records; K = 3 k-means prior on the standardised
training coefficients (KS: one cluster). Labelled discovery arms: frames 1-3 (label access) and all 15 stored frames (extra
training information). Parameter policy chosen on development records with the covariance initial state and frozen: P1
prior predictive average over the cluster centres, P2 mean coefficient vector, P3 observation-conditioned cluster weights
(softmax ridge classifier on statistics of the observed values only; temperature 4). No hidden parameter, hidden value or
future value of a development or test record enters a prediction.

Cohorts. ``cohort="pf5"`` (library: 24 / 30 / 20 terms, pf5 solvers). ``cohort="rev_pdefind_v1"``: the old Heat / Burgers
discovery that pf5 reused (18-term library, REV-PDEFIND solver for the development rollouts, its report fields incl. the
conditional prior check); pf5 then ran its policy and evaluation on those supports with the pf5 solver.

Bench rules. Outputs are written once into a NEW directory (no campaign root is written); the discovery reads the training
and development rows of ``d`` only (:func:`~.data.check_disjoint`). Per-record fits run serially or in a fork pool of
``processes`` workers; the results are identical (pool.map keeps the order).
"""
from __future__ import annotations

import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from . import common as C
from . import data as DA
from . import ks1d as KS
from . import solvers1d as L1
from . import solvers2d as L2

RECIPES = {"A": {"time": "central", "kmax": None, "lam": 1e-5, "d_tol": 0.1, "l0_rel": None},
           "B": {"time": "central", "kmax": 32, "lam": 1e-5, "d_tol": 2e-3, "l0_rel": 5e-3},
           "C": {"time": "cubic", "kmax": 32, "lam": 1e-5, "d_tol": 2e-3, "l0_rel": 5e-3},
           "D": {"time": "cubic", "kmax": 16, "lam": 1e-5, "d_tol": 2e-3, "l0_rel": 5e-3}}
PRIOR_K = 3
POLICIES = ("P1", "P2", "P3")
COHORTS = ("pf5", "rev_pdefind_v1")
P3_TEMPERATURE = 4.0
RULE_RECIPE = "lowest mean development rollout error among recipes with no failed development record (REV-PDEFIND rule)"
RULE_POLICY = "lowest mean development forecast error over the primary views, covariance initial state; ties keep P1"
_G: dict = {}


def pool_map(fn, items, processes: int = 1):
    """Serial below 8 items or with one process; else a fork pool (pf5/discover.py:34-39). pool.map keeps the order."""
    items = list(items)
    if processes <= 1 or len(items) < 8:
        return [fn(x) for x in items]
    with mp.get_context("fork").Pool(processes) as pool:
        return pool.map(fn, items, chunksize=max(1, len(items) // (4 * processes)))


# ---------------------------------------------------------------------------------------------------------- regression
def stridge(X0: np.ndarray, y: np.ndarray, lam: float, maxit: int, tol: float) -> np.ndarray:
    """Sequentially thresholded ridge with column normalisation (paper Algorithm 1): threshold on the normalised
    coefficients, final unregularised refit on the support."""
    norms = np.linalg.norm(X0, axis=0)
    norms = np.where(norms > 0, norms, 1.0)
    X = X0 / norms
    d = X.shape[1]
    A = X.T @ X
    b = X.T @ y
    w = np.linalg.solve(A + lam * np.eye(d), b)
    big = np.abs(w) >= tol
    for _ in range(maxit):
        if not big.any():
            return np.zeros(d)
        w = np.zeros(d)
        idx = np.flatnonzero(big)
        w[idx] = np.linalg.solve(A[np.ix_(idx, idx)] + lam * np.eye(len(idx)), b[idx])
        new = np.abs(w) >= tol
        if (new == big).all():
            break
        big = new
    w = np.zeros(d)
    idx = np.flatnonzero(big)
    if len(idx):
        w[idx] = np.linalg.lstsq(X[:, idx], y, rcond=None)[0]
    return w / norms


def train_stridge(R: np.ndarray, ut: np.ndarray, lam: float, d_tol: float, maxit: int = 25, str_iters: int = 10, l0_penalty: float | None = None,
                  split: float = 0.8, seed: int = 0, l0_rel: float | None = None) -> np.ndarray:
    """Tolerance search on a held-out row split (paper Algorithm 2), with the penalised hold-out error of the published
    code (l2 norm, default penalty 0.001 cond(R), upstream erratum 1). l0_rel: the declared scale-aware alternative,
    penalty = l0_rel * ||hold-out u_t||, tolerance step d_tol * ||training u_t||."""
    rng = np.random.default_rng(seed)
    n = R.shape[0]
    perm = rng.permutation(n)
    k = int(n * split)
    tr, te = perm[:k], perm[k:]
    Rt, yt, Re, ye = R[tr], ut[tr], R[te], ut[te]
    if l0_rel is not None:
        l0_penalty = float(l0_rel) * float(np.linalg.norm(ye))
        d_tol = float(d_tol) * float(np.linalg.norm(yt))
    elif l0_penalty is None:
        l0_penalty = 0.001 * float(np.linalg.cond(R))
    best = np.linalg.lstsq(Rt, yt, rcond=None)[0]
    err_best = float(np.linalg.norm(ye - Re @ best)) + l0_penalty * int(np.count_nonzero(best))
    tol = float(d_tol)
    d = float(d_tol)
    for it in range(maxit):
        w = stridge(Rt, yt, lam, str_iters, tol)
        err = float(np.linalg.norm(ye - Re @ w)) + l0_penalty * int(np.count_nonzero(w))
        if err <= err_best:
            err_best, best = err, w
            tol += d
        else:
            tol = max(0.0, tol - 2 * d)
            d = 2 * d / (maxit - it)
            tol += d
    return best


def time_derivative(u: np.ndarray, dt: float, how: str, frames: str, kmax, dim: int):
    """(frames used for the library, u_t) with no wrap and no extrapolation in time; the optional low-pass acts in the
    family's own dimension. central: second order at interior frames; cubic: exact derivative of the 4-point interpolant at
    all four points (frames 0-3), 5-point fourth order for the all-frame arm."""
    sub = {"0-3": u[:4], "1-3": u[1:4], "all": u}[frames]
    if kmax is not None:
        sub = L1.derivatives(sub, KS.LENGTH, kmax)["u0"] if dim == 1 else L2.derivatives(sub, kmax)[0]["u0"]
    n = sub.shape[0]
    if how == "central" or n == 3:
        return sub[1:n - 1], (sub[2:] - sub[:-2]) / (2.0 * dt)
    if how == "cubic":
        if n == 4:
            a = np.array([[-11, 18, -9, 2], [-2, -3, 6, -1], [1, -6, 3, 2], [-2, 9, -18, 11]], dtype=np.float64) / (6.0 * dt)
            return sub, np.tensordot(a, sub, axes=(1, 0))
        return sub[2:n - 2], (sub[:-4] - 8 * sub[1:-3] + 8 * sub[3:-1] - sub[4:]) / (12.0 * dt)
    raise ValueError(how)


def lib_of(cohort: str) -> str:
    if cohort not in COHORTS:
        raise ValueError("cohort must be one of %s" % (COHORTS,))
    return "rev_pdefind_v1" if cohort == "rev_pdefind_v1" else "pf5"


def design(u, dt, recipe, frames, family, dim, lib: str = "pf5"):
    fr, ut = time_derivative(u, dt, recipe["time"], frames, recipe["kmax"], dim)
    R = L1.library(fr, KS.LENGTH, recipe["kmax"]) if dim == 1 else L2.library(fr, family, recipe["kmax"], lib)
    return R, ut.ravel()


def term_names(family: str, dim: int, lib: str = "pf5") -> list:
    return list(L1.NAMES) if dim == 1 else [t[0] for t in L2.terms_for(family, lib)]


def _fit_one(i):
    traj, dt, recipe, frames, family, dim, lib = _G["fit"]
    R, y = design(np.asarray(traj[i], dtype=np.float64), dt, recipe, frames, family, dim, lib)
    return train_stridge(R, y, recipe["lam"], recipe["d_tol"], l0_rel=recipe.get("l0_rel"))


def _refit_one(i):
    traj, dt, recipe, frames, family, dim, support, lib = _G["refit"]
    R, y = design(np.asarray(traj[i], dtype=np.float64), dt, recipe, frames, family, dim, lib)
    return np.linalg.lstsq(R[:, support], y, rcond=None)[0]


def discover(d, rows, recipe, frames: str = "0-3", *, lib: str = "pf5", processes: int = 1) -> dict:
    """Per-record TrainSTRidge on ``rows``; consensus support (inclusion in at least half of the records); per-record least
    squares on it (pf5/discover.py:104-113)."""
    DA.check_disjoint(d, rows, "discovery")
    t0 = time.time()
    names = term_names(d["family"], d["dim"], lib)
    _G["fit"] = (d["traj"], d["dt"], recipe, frames, d["family"], d["dim"], lib)
    fits = np.stack(pool_map(_fit_one, [int(i) for i in rows], processes))
    freq = (fits != 0).mean(0)
    support = [k for k in range(len(names)) if freq[k] >= 0.5]
    coefs = refit(d, rows, recipe, frames, support, lib=lib, processes=processes)
    return {"inclusion": {names[k]: float(freq[k]) for k in range(len(names)) if freq[k] > 0}, "support": [names[k] for k in support], "records": len(rows),
            "nonfinite_fits": int((~np.isfinite(fits).all(1)).sum()), "coefs": coefs, "seconds": round(time.time() - t0, 1)}


def refit(d, rows, recipe, frames, support, *, lib: str = "pf5", processes: int = 1, privileged: bool = False) -> np.ndarray:
    """Coefficients (records, len(support)) by least squares on the support, from each record's own frames (a training-access
    quantity). Development records are allowed (the development rollout and the classifier report use them); test records
    read their own future frames, an oracle quantity: refused unless ``privileged=True`` (diagnostics only)."""
    if not privileged:
        DA.check_disjoint(d, rows, "per-record refit (own future frames)")
    if not support:
        return np.zeros((len(rows), 0))
    _G["refit"] = (d["traj"], d["dt"], recipe, frames, d["family"], d["dim"], support, lib)
    return np.stack(pool_map(_refit_one, [int(i) for i in rows], processes))


def prior_clusters(coefs: np.ndarray, k: int = PRIOR_K, iters: int = 100) -> dict:
    """Deterministic k-means on the standardised training coefficients (initial centres at quantiles of the first principal
    direction; regime labels unused). Centres in coefficient units, weights, labels."""
    x = np.asarray(coefs, dtype=np.float64)
    mu, sd = x.mean(0), np.maximum(x.std(0), 1e-12)
    z = (x - mu) / sd
    u, s, vt = np.linalg.svd(z - z.mean(0), full_matrices=False)
    pc = z @ vt[0]
    centres = np.stack([z[np.argsort(pc)[int((j + 0.5) * len(z) / k)]] for j in range(k)])
    for _ in range(iters):
        dd = ((z[:, None, :] - centres[None]) ** 2).sum(2)
        lab = dd.argmin(1)
        new = np.stack([z[lab == j].mean(0) if (lab == j).any() else centres[j] for j in range(k)])
        if np.allclose(new, centres):
            break
        centres = new
    within = float(np.mean(np.sqrt(((z - centres[lab]) ** 2).sum(1))))
    between = float(np.min([np.linalg.norm(centres[a] - centres[b]) for a in range(k) for b in range(k) if a != b])) if k > 1 else float("nan")
    return {"centres": centres * sd + mu, "weights": np.bincount(lab, minlength=k) / len(z), "labels": lab, "within": within, "between_min": between}


def prior_of(coefs: np.ndarray, k: int) -> dict:
    if k == 1 or len(coefs) < k:
        c = np.asarray(coefs, dtype=np.float64)
        return {"centres": c.mean(0, keepdims=True), "weights": np.ones(1), "labels": np.zeros(len(c), dtype=int), "within": None, "between_min": None}
    return prior_clusters(coefs, k)


def prior_k(d) -> int:
    return 1 if d["dim"] == 1 else PRIOR_K


def truth_error(d, rows, support, coefs) -> dict | None:
    """Reporting only: coefficient error of the true terms against the generator and the spurious terms."""
    if not support or coefs is None:
        return None
    if d["dim"] == 1:
        tt = [dict(L1.TRUE) for _ in rows]
    else:
        tt = [L2.true_terms(d["family"], d["metas"][int(i)]) for i in rows]
    keys = list(tt[0].keys())
    missing = [t for t in keys if t not in support]
    extra = [t for t in support if t not in keys]
    errs = {}
    for k, t in enumerate(support):
        if t in keys:
            truth = np.array([x[t] for x in tt])
            errs[t] = float(np.mean(np.abs(coefs[:, k] - truth) / np.abs(truth)))
    return {"missing_true_terms": missing, "spurious_terms": extra, "rel_error_by_true_term": errs,
            "mean_rel_error_true_terms": float(np.mean(list(errs.values()))) if errs else None}


# ---------------------------------------------------------------------------------------------------------- solvers
def solver_of(d, device: str = "cpu", threads: int | None = None, cohort: str = "pf5"):
    """The family solver: 1-D ETDRK4, 2-D pf5 integrating-factor RK4, or (cohort rev_pdefind_v1) the REV-PDEFIND solver."""
    C.set_threads(threads)
    if d["dim"] == 1:
        return L1.Solver(KS.N, KS.LENGTH, device)
    h, w = d["traj"].shape[-2:]
    if cohort == "rev_pdefind_v1":
        return L2.SolverRev(h, w, device)
    return L2.Solver(h, w, d["family"], device)


def roll(d, solver, u0, support, coef, n_frames: int = 3) -> np.ndarray:
    """Rollout of frame 0 over ``n_frames`` frames (1-D batches of 512, 2-D batches of 32; REV-PDEFIND solver: 64)."""
    if d["dim"] == 1:
        return L1.rollout_np(solver, u0, support, coef, d["dt"], n_frames)
    if isinstance(solver, L2.SolverRev):
        if n_frames != 3:
            raise ValueError("the REV-PDEFIND rollout covers three frames")
        return L2.rollout_np_rev(solver, u0, support, coef, d["dt"])
    return L2.rollout_np(solver, u0, support, coef, d["dt"], n_frames=n_frames)


score = C.score


# ---------------------------------------------------------------------------------------------------------- discovery step
def conditional_check(d, labels) -> dict:
    """REV-PDEFIND only (reb/pdefind.py:650-666): is the coefficient cluster predictable from a complete initial state?
    One-vs-rest ridge on 32 POD coefficients, development partition only; without skill the prior stays marginal."""
    from .encoders import pod_of
    traj = d["traj"]
    tr = list(map(int, d["train"]))
    pos = {r: n for n, r in enumerate(tr)}
    lab = np.array([labels[pos[int(i)]] for i in d["dev_train"]])
    lab_v = np.array([labels[pos[int(i)]] for i in d["dev_val"]])
    X = traj[d["dev_train"], 0].reshape(len(d["dev_train"]), -1).astype(np.float64)
    Xv = traj[d["dev_val"], 0].reshape(len(d["dev_val"]), -1).astype(np.float64)
    mu, U, lam, _ = pod_of(X, 32)
    z, zv = (X - mu) @ U, (Xv - mu) @ U
    zs = z.std(0) + 1e-12
    z, zv = z / zs, zv / zs
    Y = np.eye(PRIOR_K)[lab]
    W = np.linalg.solve(z.T @ z + 1e-2 * np.eye(32), z.T @ (Y - Y.mean(0)))
    acc = float(((zv @ W + Y.mean(0)).argmax(1) == lab_v).mean())
    base = float(np.bincount(lab_v, minlength=PRIOR_K).max() / len(lab_v))
    return {"dev_val_accuracy": acc, "majority_rate": base, "skill": acc > base + 0.05,
            "decision": "marginal prior" if acc <= base + 0.05 else "marginal prior kept as declared; skill reported"}


def step_discover(d, out, device: str = "cpu", *, cohort: str = "pf5", processes: int = 1, threads: int | None = None) -> dict:
    """Recipes A-D on the development partition (scored by the development rollout with each development record's own
    least-squares coefficients), the choice, the final fit on all training records, the K-means prior and the labelled
    discovery arms (pf5/discover.py:164-225; cohort rev_pdefind_v1: reb/pdefind.py:571-629). Writes discovery_dev.json,
    discovery.json, train_coefs.npz and the arm coefficients once into ``out``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lib = lib_of(cohort)
    if cohort == "rev_pdefind_v1" and d["family"] not in ("heat", "burgers"):
        raise ValueError("the REV-PDEFIND cohort covers Heat and Burgers only")
    solver = solver_of(d, device, threads, cohort)
    traj = d["traj"]
    table = {}
    for name, recipe in RECIPES.items():
        res = discover(d, d["dev_train"], recipe, lib=lib, processes=processes)
        sup = res["support"]
        rec = {k: res[k] for k in ("inclusion", "support", "records", "nonfinite_fits", "seconds")}
        rec["recipe"] = recipe
        names = term_names(d["family"], d["dim"], lib)
        vc = refit(d, d["dev_val"], recipe, "0-3", [names.index(t) for t in sup], lib=lib, processes=processes) if sup else None
        if sup:
            t1 = time.time()
            pred = roll(d, solver, traj[d["dev_val"], 0].astype(np.float64), sup, vc)
            joint, hor, ok = score(pred, traj[d["dev_val"], 1:4].astype(np.float64))
            rec["dev_rollout_mean"] = float(np.nanmean(joint)) if ok.any() else None
            rec["dev_rollout_failed"] = int((~ok).sum())
            rec["dev_rollout_seconds"] = round(time.time() - t1, 1)
        else:
            rec["dev_rollout_mean"], rec["dev_rollout_failed"] = None, len(d["dev_val"])
        rec["coef_error_vs_generator"] = truth_error(d, d["dev_val"], sup, vc)
        table[name] = rec
    C.write_json_once(out / "discovery_dev.json", table)
    usable = {k: v for k, v in table.items() if v["dev_rollout_mean"] is not None and v["dev_rollout_failed"] == 0}
    chosen = min(sorted(usable), key=lambda k: usable[k]["dev_rollout_mean"]) if usable else None
    report = {"family": d["family"], "cohort": cohort, "library": lib, "dt": d["dt"], "dev": table, "chosen": chosen, "dev_receipt": d["dev_receipt"],
              "rule": RULE_RECIPE}
    if chosen is None:
        report["blocker"] = "no recipe produced a finite development rollout on every development record"
        C.write_json_once(out / "discovery.json", report)
        return report
    recipe = RECIPES[chosen]
    final = discover(d, d["train"], recipe, lib=lib, processes=processes)
    coefs = final.pop("coefs")
    k = prior_k(d)
    prior = prior_of(coefs, k)
    labels = prior.pop("labels")
    np.savez_compressed(out / "train_coefs.npz", coefs=coefs, labels=labels, rows=d["train"], centres=prior["centres"], weights=prior["weights"])
    report["final"] = dict(final, prior={kk: (v.tolist() if hasattr(v, "tolist") else v) for kk, v in prior.items()})
    report["coef_error_vs_generator_train"] = truth_error(d, d["train"], final["support"], coefs)
    if d["dim"] == 2:
        report["coef_by_true_regime"] = {r: {t: {"mean": float(coefs[[d["metas"][int(i)]["regime"] == r for i in d["train"]], j].mean()),
                                                 "sd": float(coefs[[d["metas"][int(i)]["regime"] == r for i in d["train"]], j].std())}
                                             for j, t in enumerate(final["support"])} for r in ("low", "medium", "high")}
        report["cluster_regime_table"] = {str(c): {r: int(sum(1 for i, lb in zip(d["train"], labels) if lb == c and d["metas"][int(i)]["regime"] == r))
                                                   for r in ("low", "medium", "high")} for c in range(k)}
    else:
        report["coef_summary"] = {t: {"mean": float(coefs[:, j].mean()), "sd": float(coefs[:, j].std())} for j, t in enumerate(final["support"])}
    arms = {}
    for frames, label in (("1-3", "label_access_frames_1_3"), ("all", "extra_information_all_15_frames")):
        r2 = dict(recipe)
        if frames == "1-3":
            r2["time"] = "central"
        res = discover(d, d["train"], r2, frames, lib=lib, processes=processes)
        c2 = res.pop("coefs")
        arms[label] = {"support": res["support"], "inclusion": res["inclusion"], "seconds": res["seconds"], "recipe": r2,
                       "coef_error_vs_generator": truth_error(d, d["train"], res["support"], c2)}
        if res["support"]:
            np.savez_compressed(out / ("train_coefs_%s.npz" % label), coefs=c2, rows=d["train"])
    report["discovery_arms"] = arms
    if cohort == "rev_pdefind_v1":
        report["conditional_prior_check"] = conditional_check(d, labels)
    C.write_json_once(out / "discovery.json", report)
    return {"family": d["family"], "chosen": chosen, "support": final["support"], "dev_rollout": table[chosen]["dev_rollout_mean"]}


def load_discovery(disc_dir) -> dict:
    """The stored discovery of a family: support, chosen recipe, final coefficients and the prior (centres, weights)."""
    disc_dir = Path(disc_dir)
    disc = C.read_json(disc_dir / "discovery.json")
    z = np.load(disc_dir / "train_coefs.npz")
    return {"support": list(disc["final"]["support"]), "chosen": disc["chosen"], "recipe": RECIPES[disc["chosen"]],
            "coefs": z["coefs"], "rows": z["rows"], "labels": z["labels"], "centres": z["centres"], "weights": z["weights"],
            "files": {"discovery.json": C.sha256_file(disc_dir / "discovery.json"), "train_coefs.npz": C.sha256_file(disc_dir / "train_coefs.npz")}}


# ---------------------------------------------------------------------------------------------------------- policy
def obs_features(u0: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Statistics of the observed values only (hidden values never read)."""
    f = []
    for u, m in zip(u0, masks):
        v = u[m]
        f.append([v.std(), np.abs(v).mean(), np.abs(v).max(), (v ** 2).mean(), v.mean()])
    return np.asarray(f, dtype=np.float64)


def prior_labels_of(d, rows, recipe, idx, prior) -> np.ndarray:
    """Cluster of a development record's own fitted coefficients (reporting the classifier's accuracy only)."""
    c = refit(d, rows, recipe, "0-3", idx)
    x = np.asarray(prior["centres"])
    sd = np.maximum(np.std(c, 0), 1e-12)
    return ((c[:, None, :] - x[None]) ** 2 / sd ** 2).sum(2).argmin(1)


def step_policy(d, disc_dir, out, device: str = "cpu", *, threads: int | None = None) -> dict:
    """Policies P1-P3 on the development records (pf5/discover.py:401-456). The development prior comes from the
    development-training coefficients of the chosen recipe and support (never from the final 1,800-record prior). Writes
    policy.json once into ``out``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    disc = C.read_json(Path(disc_dir) / "discovery.json")
    recipe = RECIPES[disc["chosen"]]
    support = disc["final"]["support"]
    names = term_names(d["family"], d["dim"])
    idx = [names.index(t) for t in support]
    ctr = refit(d, d["dev_train"], recipe, "0-3", idx)
    k = prior_k(d)
    prior = prior_of(ctr, k)
    solver = solver_of(d, device, threads)
    tgt = d["traj"][d["dev_val"], 1:4].astype(np.float64)
    res = {"family": d["family"], "support": support, "recipe": disc["chosen"], "k": k, "views": {}}
    feats_tr, labels_tr = [], []
    views = KS.PRIMARY if d["dim"] == 1 else DA.VIEWS
    for v in views:
        m_tr = DA.view_masks(d, d["dev_train"], v)
        feats_tr.append(obs_features(d["traj"][d["dev_train"], 0].astype(np.float64), m_tr))
        labels_tr.append(prior["labels"])
    Xf = np.concatenate(feats_tr)
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-12
    Y = np.eye(k)[np.concatenate(labels_tr)]
    Z = np.c_[(Xf - mu) / sd, np.ones(len(Xf))]
    W = np.linalg.solve(Z.T @ Z + 1e-2 * np.eye(Z.shape[1]), Z.T @ (2 * Y - 1))
    tot = {"P1": [], "P2": [], "P3": []}
    for v in views:
        u_init, m, info = DA.cov_init(d, d["dev_train"], d["dev_val"], v, select=(d["dev_train"], d["dev_val"]))
        p1 = sum(float(prior["weights"][j]) * roll(d, solver, u_init, support, prior["centres"][j]) for j in range(k))
        mean_c = (prior["centres"] * prior["weights"][:, None]).sum(0)
        p2 = roll(d, solver, u_init, support, mean_c)
        if k > 1:
            zf = np.c_[(obs_features(d["traj"][d["dev_val"], 0].astype(np.float64), m) - mu) / sd, np.ones(len(d["dev_val"]))]
            logit = zf @ W
            pw = np.exp(4 * (logit - logit.max(1, keepdims=True)))
            pw /= pw.sum(1, keepdims=True)
            p3 = sum(pw[:, j][(slice(None),) + (None,) * (u_init.ndim)] * roll(d, solver, u_init, support, prior["centres"][j]) for j in range(k))
            acc = float((logit.argmax(1) == prior_labels_of(d, d["dev_val"], recipe, idx, prior)).mean())
        else:
            p3, acc = p2, None
        rv = {}
        for name, pr in (("P1", p1), ("P2", p2), ("P3", p3)):
            joint, hor, ok = score(pr, tgt)
            rv[name] = {"mean": float(np.nanmean(joint)) if ok.any() else None, "failed": int((~ok).sum())}
            tot[name].append(rv[name]["mean"] if rv[name]["mean"] is not None else np.inf)
        rv["classifier_accuracy_vs_dev_val_clusters"] = acc
        rv["cov"] = {"reg": info["reg"]}
        res["views"][v] = rv
    scores = {kk: float(np.mean(vv)) for kk, vv in tot.items()}
    chosen = min(sorted(scores), key=lambda kk: (scores[kk], kk))  # ties keep P1
    res.update({"scores": scores, "chosen": chosen, "rule": RULE_POLICY,
                "classifier": {"mu": mu.tolist(), "sd": sd.tolist(), "W": W.tolist(), "temperature": P3_TEMPERATURE} if k > 1 else None,
                "dev_prior": {"centres": prior["centres"].tolist(), "weights": prior["weights"].tolist()}, "utc": C.utc()})
    C.write_json_once(out / "policy.json", res)
    return {"family": d["family"], "scores": scores, "chosen": chosen}


def policy_forecast(d, solver, u_init, support, centres, weights, policy: dict, masks, u_obs) -> np.ndarray:
    """Frozen parameter policy (pf5/encoders.py:204-219): P1 prior predictive average, P2 mean coefficient, P3
    observation-conditioned weights. ``u_obs``: the records' frame 0, of which only the observed cells (``masks``) are read
    by :func:`obs_features`."""
    k = len(weights)
    if policy["chosen"] == "P2" or k == 1:
        mean_c = (np.asarray(centres) * np.asarray(weights)[:, None]).sum(0)
        return roll(d, solver, u_init, support, mean_c)
    if policy["chosen"] == "P3":
        cl = policy["classifier"]
        f = obs_features(u_obs, masks)
        z = np.c_[(f - np.asarray(cl["mu"])) / np.asarray(cl["sd"]), np.ones(len(f))]
        logit = z @ np.asarray(cl["W"])
        pw = np.exp(cl["temperature"] * (logit - logit.max(1, keepdims=True)))
        pw /= pw.sum(1, keepdims=True)
        return sum(pw[:, j][(slice(None),) + (None,) * u_init.ndim] * roll(d, solver, u_init, support, centres[j]) for j in range(k))
    return sum(float(weights[j]) * roll(d, solver, u_init, support, centres[j]) for j in range(k))


# ---------------------------------------------------------------------------------------------------------- integral variant
def step_integral(d, disc_dir, out, device: str = "cpu", iters: int = 6, *, per_regime: int = 40, threads: int | None = None) -> dict:
    """Named sensitivity variant (contract variant_integral; never the primary; pf5/discover.py:228-340): trajectory-matching
    refit of each record's coefficients on the chosen support. Start: the primary per-record least-squares fit (frames 0-3,
    chosen recipe). Objective: the frames 1-3 rollout residual from the record's own complete frame 0, each frame scaled by
    its norm. Levenberg-Marquardt per record, forward-difference Jacobian (relative step 1e-4), fixed substeps per batch (1.5 x
    the start's choice), a step kept only when it lowers that record's objective. Records: the development validation
    records (2-D: the first ``per_regime`` of each regime in development order; KS: all 300). No test record is read."""
    import math as _m
    import torch
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    disc = C.read_json(Path(disc_dir) / "discovery.json")
    recipe = RECIPES[disc["chosen"]]
    support = disc["final"]["support"]
    names = term_names(d["family"], d["dim"])
    idx = [names.index(t) for t in support]
    rows = np.asarray(d["dev_val"])
    rows_label = "development validation, all %d" % len(rows)
    if d["dim"] == 2:
        per = int(per_regime)
        rg_all = [d["metas"][int(i)]["regime"] for i in rows]
        keep = sorted(k for g in ("low", "medium", "high") for k in [j for j, r in enumerate(rg_all) if r == g][:per])
        rows = rows[keep]
        rows_label = "development validation, the first %d of each regime in development order (%d records)" % (per, len(rows))
    c_lsq = refit(d, rows, recipe, "0-3", idx)
    solver = solver_of(d, device, threads)
    u0 = d["traj"][rows, 0].astype(np.float64)
    tgt = d["traj"][rows, 1:4].astype(np.float64)
    n, s_n = len(rows), len(support)
    tn = np.sqrt((tgt.reshape(n, 3, -1) ** 2).sum(2)).clip(min=C.EPS)
    bs = 32
    subs = {}
    if d["dim"] == 2:
        for s0 in range(0, n, bs):
            ut = torch.as_tensor(u0[s0:s0 + bs], device=solver.device, dtype=torch.float64)
            ct = torch.as_tensor(c_lsq[s0:s0 + bs], device=solver.device, dtype=torch.float64)
            nl = solver.split(support, ct)[1]
            subs[s0] = min(L2.MAX_SUBSTEPS, int(_m.ceil(1.5 * solver.choose_substeps(ut, nl, ct, d["dt"])))) if nl else None

    def predict(c):
        p = np.empty_like(tgt)
        with torch.no_grad():
            for s0 in range(0, n, bs):
                if d["dim"] == 1:
                    p[s0:s0 + bs] = L1.rollout_np(solver, u0[s0:s0 + bs], support, c[s0:s0 + bs], d["dt"], 3)
                else:
                    ut = torch.as_tensor(u0[s0:s0 + bs], device=solver.device, dtype=torch.float64)
                    p[s0:s0 + bs] = solver.rollout(ut, support, c[s0:s0 + bs], d["dt"], 3, substeps=subs[s0]).cpu().numpy()
        return p

    def resid(p):
        return ((p - tgt).reshape(n, 3, -1) / tn[:, :, None]).reshape(n, -1)

    def loss(r):
        v = (r ** 2).sum(1)
        v[~np.isfinite(v)] = np.inf
        return v

    c = c_lsq.copy()
    r = resid(predict(c))
    f = loss(r)
    f_start = f.copy()
    lam = np.full(n, 1e-3)
    hist = [float(np.mean(np.sqrt(f[np.isfinite(f)] / 3.0)))]
    accepted = 0
    for it in range(iters):
        ok = np.isfinite(f)
        J = np.zeros((n, s_n, r.shape[1]))
        for j in range(s_n):
            h = 1e-4 * np.maximum(np.abs(c[:, j]), 1e-6)
            cj = c.copy()
            cj[:, j] += h
            J[:, j] = (resid(predict(cj)) - r) / h[:, None]
        JtJ = np.einsum("nsk,ntk->nst", J, J)
        Jtr = np.einsum("nsk,nk->ns", J, r)
        A = JtJ + lam[:, None, None] * np.einsum("ns,st->nst", np.diagonal(JtJ, axis1=1, axis2=2) + 1e-30, np.eye(s_n))
        step = np.zeros_like(c)
        for k in range(n):
            if ok[k] and np.all(np.isfinite(A[k])):
                try:
                    step[k] = -np.linalg.solve(A[k], Jtr[k])
                except np.linalg.LinAlgError:
                    step[k] = 0.0
        c_try = c + step
        r_try = resid(predict(c_try))
        f_try = loss(r_try)
        better = f_try < f
        accepted += int(better.sum())
        c[better], r[better], f[better] = c_try[better], r_try[better], f_try[better]
        lam = np.where(better, lam / 3.0, lam * 4.0)
        hist.append(float(np.mean(np.sqrt(f[np.isfinite(f)] / 3.0))))
        del J
        if hist[-2] - hist[-1] < 1e-4 * hist[-2]:
            break
    p_lsq, p_int = predict(c_lsq), predict(c)
    j1, _, ok1 = score(p_lsq, tgt)
    j2, _, ok2 = score(p_int, tgt)
    rep = {"family": d["family"], "variant": "integral (trajectory-matching) refit", "rows": rows_label, "n": n, "support": support,
           "recipe": disc["chosen"], "iterations": iters, "accepted_steps": accepted, "objective_rms_by_iteration": hist,
           "records_improved": int((f < f_start).sum()),
           "coef_error_vs_generator_lsq": truth_error(d, rows, support, c_lsq), "coef_error_vs_generator_integral": truth_error(d, rows, support, c),
           "rollout_true_u0_lsq": {"mean": float(np.nanmean(j1)) if ok1.any() else None, "failed": int((~ok1).sum())},
           "rollout_true_u0_integral": {"mean": float(np.nanmean(j2)) if ok2.any() else None, "failed": int((~ok2).sum())},
           "coef_mean_lsq": c_lsq.mean(0).tolist(), "coef_mean_integral": c.mean(0).tolist(), "seconds": round(time.time() - t0, 1),
           "label": "sensitivity variant (labelled); never the primary"}
    if d["dim"] == 2:
        rg = np.array([d["metas"][int(i)]["regime"] for i in rows])
        rep["coef_by_true_regime_integral"] = {g: {t: {"mean": float(c[rg == g, j].mean()), "sd": float(c[rg == g, j].std())} for j, t in enumerate(support)}
                                               for g in ("low", "medium", "high")}
        rep["coef_by_true_regime_lsq"] = {g: {t: {"mean": float(c_lsq[rg == g, j].mean()), "sd": float(c_lsq[rg == g, j].std())} for j, t in enumerate(support)}
                                          for g in ("low", "medium", "high")}
    path = out / "integral_variant_coefs.npz"
    if path.exists():
        raise FileExistsError("%s exists; bench results are never overwritten" % path)
    np.savez_compressed(path, rows=rows, coefs_lsq=c_lsq, coefs_integral=c)
    C.write_json_once(out / "integral_variant.json", rep)
    return {"family": d["family"], "accepted": accepted, "rms": hist,
            "coef_err_lsq": (rep["coef_error_vs_generator_lsq"] or {}).get("mean_rel_error_true_terms"),
            "coef_err_integral": (rep["coef_error_vs_generator_integral"] or {}).get("mean_rel_error_true_terms")}


__all__ = ["COHORTS", "P3_TEMPERATURE", "POLICIES", "PRIOR_K", "RECIPES", "RULE_POLICY", "RULE_RECIPE", "conditional_check", "design",
           "discover", "lib_of", "load_discovery", "obs_features", "policy_forecast", "pool_map", "prior_clusters", "prior_k", "prior_labels_of",
           "prior_of", "refit", "roll", "score", "solver_of", "step_discover", "step_integral", "step_policy", "stridge", "term_names",
           "time_derivative", "train_stridge", "truth_error"]
