"""Post-hoc October analyses E1, E2 and E5 (components A07, A08, F10); analysis keys ``e1_rpb_ood``, ``e2_dc_transfer``,
``e5_compose``. ``run(config)`` dispatches on ``config["analysis"]``.

The numerics are ports of the campaign modules (own code of the PDE-OBS authors; local copies under
<workspace>/PDE-OBS/experiments/supp-20261001/code, cited as file:line), operation by operation: float32 storage / float64
arithmetic, reduction orders, solvers, regulariser grids, constants and tie rules. Library functions that ARE the
campaign arithmetic are reused unchanged, never copied: ``pdeobs.revision.classical`` (rel, gappy_coeffs; byte-identical
to the campaign stack), ``pdeobs.bench.classical`` (pod_eig, ridge_multi, cov_multi: the one bench port of
rev8k/v2classical.py / nclassical.py), ``pdeobs.revision.dc.dc_split`` (E03; the lines of rev8k/evalblock.py:92-97),
``pdeobs.revision.scoring.strict_score`` (E02; evalblock.py:104-135), ``pdeobs.revision.fill.nearest_index``
(rev8k/fill.py:30-68), ``pdeobs.revision.stats`` (E06).

E1 (A07)  rev8k/rpbdiag.py: why the validation-selected linear references blow up on the external RPB OOD records.
  populations   norms and radial power-spectrum band fractions of u and of the source f (f is read for this description
                only; it is never a predictor input)                          rpbdiag.py:29-52, 79-90
  basis         centred POD of the 1,024 training fields (pod_eig: float64 syevr of the Gram matrix), the numerically
                non-zero modes (s > 1e-10 s_0) with the eigenvalue prior lam = s^2 / (N - 1)
                                                                              rpbdiag.py:91-96; v2classical.py:32, 65-97
  curves        covariance (cov_multi; lam = alpha * trace(S C S^T) / K, alpha = 0 the minimum-norm solve) and gappy POD
                at the selected rank over ALPHAS, for validation / test / ood and every view
                                                                              rpbdiag.py:98-121, 147-149; nclassical.py:45-91
  at_reported   relative error, RMSE, norms, observation residual, cond(S C S^T + lam I), an independent K-space solve and
                the representation split ||u - u_hat||^2 = ||(I - V V^T)(u - mu)||^2 + ||a* - a_hat||^2
                                                                              rpbdiag.py:122-146, 150-151
  Rule: the reported setting is the V4cls__poisson__rpb VALIDATION selection (rpbdiag.py:74-75). Every curve is a post-hoc
  diagnostic: OOD (and test) never select anything.
E2 (A08)  rev8k/dcscore.py: data-consistent / hidden-region re-scoring of stored static prediction blocks (no model run).
  block         obs / hid / hid_rel per record with the common full-field denominator (raw^2 = obs^2 + hid^2; hid = the
                error of the data-consistent prediction), hid_rel with its own denominator: dc_metrics (evalblock.py:74-101)
                over dc_split; the stored score re-derived as a check (strict_score); expected ids dcscore.py:90
  D / C         per (model family, seed): D = mean of the specialists' matched block means, C = mean of their off-pattern
                block means, C / D, C - D, and the mixtures' means, under raw, hid and hid_rel (dcscore.py:98-127)
  modes         published (D / C from the published block means), per_record (block means from the stored per-record files:
                e2_per_record.json + the runs' score.json), blocks (re-score the stored .h5 prediction blocks against the
                V2 / RPB targets read through bench.data)
  Optional E06 extension (not in the published E2): intervals of D, C, C / D, C - D under the three metrics from ONE
  resample matrix per (family, seed) population (revision.stats.matched_offpattern).
E5 (F10)  rev8k/e5compose.py: NS rough composition reference. The u0 of the partial observation is reconstructed
  (covariance prior fitted on the 9,000 training u0, rank 2,048, FP64; reg chosen on validation; or nearest-observation
  fill), then forecast by the FROZEN full-input V4-E FNO (cell full_nuhidden) fed on the full layout U16384.
  fit / recon   e5compose.py:63-85 (torch, any device; the campaign ran it on the GPU)
  selection     e5compose.py:93-108 (validation; mean u0 error over U256 / C256 / L256; np.argmin = first minimum)
  u0 test       e5compose.py:110-131 (cov at the selected reg; nearest = rev8k.fill on the periodic grid)
  forecast      e5compose.py:135-179 (input override of frame 0, the hidden parameter slot of supp/data.py:194-198, 492-515,
                the strict scorer); loader over pdeobs.revision.models.build_model / NormWrap (supp/train.py:144-159)
  Labels: diag:e5_compose_cov, diag:e5_compose_nearest (true_full: diag:true_u0_fullstate); method status
  privileged_diagnostic: these arms are never ranked (pdeobs.bench.stats.rank refuses them).
Labels travel with every result (component, cohort, method status, permissions); non-finite values are kept and counted.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..catalog import Unavailable
from ..classical import CHUNK, cov_multi, pod_eig, ridge_multi  # noqa: F401 - one implementation of the campaign kernels (see below)
from ..data import check_selection_population

ANALYSES = ("e1_rpb_ood", "e2_dc_transfer", "e5_compose")
COMPONENTS = {"e1_rpb_ood": "A07", "e2_dc_transfer": "A08", "e5_compose": "F10"}
PUBLISHED = {"e1": "e1_rpb_ood_diagnostics.json", "e2": "e2_data_consistent_transfer.json", "e5": "e5_composition_reference.json"}

# ---------------------------------------------------------------------------------------------------------------- kernels
# The October kernels E1 uses (rev8k/nclassical.py:45-91: _psd_eig, _apply, ridge_multi, cov_multi; rev8k/v2classical.py:32,
# 65-97: CHUNK, _rows, pod_eig) have ONE implementation since the phase-2 merge: pdeobs.bench.classical (part A), whose bodies
# were byte-identical to the copies part C had here. They are imported above and stay importable from this module
# (cov_multi, pod_eig, ridge_multi, CHUNK). CHUNK is read by pod_eig from pdeobs.bench.classical (patch it there).


# ---------------------------------------------------------------------------------------------------------------- E1 (A07)
E1_VIEWS = ("U256", "C256", "U1024", "C1024", "G256")                     # rev8k/rpbdiag.py:24
E1_ALPHAS = (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0)              # rpbdiag.py:25
E1_BANDS = ((0, 4), (4, 8), (8, 16), (16, 24), (24, 33))                  # rpbdiag.py:26
E1_PARTS = ("train", "validation", "test", "ood")                         # rpbdiag.py:79
E1_CURVE_PARTS = ("validation", "test", "ood")                            # rpbdiag.py:98
E1_DIAG = ("rel", "rmse", "t_norm", "p_norm", "obs_resid", "cond", "kspace_vs_latent", "proj_resid", "coef_err", "split_check",
           "gappy_rel")                                                    # rpbdiag.py:106-107
E1_ENERGY_RANKS = (16, 64, 128, 256, 512)                                 # rpbdiag.py:96
E1_KEEP = 1e-10                                                            # rpbdiag.py:93
E1_DATASET = "rpb:poisson_rpb_ref128"                                     # v2_poisson_rpb_ref128 (rpbdiag.py:73), 64^2
E1_SELECTION_FILE = "runs/V4cls__poisson__rpb/v4_classical.json"          # rpbdiag.py:74
E1_LABELS = {"component": "A07", "analysis": "analysis:e1_rpb_ood", "cohort": "oct_v4", "dataset": E1_DATASET,
             "methods": {"cov": "method:cov_linear", "gappy": "method:gappy_pod_ridge"}, "method_status": "reference",
             "permissions": ["P-STAT"], "post_hoc": True, "selection_population": "validation",
             "evaluation_populations": list(E1_CURVE_PARTS),
             "source_field": "f is read for the population description only; it is never a predictor input"}
E1_RULES = {"selection": "the reported setting is the V4cls__poisson__rpb validation selection (rpbdiag.py:74-75); E1 selects nothing",
            "curves": "post-hoc sensitivity diagnostic over the alpha grid; OOD never selects anything",
            "failures": "a failed gappy solve scores inf (rpbdiag.py:118-121); dist() keeps non-finite values out of the statistics "
                        "and counts them (nonfinite)"}


def dist(v) -> dict[str, Any]:
    """rev8k/rpbdiag.py:29-37: statistics of the finite values (mean, median, p90 / p95 / p99, max, share above 1 and 10);
    the non-finite values are counted (``nonfinite``). No finite value: {"n": 0} (as the campaign)."""
    v = np.asarray(v, dtype=np.float64)
    f = v[np.isfinite(v)]
    if not f.size:
        return {"n": 0}
    return {"n": int(f.size), "nonfinite": int((~np.isfinite(v)).sum()), "mean": float(f.mean()), "median": float(np.median(f)),
            "p90": float(np.quantile(f, 0.9)), "p95": float(np.quantile(f, 0.95)), "p99": float(np.quantile(f, 0.99)),
            "max": float(f.max()), "share_gt1": float((f > 1).mean()), "share_gt10": float((f > 10).mean())}


def spectrum_bands(F, bands: Sequence[tuple[int, int]] = E1_BANDS) -> dict[str, float]:
    """rev8k/rpbdiag.py:40-52: mean fraction of the (mean-removed) power in radial wavenumber bands, fields F (N, n, n)."""
    n = F.shape[-1]
    k = np.fft.fftfreq(n) * n
    kr = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2)
    P = np.abs(np.fft.fft2(F - F.mean(axis=(1, 2), keepdims=True))) ** 2
    tot = P.sum(axis=(1, 2))
    out = {}
    for lo, hi in bands:
        sel = (kr >= lo) & (kr < hi)
        out[f"k{lo}-{hi}"] = float((P[:, sel].sum(1) / np.maximum(tot, 1e-300)).mean())
    return out


def e1_population(u, f=None) -> dict[str, Any]:
    """rev8k/rpbdiag.py:84-90 for one part: u (N, n, n) the solution fields, f (N, n, n) the stored source (optional; the
    population description only). Both are used as float64 (the exact upcast of the stored float32)."""
    U_ = np.asarray(u, dtype=np.float64)
    out: dict[str, Any] = {"records": int(U_.shape[0]), "u_norm": dist(np.sqrt((U_ ** 2).sum((1, 2))))}
    F_ = None if f is None else np.asarray(f, dtype=np.float64)
    if F_ is not None:
        out["f_norm"] = dist(np.sqrt((F_ ** 2).sum((1, 2))))
    out["u_spectrum_bands"] = spectrum_bands(U_)
    if F_ is not None:
        out["f_spectrum_bands"] = spectrum_bands(F_)
    return out


def e1_basis(X_train) -> dict[str, Any]:
    """rev8k/rpbdiag.py:91-96: POD of the training targets (float32 rows (N, HW), the stored dtype) at r_max = N; modes with
    s > 1e-10 s_0 kept; lam = s^2 / (N - 1); the energy captured at 16 / 64 / 128 / 256 / 512 modes."""
    Xtr = np.asarray(X_train)
    mu, U, s = pod_eig(Xtr, Xtr.shape[0])
    keep = s[:U.shape[1]] > E1_KEEP * s[0]
    U, lam = U[:, keep], (s[:U.shape[1]][keep] ** 2) / (Xtr.shape[0] - 1)
    summary = {"train_records": int(Xtr.shape[0]), "state_dim": int(Xtr.shape[1]), "modes_kept": int(U.shape[1]),
               "energy_at": {str(r): float((s[:r] ** 2).sum() / (s ** 2).sum()) for r in E1_ENERGY_RANKS if r <= len(s)}}
    return {"mu": mu, "U": U, "lam": lam, "s": s, "summary": summary}


def e1_records(fields, masks) -> tuple[np.ndarray, list, list]:
    """(X, M, Z) of rev8k/v2classical.py:39-62 (static, rep 0): X the float32 targets (N, HW), M the flat boolean masks
    (``_flat(mask).astype(bool)``), Z the observed values as float64."""
    f = np.asarray(fields, dtype=np.float32)
    X = f.reshape(f.shape[0], -1)
    M, Z = [], []
    for i in range(X.shape[0]):
        m = np.asarray(masks[i], dtype=np.float64).reshape(-1).astype(bool)
        M.append(m)
        Z.append(X[i][m].astype(np.float64))
    return X, M, Z


def e1_setting(setting: Mapping[str, Any]) -> dict[str, Any]:
    """The reported setting {cov_reg, gappy_rank, gappy_reg}. Its declared population (``population``, default validation)
    must be a selection population: a setting chosen on test or OOD is refused."""
    check_selection_population(str(setting.get("population", "validation")))
    return {"cov_reg": float(setting["cov_reg"]), "gappy_rank": int(setting["gappy_rank"]), "gappy_reg": float(setting["gappy_reg"])}


def read_v4_selection(path: str | Path) -> dict[str, Any]:
    """rev8k/rpbdiag.py:74-75: the V4cls__poisson__rpb validation selection (runs/V4cls__poisson__rpb/v4_classical.json)."""
    sel = json.loads(Path(path).read_text(encoding="utf-8"))["selection"]
    return {"cov_reg": float(sel["cov"]["reg"]), "gappy_rank": int(sel["gappy"]["rank"]), "gappy_reg": float(sel["gappy"]["reg"]),
            "population": "validation"}


def e1_view(X, M, Z, basis: Mapping[str, Any], setting: Mapping[str, Any], *, part: str,
            alphas: Sequence[float] = E1_ALPHAS) -> tuple[dict, dict | None, dict]:
    """rev8k/rpbdiag.py:104-151 for one (part, view): (curve, at-reported statistics or None for validation, per-record
    values {"cov": [[...] per alpha], "gappy": [...], "diag": {key: [...]}})."""
    import scipy.linalg as sl
    from ...revision import classical as C
    mu, U, lam = basis["mu"], basis["U"], basis["lam"]
    c_reg, g_rank, g_reg = float(setting["cov_reg"]), int(setting["gappy_rank"]), float(setting["gappy_reg"])
    ec: list[list[float]] = [[] for _ in alphas]
    eg: list[list[float]] = [[] for _ in alphas]
    diag: dict[str, list] = {k: [] for k in E1_DIAG}
    for j in range(len(X)):
        t = X[j].astype(np.float64)
        m = M[j]
        b = Z[j] - mu[m]
        SU = U[m]
        cs = cov_multi(SU, lam, b, list(alphas) + [c_reg])
        for a, c in enumerate(cs[:-1]):
            ec[a].append(C.rel(mu + U @ c, t))
        Ug = U[:, :g_rank]
        for a, alpha in enumerate(alphas):
            try:
                eg[a].append(C.rel(mu + Ug @ C.gappy_coeffs(Ug, mu, Z[j], m, alpha), t))
            except (FloatingPointError, np.linalg.LinAlgError):
                eg[a].append(float("inf"))
        if part == "validation":
            continue
        c = cs[-1]                                              # the reported covariance setting
        u_hat = mu + U @ c
        G0 = (SU * lam) @ SU.T
        K = G0.shape[0]
        lm = c_reg * float(np.trace(G0)) / K
        w = np.linalg.eigvalsh(G0)
        G = G0 + lm * np.eye(K)
        ck = lam * (SU.T @ sl.solve(G, b, assume_a="pos", check_finite=False))   # independent K-space path
        a_star = U.T @ (t - mu)
        diag["rel"].append(C.rel(u_hat, t))
        diag["rmse"].append(float(np.sqrt(np.mean((u_hat - t) ** 2))))
        diag["t_norm"].append(float(np.linalg.norm(t)))
        diag["p_norm"].append(float(np.linalg.norm(u_hat)))
        diag["obs_resid"].append(float(np.linalg.norm(u_hat[m] - Z[j]) / max(np.linalg.norm(Z[j]), 1e-300)))
        diag["cond"].append(float((max(w.max(), 0) + lm) / max(max(w.min(), 0) + lm, 1e-300)))
        diag["kspace_vs_latent"].append(float(np.linalg.norm(U @ (ck - c)) / max(np.linalg.norm(U @ c), 1e-300)))
        pr = float(np.linalg.norm((t - mu) - U @ a_star))
        ce = float(np.linalg.norm(a_star - c))
        diag["proj_resid"].append(pr / max(np.linalg.norm(t), 1e-300))
        diag["coef_err"].append(ce / max(np.linalg.norm(t), 1e-300))
        diag["split_check"].append(abs(np.sqrt(pr ** 2 + ce ** 2) - np.linalg.norm(u_hat - t)) / max(np.linalg.norm(u_hat - t), 1e-300))
        Ug = U[:, :g_rank]
        diag["gappy_rel"].append(C.rel(mu + Ug @ C.gappy_coeffs(Ug, mu, Z[j], m, g_reg), t))
    curve = {"cov": {str(a): {"mean": float(np.mean(e)), "median": float(np.median(e))} for a, e in zip(alphas, ec)},
             "gappy_rank_%d" % g_rank: {str(a): {"mean": float(np.mean(e)), "median": float(np.median(e))} for a, e in zip(alphas, eg)}}
    at = None if part == "validation" else {k: dist(x) for k, x in diag.items()}
    return curve, at, {"cov": ec, "gappy": eg, "diag": diag}


def e1_analysis(fields: Mapping[str, Any], masks: Mapping[str, Mapping[str, Any]], setting: Mapping[str, Any], *,
                sources: Mapping[str, Any] | None = None, views: Sequence[str] | None = None, alphas: Sequence[float] = E1_ALPHAS,
                per_record: dict | None = None) -> dict[str, Any]:
    """The E1 output (rpbdiag.py:76-151, the e1.json schema without task / seconds). fields[part] (N, n, n) float32 targets of
    train / validation / test / ood; sources[part] the stored source f; masks[part][view] (N, n, n) bool, or an exception for
    a layout that does not exist on the grid (recorded as skipped, rpbdiag.py:100-103). ``per_record`` (a dict) receives the
    per-record values per (part, view)."""
    rs = e1_setting(setting)
    out: dict[str, Any] = {"study": "e1", "reported_setting": rs, "alpha_grid": list(alphas), "populations": {}, "curves": {}, "at_reported": {}}
    for part in E1_PARTS:
        if part in fields:
            out["populations"][part] = e1_population(fields[part], None if sources is None else sources.get(part))
    if "train" not in fields:
        raise ValueError("E1 needs the training fields (the POD basis is fitted on the training split only)")
    tr = np.asarray(fields["train"], dtype=np.float32)
    basis = e1_basis(tr.reshape(tr.shape[0], -1))
    out["basis"] = basis["summary"]
    for part in E1_CURVE_PARTS:
        if part not in fields:
            continue
        for v in (views if views is not None else list((masks.get(part) or {}))):
            mk = (masks.get(part) or {}).get(v)
            if mk is None or isinstance(mk, BaseException):
                out["curves"].setdefault(part, {})[v] = {"skipped": str(mk) if mk is not None else "no masks"}
                continue
            X, M, Z = e1_records(fields[part], mk)
            curve, at, raw = e1_view(X, M, Z, basis, rs, part=part, alphas=alphas)
            out["curves"].setdefault(part, {})[v] = curve
            if at is not None:
                out["at_reported"].setdefault(part, {})[v] = at
            if per_record is not None:
                per_record[(part, v)] = raw
    return out


def e1_inputs_from_store(root: str | Path, *, repo_root: str | Path | None = None, parts: Sequence[str] = E1_PARTS,
                         views: Sequence[str] = E1_VIEWS, grid: int = 64) -> tuple[dict, dict, dict, dict]:
    """(fields, sources, masks, meta) of the converted RPB store through the public October harness (bench.data.dataset over
    pdeobs.revision.data.v2_split: the campaign's records in sorted-id order). u = trajectory[-1] (T = 1: the static target,
    float32 as stored), f = condition (rpbdiag.py:82-86); masks = v2masks.protocol_mask(view, poisson, parent, rep 0, 64),
    the function the campaign's apply_v2_protocol (and the public apply_layout) evaluates per parent."""
    from ...revision import v2masks as VM
    from ...revision.contracts import ids_sha256
    from ..data import dataset
    fields, sources, masks, meta = {}, {}, {}, {}
    for part in parts:
        rs = dataset(E1_DATASET, root=root, part=part, grid=grid, repo_root=repo_root)
        ds = rs.handle
        U_, F_, parents = [], [], []
        for i in range(len(ds)):
            s = ds.base[ds.indices[i]]
            U_.append(np.asarray(s.trajectory, dtype=np.float32)[-1, ..., 0])
            F_.append(np.asarray(s.condition, dtype=np.float32)[..., 0])
            parents.append(str(s.metadata.get("parent_id")))
        fields[part], sources[part] = np.stack(U_), np.stack(F_)
        meta[part] = {"records": len(ds), "ids_sha256": ids_sha256(rs.ids), "receipt": dict(rs.receipt)}
        if part in E1_CURVE_PARTS:
            masks[part] = {}
            for v in views:
                try:
                    masks[part][v] = np.stack([VM.protocol_mask(v, "poisson", p, rep=0, n=int(grid)) for p in parents])
                except ValueError as exc:
                    masks[part][v] = exc
    return fields, sources, masks, meta


def e1_final(e1: Mapping[str, Any]) -> dict[str, Any]:
    """The numeric content of results/revision_october/final_analyses/e1_rpb_ood_diagnostics.json: the e1.json sections with
    ``at_reported`` named ``at_reported_setting`` (the editorial strings are not regenerated)."""
    return {"reported_setting": e1["reported_setting"], "alpha_grid": e1["alpha_grid"], "basis": e1["basis"], "populations": e1["populations"],
            "at_reported_setting": e1["at_reported"], "curves": e1["curves"]}


def run_e1(config: Mapping[str, Any]) -> dict[str, Any]:
    """E1 entry. config: "reported_setting" {cov_reg, gappy_rank, gappy_reg[, population]} or "v4_classical" (the campaign's
    selection file); the data: "root" (converted RPB store; optional "repo_root") or "arrays" {"fields", "sources", "masks"};
    optional "views", "alphas", "published" (path; default the repository copy; False: no comparison)."""
    setting = config.get("reported_setting")
    if setting is None and config.get("v4_classical"):
        setting = read_v4_selection(config["v4_classical"])
    if setting is None:
        raise ValueError("E1 needs the reported (validation-selected) setting: 'reported_setting' or 'v4_classical'")
    views = list(config.get("views") or E1_VIEWS)
    alphas = tuple(float(a) for a in config.get("alphas", E1_ALPHAS))
    if config.get("arrays") is not None:
        arr = config["arrays"]
        fields, sources, masks, meta = arr["fields"], arr.get("sources"), arr["masks"], {"source": "arrays"}
    else:
        fields, sources, masks, meta = e1_inputs_from_store(config["root"], repo_root=config.get("repo_root"), views=views)
    e1 = e1_analysis(fields, masks, setting, sources=sources, views=views, alphas=alphas)
    out = {"analysis": "e1_rpb_ood", "component": "A07", "e1": e1, "final": e1_final(e1), "inputs": meta, "labels": dict(E1_LABELS),
           "rules": dict(E1_RULES)}
    pub = _published(config, "e1")
    if pub is not None:
        out["comparison"] = compare_tree(out["final"], {k: pub[k] for k in out["final"] if k in pub})
    return out


# ---------------------------------------------------------------------------------------------------------------- E2 (A08)
E2_DEFINITION = ("obs = ||M(p-t)||/||t||, hid = ||(1-M)(p-t)||/||t|| (= data-consistent prediction error), raw^2 = obs^2 + hid^2; "
                 "hid_rel = ||(1-M)(p-t)||/||(1-M)t||")                       # rev8k/dcscore.py:66-67
E2_METRICS = ("raw", "hid", "hid_rel")                                       # dcscore.py:111
OLD9 = ("R50", "R65", "R80", "BL", "LI", "H", "V", "BD", "CL")               # plan8k/<account>/tasks/E2dc__old__*.json
_E2_V2 = {"scope": "v2", "suite": "v2eval7", "blocks": ("U256__rep0", "C256__rep0", "L256__rep0", "U1024__rep0"),
          "specialists": ("U256", "C256", "L256")}
E2_TASKS: Mapping[str, Mapping[str, Any]] = {                                # the seven E2 task files (plan8k/make_final.py:31-54)
    "E2dc__v2__darcy__ell009": _E2_V2, "E2dc__v2__darcy__ell0025": _E2_V2,
    "E2dc__v2__poisson__ell009": _E2_V2, "E2dc__v2__poisson__ell0025": _E2_V2,
    "E2dc__old__darcy": {"scope": "old", "suite": "old9", "blocks": tuple(f"{v}__rep0" for v in OLD9), "specialists": OLD9},
    "E2dc__old__poisson": {"scope": "old", "suite": "old9", "blocks": tuple(f"{v}__rep0" for v in OLD9), "specialists": OLD9},
    "E2dc__rpb__test": {"scope": "rpb", "suite": "v2eval7", "blocks": ("U256__rep0", "C256__rep0", "U1024__rep0", "C1024__rep0", "G256__rep0"),
                        "specialists": ("U256", "C256")},
}
E2_COHORTS = {"P4": "oct_v2", "P5": "oct_v2", "V4C": "oct_v4", "H2": "oct_old", "P2": "oct_old",   # H2 / P2: ONE study (catalog
              "RPB": "oct_v4", "RPBn": "oct_v4"}                                                  # STUDY_COMPONENTS "H2/P2")
E2_RULES = {"scorer": "E03: pdeobs.revision.dc.dc_split (the arithmetic of rev8k/evalblock.py:92-97); the stored score re-derived with "
                      "pdeobs.revision.scoring.strict_score (E02)",
            "population": "v2 / old: the block's records among the slice's test ids; rpb: every test id (dcscore.py:90)",
            "D_C": "per (family, seed): means over the specialists of their block means (dcscore.py:98-127); seeds are never pooled",
            "intervals": "optional bench extension (E06: one resample matrix per (family, seed) population); not part of the published E2"}


def e2_family(rid: str, method: Any, scope: str) -> str:
    """rev8k/dcscore.py:103-104 (H2 / P2 share the 9-view matrix of the old data)."""
    return f"old__{rid.split('__')[1]}__{method}" if scope == "old" else "__".join(rid.split("__")[:2] + [str(method)])


def e2_dc_block(pred_ids, pred, mask, target_ids, target, expected_ids) -> dict[str, Any] | None:
    """rev8k/evalblock.py:74-101 (dc_metrics): the data-consistency split per record, aligned by id, computed by the E03
    library function dc_split (the same lines). None when there is no mask, an expected id is missing, or the shapes differ."""
    from ...revision.dc import dc_split
    if mask is None:
        return None
    pi = {i: k for k, i in enumerate(pred_ids)}
    ti = {i: k for k, i in enumerate(target_ids)}
    if not all(i in pi and i in ti for i in expected_ids):
        return None
    n = len(expected_ids)
    p = np.asarray(pred)[[pi[i] for i in expected_ids]].astype(np.float64).reshape(n, -1)
    t = np.asarray(target)[[ti[i] for i in expected_ids]].astype(np.float64).reshape(n, -1)
    m = (np.asarray(mask)[[pi[i] for i in expected_ids]].reshape(n, -1) > 0.5)
    if not (p.shape == t.shape == m.shape):
        return None
    dc = dc_split(p, t, m)
    raw, obs, hid, hid_rel = dc["raw"], dc["obs"], dc["hid"], dc["hid_rel"]
    return {"mean": {"raw": float(raw.mean()), "obs": float(obs.mean()), "hid": float(hid.mean()), "hid_rel": float(hid_rel.mean())},
            "median": {"raw": float(np.median(raw)), "hid": float(np.median(hid)), "hid_rel": float(np.median(hid_rel))},
            "observed_fraction": float(m.mean()),
            "per_record": [[i, float(a), float(b), float(c)] for i, a, b, c in zip(expected_ids, obs, hid, hid_rel)],
            "per_record_raw": [[i, float(r)] for i, r in zip(expected_ids, raw)]}


def e2_block(n: int, stored_check: Any, dc: Mapping[str, Any]) -> dict[str, Any]:
    """The block entry of e2.json (dcscore.py:95): n, stored_check, mean, median, observed_fraction."""
    return {"n": int(n), "stored_check": stored_check, **{k: v for k, v in dc.items() if k not in ("per_record", "per_record_raw")}}


def e2_block_from_per_record(dc_rows: Sequence[Sequence[Any]], raw: Mapping[str, float], *,
                             observed_fraction: float | None = None) -> dict[str, Any]:
    """A block entry from the stored per-record values: dc_rows [[id, obs, hid, hid_rel], ...] in the scorer's order
    (e2_per_record.json) and the stored strict per-record errors {id: raw} (score.json per_record; the same float64
    arithmetic as dc_metrics' raw, evalblock.py:126-128 vs :92-97). Means / medians as dc_metrics (evalblock.py:98-99);
    ``observed_fraction`` needs the masks (None: not recomputed)."""
    ids = [str(r[0]) for r in dc_rows]
    obs = np.asarray([float(r[1]) for r in dc_rows], dtype=np.float64)
    hid = np.asarray([float(r[2]) for r in dc_rows], dtype=np.float64)
    hid_rel = np.asarray([float(r[3]) for r in dc_rows], dtype=np.float64)
    rw = np.asarray([float(raw[i]) for i in ids], dtype=np.float64)
    dc = {"mean": {"raw": float(rw.mean()), "obs": float(obs.mean()), "hid": float(hid.mean()), "hid_rel": float(hid_rel.mean())},
          "median": {"raw": float(np.median(rw)), "hid": float(np.median(hid)), "hid_rel": float(np.median(hid_rel))},
          "observed_fraction": observed_fraction}
    return e2_block(len(ids), float(rw.mean()), dc)


def e2_dc_table(runs: Mapping[str, Mapping[str, Any]], *, scope: str, blocks: Sequence[str], specialists: Sequence[str] | None = None,
                rep_suffix: str = "rep0", **_: Any) -> dict[str, dict]:
    """rev8k/dcscore.py:98-127: per (family, seed) with every specialist present, D / C / C_over_D / C_minus_D under raw, hid
    and hid_rel from the block means, and mixture_<MX*> = the mixture's mean over the specialists' layouts."""
    views = list(blocks)
    spec = list(specialists) if specialists else [b.split("__")[0] for b in views]
    groups: dict[tuple[str, Any], dict[str, Any]] = {}
    for rid, rec in runs.items():
        fam = e2_family(rid, rec["method"], scope)
        groups.setdefault((fam, rec["seed"]), {})[str(rec["protocol"])] = rec
    summ = {}
    for (fam, seed), protos in sorted(groups.items(), key=lambda x: (x[0][0], str(x[0][1]))):
        if not all(p in protos for p in spec):
            continue
        r: dict[str, dict] = {}
        for metric in E2_METRICS:
            try:
                d = [protos[p]["blocks"][f"{p}__{rep_suffix}"]["mean"][metric] for p in spec]
                c = [protos[p]["blocks"][f"{q}__{rep_suffix}"]["mean"][metric] for p in spec for q in spec if q != p]
            except (KeyError, TypeError):
                continue
            r[metric] = {"D": float(np.mean(d)), "C": float(np.mean(c)), "C_over_D": float(np.mean(c) / max(np.mean(d), 1e-300)),
                         "C_minus_D": float(np.mean(c) - np.mean(d))}
        mx = [p for p in protos if p.startswith("MX")]
        for m in mx:
            for metric in E2_METRICS:
                try:
                    r.setdefault(metric, {})["mixture_" + m] = float(np.mean([protos[m]["blocks"][f"{q}__{rep_suffix}"]["mean"][metric]
                                                                              for q in spec]))
                except (KeyError, TypeError):
                    pass
        summ[f"{fam}__s{seed}"] = r
    return summ


def e2_labels(runs: Mapping[str, Mapping[str, Any]], scope: str) -> dict[str, dict]:
    """Labels of every D / C entry: family, seed, method, campaign cohort (run-id prefix), catalogue cohort, seed status."""
    from ..stats import FORMAL_SEEDS
    out: dict[str, dict] = {}
    for rid, rec in runs.items():
        fam = e2_family(rid, rec["method"], scope)
        pre = rid.split("__")[0]
        key = f"{fam}__s{rec['seed']}"
        sd = rec.get("seed")
        status = "unknown" if sd is None else ("formal" if int(sd) in FORMAL_SEEDS else "outside the formal seeds")
        lab = out.setdefault(key, {"family": fam, "seed": sd, "method": rec["method"], "campaign_cohorts": [],
                                   "cohort": E2_COHORTS.get(pre), "seed_status": status})
        if pre not in lab["campaign_cohorts"]:
            lab["campaign_cohorts"].append(pre)
        if E2_COHORTS.get(pre) != lab["cohort"]:
            lab["cohort"] = "MIXED (refused for pooling)"
    return out


def e2_transfer(errors: Mapping[str, Mapping[tuple[str, str], Mapping[str, float]]], layouts: Sequence[str], res) -> dict[str, Any]:
    """D, C, C / D, C - D with intervals under each metric (E06: pdeobs.revision.stats.matched_offpattern), every metric on the
    SAME resample matrix ``res``. errors[metric][(train, test)] = {record id: error} of ONE (family, seed)."""
    from ...revision.contracts import ids_sha256
    from ...revision.stats import matched_offpattern
    out: dict[str, Any] = {}
    for metric, cells in errors.items():
        need = [(p, q) for p in layouts for q in layouts]
        missing = [c for c in need if c not in cells]
        if missing:
            raise ValueError(f"{metric}: transfer cells missing {missing[:5]}")
        vec = {c: res.vector({str(k): float(v) for k, v in cells[c].items()}) for c in need}
        out[metric] = matched_offpattern(vec, list(layouts), res)
    out["population"] = {"n": len(res.ids), "ids_sha256": ids_sha256(res.ids), "regimes": dict(res.regimes), "B": int(res.R.shape[0])}
    return out


def e2_errors_from_reports(reports: Mapping[tuple[str, str], Any]) -> tuple[dict[str, dict], dict[str, Any]]:
    """Per-record errors under raw / hid / hid_rel from bench ScoreReports of the E03 scorer rev8k_stationary_1 (keys
    (train layout, test layout); one model family and seed). raw and hid come from its stationary_diagnostics columns
    (raw, hidden; np.linalg.norm arithmetic, <= 1 ulp from dc_split), hid_rel from dc_split. Cohorts must agree."""
    from ..records import PoolingError
    cohorts = {str((r.labels or {}).get("cohort")) for r in reports.values()}
    if len(cohorts) > 1:
        raise PoolingError(f"transfer cells from different cohorts {sorted(cohorts)} are never pooled")
    errors: dict[str, dict] = {m: {} for m in E2_METRICS}
    for cell, rep in reports.items():
        if rep.scorer != "rev8k_stationary_1" or not rep.valid:
            raise ValueError(f"{cell}: a valid rev8k_stationary_1 report is needed (got {rep.scorer} / {rep.status})")
        errors["raw"][cell] = {i: r["raw"] for i, r in rep.per_record.items()}
        errors["hid"][cell] = {i: r["hidden"] for i, r in rep.per_record.items()}
        errors["hid_rel"][cell] = {i: r["hid_rel"] for i, r in rep.per_record.items()}
    return errors, {"cohort": next(iter(cohorts)) if cohorts else None, "scorer": "rev8k_stationary_1"}


def read_block_h5(path: str | Path) -> tuple[list[str], np.ndarray, np.ndarray | None, dict]:
    """A stored prediction block (rev8k/evalblock.py:153-159): ids, FP32 predictions, the contract, and the input masks,
    bit-packed on the last axis (dcscore.py:84-89). Returns (ids, prediction, mask or None, contract)."""
    import h5py
    with h5py.File(path, "r") as f:
        ids = [x.decode("utf-8") for x in f["ids"][()]]
        pred = f["prediction"][()]
        contract = json.loads(f.attrs["contract"])
        mask = None
        if "mask" in f:
            shp = json.loads(f.attrs["mask_shape"])
            mask = np.unpackbits(f["mask"][()], axis=-1)[..., :shp[-1]].reshape(shp).astype(bool)
    return ids, pred, mask, contract


def read_e2_per_record(path: str | Path) -> dict[str, dict[str, list]]:
    """runs/<E2 task>/e2_per_record.json (dcscore.py:132-134): {run id: {block label: [[id, obs, hid, hid_rel], ...]}}."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _task_runs(root: Path, task: str, task_file: str | Path | None, published_task: Mapping[str, Any] | None) -> tuple[list, str]:
    cands = [Path(task_file)] if task_file else [root / "queue" / "tasks" / f"{task}.json", root / "queue" / "done" / f"{task}.json"]
    for p in cands:
        if p.is_file():
            t = json.loads(p.read_text(encoding="utf-8"))
            if "runs" in t:
                return [(str(r[0]), r[1]) for r in t["runs"]], str(p)
    if published_task is not None:
        return [(rid, None) for rid in published_task.get("runs", {})], "run ids of the published block"
    raise FileNotFoundError(f"{task}: no task file (queue/tasks/{task}.json) and no published run list")


def _run_dir(rid: str, rroot: Any, roots: Sequence[Path]) -> Path | None:
    for r in ([Path(rroot)] if rroot else []) + list(roots):
        d = Path(r) / "runs" / rid
        if d.is_dir():
            return d
    return None


def _run_meta(rd: Path | None, rid: str, published_task: Mapping[str, Any] | None) -> dict | None:
    if rd is not None and (rd / "identity.json").is_file():
        return json.loads((rd / "identity.json").read_text(encoding="utf-8"))["task"]           # dcscore.py:19-20, 73
    pub = ((published_task or {}).get("runs") or {}).get(rid)
    return None if pub is None else {k: pub.get(k) for k in ("protocol", "method", "seed")}


def e2_from_published(published_task: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, Any]:
    """D / C recomputed from the block means of a published E2 block (the e2.json runs)."""
    runs = published_task["runs"]
    return {"D_C": e2_dc_table(runs, **dict(spec)), "labels": e2_labels(runs, spec["scope"])}


def e2_from_per_record(root: str | Path, task: str, *, spec: Mapping[str, Any] | None = None, run_roots: Sequence[str | Path] = (),
                       task_file: str | Path | None = None, published_task: Mapping[str, Any] | None = None,
                       observed_fraction: Mapping[tuple[str, str], float] | None = None) -> tuple[dict[str, Any], dict]:
    """The E2 block of one task from stored per-record files: <root>/runs/<task>/e2_per_record.json (obs, hid, hid_rel) and
    each run's eval/<suite>/<label>.score.json (raw = the stored strict per-record error); run order and roots from the task
    file (queue/tasks/<task>.json), else the published run list with ``run_roots``. Returns (e2 block, per-record data)."""
    spec = dict(spec or E2_TASKS[task])
    root = Path(root)
    per = read_e2_per_record(root / "runs" / task / "e2_per_record.json")
    runs_list, runs_source = _task_runs(root, task, task_file, published_task)
    roots = [root] + [Path(r) for r in run_roots]
    out: dict[str, Any] = {"study": "e2", "scope": spec["scope"], "suite": spec["suite"], "definition": E2_DEFINITION, "runs": {},
                           "missing": []}
    pr: dict[str, dict] = {}
    for rid, rroot in runs_list:
        rd = _run_dir(rid, rroot, roots)
        meta = _run_meta(rd, rid, published_task)
        if meta is None:
            out["missing"].append([rid, "no identity"])
            continue
        rec: dict[str, Any] = {"protocol": meta.get("protocol"), "method": meta.get("method"), "seed": meta.get("seed"), "blocks": {}}
        for lab in spec["blocks"]:
            rows = (per.get(rid) or {}).get(lab)
            sp = None if rd is None else rd / "eval" / spec["suite"] / f"{lab}.score.json"
            if rows is None:
                rec["blocks"][lab] = {"missing": True}
                continue
            if sp is None or not sp.is_file():
                rec["blocks"][lab] = {"missing": True, "reason": "no stored score.json for the raw errors"}
                continue
            sc = json.loads(sp.read_text(encoding="utf-8"))
            raw = {str(r[0]): float(r[1]) for r in (sc.get("per_record") or [])}
            if not all(str(r[0]) in raw for r in rows):
                rec["blocks"][lab] = {"missing": True, "reason": "the stored score lacks records of the per-record dc rows"}
                continue
            rec["blocks"][lab] = e2_block_from_per_record(rows, raw, observed_fraction=(observed_fraction or {}).get((rid, lab)))
            if sc.get("mean") is not None and float(sc["mean"]) != rec["blocks"][lab]["stored_check"]:
                rec["blocks"][lab]["stored_score_mean"] = float(sc["mean"])       # reported when the stored mean differs
            pr.setdefault(rid, {})[lab] = {"ids": [str(r[0]) for r in rows], "raw": [raw[str(r[0])] for r in rows],
                                           "hid": [float(r[2]) for r in rows], "hid_rel": [float(r[3]) for r in rows]}
        out["runs"][rid] = rec
    out["D_C"] = e2_dc_table(out["runs"], **spec)
    out["runs_source"] = runs_source
    return out, pr


def _as_pred_layout(t: np.ndarray, p_shape: Sequence[int]) -> np.ndarray:
    """Targets (N, H, W, 1) read through bench.data in the stored predictions' channels-first layout (N, 1, H, W) of the
    campaign scorer pass (prepare_batch_with_context): a reshape that keeps the flat order (one channel)."""
    if tuple(t.shape[1:]) == tuple(p_shape[1:]):
        return t
    if t.ndim == 4 and len(p_shape) == 4 and t.shape[-1] == 1 and p_shape[1] == 1 and tuple(t.shape[1:3]) == tuple(p_shape[2:4]):
        return t.reshape(t.shape[0], 1, t.shape[1], t.shape[2])
    return t


def _e2_targets(ptask: Mapping[str, Any], v2_root: str | Path, repo_root: str | Path | None, cache: dict) -> tuple[list, np.ndarray]:
    """dcscore.py:26-46 (targets_for) through bench: the slice's test targets as float64 (the exact upcast of the stored
    float32, as target_arrays' target.double()), read once per (dataset, grid)."""
    from ..data import dataset
    from ..inputs import targets
    did = str(ptask["dataset_id"])
    grid = int(ptask.get("grid") or (64 if did == "v2_poisson_rpb_ref128" else 128))
    key = (did, grid)
    if key not in cache:
        bkey = "rpb:poisson_rpb_ref128" if did == "v2_poisson_rpb_ref128" else "v2:" + did[len("v2_"):]
        tg = targets(dataset(bkey, root=v2_root, part="test", grid=grid, repo_root=repo_root))
        cache[key] = (list(tg.ids), np.asarray(tg.values).astype(np.float64))
    return cache[key]


def e2_from_blocks(root: str | Path, task: str, *, v2_root: str | Path, spec: Mapping[str, Any] | None = None,
                   run_roots: Sequence[str | Path] = (), task_file: str | Path | None = None,
                   published_task: Mapping[str, Any] | None = None, repo_root: str | Path | None = None) -> tuple[dict[str, Any], dict]:
    """dcscore.py:69-97 + 98-127: re-score every stored prediction block (eval/<suite>/<label>.h5) against the slice's test
    targets (V2 / RPB through bench.data); the old-data targets are not served here (mode per_record covers the old scope)."""
    from ...revision.scoring import strict_score
    spec = dict(spec or E2_TASKS[task])
    if spec["scope"] == "old":
        raise Unavailable("E2 blocks mode: the old-data (paper slice) targets are not served by bench.data; use mode 'per_record'")
    root = Path(root)
    runs_list, runs_source = _task_runs(root, task, task_file, published_task)
    roots = [root] + [Path(r) for r in run_roots]
    out: dict[str, Any] = {"study": "e2", "scope": spec["scope"], "suite": spec["suite"], "definition": E2_DEFINITION, "runs": {},
                           "missing": []}
    pr: dict[str, dict] = {}
    cache: dict = {}
    for rid, rroot in runs_list:
        rd = _run_dir(rid, rroot, roots)
        if rd is None or not (rd / "identity.json").is_file():
            out["missing"].append([rid, "no identity"])
            continue
        ptask = json.loads((rd / "identity.json").read_text(encoding="utf-8"))["task"]
        try:
            t_ids, t_arr = _e2_targets(ptask, v2_root, repo_root, cache)
        except Exception as exc:                                    # one slice that cannot be read never blocks the rest
            out["missing"].append([rid, "targets: " + repr(exc)[:200]])
            continue
        rec: dict[str, Any] = {"protocol": ptask.get("protocol"), "method": ptask.get("method"), "seed": ptask.get("seed"), "blocks": {}}
        for lab in spec["blocks"]:
            h5 = rd / "eval" / spec["suite"] / f"{lab}.h5"
            if not h5.exists():
                rec["blocks"][lab] = {"missing": True}
                continue
            p_ids, p_arr, mask, _contract = read_block_h5(h5)
            pset = set(p_ids)
            expected = [i for i in t_ids if i in pset] if spec["scope"] != "rpb" else list(t_ids)
            sc = strict_score(p_ids, p_arr, t_ids, _as_pred_layout(t_arr, p_arr.shape), expected)
            dc = e2_dc_block(p_ids, p_arr, mask, t_ids, t_arr, expected)
            if dc is None:
                rec["blocks"][lab] = {"stored_check": sc.get("mean"), "dc": None}
                continue
            rec["blocks"][lab] = e2_block(len(expected), sc.get("mean"), dc)
            pr.setdefault(rid, {})[lab] = {"ids": [r[0] for r in dc["per_record"]], "raw": [r[1] for r in dc["per_record_raw"]],
                                           "hid": [r[2] for r in dc["per_record"]], "hid_rel": [r[3] for r in dc["per_record"]]}
        out["runs"][rid] = rec
    out["D_C"] = e2_dc_table(out["runs"], **spec)
    out["runs_source"] = runs_source
    return out, pr


def e2_intervals(block: Mapping[str, Any], per_record: Mapping[str, Mapping[str, Mapping[str, list]]], spec: Mapping[str, Any], *,
                 boot: int | None = None, seed: int | None = None, preset_key: str | None = None) -> dict[str, Any]:
    """E06 extension: per (family, seed) with every specialist present, D / C under raw, hid and hid_rel with intervals from
    ONE resample matrix over the records common to every cell (regime strata from the ids)."""
    from ..data import regimes_from_ids
    from ..stats import resamples
    rep = spec.get("rep_suffix", "rep0")
    lay = list(spec.get("specialists") or [b.split("__")[0] for b in spec["blocks"]])
    groups: dict[tuple[str, Any], dict[str, str]] = {}
    for rid, rec in block["runs"].items():
        groups.setdefault((e2_family(rid, rec["method"], spec["scope"]), rec["seed"]), {})[str(rec["protocol"])] = rid
    out = {}
    for (fam, sd), protos in sorted(groups.items(), key=lambda x: (x[0][0], str(x[0][1]))):
        if not all(p in protos for p in lay):
            continue
        cells = {}
        try:
            for p in lay:
                for q in lay:
                    d = per_record[protos[p]][f"{q}__{rep}"]
                    cells[(p, q)] = d
        except KeyError:
            continue
        pop = sorted(set.intersection(*[set(d["ids"]) for d in cells.values()]))
        res = resamples(pop, regimes_from_ids(pop), preset_key=preset_key, boot=boot, seed=seed)
        errors = {m: {c: dict(zip(d["ids"], d[m])) for c, d in cells.items()} for m in E2_METRICS}
        out[f"{fam}__s{sd}"] = e2_transfer(errors, lay, res)
    return out


def e2_final(block: Mapping[str, Any]) -> dict[str, Any]:
    """The numeric content of one block of final_analyses/e2_data_consistent_transfer.json (e2.json without task / seconds)."""
    return {k: block[k] for k in ("study", "scope", "suite", "definition", "runs", "missing", "D_C") if k in block}


def run_e2(config: Mapping[str, Any]) -> dict[str, Any]:
    """E2 entry. config: "mode" published | per_record | blocks (default published); "tasks" (default the seven E2 tasks);
    "published" (path; default the repository copy; False: none); per_record / blocks: "root" (October root), optional
    "run_roots" (further roots holding imported runs), "task_files" {task: path}; blocks: "v2_root" (V2 store), "repo_root";
    "intervals": {"boot", "seed"} or {"preset"} (E06 extension, per_record / blocks only)."""
    mode = str(config.get("mode", "published"))
    tasks = list(config.get("tasks") or E2_TASKS)
    pub = _published(config, "e2", required=(mode == "published"))
    out: dict[str, Any] = {"analysis": "e2_dc_transfer", "component": "A08", "mode": mode, "blocks": {}, "labels": {}, "rules": dict(E2_RULES)}
    if pub is not None:
        out["comparison"] = {}
    iv = config.get("intervals")
    if iv:
        out["intervals"] = {}
    for task in tasks:
        spec = dict(E2_TASKS.get(task, {}), **dict((config.get("specs") or {}).get(task, {})))
        if not spec:
            raise KeyError(f"{task}: not an E2 task ({sorted(E2_TASKS)}); give its spec under config['specs']")
        ptask = None if pub is None else pub["blocks"].get(task)
        if mode == "published":
            if ptask is None:
                raise KeyError(f"{task} is not in the published E2 file")
            res = e2_from_published(ptask, spec)
            out["blocks"][task] = {"D_C": res["D_C"]}
            out["labels"][task] = res["labels"]
            out["comparison"][task] = compare_tree(res["D_C"], ptask["D_C"])
            continue
        kw = dict(spec=spec, run_roots=config.get("run_roots") or (), task_file=(config.get("task_files") or {}).get(task),
                  published_task=ptask)
        if mode == "per_record":
            block, per = e2_from_per_record(config["root"], task, **kw)
        elif mode == "blocks":
            block, per = e2_from_blocks(config["root"], task, v2_root=config["v2_root"], repo_root=config.get("repo_root"), **kw)
        else:
            raise ValueError(f"unknown E2 mode {mode!r} (published | per_record | blocks)")
        out["blocks"][task] = block
        out["labels"][task] = e2_labels(block["runs"], spec["scope"])
        if ptask is not None:
            out["comparison"][task] = compare_tree(e2_final(block), e2_final(ptask))
        if iv:
            out["intervals"][task] = e2_intervals(block, per, spec, boot=iv.get("boot"), seed=iv.get("seed"), preset_key=iv.get("preset"))
    return out


# ---------------------------------------------------------------------------------------------------------------- E5 (F10)
E5_REGS = (1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)                # rev8k/e5compose.py:22
E5_RANK = 2048                                                              # e5compose.py:23
E5_SELECTION_VIEWS = ("U256", "C256", "L256")                              # e5compose.py:100
E5_SELECTION_RULE = "mean validation u0 error over U256 / C256 / L256"     # e5compose.py:107
E5_VIEWS = ("U256", "C256", "L256", "U1024")                               # plan8k/<account>/tasks/E5compose__ns__ell0025.json
E5_SEEDS = (1101, 1102, 1103)                                              # same task file
E5_TASK = "E5compose__ns__ell0025"
E5_DATASET = "v2:ns_ell0025_ref128"
E5_PDE = "navier_stokes"
E5_FULL = "U16384"                                                         # e5compose.py:166 (every cell of the 128^2 grid)
E5_SUITE = "e5compose"
E5_PARENT = "V4E__ns__ell0025__fno__full_nuhidden__s{seed}"                # e5compose.py:145
E5_PARENT_RECIPE = {"method": "fno", "lr": 0.0003, "batch_size": 8, "epochs": 250, "v4_norm": "train_scalar", "v4_variant": "n3",
                    "param_channel": "hidden", "v4_info_cell": "full observation of the initial state u0; nu hidden (zero slot)",
                    "n_train": 9000, "pde": E5_PDE, "dataset_id": "v2_ns_ell0025_ref128", "protocol": E5_FULL}
# ^ plan8k/<account>/tasks/V4E__ns__ell0025__fno__full_nuhidden__s1101.json = configs/paper/october/recipes.yaml (V4E fno, cell 1)
E5_ARMS = {"cov": "diag:e5_compose_cov", "nearest": "diag:e5_compose_nearest", "true_full": "diag:true_u0_fullstate"}
E5_PERMISSIONS = {"cov": ["P-FCST", "P-FCST+u0"], "nearest": ["P-FCST", "P-FCST+u0"], "true_full": ["P-ORACLE"]}
E5_LABELS = {"component": "F10", "analysis": "analysis:e5_compose", "suite": "suite:e5compose", "cohort": "oct_v4", "arms": dict(E5_ARMS),
             "method_status": "privileged_diagnostic", "permissions": {k: list(v) for k, v in E5_PERMISSIONS.items()}, "ranked": False,
             "interpretation": "a good composition shows that the end-to-end partial predictors leave recoverable information unused; a "
                               "poor one does not prove an information limit (e5compose.py:13-14)"}
E5_RULES = {"fit": "training split only (9,000 u0, FP64, rank 2,048)", "selection": E5_SELECTION_RULE + "; np.argmin (first minimum)",
            "test": "1,800 test parents; cov at the selected reg, nearest = nearest-observation fill (periodic)",
            "forecast": "frozen V4-E full_nuhidden FNO on U16384 with the reconstructed u0 (float32) in frame 0; strict scorer",
            "ranking": "privileged diagnostics: never ranked (pdeobs.bench.stats.rank refuses diag: keys)"}


def e5_fit(X_train, rank: int = E5_RANK, *, device: str = "cpu") -> dict[str, Any]:
    """rev8k/e5compose.py:63-74: covariance prior of the TRAINING u0 rows (float32 (N, d) as stored -> float64 on the device):
    eigendecomposition of X X^T, modes U = X^T V / s and eigenvalues lam = w / (N - 1) of the leading ``rank``."""
    import torch
    dev = torch.device(device)
    X = torch.from_numpy(np.ascontiguousarray(X_train, dtype=np.float32)).to(dev, torch.float64)
    n = int(X.shape[0])
    mu = X.mean(0)
    X -= mu
    w, V = torch.linalg.eigh(X @ X.T)
    w, V = w.flip(0).clamp(min=0), V.flip(1)
    s = w.sqrt()
    U = (X.T @ V[:, :rank]) / s[:rank]
    lam = w[:rank] / (X.shape[0] - 1)
    del X, V
    return {"mu": mu, "U": U, "lam": lam, "rank": int(rank), "train_records": n, "device": str(dev)}


def e5_cov_recon(fit: Mapping[str, Any], z, m, regs: Sequence[float]) -> list:
    """rev8k/e5compose.py:77-85 (torch tensors on the fit's device): u = mu + U lam (S U)^T Q (Q^T (z - S mu)) / (e + reg * tr),
    G = (S U) lam (S U)^T = Q diag(e) Q^T, tr = trace(G) / K, for every reg."""
    import torch
    U, lam, mu = fit["U"], fit["lam"], fit["mu"]
    SU = U[m]
    A = SU * lam
    G = A @ SU.T
    tr_ = float(torch.trace(G)) / G.shape[0]
    e, Q = torch.linalg.eigh(G)
    e = e.clamp(min=0)
    qb = Q.T @ (z - mu[m])
    return [mu + U @ (lam * (SU.T @ (Q @ (qb / (e + r * tr_))))) for r in regs]


def e5_reconstruct(fit: Mapping[str, Any], field, mask, regs: Sequence[float]) -> list[np.ndarray]:
    """numpy facade of :func:`e5_cov_recon`: the u0 (flat or (n, n)) is used only at the cells of ``mask``."""
    import torch
    dev = fit["mu"].device
    t = torch.from_numpy(np.ascontiguousarray(field, dtype=np.float32).reshape(-1)).to(dev, torch.float64)
    m = torch.from_numpy(np.asarray(mask, dtype=bool).reshape(-1)).to(dev)
    return [u.cpu().numpy() for u in e5_cov_recon(fit, t[m], m, regs)]


def e5_masks(views: Sequence[str], parents: Sequence[str], *, n: int = 128, pde: str = E5_PDE) -> dict[str, list[np.ndarray]]:
    """e5compose.py:87-88: the rep-0 layout of every parent (pdeobs.revision.v2masks.protocol_mask), flat booleans."""
    from ...revision import v2masks as VM
    return {v: [VM.protocol_mask(v, pde, str(p), rep=0, n=int(n)).reshape(-1) for p in parents] for v in views}


def e5_select_reg(fit: Mapping[str, Any], val_u0, val_masks: Mapping[str, Sequence[np.ndarray]], *, regs: Sequence[float] = E5_REGS,
                  views: Sequence[str] = E5_SELECTION_VIEWS, population: str = "validation") -> dict[str, Any]:
    """rev8k/e5compose.py:93-108: reg = the first minimum (np.argmin) of the summed relative u0 errors over the views and the
    VALIDATION records; scores reported as means."""
    import torch
    check_selection_population(population)
    dev = fit["mu"].device
    Tva = torch.from_numpy(np.ascontiguousarray(val_u0, dtype=np.float32)).to(dev, torch.float64)
    sc = np.zeros(len(regs))
    nva = 0
    for v in views:
        for j, mm in enumerate(val_masks[v]):
            m = torch.from_numpy(np.asarray(mm, dtype=bool).reshape(-1)).to(dev)
            t = Tva[j]
            for k, u in enumerate(e5_cov_recon(fit, t[m], m, regs)):
                sc[k] += float(torch.linalg.norm(u - t) / torch.linalg.norm(t))
            nva += 1
    reg = regs[int(np.argmin(sc))]
    return {"rule": E5_SELECTION_RULE, "scores": dict(zip(map(str, regs), (sc / nva).tolist())), "reg": reg}


def e5_u0(fit: Mapping[str, Any], test_u0, ids: Sequence[str], test_masks: Mapping[str, Sequence[np.ndarray]], reg: float, *,
          views: Sequence[str] = E5_VIEWS, keep_tables: bool = True) -> dict[str, Any]:
    """rev8k/e5compose.py:110-131: per view the covariance reconstruction at the selected reg and the nearest-observation fill
    (periodic, pdeobs.revision.fill.nearest_index = rev8k.fill) of every test u0; relative u0 errors (mean / median, and per
    record), and the float32 tables {(view, cov|nearest): {sample id: (n, n)}} that feed the frozen forecaster."""
    import torch
    from ...revision.fill import nearest_index
    dev = fit["mu"].device
    Tte = torch.from_numpy(np.ascontiguousarray(test_u0, dtype=np.float32)).to(dev, torch.float64)
    side = int(round(int(Tte.shape[1]) ** 0.5))
    u0: dict[str, Any] = {}
    tables: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    per: dict[str, Any] = {}
    for v in views:
        rc, rn, ec, en = {}, {}, [], []
        for j, mm in enumerate(test_masks[v]):
            m = torch.from_numpy(np.asarray(mm, dtype=bool).reshape(-1)).to(dev)
            t = Tte[j]
            uc = e5_cov_recon(fit, t[m], m, [reg])[0]
            m2 = m.view(side, side).cpu().numpy()
            idx = torch.from_numpy(nearest_index(m2, True).astype(np.int64).reshape(-1)).to(dev)
            un = t[idx]                                       # the fill uses the observed values only (idx points at observed cells)
            if keep_tables:
                rc[str(ids[j])] = uc.float().cpu().numpy().reshape(side, side)
                rn[str(ids[j])] = un.float().cpu().numpy().reshape(side, side)
            ec.append(float(torch.linalg.norm(uc - t) / torch.linalg.norm(t)))
            en.append(float(torch.linalg.norm(un - t) / torch.linalg.norm(t)))
        tables[(v, "cov")], tables[(v, "nearest")] = rc, rn
        u0[v] = {"cov": {"mean": float(np.mean(ec)), "median": float(np.median(ec))},
                 "nearest": {"mean": float(np.mean(en)), "median": float(np.median(en))}}
        per[v] = {"cov": dict(zip(map(str, ids), ec)), "nearest": dict(zip(map(str, ids), en))}
    return {"u0": u0, "tables": tables, "per_record": per}


def e5_override(item: Mapping[str, Any], table: Mapping[str, np.ndarray]) -> np.ndarray:
    """rev8k/e5compose.py:135-141 (override_of): the observation array with frame 0, channel 0 replaced by the reconstructed u0
    of the record (float32); everything else unchanged."""
    obs = np.array(item["observations"], dtype=np.float32, copy=True)
    frame = obs.reshape(-1, *obs.shape[-3:])[0]
    frame[..., 0] = table[str(item["metadata"]["sample_id"])]
    return obs


def e5_hidden_parameter_channel(item: Mapping[str, Any]) -> np.ndarray:
    """supp/data.py:196-198 with parameter_channel(pde, supplied=False) (supp/data.py:500-503): the V4-E 'nu hidden' slot is
    one extra geometry channel of zeros."""
    md = item["metadata"]
    h, w = md.get("resolution", [128, 128])[:2]
    extra = np.zeros((int(h), int(w)), dtype=np.float32)
    return np.concatenate([np.asarray(item["geometry"], dtype=np.float32), extra[..., None]], axis=-1)


class E5Inputs:
    """The campaign's SuppDataset order on a public V2 dataset (supp/data.py:183-199): the record (its fill, if any), then the
    u0 override (``table``; None = the true u0), then the hidden parameter slot."""

    def __init__(self, ds: Any, table: Mapping[str, np.ndarray] | None = None, *, hidden_parameter: bool = True):
        self.ds, self.table, self.hidden_parameter = ds, table, bool(hidden_parameter)

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.ds[index]
        if self.table is not None:
            item["observations"] = np.asarray(e5_override(item, self.table), dtype=np.float32)
        if self.hidden_parameter:
            item["geometry"] = e5_hidden_parameter_channel(item)
        return item


def e5_parent_recipe(seed: int) -> dict[str, Any]:
    """The frozen full-input V4-E cell (full_nuhidden) of one training seed."""
    return dict(E5_PARENT_RECIPE, id=E5_PARENT.format(seed=int(seed)), seed=int(seed))


def e5_load_frozen_fno(checkpoint: str | Path, recipe: Mapping[str, Any], cfg: Mapping[str, Any], *,
                       expected_sha256: str | None = None):
    """The frozen forecaster (e5compose.py:152-160; supp/train.py:144-159): pdeobs.revision.models.build_model (FNO with the
    extra geometry channel of param_channel, inside NormWrap whose mu / sigma buffers come with the checkpoint), weights from
    ``model_state``, CPU-safe. ``expected_sha256`` (the completion record's digest) is checked first (PARENT_INVALID)."""
    import torch
    from ...revision.models import build_model
    from ..rules import sha256_file
    if expected_sha256 is not None and sha256_file(checkpoint) != expected_sha256:
        raise RuntimeError("PARENT_INVALID: checkpoint digest differs from the completion record")
    model = build_model(recipe, cfg)
    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state"] if isinstance(payload, Mapping) and "model_state" in payload else payload)
    return model.eval()


def e5_summary(score: Mapping[str, Any]) -> dict[str, Any]:
    """e5compose.py:179: the forecast fields of a strict-scorer block."""
    return {kk: score.get(kk) for kk in ("mean", "median", "p90", "mean_per_horizon", "valid")}


def e5_score_block(pred_ids, pred, target_ids, target, expected_ids) -> dict[str, Any]:
    """The strict scorer of the E5 blocks (rev8k-strict-v1, pdeobs.revision.scoring.strict_score, unchanged): joint relative
    L2 over frames 1-3 with the per-horizon means."""
    from ...revision.scoring import strict_score
    return strict_score(list(pred_ids), np.asarray(pred), list(target_ids), np.asarray(target), list(expected_ids))


def e5_forecast(model: Any, test_ds: Any, cfg: Mapping[str, Any], tables: Mapping[tuple[str, str], Mapping[str, np.ndarray]], *,
                views: Sequence[str] = E5_VIEWS, device: str = "cpu", fft: str = "auto", batch: int = 32, workers: int = 0) -> dict[str, Any]:
    """e5compose.py:165-179 + evalblock.py:44-71 / 174-216: the frozen model on U16384 for the true u0 ('true_full') and for every
    reconstruction ('<view>__cov', '<view>__nearest'), scored by the strict scorer against the canonical targets (float64).
    ``fft``: 'auto' uses the cuFFT-compatible inverse FFT on CPU (pdeobs.revision.fftcompat), 'native' the CPU library's."""
    import contextlib
    import tempfile
    import torch
    from torch.utils.data import DataLoader
    from ...dataset import collate_benchmark
    from ...revision.data import apply_layout
    from ...revision.fftcompat import cufft_c2r_on_cpu
    from ...runner import _training_config
    from ...training import _forward, prepare_batch_with_context
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(device)
    model.to(dev).eval()
    tconf = _training_config(dict(cfg), Path(tempfile.gettempdir()) / "pdeobs-bench-e5", None)
    apply_layout(test_ds, E5_FULL, pde=E5_PDE, rep=0)
    expected = [str(md["sample_id"]) for md in test_ds.metadata]
    use_cufft = fft == "cufft" or (fft == "auto" and dev.type == "cpu")
    blocks = [("true_full", None)] + [(f"{v}__{meth}", tables[(v, meth)]) for v in views for meth in ("cov", "nearest")]
    t_cache = None
    out: dict[str, Any] = {"blocks": {}, "per_record": {}, "fft": "cufft-compatible" if use_cufft and dev.type == "cpu" else "native",
                           "device": str(dev), "torch": torch.__version__}
    with torch.no_grad(), (cufft_c2r_on_cpu() if use_cufft else contextlib.nullcontext()):
        for label, table in blocks:
            ids, preds, targets = [], [], []
            for b in DataLoader(E5Inputs(test_ds, table), batch_size=int(batch), shuffle=False, num_workers=int(workers),
                                collate_fn=collate_benchmark):
                inputs, mask, target, geometry, metadata = prepare_batch_with_context(b, tconf, dev)
                pred = _forward(model, inputs, mask, target, tconf, False, geometry, metadata)
                preds.append(pred.float().cpu().numpy())
                if t_cache is None:
                    targets.append(target.double().cpu().numpy())
                ids.extend(str(md["sample_id"]) for md in metadata)
            if t_cache is None:
                t_cache = (list(ids), np.concatenate(targets))
            score = e5_score_block(ids, np.concatenate(preds).astype(np.float32), t_cache[0], t_cache[1], expected)
            out["blocks"][label] = e5_summary(score)
            out["per_record"][label] = score.get("per_record")
    return out


def e5_summary_from_errors(errors: Sequence[float]) -> dict[str, Any]:
    """mean / median / p90 of a stored block (evalblock.py:129) from its per-record errors in the stored scorer order."""
    e = np.asarray([float(x) for x in errors], dtype=np.float64)
    return {"mean": float(e.mean()), "median": float(np.median(e)), "p90": float(np.quantile(e, 0.9))}


def read_e5_per_record(path: str | Path, *, task: str = E5_TASK) -> dict[tuple[int, str], list[tuple[str, float]]]:
    """The October per-record export per_record/e5compose.csv.gz (columns run_id, view, sample_id, error, ...; part-B,
    update_20261021): {(seed, block label): [(sample id, error), ...]} in file order (the stored scorer order). A repeated
    (run, view, sample) key is refused; an empty error is kept as NaN."""
    import csv
    import gzip
    out: dict[tuple[int, str], list[tuple[str, float]]] = {}
    seen = set()
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        header = next(rd)
        col = {n: i for i, n in enumerate(header)}
        for need in ("run_id", "view", "sample_id", "error"):
            if need not in col:
                raise ValueError(f"{path}: column {need} missing (columns {header})")
        for row in rd:
            run = row[col["run_id"]]
            if not run.startswith(task + "__s"):
                continue
            key = (run, row[col["view"]], row[col["sample_id"]])
            if key in seen:
                raise ValueError(f"{path}: repeated per-record key {key}")
            seen.add(key)
            err = row[col["error"]]
            out.setdefault((int(run.rsplit("__s", 1)[1]), key[1]), []).append((key[2], float(err) if err != "" else float("nan")))
    return out


def read_e5_scores(root: str | Path, seeds: Iterable[int] = E5_SEEDS, *, task: str = E5_TASK) -> dict[int, dict[str, dict]]:
    """The stored block scores runs/<task>__s<seed>/eval/e5compose/<label>.score.json of an October root."""
    out: dict[int, dict[str, dict]] = {}
    for sd in seeds:
        d = Path(root) / "runs" / f"{task}__s{int(sd)}" / "eval" / E5_SUITE
        for p in sorted(d.glob("*.score.json")) if d.is_dir() else []:
            out.setdefault(int(sd), {})[p.name[:-len(".score.json")]] = json.loads(p.read_text(encoding="utf-8"))
    return out


def e5_forecast_from_stored(per_record: Mapping[tuple[int, str], Sequence[tuple[str, float]]] | None = None,
                            scores: Mapping[int, Mapping[str, Mapping[str, Any]]] | None = None) -> dict[str, dict]:
    """The forecast section from stored files: mean / median / p90 recomputed from the per-record errors (stored order), the
    per-horizon means and ``valid`` from the score files (per-horizon per-record errors are not stored: None without them)."""
    out: dict[str, dict] = {}
    keys = set((per_record or {}).keys()) | {(sd, lab) for sd, labs in (scores or {}).items() for lab in labs}
    for sd, lab in sorted(keys):
        sc = (scores or {}).get(sd, {}).get(lab)
        if per_record is not None and (sd, lab) in per_record:
            entry = e5_summary_from_errors([e for _, e in per_record[(sd, lab)]])
            entry.update(mean_per_horizon=None if sc is None else sc.get("mean_per_horizon"), valid=True if sc is None else sc.get("valid"))
        elif sc is not None and sc.get("per_record"):
            entry = dict(e5_summary_from_errors([r[1] for r in sc["per_record"]]), mean_per_horizon=sc.get("mean_per_horizon"),
                         valid=sc.get("valid"))
        else:
            entry = e5_summary(sc or {})
        out.setdefault(str(sd), {})[lab] = entry
    return out


def e5_arm(label: str) -> str:
    """The diagnostic key of a forecast block label (true_full, <view>__cov, <view>__nearest)."""
    return E5_ARMS["true_full"] if label == "true_full" else E5_ARMS[label.rsplit("__", 1)[1]]


def e5_rank_entries(e5: Mapping[str, Any]) -> dict[str, tuple[float, dict[str, Any]]]:
    """{diag key@block@seed: (mean, labels)} of the forecast blocks: the input shape of pdeobs.bench.stats.rank, which refuses
    every entry (privileged diagnostics are never ranked)."""
    out = {}
    for sd, blocks in (e5.get("forecast") or {}).items():
        for label, b in blocks.items():
            if not isinstance(b, Mapping) or b.get("mean") is None:
                continue
            arm = "true_full" if label == "true_full" else label.rsplit("__", 1)[1]
            out[f"{e5_arm(label)}@{label}@s{sd}"] = (float(b["mean"]), {"cohort": E5_LABELS["cohort"], "method_status": "privileged_diagnostic",
                                                                        "permissions": E5_PERMISSIONS[arm], "component": "F10"})
    return out


def e5_load_u0(root: str | Path, part: str, *, repo_root: str | Path | None = None) -> tuple[np.ndarray, list[str], list[str], dict]:
    """e5compose.py:26-34 + 90-91: the u0 rows (float32, frame 0 of the stored t4 view) of one split of NS rough, sample ids and
    parent ids, through bench.data (sorted sample ids, as the campaign's v2_split)."""
    from ...revision.contracts import ids_sha256
    from ..data import dataset
    rs = dataset(E5_DATASET, root=root, part=part, repo_root=repo_root)
    ds = rs.handle
    rows, ids, parents = [], [], []
    for i in range(len(ds)):
        s = ds.base[ds.indices[i]]
        rows.append(np.asarray(s.trajectory, dtype=np.float32)[0, ..., 0].reshape(-1))
        ids.append(str(s.metadata.get("sample_id")))
        parents.append(str(s.metadata.get("parent_id")))
    return np.stack(rows), ids, parents, {"records": len(ids), "ids_sha256": ids_sha256(ids), "receipt": dict(rs.receipt)}


def e5_final(e5: Mapping[str, Any]) -> dict[str, Any]:
    """The numeric content of final_analyses/e5_composition_reference.json (e5.json with u0 named u0_reconstruction)."""
    return {"u0_reconstruction": e5.get("u0"), "forecast": e5.get("forecast"), "rank": e5.get("rank"), "regs": e5.get("regs"),
            "selection": e5.get("selection")}


def run_e5(config: Mapping[str, Any]) -> dict[str, Any]:
    """E5 entry. Sources (each optional; what is not recomputed is taken from the stored e5.json / the published file and
    labelled so): "data" {"root" (V2 store), "device", "repo_root", "views", "selection_views"} recomputes the fit, the
    validation selection and the test u0 errors; "forecast" {"checkpoints" {seed: path}, "expected_sha256" {seed: sha},
    "device", "fft", "batch", "workers"} (needs "data") runs the frozen FNO; "per_record" (the e5compose.csv.gz export) and
    "score_root" (an October root holding runs/E5compose__ns__ell0025__s<seed>/eval/e5compose) give the stored forecast
    blocks; "e5_json" the campaign e5.json; "published" (path; default the repository copy; False: none)."""
    e5: dict[str, Any] = {"study": "e5", "rank": E5_RANK, "regs": list(E5_REGS), "u0": {}, "forecast": {}}
    sources: dict[str, str] = {}
    pub = _published(config, "e5")
    stored = json.loads(Path(config["e5_json"]).read_text(encoding="utf-8")) if config.get("e5_json") else None
    data = config.get("data")
    inputs: dict[str, Any] = {}
    tables = None
    if data:
        views = list(data.get("views") or E5_VIEWS)
        root, rr, device = data["root"], data.get("repo_root"), str(data.get("device", "cpu"))
        Xtr, _, _, inputs["train"] = e5_load_u0(root, "train", repo_root=rr)
        fit = e5_fit(Xtr, E5_RANK, device=device)
        del Xtr
        Xva, _, pva, inputs["validation"] = e5_load_u0(root, "validation", repo_root=rr)
        sel_views = list(data.get("selection_views") or E5_SELECTION_VIEWS)
        e5["selection"] = e5_select_reg(fit, Xva, e5_masks(sel_views, pva), views=sel_views)
        del Xva
        Xte, ids, pte, inputs["test"] = e5_load_u0(root, "test", repo_root=rr)
        res = e5_u0(fit, Xte, ids, e5_masks(views, pte), e5["selection"]["reg"], views=views, keep_tables=bool(config.get("forecast")))
        e5["u0"], tables = res["u0"], res["tables"]
        sources["u0"] = sources["selection"] = f"recomputed (device {device})"
        del fit, Xte
    else:
        src = stored if stored is not None else pub
        if src is not None:
            e5["u0"] = src.get("u0", src.get("u0_reconstruction"))
            e5["selection"] = src.get("selection")
            sources["u0"] = sources["selection"] = "stored e5.json (not recomputed)" if stored is not None else "published (not recomputed)"
    fc = config.get("forecast")
    if fc:
        if tables is None:
            raise ValueError("the forecast path needs the reconstructions: give 'data'")
        from ...revision.data import v2_config, v2_split
        for sd in [int(s) for s in fc.get("seeds", E5_SEEDS)]:
            recipe = e5_parent_recipe(sd)
            cfg = v2_config(recipe, data["root"], data.get("repo_root") or _repo_root())
            test, _receipt = v2_split(cfg, recipe, "test")
            model = e5_load_frozen_fno(fc["checkpoints"][str(sd)] if str(sd) in fc["checkpoints"] else fc["checkpoints"][sd], recipe, cfg,
                                       expected_sha256=(fc.get("expected_sha256") or {}).get(str(sd)))
            ev = e5_forecast(model, test, cfg, tables, views=list(data.get("views") or E5_VIEWS), device=str(fc.get("device", "cpu")),
                             fft=str(fc.get("fft", "auto")), batch=int(fc.get("batch", 32)), workers=int(fc.get("workers", 0)))
            e5["forecast"][str(sd)] = ev["blocks"]
            sources[f"forecast/{sd}"] = f"recomputed ({ev['device']}, fft {ev['fft']}, torch {ev['torch']})"
    elif config.get("per_record") or config.get("score_root"):
        per = read_e5_per_record(config["per_record"]) if config.get("per_record") else None
        scores = read_e5_scores(config["score_root"]) if config.get("score_root") else None
        e5["forecast"] = e5_forecast_from_stored(per, scores)
        sources["forecast"] = "mean / median / p90 recomputed from stored per-record errors; mean_per_horizon / valid as stored"
    else:
        src = stored if stored is not None else pub
        if src is not None:
            e5["forecast"] = src.get("forecast") or {}
            sources["forecast"] = "stored (not recomputed)"
    out = {"analysis": "e5_compose", "component": "F10", "e5": e5, "final": e5_final(e5), "sources": sources, "inputs": inputs,
           "labels": dict(E5_LABELS), "rules": dict(E5_RULES), "rank_entries": {k: [v[0], v[1]] for k, v in e5_rank_entries(e5).items()}}
    if pub is not None:
        out["comparison"] = compare_tree(out["final"], {k: pub[k] for k in out["final"] if k in pub})
    return out


# ---------------------------------------------------------------------------------------------------------------- shared
def _repo_root() -> Path:
    from ..data import repo_root_default
    return repo_root_default()


def published_path(name: str, repo_root: str | Path | None = None) -> Path:
    """results/revision_october/final_analyses/<file> of the repository (name e1 | e2 | e5)."""
    return Path(repo_root or _repo_root()) / "results" / "revision_october" / "final_analyses" / PUBLISHED[name]


def load_published(name: str, path: str | Path | None = None, *, repo_root: str | Path | None = None) -> dict[str, Any]:
    return json.loads(Path(path or published_path(name, repo_root)).read_text(encoding="utf-8"))


def _published(config: Mapping[str, Any], name: str, *, required: bool = False) -> dict[str, Any] | None:
    p = config.get("published", True)
    if p is False:
        if required:
            raise ValueError(f"the {name} published file is the input of this mode")
        return None
    path = Path(p) if isinstance(p, (str, Path)) else published_path(name, config.get("repo_root"))
    if not path.is_file():
        if required:
            raise FileNotFoundError(path)
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def compare_tree(got: Any, want: Any) -> dict[str, Any]:
    """Every leaf of ``want`` against the same path of ``got``: numbers by exact equality and by absolute / relative difference,
    other leaves by equality. Paths missing in ``got`` are listed, ``None`` where ``want`` holds a value is 'not recomputed'.
    Sections = the first two path components (max relative difference and inexact count each)."""
    diffs: list[tuple[str, float, float, float, float]] = []
    missing: list[str] = []
    not_recomputed: list[str] = []
    mismatched: list[str] = []

    def walk(a: Any, b: Any, path: str) -> None:
        if a is None and b is not None:
            not_recomputed.append(path or "/")
            return
        if isinstance(b, Mapping):
            if not isinstance(a, Mapping):
                mismatched.append(path)
                return
            for k, vb in b.items():
                if k not in a:
                    missing.append(f"{path}/{k}")
                    continue
                walk(a[k], vb, f"{path}/{k}")
            return
        if isinstance(b, (list, tuple)):
            if not isinstance(a, (list, tuple)) or len(a) != len(b):
                mismatched.append(path)
                return
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}[{i}]")
            return
        if isinstance(b, bool) or b is None or isinstance(b, str):
            if a != b:
                mismatched.append(path)
            return
        if isinstance(b, (int, float)):
            if isinstance(a, bool) or not isinstance(a, (int, float, np.integer, np.floating)):
                mismatched.append(path)
                return
            fa, fb = float(a), float(b)
            if fa == fb or (math.isnan(fa) and math.isnan(fb)):
                diffs.append((path, fa, fb, 0.0, 0.0))
                return
            ad = abs(fa - fb)
            diffs.append((path, fa, fb, ad, ad / max(abs(fb), 1e-300) if math.isfinite(ad) else math.inf))
            return
        if a != b:
            mismatched.append(path)

    walk(got, want, "")
    inexact = [d for d in diffs if not d[3] == 0.0]
    sections: dict[str, dict[str, Any]] = {}
    for d in diffs:
        key = "/".join(d[0].split("/")[1:3]) or "/"
        s = sections.setdefault(key, {"leaves": 0, "inexact": 0, "max_rel": 0.0, "max_abs": 0.0})
        s["leaves"] += 1
        if not d[3] == 0.0:
            s["inexact"] += 1
            s["max_rel"] = max(s["max_rel"], d[4]) if d[4] == d[4] else math.inf
            s["max_abs"] = max(s["max_abs"], d[3]) if d[3] == d[3] else math.inf
    worst = sorted(inexact, key=lambda d: -(d[4] if d[4] == d[4] else math.inf))[:10]
    return {"leaves": len(diffs), "exact": len(diffs) - len(inexact), "identical": not inexact and not missing and not mismatched,
            "max_rel": max((d[4] for d in inexact), default=0.0), "max_abs": max((d[3] for d in inexact), default=0.0),
            "worst": [{"path": d[0], "got": d[1], "published": d[2], "abs": d[3], "rel": d[4]} for d in worst],
            "n_missing": len(missing), "missing": missing[:20], "n_not_recomputed": len(not_recomputed), "not_recomputed": not_recomputed[:20],
            "n_mismatched": len(mismatched), "mismatched": mismatched[:20], "sections": sections}


def run(config: Mapping[str, Any]) -> dict[str, Any]:
    """Analysis entry: config["analysis"] = e1_rpb_ood | e2_dc_transfer | e5_compose (the ``analysis:`` prefix is accepted)."""
    key = str(config.get("analysis", ""))
    name = key.split(":", 1)[1] if key.startswith("analysis:") else key
    if name in ("e1_rpb_ood", "e1"):
        return run_e1(config)
    if name in ("e2_dc_transfer", "e2"):
        return run_e2(config)
    if name in ("e5_compose", "e5"):
        return run_e5(config)
    raise KeyError(f"unknown analysis {key!r}; this module serves {ANALYSES}")


__all__ = ["ANALYSES", "CHUNK", "COMPONENTS", "E1_ALPHAS", "E1_BANDS", "E1_CURVE_PARTS", "E1_DIAG", "E1_LABELS", "E1_PARTS", "E1_RULES",
           "E1_SELECTION_FILE", "E1_VIEWS", "E2_COHORTS", "E2_DEFINITION", "E2_METRICS", "E2_RULES", "E2_TASKS", "E5Inputs", "E5_ARMS",
           "E5_FULL", "E5_LABELS", "E5_PARENT", "E5_PARENT_RECIPE", "E5_PERMISSIONS", "E5_RANK", "E5_REGS", "E5_RULES", "E5_SEEDS",
           "E5_SELECTION_RULE", "E5_SELECTION_VIEWS", "E5_TASK", "E5_VIEWS", "OLD9", "PUBLISHED", "compare_tree", "cov_multi", "dist",
           "e1_analysis", "e1_basis", "e1_final", "e1_inputs_from_store", "e1_population", "e1_records", "e1_setting", "e1_view",
           "e2_block", "e2_block_from_per_record", "e2_dc_block", "e2_dc_table", "e2_errors_from_reports", "e2_family", "e2_final",
           "e2_from_blocks", "e2_from_per_record", "e2_from_published", "e2_intervals", "e2_labels", "e2_transfer", "e5_arm",
           "e5_cov_recon", "e5_final", "e5_fit", "e5_forecast", "e5_forecast_from_stored", "e5_hidden_parameter_channel", "e5_load_frozen_fno",
           "e5_load_u0", "e5_masks", "e5_override", "e5_parent_recipe", "e5_rank_entries", "e5_reconstruct", "e5_score_block", "e5_select_reg",
           "e5_summary", "e5_summary_from_errors", "e5_u0", "load_published", "pod_eig", "published_path", "read_block_h5", "read_e2_per_record",
           "read_e5_per_record", "read_e5_scores", "read_v4_selection", "ridge_multi", "run", "run_e1", "run_e2", "run_e5", "spectrum_bands"]
