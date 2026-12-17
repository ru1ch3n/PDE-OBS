"""Test evaluation of the PDE-FIND hybrid and of its components and labelled diagnostics (F01, F10), the campaign
evaluation of the five-family study, reading stored or newly produced artefacts and writing into a NEW directory.

Port of ``pf5/evaluate.py`` (blob def8345c): true_equation :23-29, step_evaluate :32-85; unchanged in arithmetic (record
order = the test rows of ``d``, rollout batches of 32 (2-D) / 512 (KS), encoder batches of 128). The campaign wrote into the
family's result directory; here the inputs are read-only paths and the outputs go to ``out``:
  disc_dir      discovery.json + train_coefs.npz (Heat / Burgers: the reused REV-PDEFIND cohort directory)
  family_dir    policy.json + encoder_final_s<seed>.pt (Heat / Burgers: the reused encoders, copied into the pf5 family
                directory with reuse_receipt.json)

Arms (per-record rows ``family, view, init, dynamics, seed, sample_id, regime, status, rel_l2_joint, h1, h2, h3,
u0_rel_l2``; the pf5 per_record.csv.gz layout):
  ordinary information  init in {covariance (train-fitted; ridge chosen on development records), encoder_refine (seeds
                        1101-1103)} x dynamics ``discovered_policy`` (the discovered support with the frozen policy):
                        covariance x discovered_policy = method:pdefind_cov_discovered; encoder_refine x discovered_policy =
                        method:pdefind_hybrid
  privileged (diag:)    the same inits with ``true_equation_true_params`` (the generator equation with the record's true
                        parameters: diag:true_equation_true_params); view ``any``: the complete true u0 with the discovered
                        dynamics (diag:true_u0_discovered) and with the true equation (the numerical floor)
A non-finite rollout is a numerical failure: counted, kept, never replaced or clipped.

:func:`step_evaluate_rev` is the evaluation of the REV-PDEFIND cohort itself (follow-up study REV-PDEFIND, Heat / Burgers,
rev_pdefind_v1; port of reb/pdefind.py:748-834, blob fc271bf7): the K = 3 prior predictive mean with the REV-PDEFIND solver
(``discovered_prior``), the discovered structure with supplied generator constants (``discovered_supplied``,
diag:supplied_parameter) and the known form with supplied constants (``known_form_supplied``).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import common as C
from . import data as DA
from . import encoders as E
from . import pdefind as PF
from . import solvers1d as L1
from . import solvers2d as L2

HEADER = ["family", "view", "init", "dynamics", "seed", "sample_id", "regime", "status", "rel_l2_joint", "h1", "h2", "h3", "u0_rel_l2"]
ARM_KEYS = {("encoder_refine", "discovered_policy"): "method:pdefind_hybrid", ("covariance", "discovered_policy"): "method:pdefind_cov_discovered",
            ("encoder_refine", "true_equation_true_params"): "diag:true_equation_true_params",
            ("covariance", "true_equation_true_params"): "diag:true_equation_true_params",
            ("true_u0", "discovered_policy"): "diag:true_u0_discovered", ("true_u0", "true_equation_true_params"): "diag:true_equation_true_params"}
PF5_METHOD_NAMES = {("encoder_refine", "discovered_policy"): "hybrid", ("covariance", "discovered_policy"): "cov_discovered",
                    ("encoder_refine", "true_equation_true_params"): "diag_enc_trueeq", ("covariance", "true_equation_true_params"): "diag_cov_trueeq",
                    ("true_u0", "discovered_policy"): "diag_trueu0_disc", ("true_u0", "true_equation_true_params"): "diag_floor"}


def true_equation(d, rows):
    """The generator support and the records' true coefficients (privileged; diagnostics only)."""
    if d["dim"] == 1:
        sup, cf = L1.true_support()
        return sup, np.tile(cf, (len(rows), 1))
    tt = [L2.true_terms(d["family"], d["metas"][int(i)]) for i in rows]
    sup = list(tt[0].keys())
    return sup, np.array([[t[k] for k in sup] for t in tt], dtype=np.float64)


def views_of(d) -> list:
    """Every view of a family: KS KU64 KL64 KC64 KU32 KU96; 2-D R50 H CL R65 R80 BL LI V BD (pf5/baselines.py:28-29)."""
    from . import ks1d as KS
    return (list(KS.PRIMARY) + list(KS.SUPPLEMENTARY)) if d["dim"] == 1 else (list(DA.VIEWS) + list(DA.PAPER_SUPP))


def load_encoders(family_dir, device: str = "cpu", seeds=C.FORMAL_SEEDS) -> dict:
    return {s: E.load_encoder(Path(family_dir) / ("encoder_final_s%d.pt" % s), device) for s in seeds
            if (Path(family_dir) / ("encoder_final_s%d.pt" % s)).exists()}


INITS = ("true_u0", "covariance", "encoder_refine")


def step_evaluate(d, disc_dir, family_dir, out, device: str = "cpu", *, views=None, seeds=C.FORMAL_SEEDS, threads: int | None = None,
                  inits=INITS) -> dict:
    """Every test identity (2-D: 200; KS: 300), every view (pf5/evaluate.py:32-85). Writes per_record.csv.gz and
    evaluate_summary.json once into ``out``. ``inits`` restricts the arms (default: all three, as the campaign); e.g.
    ``("encoder_refine",)`` leaves out the CPU-bound covariance ridge selection for a GPU-only replay. The arithmetic of
    every arm that runs is unchanged."""
    bad = set(inits) - set(INITS)
    if bad:
        raise ValueError("unknown inits %s; inits: %s" % (sorted(bad), INITS))
    t_start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    disc = C.read_json(Path(disc_dir) / "discovery.json")
    support = disc["final"]["support"]
    coefs = np.load(Path(disc_dir) / "train_coefs.npz")
    centres, weights = coefs["centres"], coefs["weights"]
    policy = C.read_json(Path(family_dir) / "policy.json")
    test = d["test"]
    shape = d["traj"].shape[2:]
    solver = PF.solver_of(d, device, threads)
    u0 = d["traj"][test, 0].astype(np.float64)
    tgt = d["traj"][test, 1:4].astype(np.float64)
    ids = [str(d["metas"][int(j)]["sample_id"]) for j in test]
    regimes = [str(d["metas"][int(j)]["regime"]) for j in test]
    tsup, tcoef = true_equation(d, test)
    rows, summary = [], {"policy": policy["chosen"], "support": support, "recipe": disc["chosen"],
                         "inputs": {"discovery.json": C.sha256_file(Path(disc_dir) / "discovery.json"),
                                    "train_coefs.npz": C.sha256_file(Path(disc_dir) / "train_coefs.npz"),
                                    "policy.json": C.sha256_file(Path(family_dir) / "policy.json")}}

    def run(view, init, u_init, seed, masks, arms=("discovered_policy", "true_equation_true_params")):
        u_rel = np.linalg.norm((u_init - u0).reshape(len(u0), -1), axis=1) / np.linalg.norm(u0.reshape(len(u0), -1), axis=1)
        for arm in arms:
            t1 = time.time()
            if arm == "discovered_policy":
                pred = PF.policy_forecast(d, solver, u_init, support, centres, weights, policy, masks, u0)
            else:
                pred = PF.roll(d, solver, u_init, tsup, tcoef)
            joint, hor, ok = PF.score(pred, tgt)
            for n in range(len(test)):
                rows.append([d["family"], view, init, arm, seed, ids[n], regimes[n], "ok" if ok[n] else "numerical_failure", joint[n] if ok[n] else "",
                             *(hor[n] if ok[n] else ["", "", ""]), float(u_rel[n])])
            summary["%s|%s|%s|%s" % (view, init, arm, seed)] = {"mean": float(np.nanmean(joint)) if ok.any() else None, "failed": int((~ok).sum()),
                                                                "n": len(test), "u0_rel": float(u_rel.mean()), "seconds_rollout": round(time.time() - t1, 2),
                                                                "mean_h": [float(x) for x in np.nanmean(hor, axis=0)] if ok.any() else None,
                                                                "key": ARM_KEYS[(init, arm)]}

    full = np.ones((len(test),) + tuple(shape), dtype=bool)
    if "true_u0" in inits:
        run("any", "true_u0", u0, "", full)
    encs = load_encoders(family_dir, device, seeds) if "encoder_refine" in inits else {}
    summary["encoders"] = {str(s): net["file_sha256"] for s, net in sorted(encs.items())}
    summary["inits"] = list(inits)
    for view in (views or views_of(d)):
        if "covariance" in inits:
            u_cov, m, info = DA.cov_init(d, d["train"], test, view, select=(d["dev_train"], d["dev_val"]))
            summary["cov|%s" % view] = {"reg": info["reg"]}
            run(view, "covariance", u_cov, "", m)
        else:
            m = DA.view_masks(d, test, view)               # the masks cov_init returns (same seed chain)
        for s, net in sorted(encs.items()):
            t1 = time.time()
            c0 = E.encode(net, u0, m, device)
            c1 = E.refine_all(net, c0, u0, m, np.asarray(net["tau2"]))
            u1 = E.decode(net, c1, shape)
            summary["encoder_seconds|%s|%d" % (view, s)] = round(time.time() - t1, 2)
            run(view, "encoder_refine", u1, s, m)
    C.write_csv_gz_once(out / "per_record.csv.gz", HEADER, rows)
    summary["seconds_total"] = round(time.time() - t_start, 1)
    summary["env"] = C.env_record(device)
    C.write_json_once(out / "evaluate_summary.json", summary)
    return {"family": d["family"], "rows": len(rows), "primary": {k: v["mean"] for k, v in summary.items() if isinstance(v, dict) and "mean" in v
                                                                  and k.split("|")[0] in ("R50", "H", "CL", "KU64", "KL64", "KC64", "any")}}


# ------------------------------------------------------------------------------------------------- REV-PDEFIND (cohort rev)
REV_HEADER = ["pde", "view", "init", "dynamics", "seed", "sample_id", "regime", "status", "rel_l2_joint", "h1", "h2", "h3", "u0_rel_l2"]
REV_TRUE_TERMS = {"heat": {"u_xx": 1.0, "u_yy": 1.0}, "burgers": {"u_xx": 1.0, "u_yy": 1.0, "u*u_x": -1.0, "u*u_y": -1.0}}
REV_ARM_KEYS = {"discovered_prior": "method:pdefind_hybrid (REV-PDEFIND: P1 prior predictive, REV-PDEFIND solver)",
                "discovered_supplied": "diag:supplied_parameter", "known_form_supplied": "diag:true_equation_true_params"}
REV_VIEWS = ("R50", "H", "CL", "R65", "R80", "BL", "LI", "V", "BD")


def true_param(pde: str, meta: dict) -> float:
    """Generator constant of a record (reb/pdefind.py:48-56); the separately labelled supplied-parameter arms only."""
    if pde == "heat":
        from ...pdes.heat import DIFFUSIVITY_BY_REGIME as M
    elif pde == "burgers":
        from ...pdes.burgers import VISCOSITY_BY_REGIME as M
    else:
        raise ValueError(pde)
    return float(M[str(meta["regime"])])


def step_evaluate_rev(d, disc_dir, out, device: str = "cpu", *, views=None, seeds=C.FORMAL_SEEDS, threads: int | None = None) -> dict:
    """The REV-PDEFIND evaluation of Heat / Burgers (reb/pdefind.py:748-834; cohort rev, rev_pdefind_v1): every test identity,
    every view; inits covariance (rank 1024; ridge chosen on development records) and encoder_refine (the cohort's own final
    encoders in ``disc_dir``); arms discovered_prior (prior predictive mean over the K = 3 centres, REV-PDEFIND solver),
    discovered_supplied (the discovered structure with the generator constants on the true terms: diag:supplied_parameter)
    and known_form_supplied (the generator equation with supplied constants); the true u0 with the same dynamics (view any).
    Writes per_record.csv.gz (header with 'pde') and evaluate_summary.json once into ``out``."""
    t_start = time.time()
    pde = d["family"]
    if pde not in REV_TRUE_TERMS:
        raise ValueError("the REV-PDEFIND cohort covers Heat and Burgers only")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    disc = C.read_json(Path(disc_dir) / "discovery.json")
    support = disc["final"]["support"]
    coefs = np.load(Path(disc_dir) / "train_coefs.npz")
    centres, weights = coefs["centres"], coefs["weights"]
    test, shape = d["test"], d["traj"].shape[2:]
    C.set_threads(threads)
    solver = L2.SolverRev(shape[0], shape[1], device)
    dt = d["dt"]
    u0 = d["traj"][test, 0].astype(np.float64)
    tgt = d["traj"][test, 1:4].astype(np.float64)
    ids = [str(d["metas"][int(j)]["sample_id"]) for j in test]
    regimes = [d["metas"][int(j)]["regime"] for j in test]
    params = np.array([true_param(pde, d["metas"][int(j)]) for j in test])
    tt = REV_TRUE_TERMS[pde]
    known_support = list(tt.keys())

    def known_coefs():
        out_ = np.zeros((len(test), len(known_support)))
        for k, t in enumerate(known_support):
            out_[:, k] = params if t.startswith("u_") else tt[t]
        return out_

    def discovered_supplied():
        cs = np.tile((centres * weights[:, None]).sum(0), (len(test), 1))
        for k, t in enumerate(support):
            if t in tt:
                cs[:, k] = params if t.startswith("u_") else tt[t]
        return cs

    rows, summary = [], {"inputs": {"discovery.json": C.sha256_file(Path(disc_dir) / "discovery.json"),
                                    "train_coefs.npz": C.sha256_file(Path(disc_dir) / "train_coefs.npz")}}

    def run_arm(view, init_name, u_init, seed):
        u_rel = np.linalg.norm((u_init - u0).reshape(len(u0), -1), axis=1) / np.linalg.norm(u0.reshape(len(u0), -1), axis=1)
        arms = {}
        t1 = time.time()
        pr = sum(float(weights[k]) * L2.rollout_np_rev(solver, u_init, support, centres[k], dt) for k in range(len(weights)))
        arms["discovered_prior"] = (pr, time.time() - t1)
        t1 = time.time()
        arms["discovered_supplied"] = (L2.rollout_np_rev(solver, u_init, support, discovered_supplied(), dt), time.time() - t1)
        t1 = time.time()
        arms["known_form_supplied"] = (L2.rollout_np_rev(solver, u_init, known_support, known_coefs(), dt), time.time() - t1)
        for arm, (pred, secs) in arms.items():
            joint, hor, ok = PF.score(pred, tgt)
            for n in range(len(test)):
                rows.append([pde, view, init_name, arm, seed, ids[n], regimes[n], "ok" if ok[n] else "numerical_failure", joint[n] if ok[n] else "",
                             *(hor[n] if ok[n] else ["", "", ""]), float(u_rel[n])])
            summary["%s|%s|%s|%s" % (view, init_name, arm, seed)] = {"mean": float(np.nanmean(joint)) if ok.any() else None, "failed": int((~ok).sum()),
                                                                     "n": len(test), "u0_rel": float(u_rel.mean()), "seconds_rollout": round(secs, 2),
                                                                     "mean_h": [float(x) for x in np.nanmean(hor, axis=0)] if ok.any() else None,
                                                                     "key": REV_ARM_KEYS[arm]}

    run_arm("any", "true_u0", u0, "")
    encoders = load_encoders(disc_dir, device, seeds)
    for view in (views or REV_VIEWS):
        cov_u, masks, info = DA.cov_init(d, d["train"], test, view, select=(d["dev_train"], d["dev_val"]))
        summary["cov_selection|%s" % view] = info["selection"]
        run_arm(view, "covariance", cov_u, "")
        for s, net in sorted(encoders.items()):
            t1 = time.time()
            c0 = E.encode(net, u0, masks, device)
            c1 = E.refine_all(net, c0, u0, masks, np.asarray(net["tau2"]))
            u1 = E.decode(net, c1, shape)
            summary["encoder_seconds|%s|%d" % (view, s)] = round(time.time() - t1, 2)
            run_arm(view, "encoder_refine", u1, s)
            u0_enc = E.decode(net, c0, shape)
            summary["encoder_only_u0|%s|%d" % (view, s)] = float((np.linalg.norm((u0_enc - u0).reshape(len(u0), -1), axis=1)
                                                                 / np.linalg.norm(u0.reshape(len(u0), -1), axis=1)).mean())
    C.write_csv_gz_once(out / "per_record.csv.gz", REV_HEADER, rows)
    summary["seconds_total"] = round(time.time() - t_start, 1)
    summary["env"] = C.env_record(device)
    C.write_json_once(out / "evaluate_summary.json", summary)
    return {"pde": pde, "rows": len(rows), "R50": {k: v["mean"] for k, v in summary.items() if k.startswith("R50|") and isinstance(v, dict) and "mean" in v}}


def compare_per_record(new_path, stored_path, *, tol_abs: float = 1e-6, views=None, seeds=None, where=None) -> dict:
    """Receipt helper (R09 b, R11): two per-record files of the pf5 layout, keyed by (view, init, dynamics, method, seed,
    sample_id) (absent columns count as empty). Both sides are first restricted to ``views`` / ``seeds`` / ``where``
    ({column: allowed values}); then every key on either side must be present on both, statuses must agree, and the maximum
    absolute difference per metric is reported and checked against ``tol_abs`` (T2 1e-6; T1 uses 1e-10)."""
    a, b = C.read_csv_gz(new_path), C.read_csv_gz(stored_path)

    def keep(r):
        if views is not None and r.get("view") not in set(views):
            return False
        if seeds is not None and r.get("seed", "") not in {str(s) for s in seeds}:
            return False
        for col, allowed in (where or {}).items():
            if r.get(col, "") not in {str(x) for x in allowed}:
                return False
        return True

    a, b = [r for r in a if keep(r)], [r for r in b if keep(r)]

    def key(r):
        return tuple(r.get(k, "") for k in ("view", "init", "dynamics", "method", "seed", "sample_id"))

    ka, kb = {key(r): r for r in a}, {key(r): r for r in b}
    missing, extra = sorted(set(kb) - set(ka)), sorted(set(ka) - set(kb))
    status_diff, maxima = 0, {}
    for k in set(ka) & set(kb):
        ra, rb = ka[k], kb[k]
        if ra.get("status") != rb.get("status"):
            status_diff += 1
            continue
        for m in ("rel_l2_joint", "h1", "h2", "h3", "u0_rel_l2"):
            if ra.get(m, "") == "" and rb.get(m, "") == "":
                continue
            va, vb = float(ra[m]), float(rb[m])
            maxima[m] = max(maxima.get(m, 0.0), abs(va - vb))
    ok = not missing and not extra and status_diff == 0 and all(v <= tol_abs for v in maxima.values())
    return {"n_new": len(a), "n_stored": len(b), "missing": len(missing), "extra": len(extra), "status_differences": status_diff,
            "max_abs_diff": maxima, "tol_abs": tol_abs, "pass": bool(ok), "first_missing": [list(x) for x in missing[:5]]}


__all__ = ["ARM_KEYS", "HEADER", "INITS", "PF5_METHOD_NAMES", "REV_ARM_KEYS", "REV_HEADER", "REV_TRUE_TERMS", "REV_VIEWS", "compare_per_record", "load_encoders",
           "step_evaluate", "step_evaluate_rev", "true_equation", "true_param", "views_of"]
