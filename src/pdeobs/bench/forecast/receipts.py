"""Equivalence checks of part B against the stored campaign artefacts (cores of receipts R09, R10 and R11 of the API
inventory, section 3.8). Each function reads stored files read-only, writes its own outputs once into a NEW ``workdir``
and returns a JSON-able record with the compared counts, the maxima and ``pass`` under the declared tolerance class:

  T0  identical (digests, ids, supports, choices, masks)
  T1  float64 numpy arithmetic: <= 1e-10 relative (regeneration, discovery, policy, covariance, references)
  T2  float32 networks in the same environment family (CPU venv of the campaign): <= 1e-6 absolute per record and metric
  T3  cross kernel (a GPU-evaluated block replayed on CPU): maxima reported, not gated

Stored layout (pf5-20261109 results root R; rev_pdefind_v1 root V; FORECAST-5 results root X = <rex>/results/fc5):
  R/ks/{pf5_ks_v1.npz, pf5_ks_v1_receipt.json, ks_qualification.json}
  R/<family>/{discovery.json, train_coefs.npz (RD / NS / KS), policy.json, encoder_final_s<seed>.pt, per_record.csv.gz,
              per_record_baselines.csv.gz, reuse_receipt.json (Heat / Burgers)}; V/<heat|burgers>/{discovery.json, train_coefs.npz}
  R/kuramoto_sivashinsky/neural_<fno|deeponet>/{choice.json, final_s<seed>.pt, per_record_neural.csv.gz}
  X/ks_cno/{dev_lr*.json, choice.json}; X/ks_ctrl/{qualification.json, ctrl_fno1d_s<seed>.pt}; X/compose_ks/s<seed>/per_record.csv.gz
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import common as C
from . import data as DA
from . import encoders as E
from . import evaluate as EV
from . import ks1d as KS
from . import neural1d as N1
from . import pdefind as PF

KSF = "kuramoto_sivashinsky"


def _new_dir(workdir) -> Path:
    p = Path(workdir)
    if p.exists() and any(p.iterdir()):
        raise FileExistsError("%s is not empty; receipts write into a new directory" % p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _rel(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return math.inf
    if a.size == 0:
        return 0.0
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


def _maxabs(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return math.inf if a.shape != b.shape else (float(np.max(np.abs(a - b))) if a.size else 0.0)


# ------------------------------------------------------------------------------------------------------ R10: KS data
def ks_store(ks_root) -> dict:
    """T0: the stored state digest equals its receipt; shape, splits, frame spacing as declared."""
    data = KS.load_data(ks_root)
    rec = dict(data.receipt)
    ok = bool(rec.get("state_matches_stored_receipt")) and rec["shape"] == [2400, 15, 128] and rec["splits"] == {"train": 1800, "validation": 300, "test": 300}
    expected_ids = [p for s in KS.SPLITS for p in KS.parent_ids(s)]
    rec["ids_identical"] = list(data.ids) == expected_ids
    rec["pass"] = bool(ok and rec["ids_identical"])
    rec["class"] = "T0"
    return rec


def ks_regenerate(ks_root, device: str = "cpu") -> dict:
    """R10: regenerate the 2,400 states from their seeds with the stored frame spacing; T1 (<= 1e-12 absolute) or bitwise."""
    qual = C.read_json(Path(ks_root) / "ks_qualification.json")
    g = KS.generate_arrays(float(qual["frame_dt"]), device)
    rec = KS.compare_with_stored(g, ks_root)
    rec.update({"numerical_failures": g["numerical_failures"], "frame_dt": g["frame_dt"], "class": "T1 (<= 1e-12 absolute) or bitwise",
                "pass": rec["pass_T1"]})
    return rec


def ks_qualification(ks_root, workdir, device: str = "cpu") -> dict:
    """The frame-spacing rule and the refinement checks recomputed into ``workdir``; T1 against ks_qualification.json."""
    out = _new_dir(workdir)
    new = KS.qualify(out, device)
    old = C.read_json(Path(ks_root) / "ks_qualification.json")
    pers = max(_rel([new["persistence_validation"][dt][f] for f in sorted(old["persistence_validation"][dt])],
                    [old["persistence_validation"][dt][f] for f in sorted(old["persistence_validation"][dt])])
               for dt in old["persistence_validation"])
    refine = max(_rel(new["refinement"][dt]["max_rel_total"], old["refinement"][dt]["max_rel_total"]) for dt in old["refinement"])
    ok = new["frame_dt"] == old["frame_dt"] and pers <= 1e-10 and refine <= 1e-6
    return {"frame_dt_new": new["frame_dt"], "frame_dt_stored": old["frame_dt"], "max_rel_persistence": pers, "max_rel_refinement_total": refine,
            "class": "T1 (persistence 1e-10; the refinement maxima are error estimates near 1e-7: 1e-6 relative)", "pass": bool(ok)}


# ------------------------------------------------------------------------------------------------------ R11: KS networks
def neural1d_replay(ks_root, pf5_results, method: str, workdir, seeds=C.FORMAL_SEEDS, device: str = "cpu", tol: float = 1e-6) -> dict:
    """A stored pf5 KS network (method fno1d / deeponet1d) evaluated under every KS layout against per_record_neural.csv.gz."""
    out = _new_dir(workdir)
    d = DA.load_ks(ks_root)
    token = N1.METHODS[method]
    nd = Path(pf5_results) / KSF / ("neural_%s" % token)
    res = {"method": method, "seeds": {}}
    for s in seeds:
        m, payload = N1.load_model(nd / ("final_s%d.pt" % s), method, device)
        rows, summ = N1.evaluate_layouts(m, d, method, s, device)
        p = out / ("per_record_%s_s%d.csv.gz" % (token, s))
        C.write_csv_gz_once(p, N1.HEADER, rows)
        res["seeds"][str(s)] = EV.compare_per_record(p, nd / "per_record_neural.csv.gz", tol_abs=tol, seeds=[s])
    res["pass"] = all(v["pass"] for v in res["seeds"].values())
    res["class"] = "T2 (CPU-trained, CPU-evaluated; expected bitwise with the campaign venv and thread count)"
    return res


def cno_gate(fc5_results, ks_root=None, *, retrain: bool = False, device: str = "cpu") -> dict:
    """E-0010: the stored KS CNO1d choice records a FAILED gate equal to :data:`~.neural1d.CNO1D_GATE_E0010` (values to the
    4 decimals of the decision record); with ``retrain`` the gate is recomputed (32 parents, 300 epochs, seed 7; T2 on the
    fit value, the verdict must be identical)."""
    ch = C.read_json(Path(fc5_results) / "ks_cno" / "choice.json")
    q = ch.get("qualification") or {}
    ref = N1.CNO1D_GATE_E0010["qualification"]
    rec = {"stored": {k: q.get(k) for k in ("small_data_fit_rel_l2", "pass_fit", "observation_use_rel_change", "pass_observation_use",
                                            "checkpoint_reload_max_abs_diff", "pass_reload")}, "stored_qualified": ch.get("qualified"), "stored_lr": ch.get("lr")}
    match = (ch.get("qualified") is False and q.get("pass_fit") is False and q.get("pass_observation_use") is True and q.get("pass_reload") is True
             and abs(float(q.get("small_data_fit_rel_l2", -1)) - ref["small_data_fit_rel_l2"]) <= 5e-5 and float(ch.get("lr", 0)) == 1e-3)
    rec["matches_decision_record"] = bool(match)
    rec["gate_report"] = N1.gate_report(q, method="cno1d")
    if retrain:
        d = DA.load_ks(ks_root)
        new = N1.qualify_1d(d, N1.builder("cno1d"), float(ch["lr"]), device, N1.mixture_mask_fn(fixed=True))
        rec["recomputed"] = new
        rec["fit_abs_diff"] = abs(new["small_data_fit_rel_l2"] - float(q["small_data_fit_rel_l2"]))
        rec["verdict_identical"] = N1.qualified(new) == bool(ch.get("qualified"))
    rec["pass"] = bool(match and rec.get("verdict_identical", True))
    rec["class"] = "T0 (verdict, flags) + decision-record values; retrain: T2 on the fit value (reported), verdict identical (gated)"
    return rec


def ks_control_replay(ks_root, pf5_results, fc5_results, workdir, seeds=C.FORMAL_SEEDS, device: str = "cpu", tol: float = 1e-6,
                      with_cov: bool = False) -> dict:
    """compose_ks of the stored encoders, control FNO1d and pf5 FNO1d against the stored compose_ks per-record files (T2)."""
    from . import control as CT
    out = _new_dir(workdir)
    fam = Path(pf5_results) / KSF
    res = CT.step_compose_ks(DA.load_ks(ks_root), fam, Path(fc5_results) / "ks_ctrl", fam / "neural_fno", out, seeds, device, with_cov=with_cov)
    arms = None if with_cov else {"init": ["true_u0", "encoder_refine"]}      # the stored run may or may not hold the --with-cov arm
    cmp = {str(s): EV.compare_per_record(out / ("s%d" % s) / "per_record.csv.gz", Path(fc5_results) / "compose_ks" / ("s%d" % s) / "per_record.csv.gz",
                                         tol_abs=tol, where=arms) for s in seeds}
    return {"means": res, "seeds": cmp, "pass": all(v["pass"] for v in cmp.values()), "class": "T2"}


def compose2d_replay(d, data_root, encoder_dir, x5c_runs, pf5_runs, stored_dir, workdir, seeds=C.FORMAL_SEEDS, device: str = "cpu",
                     tol: float = 1e-6, with_cov: bool = False) -> dict:
    """compose2d of one 2-D family through bench (inputs verified, two replay gates, arms) against the stored
    compose2d/<family>/s<seed>/per_record.csv.gz (both CPU replays with the cuFFT-compatible inverse FFT: T2)."""
    from . import control as CT
    out = _new_dir(workdir)
    res = CT.step_compose2d(d, data_root, encoder_dir, x5c_runs, pf5_runs, out, seeds, device, with_cov=with_cov)
    arms = None if with_cov else {"init": ["true_u0", "encoder_refine"]}
    cmp = {str(s): EV.compare_per_record(out / ("s%d" % s) / "per_record.csv.gz", Path(stored_dir) / ("s%d" % s) / "per_record.csv.gz", tol_abs=tol,
                                         where=arms) for s in seeds if str(s) not in {str(k) for k in res["failures"]}}
    return {"run": res, "seeds": cmp, "pass": bool(cmp) and not res["failures"] and all(v["pass"] for v in cmp.values()), "class": "T2"}


# ------------------------------------------------------------------------------------------------------ R09: the hybrid
def discovery_replay(d, stored_disc_dir, workdir, *, cohort: str = "pf5", processes: int = 1, device: str = "cpu", tol: float = 1e-10) -> dict:
    """R09 (a): discovery recomputed into ``workdir`` against the stored discovery (identical supports and choice, T1 on
    coefficients, prior and development rollout scores)."""
    out = _new_dir(workdir)
    PF.step_discover(d, out, device, cohort=cohort, processes=processes)
    new, old = C.read_json(out / "discovery.json"), C.read_json(Path(stored_disc_dir) / "discovery.json")
    zn, zo = np.load(out / "train_coefs.npz"), np.load(Path(stored_disc_dir) / "train_coefs.npz")
    dev = {}
    for r in old["dev"]:
        a, b = new["dev"].get(r, {}), old["dev"][r]
        dev[r] = {"support_identical": a.get("support") == b.get("support"), "failed_identical": a.get("dev_rollout_failed") == b.get("dev_rollout_failed"),
                  "rollout_rel": _rel([a.get("dev_rollout_mean") or 0.0], [b.get("dev_rollout_mean") or 0.0])}
    arms = {k: new.get("discovery_arms", {}).get(k, {}).get("support") == v.get("support") for k, v in (old.get("discovery_arms") or {}).items()}
    rec = {"chosen_identical": new.get("chosen") == old.get("chosen"), "support_identical": new["final"]["support"] == old["final"]["support"],
           "dev": dev, "arms_support_identical": arms, "coefs_rel": _rel(zn["coefs"], zo["coefs"]), "centres_rel": _rel(zn["centres"], zo["centres"]),
           "weights_identical": bool(np.array_equal(zn["weights"], zo["weights"])), "labels_identical": bool(np.array_equal(zn["labels"], zo["labels"])),
           "rows_identical": bool(np.array_equal(zn["rows"], zo["rows"]))}
    rec["pass"] = bool(rec["chosen_identical"] and rec["support_identical"] and all(v["support_identical"] and v["failed_identical"] and v["rollout_rel"] <= tol
                                                                                   for v in dev.values())
                       and all(arms.values()) and rec["coefs_rel"] <= tol and rec["centres_rel"] <= tol and rec["labels_identical"] and rec["rows_identical"])
    rec["class"] = "T0 supports / choice / labels, T1 coefficients and rollout scores (1e-10 relative)"
    return rec


def policy_replay(d, disc_dir, stored_policy, workdir, device: str = "cpu", tol: float = 1e-10) -> dict:
    """The parameter policy recomputed on the development records against the stored policy.json (T0 choice, T1 scores)."""
    out = _new_dir(workdir)
    PF.step_policy(d, disc_dir, out, device)
    new, old = C.read_json(out / "policy.json"), C.read_json(stored_policy)
    rec = {"chosen_new": new["chosen"], "chosen_stored": old["chosen"], "scores_rel": _rel([new["scores"][k] for k in PF.POLICIES], [old["scores"][k] for k in PF.POLICIES])}
    if old.get("classifier"):
        rec["classifier_W_rel"] = _rel(new["classifier"]["W"], old["classifier"]["W"])
    rec["pass"] = bool(new["chosen"] == old["chosen"] and rec["scores_rel"] <= tol and rec.get("classifier_W_rel", 0.0) <= tol)
    rec["class"] = "T0 choice, T1 scores"
    return rec


def hybrid_replay(d, disc_dir, family_dir, workdir, *, views=None, seeds=C.FORMAL_SEEDS, device: str = "cpu", tol: float = 1e-6,
                  gated: bool = True, inits=EV.INITS) -> dict:
    """R09 (b): the stored encoders + refinement + rollout (and the covariance / true-u0 arms) evaluated into ``workdir`` and
    compared with the stored per_record.csv.gz of the family (``family_dir``) on the evaluated views, seeds and ``inits``.
    ``gated`` False for families evaluated on a GPU in the campaign (class T3: maxima reported); ``inits=("encoder_refine",)``
    for a GPU-only job without the CPU-bound covariance selection."""
    out = _new_dir(workdir)
    views = list(views or (KS.PRIMARY if d["dim"] == 1 else DA.VIEWS))
    EV.step_evaluate(d, disc_dir, family_dir, out, device, views=views, seeds=seeds, inits=tuple(inits))
    cmp = EV.compare_per_record(out / "per_record.csv.gz", Path(family_dir) / "per_record.csv.gz", tol_abs=tol, views=views + ["any"],
                                where={"seed": [str(s) for s in seeds] + [""], "init": list(inits)})
    stored_env = (C.read_json(Path(family_dir) / "evaluate_summary.json").get("env") or {}) if (Path(family_dir) / "evaluate_summary.json").exists() else {}
    return {"compare": cmp, "stored_env": {k: stored_env.get(k) for k in ("torch", "gpu", "partition")}, "gated": gated,
            "class": "T2 (CPU-evaluated families)" if gated else "T3 (GPU-evaluated family replayed on %s; maxima reported)" % device,
            "pass": bool(cmp["pass"]) if gated else None}


def rev_hybrid_replay(d, rev_dir, workdir, *, views=("R50", "H", "CL"), seeds=C.FORMAL_SEEDS, device: str = "cpu", tol: float = 1e-6,
                      gated: bool = False) -> dict:
    """REV-PDEFIND (Heat / Burgers): the cohort's own evaluation recomputed into ``workdir`` against rev_pdefind_v1/<pde>/
    per_record.csv.gz. The stored blocks ran on the campaign's devices (GPU lanes for part of the follow-up): class T3 unless
    the stored summary's env shows the same CPU environment (``gated``)."""
    out = _new_dir(workdir)
    EV.step_evaluate_rev(d, rev_dir, out, device, views=list(views), seeds=seeds)
    cmp = EV.compare_per_record(out / "per_record.csv.gz", Path(rev_dir) / "per_record.csv.gz", tol_abs=tol, views=list(views) + ["any"],
                                where={"seed": [str(s) for s in seeds] + [""]})
    stored_env = (C.read_json(Path(rev_dir) / "evaluate_summary.json").get("env") or {}) if (Path(rev_dir) / "evaluate_summary.json").exists() else {}
    return {"compare": cmp, "stored_env": {k: stored_env.get(k) for k in ("torch", "gpu", "partition")}, "gated": gated,
            "class": "T2" if gated else "T3 (maxima reported)", "pass": bool(cmp["pass"]) if gated else None}


def baselines_replay(d, family_dir, workdir, *, views=None, tol: float = 1e-10) -> dict:
    """The three references recomputed into ``workdir`` against the stored per_record_baselines.csv.gz (T1)."""
    from . import baselines as BL
    out = _new_dir(workdir)
    views = list(views or BL.views_of(d))
    BL.step_baselines(d, out, views=views)
    cmp = EV.compare_per_record(out / "per_record_baselines.csv.gz", Path(family_dir) / "per_record_baselines.csv.gz", tol_abs=tol, views=views)
    return {"compare": cmp, "pass": cmp["pass"], "class": "T1 (numpy float64; 1e-10 absolute on errors below 1)"}


def target_free_equivalence(d, disc_dir, family_dir, seed: int, view: str, device: str = "cpu") -> dict:
    """The bench target-free path (zero-filled inputs through :mod:`.predictors`) against the campaign path (the true u0
    with the view's masks, as step_evaluate reads it) on the test records: hybrid and covariance arms; expected bitwise."""
    from . import predictors as PR
    test = d["test"]
    u0 = d["traj"][test, 0].astype(np.float64)
    m = DA.view_masks(d, test, view)
    disc = PF.load_discovery(disc_dir)
    policy = C.read_json(Path(family_dir) / "policy.json")
    solver = PF.solver_of(d, device)
    net = E.load_encoder(Path(family_dir) / ("encoder_final_s%d.pt" % int(seed)), device)
    u1 = E.decode(net, E.refine_all(net, E.encode(net, u0, m, device), u0, m, np.asarray(net["tau2"])), d["traj"].shape[2:])
    camp = PF.policy_forecast(d, solver, u1, disc["support"], disc["centres"], disc["weights"], policy, m, u0)
    u_cov, _, _ = DA.cov_init(d, d["train"], test, view, select=(d["dev_train"], d["dev_val"]))
    camp_cov = PF.policy_forecast(d, solver, u_cov, disc["support"], disc["centres"], disc["weights"], policy, m, u0)
    if d["dim"] == 1:
        inp = KS.inputs(KS.records_from_data_dict(d, "test"), "ks1d:%s" % view)
    else:
        inp = PR.paper_inputs(d, "test", view)
    bench = PR.predict(PR.hybrid(d, disc_dir, family_dir, seed, device), inp).values[..., 0]
    bench_cov = PR.predict(PR.cov_discovered(d, disc_dir, family_dir, view, device), inp).values[..., 0]
    rec = {"view": view, "seed": int(seed), "hybrid_max_abs": _maxabs(bench, camp), "cov_max_abs": _maxabs(bench_cov, camp_cov),
           "masks_identical": bool(np.array_equal(inp.available, m))}
    rec["bitwise"] = rec["hybrid_max_abs"] == 0.0 and rec["cov_max_abs"] == 0.0
    rec["pass"] = bool(rec["masks_identical"] and rec["hybrid_max_abs"] <= 1e-12 and rec["cov_max_abs"] <= 1e-12)
    rec["class"] = "T0 masks; expected bitwise forecasts (gate 1e-12 absolute)"
    return rec


def encoder_digests(family: str, family_dir, seeds=C.FORMAL_SEEDS) -> dict:
    """T0: the final encoders against the recorded digests (RD / NS) or the reuse receipt (Heat / Burgers)."""
    recs = {str(s): E.verify_encoder_file(family, Path(family_dir) / ("encoder_final_s%d.pt" % s)) for s in seeds
            if (Path(family_dir) / ("encoder_final_s%d.pt" % s)).exists()}
    return {"files": recs, "pass": bool(recs) and all(r["verified"] is not False for r in recs.values()), "class": "T0"}


__all__ = ["baselines_replay", "cno_gate", "compose2d_replay", "discovery_replay", "encoder_digests", "hybrid_replay", "ks_control_replay",
           "ks_qualification",
           "ks_regenerate", "ks_store", "neural1d_replay", "policy_replay", "rev_hybrid_replay", "target_free_equivalence"]
