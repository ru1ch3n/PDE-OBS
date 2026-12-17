"""Same-supervision full-state control of FORECAST-5 (component F06) and the composition evaluators (compose_ks,
compose2d): the frozen PF5 encoder + closed-form refinement gives u0_hat, which feeds a full-state network trained on
complete training states (frame 0 -> frames 1-3).

Port of ``rex/fc5.py`` (blob 7858dbb3, cohort x5-20261110), unchanged in arithmetic:
  CTRL_LR / EPOCHS_FINAL / REPLAY_TOL :65-77, frozen_ks_ctrl :334-344, frozen_compose :345-370, full_mask_fn :594-598,
  step_ks_ctrl_train :863-904, step_compose_ks :907-978, geometry_layout :1001-1010, geometry_of_test_records :1013-1039,
  infer_fno_arch :1136-1156, map_state_dict :1159-1183, build_fno2d_ar :1186-1188, load_campaign_fno :1204-1227,
  predict_ar :1230-1251, fft_guard :1291-1299 (here: pdeobs.revision.fftcompat only), replay_compare :1302-1319,
  compose2d_seed :1322-1390, COMPOSE_MAP / LABELS :1594-1620.

Arms (per-record rows of the pf5 evaluation layout, ``init x dynamics``):
  encoder_refine x fullstate_fno(1d)      method:fullstate_control      ordinary information (the supervision control; not
                                                                        in the five-method count)
  covariance x fullstate_fno(1d)          method:fullstate_control_cov  ordinary information (control variant, --with-cov)
  true_u0 x fullstate_fno(1d), view any   diag:true_u0_fullstate        privileged: complete true u0
  encoder_refine x mxr3_fno(1d)_onesmask  diag:enc_mxr3fno_ones         ordinary information, zero-training diagnostic (the
                                                                        MXR3 FNO never saw a complete first input)
Seeds pair encoder s with full-state FNO s and with PF5 FNO s (E-0004).

KS (1-D, CPU): the full-state FNO1d is the pf5 FNO1d trained with every site observed (lr 1e-3 frozen by E-0004, 500
epochs; the campaign record: qualification fit 0.0218 pass; 287,811 parameters). 2-D: the full-state FNO (X5C runs,
AutoregressiveModel(CompactFNO2d), protocol FULL, lr 1e-3, 500 epochs) is trained by the campaign trainer (supp/train.py,
FULL protocol: a campaign bridge, not ported here); this module loads its checkpoint into the public classes and replays
it on CPU with the cuFFT-compatible inverse FFT (pdeobs.revision.fftcompat, TF32 off, batch 32). Two replay gates must pass
before any 2-D arm is written: the X5C true-u0 block reproduces eval/h5/FULL.score.json and the PF5 FNO R50 block
reproduces eval/old9/R50__rep0.score.json, max per-record relative difference <= 1e-3; a failed gate writes no arm.
"""
from __future__ import annotations

import contextlib
import hashlib
import math
import time
from pathlib import Path

import numpy as np

from . import common as C
from . import data as DA
from . import encoders as E
from . import ks1d as KS
from . import neural1d as N1

CTRL_LR = 1e-3
EPOCHS_FINAL = 500
REPLAY_TOL = 1e-3
VIEWS_2D = ("R50", "H", "CL", "R65", "R80", "BL", "LI", "V", "BD")
HEADER = ["family", "view", "init", "dynamics", "seed", "sample_id", "regime", "status", "rel_l2_joint", "h1", "h2", "h3", "u0_rel_l2"]
COMPOSE_MAP = {("encoder_refine", "fullstate_fno"): "ctrl_fullstate", ("encoder_refine", "fullstate_fno1d"): "ctrl_fullstate",
               ("covariance", "fullstate_fno"): "ctrl_fullstate_cov", ("covariance", "fullstate_fno1d"): "ctrl_fullstate_cov",
               ("true_u0", "fullstate_fno"): "diag_trueu0_fullstate", ("true_u0", "fullstate_fno1d"): "diag_trueu0_fullstate",
               ("encoder_refine", "mxr3_fno_onesmask"): "diag_enc_mxr3fno_ones", ("encoder_refine", "mxr3_fno1d_onesmask"): "diag_enc_mxr3fno_ones"}
BENCH_KEYS = {"ctrl_fullstate": "method:fullstate_control", "ctrl_fullstate_cov": "method:fullstate_control_cov",
              "diag_trueu0_fullstate": "diag:true_u0_fullstate", "diag_enc_mxr3fno_ones": "diag:enc_mxr3fno_ones"}
LABELS = {
    "ctrl_fullstate": ("Supervision control: frozen PF5 encoder + refinement u0_hat -> full-state FNO trained on complete training frames",
                       "ordinary information (supervision control; not in the five-method count)"),
    "ctrl_fullstate_cov": ("Control variant: covariance u0 -> full-state FNO", "ordinary information (control variant)"),
    "diag_enc_mxr3fno_ones": ("Zero-training diagnostic: u0_hat -> PF5 MXR3 FNO with an all-ones mask",
                              "ordinary information; diagnostic (that FNO never saw a complete first input in training)"),
    "diag_trueu0_fullstate": ("True complete u0 -> full-state FNO", "privileged: complete true u0"),
}
KS_CTRL_RECORD = {"params": 287811, "qualification_fit": 0.0218, "seeds_trained": [1101, 1102, 1103], "train_seconds": "433-501",
                  "final_loss": "~4e-7", "source": "expansion STATE.md E-0010 (KS control)"}


# ------------------------------------------------------------------------------------------------- KS: full-state FNO1d
def train_ks_control(d, seed: int, device: str = "cpu", *, threads: int | None = None, log=print) -> dict:
    """The KS full-state FNO1d of one formal seed (rex/fc5.py:863-904): pf5 FNO1d, every site observed, lr 1e-3, 500
    epochs, the 1,800 training parents; no test record is read."""
    C.set_threads(threads)
    if int(seed) not in C.FORMAL_SEEDS:
        raise ValueError("seed %d is not a formal seed" % seed)
    return N1.train_1d(d, N1.builder("fno1d"), CTRL_LR, int(seed), EPOCHS_FINAL, device, N1.full_mask_fn(KS.N), log=log)


def qualify_ks_control(d, device: str = "cpu") -> dict:
    """The pf5 neural1d checks with all-ones masks (fit < 0.1 on 32 parents in 300 epochs, observation use > 0.05, reload <
    1e-5), training parents only; the control training refuses to continue if one fails."""
    return N1.qualify_1d(d, N1.builder("fno1d"), CTRL_LR, device, N1.full_mask_fn(KS.N))


def step_ks_control(d, out, seed: int, device: str = "cpu", *, threads: int | None = None) -> dict:
    """qualification.json (first call) and ctrl_fno1d_s<seed>.pt + ctrl_s<seed>.json, written once into ``out``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    qp = out / "qualification.json"
    if not qp.exists():
        q = qualify_ks_control(d, device)
        C.write_json_once(qp, {"qualification": q, "qualified": N1.qualified(q), "lr": CTRL_LR, "masks": "all ones", "utc": C.utc()})
    q = C.read_json(qp)
    if not q.get("qualified"):
        raise N1.GateFailed("the KS full-state FNO1d failed its checks %s" % q.get("qualification"),
                            N1.gate_report(q.get("qualification") or {}, method="method:fullstate_control"))
    ck = out / ("ctrl_fno1d_s%d.pt" % int(seed))
    if ck.exists():
        raise FileExistsError("%s exists; bench results are never overwritten" % ck)
    m = train_ks_control(d, seed, device, threads=threads)
    N1.save_model(ck, m, lr=CTRL_LR, seed=int(seed), method="fno_fullstate", masks="all ones", epochs=EPOCHS_FINAL)
    C.write_json_once(out / ("ctrl_s%d.json" % int(seed)), {"seed": int(seed), "lr": CTRL_LR, "epochs": EPOCHS_FINAL, "params": m["params"],
                                                           "seconds": m["seconds"], "final_loss": m["history"][-1], "checkpoint_sha256": C.sha256_file(ck),
                                                           "qualification_sha256": C.sha256_file(qp), "test_data_read": False, "utc": C.utc()})
    return {"seed": int(seed), "seconds": m["seconds"]}


def rel_err_u0(u, u0) -> np.ndarray:
    n = len(u0)
    return np.linalg.norm((np.asarray(u) - u0).reshape(n, -1), axis=1) / np.linalg.norm(u0.reshape(n, -1), axis=1)


def eval_rows(family, view, init, dyn, seed, ids, regimes, j, h, ok, u_rel=None) -> list:
    rows = []
    for n in range(len(ids)):
        good = bool(ok[n])
        rows.append([family, view, init, dyn, seed, ids[n], regimes[n], "ok" if good else "numerical_failure", float(j[n]) if good else "",
                     *([float(x) for x in h[n]] if good else ["", "", ""]), "" if u_rel is None else float(u_rel[n])])
    return rows


def block_summary(j, h, ok, u_rel=None) -> dict:
    ok = np.asarray(ok, dtype=bool)
    rec = {"n": int(len(j)), "failed": int((~ok).sum()), "mean": float(np.mean(np.asarray(j)[ok])) if ok.any() else None,
           "mean_h": [float(x) for x in np.mean(np.asarray(h)[ok], axis=0)] if ok.any() else None}
    if u_rel is not None:
        rec["u0_rel_mean"] = float(np.mean(u_rel))
    return rec


def compose_ks(d, encoder: dict, control: dict, pf5_fno: dict, seed: int, device: str = "cpu", *, with_cov: bool = False) -> tuple[list, dict]:
    """The KS composition arms of one seed on the 300 test parents (rex/fc5.py:907-978): (per-record rows, block summaries).
    ``encoder``: :func:`~.encoders.load_encoder`; ``control`` / ``pf5_fno``: :func:`~.neural1d.load_model` of the full-state
    FNO1d and of the pf5 MXR3 FNO1d of the same seed."""
    test = d["test"]
    ids = [str(d["metas"][int(i)]["sample_id"]) for i in test]
    regimes = ["ks"] * len(ids)
    u0 = d["traj"][test, 0].astype(np.float64)
    tgt = d["traj"][test, 1:4].astype(np.float64)
    shape = d["traj"].shape[2:]
    ones = np.ones((len(test), KS.N), dtype=bool)
    rows, summ = [], {}

    def add(view, init, dyn, pred, u_rel):
        j, h, ok = C.score(pred, tgt)
        rows.extend(eval_rows(KS.FAMILY, view, init, dyn, seed, ids, regimes, j, h, ok, u_rel))
        summ["%s|%s|%s" % (view, init, dyn)] = block_summary(j, h, ok, u_rel)

    add("any", "true_u0", "fullstate_fno1d", N1.predict(control, u0, ones, device), np.zeros(len(test)))
    for v in KS.LAYOUTS:
        m_v = KS.masks(v, ids, 0)
        c0 = E.encode(encoder, u0, m_v, device)
        c1 = E.refine_all(encoder, c0, u0, m_v, np.asarray(encoder["tau2"]))
        uh = E.decode(encoder, c1, shape)
        u_rel = rel_err_u0(uh, u0)
        add(v, "encoder_refine", "fullstate_fno1d", N1.predict(control, uh, ones, device), u_rel)
        add(v, "encoder_refine", "mxr3_fno1d_onesmask", N1.predict(pf5_fno, uh, ones, device), u_rel)
        if with_cov:
            u_cov, m_c, info = DA.cov_init(d, d["train"], test, v, select=(d["dev_train"], d["dev_val"]))
            if not np.array_equal(np.asarray(m_c, dtype=bool), np.asarray(m_v, dtype=bool)):
                raise RuntimeError("covariance masks differ from the evaluation masks (%s)" % v)
            add(v, "covariance", "fullstate_fno1d", N1.predict(control, u_cov, ones, device), rel_err_u0(u_cov, u0))
            summ["cov_reg|%s" % v] = info.get("reg")
    return rows, summ


def step_compose_ks(d, encoder_dir, control_dir, pf5_fno_dir, out, seeds=C.FORMAL_SEEDS, device: str = "cpu", *, with_cov: bool = False,
                    threads: int | None = None) -> dict:
    """compose-ks for the given seeds: reads encoder_final_s<s>.pt (pf5 KS results), ctrl_fno1d_s<s>.pt and the pf5
    neural_fno/final_s<s>.pt; writes s<seed>/per_record.csv.gz and s<seed>/summary.json once under ``out``."""
    C.set_threads(threads)
    done = {}
    for s in seeds:
        paths = {"encoder": Path(encoder_dir) / ("encoder_final_s%d.pt" % s), "control_fno1d": Path(control_dir) / ("ctrl_fno1d_s%d.pt" % s),
                 "pf5_fno1d": Path(pf5_fno_dir) / ("final_s%d.pt" % s)}
        for p in paths.values():
            if not p.exists():
                raise FileNotFoundError(p)
        enc = E.load_encoder(paths["encoder"], device)
        ctrl, _ = N1.load_model(paths["control_fno1d"], "fno1d", device)
        diag, _ = N1.load_model(paths["pf5_fno1d"], "fno1d", device)
        rows, summ = compose_ks(d, enc, ctrl, diag, int(s), device, with_cov=with_cov)
        sd = Path(out) / ("s%d" % int(s))
        C.write_csv_gz_once(sd / "per_record.csv.gz", HEADER, rows)
        C.write_json_once(sd / "summary.json", {"family": KS.FAMILY, "seed": int(s), "blocks": summ, "with_cov": bool(with_cov),
                                                "inputs": {k: {"name": p.name, "sha256": C.sha256_file(p)} for k, p in paths.items()},
                                                "files": {"per_record.csv.gz": C.sha256_file(sd / "per_record.csv.gz")},
                                                "population_test": {"n": len(d["test"]), "ids_sha256": C.ids_sha256(d["metas"][int(i)]["sample_id"] for i in d["test"])},
                                                "env": C.env_record(device), "utc": C.utc()})
        done[int(s)] = {k: v.get("mean") for k, v in summ.items() if isinstance(v, dict) and k.split("|")[0] in ("any", "KU64", "KC64")}
    return done


# ------------------------------------------------------------------------------------------------- 2-D: campaign FNO replay
def geometry_layout(g) -> np.ndarray:
    """(B, ...) geometry -> (B, G, H, W) by the rule of pdeobs.training._to_tensor(layout='auto')."""
    g = np.asarray(g, dtype=np.float32)
    if g.ndim == 3:
        return g[:, None]
    if g.ndim == 4:
        if g.shape[-1] <= 8 and g.shape[-1] < g.shape[1]:
            return np.ascontiguousarray(np.moveaxis(g, -1, 1))
        return g
    raise ValueError("geometry must be (B, H, W) or (B, ., ., .), got %s" % (g.shape,))


def geometry_of_test_records(family: str, data_root, d) -> tuple[np.ndarray, dict]:
    """The stored geometry channel of every test record, read through the benchmark dataset exactly as the campaign does;
    the record order and the initial state are checked against :func:`~.data.load_family`."""
    from ...dataset import BenchmarkDataset
    base = Path(data_root) / family / DA.BOUNDARY[family] / "smooth_grf"
    shards = sorted(base.glob("*/shard_*.h5"))
    if len(shards) != 12:
        raise FileNotFoundError("expected 12 shards under %s, found %d" % (base, len(shards)))
    rep = "vorticity" if family == "navier_stokes" else "native"
    ds = BenchmarkDataset(shards, task="rollout", horizon=3, history_steps=1, seed=C.CAMPAIGN_SEED, mask={"protocol": "random_3pct", "ratio": 0.5},
                          state_representation=rep)
    if len(ds) != len(d["metas"]):
        raise RuntimeError("dataset has %d records, load_family %d" % (len(ds), len(d["metas"])))
    gs = []
    for j in d["test"]:
        item = ds[int(j)]
        sid = str(item["metadata"].get("sample_id"))
        if sid != str(d["metas"][int(j)]["sample_id"]):
            raise RuntimeError("record order differs at index %d: %s vs %s" % (int(j), sid, d["metas"][int(j)]["sample_id"]))
        init = np.asarray(item["initial_state"], dtype=np.float32).reshape(d["traj"].shape[2:])
        if not np.array_equal(init, d["traj"][int(j), 0]):
            raise RuntimeError("initial state of %s differs between the dataset view and load_family" % sid)
        gs.append(np.asarray(item["geometry"], dtype=np.float32))
    G = geometry_layout(np.stack(gs))
    return G, {"shape": list(G.shape), "constant_over_records": bool(np.all(G == G[:1])), "min": float(G.min()), "max": float(G.max()),
               "sha256": hashlib.sha256(np.ascontiguousarray(G).tobytes()).hexdigest(), "state_representation": rep}


def _bare_keys(sd) -> dict:
    out = {}
    for k, v in sd.items():
        b = k
        for pre in ("module.", "_orig_mod.", "one_step_model."):
            if b.startswith(pre):
                b = b[len(pre):]
        out[b] = v
    return out


def infer_fno_arch(sd):
    """CompactFNO2d keyword arguments from a state dict (scalar state: in = out channels; geometry channels = lift inputs -
    state - mask - two grid channels). A normaliser-wrapped (NormWrap) checkpoint is refused."""
    b = _bare_keys(sd)
    if any(k.startswith("base.") for k in b):
        raise ValueError("normaliser-wrapped (NormWrap) checkpoint: refused, it is not a raw-value FNO")
    for k in ("lift.weight", "spectral.0.weight_pos", "project.2.weight"):
        if k not in b:
            raise KeyError("not a CompactFNO2d state dict (missing %s)" % k)
    lift = tuple(b["lift.weight"].shape)
    width, lift_in = int(lift[0]), int(lift[1])
    layers = 1 + max(int(k.split(".")[1]) for k in b if k.startswith("spectral.") and k.endswith(".weight_pos"))
    wp = tuple(b["spectral.0.weight_pos"].shape)
    if wp[2] != wp[3]:
        raise ValueError("unequal spectral modes %s (CompactFNO2d uses one mode count)" % (wp,))
    out_ch = int(b["project.2.weight"].shape[0])
    geo = lift_in - out_ch - 1 - 2
    if geo < 0:
        raise ValueError("lift has %d input channels: too few for state %d + mask + grid" % (lift_in, out_ch))
    arch = {"in_channels": out_ch, "out_channels": out_ch, "width": width, "modes": int(wp[2]), "layers": layers, "geometry_channels": geo}
    return arch, {"lift_in": lift_in, "rule": "in = out (scalar state); geometry = lift_in - in - 1 (mask) - 2 (grid)"}


def map_state_dict(sd, target_keys):
    """Key mapping onto the public model: strips 'module.' (DataParallel) and '_orig_mod.' (torch.compile), adds or strips
    the autoregressive wrapper prefix 'one_step_model.'; refuses normaliser-wrapped checkpoints and any key-set difference."""
    target_keys = list(target_keys)
    cur = dict(sd)
    notes = []
    for pre in ("module.", "_orig_mod."):
        if cur and all(k.startswith(pre) for k in cur):
            cur = {k[len(pre):]: v for k, v in cur.items()}
            notes.append("stripped '%s'" % pre)
    if any(k.startswith("base.") for k in cur):
        raise ValueError("normaliser-wrapped checkpoint (NormWrap 'base.' keys): refused, it is not a raw-value FNO")
    want_ar = bool(target_keys) and all(k.startswith("one_step_model.") for k in target_keys)
    have_ar = bool(cur) and all(k.startswith("one_step_model.") for k in cur)
    if want_ar and not have_ar:
        cur = {"one_step_model." + k: v for k, v in cur.items()}
        notes.append("added 'one_step_model.'")
    elif have_ar and not want_ar:
        cur = {k[len("one_step_model."):]: v for k, v in cur.items()}
        notes.append("stripped 'one_step_model.'")
    missing = sorted(set(target_keys) - set(cur))
    extra = sorted(set(cur) - set(target_keys))
    if missing or extra:
        raise KeyError("state dict does not match the public model: missing %s, unexpected %s" % (missing[:8], extra[:8]))
    return cur, (notes or ["identity: keys equal"])


def build_fno2d_ar(arch: dict):
    from ...methods.neural import AutoregressiveModel, CompactFNO2d
    return AutoregressiveModel(one_step_model=CompactFNO2d(**arch))


def load_campaign_fno(checkpoint, device: str = "cpu"):
    """A campaign FNO checkpoint (``checkpoints/last.pt`` of a run, payload 'model_state') loaded strictly into the public
    AutoregressiveModel(CompactFNO2d) through the key mapping (rex/fc5.py:1204-1227); the run directory may be given."""
    import torch
    ck = Path(checkpoint)
    if ck.is_dir():
        ck = ck / "checkpoints" / "last.pt"
    payload = torch.load(ck, map_location="cpu", weights_only=False)
    sd = payload["model_state"] if isinstance(payload, dict) and "model_state" in payload else payload
    arch, arch_notes = infer_fno_arch(sd)
    model = build_fno2d_ar(arch)
    mapped, notes = map_state_dict(sd, list(model.state_dict().keys()))
    target = model.state_dict()
    bad = [k for k in target if tuple(target[k].shape) != tuple(mapped[k].shape)]
    if bad:
        raise ValueError("%s: shape mismatch for %s" % (ck, bad[:5]))
    model.load_state_dict(mapped, strict=True)
    model.to(device).eval()
    return model, {"architecture": arch, "arch_notes": arch_notes, "key_mapping": notes, "params": int(sum(p.numel() for p in model.parameters())),
                   "checkpoint_sha256": C.sha256_file(ck), "payload_epoch": payload.get("epoch") if isinstance(payload, dict) else None}


def fft_guard(device: str):
    """CPU inference of a GPU-trained FNO needs cuFFT's large-batch C2R semantics (pdeobs.revision.fftcompat)."""
    if not str(device).startswith("cpu"):
        return contextlib.nullcontext, "native cuFFT (%s, batch 32)" % device
    from ...revision.fftcompat import cufft_c2r_on_cpu
    return cufft_c2r_on_cpu, "pdeobs.revision.fftcompat.cufft_c2r_on_cpu"


def predict_ar(model, u_init, geom, mask, device: str = "cpu", batch: int = 32) -> np.ndarray:
    """Campaign rollout semantics (rex/fc5.py:1230-1251): observations (B, 1, 1, H, W) zero-filled outside the mask, mask
    (B, 1, 1, H, W) (all ones for the full layout), geometry (B, G, H, W), horizon 3 -> (N, 3, H, W) float64."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    n = len(u_init)
    out = []
    with torch.no_grad():
        for s in range(0, n, batch):
            u = torch.as_tensor(np.asarray(u_init[s:s + batch], dtype=np.float32), device=device)
            b, h, w = u.shape
            x = u[:, None, None]
            if mask is None:
                mk = torch.ones((b, 1, 1, h, w), dtype=torch.float32, device=device)
            else:
                mk = torch.as_tensor(np.asarray(mask[s:s + batch], dtype=bool), device=device).to(torch.float32)[:, None, None]
                x = torch.where(mk > 0, x, torch.zeros_like(x))
            g = torch.as_tensor(np.asarray(geom[s:s + batch], dtype=np.float32), device=device)
            p = model(x, mask=mk, horizon=3, geometry=g)
            if p.ndim != 5 or p.shape[1] != 3 or p.shape[2] != 1:
                raise RuntimeError("unexpected prediction shape %s" % (tuple(p.shape),))
            out.append(p[:, :, 0].double().cpu().numpy())
    return np.concatenate(out)


def replay_compare(ids, values, ok, score_path, tol: float = REPLAY_TOL) -> dict:
    """Per-record joint errors of a replay against a stored campaign score block (rex/fc5.py:1302-1319)."""
    from .common import read_json
    score_path = Path(score_path)
    j = read_json(score_path)
    rec = {"score_file": score_path.name, "score_sha256": C.sha256_file(score_path), "tol_rel": float(tol)}
    if not j.get("valid"):
        return dict(rec, ok=False, reason="stored block invalid: %s" % j.get("reason"))
    ref = {str(r[0]): float(r[1]) for r in j.get("per_record") or []}
    mine = {str(i): (float(v) if bool(o) else math.nan) for i, v, o in zip(ids, values, ok)}
    if set(ref) != set(mine) or len(mine) != len(list(ids)):
        return dict(rec, ok=False, reason="record sets differ", n_stored=len(ref), n_replay=len(mine))
    nonfinite = sum(1 for v in mine.values() if not math.isfinite(v))
    if nonfinite:
        return dict(rec, ok=False, reason="non-finite replay predictions", n_nonfinite=nonfinite)
    keys = sorted(ref)
    rel = np.array([abs(mine[i] - ref[i]) / max(abs(ref[i]), C.EPS) for i in keys])
    return dict(rec, ok=bool(rel.max() <= tol), n=len(keys), max_rel_diff=float(rel.max()), mean_rel_diff=float(rel.mean()),
                mean_stored=float(np.mean([ref[i] for i in keys])), mean_replay=float(np.mean([mine[i] for i in keys])))


def compose2d(d, encoder: dict, x5c, pf5_fno, geom: np.ndarray, seed: int, *, x5c_score=None, pf5_r50_score=None, device: str = "cpu",
              with_cov: bool = False, tol: float = REPLAY_TOL) -> tuple[list, dict, dict]:
    """The 2-D composition arms of one seed on the 200 test identities after the two replay gates (rex/fc5.py:1322-1390):
    (per-record rows, block summaries, replay record). ``x5c`` / ``pf5_fno``: :func:`load_campaign_fno` models;
    ``x5c_score`` / ``pf5_r50_score``: the stored eval/h5/FULL.score.json and eval/old9/R50__rep0.score.json. A failed gate
    raises before any arm is computed."""
    fam = d["family"]
    test = d["test"]
    ids = [str(d["metas"][int(j)]["sample_id"]) for j in test]
    regimes = [str(d["metas"][int(j)]["regime"]) for j in test]
    u0 = d["traj"][test, 0].astype(np.float64)
    tgt = d["traj"][test, 1:4].astype(np.float64)
    shape = d["traj"].shape[2:]
    masks = {v: DA.view_masks(d, test, v) for v in VIEWS_2D}
    fft, fft_label = fft_guard(device)
    t0 = time.time()
    with fft():
        p_true = predict_ar(x5c, u0, geom, None, device)
        p_r50 = predict_ar(pf5_fno, u0, geom, masks["R50"], device)
    j_true, h_true, ok_true = C.score(p_true, tgt)
    j_r50, _, ok_r50 = C.score(p_r50, tgt)
    rep = {"fft": fft_label, "device": device, "seconds": round(time.time() - t0, 1)}
    if x5c_score is None or pf5_r50_score is None:
        raise RuntimeError("compose2d needs both stored score blocks (the replay gates come before any arm)")
    rep["x5c_true_u0_full"] = replay_compare(ids, j_true, ok_true, x5c_score, tol)
    rep["pf5_fno_R50"] = replay_compare(ids, j_r50, ok_r50, pf5_r50_score, tol)
    rep["ok"] = bool(rep["x5c_true_u0_full"]["ok"] and rep["pf5_fno_R50"]["ok"])
    if not rep["ok"]:
        raise RuntimeError("replay gate failed for %s seed %d: %s" % (fam, seed, {k: rep[k].get("max_rel_diff", rep[k].get("reason"))
                                                                                 for k in ("x5c_true_u0_full", "pf5_fno_R50")}))
    rows, summ = [], {}

    def add_scored(view, init, dyn, j, h, ok, u_rel):
        rows.extend(eval_rows(fam, view, init, dyn, seed, ids, regimes, j, h, ok, u_rel))
        summ["%s|%s|%s" % (view, init, dyn)] = block_summary(j, h, ok, u_rel)

    def add(view, init, dyn, pred, u_rel):
        j, h, ok = C.score(pred, tgt)
        add_scored(view, init, dyn, j, h, ok, u_rel)

    add_scored("any", "true_u0", "fullstate_fno", j_true, h_true, ok_true, np.zeros(len(ids)))
    for v in VIEWS_2D:
        m = masks[v]
        c0 = E.encode(encoder, u0, m, device)
        c1 = E.refine_all(encoder, c0, u0, m, np.asarray(encoder["tau2"]))
        uh = E.decode(encoder, c1, shape)
        u_rel = rel_err_u0(uh, u0)
        with fft():
            p_c = predict_ar(x5c, uh, geom, None, device)
            p_d = predict_ar(pf5_fno, uh, geom, None, device)
        add(v, "encoder_refine", "fullstate_fno", p_c, u_rel)
        add(v, "encoder_refine", "mxr3_fno_onesmask", p_d, u_rel)
        if with_cov:
            u_cov, m_c, info = DA.cov_init(d, d["train"], test, v, select=(d["dev_train"], d["dev_val"]))
            if not np.array_equal(np.asarray(m_c, dtype=bool), np.asarray(m, dtype=bool)):
                raise RuntimeError("covariance masks differ from the evaluation masks (%s)" % v)
            with fft():
                p_v = predict_ar(x5c, u_cov, geom, None, device)
            add(v, "covariance", "fullstate_fno", p_v, rel_err_u0(u_cov, u0))
            summ["cov_reg|%s" % v] = info.get("reg")
    return rows, summ, rep


SHORT = {"heat": "heat", "burgers": "burgers", "reaction_diffusion": "rd", "navier_stokes": "ns"}


def run_id(kind: str, family: str, method: str, seed: int) -> str:
    """Campaign run ids (rex/fc5.py:264-272): pf5 / x5 MXR3 runs and the X5C FULL control runs."""
    sh = SHORT[family]
    if kind == "pf5":
        return "PF5__%s__%s__old_%s__MXR3__hidden__clean__s%d__zero_mask_geometry" % (sh, method, sh, seed)
    if kind == "x5":
        return "X5__%s__%s__old_%s__MXR3__hidden__clean__s%d__zero_mask_geometry" % (sh, method, sh, seed)
    if kind == "x5c":
        return "X5C__%s__fno__old_%s__FULL__hidden__clean__s%d__zero_mask_geometry" % (sh, sh, seed)
    raise ValueError(kind)


def verify_run(run_dir, need=()) -> dict:
    """A finished campaign run (rex/fc5.py:1077-1122, reduced to the checks the replay needs): completion status
    'completed', checkpoints/last.pt equal to the completion digest, the named score blocks valid."""
    from .common import read_json
    run_dir = Path(run_dir)
    comp = read_json(run_dir / "completion.json")
    if comp.get("status") != "completed":
        raise RuntimeError("%s: completion status %s" % (run_dir.name, comp.get("status")))
    sha = C.sha256_file(run_dir / "checkpoints" / "last.pt")
    if sha != comp.get("checkpoint_sha256"):
        raise RuntimeError("%s: checkpoint sha256 differs from completion.json" % run_dir.name)
    rec = {"run": run_dir.name, "checkpoint_sha256": sha, "epochs": comp.get("epochs"), "scores": {}}
    for rel in need:
        j = read_json(run_dir / rel)
        if not j.get("valid"):
            raise RuntimeError("%s/%s is not a valid score block (%s)" % (run_dir.name, rel, j.get("reason")))
        rec["scores"][rel] = {"sha256": C.sha256_file(run_dir / rel), "n": j.get("n"), "mean": j.get("mean")}
    return rec


def step_compose2d(d, data_root, encoder_dir, x5c_runs, pf5_runs, out, seeds=C.FORMAL_SEEDS, device: str = "cpu", *, with_cov: bool = False,
                   tol: float = REPLAY_TOL, threads: int | None = None) -> dict:
    """compose2d of one 2-D family (rex/fc5.py:1322-1438): inputs verified first (encoder digests, completed runs), then the two
    replay gates, then the arms; writes s<seed>/{replay_check.json, per_record.csv.gz, summary.json} once under ``out``.
    ``x5c_runs`` / ``pf5_runs``: the directories holding the campaign runs (ids :func:`run_id`)."""
    C.set_threads(threads)
    fam = d["family"]
    geom, geom_rec = geometry_of_test_records(fam, data_root, d)
    done, failures = {}, {}
    for s in seeds:
        sd = Path(out) / ("s%d" % int(s))
        try:
            enc_path = Path(encoder_dir) / ("encoder_final_s%d.pt" % int(s))
            ver = {"encoder": E.verify_encoder_file(fam, enc_path),
                   "x5c": verify_run(Path(x5c_runs) / run_id("x5c", fam, "fno", int(s)), need=("eval/h5/FULL.score.json",)),
                   "pf5_fno": verify_run(Path(pf5_runs) / run_id("pf5", fam, "fno", int(s)), need=("eval/old9/R50__rep0.score.json",))}
            if ver["encoder"]["verified"] is False:
                raise RuntimeError("encoder %s differs from its recorded digest" % enc_path.name)
            x5c, x5c_info = load_campaign_fno(Path(x5c_runs) / run_id("x5c", fam, "fno", int(s)), device)
            pfm, pf_info = load_campaign_fno(Path(pf5_runs) / run_id("pf5", fam, "fno", int(s)), device)
            for name, info in (("x5c", x5c_info), ("pf5_fno", pf_info)):
                if int(info["architecture"]["geometry_channels"]) != int(geom.shape[1]):
                    raise RuntimeError("%s expects %d geometry channels, the data carry %d" % (name, info["architecture"]["geometry_channels"], geom.shape[1]))
            enc = E.load_encoder(enc_path, device)
            rows, summ, rep = compose2d(d, enc, x5c, pfm, geom, int(s), device=device, with_cov=with_cov, tol=tol,
                                        x5c_score=Path(x5c_runs) / run_id("x5c", fam, "fno", int(s)) / "eval" / "h5" / "FULL.score.json",
                                        pf5_r50_score=Path(pf5_runs) / run_id("pf5", fam, "fno", int(s)) / "eval" / "old9" / "R50__rep0.score.json")
            C.write_json_once(sd / "replay_check.json", rep)
            C.write_csv_gz_once(sd / "per_record.csv.gz", HEADER, rows)
            C.write_json_once(sd / "summary.json", {"family": fam, "seed": int(s), "blocks": summ, "inputs": ver, "models": {"x5c": x5c_info, "pf5_fno": pf_info},
                                                    "geometry": geom_rec, "files": {"per_record.csv.gz": C.sha256_file(sd / "per_record.csv.gz")},
                                                    "with_cov": bool(with_cov), "env": C.env_record(device), "utc": C.utc()})
            done[int(s)] = {"R50": summ.get("R50|encoder_refine|fullstate_fno", {}).get("mean")}
        except Exception as exc:  # noqa: BLE001 - recorded per seed; a failed gate writes no arm of that seed
            failures[int(s)] = repr(exc)[:600]
    return {"family": fam, "done": done, "failures": failures}


__all__ = ["BENCH_KEYS", "COMPOSE_MAP", "CTRL_LR", "EPOCHS_FINAL", "HEADER", "KS_CTRL_RECORD", "LABELS", "REPLAY_TOL", "SHORT", "VIEWS_2D",
           "block_summary", "build_fno2d_ar", "compose2d", "compose_ks", "eval_rows", "fft_guard", "geometry_layout",
           "geometry_of_test_records", "infer_fno_arch", "load_campaign_fno", "map_state_dict", "predict_ar", "qualify_ks_control",
           "rel_err_u0", "replay_compare", "run_id", "step_compose2d", "step_compose_ks", "step_ks_control", "train_ks_control", "verify_run"]
