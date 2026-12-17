"""Observation-to-state encoders of the PDE-FIND hybrid (F01) with the closed-form refinement.

2-D: the REV-PDEFIND encoder (a small circular CNN, inputs: normalised masked value, mask, four periodic coordinate
channels; output: POD coefficients in units of sqrt(lambda)), trained on the MXR3 mixture over R50 / H / CL (one component
per record and epoch, (j + epoch) mod 3; epoch 0 the record's own masks, later epochs re-drawn positions). 1-D (KS): a
native 1-D analogue (circular Conv1d; inputs: normalised masked value, mask, sin / cos of the coordinate) trained on the
KU64 / KL64 / KC64 mixture. Targets: POD coefficients of the complete training u0 (a disclosed complete-initial-state
training access, permission P-FCST+u0); optional rollout loss through the family's discovered dynamics with each record's
own fitted coefficients. Refinement: argmin ||S U c - (z - S mu)||^2 / sigma2 + sum (c - c0)^2 / tau2 (observed values only),
sigma2 = the POD residual variance per cell, tau2 = the residual variance of the development encoder on the development
records (frozen into the final encoders).

Sources (read only; same arithmetic, seeds and order of random-number use):
  reb/pdefind.py   blob fc271bf7  ENC_RECIPES :40, BATCH :42, pod_of :379-384, refine :387-391, Encoder :394-411,
                                  encoder_inputs :414-423, _mix_one :432-435, mix_masks :438-451
  pf5/encoders.py  blob 0bb2be43  RECIPES_1D :26, Encoder1D :30-46, inputs_1d :49-55, make_net :58-59, net_inputs :62-63,
                                  epoch_masks :66-69, train_encoder :72-166, encode :169-176, refine_all :179-187, decode :190-191,
                                  load_encoder :194-201, save_net :222-227, step_encoder :230-342 (score_dev :248-266, choose :268-272)

Phases of :func:`step_encoder`: dev (train + score E1-E4, seed 1101, development records), devtrain / devscore (the same,
split in two), final (the chosen recipe on all training records, seeds 1101-1103). The KS E3 / E4 recipes are recorded
infeasible by the pf5 contract amendment of 2026-11-09T09:45Z (:data:`KS_INFEASIBLE`); the KS choice is between E1 and E2.

Bench changes (no arithmetic change): the deadline is a parameter (the campaign read PF5_DEADLINE and exited with 75; here
:class:`TrainingDeadline` is raised after the checkpoint); outputs are written once; the resumable ``*.ckpt.pt`` checkpoint
is a status artefact and is replaced while training runs, as in the campaign.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from . import common as C
from . import data as DA
from . import ks1d as KS
from . import pdefind as PF
from . import solvers1d as L1
from . import solvers2d as L2

RECIPES_2D = {"E1": {"rank": 128, "rollout": 0.0}, "E2": {"rank": 256, "rollout": 0.0}, "E3": {"rank": 128, "rollout": 1.0},
              "E4": {"rank": 256, "rollout": 1.0}}
RECIPES_1D = {"E1": {"rank": 32, "rollout": 0.0}, "E2": {"rank": 64, "rollout": 0.0}, "E3": {"rank": 32, "rollout": 1.0}, "E4": {"rank": 64, "rollout": 1.0}}
BATCH = 32
EPOCHS = 300
KS_INFEASIBLE = {r: ("pf5 contract amendment 2026-11-09T09:45Z: the solver's stability step count for the discovered KS support is "
                     "4,000 ETDRK4 steps per frame on the true training states; backpropagating 3 x 4,000 steps per batch was OOM-killed "
                     "(f07 rc 137, f09 rc -9 x 2, f12 rc -9 x 4) and is estimated > 80 h with recomputation; recorded infeasible")
                 for r in ("E3", "E4")}
RULE_ENCODER = "mean development forecast error over the primary views with the frozen parameter policy; no test record read"
# Final RD / NS encoders of pf5-20261109 (stored on the second account; sha256 and bytes printed 2026-11-09T14:44:20Z after
# both evaluations; rex/fc5.py:102-111). Heat / Burgers: the reused REV-PDEFIND encoders (digests in each family's
# reuse_receipt.json; sizes rex/fc5.py:116). KS: no recorded digest (verify against the run's own files).
PF5_ENCODER_DIGESTS = {
    "reaction_diffusion": {
        "encoder_final_s1101.pt": ("442fb187d4b1ad7ec2ce54fb211a2a9645c966ffdfce8adb3d14f39738e8c1d0", 50962149),
        "encoder_final_s1102.pt": ("b1b014eef183b351668d4ead252ee75eabb7b80c4f41b36e1e5848b371f98e3f", 50962149),
        "encoder_final_s1103.pt": ("df38189dfa34f33e6bcae1c6a99a64787e35a817e52a91fb305e79dcee92fb81", 50962149)},
    "navier_stokes": {
        "encoder_final_s1101.pt": ("24b4d94e6f891ec66b71d93f69fca84ef48d5b359401032a62eb4c5a53e1d355", 26109285),
        "encoder_final_s1102.pt": ("2891e6b2bfa2b6df84c06b7bbc801061eac2b80e6ef36f3a046c3f4bd554a2cf", 26109285),
        "encoder_final_s1103.pt": ("ea152bea881917753fd08ec9145dfb20025028d47ba09855df31c3d300d3ab0b", 26109285)},
}
PF5_ENCODER_BYTES = {"heat": 50867429, "burgers": 50894437}


def verify_encoder_file(family: str, path) -> dict:
    """sha256 / size of a stored final encoder against the recorded digests (RD / NS) or the family's reuse_receipt.json
    (Heat / Burgers, in the same directory); T0. Returns the record; ``verified`` is None when no expectation exists."""
    path = Path(path)
    sha, size = C.sha256_file(path), path.stat().st_size
    rec = {"file": path.name, "sha256": sha, "bytes": size, "verified": None}
    exp = PF5_ENCODER_DIGESTS.get(family, {}).get(path.name)
    if exp is None:
        rr = path.parent / "reuse_receipt.json"
        if rr.exists():
            f = (C.read_json(rr).get("files") or {}).get(path.name) or {}
            if f.get("sha256"):
                exp = (f["sha256"], PF5_ENCODER_BYTES.get(family))
    if exp is not None:
        rec.update(expected_sha256=exp[0], expected_bytes=exp[1], verified=bool(sha == exp[0] and (exp[1] is None or size == exp[1])))
    return rec


class TrainingDeadline(RuntimeError):
    """An encoder training reached its deadline; the checkpoint was written and the training resumes from it."""


def Encoder2D(rank: int, width: int = 32):
    """Small observation-to-coefficient CNN (about 0.3 M parameters): reb.pdefind.Encoder."""
    import torch.nn as nn
    import torch.nn.functional as F

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            layers, c = [], 6
            for w in (width, width, 2 * width, 2 * width, 4 * width):
                layers += [nn.Conv2d(c, w, 3, stride=2, padding=1, padding_mode="circular"), nn.GELU()]
                c = w
            self.cnn = nn.Sequential(*layers)
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(c * 4, 256), nn.GELU(), nn.Linear(256, rank))

        def forward(self, x):
            return self.head(F.adaptive_avg_pool2d(self.cnn(x), 2))
    return Net()


def Encoder1D(rank: int, width: int = 32):
    import torch.nn as nn
    import torch.nn.functional as F

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            layers, c = [], 4
            for w in (width, width, 2 * width, 2 * width, 4 * width):
                layers += [nn.Conv1d(c, w, 5, stride=2, padding=2, padding_mode="circular"), nn.GELU()]
                c = w
            self.cnn = nn.Sequential(*layers)
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(c * 2, 256), nn.GELU(), nn.Linear(256, rank))

        def forward(self, x):
            return self.head(F.adaptive_avg_pool1d(self.cnn(x), 2))
    return Net()


def encoder_inputs_2d(u0: np.ndarray, masks: np.ndarray, scale: tuple, device: str):
    """Hidden values are zeroed before the tensor exists (reb/pdefind.py:414-423)."""
    import torch
    m = masks.astype(np.float32)
    v = ((u0 - scale[0]) / scale[1]) * m
    h, w = u0.shape[-2:]
    yy, xx = np.meshgrid(np.arange(h) / h, np.arange(w) / w, indexing="ij")
    grid = np.stack([np.sin(2 * np.pi * xx), np.cos(2 * np.pi * xx), np.sin(2 * np.pi * yy), np.cos(2 * np.pi * yy)]).astype(np.float32)
    g = np.broadcast_to(grid[None], (len(u0), 4, h, w))
    return torch.as_tensor(np.concatenate([v[:, None].astype(np.float32), m[:, None], g], axis=1), device=device)


def inputs_1d(u0: np.ndarray, masks: np.ndarray, scale: tuple, device: str):
    import torch
    m = masks.astype(np.float32)
    v = ((u0 - scale[0]) / scale[1]) * m
    x = np.arange(u0.shape[-1]) / u0.shape[-1]
    g = np.broadcast_to(np.stack([np.sin(2 * np.pi * x), np.cos(2 * np.pi * x)]).astype(np.float32)[None], (len(u0), 2, u0.shape[-1]))
    return torch.as_tensor(np.concatenate([v[:, None].astype(np.float32), m[:, None], g], axis=1), device=device)


def make_net(dim: int, rank: int):
    return Encoder1D(rank) if dim == 1 else Encoder2D(rank)


def net_inputs(dim, u0, masks, scale, device):
    return inputs_1d(u0, masks, scale, device) if dim == 1 else encoder_inputs_2d(u0, masks, scale, device)


def pod_of(X: np.ndarray, rank: int):
    """(mean, modes (d, r), eigenvalues lambda (r,), total variance) of the rows of X (pdeobs.revision.covariance.pod_basis)."""
    from ...revision.covariance import pod_basis
    mu, U, s = pod_basis(X.reshape(len(X), -1), rank)
    lam = (s[:U.shape[1]] ** 2) / max(len(X) - 1, 1)
    total = (s ** 2).sum() / max(len(X) - 1, 1)
    return mu, U, lam, float(total)


def refine(c0: np.ndarray, Us: np.ndarray, zc: np.ndarray, sigma2: float, tau2: np.ndarray) -> np.ndarray:
    """Closed-form observation-only update: argmin ||Us c - zc||^2 / sigma2 + sum (c - c0)^2 / tau2, zc = z - S mu. No hidden or
    future value enters."""
    A = Us.T @ Us / sigma2 + np.diag(1.0 / tau2)
    b = Us.T @ zc / sigma2 + c0 / tau2
    return np.linalg.solve(A, b)


def _mix_one(job):
    from ...masks import generate_mask
    proto, shape, seed, opts = job
    return generate_mask(proto, shape, seed=seed, **opts)


def mix_masks(pde: str, metas, rows, epoch: int, cfg: dict, positions: dict, shape, processes: int = 1) -> np.ndarray:
    """MXR3 convention: one component per record and epoch, (j + epoch) mod 3; epoch 0 the record's own view masks, later
    epochs re-drawn positions from an independent epoch seed; same factories and parameters (reb/pdefind.py:438-451)."""
    from ...registry import MASK_REGISTRY
    from ...revision.contracts import mixture_component, mxr3_seed
    from ...schema import derive_seed
    jobs = []
    for i in rows:
        sid = metas[int(i)]["sample_id"]
        comp = mixture_component("MXR3", positions[sid], epoch)
        opts = dict(cfg[comp])
        proto = MASK_REGISTRY.resolve_name(str(opts.pop("protocol")))
        seed = derive_seed(C.CAMPAIGN_SEED, "mask", sid, proto) if epoch == 0 else mxr3_seed(pde, sid, comp, epoch)
        jobs.append((proto, tuple(shape), seed, opts))
    return np.asarray(PF.pool_map(_mix_one, jobs, processes), dtype=bool)


def epoch_masks(d, rows, epoch, positions, processes: int = 1) -> np.ndarray:
    if d["dim"] == 1:
        return KS.mixture_masks([d["metas"][int(i)]["sample_id"] for i in rows], epoch)
    return mix_masks(d["family"], d["metas"], rows, epoch, d["cfg"], positions, d["traj"].shape[-2:], processes)


def train_encoder(d, rows, support, coefs_rows, er: dict, seed: int, device: str, epochs: int, log=print, ckpt=None,
                  deadline: float | None = None, processes: int = 1) -> dict:
    """One encoder on the balanced mixture (pf5/encoders.py:72-166). ``coefs_rows``: the training records' own discovery
    coefficients (rollout loss only). The rollout-loss step count is fixed once from the TRUE training states and the
    records' own coefficients; 2-D supports with a product term keep REV-PDEFIND's 8 substeps."""
    import torch
    DA.check_disjoint(d, rows, "encoder training")
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 31))
    X0 = d["traj"][rows, 0].astype(np.float64)
    shape = X0.shape[1:]
    mu, U, lam, total = pod_of(X0, er["rank"])
    scale = (float(X0.mean()), float(X0.std()))
    Ut = torch.as_tensor(U, device=device, dtype=torch.float64)
    mut = torch.as_tensor(mu, device=device, dtype=torch.float64)
    swt = torch.as_tensor(np.sqrt(lam), device=device, dtype=torch.float64)
    target = torch.as_tensor(((X0.reshape(len(X0), -1) - mu) @ U) / np.sqrt(lam), device=device, dtype=torch.float32)
    frames = torch.as_tensor(d["traj"][rows, 1:4].astype(np.float64), device=device)
    coefs_t = torch.as_tensor(coefs_rows, device=device, dtype=torch.float64)
    positions = None
    if d["dim"] == 2:
        from ...revision.contracts import mixture_positions
        positions = mixture_positions([(d["metas"][int(i)]["sample_id"], d["metas"][int(i)]["regime"]) for i in rows], d["family"], 3)
    model = make_net(d["dim"], er["rank"]).to(device)
    params = sum(p.numel() for p in model.parameters())
    steps = math.ceil(len(rows) / BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * steps, pct_start=0.05)
    solver = L1.Solver(KS.N, KS.LENGTH, device) if d["dim"] == 1 else L2.Solver(shape[0], shape[1], d["family"], device)
    lam_w = torch.as_tensor(lam / lam.sum(), device=device, dtype=torch.float32)
    hist, start, spent, t0 = [], 0, 0.0, time.time()
    ckpt = None if ckpt is None else Path(ckpt)
    if ckpt is not None and ckpt.exists():
        p = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(p["model"])
        opt.load_state_dict(p["opt"])
        sched.load_state_dict(p["sched"])
        start, hist, spent = p["epoch"], p["hist"], p["seconds"]
        torch.manual_seed(seed + 1 + start)
    last_save = time.time()
    sub2d = 8 if any("*" in t for t in support) else None
    steps1d = None
    if er["rollout"] > 0:
        with torch.no_grad():
            xt = torch.as_tensor(X0, device=device, dtype=torch.float64)
            if d["dim"] == 1:
                steps1d = solver.substeps(xt, solver.split(support, coefs_t)[1], coefs_t, d["dt"], 0.025)
            elif sub2d is None:
                nl = solver.split(support, coefs_t)[1]
                sub2d = solver.choose_substeps(xt, nl, coefs_t, d["dt"]) if nl else None
            del xt
        log("rollout loss: fixed step count %s" % (steps1d if d["dim"] == 1 else sub2d))

    def save_ckpt(epoch_next):
        tmp = ckpt.with_name(ckpt.name + ".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch_next, "hist": hist,
                    "seconds": spent + time.time() - t0, "recipe": er, "seed": seed}, tmp)
        tmp.replace(ckpt)

    for epoch in range(start, epochs):
        if deadline and ckpt is not None and time.time() > float(deadline):
            save_ckpt(epoch)
            log("deadline: checkpoint at epoch %d" % epoch)
            raise TrainingDeadline("checkpoint written at epoch %d: %s" % (epoch, ckpt))
        masks = epoch_masks(d, rows, epoch, positions, processes)
        x = net_inputs(d["dim"], X0.astype(np.float32), masks, scale, device)
        order = torch.randperm(len(rows), device=device)
        tot, n_tot = 0.0, 0
        model.train()
        for s in range(0, len(rows), BATCH):
            idx = order[s:s + BATCH]
            pred = model(x[idx])
            loss = ((pred - target[idx]) ** 2 * lam_w).sum(1).mean()
            if er["rollout"] > 0:
                u_hat = (mut + (Ut @ (pred.double() * swt).T).T).reshape((-1,) + shape)
                if d["dim"] == 1:
                    fut = solver.rollout(u_hat, support, coefs_t[idx], d["dt"], 3, steps=steps1d)
                else:
                    fut = solver.rollout(u_hat, support, coefs_t[idx], d["dt"], 3, substeps=sub2d)
                ref = frames[idx]
                num = ((fut - ref) ** 2).flatten(1).sum(1).sqrt()
                den = (ref ** 2).flatten(1).sum(1).sqrt().clamp_min(C.EPS)
                loss = loss + er["rollout"] * (num / den).mean().float()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(idx)
            n_tot += len(idx)
        hist.append(tot / n_tot)
        if epoch % 25 == 0 or epoch == epochs - 1:
            log("epoch %d loss %.5g t %.0f" % (epoch, hist[-1], spent + time.time() - t0))
        if ckpt is not None and time.time() - last_save > 300:
            save_ckpt(epoch + 1)
            last_save = time.time()
    return {"model": model, "mu": mu, "U": U, "lam": lam, "total": total, "scale": scale, "params": params, "history": hist,
            "seconds": round(spent + time.time() - t0, 1), "rank": er["rank"], "dim": d["dim"]}


def encode(net: dict, u0, masks, device, batch: int = 128) -> np.ndarray:
    """POD coefficients (N, r) float64 (network output x sqrt(lambda)); the network sees float32 masked values only."""
    import torch
    model = net["model"].eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(u0), batch):
            out.append(model(net_inputs(net["dim"], u0[s:s + batch].astype(np.float32), masks[s:s + batch], net["scale"], device)).cpu().numpy())
    return np.concatenate(out).astype(np.float64) * np.sqrt(net["lam"])


def sigma2_of(net: dict) -> float:
    d = net["U"].shape[0]
    return max((net["total"] - float(net["lam"].sum())) / d, 1e-12 * net["total"] / d)


def refine_all(net: dict, c0: np.ndarray, u0: np.ndarray, masks: np.ndarray, tau2: np.ndarray) -> np.ndarray:
    """The closed-form refinement of every record (pf5/encoders.py:179-187); only the observed values of u0 are read."""
    sigma2 = sigma2_of(net)
    out = np.zeros_like(c0)
    for n in range(len(c0)):
        idx = np.flatnonzero(masks[n].ravel())
        zc = u0[n].ravel()[idx].astype(np.float64) - net["mu"][idx]
        out[n] = refine(c0[n], net["U"][idx], zc, sigma2, tau2)
    return out


def decode(net: dict, c: np.ndarray, shape) -> np.ndarray:
    return (net["mu"] + c @ net["U"].T).reshape((len(c),) + tuple(shape))


def estimate_u0(net: dict, u0_observed: np.ndarray, masks: np.ndarray, shape, device: str = "cpu", tau2=None) -> np.ndarray:
    """Encoder + closed-form refinement + decoding of a record block (the hybrid's initial state): encode, refine_all with
    ``tau2`` (default: the value frozen into the final encoder), decode. Hidden entries of ``u0_observed`` enter only
    multiplied by the zero mask (network input) and are never indexed by the refinement, so any finite placeholder (the
    zero fill of the bench inputs) gives the campaign's values; NaN placeholders are not allowed (NaN x 0 = NaN)."""
    t2 = np.asarray(net["tau2"] if tau2 is None else tau2)
    c0 = encode(net, u0_observed, masks, device)
    c1 = refine_all(net, c0, u0_observed, masks, t2)
    return decode(net, c1, shape)


def load_encoder(path, device: str = "cpu") -> dict:
    """A stored encoder (pf5 encoder_final_s<seed>.pt or encoder_dev_<E>.pt; the reused REV-PDEFIND Heat / Burgers encoders
    carry no 'dim' and are 2-D) with its POD basis, scale, tau2 and the network (pf5/encoders.py:194-201)."""
    import torch
    p = torch.load(Path(path), map_location="cpu", weights_only=False)
    dim = int(p.get("dim", 2))
    model = make_net(dim, int(p["rank"])).to(device)
    model.load_state_dict(p["state"])
    p["model"], p["dim"] = model, dim
    p["file_sha256"] = C.sha256_file(path)
    return p


def save_net(path, net: dict, **extra) -> Path:
    """pf5/encoders.py:222-227 with the write-once rule."""
    import torch
    path = Path(path)
    if path.exists():
        raise FileExistsError("%s exists; bench results are never overwritten" % path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"state": net["model"].state_dict(), "mu": net["mu"], "U": net["U"], "lam": net["lam"], "total": net["total"], "scale": net["scale"],
                "rank": net["rank"], "dim": net["dim"], "params": net["params"], "seconds": net["seconds"], "history": net["history"], **extra}, tmp)
    tmp.replace(path)
    return path


def dev_tau2(net: dict, val0: np.ndarray, masks_by_view: dict, device: str) -> np.ndarray:
    """tau2 = max(mean over views and development records of (encoded - true POD coefficient)^2, 1e-12 lambda)."""
    c_true = (val0.reshape(len(val0), -1) - net["mu"]) @ net["U"]
    return np.maximum(np.concatenate([(encode(net, val0, m, device) - c_true) ** 2 for m in masks_by_view.values()]).mean(0), 1e-12 * net["lam"])


def score_dev(d, net, er, policy, solver, coefs, support, views, device) -> dict:
    """Development score of one recipe: tau2, then per view the refined u0 error and the forecast error of the frozen policy
    (pf5/encoders.py:248-266)."""
    shape = d["traj"].shape[2:]
    val0 = d["traj"][d["dev_val"], 0].astype(np.float64)
    tgt = d["traj"][d["dev_val"], 1:4].astype(np.float64)
    res = {"recipe": er, "params": net["params"], "seconds": net["seconds"], "final_loss": net["history"][-1]}
    mbv = {v: DA.view_masks(d, d["dev_val"], v) for v in views}
    tau2 = dev_tau2(net, val0, mbv, device)
    res["tau2"] = tau2.tolist()
    scores = {}
    for v, m in mbv.items():
        c1 = refine_all(net, encode(net, val0, m, device), val0, m, tau2)
        u1 = decode(net, c1, shape)
        u_rel = np.linalg.norm((u1 - val0).reshape(len(val0), -1), axis=1) / np.linalg.norm(val0.reshape(len(val0), -1), axis=1)
        pred = PF.policy_forecast(d, solver, u1, support, coefs["centres"], coefs["weights"], policy, m, val0)
        joint, hor, ok = PF.score(pred, tgt)
        scores[v] = {"u0_rel": float(u_rel.mean()), "forecast": float(np.nanmean(joint)) if ok.any() else None, "failed": int((~ok).sum())}
    res["scores"] = scores
    res["score"] = float(np.mean([s["forecast"] if s["forecast"] is not None else np.inf for s in scores.values()]))
    return res


def choose_recipe(rep: dict) -> str:
    """Lowest development score; ties go to the first name in sorted order (pf5/encoders.py:268-272)."""
    return min(sorted(rep), key=lambda k: rep[k]["score"])


def step_encoder(d, disc_dir, out, phase: str, device: str = "cpu", epochs: int = EPOCHS, *, policy_path=None, infeasible: dict | None = None,
                 seeds=C.FORMAL_SEEDS, deadline: float | None = None, only=None, threads: int | None = None, log=print) -> dict:
    """Encoder phases (pf5/encoders.py:230-342). ``policy_path`` defaults to <out>/policy.json; ``infeasible`` maps recipe ->
    reason (default for KS: :data:`KS_INFEASIBLE`) and excludes those recipes from the choice; ``only`` restricts devtrain."""
    import torch
    C.set_threads(threads)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    disc = C.read_json(Path(disc_dir) / "discovery.json")
    support = disc["final"]["support"]
    coefs = np.load(Path(disc_dir) / "train_coefs.npz")
    pos = {int(r): n for n, r in enumerate(coefs["rows"])}
    recipes = RECIPES_1D if d["dim"] == 1 else RECIPES_2D
    views = KS.PRIMARY if d["dim"] == 1 else DA.VIEWS
    if infeasible is None:
        infeasible = dict(KS_INFEASIBLE) if d["dim"] == 1 else {}
    ppath = Path(policy_path) if policy_path is not None else out / "policy.json"

    def crow(rows):
        return np.stack([coefs["coefs"][pos[int(i)]] for i in rows])

    def choose(rep):
        chosen = choose_recipe(rep)
        C.write_json_once(out / "encoder_choice.json", {"chosen": chosen, "score": rep[chosen]["score"], "utc": C.utc(),
                                                         "policy": C.read_json(ppath).get("chosen"), "rule": RULE_ENCODER,
                                                         "excluded_recipes": {k: v for k, v in infeasible.items() if k in recipes}})
        return chosen

    if phase == "dev":
        policy = C.read_json(ppath)
        solver = PF.solver_of(d, device)
        rep = {}
        for name, er in recipes.items():
            if name in infeasible:
                continue
            net = train_encoder(d, d["dev_train"], support, crow(d["dev_train"]), er, 1101, device, epochs, log,
                                ckpt=out / ("encoder_dev_%s.ckpt.pt" % name), deadline=deadline)
            rep[name] = score_dev(d, net, er, policy, solver, coefs, support, views, device)
        C.write_json_once(out / "encoder_dev.json", rep)
        chosen = choose(rep)
        return {"family": d["family"], "chosen": chosen, "scores": {k: v["score"] for k, v in rep.items()}}
    if phase == "devtrain":
        done = {}
        for name, er in recipes.items():
            p = out / ("encoder_dev_%s.pt" % name)
            if (only and name not in only) or p.exists() or name in infeasible:
                continue
            net = train_encoder(d, d["dev_train"], support, crow(d["dev_train"]), er, 1101, device, epochs, log,
                                ckpt=out / ("encoder_dev_%s.ckpt.pt" % name), deadline=deadline)
            save_net(p, net, recipe=er, seed=1101, rows="dev_train", epochs=epochs)
            done[name] = net["seconds"]
        return {"family": d["family"], "trained": done}
    if phase == "devscore":
        policy = C.read_json(ppath)
        solver = PF.solver_of(d, device)
        rep = {}
        for name, er in recipes.items():
            p = out / ("encoder_dev_%s.pt" % name)
            if name in infeasible:
                continue
            if not p.exists():
                raise RuntimeError("development recipe %s has no saved net (%s)" % (name, p))
            rep[name] = score_dev(d, load_encoder(p, device), er, policy, solver, coefs, support, views, device)
        C.write_json_once(out / "encoder_dev.json", rep)
        chosen = choose(rep)
        return {"family": d["family"], "chosen": chosen, "policy": policy.get("chosen"), "scores": {k: v["score"] for k, v in rep.items()},
                "excluded": {k: v for k, v in infeasible.items() if k in recipes}}
    if phase != "final":
        raise ValueError("phase must be dev, devtrain, devscore or final")
    choice = C.read_json(out / "encoder_choice.json")
    er = recipes[choice["chosen"]]
    dev_rep = C.read_json(out / "encoder_dev.json")[choice["chosen"]]
    done = {}
    for seed in seeds:
        ck = out / ("encoder_final_s%d.pt" % int(seed))
        if ck.exists():
            continue
        net = train_encoder(d, d["train"], support, crow(d["train"]), er, int(seed), device, epochs, log,
                            ckpt=out / ("encoder_final_s%d.ckpt.pt" % int(seed)), deadline=deadline)
        tmp = ck.with_name(ck.name + ".tmp")
        torch.save({"state": net["model"].state_dict(), "mu": net["mu"], "U": net["U"], "lam": net["lam"], "total": net["total"], "scale": net["scale"],
                    "rank": net["rank"], "dim": d["dim"], "params": net["params"], "seconds": net["seconds"], "history": net["history"],
                    "tau2": np.asarray(dev_rep["tau2"]), "recipe": er, "seed": int(seed)}, tmp)
        tmp.replace(ck)
        done[int(seed)] = net["seconds"]
    return {"family": d["family"], "trained": done}


__all__ = ["BATCH", "EPOCHS", "Encoder1D", "Encoder2D", "KS_INFEASIBLE", "PF5_ENCODER_BYTES", "PF5_ENCODER_DIGESTS", "RECIPES_1D", "RECIPES_2D",
           "RULE_ENCODER", "TrainingDeadline", "choose_recipe", "decode", "dev_tau2", "encode", "encoder_inputs_2d", "epoch_masks", "estimate_u0",
           "inputs_1d", "load_encoder", "make_net", "mix_masks", "net_inputs", "pod_of", "refine", "refine_all", "save_net", "score_dev", "sigma2_of",
           "step_encoder", "train_encoder", "verify_encoder_file"]
