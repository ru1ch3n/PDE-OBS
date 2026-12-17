"""Native 1-D neural forecasters of the KS extension (components F02 / F03 / F04, 1-D): FNO1d, DeepONet1d (pf5 cohort,
qualified) and CompactCNO1d (FORECAST-5 cohort x5, a labelled native-1D adaptation that FAILED its pre-declared fit gate:
UNQUALIFIED), with the qualification gate, the H0 learning-rate rule and the formal step that refuses an unqualified model.

Sources (read only; same arithmetic, seeds and order of random-number use):
  pf5/neural1d.py  blob 8a867501  EPOCHS_DEV / EPOCHS_FINAL / BATCH :20, LRS :21, build :24-72, inputs :75-81, train :84-120,
                                  predict :123-130, score :133-135, qualify :138-160, step :163-214
  rex/fc5.py       blob 7858dbb3  QUAL_SEED / QUAL_EPOCHS / QUAL_ROWS / KS_LRS / CTRL_LR :61-65, CNO1D_ARCH :118-129,
                                  frozen_ks_cno rule :316-333, lowpass1d :494-501, upsample1d :504-513, _cno1d_classes :519-577,
                                  build_cno1d :580-581, mixture_mask_fn :587-591, full_mask_fn :594-598, train_1d :601-639,
                                  save_model_1d :642-652, model_1d_from_file :655-661, qualify_1d :664-687, qualified :690-691,
                                  score_views_1d :694-702, step_ks_cno_dev :737-779, step_ks_cno_final :782-830

Protocol (pf5 neural1d, used unchanged for all three networks): inputs (masked normalised value, mask, sin x, cos x);
outputs the three target frames (training-normalised); AdamW weight decay 1e-4; OneCycle pct_start 0.05; batch 32; MSE on
training-normalised targets; gradient clip 5; the balanced KU64 / KL64 / KC64 mixture re-drawn every epoch; the 1,800
training parents. Development: lr in {1e-3, 3e-4}, 100 epochs, seed 9101, scored on the 300 validation parents under KU64 /
KL64 / KC64 (H0 rule: lower mean, a non-finite view counts as infinity, an exact tie keeps 1e-3). Qualification before any
formal score (the gate): small-data fit (32 training parents, fixed epoch-0 mixture masks, 300 epochs, seed 7: mean
relative L2 < 0.1), observation use (relative change of the prediction with zeroed observed values > 0.05), checkpoint
reload (max abs difference after a save / load round trip < 1e-5). Formal: the chosen lr, 500 epochs, seeds 1101-1103;
the 300 test parents under every KS layout (draw 0).

The CNO1d gate (decision E-0010 of the expansion campaign, frozen rule frozen_ks_cno.json): the small-data fit was 0.1168 >
0.1 (observation use 1.119 pass, reload 0.0 pass; development lr 1e-3 KU64 0.1255 / KL64 0.0796 / KC64 0.2949, mean
0.1667, chosen; lr 3e-4 mean 0.2184). The three formal KS CNO slots were refused and are reported UNQUALIFIED. This module
reproduces the gate (:func:`qualify_1d`), records it (:data:`CNO1D_GATE_E0010`) and refuses a formal CNO1d run on a failed
gate (:class:`GateFailed`) instead of hiding it; no recipe change after the fact (a wider / longer recipe is a new declared
rule that needs the PI).
"""
from __future__ import annotations

import io
import math
import time
from pathlib import Path

import numpy as np

from . import common as C
from . import ks1d as KS

EPOCHS_DEV, EPOCHS_FINAL, BATCH = 100, 500, 32
LRS = (1e-3, 3e-4)
QUAL_SEED, QUAL_EPOCHS, QUAL_ROWS = 7, 300, 32
CTRL_LR = 1e-3
GATE = {"fit": 0.1, "observation_use": 0.05, "reload": 1e-5}
METHODS = {"fno1d": "fno", "deeponet1d": "deeponet", "cno1d": "cno"}          # bench name -> campaign method token
METHOD_KEYS = {"fno1d": "method:fno1d_ks", "deeponet1d": "method:deeponet1d_ks", "cno1d": "method:cno1d_ks"}
PARAMS = {"fno1d": 287811, "deeponet1d": 692227, "cno1d": 35043}             # from the architectures (FNO1d / CNO1d: campaign records)
CNO1D_ARCH = {
    "name": "CompactCNO1d", "width": 32, "in_channels": 4, "out_channels": 3, "periodic": True,
    "blocks": "fixed binomial [1, 2, 1] / 4 low-pass + (conv3 + GroupNorm + GELU) x 2 at full resolution (width); avg-pool 2 + block "
              "(2 x width); periodic linear upsample x 2; concat skip; block (width); 1x1 head",
    "label": "PDE-OBS native-1D adaptation of the compact CNO-like reference pdeobs.methods.neural.CompactCNO2d; not an exact CNO "
             "reproduction",
    "adaptations": ["1D convolutions",
                    "circular padding and periodic upsampling (periodic KS domain; the 2D reference pads with zeros / replicate)",
                    "periodic coordinates sin x, cos x as inputs (the pf5 neural1d inputs) instead of the 2D reference's linspace grid",
                    "direct three-frame output like the KS FNO1d / DeepONet1d comparators (the 2D reference is a one-step map "
                    "rolled out autoregressively)"],
}
CNO1D_GATE_E0010 = {
    "decision": "E-0010", "rule_file": "frozen_ks_cno.json (x5-20261110)", "method": "method:cno1d_ks", "params": 35043,
    "qualification": {"small_data_fit_rel_l2": 0.1168, "pass_fit": False, "threshold_fit": 0.1, "observation_use_rel_change": 1.119,
                      "pass_observation_use": True, "checkpoint_reload_max_abs_diff": 0.0, "pass_reload": True, "rows": 32, "epochs": 300,
                      "seed": 7, "lr": 1e-3},
    "development": {"1e-3": {"KU64": 0.1255, "KL64": 0.0796, "KC64": 0.2949, "mean": 0.1667}, "3e-4": {"mean": 0.2184}, "chosen": 1e-3},
    "outcome": "ks-cno-final refused for seeds 1101-1103 as designed; the three KS CNO-family slots are UNQUALIFIED",
    "source": "expansion STATE.md E-0010 (values rounded to 4 decimals there; the stored choice.json holds the full values)",
}


class GateFailed(RuntimeError):
    """A formal run was requested for a model whose pre-declared qualification failed; the record is attached."""

    def __init__(self, message: str, record: dict):
        super().__init__(message)
        self.record = record


# ---------------------------------------------------------------------------------------------------------- networks
def build(method: str):
    """FNO1d (width 64, modes 16, 4 layers) or DeepONet1d (pf5/neural1d.py:24-72); ``cno`` -> :func:`build_cno1d`."""
    import torch
    import torch.nn as nn
    if method in ("cno", "cno1d"):
        return build_cno1d()

    class SpectralConv1d(nn.Module):
        def __init__(self, c, modes):
            super().__init__()
            self.modes = modes
            self.w = nn.Parameter(torch.randn(c, c, modes, dtype=torch.cfloat) / (c * c))

        def forward(self, x):
            xh = torch.fft.rfft(x)
            out = torch.zeros(x.shape[0], x.shape[1], xh.shape[-1], dtype=torch.cfloat, device=x.device)
            out[..., :self.modes] = torch.einsum("bim,iom->bom", xh[..., :self.modes], self.w)
            return torch.fft.irfft(out, n=x.shape[-1])

    class FNO1d(nn.Module):
        def __init__(self, width=64, modes=16, layers=4):
            super().__init__()
            self.lift = nn.Conv1d(4, width, 1)
            self.spec = nn.ModuleList([SpectralConv1d(width, modes) for _ in range(layers)])
            self.pw = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(layers)])
            self.proj = nn.Sequential(nn.Conv1d(width, 128, 1), nn.GELU(), nn.Conv1d(128, 3, 1))

        def forward(self, x):
            h = self.lift(x)
            for i, (s, p) in enumerate(zip(self.spec, self.pw)):
                h = s(h) + p(h)
                if i < len(self.spec) - 1:
                    h = torch.nn.functional.gelu(h)
            return self.proj(h)

    class DeepONet1d(nn.Module):
        def __init__(self, n=KS.N, p=128):
            super().__init__()
            self.p = p
            self.branch = nn.Sequential(nn.Linear(2 * n, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 3 * p))
            self.trunk = nn.Sequential(nn.Linear(8, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, p))
            self.bias = nn.Parameter(torch.zeros(3))
            x = torch.arange(n, dtype=torch.float32) / n
            feats = [f(2 * math.pi * k * x) for k in (1, 2, 3, 4) for f in (torch.sin, torch.cos)]
            self.register_buffer("xf", torch.stack(feats, 1))

        def forward(self, x):
            b = self.branch(torch.cat([x[:, 0], x[:, 1]], 1)).view(-1, 3, self.p)
            t = self.trunk(self.xf)
            return torch.einsum("btp,np->btn", b, t) + self.bias[None, :, None]

    if method in ("fno", "fno1d"):
        return FNO1d()
    if method in ("deeponet", "deeponet1d"):
        return DeepONet1d()
    raise KeyError("unknown 1-D network %r (fno1d, deeponet1d, cno1d)" % method)


def lowpass1d(x, periodic: bool = True):
    """The fixed binomial low-pass [1, 2, 1] / 4 of the compact CNO reference, depthwise in 1D (circular padding when periodic)."""
    import torch
    import torch.nn.functional as F
    c = x.shape[1]
    k = (torch.tensor([1.0, 2.0, 1.0], dtype=x.dtype, device=x.device) / 4.0).reshape(1, 1, 3).repeat(c, 1, 1)
    xp = F.pad(x, (1, 1), mode="circular" if periodic else "replicate")
    return F.conv1d(xp, k, groups=c)


def upsample1d(x, size: int, periodic: bool = True):
    """Linear upsampling (align_corners False). For an exact factor 2 on a periodic grid the signal is wrapped by one sample
    on each side first, so sample 0 interpolates between x[-1] and x[0] instead of being clamped."""
    import torch.nn.functional as F
    n = int(x.shape[-1])
    if periodic and int(size) == 2 * n:
        xp = F.pad(x, (1, 1), mode="circular")
        y = F.interpolate(xp, size=2 * (n + 2), mode="linear", align_corners=False)
        return y[..., 2:2 + int(size)]
    return F.interpolate(x, size=int(size), mode="linear", align_corners=False)


_CLS: dict = {}


def _cno1d_classes() -> dict:
    if _CLS:
        return _CLS
    import torch
    import torch.nn.functional as F
    from torch import nn

    def groups_for(c: int) -> int:
        g = min(8, c)
        while c % g:
            g -= 1
        return g

    class ConvBlock1d(nn.Module):
        """1D counterpart of pdeobs.methods.neural._ConvBlock: two (conv3 + GroupNorm + GELU) layers."""

        def __init__(self, cin: int, cout: int, padding_mode: str):
            super().__init__()
            g = groups_for(cout)
            self.net = nn.Sequential(
                nn.Conv1d(cin, cout, 3, padding=1, padding_mode=padding_mode), nn.GroupNorm(g, cout), nn.GELU(),
                nn.Conv1d(cout, cout, 3, padding=1, padding_mode=padding_mode), nn.GroupNorm(g, cout), nn.GELU())

        def forward(self, x):
            return self.net(x)

    class AntiAliasedBlock1d(nn.Module):
        """1D counterpart of pdeobs.methods.neural._AntiAliasedBlock: the fixed low-pass before the learned block."""

        def __init__(self, cin: int, cout: int, periodic: bool):
            super().__init__()
            self.periodic = bool(periodic)
            self.conv = ConvBlock1d(cin, cout, "circular" if periodic else "zeros")

        def forward(self, x):
            return self.conv(lowpass1d(x, self.periodic))

    class CompactCNO1d(nn.Module):
        """Native-1D adaptation of the compact CNO-like reference CompactCNO2d (not an exact CNO reproduction). Input
        (B, 4, N): the pf5 neural1d channels; output (B, 3, N): the three target frames (training-normalised)."""

        def __init__(self, in_channels: int = 4, out_channels: int = 3, width: int = 32, periodic: bool = True):
            super().__init__()
            self.enc = AntiAliasedBlock1d(in_channels, width, periodic)
            self.mid = AntiAliasedBlock1d(width, 2 * width, periodic)
            self.dec = AntiAliasedBlock1d(2 * width + width, width, periodic)
            self.head = nn.Conv1d(width, out_channels, 1)
            self.periodic = bool(periodic)

        def forward(self, x):
            encoded = self.enc(x)
            low = F.avg_pool1d(encoded, 2, ceil_mode=True)
            middle = self.mid(low)
            up = upsample1d(middle, encoded.shape[-1], self.periodic)
            return self.head(self.dec(torch.cat((up, encoded), dim=1)))

    _CLS.update(CompactCNO1d=CompactCNO1d, AntiAliasedBlock1d=AntiAliasedBlock1d, ConvBlock1d=ConvBlock1d)
    return _CLS


def build_cno1d(width: int = 32, in_channels: int = 4, out_channels: int = 3, periodic: bool = True):
    return _cno1d_classes()["CompactCNO1d"](in_channels=in_channels, out_channels=out_channels, width=width, periodic=periodic)


def builder(name: str):
    """A zero-argument network factory of a bench name (fno1d / deeponet1d / cno1d)."""
    key = METHODS.get(name, name)
    if key not in ("fno", "deeponet", "cno"):
        raise KeyError("unknown 1-D network %r" % name)
    return lambda: build(key)


# ---------------------------------------------------------------------------------------------------------- protocol
def inputs(u0, masks, sc, device):
    import torch
    m = masks.astype(np.float32)
    v = ((u0 - sc[0]) / sc[1]) * m
    x = np.arange(KS.N) / KS.N
    g = np.broadcast_to(np.stack([np.sin(2 * np.pi * x), np.cos(2 * np.pi * x)]).astype(np.float32)[None], (len(u0), 2, KS.N))
    return torch.as_tensor(np.concatenate([v[:, None].astype(np.float32), m[:, None], g], 1), device=device)


def mixture_mask_fn(fixed: bool = False):
    """The balanced KU64 / KL64 / KC64 mixture (epoch e uses draw e; fixed = the epoch-0 masks every epoch)."""
    def fn(pids, epoch):
        return KS.mixture_masks(pids, 0 if fixed else epoch)
    return fn


def full_mask_fn(n_sites: int = KS.N):
    """Every site observed (the full-state control)."""
    def fn(pids, epoch):
        return np.ones((len(pids), int(n_sites)), dtype=bool)
    return fn


def train_1d(d, build_fn, lr, seed, epochs, device, mask_fn, rows=None, log=print) -> dict:
    """pf5.neural1d.train with a pluggable network and mask schedule (rex/fc5.py:601-639): identical optimiser, schedule,
    loss, batch, clip, normalisation and order of random-number use (``mask_fn(pids, epoch) -> (n, N) bool``)."""
    import torch
    from . import data as DA
    rows = d["train"] if rows is None else rows
    DA.check_disjoint(d, rows, "1-D network training")
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 31))
    u = d["traj"]
    pids = [d["metas"][int(i)]["sample_id"] for i in rows]
    X0 = u[rows, 0].astype(np.float32)
    Y = u[rows, 1:4].astype(np.float32)
    sc_in = (float(X0.mean()), float(X0.std()))
    sc_out = (float(Y.mean()), float(Y.std()))
    Yt = torch.as_tensor((Y - sc_out[0]) / sc_out[1], device=device)
    net = build_fn().to(device)
    steps = math.ceil(len(rows) / BATCH)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.05)
    hist, t0 = [], time.time()
    for ep in range(epochs):
        masks = mask_fn(pids, ep)
        x = inputs(X0, masks, sc_in, device)
        order = torch.randperm(len(rows), device=device)
        tot = 0.0
        net.train()
        for s in range(0, len(rows), BATCH):
            idx = order[s:s + BATCH]
            loss = ((net(x[idx]) - Yt[idx]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(idx)
        hist.append(tot / len(rows))
        if ep % 50 == 0 or ep == epochs - 1:
            log("lr %g seed %d epoch %d loss %.5g t %.0f" % (lr, seed, ep, hist[-1], time.time() - t0))
    return {"net": net, "sc_in": sc_in, "sc_out": sc_out, "history": hist, "seconds": round(time.time() - t0, 1),
            "params": sum(p.numel() for p in net.parameters())}


def train(d, method, lr, seed, epochs, device, rows=None, fixed=False, log=print) -> dict:
    """pf5.neural1d.train (pf5/neural1d.py:84-120): ``method`` fno / deeponet / cno (or the bench names) on the mixture."""
    return train_1d(d, builder(method), lr, seed, epochs, device, mixture_mask_fn(fixed), rows=rows, log=log)


def predict(m, u0, masks, device, batch: int = 512) -> np.ndarray:
    """(N, 3, X) float64 forecasts (network output de-normalised in float64; pf5/neural1d.py:123-130). Hidden values enter
    only multiplied by the zero mask."""
    import torch
    net = m["net"].eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(u0), batch):
            out.append(net(inputs(u0[s:s + batch].astype(np.float32), masks[s:s + batch], m["sc_in"], device)).cpu().numpy())
    return np.concatenate(out).astype(np.float64) * m["sc_out"][1] + m["sc_out"][0]


score = C.score


def qualify_1d(d, build_fn, lr, device, mask_fn_fixed) -> dict:
    """The gate (pf5/neural1d.py:138-160; rex/fc5.py:664-687): small-data fit, observation use, checkpoint reload."""
    import torch
    rows = d["train"][:QUAL_ROWS]
    m = train_1d(d, build_fn, lr, QUAL_SEED, QUAL_EPOCHS, device, mask_fn_fixed, rows=rows, log=lambda *_: None)
    pids = [d["metas"][int(i)]["sample_id"] for i in rows]
    masks = mask_fn_fixed(pids, 0)
    u0 = d["traj"][rows, 0]
    tgt = d["traj"][rows, 1:4]
    p = predict(m, u0, masks, device)
    j, h, ok = score(p, tgt)
    p0 = predict(m, np.zeros_like(u0), masks, device)
    change = float(np.linalg.norm(p - p0) / np.linalg.norm(p))
    buf = io.BytesIO()
    torch.save(m["net"].state_dict(), buf)
    buf.seek(0)
    net2 = build_fn().to(device)
    net2.load_state_dict(torch.load(buf, map_location=device))
    m2 = dict(m, net=net2)
    same = float(np.abs(predict(m2, u0, masks, device) - p).max())
    fit = float(np.nanmean(j))
    return {"small_data_fit_rel_l2": fit, "pass_fit": bool(fit < GATE["fit"]), "observation_use_rel_change": change,
            "pass_observation_use": change > GATE["observation_use"], "checkpoint_reload_max_abs_diff": same, "pass_reload": same < GATE["reload"],
            "rows": QUAL_ROWS, "epochs": QUAL_EPOCHS, "seed": QUAL_SEED, "lr": lr}


def qualify(d, method, lr, device) -> dict:
    """pf5.neural1d.qualify: the gate with the fixed epoch-0 mixture masks."""
    return qualify_1d(d, builder(method), lr, device, mixture_mask_fn(fixed=True))


def qualified(q: dict) -> bool:
    return all(bool(q.get(k)) for k in ("pass_fit", "pass_observation_use", "pass_reload"))


def gate_report(q: dict, *, method: str) -> dict:
    """The gate as a reportable record: every check, its threshold, the verdict and the method status it implies."""
    ok = qualified(q)
    return {"method": METHOD_KEYS.get(method, method), "checks": {"fit": [q.get("small_data_fit_rel_l2"), "<", GATE["fit"], q.get("pass_fit")],
                                                                  "observation_use": [q.get("observation_use_rel_change"), ">", GATE["observation_use"],
                                                                                      q.get("pass_observation_use")],
                                                                  "reload": [q.get("checkpoint_reload_max_abs_diff"), "<", GATE["reload"], q.get("pass_reload")]},
            "qualified": ok, "method_status": "qualified" if ok else "unqualified",
            "consequence": "formal runs allowed" if ok else "formal runs refused (GateFailed); slots reported UNQUALIFIED with this record"}


def require_qualified(choice: dict, *, method: str) -> None:
    """Refuse a formal run unless the stored choice records a passed gate (rex/fc5.py:793-794)."""
    if not choice.get("qualified", qualified(choice.get("qualification") or {})):
        raise GateFailed("%s failed the pre-score checks %s; no formal score is produced" % (method, choice.get("qualification")),
                         gate_report(choice.get("qualification") or {}, method=method))


def h0_choice(dev: dict) -> float:
    """H0 rule over {lr: score}: lower score; a non-finite score counts as infinity; an exact tie keeps 1e-3."""
    def key(lr):
        s = dev[lr]
        return (s if (s is not None and math.isfinite(float(s))) else math.inf, -lr)
    return min(dev, key=key)


def score_views(m, d, rows, views, device) -> dict:
    """{view: mean joint error or None when a record failed} of the given rows (rex/fc5.py:694-702)."""
    pids = [d["metas"][int(i)]["sample_id"] for i in rows]
    u0, tgt = d["traj"][rows, 0], d["traj"][rows, 1:4]
    out = {}
    for v in views:
        p = predict(m, u0, KS.masks(v, pids, 0), device)
        j, h, ok = score(p, tgt)
        out[v] = float(np.nanmean(j)) if ok.all() else None
    return out


def save_model(path, m, **extra) -> Path:
    """The pf5 / rex checkpoint payload {state, sc_in, sc_out, history, seconds, params, ...} written once."""
    import torch
    path = Path(path)
    if path.exists():
        raise FileExistsError("%s exists; bench results are never overwritten" % path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"state": m["net"].state_dict(), "sc_in": m["sc_in"], "sc_out": m["sc_out"], "history": m["history"], "seconds": m["seconds"],
                "params": m["params"], **extra}, tmp)
    tmp.replace(path)
    return path


def load_model(path, method: str, device: str = "cpu") -> tuple[dict, dict]:
    """A stored 1-D network (pf5 neural_<m>/final_s<seed>.pt, rex ks_cno/final_s<seed>.pt or ks_ctrl/ctrl_fno1d_s<seed>.pt):
    (model dict for :func:`predict`, payload)."""
    import torch
    p = torch.load(Path(path), map_location="cpu", weights_only=False)
    net = builder(method)().to(device)
    net.load_state_dict(p["state"])
    net.eval()
    return {"net": net, "sc_in": tuple(p["sc_in"]), "sc_out": tuple(p["sc_out"]), "file_sha256": C.sha256_file(path)}, p


# ---------------------------------------------------------------------------------------------------------- steps
def step_dev(d, out, method: str, device: str = "cpu", *, threads: int | None = None) -> dict:
    """Development (lr in {1e-3, 3e-4}, 100 epochs, seed 9101, validation parents) + the H0 choice + the gate, written once
    into ``out``: dev.json, choice.json (pf5/neural1d.py:169-187; rex/fc5.py:737-779)."""
    C.set_threads(threads)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rep = {}
    for lr in LRS:
        m = train_1d(d, builder(method), lr, C.DEV_SEED, EPOCHS_DEV, device, mixture_mask_fn())
        sc = score_views(m, d, d["dev_val"], KS.PRIMARY, device)
        rep["%g" % lr] = {"views": sc, "score": float(np.mean([x if x is not None else np.inf for x in sc.values()])), "seconds": m["seconds"],
                          "params": m["params"], "final_loss": m["history"][-1]}
    C.write_json_once(out / "dev.json", rep)
    chosen = h0_choice({lr: rep["%g" % lr]["score"] for lr in LRS})
    q = qualify(d, method, chosen, device)
    rec = {"lr": chosen, "rule": "H0: lower mean validation error over KU64/KL64/KC64; exact tie keeps 1e-3", "qualification": q,
           "qualified": qualified(q), "gate": gate_report(q, method=method), "utc": C.utc(), "architecture": CNO1D_ARCH if METHODS.get(method, method) == "cno" else None}
    C.write_json_once(out / "choice.json", rec)
    return {"method": method, "dev": {k: v["score"] for k, v in rep.items()}, "chosen": chosen, "qualification": q, "qualified": rec["qualified"]}


def step_final(d, out, method: str, seed: int, device: str = "cpu", *, choice_path=None, threads: int | None = None) -> dict:
    """One formal seed (500 epochs) and its evaluation on the 300 test parents under every KS layout; refuses an
    unqualified gate (:class:`GateFailed`). Writes final_s<seed>.pt, per_record_s<seed>.csv.gz and final_s<seed>.json once."""
    C.set_threads(threads)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seed = int(seed)
    if seed not in C.FORMAL_SEEDS:
        raise ValueError("seed %d is not a formal seed %s" % (seed, C.FORMAL_SEEDS))
    cp = Path(choice_path) if choice_path is not None else out / "choice.json"
    if not cp.exists():
        raise RuntimeError("%s missing: run step_dev first (test data are read only after the frozen choice)" % cp)
    ch = C.read_json(cp)
    require_qualified(ch, method=method)
    lr = float(ch["lr"])
    ck = out / ("final_s%d.pt" % seed)
    if ck.exists():
        m, payload = load_model(ck, method, device)
        train_info = {"seconds": payload.get("seconds"), "params": payload.get("params"), "reloaded": ck.name}
    else:
        m = train_1d(d, builder(method), lr, seed, EPOCHS_FINAL, device, mixture_mask_fn())
        save_model(ck, m, lr=lr, seed=seed, method=METHODS.get(method, method), epochs=EPOCHS_FINAL)
        train_info = {"seconds": m["seconds"], "params": m["params"], "final_loss": m["history"][-1]}
        m["net"].eval()
    rows, summ = evaluate_layouts(m, d, method, seed, device)
    C.write_csv_gz_once(out / ("per_record_s%d.csv.gz" % seed), HEADER, rows)
    C.write_json_once(out / ("final_s%d.json" % seed), {"seed": seed, "lr": lr, "choice_sha256": C.sha256_file(cp), "train": train_info,
                                                        "views": summ, "checkpoint_sha256": C.sha256_file(ck), "env": C.env_record(device), "utc": C.utc()})
    return {"seed": seed, "KU64": summ.get("KU64", {}).get("mean")}


HEADER = ["family", "view", "method", "seed", "sample_id", "regime", "status", "rel_l2_joint", "h1", "h2", "h3", "u0_rel_l2"]


def evaluate_layouts(m, d, method: str, seed, device: str = "cpu") -> tuple[list, dict]:
    """Per-record rows (pf5 per_record_neural layout) and block summaries of the test parents under every KS layout."""
    test = d["test"]
    ids = [str(d["metas"][int(i)]["sample_id"]) for i in test]
    rows, summ = [], {}
    for v in KS.LAYOUTS:
        p_ = predict(m, d["traj"][test, 0], KS.masks(v, ids, 0), device)
        j, h, ok = score(p_, d["traj"][test, 1:4])
        for n in range(len(test)):
            good = bool(ok[n])
            rows.append([KS.FAMILY, v, METHODS.get(method, method), seed, ids[n], "ks", "ok" if good else "numerical_failure",
                         float(j[n]) if good else "", *([float(x) for x in h[n]] if good else ["", "", ""]), ""])
        summ[v] = {"n": int(len(j)), "failed": int((~ok).sum()), "mean": float(np.mean(j[ok])) if ok.any() else None,
                   "mean_h": [float(x) for x in np.mean(h[ok], axis=0)] if ok.any() else None}
    return rows, summ


__all__ = ["BATCH", "CNO1D_ARCH", "CNO1D_GATE_E0010", "CTRL_LR", "EPOCHS_DEV", "EPOCHS_FINAL", "GATE", "GateFailed", "HEADER", "LRS", "METHODS",
           "METHOD_KEYS", "PARAMS", "QUAL_EPOCHS", "QUAL_ROWS", "QUAL_SEED", "build", "build_cno1d", "builder", "evaluate_layouts", "full_mask_fn",
           "gate_report", "h0_choice", "inputs", "load_model", "lowpass1d", "mixture_mask_fn", "predict", "qualified", "qualify", "qualify_1d",
           "require_qualified", "save_model", "score", "score_views", "step_dev", "step_final", "train", "train_1d", "upsample1d"]
