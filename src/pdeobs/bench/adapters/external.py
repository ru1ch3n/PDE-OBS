"""Shared machinery of the fail-closed external-method adapters (cno_classic, senseiver_v2): run identities, recipes,
network inputs, the evaluation arithmetic of the October blocks, checkpoint loading and the v2eval7 forward check.

Ported from the campaign / public code (own code, MIT):
  reproduce/october/replay_inference.py:50-71   parse_run, recipe_of (run id -> recipe of configs/paper/october/recipes.yaml)
  src/pdeobs/training.py:286-311                 _to_tensor (float32, BHWC -> BCHW, contiguous; masks as (m > 0) float)
  src/pdeobs/training.py:210-223                 seed_everything(deterministic=True): cuDNN deterministic, no benchmark,
                                                 deterministic algorithms (warn only): the state of the training process
                                                 in which the October blocks were predicted
  rev8k/evalblock.py:44-59, 174-175              predict_arrays (batch 32, no_grad, float32 to host); TF32 off for matmul
                                                 and cuDNN while blocks are predicted
  rev8k/adapters.py:128-154, supp/train.py:144-159   which wrapper a run has: rev8k adapter, then the V4 NormWrap unless
                                                 the method is senseiver_v2 (which carries its own standardisation)

The run-id token ``senseiver`` names the method ``senseiver_v2`` (the P2-2 alias): it is resolved through the bench alias
table, which announces the substitution (:class:`pdeobs.bench.keys.AliasNotice`).
"""
from __future__ import annotations

import contextlib
import hashlib
import warnings
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

EVAL_BATCH = 32                                          # rev8k/evalblock.py:44 predict_arrays(batch=32)
V2EVAL7 = ("U256", "C256", "L256", "U1024", "C1024", "L1024", "G256")   # rev8k/evalblock.py:288
STATIC = ("poisson", "darcy", "helmholtz")
T2_OCT = {"view_mean_rel": 1e-4, "per_record_rel": 1e-3}  # design 3.8 T2-OCT (replay_inference.py defaults)
T2_ABS = 1e-6                                             # design 3.8 T2 (same kernel, same environment family)


# ---------------------------------------------------------------------------------------------------------------- run ids
def parse_run(run_id: str) -> dict[str, Any]:
    """reproduce/october/replay_inference.py:50-59, with the method token resolved through the bench alias table."""
    p = run_id.split("__")
    if len(p) < 6 or not p[-1].startswith("s") or not p[-1][1:].isdigit():
        raise ValueError(f"{run_id!r} is not an October run id <cohort>__<key>__<ell>__<method>__<protocol>__s<seed>")
    proto = "__".join(p[4:-1]) or {"N3GJ2": "GJ2_K256", "N5MXR6": "MXR6_K256_K1024"}.get(p[0], "")
    grid = 128
    if "__g" in proto:
        proto, g = proto.rsplit("__g", 1)
        grid = int(g)
    pde = {"ns": "navier_stokes"}.get(p[1], p[1])
    token = p[3]
    method = resolve_method_token(token)
    return {"cohort": p[0], "key": p[1], "pde": pde, "ell": p[2], "token": token, "method": method, "protocol": proto,
            "seed": int(p[-1][1:]), "grid": grid, "dataset_id": f"v2_{p[1]}_{p[2]}_ref128"}


def resolve_method_token(token: str) -> str:
    """Run-id token -> method key label. ``senseiver`` -> ``senseiver_v2`` through keys.ALIASES (announced)."""
    from ..keys import ALIASES, AliasNotice
    alias = f"method:{token}"
    if alias in ALIASES:
        target = ALIASES[alias]
        warnings.warn(f"run-id token {token!r}: alias {alias!r} resolved to {target!r} (one-directional alias)", AliasNotice, stacklevel=3)
        return target.split(":", 1)[1]
    return token


def recipe_for(run_id: str, *, repo_root: str | Path | None = None, recipes: str | Path | None = None) -> dict[str, Any]:
    """The frozen recipe of a run (replay_inference.py:62-71), matching the group by the RESOLVED method."""
    import yaml
    from ..data import repo_root_default
    info = parse_run(run_id)
    path = Path(recipes) if recipes is not None else Path(repo_root or repo_root_default()) / "configs/paper/october/recipes.yaml"
    groups = yaml.safe_load(path.read_text(encoding="utf-8"))["groups"]
    for g in groups:
        if g["cohort"] == info["cohort"] and g["dataset_id"] == info["dataset_id"] and g["method"] == info["method"] and "recipe" in g:
            rec = dict(g["recipe"])
            rec.update(id=run_id, pde=info["pde"], dataset_id=info["dataset_id"], protocol=info["protocol"], seed=info["seed"],
                       grid=info["grid"] if info["grid"] != 128 else rec.get("grid"))
            if info["protocol"] not in g.get("protocols", [info["protocol"]]) or info["seed"] not in g.get("seeds", [info["seed"]]):
                raise LookupError(f"{run_id}: protocol / seed not in the frozen group of {path}")
            return rec
    raise LookupError(f"no frozen recipe for {run_id} in {path}")


def wrapper_of(recipe: Mapping[str, Any]) -> str | None:
    """supp/train.py:156: a V4 recipe wraps the network in NormWrap unless the method is senseiver_v2."""
    return "normwrap" if recipe.get("v4_norm") and recipe.get("method") != "senseiver_v2" else None


def geometry_channels(recipe: Mapping[str, Any]) -> int:
    """rev8k/adapters.py:131 (registry kwargs geometry_channels = 1) + revision/data.py:64-66 (param_channel adds one)."""
    if recipe.get("param_channel"):
        raise NotImplementedError("the V4-E parameter channel is not part of the adapters")
    return 1


# ---------------------------------------------------------------------------------------------------------------- inputs
def ring_geometry(n: int, pde: str) -> np.ndarray:
    """The stored geometry channel of the V2 / RPB records: the boundary ring (outer ring 1) for the Dirichlet static
    families (pdeobs.geometry.outer_wall_v1: pdes/common.py make_geometry; revision/v2data.py:99-101; the RPB converter),
    zeros for periodic families. Compare with the stored field: :func:`check_stored_geometry`."""
    g = np.zeros((int(n), int(n)), dtype=np.float32)
    if pde in STATIC:
        g[[0, -1], :] = 1.0
        g[:, [0, -1]] = 1.0
    return g


def check_stored_geometry(records, n_check: int = 3) -> dict[str, Any]:
    """The stored geometry of the first records equals :func:`ring_geometry` bit for bit (else the adapter refuses)."""
    ds = records.handle
    want = ring_geometry(records.grid, records.pde)
    for k in range(min(int(n_check), len(ds))):
        g = np.asarray(ds[k]["geometry"], dtype=np.float32).reshape(want.shape)
        if not np.array_equal(g, want):
            raise ValueError(f"stored geometry of record {records.ids[k]} differs from the boundary ring")
    return {"checked_records": min(int(n_check), len(ds)), "geometry": "outer_wall_v1" if records.pde in STATIC else "zeros"}


def to_bchw(values: np.ndarray, available: np.ndarray, geometry: np.ndarray, device) -> tuple[Any, Any, Any]:
    """(observations, mask, geometry) tensors exactly as training._to_tensor builds them from the dataset items:
    float32, BHWC -> BCHW, contiguous; the mask as (m > 0) float32 (B, 1, H, W); the geometry (B, 1, H, W)."""
    import torch
    v = np.asarray(values, dtype=np.float32)
    if v.ndim == 3:
        v = v[..., None]
    obs = torch.as_tensor(v).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2).contiguous()
    m = torch.as_tensor(np.asarray(available, dtype=np.float32)[..., None]).to(device=device, dtype=torch.float32)
    m = (m.permute(0, 3, 1, 2) > 0).to(dtype=torch.float32).contiguous()
    g = np.broadcast_to(np.asarray(geometry, dtype=np.float32), (v.shape[0],) + tuple(np.asarray(geometry).shape[-2:]))
    geo = torch.as_tensor(np.ascontiguousarray(g)[..., None]).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2).contiguous()
    return obs, m, geo


@contextlib.contextmanager
def evaluation_arithmetic():
    """TF32 off (evalblock.py:174-175) and the deterministic cuDNN state of the training process (training.py:218-223);
    the previous global state is restored on exit."""
    import torch
    prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.deterministic,
            torch.backends.cudnn.benchmark, torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield {"tf32": False, "cudnn_deterministic": True, "cudnn_benchmark": False, "deterministic_algorithms": "warn_only"}
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev[0], prev[1]
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = prev[2], prev[3]
        torch.use_deterministic_algorithms(prev[4], warn_only=prev[5])


# ---------------------------------------------------------------------------------------------------------------- checkpoints
def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def load_state(checkpoint: str | Path, *, trust_checkpoint: bool = False, expected_sha256: str | None = None) -> tuple[dict, str]:
    """The model state of a campaign checkpoint (``payload["model_state"]`` or a bare state dict) and its file SHA-256.
    The campaign checkpoints are full training states (optimiser, RNG): ``torch.load(weights_only=True)`` refuses them,
    and ``trust_checkpoint=True`` (your own campaign files only) loads them as replay_inference.py does."""
    import torch
    digest = sha256_file(checkpoint)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"{checkpoint}: sha256 {digest} differs from the expected {expected_sha256}")
    try:
        payload = torch.load(str(checkpoint), map_location="cpu", weights_only=not trust_checkpoint)
    except Exception as exc:  # noqa: BLE001 - torch raises several unpickling errors
        if trust_checkpoint:
            raise
        raise ValueError(f"{checkpoint}: not loadable with weights_only=True ({type(exc).__name__}); pass trust_checkpoint=True "
                         "for your own campaign checkpoints") from exc
    state = payload["model_state"] if isinstance(payload, dict) and "model_state" in payload else payload
    if not isinstance(state, Mapping):
        raise ValueError(f"{checkpoint}: no model state found")
    return dict(state), digest


def parameter_count(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


# ---------------------------------------------------------------------------------------------------------------- predictor
def network_fn(model, *, device, geometry: np.ndarray, batch: int = EVAL_BATCH, after_first: Callable[[], None] | None = None):
    """``fn(values, available, context)`` for a bench Predictor: BCHW batches of ``batch`` records through ``model``
    (observations, mask=..., geometry=...) under :func:`evaluation_arithmetic`; float32 BHWC out."""
    import torch
    state = {"first": True}

    def fn(values, available, context):
        outs = []
        with torch.no_grad(), evaluation_arithmetic():
            for s in range(0, len(values), int(batch)):
                obs, m, geo = to_bchw(values[s:s + int(batch)], available[s:s + int(batch)], geometry, device)
                y = model(obs, mask=m, geometry=geo)
                outs.append(y.float().cpu().numpy())
                if state["first"] and after_first is not None:
                    after_first()
                state["first"] = False
        out = np.concatenate(outs) if outs else np.zeros((0, 1) + tuple(np.asarray(geometry).shape[-2:]), dtype=np.float32)
        return np.ascontiguousarray(out.transpose(0, 2, 3, 1))
    return fn


# ---------------------------------------------------------------------------------------------------------------- forward check
def stored_per_record(run_id: str, view: str, *, run_root: str | Path | None = None, per_record: str | Path | None = None):
    """{sample_id: error} stored for (run, view): the block score file ``<run_root>/<run_id>/eval/v2eval7/<view>.score.json``
    (bench.read_score_json) or, failing that, the October per-record export (bench.read_october_per_record)."""
    from ..records import read_october_per_record, read_score_json
    if run_root is not None:
        p = Path(run_root) / run_id / "eval" / "v2eval7" / f"{view}.score.json"
        if p.exists():
            return read_score_json(p, run_id=run_id, view=view).values(), {"source": "score.json", "path": str(p)}
    if per_record is not None:
        t = read_october_per_record(per_record, [run_id]).filter(run_id=run_id).view(view)
        if len(t):
            return t.values(), {"source": "october per-record export", "path": str(per_record)}
    return None, {"source": None}


def compare(replayed: Mapping[str, float], stored: Mapping[str, float]) -> dict[str, Any]:
    """Per-record and view-mean differences (absolute and relative), missing / extra ids, non-finite counts; the T2 and
    T2-OCT verdicts of design 3.8 (reported, the caller decides which class applies)."""
    ids = sorted(set(replayed) | set(stored))
    missing = [i for i in ids if i not in replayed]
    extra = [i for i in ids if i not in stored]
    both = [i for i in ids if i in replayed and i in stored]
    a = np.array([replayed[i] for i in both], dtype=np.float64)
    s = np.array([stored[i] for i in both], dtype=np.float64)
    fin = np.isfinite(a) & np.isfinite(s)
    d = np.abs(a[fin] - s[fin])
    rel = d / np.maximum(np.abs(s[fin]), 1e-12)
    mean_a, mean_s = (float(a.mean()), float(s.mean())) if both and fin.all() else (None, None)
    view_rel = abs(mean_a - mean_s) / max(abs(mean_s), 1e-300) if mean_a is not None else None
    out = {"n_replayed": len(replayed), "n_stored": len(stored), "n_compared": len(both), "missing": len(missing), "extra": len(extra),
           "nonfinite_replayed": int((~np.isfinite(a)).sum()), "nonfinite_stored": int((~np.isfinite(s)).sum()),
           "max_abs_diff": float(d.max()) if d.size else None, "max_rel_diff": float(rel.max()) if rel.size else None,
           "replay_mean": mean_a, "stored_mean": mean_s, "view_mean_rel_diff": view_rel, "bitwise": bool(d.size and (d == 0).all())}
    complete = not missing and not extra and out["nonfinite_replayed"] == out["nonfinite_stored"]
    out["T2"] = bool(complete and d.size and d.max() <= T2_ABS)
    out["T2_OCT"] = bool(complete and rel.size and rel.max() <= T2_OCT["per_record_rel"] and view_rel is not None
                         and view_rel <= T2_OCT["view_mean_rel"])
    return out


def forward_check(predictor, run_id: str, *, data_root: str | Path, run_root: str | Path | None = None, per_record: str | Path | None = None,
                  views: Sequence[str] | None = None, repo_root: str | Path | None = None, max_records: int | None = None) -> dict[str, Any]:
    """The adapter forward check (phase-2 GPU job; receipt R06): replay the run's v2eval7 views through bench (dataset ->
    target-free inputs -> predict -> rev8k_strict_v1 with float64 targets) and compare every record with its stored
    error. ``max_records`` limits the population for a quick check (the comparison then covers those records only)."""
    from ..data import dataset
    from ..evaluate import score
    from ..inputs import Targets, inputs, targets
    from ..methods import predict
    from ..observe import observation
    from ..suites import feasible_views
    from ...revision.data import apply_layout
    info = parse_run(run_id)
    ds = dataset(f"v2:{info['key']}_{info['ell']}_ref128", root=data_root, part="test", repo_root=repo_root)
    apply_layout(ds.handle, "U256", pde=info["pde"], rep=0)   # a V2 layout before any item is read (targets do not depend on it)
    geo = check_stored_geometry(ds)
    tg = targets(ds)
    if max_records is not None:
        keep = list(range(min(int(max_records), len(ds))))
        tg = Targets(values=tg.values[keep], ids=[tg.ids[k] for k in keep], task=tg.task, provenance=dict(tg.provenance, subset=len(keep)))
    vl = list(views) if views is not None else feasible_views(V2EVAL7, info["pde"], ds.grid)[0]
    report: dict[str, Any] = {"run_id": run_id, "run": info, "dataset_receipt": ds.receipt, "geometry": geo, "views": {}}
    for v in vl:
        label = f"{v}__rep0"
        inp = inputs(ds, observation(f"v2:{v}"))
        if max_records is not None:
            from ..inputs import FieldInputs
            k = len(tg.ids)
            inp = FieldInputs(values=inp.values[:k], available=inp.available[:k], ids=list(inp.ids[:k]), parent_ids=list(inp.parent_ids[:k]),
                              pde=inp.pde, task=inp.task, horizon=inp.horizon, periodic=inp.periodic, observation=inp.observation,
                              perturbation=inp.perturbation, context=inp.context[:k], provenance=inp.provenance)
        pred = predict(predictor, inp)
        rep = score(pred, tg, scorer="rev8k_strict_v1")
        stored, src = stored_per_record(run_id, label, run_root=run_root, per_record=per_record)
        entry = {"valid": rep.valid, "reason": rep.reason, "n": rep.n, "stored_source": src}
        if rep.valid and stored is not None:
            mine = {i: r["error"] for i, r in rep.per_record.items()}
            st = {i: stored[i] for i in mine if i in stored} if max_records is not None else stored
            entry["comparison"] = compare(mine, st)
        report["views"][label] = entry
    comps = [e["comparison"] for e in report["views"].values() if "comparison" in e]
    report["summary"] = {"views": len(vl), "compared_views": len(comps), "all_T2_OCT": bool(comps) and all(c["T2_OCT"] for c in comps),
                         "all_T2": bool(comps) and all(c["T2"] for c in comps),
                         "max_abs_diff": max((c["max_abs_diff"] or 0.0) for c in comps) if comps else None,
                         "max_rel_diff": max((c["max_rel_diff"] or 0.0) for c in comps) if comps else None,
                         "max_view_mean_rel_diff": max((c["view_mean_rel_diff"] or 0.0) for c in comps) if comps else None}
    return report


__all__ = ["EVAL_BATCH", "T2_ABS", "T2_OCT", "V2EVAL7", "check_stored_geometry", "compare", "evaluation_arithmetic", "forward_check",
           "geometry_channels", "load_state", "network_fn", "parameter_count", "parse_run", "recipe_for", "resolve_method_token",
           "ring_geometry", "sha256_file", "stored_per_record", "to_bchw", "wrapper_of"]
