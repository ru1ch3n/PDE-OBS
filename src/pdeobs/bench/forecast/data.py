"""Forecast data of the PDE-FIND five-family study (PF5) and of FORECAST-5: the paper temporal families on the periodic
128^2 grid (D09, the rollout view of D01 / D02) and the native 1-D KS store (D10), as the campaign dictionaries that every
ported step reads, plus the paper view masks and the train-fitted covariance initial state.

Sources (read only; same arithmetic):
  reb/overlap.py   blob ef07e4cb  load_family :39-66, dev_split :69-73, view_masks :130-141
  reb/pdefind.py   blob fc271bf7  view_config :426-429
  reb/common.py    blob 38e11b7c  BOUNDARY / VIEW_LABEL :32-36, CAMPAIGN_SEED :27
  pf5/discover.py  blob 458d5a15  DT :27, VIEWS :30, load2d :45-53, load_ks :56-60, view_masks :362-365, cov_model :371-379,
                                  cov_init :382-398
  rex/fc5.py       blob 7858dbb3  load2d_at :984-998 (an explicit paper-data root instead of REB_ROOT)

The data dictionary ``d`` (keys family, dim, traj, metas, train, test, dev_train, dev_val, dt, receipt, dev_receipt, cfg) is
the campaign's own structure, kept so the ports read like their sources. 2-D: traj (2000, 15, 128, 128) float32 (NS:
vorticity), the exact 1,800 / 200 identity split (stable_split, seed 20260804) and the development partition 1,500 / 300
(seed 9101). KS: traj (2400, 15, 128) float64; dev_train = the 1,800 training parents, dev_val = the 300 validation parents.

Selection populations. Every choice made by the ported steps (recipe, policy, ridge, encoder recipe, learning rate,
retrieval setting) reads dev_train / dev_val (or train) only; :func:`check_disjoint` refuses a selection row set that
touches the test rows.

Covariance cache. pf5 cached one CovarianceReconstructor per (family, row-set fingerprint) in a module dictionary; here the
cache lives in the data dictionary itself (same key), so two datasets of one family never share a fit.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import common as C

DT = {"heat": 0.25 / 14, "burgers": 0.35 / 14, "reaction_diffusion": 0.8 / 14, "navier_stokes": 0.4 / 14}
VIEWS = ("R50", "H", "CL")
PAPER_SUPP = ("R65", "R80", "BL", "LI", "V", "BD")
FAMILIES_2D = ("heat", "burgers", "reaction_diffusion", "navier_stokes")
KSF = "kuramoto_sivashinsky"
FAMILIES = FAMILIES_2D + (KSF,)
BOUNDARY = {"darcy": "dirichlet", "poisson": "dirichlet", "helmholtz": "dirichlet", "heat": "periodic", "reaction_diffusion": "periodic",
            "burgers": "periodic", "navier_stokes": "periodic"}
VIEW_LABEL = {"random_50pct": "R50", "random_65pct": "R65", "random_80pct": "R80", "block_observed_50pct": "BL", "line_sensors_50pct": "LI",
              "horizontal_lines_50pct": "H", "vertical_lines_50pct": "V", "boundary_band_50pct": "BD", "clustered_50pct": "CL"}
LABEL_VIEW = {v: k for k, v in VIEW_LABEL.items()}
CAMPAIGN_CONFIG = "configs/campaign/all_pde_one_setting_10method_9x9.yaml"
COV_REGS = (1e-8, 1e-6, 1e-4, 1e-2, 1e-1)


def load_family(pde: str, data_root):
    """All 2,000 records of the macrodomain through the dataset's own state view: trajectories (N, T, H, W, C) float32,
    metadata, the exact split (reb/overlap.py:39-66)."""
    from ...dataset import BenchmarkDataset
    from ...one_setting import stable_split
    base = Path(data_root) / pde / BOUNDARY[pde] / "smooth_grf"
    shards = sorted(base.glob("*/shard_*.h5"))
    if len(shards) != 12:
        raise FileNotFoundError("expected 12 shards under %s" % base)
    rep = "vorticity" if pde == "navier_stokes" else "native"
    ds = BenchmarkDataset(shards, task="rollout", horizon=3, history_steps=1, seed=C.CAMPAIGN_SEED, mask={"protocol": "random_3pct", "ratio": 0.5},
                          state_representation=rep)
    if len(ds) != 2000:
        raise RuntimeError("expected 2,000 records, found %d" % len(ds))
    trajs, metas = [], []
    for i in range(len(ds)):
        s = ds.base[ds.indices[i]]
        md = dict(s.metadata)
        _, tr = ds._state_view(np.asarray(s.condition), np.asarray(s.trajectory), md)
        trajs.append(np.asarray(tr, dtype=np.float32))
        metas.append(md)
    ids = [str(m["sample_id"]) for m in metas]
    if len(set(ids)) != 2000:
        raise RuntimeError("identities are not 2,000 distinct")
    identity = "%s|%s|smooth_grf" % (pde, BOUNDARY[pde])
    train, test, receipt = stable_split(ds.metadata, C.CAMPAIGN_SEED, identity)
    traj = np.stack(trajs)
    if traj.ndim != 5:
        raise RuntimeError("expected (N, T, H, W, C), got %s" % (traj.shape,))
    return traj, metas, np.asarray(train), np.asarray(test), receipt


def dev_split(pde: str, metas, train):
    """The executed development partition 1,500 / 300 (pdeobs.revision.contracts.dev_partition; reb/overlap.py:69-73)."""
    from ...revision.contracts import dev_partition
    records = [(int(i), metas[int(i)]["sample_id"], metas[int(i)]["regime"]) for i in train]
    dev_train, dev_val, receipt = dev_partition(records, pde, any_count=False)
    return np.asarray(dev_train), np.asarray(dev_val), receipt


def view_config(repo=None) -> dict:
    """{view label: mask config} of the frozen paper views from the campaign config (reb/pdefind.py:426-429)."""
    import yaml
    from ..data import repo_root_default
    repo = Path(repo) if repo is not None else repo_root_default()
    campaign = yaml.safe_load((repo / CAMPAIGN_CONFIG).read_text(encoding="utf-8"))
    return {VIEW_LABEL[v]: campaign["views"][v]["mask"] for v in VIEW_LABEL}


def paper_view_masks(metas, indices, mask_cfg: dict, shape=(128, 128)) -> np.ndarray:
    """Masks (N, H, W) of a frozen paper view from the benchmark's seed chain (sample identity + protocol); field values play
    no part (reb/overlap.py:130-141; equal to BenchmarkDataset._mask)."""
    from ...masks import generate_mask
    from ...registry import MASK_REGISTRY
    from ...schema import derive_seed
    options = dict(mask_cfg)
    protocol = MASK_REGISTRY.resolve_name(str(options.pop("protocol")))
    out = []
    for i in indices:
        seed = derive_seed(C.CAMPAIGN_SEED, "mask", metas[int(i)].get("sample_id"), protocol)
        out.append(generate_mask(protocol, tuple(shape), seed=seed, **options))
    return np.asarray(out, dtype=bool)


def load2d(family: str, data_root, repo=None, *, with_cfg: bool = True) -> dict:
    """pf5.discover.load2d with an explicit paper-data root (pf5/discover.py:45-53; rex/fc5.py:984-998): the scalar state
    (2000, 15, 128, 128) float32, the split, the development partition, the frame spacing and the view configs."""
    traj, metas, train, test, receipt = load_family(family, data_root)
    dev_train, dev_val, dev_receipt = dev_split(family, metas, train)
    tv = metas[int(train[0])].get("stored_time_values")
    dt = float(np.diff(np.asarray(tv, dtype=np.float64))[0]) if tv is not None else DT[family]
    if traj.shape[-1] != 1:
        raise RuntimeError("expected a scalar state")
    return {"family": family, "dim": 2, "traj": traj[..., 0], "metas": metas, "train": train, "test": test, "dev_train": dev_train,
            "dev_val": dev_val, "dt": dt, "receipt": receipt, "dev_receipt": dev_receipt, "cfg": view_config(repo) if with_cfg else None}


def load_ks(root_or_data) -> dict:
    """pf5.discover.load_ks (pf5/discover.py:56-60) on the pf5_ks_v1 store (a directory or a loaded :class:`~.ks1d.KSData`)."""
    from . import ks1d as KS
    data = root_or_data if isinstance(root_or_data, KS.KSData) else KS.load_data(root_or_data)
    metas = [{"sample_id": p, "regime": "ks"} for p in data.ids]
    return {"family": KSF, "dim": 1, "traj": data.u, "metas": metas, "train": data.rows["train"], "test": data.rows["test"],
            "dev_train": data.rows["train"], "dev_val": data.rows["validation"], "dt": data.frame_dt, "receipt": dict(data.receipt),
            "dev_receipt": {"development": "the 300 validation parents"}}


def check_disjoint(d: dict, rows, what: str = "selection") -> None:
    """Refuse a selection / fit row set that touches the test rows (bench population rule)."""
    from ..data import PopulationError
    bad = set(map(int, rows)) & set(map(int, d["test"]))
    if bad:
        raise PopulationError("%s rows include %d test records; selections and fits read train / dev records only" % (what, len(bad)))


def view_masks(d: dict, rows, view: str) -> np.ndarray:
    """Masks of ``rows`` under a view: KS layouts (draw 0) or the frozen paper views (pf5/discover.py:362-365)."""
    if d["dim"] == 1:
        from . import ks1d as KS
        return KS.masks(view, [d["metas"][int(i)]["sample_id"] for i in rows], 0)
    return paper_view_masks(d["metas"], rows, d["cfg"][view], d["traj"].shape[-2:])


def cov_model(d: dict, fit_rows):
    """Train-fitted covariance reconstructor (rank min(1024, d, n - 1)), cached per (family, row-set fingerprint)
    (pf5/discover.py:371-379)."""
    key = (d["family"], len(fit_rows), int(fit_rows[0]), int(fit_rows[-1]), int(np.sum(fit_rows)))
    cache = d.setdefault("_cov_cache", {})
    if key not in cache:
        from ...revision.covariance import CovarianceReconstructor
        X = d["traj"][fit_rows, 0].reshape(len(fit_rows), -1).astype(np.float64)
        rank = min(1024, X.shape[1], len(fit_rows) - 1)
        cache[key] = (CovarianceReconstructor(rank=rank).fit(X), rank)
    return cache[key]


def select_cov_reg(d: dict, view: str, regs=COV_REGS) -> tuple[float, dict]:
    """The development ridge choice of the covariance initial state of one view: the covariance of the development-training
    records, the mean relative L2 on the development-validation records of the view, first minimum (the selection half of
    :func:`cov_init` with ``select=(dev_train, dev_val)``)."""
    shape = d["traj"].shape[2:]
    check_disjoint(d, d["dev_train"], "covariance ridge fit")
    check_disjoint(d, d["dev_val"], "covariance ridge choice")
    cs, _ = cov_model(d, d["dev_train"])
    sm = view_masks(d, d["dev_val"], view)
    s0 = d["traj"][d["dev_val"], 0].astype(np.float64)
    sel = cs.select_reg(((s0[n].reshape(shape), sm[n].reshape(shape)) for n in range(len(s0))), regs)
    return sel["reg"], sel


def cov_init(d: dict, fit_rows, rows, view: str, select=None, regs=COV_REGS, reg_fixed=None, *, values=None, masks=None):
    """Covariance / POD initial state of ``rows`` under ``view``: the Gaussian conditional mean of the covariance of
    ``fit_rows`` (pf5/discover.py:382-398). ``select = (sel_fit_rows, sel_rows)``: the ridge is chosen with the covariance of
    sel_fit_rows on the records sel_rows of the same view (development-training fit, development-validation choice);
    ``reg_fixed``: a ridge already chosen that way; otherwise 1e-6. Bench extension (same arithmetic): ``values`` /
    ``masks`` give the observed frame-0 values (hidden entries are never read) and the masks of ``rows`` explicitly, for the
    target-free predictors; by default they come from ``d`` as in the campaign."""
    shape = d["traj"].shape[2:]
    check_disjoint(d, fit_rows, "covariance fit")
    cov, rank = cov_model(d, fit_rows)
    sel, reg = None, (1e-6 if reg_fixed is None else float(reg_fixed))
    if select is not None and reg_fixed is None:
        check_disjoint(d, select[0], "covariance ridge fit")
        check_disjoint(d, select[1], "covariance ridge choice")
        cs, _ = cov_model(d, select[0])
        sm = view_masks(d, select[1], view)
        s0 = d["traj"][select[1], 0].astype(np.float64)
        sel = cs.select_reg(((s0[n].reshape(shape), sm[n].reshape(shape)) for n in range(len(s0))), regs)
        reg = sel["reg"]
    m = view_masks(d, rows, view) if masks is None else np.asarray(masks, dtype=bool)
    u0 = d["traj"][rows, 0].astype(np.float64) if values is None else np.asarray(values, dtype=np.float64)
    out = np.stack([cov.predict(u0[n].ravel()[m[n].ravel()], m[n].reshape(shape), reg=reg).reshape(shape) for n in range(len(m))])
    return out, m, {"reg": reg, "selection": sel, "rank": rank}


__all__ = ["BOUNDARY", "CAMPAIGN_CONFIG", "COV_REGS", "DT", "FAMILIES", "FAMILIES_2D", "KSF", "LABEL_VIEW", "PAPER_SUPP", "VIEWS",
           "VIEW_LABEL", "check_disjoint", "cov_init", "cov_model", "dev_split", "load2d", "load_family", "load_ks", "paper_view_masks",
           "select_cov_reg", "view_config", "view_masks"]
