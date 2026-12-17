"""Stored RINO artefacts (component M07): file layouts, loaders of the stored dictionaries and coefficient maps, readers of the
per-record results, the V2 static loader and the replay of the campaign evaluation loop (receipt R08, class T2).

Layouts (read only; nothing here writes into a campaign root):
  rev_rino_v1  <REB_ROOT>/results/rev_rino_v1/<dataset>/   (reb/rino.py:497-644)
    dictionary_s<seed>_w<omega0:g>.pt   {"atoms": [state dicts of make_atom(2, 100, 2, omega0, .)], "hist", "rng", "recipe", "seed"}
                                        (grow_dictionary, reb/rino.py:176; stored: s1101 w20 128 atoms, s1101 w35 512, s1102 / s1103 w20 64)
    final/<dataset>__RINO__<proto>__s<seed>.pt   {"model" (CoefficientMap state), "am", "asd", "gm", "gs", "recipe", "dictionary" (file
                                        name), "history", "params"} (reb/rino.py:629-632)
    final/per_record_<tid>.csv.gz       columns task, view, noise, sample_id, regime, rel_l2; 30 blocks x 1,800 test records
                                        (reb/rino.py:618, 627-628; reb/common.py:99-111: csv floats as repr)
  x5B          <REX_ROOT>/results/stageA_rino/   (rex/rino_qual.py:1548-1599, 1844-1987)
    d2/<dataset>/<tag>/final/dictionary_<candidate>_s<seed>.pt   {"atoms", "atom_log", "hist", "cfg", "seed", "lam", "N", "d", "seconds"}
    r4/<dataset>/<tag>/choice_d2.json, r6/<dataset>/<tag>/choice_v2.json   (the dictionary and the rank / ridge choices)
    x5b/<tag>/final/x5v2__<pde>__<ell>__RINO__<proto>__s<seed>.pt   as the v1 maps, "dictionary" = file record (path, bytes,
                                        mtime_utc, sha256) of the dictionary used (rex/rino_qual.py:1918-1920)
    x5b/<tag>/final/per_record_<tid>.csv.gz   the rev_rino_v1 columns (rex/rino_qual.py:1977; floats written as repr(float))
    x5b/<tag>/final/reuse_<tid>.json    a configuration identical to rev_rino_v1 R1 was not rerun (rex/rino_qual.py:1899-1904)

Rules
  * Files are loaded with ``torch.load(weights_only=True)`` by default (tensors, dicts, lists and numbers only); the SHA-256
    of every file read is recorded. The rev_rino_v1 digests of the evidence audit (rex/rino_qual.py:81-186; the dictionaries,
    the 24 maps and the 24 per-record files) are in :data:`AUDITED_V1_DIGESTS`.
  * Replays use the stored dictionaries and maps (no regrowth), the supplied values only (observed_only), the campaign batch
    structure (projection 128, decoding 512) and the campaign scorer (reb/common.py per_record_rel_l2, float64): receipt R08
    gates them at class T2 (<= 1e-6 absolute per record) and records whether they are bitwise identical.
  * Readers refuse unknown layouts (header, run id, view, noise level, regime, repeated keys, incomplete blocks) and keep every
    non-finite value (status failed): nothing is dropped and denominators never change.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import rino as R
from .inputs import BenchContractError
from .noise import read_noise_scale, rino_noise_draws
from .records import PerRecordTable

PER_RECORD_COLUMNS = ("task", "view", "noise", "sample_id", "regime", "rel_l2")      # reb/rino.py:628; rex/rino_qual.py:1977
NOISE_STRINGS = {"0.01": 0.01, "0.05": 0.05}                                         # repr(float) of reb/rino.py:36
V2_REGIMES = ("low", "medium", "high")                                               # pdeobs.revision.data.V2_REGIMES
V1_DIR = "rev_rino_v1"
X5B_STUDY = "stageA_rino"
ALL_VIEWS = tuple(R.TEST_VIEWS) + tuple(R.JITTER_VIEWS)
BLOCK_LABELS = ALL_VIEWS + tuple("%s__noise%s" % (v, lev) for v in R.TEST_VIEWS for lev in R.NOISE_LEVELS)   # the 30 blocks (rino30 labels)

_V1_RE = r"^(poisson_rough|darcy_rough)__RINO__(U256|C256|L256|MXR3_K256)__s(\d+)$"                     # reb/rino.py:600
_X5B_RE = r"^x5v2__(poisson|darcy)__(ell009|ell0025)__RINO__(U256|C256|L256|MXR3_K256)__s(\d+)$"        # rex/rino_qual.py:1839-1841

# sha256 of the rev_rino_v1 files as hashed by the evidence audit (verbatim from rex/rino_qual.py:92-95, 100-111, 124-135, 142-145,
# 150-161, 174-185; the audit tables audit-20261108/artifact_inventory.csv:12-51 and tables/result_file_digests.tsv:475-538)
AUDITED_V1_DIGESTS = {
    "darcy_rough/dictionary_s1101_w20.pt": "734cd7a3768a0bb965357cbd342758886ed930381ea0840682b5e39c76d1b669",
    "darcy_rough/dictionary_s1101_w35.pt": "52e3aa59347de52b64eafb3ff1e5e038ba70e539f3b1d9873286834a6d096619",
    "darcy_rough/dictionary_s1102_w20.pt": "82191293f482a1546009a4a84813753e45e5384ad80b2e4ca90df4270aafa664",
    "darcy_rough/dictionary_s1103_w20.pt": "1afb609bbb97891df8aa3be290efa93b9d61976e168b1200e03adec0852a1103",
    "darcy_rough/final/darcy_rough__RINO__C256__s1101.pt": "2fe932ee9fa8413d30f07859eb992e078b47f3c3dc21cdf43d8e1ed7afb45823",
    "darcy_rough/final/darcy_rough__RINO__C256__s1102.pt": "a40ab6f9c37d77130e40c9ebbae4b84e4a307ea0ca3696720db4e2db5111fa7c",
    "darcy_rough/final/darcy_rough__RINO__C256__s1103.pt": "4fdfdb323c61ba81ceab6b70c20537fd996e86d6d52626ec50224b73c73b5abd",
    "darcy_rough/final/darcy_rough__RINO__L256__s1101.pt": "6c734e9ef25231a796bc630de6425702c66d7a4870953d102ebd2fd32dce68ba",
    "darcy_rough/final/darcy_rough__RINO__L256__s1102.pt": "77829624b02e375517c3f7aa28aa02130656da3a323dc3a2ed9c4fa9956af125",
    "darcy_rough/final/darcy_rough__RINO__L256__s1103.pt": "5fb0cedc3ef65ac3d83b63fc5e0dcc3b3507b37c87d9cebfbaa5c20e936835da",
    "darcy_rough/final/darcy_rough__RINO__MXR3_K256__s1101.pt": "6ba2862906d887dd2246423f305787c401a63a038408b9683347fbdb3e1e9544",
    "darcy_rough/final/darcy_rough__RINO__MXR3_K256__s1102.pt": "4365345042c0d421ff7b6cb2bb943c36556bd144dd99139215dc1600560f97db",
    "darcy_rough/final/darcy_rough__RINO__MXR3_K256__s1103.pt": "3676f723cfe0b3a6350e58991d2c9135aea0d34d27fdedf1e2877806144b5bc7",
    "darcy_rough/final/darcy_rough__RINO__U256__s1101.pt": "86db6b2233df2f9c3833f83e6b3f8e32b93927bfe266bb31cbccc254490e60ca",
    "darcy_rough/final/darcy_rough__RINO__U256__s1102.pt": "3a43cbc07f02453ee6a6172ed24fcf5865f8b268b4a132d3f00bb9a814e55403",
    "darcy_rough/final/darcy_rough__RINO__U256__s1103.pt": "b9cb47a6806111cec3ca5efaf23eb5904dde63c6e7acacf3648064c5cf1130e0",
    "darcy_rough/final/per_record_darcy_rough__RINO__C256__s1101.csv.gz": "75f67c7ac82726b3754bf68e9f27705200bfc9d163bf47d9f177fdf80d9271d9",
    "darcy_rough/final/per_record_darcy_rough__RINO__C256__s1102.csv.gz": "e6b2d8dd6903317a833b41bf457287c9bff049876ef9441a1f1f230eba756730",
    "darcy_rough/final/per_record_darcy_rough__RINO__C256__s1103.csv.gz": "9fb2388c5083cb49f3cefad7edcf7708bfa4e7946dc295344f86f9c70742f360",
    "darcy_rough/final/per_record_darcy_rough__RINO__L256__s1101.csv.gz": "2749f1c60e6a76a211d57506bc9e65d2f5498b2521660247780673e6da2a02e2",
    "darcy_rough/final/per_record_darcy_rough__RINO__L256__s1102.csv.gz": "f82ca407320df7f6d2b275c60b191184a04add6144db62fd81e318f61ff43a70",
    "darcy_rough/final/per_record_darcy_rough__RINO__L256__s1103.csv.gz": "90ffff8eed3d983453e1886c839b7904a998f71a0db9ee53a1785d20da27c916",
    "darcy_rough/final/per_record_darcy_rough__RINO__MXR3_K256__s1101.csv.gz": "90b591be0f005dfb98edf17fff544b088e8a042aa75532b952b0122b027e7cdd",
    "darcy_rough/final/per_record_darcy_rough__RINO__MXR3_K256__s1102.csv.gz": "b3427af775cd4765ec23a09f4df40fc9b0eafdfa725b24caf2c517af5c77b263",
    "darcy_rough/final/per_record_darcy_rough__RINO__MXR3_K256__s1103.csv.gz": "854b71551757c1ab305948a74a12f38117a109198bb3a4000f8ea8859fc794ab",
    "darcy_rough/final/per_record_darcy_rough__RINO__U256__s1101.csv.gz": "90c47cf46674ded8601f99df32420428d6fafb580849b1d5b54cf761d74b9d35",
    "darcy_rough/final/per_record_darcy_rough__RINO__U256__s1102.csv.gz": "10040c220bf20df095b23e2f184af3cfcc21ae712a611ceac8fe9a7a9fcd284c",
    "darcy_rough/final/per_record_darcy_rough__RINO__U256__s1103.csv.gz": "ad544443106044319a4657bd2658cf73551182bc3fd8b84d1fb063866f56d1db",
    "poisson_rough/dictionary_s1101_w20.pt": "8e19845e9ba0cd343df2d364e5874603f1f19c4af1d7323448d5fe5a8c829c90",
    "poisson_rough/dictionary_s1101_w35.pt": "569c9724a24a0768dedf1d1da7d74a6f50fb3fe503d496a62c94f01b35119e67",
    "poisson_rough/dictionary_s1102_w20.pt": "4dd54415682df534ef3f60d1ef86506e2010718a06c724356ce5609125e03b0a",
    "poisson_rough/dictionary_s1103_w20.pt": "6fca3e93766b0f26e89fb256585c7dc9c5bb42bb84b51e356b526900ed48a372",
    "poisson_rough/final/poisson_rough__RINO__C256__s1101.pt": "da12b7c5862038a1a18826bfa4692eab231cc59bfe3f51a12657b80457555f96",
    "poisson_rough/final/poisson_rough__RINO__C256__s1102.pt": "07b66dab199992355cd2443ed26a90f80b9beef430b26ecf404232da77bba7aa",
    "poisson_rough/final/poisson_rough__RINO__C256__s1103.pt": "72bb961b59d44081615971f0d6d912b2058383482a468f74d406e53a92ea6d70",
    "poisson_rough/final/poisson_rough__RINO__L256__s1101.pt": "fc4d7e2443a0172f1971542cdf3fded9e55f27f1201ec4a39feb00ba275daaf7",
    "poisson_rough/final/poisson_rough__RINO__L256__s1102.pt": "c620671f5c36150a24815642df1266cdfe15981d2b6a21703f412eb470451239",
    "poisson_rough/final/poisson_rough__RINO__L256__s1103.pt": "f5366d3abee7214f0370dc76c018c43c4a202821d9c7a6043bbfc2a29de83502",
    "poisson_rough/final/poisson_rough__RINO__MXR3_K256__s1101.pt": "9ff45b38e605250ab7e3e3dab8dde456c03b5b38401fa36f583e490b78cc5808",
    "poisson_rough/final/poisson_rough__RINO__MXR3_K256__s1102.pt": "27dbc5d251797a1f5b2e98eb9e9e29d6de46cd5d0b8a45a2bfbdd08a4c5fb04b",
    "poisson_rough/final/poisson_rough__RINO__MXR3_K256__s1103.pt": "7e0ebbc6957cf21eb73f04dc43af5544ee8777e45351a290b253a456bd0c175d",
    "poisson_rough/final/poisson_rough__RINO__U256__s1101.pt": "70be54a9697ad8cbc0f359f8f928f10692cd9526b27215d34cdf363299bfb679",
    "poisson_rough/final/poisson_rough__RINO__U256__s1102.pt": "47efc8767c1603311d752972c396a166ea266ff959c0212a63413bdb44d6127b",
    "poisson_rough/final/poisson_rough__RINO__U256__s1103.pt": "ecf2d2a9fc61bbb4bc8f7b95472f163fda2bf81c78a50be8d07a7aea00c26d56",
    "poisson_rough/final/per_record_poisson_rough__RINO__C256__s1101.csv.gz": "1f1d31597daf223f71d0d9e1e999265b6f69cb658eab887aec141ecf6498cf12",
    "poisson_rough/final/per_record_poisson_rough__RINO__C256__s1102.csv.gz": "9f5e6e41bfdcdcf80145c46113eb6ac091835f7990a06fbdb133922b2e322f1d",
    "poisson_rough/final/per_record_poisson_rough__RINO__C256__s1103.csv.gz": "faf0293313f464f3aa4c2956a309485fdaa22ac2e6ef0a6605eb6570e4309e87",
    "poisson_rough/final/per_record_poisson_rough__RINO__L256__s1101.csv.gz": "40b94aac581807cbf88fc16f312e015590ae0cc176003c5d35f221348bed0e80",
    "poisson_rough/final/per_record_poisson_rough__RINO__L256__s1102.csv.gz": "05d4ecc184cb39b560da29ae48639341f872c365bb285b5c47ed135ac0483f05",
    "poisson_rough/final/per_record_poisson_rough__RINO__L256__s1103.csv.gz": "9d9b089f917875be1bfbe710252bc8e641b286907b3476e7f00506766e6af121",
    "poisson_rough/final/per_record_poisson_rough__RINO__MXR3_K256__s1101.csv.gz": "fa10d31f859d48908cdeca7b3e5a3b37024d30d14f0e4fbba933afda6ac9c4e6",
    "poisson_rough/final/per_record_poisson_rough__RINO__MXR3_K256__s1102.csv.gz": "ddd169357c095d77ad422adc1bd531221bfc88d86f987d2a9508a0eaef0b309d",
    "poisson_rough/final/per_record_poisson_rough__RINO__MXR3_K256__s1103.csv.gz": "f0fa1e1418184facadd7aa6aa3c5410c81214439385c83eac4e8db3a9be803c1",
    "poisson_rough/final/per_record_poisson_rough__RINO__U256__s1101.csv.gz": "e8b5189fbba492100cc97fb415fd1a4a189448b1a26e61de25df6ccd584bf2f6",
    "poisson_rough/final/per_record_poisson_rough__RINO__U256__s1102.csv.gz": "ecee1388c00fd71cbf10c33feacb43a27f822b8d7d2faf2515693d9d09265ffe",
    "poisson_rough/final/per_record_poisson_rough__RINO__U256__s1103.csv.gz": "cf1cf40e46f27035804a8b711a7f985ee986de87e80f36c43154e0b9f8ea72d1",
}


# ---------------------------------------------------------------------------------------------------------------- files
def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def file_record(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    return {"path": str(p), "name": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p)}


def torch_load(path: str | Path, *, weights_only: bool = True) -> tuple[Any, dict[str, Any]]:
    """(object, file record) of a torch file, on the CPU. ``weights_only=True`` (default) admits tensors, dicts, lists and numbers
    only; pass False only for a file whose origin you trust (the campaign used False; the tensors are the same)."""
    import torch
    rec = file_record(path)
    return torch.load(str(path), map_location="cpu", weights_only=weights_only), rec


def verify_audited(results_root: str | Path, keys: Iterable[str] | None = None) -> dict[str, Any]:
    """T0 identity of the stored rev_rino_v1 files against the audit digests (AUDITED_V1_DIGESTS); ``results_root`` holds rev_rino_v1/."""
    root = Path(results_root) / V1_DIR
    out: dict[str, Any] = {"matched": [], "mismatched": [], "missing": []}
    for rel in sorted(keys if keys is not None else AUDITED_V1_DIGESTS):
        f = root / rel
        if rel not in AUDITED_V1_DIGESTS:
            raise KeyError("%s has no audit digest" % rel)
        if not f.is_file():
            out["missing"].append(rel)
        elif sha256_file(f) == AUDITED_V1_DIGESTS[rel]:
            out["matched"].append(rel)
        else:
            out["mismatched"].append(rel)
    out["all_match"] = not out["mismatched"] and not out["missing"]
    return out


def task_info(task: str) -> dict[str, Any]:
    """Labels of a stored RINO run id: rev_rino_v1 '<dataset>__RINO__<proto>__s<seed>' (cohort rev, rino_v1) or x5B
    'x5v2__<pde>__<ell>__RINO__<proto>__s<seed>' (cohort x5, rino_v2). Any other id is refused."""
    import re
    m = re.match(_V1_RE, task)
    if m:
        ds, proto, seed, version = m.group(1), m.group(2), int(m.group(3)), "v1"
    else:
        m = re.match(_X5B_RE, task)
        if not m:
            raise ValueError("unknown RINO run id %r (neither rev_rino_v1 nor x5B)" % (task,))
        ds = {pe: k for k, pe in R.DATASETS_V2.items()}[(m.group(1), m.group(2))]
        proto, seed, version = m.group(3), int(m.group(4)), "v2"
    pde, ell = R.DATASETS_V2[ds]
    return {"task": task, "version": version, "dataset": ds, "dataset_key": R.DATASET_KEYS[ds], "pde": pde, "ell": ell, "setting": R.SETTING_KEY[ds],
            "protocol": proto, "seed": seed, "policy": ("mixture:%s" % proto) if proto.startswith("MXR") else ("specialist:%s" % proto),
            "cohort": R.COHORTS[version], "method": "rino_" + version}


# ---------------------------------------------------------------------------------------------------------------- dictionaries and maps
def load_dictionary(path: str | Path, q: int, *, device: str = "cpu", weights_only: bool = True):
    """(Dictionary of the first q stored atoms on the growth grid, info). Both stored layouts: the rev_rino_v1 grow_dictionary
    files (make_atom(2, 100, 2, omega0, 0) on grid_coords(128): reb/rino.py:523-532 load_basis) and the x5 d2_grow files (the
    file's cfg on grid_coords(sqrt(d)): rex/rino_qual.py:1530-1545). Dictionary.add is the arithmetic of atom_values
    (rex/rino_qual.py:1392-1397), so both give the campaign basis bit for bit; the atoms stay available for off-grid queries."""
    import torch
    p, rec = torch_load(path, weights_only=weights_only)
    if not isinstance(p, Mapping) or "atoms" not in p:
        raise BenchContractError("%s: not a RINO dictionary file (no atoms)" % path)
    if "cfg" in p and "d" in p:
        cfg = dict(p["cfg"])
        hidden, layers, omega0 = int(cfg["hidden"]), int(cfg["layers"]), float(cfg["omega0"])
        n = int(round(math.sqrt(int(p["d"]))))
        if n * n != int(p["d"]):
            raise BenchContractError("%s: d = %s is not an n x n grid" % (path, p["d"]))
        fmt = "d2_grow (rex/rino_qual.py:1479-1480)"
        meta = {"cfg": cfg, "seed": p.get("seed"), "lam": p.get("lam"), "N": p.get("N"), "d": int(p["d"])}
    elif "recipe" in p and "rng" in p:
        r = dict(p["recipe"])
        if int(r.get("hidden", 100)) != 100 or int(r.get("layers", 2)) != 2:
            raise BenchContractError("%s: a rev_rino_v1 dictionary has width 100 and 2 layers (reb/rino.py:529), the file says %s" % (path, r))
        hidden, layers, omega0, n = 100, 2, float(r["omega0"]), R.EVALUATED_GRID
        fmt, meta = "grow_dictionary (reb/rino.py:176)", {"recipe": r, "seed": p.get("seed")}
    else:
        raise BenchContractError("%s: unknown dictionary layout (keys %s)" % (path, sorted(p)))
    if len(p["atoms"]) < int(q):
        raise ValueError("%s holds %d atoms, fewer than %d" % (path, len(p["atoms"]), q))
    dic = R.Dictionary(R.grid_coords(n), device)
    with torch.random.fork_rng(devices=[]):          # make_atom's default nn.Linear init draws from the global generator
        for sd in p["atoms"][:int(q)]:
            a = R.make_atom(2, hidden, layers, omega0, 0).to(device)
            a.load_state_dict(sd)
            dic.add(a)
    info = dict({"file": rec, "format": fmt, "atoms_stored": len(p["atoms"]), "q": int(q), "grid": n, "hidden": hidden, "layers": layers,
                 "omega0": omega0}, **meta)
    return dic, info


def basis_from_d2_file(path: str | Path, q: int, device: str = "cpu", *, weights_only: bool = True):
    """The first q atoms of a d2_grow file on its grid, float64 (q, d) (rex/rino_qual.py:1530-1545, verbatim)."""
    import torch
    p, _ = torch_load(path, weights_only=weights_only)
    if len(p["atoms"]) < q:
        raise ValueError("%s holds %d atoms, fewer than %d" % (path, len(p["atoms"]), q))
    cfg = p["cfg"]
    n = int(round(math.sqrt(int(p["d"]))))
    ct = torch.as_tensor(R.grid_coords(n), dtype=torch.float32, device=device)
    rows = []
    for sd in p["atoms"][:q]:
        at = R.make_atom(2, cfg["hidden"], cfg["layers"], cfg["omega0"], 0).to(device)
        at.load_state_dict(sd)
        rows.append(R.atom_values(at, ct))
    return torch.stack(rows)


def load_map(path: str | Path, *, weights_only: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
    """(net, info) of a stored coefficient map: CoefficientMap(recipe atoms) with the stored state, eval mode, am / asd / gm / gs
    on the CPU (rex/rino_qual.py:393-405, 1941-1945)."""
    import torch
    p, rec = torch_load(path, weights_only=weights_only)
    q = int(p["recipe"]["atoms"])
    with torch.random.fork_rng(devices=[]):
        model = R.CoefficientMap(q)
    model.load_state_dict(p["model"])
    model.eval()
    net = {"model": model, "am": p["am"].cpu(), "asd": p["asd"].cpu(), "gm": p["gm"].cpu(), "gs": p["gs"].cpu()}
    return net, {"file": rec, "recipe": dict(p["recipe"]), "dictionary": p.get("dictionary"), "params": p.get("params")}


def _check_recipe(recipe: Mapping[str, Any], dinfo: Mapping[str, Any], what: str) -> None:
    got = (float(dinfo["omega0"]), int(dinfo["hidden"]), int(dinfo["layers"]))
    want = (float(recipe["omega0"]), int(recipe["hidden"]), int(recipe["layers"]))
    if got != want:
        raise BenchContractError("%s: the map recipe (omega0, hidden, layers) = %s, the dictionary file %s" % (what, want, got))


def _relocate(recorded: str, roots: Sequence[tuple[str, Path | None]]) -> Path:
    """The recorded absolute path if it exists here, else the same path below a given root (cut at '/<marker>/')."""
    p = Path(recorded)
    if p.is_file():
        return p
    posix = recorded.replace("\\", "/")
    for marker, root in roots:
        i = posix.find("/" + marker + "/")
        if root is not None and i >= 0:
            cand = Path(root) / posix[i + 1:]
            if cand.is_file():
                return cand
    raise FileNotFoundError("%s not found (searched below %s)" % (recorded, [str(r) for _, r in roots if r is not None]))


def stored_v1(results_root: str | Path, dataset: str, protocol: str, seed: int, *, weights_only: bool = True) -> R.RinoModel:
    """The stored rev_rino_v1 configuration (no regrowth): final/<tid>.pt and the first recipe-atoms of the dictionary file it
    names (reb/rino.py:595, 629-632). ``results_root`` holds rev_rino_v1/ (<REB_ROOT>/results)."""
    if dataset not in R.DATASETS_V1:
        raise ValueError("rev_rino_v1 covers %s only" % sorted(R.DATASETS_V1))
    base = Path(results_root) / V1_DIR / dataset
    tid = R.v1_tid(dataset, protocol, seed)
    net, minfo = load_map(base / "final" / (tid + ".pt"), weights_only=weights_only)
    rec = minfo["recipe"]
    expect = "dictionary_s%d_w%g.pt" % (seed, float(rec["omega0"]))          # reb/rino.py:517, 631
    if minfo["dictionary"] != expect:
        raise BenchContractError("%s names the dictionary %r, expected %r" % (tid, minfo["dictionary"], expect))
    dic, dinfo = load_dictionary(base / expect, int(rec["atoms"]), weights_only=weights_only)
    if not dinfo["format"].startswith("grow_dictionary"):
        raise BenchContractError("%s: %s is not a rev_rino_v1 dictionary file" % (tid, expect))
    _check_recipe(rec, dinfo, tid)
    audit = {k: (AUDITED_V1_DIGESTS.get(k) == v["sha256"]) if k in AUDITED_V1_DIGESTS else None
             for k, v in (("%s/final/%s.pt" % (dataset, tid), minfo["file"]), ("%s/%s" % (dataset, expect), dinfo["file"]))}
    pde, _ = R.DATASETS_V1[dataset]
    prov = {"map": minfo["file"], "dictionary": dinfo["file"], "dictionary_format": dinfo["format"], "audit_match": audit, "params": minfo["params"]}
    return R.RinoModel(basis=dic.basis, net=net, recipe=rec, version="v1", pde=pde, dataset=dataset, protocol=protocol, seed=seed, run_id=tid,
                       dictionary=dic, stored=True, provenance=prov)


def stored_x5b(rex_results: str | Path, dataset: str, protocol: str, seed: int, *, tag: str = "v2", reb_results: str | Path | None = None,
               weights_only: bool = True) -> R.RinoModel:
    """The stored x5B configuration: x5b/<tag>/final/<tid>.pt and the dictionary file recorded in it (path + sha256; the path is
    relocated below ``rex_results`` (stageA_rino/...) or ``reb_results`` (rev_rino_v1/... for v1_stored) when the absolute path
    does not exist here). A reuse note (identical to rev_rino_v1 R1) is refused: load stored_v1 instead."""
    fin = Path(rex_results) / X5B_STUDY / "x5b" / tag / "final"
    tid = R.x5b_tid(dataset, protocol, seed)
    if (fin / ("reuse_%s.json" % tid)).exists():
        raise BenchContractError("%s: x5b wrote a reuse note (identical to rev_rino_v1 R1); use stored_v1(...)" % tid)
    net, minfo = load_map(fin / (tid + ".pt"), weights_only=weights_only)
    rec = minfo["recipe"]
    drec = minfo["dictionary"]
    if not isinstance(drec, Mapping) or not drec.get("path") or not drec.get("sha256"):
        raise BenchContractError("%s: the map does not record its dictionary file (path + sha256)" % tid)
    path = _relocate(str(drec["path"]), (("stageA_rino", Path(rex_results)), (V1_DIR, None if reb_results is None else Path(reb_results))))
    dic, dinfo = load_dictionary(path, int(rec["atoms"]), weights_only=weights_only)
    if dinfo["file"]["sha256"] != drec["sha256"]:
        raise BenchContractError("%s: %s changed after the map was trained (sha256 %s, recorded %s)"
                                 % (tid, path, dinfo["file"]["sha256"], drec["sha256"]))
    _check_recipe(rec, dinfo, tid)
    cand = str(rec.get("dictionary", "")).split(":", 1)[-1]
    if cand and cand != "v1_stored" and not Path(path).name.startswith("dictionary_%s_s%d" % (cand, seed)):
        raise BenchContractError("%s: recipe dictionary %r but the file is %s" % (tid, rec.get("dictionary"), Path(path).name))
    pde, _ = R.DATASETS_V2[dataset]
    prov = {"map": minfo["file"], "dictionary": dinfo["file"], "dictionary_format": dinfo["format"], "x5b_tag": tag, "candidate": cand or None,
            "params": minfo["params"]}
    return R.RinoModel(basis=dic.basis, net=net, recipe=rec, version="v2", pde=pde, dataset=dataset, protocol=protocol, seed=seed, run_id=tid,
                       dictionary=dic, stored=True, provenance=prov)


def read_v2_choice(rex_results: str | Path, dataset: str, *, tag: str = "v2", dict_tag: str = "v2") -> dict[str, Any]:
    """The frozen v2 choices of one dataset: choice_d2.json (dictionary candidate; rex/rino_qual.py:1747-1750) and the r6
    choice_v2.json (rank / ridge; rex/rino_qual.py:1251-1258), with their sha256 (x5b_recipe, rex/rino_qual.py:1855-1868)."""
    base = Path(rex_results) / X5B_STUDY
    pd2, pr6 = base / "r4" / dataset / dict_tag / "choice_d2.json", base / "r6" / dataset / tag / "choice_v2.json"
    d2 = json.loads(pd2.read_text(encoding="utf-8"))
    r6 = json.loads(pr6.read_text(encoding="utf-8"))
    rc = r6.get("chosen_recipe")
    cand = d2.get("chosen")
    same = bool(rc) and dataset in R.DATASETS_V1 and cand == "v1_stored" and int(rc["atoms"]) == R.RECIPES_V1["R1"].atoms and \
        float(rc["lam"]) == R.RECIPES_V1["R1"].lam
    return {"dataset": dataset, "candidate": cand, "candidate_config": d2.get("config"), "floors_q64": d2.get("floors_q64"),
            "r6_chosen": r6.get("chosen"), "recipe": rc, "identical_to_rev_rino_v1_R1": same,
            "files": {"choice_d2": file_record(pd2), "choice_r6": file_record(pr6)}, "selection_data": "validation only"}


# ---------------------------------------------------------------------------------------------------------------- per-record results
def _value(text: str) -> float:
    s = text.strip()
    return float("nan") if s == "" else float(s)


def read_per_record(path: str | Path, *, require_complete: bool = True, expect_records: int | None = None) -> PerRecordTable:
    """One stored per-record file ``per_record_<tid>.csv.gz`` of rev_rino_v1 or x5B as a PerRecordTable: run_id = tid, cohort
    rev / x5, method rino_v1 / rino_v2, method_status labelled_adaptation, permissions (P-STAT, P-FULLFIELD-TRAIN), policy, seed,
    dataset key, view label '<view>' or '<view>__noise<level>' (rino30 labels), metric rel_l2. Refuses an unknown header, a run id
    of another layout, a row of another run, an unknown view / noise level / regime, a repeated (view, record) and, with
    require_complete, a missing block or blocks with different records. Non-finite values are kept (status failed)."""
    p = Path(path)
    name = p.name
    if not (name.startswith("per_record_") and name.endswith(".csv.gz")):
        raise ValueError("%s: not a RINO per-record file name (per_record_<tid>.csv.gz)" % p)
    task = name[len("per_record_"):-len(".csv.gz")]
    info = task_info(task)
    lab = R.labels(info["version"], stored=True, dataset=info["dataset_key"])
    t = PerRecordTable(source={"path": str(p), "layout": "RINO per-record csv.gz (%s)" % ", ".join(PER_RECORD_COLUMNS), "run": info, "labels": lab})
    blocks: dict[str, set] = {}
    seen: set = set()
    n_nonfinite = 0
    with gzip.open(p, "rt", encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        header = next(rd, None)
        if header is None or tuple(header) != PER_RECORD_COLUMNS:
            raise ValueError("%s: unknown layout (header %s, expected %s)" % (p, header, list(PER_RECORD_COLUMNS)))
        for line, row in enumerate(rd, start=2):
            if len(row) != len(PER_RECORD_COLUMNS):
                raise ValueError("%s:%d: %d fields, expected %d" % (p, line, len(row), len(PER_RECORD_COLUMNS)))
            task_r, view, noise, sid, regime, value = row
            if task_r != task:
                raise ValueError("%s:%d: task %r in the file of %r" % (p, line, task_r, task))
            if view not in ALL_VIEWS:
                raise ValueError("%s:%d: unknown view %r" % (p, line, view))
            nz = noise.strip()
            if nz:
                if nz not in NOISE_STRINGS or view not in R.TEST_VIEWS:
                    raise ValueError("%s:%d: noise %r on view %r is not a RINO block" % (p, line, nz, view))
                label = "%s__noise%s" % (view, nz)
            else:
                label = view
            if not sid:
                raise ValueError("%s:%d: empty sample id" % (p, line))
            if regime not in V2_REGIMES:
                raise ValueError("%s:%d: unknown regime %r" % (p, line, regime))
            if (label, sid) in seen:
                raise ValueError("%s:%d: repeated record %s in block %s" % (p, line, sid, label))
            seen.add((label, sid))
            blocks.setdefault(label, set()).add(sid)
            v = _value(value)
            n_nonfinite += 0 if math.isfinite(v) else 1
            t.add(run_id=task, cohort=info["cohort"], method=info["method"], method_status=R.METHOD_STATUS, policy=info["policy"], seed=info["seed"],
                  dataset=info["dataset_key"], part="test", view=label, sample_id=sid, regime=regime, metric="rel_l2", value=v,
                  permissions=R.PERMISSIONS)
    missing = [b for b in BLOCK_LABELS if b not in blocks]
    ref = blocks.get(BLOCK_LABELS[0], set())
    unequal = sorted(b for b, s in blocks.items() if s != ref)
    counts = {b: len(s) for b, s in blocks.items()}
    complete = not missing and not unequal and (expect_records is None or all(c == int(expect_records) for c in counts.values()))
    t.source.update(blocks=len(blocks), missing_blocks=missing, unequal_blocks=unequal, records_per_block=sorted(set(counts.values())),
                    n_rows=len(t), n_nonfinite=n_nonfinite, complete=complete, sha256=sha256_file(p))
    if require_complete and not complete:
        raise ValueError("%s: incomplete (missing blocks %s, blocks with other records %s, counts %s)"
                         % (p, missing, unequal, sorted(set(counts.values()))))
    return t


def _concat(tables: Sequence[PerRecordTable], source: Mapping[str, Any]) -> PerRecordTable:
    return PerRecordTable(rows=[r for t in tables for r in t.rows], source=dict(source, files=[t.source.get("path") for t in tables]))


def read_v1_results(results_root: str | Path, *, datasets: Sequence[str] | None = None, protocols: Sequence[str] = R.TRAIN_PROTOCOLS,
                    seeds: Sequence[int] = R.FORMAL_SEEDS, require_complete: bool = True) -> PerRecordTable:
    """The rev_rino_v1 per-record files (<results_root>/rev_rino_v1/<dataset>/final/per_record_<tid>.csv.gz; 2 x 4 x 3 = 24); a
    missing file raises (all 24 configurations are complete). Files of another name in final/ are listed, never read."""
    root = Path(results_root) / V1_DIR
    tables, extra = [], []
    for ds in (datasets or tuple(R.DATASETS_V1)):
        want = set()
        for proto in protocols:
            for seed in seeds:
                tid = R.v1_tid(ds, proto, seed)
                f = root / ds / "final" / ("per_record_%s.csv.gz" % tid)
                if not f.is_file():
                    raise FileNotFoundError("%s missing" % f)
                want.add(f.name)
                tables.append(read_per_record(f, require_complete=require_complete))
        extra += [str(f) for f in sorted((root / ds / "final").glob("per_record_*.csv.gz")) if f.name not in want]
    return _concat(tables, {"layout": "rev_rino_v1", "root": str(root), "cohort": "rev", "unread_files": extra})


def read_x5b_results(rex_results: str | Path, *, tag: str = "v2", datasets: Sequence[str] | None = None, protocols: Sequence[str] = R.X5B_PROTOCOLS,
                     seeds: Sequence[int] = R.FORMAL_SEEDS, require_complete: bool = True) -> PerRecordTable:
    """The x5B per-record files present under <rex_results>/stageA_rino/x5b/<tag>/final/; ``source`` lists the configurations with a
    reuse note (identical to rev_rino_v1 R1: read those from rev_rino_v1) and the missing ones (never invented)."""
    fin = Path(rex_results) / X5B_STUDY / "x5b" / tag / "final"
    tables, present, reuse, missing = [], [], [], []
    for ds in (datasets or tuple(R.DATASETS_V2)):
        for proto in protocols:
            for seed in seeds:
                tid = R.x5b_tid(ds, proto, seed)
                f = fin / ("per_record_%s.csv.gz" % tid)
                if f.is_file():
                    tables.append(read_per_record(f, require_complete=require_complete))
                    present.append(tid)
                elif (fin / ("reuse_%s.json" % tid)).is_file():
                    reuse.append(tid)
                else:
                    missing.append(tid)
    return _concat(tables, {"layout": "x5B", "root": str(fin), "cohort": "x5", "present": present, "reuse_notes": reuse, "missing": missing})


def write_per_record(path: str | Path, replay: Mapping[str, Any]) -> int:
    """A replay in the campaign per-record layout (reb/common.py:99-111: csv, floats as repr; clean rows [tid, view, '', id,
    regime, e], noise rows [tid, view, level, id, regime, e], reb/rino.py:618, 627). Write-once."""
    p = Path(path)
    if p.exists():
        raise FileExistsError("refusing to overwrite %s" % p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp-%d" % os.getpid())
    n = 0
    with gzip.open(tmp, "wt", encoding="utf-8", newline="", compresslevel=5) as f:
        w = csv.writer(f)
        w.writerow(PER_RECORD_COLUMNS)
        for label, vals in replay["blocks"].items():
            view, lev = replay["block_keys"][label]
            for sid, reg, e in zip(replay["ids"], replay["regimes"], vals):
                w.writerow([replay["run_id"], view, lev, sid, reg, float(e)])
                n += 1
    os.replace(tmp, p)
    return n


# ---------------------------------------------------------------------------------------------------------------- data
def load_v2_static(store: str | Path, dataset: str, splits: Sequence[str] = ("train", "validation"), *,
                   counts: Mapping[str, int] = R.STATIC_COUNTS) -> tuple[dict[str, Any], dict[str, Any]]:
    """Splits of one V2 static slice exactly as reb.rino.load_slice builds them (last trajectory element, float32 (N, n * n),
    ordered by sample id, the same count checks) without reading other splits' values (rex/rino_qual.py:310-334, verbatim but
    for the explicit ``store``: the directory holding v2_<pde>_<ell>_ref128/). A test split is read for evaluation only."""
    import h5py
    pde, ell = R.DATASETS_V2[dataset]
    st = Path(store) / ("v2_%s_%s_ref128" % (pde, ell))
    files = sorted(st.rglob("*.h5"))
    rows: dict[str, list] = {s: [] for s in splits}
    for p in files:
        with h5py.File(p, "r") as f:
            md = [json.loads(x.decode() if isinstance(x, bytes) else x) for x in f["metadata"][()]]
            t = f["trajectory"]
            for k, m in enumerate(md):
                s = m.get("split")
                if s in rows:
                    rows[s].append((str(m["sample_id"]), str(m["parent_id"]), str(m["regime"]), np.asarray(t[k][-1], dtype=np.float32).ravel()))
    data = {}
    for s, r in rows.items():
        r.sort(key=lambda x: x[0])
        data[s] = {"ids": [x[0] for x in r], "parents": [x[1] for x in r], "regimes": [x[2] for x in r], "X": np.stack([x[3] for x in r])}
        if len(r) != counts.get(s, len(r)):
            raise RuntimeError("slice %s %s: %d %s records, expected %d" % (pde, ell, len(r), s, counts[s]))
    return data, {"store": str(st), "parts": len(files), "splits_read": list(splits)}


def s_train_of(noise_root: str | Path, pde: str, ell: str) -> dict[str, Any]:
    """The frozen s_train record <noise_root>/config/v2_noise_scale/v2_<pde>_<ell>_ref128.json that the RINO noise blocks used
    (reb/rino.py:590; rex/rino_qual.py:1949), with its file sha256 (bench.noise.read_noise_scale)."""
    return read_noise_scale(noise_root, "v2_%s_%s_ref128" % (pde, ell))


def field_arrays(records) -> dict[str, Any]:
    """{X (N, n * n) float32, ids, parents, regimes} of a bench record set of a SELECTION population (train / validation /
    dev_*): the complete fields RINO fits on (train: P-FULLFIELD-TRAIN) or the validation fields of a choice or a floor
    diagnostic. Evaluation populations are refused. Values: bench.inputs.targets (the stored float32 field of each record;
    for the V2 static slices the trajectory frame the campaign used, INFERRED from pdeobs.dataset: target = trajectory[target_step])."""
    from .data import check_selection_population
    from .inputs import targets
    check_selection_population(records.part)
    v = np.asarray(targets(records).values, dtype=np.float32)
    return {"X": v.reshape(len(v), -1), "ids": list(records.ids), "parents": list(records.parent_ids), "regimes": list(records.regimes),
            "grid": int(records.grid), "dataset": records.key, "part": records.part}


# ---------------------------------------------------------------------------------------------------------------- replay (receipt R08)
def _score_block(pred: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    fin = np.isfinite(pred).all(axis=1)
    if fin.all():
        return R.per_record_rel_l2(pred, target)[0], {"n": int(len(pred)), "n_nonfinite": 0}
    out = np.full(len(pred), np.nan)
    if fin.any():
        out[fin] = R.per_record_rel_l2(pred[fin], target[fin])[0]
    return out, {"n": int(len(pred)), "n_nonfinite": int((~fin).sum()),
                 "note": "non-finite predictions kept as NaN (the campaign scorer would have stopped the configuration)"}


def replay_config(model: R.RinoModel, test: Mapping[str, Any], *, s_train: float | None, views: Sequence[str] | None = None,
                  noise_views: Sequence[str] | None = None, levels: Sequence[float] = R.NOISE_LEVELS, pde: str | None = None) -> dict[str, Any]:
    """The evaluation loop of reb/rino.py:609-627 (step_final) and rex/rino_qual.py:1952-1974 (x5b test) for one stored
    configuration: clean blocks (TEST_VIEWS + JITTER_VIEWS by default), then ``noise_views`` x ``levels`` with the shared P7 draws
    added in float64 after the upcast; coefficients from the supplied values only; scores by per_record_rel_l2 against the float32
    targets. ``test``: {"ids", "parents", "regimes", "X" (N, n * n) float32} (load_v2_static). Off the 128 grid the default blocks
    are rino_views(pde, n) and every number is labelled new, not evaluated."""
    pde = pde or model.pde
    ids = [str(i) for i in test["ids"]]
    parents = [str(p) for p in test["parents"]]
    regimes = [str(g) for g in test["regimes"]]
    Xt = np.asarray(test["X"])
    if Xt.ndim != 2 or Xt.shape[0] != len(ids) or Xt.shape[1] != model.grid ** 2 or len(parents) != len(ids) or len(regimes) != len(ids):
        raise BenchContractError("test fields %s for %d ids do not fit the %d x %d model grid" % (Xt.shape, len(ids), model.grid, model.grid))
    if model.grid == R.EVALUATED_GRID:
        clean = (list(R.TEST_VIEWS) + list(R.JITTER_VIEWS)) if views is None else list(views)
        noisy = list(R.TEST_VIEWS) if noise_views is None else list(noise_views)
    else:
        vv = R.rino_views(pde, model.grid)
        clean = (vv["clean"] + vv["jitter"]) if views is None else list(views)
        noisy = list(vv["clean"]) if noise_views is None else list(noise_views)
    levels = [float(x) for x in levels]
    if noisy and levels and s_train is None:
        raise ValueError("noise blocks need the frozen s_train of the slice (s_train_of)")
    t0 = time.time()
    cells_view = {v: R.layout_cells(v, pde, parents, n=model.grid) for v in dict.fromkeys(clean + (noisy if levels else []))}
    blocks, status, keys = {}, {}, {}
    for v in clean:
        pred = model.predict_cells(Xt, cells_view[v])
        blocks[v], status[v] = _score_block(pred, Xt)
        keys[v] = (v, "")
    for v in (noisy if levels else []):
        cells = cells_view[v]
        for lev in levels:
            nz = rino_noise_draws(pde, ids, v, lev, s_train, [len(m) for m in cells])
            pred = model.predict_cells(Xt, cells, noise=nz)
            lab = "%s__noise%s" % (v, lev)
            blocks[lab], status[lab] = _score_block(pred, Xt)
            keys[lab] = (v, lev)
    return {"run_id": model.run_id, "ids": ids, "regimes": regimes, "blocks": blocks, "block_keys": keys, "status": status, "labels": model.labels(),
            "model": model.describe(), "pde": pde, "s_train": s_train, "seconds": round(time.time() - t0, 1),
            "loop": "reb/rino.py:609-627; rex/rino_qual.py:1952-1974", "scorer": "reb/common.py:114-134 (float64)"}


def replay_table(replay: Mapping[str, Any]) -> PerRecordTable:
    """A replay as a PerRecordTable with the labels of its model (source kind 'replay')."""
    lab = replay["labels"]
    try:
        info = task_info(str(replay.get("run_id")))
    except ValueError:
        info = {}
    t = PerRecordTable(source={"kind": "replay", "loop": replay["loop"], "labels": lab, "model": replay["model"]})
    fixed = {"run_id": replay.get("run_id"), "cohort": lab["cohort"], "method": lab["method"], "method_status": lab["method_status"],
             "policy": info.get("policy"), "seed": info.get("seed"), "dataset": lab.get("dataset"), "part": "test", "metric": "rel_l2",
             "permissions": tuple(lab["permissions"])}
    for label, vals in replay["blocks"].items():
        for sid, reg, v in zip(replay["ids"], replay["regimes"], vals):
            t.add(view=label, sample_id=sid, regime=reg, value=float(v), **fixed)
    return t


def compare_with_stored(replay: Mapping[str, Any], stored: PerRecordTable, *, tolerance: float = R.T2_TOLERANCE) -> dict[str, Any]:
    """Receipt R08 comparison (class T2): for every replayed block the same records as the stored block (no missing, extra or
    repeated id), the same non-finite records, and max |replayed - stored| <= tolerance (1e-6 absolute). Reports per block the
    maximum difference, the block-mean shift and whether the values are bitwise identical."""
    ids = list(replay["ids"])
    idset = set(ids)
    run = replay.get("run_id")
    rows = [r for r in stored.rows if run is None or r["run_id"] == run]
    out: dict[str, Any] = {"receipt": R.RECEIPT, "class": "T2", "tolerance": float(tolerance), "run_id": run, "blocks": {}}
    ok_all, bit_all, max_all, shift_all = True, True, 0.0, 0.0
    for label, vals in replay["blocks"].items():
        sv: dict[str, float] = {}
        dup = 0
        for r in rows:
            if r["view"] != label:
                continue
            if r["sample_id"] in sv:
                dup += 1
            sv[r["sample_id"]] = r["value"]
        missing = [i for i in ids if i not in sv]
        extra = sorted(set(sv) - idset)
        a = np.asarray(vals, dtype=np.float64)
        s = np.asarray([sv.get(i, np.nan) for i in ids], dtype=np.float64)
        fa, fs = np.isfinite(a), np.isfinite(s)
        both = fa & fs
        d = np.abs(a[both] - s[both])
        maxd = float(d.max()) if d.size else 0.0
        shift = float(abs(a[both].mean() - s[both].mean())) if both.any() else 0.0
        ok = not missing and not extra and not dup and bool(np.array_equal(fa, fs)) and maxd <= tolerance
        bit = ok and bool(np.array_equal(a[both], s[both]))
        nf_stored = int(sum(1 for i in ids if i in sv and not math.isfinite(sv[i])))
        out["blocks"][label] = {"n": len(ids), "missing": len(missing), "extra": len(extra), "duplicates": dup, "nonfinite_replayed": int((~fa).sum()),
                                "nonfinite_stored": nf_stored, "max_abs_diff": maxd, "mean_shift": shift, "bitwise": bit, "pass": ok}
        ok_all, bit_all = ok_all and ok, bit_all and bit
        max_all, shift_all = max(max_all, maxd), max(shift_all, shift)
    out.update({"pass": ok_all and bool(out["blocks"]), "bitwise": bit_all and bool(out["blocks"]), "max_abs_diff": max_all,
                "max_mean_shift": shift_all, "blocks_compared": len(out["blocks"])})
    return out


def r08_plan(v1_ids: Sequence[str], x5b_ids: Sequence[str], *, n_full: Mapping[str, int] | None = None) -> dict[str, Any]:
    """A proposal of the R08 sample chosen by identity before any replay (API design 3.8): per cohort, the run ids in sha256 order;
    the first n_full (default 3 rev + 3 x5) are replayed on all 30 blocks, every other one on the block first in sha256('<run>|<block>')
    order. Freeze the plan (bench.freeze, kind replay_plan) before the run."""
    n_full = {"rev": 3, "x5": 3} if n_full is None else dict(n_full)

    def h(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
    plan: dict[str, Any] = {"receipt": R.RECEIPT, "class": "T2", "tolerance": R.T2_TOLERANCE, "full": [], "one_block": [],
                            "rule": "per cohort: run ids in sha256 order; the first n_full on all 30 blocks; every other run on the block "
                                    "first in sha256('<run>|<block>') order", "n_full": n_full}
    for cohort, ids in (("rev", list(v1_ids)), ("x5", list(x5b_ids))):
        order = sorted(ids, key=h)
        k = int(n_full.get(cohort, 0))
        plan["full"] += [{"run_id": i, "cohort": cohort, "blocks": list(BLOCK_LABELS)} for i in order[:k]]
        for i in order[k:]:
            plan["one_block"].append({"run_id": i, "cohort": cohort, "blocks": [min(BLOCK_LABELS, key=lambda b, i=i: h("%s|%s" % (i, b)))]})
    return plan


__all__ = ["ALL_VIEWS", "AUDITED_V1_DIGESTS", "BLOCK_LABELS", "NOISE_STRINGS", "PER_RECORD_COLUMNS", "V1_DIR", "V2_REGIMES", "X5B_STUDY",
           "basis_from_d2_file", "compare_with_stored", "field_arrays", "file_record", "load_dictionary", "load_map", "load_v2_static", "r08_plan",
           "read_per_record", "read_v1_results", "read_v2_choice", "read_x5b_results", "replay_config", "replay_table", "s_train_of", "sha256_file",
           "stored_v1", "stored_x5b", "task_info", "torch_load", "verify_audited", "write_per_record"]
