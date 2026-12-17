"""Shared helpers of :mod:`pdeobs.bench.forecast`: the follow-up seed function, the PF5 forecast scorer, write-once writers,
the record key of the PF5 aggregation and the torch thread setting.

Sources (own code of the follow-up / five-family campaigns, read only; ported with the same arithmetic). Blob ids are
``git hash-object`` of the local source copies (LF line endings; the deployed bundles reb_d2f5b82a8252 and
pf5_c26b64208ead must show the same blob ids, check listed in PHASE2_B.md):
  reb/common.py      blob 38e11b7c  EPS :16, seed64 :61-64, write_json :75-80 (here write-once), _json_default :83-92,
                                    write_csv_gz :99-111 (here write-once), per_record_rel_l2 :114-134
  reb/pdefind.py     blob fc271bf7  score_records :365-373
  pf5/discover.py    blob 458d5a15  score :138-139
  pf5/aggregate.py   blob f0ed19fa  rid :44-49

Scoring. :func:`score` is :func:`pdeobs.bench.evaluate.pf5_score_records` (phase-1 port of ``reb.pdefind.score_records``,
receipt S5(b): flags bitwise, values identical): per record the float64 relative L2 ``||p - t|| / max(||t||, 1e-12)``
jointly over the three target frames and per horizon; a record with a non-finite prediction is a counted numerical
failure (joint NaN, ``ok`` False), kept in the population, never replaced or clipped. Trailing singleton axes do not change
the flattened order, so (N, 3, H, W), (N, 3, H, W, 1), (N, 3, X) and (N, 3, X, 1) give identical values.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from ..thin import rebuttal_seed64

EPS = 1e-12
FORMAL_SEEDS = (1101, 1102, 1103)
DEV_SEED = 9101
CAMPAIGN_SEED = 20260804
COHORT_PF5 = "pf5"            # bench cohort key of pf5-20261109
COHORT_X5 = "x5"              # bench cohort key of x5-20261110 (FORECAST-5 and its control)
PF5_COHORT_ID = "pf5-20261109"
X5_COHORT_ID = "x5-20261110"


def seed64(*parts) -> int:
    """reb.common.seed64 (reb/common.py:61-64): SHA-256 of the labels joined by U+001F, first 8 bytes little-endian >> 1."""
    return rebuttal_seed64(*parts)


def score(pred: np.ndarray, target: np.ndarray):
    """pf5.discover.score / reb.pdefind.score_records: (joint (N,), per horizon (N, T), ok (N,))."""
    from ..evaluate import pf5_score_records
    return pf5_score_records(pred, target)


def rid(s) -> str:
    """Record key of pf5.aggregate (pf5/aggregate.py:44-49): '<regime>/<index>' for paper ids, the last two parts of a KS id."""
    s = str(s).replace("\\", "/")
    p = [x for x in s.split("/") if x]
    return "/".join(p[-2:]) if len(p) >= 2 else s


def json_default(o):
    """reb.common._json_default (reb/common.py:83-92)."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def clean(o):
    """JSON-safe copy: non-finite floats -> None, numpy scalars / arrays -> Python, tuples -> lists, paths -> str (rex/fc5.py:151-167)."""
    import math
    if o is None or isinstance(o, (bool, str)):
        return o
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, np.generic):
        return clean(o.item())
    if isinstance(o, Path):
        return str(o)
    return o


def write_json_once(path, obj, indent: int = 1) -> Path:
    """reb.common.write_json with the bench rule: an existing file is never overwritten (names ending in '.live.json' are
    status files and may be replaced). Non-finite numbers are written as null (the campaign writer refused them with
    allow_nan False and would have stopped; a failed candidate's infinite score is a status, not a crash)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not path.name.endswith(".live.json"):
        raise FileExistsError("%s exists; bench results are never overwritten" % path)
    tmp = path.with_name(path.name + ".tmp-%d" % os.getpid())
    tmp.write_text(json.dumps(clean(obj), indent=indent, sort_keys=False, allow_nan=False, default=json_default), encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_json(path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv_gz_once(path, header: Sequence[str], rows: Iterable[Sequence]) -> int:
    """reb.common.write_csv_gz (csv.writer, gzip level 5; floats written by str(), i.e. the shortest repr) with the
    write-once rule."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError("%s exists; bench results are never overwritten" % path)
    tmp = path.with_name(path.name + ".tmp-%d" % os.getpid())
    n = 0
    with gzip.open(tmp, "wt", encoding="utf-8", newline="", compresslevel=5) as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)
            n += 1
    os.replace(tmp, path)
    return n


def read_csv_gz(path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(chunk), b""):
            h.update(c)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    """SHA-256 of the C-contiguous bytes of an array (the 'state_sha256' rule of pf5/ks.py:139)."""
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def ids_sha256(ids) -> str:
    return hashlib.sha256("\n".join(sorted(str(i) for i in ids)).encode("utf-8")).hexdigest()


def set_threads(threads: int | None) -> None:
    """torch intra-op threads (the campaign read PF5_TORCH_THREADS, default 8; pf5/discover.py:125). None leaves torch alone.
    Rollouts and CPU inference were run with 8-28 threads; batched FFT and per-sample convolutions do not depend on the
    count, matrix products may differ in rounding (receipt class T2)."""
    if threads is None:
        return
    import torch
    torch.set_num_threads(max(1, int(threads)))


def utc() -> str:
    import time
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def env_record(device: str = "cpu") -> dict[str, Any]:
    """Environment of a run without host or account names (bench rule: provenance that may become public is scrubbed)."""
    import platform
    rec: dict[str, Any] = {"python": platform.python_version(), "numpy": np.__version__, "device": str(device), "utc": utc()}
    try:
        import torch
        rec["torch"] = torch.__version__
        rec["torch_threads"] = torch.get_num_threads()
        if str(device).startswith("cuda") and torch.cuda.is_available():
            rec["gpu"] = torch.cuda.get_device_name(0)
    except Exception as exc:  # noqa: BLE001 - numpy-only paths need no torch
        rec["torch"] = "unavailable: %r" % (exc,)
    return rec


__all__ = ["CAMPAIGN_SEED", "COHORT_PF5", "COHORT_X5", "DEV_SEED", "EPS", "FORMAL_SEEDS", "PF5_COHORT_ID", "X5_COHORT_ID", "clean", "env_record",
           "ids_sha256", "json_default", "read_csv_gz", "read_json", "rid", "score", "seed64", "set_threads", "sha256_array", "sha256_file",
           "utc", "write_csv_gz_once", "write_json_once"]
