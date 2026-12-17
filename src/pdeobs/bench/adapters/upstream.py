"""Pinned-checkout verifier of the fail-closed adapters (tier A; design 3.2 ``adapters/upstream.py``).

Third-party code is never vendored, copied or redistributed by PDE-OBS. An adapter imports it from the USER's own clone of
the upstream repository, and only after this module has attested that clone:

  1. the directory is the top level of a git work tree;
  2. ``HEAD`` is the pinned commit (full 40-character SHA-1);
  3. the pinned paths are clean: no modified, staged, deleted or untracked file (``__pycache__`` / ``*.pyc`` aside);
  4. every pinned file in the working tree is byte-identical to its committed blob (no checkout filter, no edit), and
     its SHA-256 equals the recorded digest; the SET of pinned files equals the recorded set (nothing added or missing).

The recorded digests come from an upstream lock (schema ``pdeobs-bench-upstream-lock/1``) written once by
:func:`record_lock` from the clone that trained the campaign checkpoints (``<October root>/upstream/<repository>``). A pin
may also carry the digests in code (``UpstreamPin.files`` / ``tree_sha256``); when both exist they must agree. With
neither, verification refuses (:class:`UpstreamUnpinned`): nothing third-party is imported on trust.

Pins of this phase (commits from the campaign's upstream lock, deploy record 2026-10-05; licences from the campaign
fidelity record ``adapter_fidelity.md``):
  cno_classic  camlab-ethz/ConvolutionalNeuralOperator @6e765198aa02b56352e0a3437104b9d9e337176e, subtree CNO2d_classic/
               (CNO2d_classic/CNOModule.py class CNO and the StyleGAN3 ops it builds). CNO: MIT; the activation is NVIDIA
               StyleGAN3 filtered_lrelu under the NVIDIA Source Code License (non-commercial research / evaluation only).
  senseiver    OrchardLANL/Senseiver @e443eb0ca188b5e83a0e6ce5afb8db7d90393de1, model.py + positional.py (+ LICENSE.md).
               BSD-3-Clause (Triad National Security, LLC); model.py is derived from krasserm/perceiver-io (Apache-2.0).
The file digests of both pins are recorded on the cluster from the campaign clones (PHASE2_C.md); until a lock is
supplied the adapters refuse to run.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..catalog import Unavailable

LOCK_SCHEMA = "pdeobs-bench-upstream-lock/1"
CODE_SUFFIXES = (".py", ".cu", ".cuh", ".cpp", ".cc", ".h", ".hpp")
IGNORED_UNTRACKED = ("__pycache__/", ".pyc")


class UpstreamError(Unavailable):
    """The user's checkout cannot be attested (wrong commit, dirty, digests differ, not a git work tree, ...)."""


class UpstreamUnpinned(UpstreamError):
    """No recorded digests for this pin: supply an upstream lock recorded from the campaign clone."""


@dataclass(frozen=True)
class UpstreamPin:
    key: str
    repository: str
    commit: str
    paths: tuple[str, ...]                       # subtrees or files whose tracked code files are pinned
    suffixes: tuple[str, ...] = CODE_SUFFIXES    # which tracked files under ``paths`` are pinned (code only)
    extra_files: tuple[str, ...] = ()            # other files pinned individually (licence texts)
    files: Mapping[str, str] | None = None       # recorded {path: sha256}; None until recorded from the campaign clone
    tree_sha256: str | None = None               # recorded digest over the sorted files
    licence: str = ""
    redistribution: str = "never vendored or redistributed by PDE-OBS"
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "repository": self.repository, "commit": self.commit, "paths": list(self.paths),
                "suffixes": list(self.suffixes), "extra_files": list(self.extra_files), "files_recorded_in_code": self.files is not None,
                "tree_sha256": self.tree_sha256, "licence": self.licence, "redistribution": self.redistribution, "source": self.source}


CNO_PIN = UpstreamPin(
    key="cno_classic", repository="https://github.com/camlab-ethz/ConvolutionalNeuralOperator.git",
    commit="6e765198aa02b56352e0a3437104b9d9e337176e", paths=("CNO2d_classic",), extra_files=("LICENSE",),
    licence="CNO: MIT, (c) 2024 CAMLab ETH Zurich; activation: NVIDIA StyleGAN3 filtered_lrelu, NVIDIA Source Code License "
            "(non-commercial research / evaluation use only)",
    redistribution="never vendored or redistributed; the NVIDIA code is reached only through the user's checkout",
    source="campaign upstream lock (deploy 2026-10-05: commit 6e765198aa02b56352e0a3437104b9d9e337176e, commit date "
           "2025-11-24T14:30:26+01:00); rev8k/cno_up.py:61-71 imports CNO2d_classic/CNOModule.py")

SENSEIVER_PIN = UpstreamPin(
    key="senseiver", repository="https://github.com/OrchardLANL/Senseiver.git",
    commit="e443eb0ca188b5e83a0e6ce5afb8db7d90393de1", paths=("model.py", "positional.py"), extra_files=("LICENSE.md",),
    licence="BSD-3-Clause, (c) 2020 Triad National Security, LLC; model.py derived from krasserm/perceiver-io (Apache-2.0)",
    redistribution="not redistributed under the current policy (PI decision on vendoring with notices open; adapter is the default)",
    source="campaign upstream lock (deploy 2026-10-05: commit e443eb0ca188b5e83a0e6ce5afb8db7d90393de1, commit date "
           "2024-11-21T07:36:38-07:00); rev8k/senseiver_up.py:35-37 loads model.py and positional.py by path")

PINS: Mapping[str, UpstreamPin] = {"cno_classic": CNO_PIN, "senseiver": SENSEIVER_PIN}


# ---------------------------------------------------------------------------------------------------------------- git
def _git(root: Path, *args: str, binary: bool = False) -> Any:
    """Read-only git: GIT_OPTIONAL_LOCKS=0 keeps ``git status`` from refreshing (writing) the index of the checkout, which
    may be a campaign clone that must stay untouched."""
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    try:
        res = subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=not binary, env=env)
    except FileNotFoundError as exc:
        raise UpstreamError("git is not available: the checkout cannot be attested") from exc
    except subprocess.CalledProcessError as exc:
        err = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", "replace")
        raise UpstreamError(f"git {' '.join(args)} failed in {root}: {err.strip()[-500:]}") from exc
    return res.stdout


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def tree_sha256(files: Mapping[str, str]) -> str:
    """One digest over the sorted ``path NUL sha256`` lines (the same rule as the campaign bridge)."""
    h = hashlib.sha256()
    for rel in sorted(files):
        h.update(rel.encode("utf-8") + b"\0" + str(files[rel]).encode("ascii") + b"\n")
    return h.hexdigest()


def _pinned_entries(root: Path, pin: UpstreamPin) -> dict[str, str]:
    """{path: blob id} of the tracked files the pin covers, at HEAD."""
    out = _git(root, "ls-tree", "-r", "-z", "--full-tree", "HEAD", "--", *pin.paths, *pin.extra_files)
    entries: dict[str, str] = {}
    for item in out.split("\0"):
        if not item.strip():
            continue
        meta, path = item.split("\t", 1)
        mode, kind, blob = meta.split()
        if kind != "blob":
            continue
        if path in pin.extra_files or path.endswith(tuple(pin.suffixes)):
            entries[path] = blob
    missing = [p for p in pin.paths + pin.extra_files if not any(e == p or e.startswith(p.rstrip("/") + "/") for e in entries)]
    if missing:
        raise UpstreamError(f"{pin.key}: pinned paths {missing} hold no tracked file at {pin.commit[:12]}")
    return entries


def _check_head_and_clean(root: Path, pin: UpstreamPin) -> None:
    top = Path(_git(root, "rev-parse", "--show-toplevel").strip()).resolve()
    if top != root:
        raise UpstreamError(f"{pin.key}: {root} is not the top level of its git work tree ({top})")
    head = _git(root, "rev-parse", "--verify", "HEAD^{commit}").strip()
    if head != pin.commit:
        raise UpstreamError(f"{pin.key}: checkout HEAD {head} is not the pinned commit {pin.commit}")
    status = _git(root, "status", "--porcelain=v1", "--untracked-files=all", "--", *pin.paths, *pin.extra_files)
    dirty = [ln for ln in status.splitlines() if ln.strip() and not any(tok in ln for tok in IGNORED_UNTRACKED)]
    if dirty:
        raise UpstreamError(f"{pin.key}: the checkout is not clean on the pinned paths: {dirty[:8]}")


def _digests(root: Path, pin: UpstreamPin) -> dict[str, str]:
    """{path: sha256} of the committed blobs, after checking every working-tree file equals its blob byte for byte."""
    out: dict[str, str] = {}
    for path, blob in sorted(_pinned_entries(root, pin).items()):
        committed = _git(root, "cat-file", "blob", blob, binary=True)
        wt = root / path
        if not wt.is_file():
            raise UpstreamError(f"{pin.key}: {path} is missing from the working tree")
        working = wt.read_bytes()
        if working != committed:
            raise UpstreamError(f"{pin.key}: {path} in the working tree differs from its committed blob (edited or filtered)")
        out[path] = _sha256(committed)
    return out


# ---------------------------------------------------------------------------------------------------------------- locks
def read_lock(path: str | Path, pin: UpstreamPin) -> dict[str, Any]:
    p = Path(path)
    raw = p.read_bytes()
    lock = json.loads(raw.decode("utf-8"))
    if lock.get("schema") != LOCK_SCHEMA:
        raise UpstreamError(f"{p}: not an upstream lock ({LOCK_SCHEMA})")
    if lock.get("key") != pin.key or lock.get("commit") != pin.commit:
        raise UpstreamError(f"{p}: lock of {lock.get('key')}@{lock.get('commit')}, expected {pin.key}@{pin.commit}")
    files = dict(lock.get("files") or {})
    if not files or tree_sha256(files) != lock.get("tree_sha256"):
        raise UpstreamError(f"{p}: the lock's file list does not match its tree digest")
    return dict(lock, file_sha256=_sha256(raw), path=str(p))


def expected_digests(pin: UpstreamPin, lock: str | Path | Mapping[str, Any] | None) -> tuple[dict[str, str], dict[str, Any]]:
    """The recorded digests of a pin: from the lock and / or the pin itself (both must agree when both exist)."""
    rec: dict[str, Any] = {}
    files = None
    if lock is not None:
        rec = read_lock(lock, pin) if not isinstance(lock, Mapping) else dict(lock)
        if isinstance(lock, Mapping):
            if rec.get("schema") != LOCK_SCHEMA or rec.get("key") != pin.key or rec.get("commit") != pin.commit:
                raise UpstreamError(f"lock mapping does not belong to {pin.key}@{pin.commit}")
            if tree_sha256(rec.get("files") or {}) != rec.get("tree_sha256"):
                raise UpstreamError("lock mapping: file list does not match its tree digest")
        files = dict(rec["files"])
    if pin.files is not None:
        if files is not None and dict(pin.files) != files:
            raise UpstreamError(f"{pin.key}: the supplied lock differs from the digests recorded in the code")
        files = dict(pin.files)
    if files is None:
        raise UpstreamUnpinned(f"{pin.key}: no recorded file digests. Record a lock once from the clone that trained the "
                               f"campaign checkpoints: python -m pdeobs.bench.adapters record-lock --key {pin.key} --checkout "
                               f"<clone> --out <new lock.json>; then pass lock=<lock.json>")
    if pin.tree_sha256 is not None and tree_sha256(files) != pin.tree_sha256:
        raise UpstreamError(f"{pin.key}: recorded digests do not match the pinned tree digest {pin.tree_sha256}")
    return files, rec


def record_lock(checkout: str | Path, pin: UpstreamPin | str, out: str | Path, *, role: str = "campaign clone") -> dict[str, Any]:
    """Write the lock of a CLEAN checkout at the pinned commit (write-once). Run it once, on the clone that trained the
    campaign checkpoints; every later checkout is verified against it."""
    from ..rules import code_sha, utc, write_once_json
    pin = PINS[pin] if isinstance(pin, str) else pin
    root = Path(checkout).expanduser().resolve()
    _check_head_and_clean(root, pin)
    files = _digests(root, pin)
    lock = {"schema": LOCK_SCHEMA, "key": pin.key, "repository": pin.repository, "commit": pin.commit, "paths": list(pin.paths),
            "suffixes": list(pin.suffixes), "extra_files": list(pin.extra_files), "files": files, "tree_sha256": tree_sha256(files),
            "n_files": len(files), "recorded_from": {"checkout": str(root), "role": role}, "utc": utc(), "bench_code": code_sha(),
            "licence": pin.licence, "redistribution": pin.redistribution}
    write_once_json(out, lock)
    return lock


def verify_checkout(checkout: str | Path, pin: UpstreamPin | str, *, lock: str | Path | Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Attest the user's checkout against the pin (module docstring); returns the attestation or raises UpstreamError."""
    pin = PINS[pin] if isinstance(pin, str) else pin
    root = Path(checkout).expanduser().resolve()
    if not root.is_dir():
        raise UpstreamError(f"{pin.key}: checkout {root} does not exist")
    want, rec = expected_digests(pin, lock)
    _check_head_and_clean(root, pin)
    got = _digests(root, pin)
    missing, extra = sorted(set(want) - set(got)), sorted(set(got) - set(want))
    changed = sorted(p for p in set(want) & set(got) if want[p] != got[p])
    if missing or extra or changed:
        raise UpstreamError(f"{pin.key}: checkout differs from the recorded digests (missing {missing[:5]}, extra {extra[:5]}, "
                            f"changed {changed[:5]})")
    return {"key": pin.key, "commit": pin.commit, "checkout": str(root), "n_files": len(got), "tree_sha256": tree_sha256(got),
            "lock_file_sha256": rec.get("file_sha256"), "lock_recorded_from": (rec.get("recorded_from") or {}).get("role"),
            "licence": pin.licence, "redistribution": pin.redistribution, "status": "attested"}


__all__ = ["CNO_PIN", "CODE_SUFFIXES", "LOCK_SCHEMA", "PINS", "SENSEIVER_PIN", "UpstreamError", "UpstreamPin", "UpstreamUnpinned",
           "expected_digests", "read_lock", "record_lock", "tree_sha256", "verify_checkout"]
