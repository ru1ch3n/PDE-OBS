"""Campaign bridge (tier B; internal: fixtures and receipts, not a public API page).

Runs campaign code (the October ``supp`` / ``rev8k`` packages, the follow-up ``reb`` bundle, the five-family ``pf5``
bundle, the expansion ``rex`` bundle) in a SEPARATE Python process and exchanges inputs and outputs as files.

Why a separate process. The campaign packages import their own ``pdeobs``: the October campaign stack (registry v7,
``recipes.lock.json``, the ST5 adapter patch) or the package tree of the follow-up (``tree_14ebbec9b479`` = public main
2416fd9). Both differ from this tree. Importing campaign code here would shadow one ``pdeobs`` with the other, so the bridge
never imports campaign code into this interpreter. It starts ``python -I`` (isolated: no PYTHONPATH, no user site, no
script directory on the path) with an explicit ``sys.path`` = the bundle's code directories, then its stack. Arguments go
in as ``request.json`` + ``inputs.npz``; the result comes back as ``result.json`` + ``outputs.npz``.

Every call writes a receipt (``pdeobs-bench-bridge/1``):
  code          SHA-256 of every source file of every package put on the path (per file and per package tree)
  python        the interpreter, its version, the numpy / torch versions the subprocess imported
  pdeobs        the ``pdeobs`` module file the subprocess actually imported (or none)
  rc, seconds, the request and result digests, utc

Bundles (environment variables; a missing variable raises :class:`BundleMissing`, which the fixture tests turn into a
skip; nothing is assumed):
  oct   PDEOBS_CAMPAIGN_CODE    directory holding supp/ and rev8k/ (the October campaign code)
        PDEOBS_CAMPAIGN_STACK   optional: the campaign pdeobs stack, a directory holding pdeobs/ (<OCT>/stack)
  reb   PDEOBS_REBUTTAL_CODE    directory holding reb/ (<RB>/code/reb_<sha12>)
        PDEOBS_REBUTTAL_STACK   optional: the tree the follow-up used, a directory holding pdeobs/
                                (<RB>/code/tree_14ebbec9b479/src)
  pf5   PDEOBS_PF5_CODE         directory holding pf5/; pf5 imports reb, so PDEOBS_REBUTTAL_CODE is required too
  rex   PDEOBS_REX_CODE         directory holding rex/; rex imports reb, so PDEOBS_REBUTTAL_CODE is required too
        (the rex CONVENTIONS path: <rex bundle>:<RB>/code/reb_d2f5b82a8252:<RB>/code/tree_14ebbec9b479/src)
  PDEOBS_BRIDGE_PYTHON   optional interpreter for the subprocess (default: this interpreter)
Without a stack, the subprocess finds no ``pdeobs`` unless ``allow_tree_pdeobs=True`` appends the ``src`` directory of this
tree (only for calls whose result does not depend on pdeobs, e.g. a seed function); the receipt names the pdeobs used.

Safety. The bridge only reads campaign roots. It sets ``REX_ROOT`` to a fresh directory inside the call's work directory,
so a rex helper that writes through ``rex.paths`` writes there, never into a campaign root; it never passes a campaign
root as an output path (callers pass explicit output paths inside their own new directories). A work directory must be
new or empty. Hostnames, account names and absolute paths in a receipt go through :func:`pdeobs.bench.rules.scrub`
before anything may become public.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..catalog import Unavailable

BRIDGE_SCHEMA = "pdeobs-bench-bridge/1"
HASHED_SUFFIXES = (".py", ".yaml", ".yml", ".json", ".txt")
DEFAULT_TIMEOUT = 3600.0

# name -> (code env var, packages it must hold, stack env var, bundles it depends on)
BUNDLES: Mapping[str, tuple[str, tuple[str, ...], str | None, tuple[str, ...]]] = {
    "oct": ("PDEOBS_CAMPAIGN_CODE", ("supp", "rev8k"), "PDEOBS_CAMPAIGN_STACK", ()),
    "reb": ("PDEOBS_REBUTTAL_CODE", ("reb",), "PDEOBS_REBUTTAL_STACK", ()),
    "pf5": ("PDEOBS_PF5_CODE", ("pf5",), "PDEOBS_REBUTTAL_STACK", ("reb",)),
    "rex": ("PDEOBS_REX_CODE", ("rex",), "PDEOBS_REBUTTAL_STACK", ("reb",)),
}


class BundleMissing(Unavailable):
    """A campaign bundle is not configured here (environment variable unset or directory without the package)."""


class BridgeMismatch(RuntimeError):
    """The code on the path differs from the expected digest: the call is refused before anything runs."""


class BridgeError(RuntimeError):
    """The campaign call failed in the subprocess; the message carries its traceback tail and the work directory."""


# ---------------------------------------------------------------------------------------------------------------- codec
# One source text, executed both here and in the subprocess, so the two sides encode and decode identically.
_CODEC = r'''
def encode(obj, arrays):
    import math
    import numpy as _np
    from pathlib import PurePath as _PP
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj):
            return {"__float__": "nan"}
        if math.isinf(obj):
            return {"__float__": "inf" if obj > 0 else "-inf"}
        return obj
    if isinstance(obj, _np.ndarray):
        if obj.dtype.kind == "O":
            raise TypeError("object arrays cannot cross the bridge")
        key = "a%d" % len(arrays)
        arrays[key] = obj
        return {"__nd__": key}
    if type(obj).__module__.split(".")[0] == "torch" and hasattr(obj, "detach") and hasattr(obj, "numpy"):
        key = "a%d" % len(arrays)
        arrays[key] = obj.detach().cpu().numpy()          # exact for the numpy-representable dtypes; bfloat16 raises
        return {"__torch__": key}
    if isinstance(obj, _np.generic):
        return {"__npscalar__": obj.dtype.str, "v": encode(obj.item(), arrays)}
    if isinstance(obj, tuple):
        return {"__tuple__": [encode(x, arrays) for x in obj]}
    if isinstance(obj, list):
        return [encode(x, arrays) for x in obj]
    if isinstance(obj, (set, frozenset)):
        return {"__set__": [encode(x, arrays) for x in sorted(obj, key=repr)]}
    if isinstance(obj, dict):
        if all(isinstance(k, str) for k in obj):
            return {"__dict__": {k: encode(v, arrays) for k, v in obj.items()}}
        return {"__items__": [[encode(k, arrays), encode(v, arrays)] for k, v in obj.items()]}
    if isinstance(obj, _PP):
        return str(obj)
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return {"__object__": type(obj).__name__, "dict": encode(obj.to_dict(), arrays)}
    return {"__repr__": repr(obj)[:2000], "type": type(obj).__name__}


def decode(obj, arrays):
    import numpy as _np
    if isinstance(obj, list):
        return [decode(x, arrays) for x in obj]
    if not isinstance(obj, dict):
        return obj
    if "__nd__" in obj:
        return arrays[obj["__nd__"]]
    if "__torch__" in obj:
        import torch as _torch
        return _torch.from_numpy(_np.array(arrays[obj["__torch__"]], copy=True))
    if "__float__" in obj:
        return float(obj["__float__"])
    if "__npscalar__" in obj:
        return _np.dtype(obj["__npscalar__"]).type(decode(obj["v"], arrays))
    if "__tuple__" in obj:
        return tuple(decode(x, arrays) for x in obj["__tuple__"])
    if "__set__" in obj:
        return set(decode(x, arrays) for x in obj["__set__"])
    if "__dict__" in obj:
        return {k: decode(v, arrays) for k, v in obj["__dict__"].items()}
    if "__items__" in obj:
        return {_hashable(decode(k, arrays)): decode(v, arrays) for k, v in obj["__items__"]}
    if "__object__" in obj:
        return {"__object__": obj["__object__"], **decode(obj["dict"], arrays)}
    return obj


def _hashable(k):
    return tuple(_hashable(x) for x in k) if isinstance(k, list) else k
'''

_RUNNER = r'''
import importlib, json, os, platform, sys, time, traceback
wd = sys.argv[1]
with open(os.path.join(wd, "request.json"), encoding="utf-8") as fh:
    req = json.load(fh)
sys.path[:0] = list(req["paths"])
sys.dont_write_bytecode = True
t0 = time.time()
CODEC
def _env():
    out = {"python": platform.python_version(), "executable": sys.executable}
    for name in ("numpy", "torch", "scipy", "h5py"):
        m = sys.modules.get(name)
        out[name] = getattr(m, "__version__", None) if m is not None else None
    p = sys.modules.get("pdeobs")
    out["pdeobs_file"] = getattr(p, "__file__", None) if p is not None else None
    return out
try:
    import numpy as np
    arrays = {}
    inp = os.path.join(wd, "inputs.npz")
    if os.path.exists(inp):
        with np.load(inp, allow_pickle=False) as d:
            arrays = {k: d[k] for k in d.files}
    if req["kind"] == "call":
        args = decode(req["args"], arrays)
        kwargs = decode(req["kwargs"], arrays)
        fn = importlib.import_module(req["module"])
        for part in req["function"].split("."):
            fn = getattr(fn, part)
        value = fn(*args, **kwargs)
        out = {}
        enc = encode(value, out)
        np.savez(os.path.join(wd, "outputs.npz"), **out)
        res = {"ok": True, "value": enc, "env": _env(), "seconds": time.time() - t0}
        rc = 0
    else:
        import runpy
        sys.argv = [req["module"]] + list(req["argv"])
        rc = 0
        try:
            runpy.run_module(req["module"], run_name="__main__", alter_sys=True)
        except SystemExit as e:
            rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        res = {"ok": rc == 0, "rc": rc, "env": _env(), "seconds": time.time() - t0}
    with open(os.path.join(wd, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh)
    sys.exit(rc)
except BaseException as exc:
    if isinstance(exc, SystemExit):
        raise
    with open(os.path.join(wd, "error.json"), "w", encoding="utf-8") as fh:
        json.dump({"ok": False, "error": repr(exc)[:2000], "traceback": traceback.format_exc()[-8000:], "env": _env(),
                   "seconds": time.time() - t0}, fh)
    sys.exit(1)
'''.replace("CODEC", _CODEC)

_NS: dict[str, Any] = {}
exec(_CODEC, _NS)                                         # noqa: S102 - the codec text above, nothing external
encode = _NS["encode"]
decode = _NS["decode"]


# ---------------------------------------------------------------------------------------------------------------- hashes
def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def tree_digest(directory: str | Path, *, suffixes: Sequence[str] = HASHED_SUFFIXES) -> dict[str, Any]:
    """SHA-256 of every source file under ``directory`` (sorted relative posix paths; ``__pycache__`` excluded) and one
    tree digest over the sorted ``path NUL sha256`` lines."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a directory")
    files: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or p.suffix not in tuple(suffixes):
            continue
        files[p.relative_to(root).as_posix()] = _sha256_bytes(p.read_bytes())
    h = hashlib.sha256()
    for rel in sorted(files):
        h.update(rel.encode("utf-8") + b"\0" + files[rel].encode("ascii") + b"\n")
    return {"tree_sha256": h.hexdigest(), "n_files": len(files), "files": files}


# ---------------------------------------------------------------------------------------------------------------- bundles
@dataclass(frozen=True)
class Bundle:
    """Code that one bridge call puts on the subprocess path, in order: the code directories, then the stack."""

    name: str
    code_dirs: tuple[str, ...]
    packages: tuple[tuple[str, str], ...]          # (package name, package directory) whose files are hashed
    stack: str | None = None                       # a directory holding pdeobs/
    python: str = field(default_factory=lambda: os.environ.get("PDEOBS_BRIDGE_PYTHON") or sys.executable)
    allow_tree_pdeobs: bool = False

    @property
    def paths(self) -> list[str]:
        out = list(self.code_dirs) + ([self.stack] if self.stack else [])
        if self.allow_tree_pdeobs and not self.stack:
            out.append(str(Path(__file__).resolve().parents[3]))   # .../src (the tree under test), appended last
        return out

    def hashes(self) -> dict[str, Any]:
        out: dict[str, Any] = {"packages": {}, "stack": None}
        for pkg, d in self.packages:
            out["packages"][pkg] = tree_digest(d)
        if self.stack:
            pdir = Path(self.stack) / "pdeobs"
            out["stack"] = tree_digest(pdir) if pdir.is_dir() else {"missing": str(pdir)}
        elif self.allow_tree_pdeobs:
            out["stack"] = {"tree_under_test": tree_digest(Path(__file__).resolve().parents[2])["tree_sha256"],
                            "note": "no campaign stack given: the subprocess may import the pdeobs of this tree"}
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "code_dirs": list(self.code_dirs), "packages": [list(p) for p in self.packages], "stack": self.stack,
                "python": self.python, "allow_tree_pdeobs": self.allow_tree_pdeobs, "paths": self.paths}


def bundle(name: str, code: str | Path, *, packages: Sequence[str] | None = None, stack: str | Path | None = None,
           extra: Sequence["Bundle"] = (), python: str | None = None, allow_tree_pdeobs: bool = False) -> Bundle:
    """A bundle from explicit directories. ``code`` holds the packages (e.g. ``reb/``); ``extra`` bundles (dependencies)
    follow it on the path; ``stack`` (a directory holding ``pdeobs/``) comes last."""
    code = Path(code)
    pkgs = tuple(packages) if packages is not None else BUNDLES.get(name, ("", (), None, ()))[1]
    if not pkgs:
        raise ValueError(f"bundle {name!r}: name the packages it holds")
    for pkg in pkgs:
        if not (code / pkg).is_dir():
            raise BundleMissing(f"bundle {name!r}: {code} holds no package {pkg!r}")
    if stack is not None and not (Path(stack) / "pdeobs").is_dir():
        raise BundleMissing(f"bundle {name!r}: the stack {stack} holds no pdeobs/ package")
    code_dirs = [str(code)]
    packages_all = [(p, str(code / p)) for p in pkgs]
    for dep in extra:
        for d in dep.code_dirs:
            if d not in code_dirs:
                code_dirs.append(d)
        packages_all += [p for p in dep.packages if p not in packages_all]
        if stack is None and dep.stack:
            stack = dep.stack
    return Bundle(name=name, code_dirs=tuple(code_dirs), packages=tuple(packages_all), stack=None if stack is None else str(stack),
                  python=python or os.environ.get("PDEOBS_BRIDGE_PYTHON") or sys.executable, allow_tree_pdeobs=allow_tree_pdeobs)


def from_env(name: str, *, python: str | None = None, allow_tree_pdeobs: bool = False) -> Bundle:
    """The bundle ``oct`` | ``reb`` | ``pf5`` | ``rex`` from its environment variables (module docstring); raises
    :class:`BundleMissing` naming the variables when it is not configured."""
    if name not in BUNDLES:
        raise KeyError(f"unknown bundle {name!r}; bundles: {sorted(BUNDLES)}")
    var, pkgs, stack_var, deps = BUNDLES[name]
    code = os.environ.get(var)
    if not code or not os.path.isdir(code):
        raise BundleMissing(f"campaign bundle {name!r} not configured: set {var} to the directory holding {', '.join(p + '/' for p in pkgs)}")
    extra = tuple(from_env(d, python=python) for d in deps)
    stack = os.environ.get(stack_var) if stack_var else None
    if stack and not os.path.isdir(stack):
        raise BundleMissing(f"{stack_var}={stack} is not a directory")
    return bundle(name, code, packages=pkgs, stack=stack or None, extra=extra, python=python, allow_tree_pdeobs=allow_tree_pdeobs)


def check_expected(b: Bundle, expect: Mapping[str, str] | None) -> dict[str, Any]:
    """The bundle's hashes; with ``expect`` ({package: tree_sha256, or "stack": tree_sha256}) any difference raises
    :class:`BridgeMismatch` before a call runs."""
    hashes = b.hashes()
    for key, want in dict(expect or {}).items():
        got = (hashes.get("stack") or {}).get("tree_sha256") if key == "stack" else (hashes["packages"].get(key) or {}).get("tree_sha256")
        if got != want:
            raise BridgeMismatch(f"bundle {b.name!r}: {key} tree digest {got} differs from the expected {want}")
    return hashes


# ---------------------------------------------------------------------------------------------------------------- calls
@dataclass
class BridgeResult:
    value: Any
    receipt: dict[str, Any]
    workdir: str

    @property
    def ok(self) -> bool:
        return bool(self.receipt.get("ok"))


def _workdir(workdir: str | Path | None) -> Path:
    if workdir is None:
        return Path(tempfile.mkdtemp(prefix="pdeobs-bridge-"))
    wd = Path(workdir)
    if wd.exists() and any(wd.iterdir()):
        raise FileExistsError(f"{wd} is not empty; every bridge call uses a new work directory")
    wd.mkdir(parents=True, exist_ok=True)
    return wd


def _subprocess_env(wd: Path, env: Mapping[str, str] | None) -> dict[str, str]:
    e = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")}
    e["REX_ROOT"] = str(wd / "rex_root")                # rex writers (rex.paths) write into the work directory
    e.update({str(k): str(v) for k, v in dict(env or {}).items()})
    return e


def _launch(b: Bundle, request: dict[str, Any], arrays: Mapping[str, Any], *, workdir, timeout: float, env, expect) -> tuple[dict, Path]:
    import numpy as np
    hashes = check_expected(b, expect)
    wd = _workdir(workdir)
    request = dict(request, paths=b.paths)
    req_text = json.dumps(request, sort_keys=True)
    (wd / "request.json").write_text(req_text, encoding="utf-8")
    if arrays:
        np.savez(wd / "inputs.npz", **dict(arrays))
    t0 = time.time()
    proc = subprocess.run([b.python, "-I", "-c", _RUNNER, str(wd)], capture_output=True, text=True, timeout=float(timeout),
                          env=_subprocess_env(wd, env), cwd=str(wd))
    seconds = time.time() - t0
    res_path = wd / ("result.json" if (wd / "result.json").exists() else "error.json")
    res = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {"ok": False, "error": "no result file"}
    receipt = {"schema": BRIDGE_SCHEMA, "bundle": b.to_dict(), "kind": request["kind"], "module": request["module"],
               "function": request.get("function"), "argv": request.get("argv"), "code": hashes, "rc": proc.returncode, "ok": bool(res.get("ok")),
               "seconds": round(seconds, 3), "subprocess": res.get("env"), "request_sha256": _sha256_bytes(req_text.encode("utf-8")),
               "inputs_sha256": _sha256_bytes((wd / "inputs.npz").read_bytes()) if (wd / "inputs.npz").exists() else None,
               "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "workdir": str(wd),
               "stdout_tail": proc.stdout[-4000:], "stderr_tail": proc.stderr[-4000:]}
    if not res.get("ok") and request["kind"] == "call":
        receipt["error"] = res.get("error")
        receipt["traceback_tail"] = (res.get("traceback") or "")[-4000:]
    (wd / "receipt.json").write_text(json.dumps(receipt, indent=1, default=str), encoding="utf-8")
    return dict(res, receipt=receipt), wd


def call(b: Bundle, target: str, *args: Any, timeout: float = DEFAULT_TIMEOUT, workdir: str | Path | None = None,
         env: Mapping[str, str] | None = None, expect: Mapping[str, str] | None = None, check: bool = True, **kwargs: Any) -> BridgeResult:
    """Call ``module:function`` (dotted attribute path allowed after the colon) of the bundle in a subprocess with the
    given arguments. Arguments and the return value may hold numbers, strings, lists, tuples, dicts (any hashable keys),
    sets and numpy arrays / scalars (exchanged bit for bit through npz files). ``check`` raises :class:`BridgeError` when
    the call failed; otherwise the failure is in the receipt."""
    import numpy as np
    if ":" not in target:
        raise ValueError("target is 'module:function'")
    module, function = target.split(":", 1)
    arrays: dict[str, Any] = {}
    request = {"kind": "call", "module": module, "function": function, "args": encode(list(args), arrays), "kwargs": encode(dict(kwargs), arrays)}
    res, wd = _launch(b, request, arrays, workdir=workdir, timeout=timeout, env=env, expect=expect)
    if not res.get("ok"):
        if check:
            raise BridgeError(f"{target} failed in the {b.name} bundle (work dir {wd}): {res.get('error')}\n{(res.get('traceback') or '')[-3000:]}")
        return BridgeResult(None, res["receipt"], str(wd))
    outp = wd / "outputs.npz"
    out_arrays: dict[str, Any] = {}
    if outp.exists():
        with np.load(outp, allow_pickle=False) as d:
            out_arrays = {k: d[k] for k in d.files}
    value = decode(res["value"], out_arrays)
    res["receipt"]["result_sha256"] = _sha256_bytes(json.dumps(res["value"], sort_keys=True).encode("utf-8"))
    (wd / "receipt.json").write_text(json.dumps(res["receipt"], indent=1, default=str), encoding="utf-8")
    return BridgeResult(value, res["receipt"], str(wd))


def run_module(b: Bundle, module: str, argv: Sequence[str] = (), *, timeout: float = DEFAULT_TIMEOUT, workdir: str | Path | None = None,
               env: Mapping[str, str] | None = None, expect: Mapping[str, str] | None = None, check: bool = True) -> BridgeResult:
    """``python -m module argv`` of the bundle in a subprocess (a campaign CLI step). Outputs are whatever the step writes:
    pass output paths inside a NEW directory in ``argv``; never a campaign root."""
    request = {"kind": "run", "module": module, "argv": [str(a) for a in argv]}
    res, wd = _launch(b, request, {}, workdir=workdir, timeout=timeout, env=env, expect=expect)
    if check and not res.get("ok"):
        raise BridgeError(f"python -m {module} failed in the {b.name} bundle (rc {res['receipt']['rc']}; work dir {wd}):\n"
                          f"{res['receipt']['stderr_tail'][-3000:]}")
    return BridgeResult(res.get("rc"), res["receipt"], str(wd))


def describe() -> dict[str, Any]:
    return {"schema": BRIDGE_SCHEMA, "bundles": {k: {"env": v[0], "packages": list(v[1]), "stack_env": v[2], "needs": list(v[3])}
                                                  for k, v in BUNDLES.items()},
            "isolation": "python -I with an explicit sys.path (code dirs, then the stack); files in, files out",
            "safety": "REX_ROOT -> <workdir>/rex_root; campaign roots are read only; new or empty work directories only"}


__all__ = ["BRIDGE_SCHEMA", "BUNDLES", "BridgeError", "BridgeMismatch", "BridgeResult", "Bundle", "BundleMissing", "bundle", "call",
           "check_expected", "decode", "describe", "encode", "from_env", "run_module", "tree_digest"]
