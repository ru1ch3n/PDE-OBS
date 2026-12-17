"""Frozen rules, write-once results, selection rules and provenance scrub (components E09, T08, I05).

* A rule (comparison list, gate, selection rule, replay plan) is frozen BEFORE the data it judges: :func:`freeze` writes
  it once with its canonical SHA-256, the UTC time, the code digest and a "before" statement; it refuses to overwrite.
  :func:`require_frozen` refuses a missing rule, a changed file or a different expected digest (the rex rule).
* :func:`write_once_json` is the result writer of the expansion campaign (rex/paths.py::write_json): atomic, refuses to
  overwrite unless the name ends with ``.live.json`` (status files).
* :class:`SelectionRule` declares a choice (candidates, objective, tie-break) and the population it reads; the population
  must be train / validation / dev_train / dev_val. :func:`select` applies it and refuses any other population.
* :func:`scrub` removes hostnames, account names and absolute scratch paths from a receipt before it may become public.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .data import check_selection_population

RULE_SCHEMA = "pdeobs-bench-rule/1"


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def code_sha() -> dict[str, Any]:
    """Digest of the bench package sources (sorted file names and contents) and, if present, the tree's .git_head."""
    root = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(p.read_bytes())
    head = None
    for parent in root.parents:
        g = parent / ".git_head"
        if g.exists():
            head = g.read_text(encoding="utf-8").strip()
            break
    return {"bench_sources_sha256": h.hexdigest(), "git_head": head}


def write_once_json(path: str | Path, obj: Any) -> Path:
    """Atomic JSON write; refuses to overwrite an existing file unless its name ends with '.live.json' (status files)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not path.name.endswith(".live.json"):
        raise FileExistsError("%s exists; results are never overwritten" % path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


@dataclass(frozen=True)
class FrozenRule:
    kind: str
    rule: Mapping[str, Any]
    sha256: str
    utc: str
    code: Mapping[str, Any]
    before: str
    path: str | None = None
    file_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"schema": RULE_SCHEMA, "kind": self.kind, "rule": dict(self.rule), "sha256": self.sha256, "utc": self.utc, "code": dict(self.code),
                "before": self.before}


def freeze(kind: str, rule: Mapping[str, Any], path: str | Path, *, before: str) -> FrozenRule:
    """Write ``rule`` once. ``before`` states what the rule is frozen before (e.g. "before any test score of the
    STATIC-5 runs is read"). Refuses an existing file, a .live.json name and an empty statement."""
    if not before or not before.strip():
        raise ValueError("a frozen rule states what it is frozen before")
    p = Path(path)
    if p.name.endswith(".live.json"):
        raise ValueError("a frozen rule is never a live status file")
    fr = FrozenRule(kind=str(kind), rule=json.loads(canonical_json(rule)), sha256=sha256_text(canonical_json(rule)), utc=utc(),
                    code=code_sha(), before=before.strip())
    write_once_json(p, fr.to_dict())
    return FrozenRule(**{**fr.__dict__, "path": str(p), "file_sha256": sha256_file(p)})


def require_frozen(path: str | Path, *, sha: str | None = None, kind: str | None = None, file_sha256: str | None = None) -> FrozenRule:
    """The frozen rule at ``path``; refuses a missing file, a rule whose content no longer matches its recorded digest, a
    different kind, a different expected rule digest ``sha`` or a different expected file digest ``file_sha256``."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: freeze the rule first (python -m pdeobs.bench freeze ...)")
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("schema") != RULE_SCHEMA:
        raise ValueError(f"{p}: not a frozen rule ({RULE_SCHEMA})")
    actual = sha256_text(canonical_json(d["rule"]))
    if actual != d.get("sha256"):
        raise ValueError(f"{p}: the rule content changed after freezing ({actual} != {d.get('sha256')})")
    if sha is not None and sha != actual:
        raise ValueError(f"{p}: rule digest {actual} differs from the expected {sha}")
    if kind is not None and d.get("kind") != kind:
        raise ValueError(f"{p}: kind {d.get('kind')!r}, expected {kind!r}")
    fsha = sha256_file(p)
    if file_sha256 is not None and fsha != file_sha256:
        raise ValueError(f"{p}: file digest {fsha} differs from the expected {file_sha256}")
    return FrozenRule(kind=d["kind"], rule=d["rule"], sha256=actual, utc=d.get("utc", ""), code=d.get("code") or {}, before=d.get("before", ""),
                      path=str(p), file_sha256=fsha)


# ---------------------------------------------------------------------------------------------------------------- selection
@dataclass(frozen=True)
class SelectionRule:
    """A declared choice. ``objective`` names the score that is minimised; ``tie_break`` is ``first`` (candidate order,
    the numpy argmin rule of the covariance reg grid) or ``prefer:<candidate>`` (e.g. the H0 rule: an exact tie keeps 1e-3)."""

    key: str
    candidates: tuple[Any, ...]
    objective: str
    tie_break: str
    population: str
    frozen: FrozenRule | None = None
    note: str = ""

    def __post_init__(self) -> None:
        check_selection_population(self.population)
        if not self.candidates:
            raise ValueError("a selection rule needs candidates")

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "candidates": list(self.candidates), "objective": self.objective, "tie_break": self.tie_break,
                "population": self.population, "frozen": None if self.frozen is None else self.frozen.sha256, "note": self.note}


def select(rule: SelectionRule, scores: Mapping[Any, float], *, population: str) -> dict[str, Any]:
    """Apply a selection rule to ``scores`` {candidate: objective value} computed on ``population``. Refuses a population
    other than the rule's, an evaluation population, a missing or non-finite candidate score."""
    check_selection_population(population)
    if population != rule.population:
        raise ValueError(f"scores come from {population!r} but the rule reads {rule.population!r}")
    missing = [c for c in rule.candidates if c not in scores]
    if missing:
        raise ValueError(f"no score for candidates {missing}")
    vals = [float(scores[c]) for c in rule.candidates]
    if any(v != v or v in (float("inf"), float("-inf")) for v in vals):
        raise ValueError("a candidate score is not finite (a failed candidate must be scored as a loss by the caller's declared rule)")
    best = min(vals)
    tied = [c for c, v in zip(rule.candidates, vals) if v == best]
    if rule.tie_break.startswith("prefer:"):
        pref = rule.tie_break.split(":", 1)[1]
        pick = next((c for c in tied if str(c) == pref), tied[0])
    elif rule.tie_break == "first":
        pick = tied[0]
    else:
        raise ValueError(f"unknown tie_break {rule.tie_break!r}")
    return {"rule": rule.to_dict(), "selected": pick, "scores": {str(c): v for c, v in zip(rule.candidates, vals)}, "tied": [str(c) for c in tied],
            "population": population}


NAMED_RULES: Mapping[str, dict[str, Any]] = {
    "rule:h0_lr": {"candidates": (3e-4, 1e-3), "objective": "mean dev error over the R50 / H / CL dev views after 100 epochs (seed 9101)",
                   "tie_break": "prefer:0.001", "population": "dev_val"},
    "rule:cov_reg_grid": {"candidates": "configs/paper/october/classical.yaml covariance.regs", "objective": "mean validation relative L2 over the selection views",
                          "tie_break": "first", "population": "validation"},
    "rule:v4_top2": {"objective": "validation error at 20,000 updates; top-2 recipes", "population": "validation"},
    "rule:st5_chooser": {"objective": "lowest validation selection_score; a failed run loses; ties n1 > m1 > n3", "population": "validation"},
    "rule:pf5_recipe": {"objective": "development rollout error (seed 1101)", "population": "dev_val"},
    "rule:pf5_policy": {"objective": "development forecast error of the parameter policy", "population": "dev_val"},
    "rule:pf5_encoder": {"objective": "development forecast error over the three primary views, seed 1101", "population": "dev_val"},
    "rule:gappy_rank_reg": {"objective": "validation relative L2 over the rank x reg grid", "population": "validation"},
    "rule:rino_r6": {"objective": "900-record validation error of the preregistered recipes", "population": "validation"},
    "rule:sdift_t": {"objective": "dev-val error, T <= 2", "population": "dev_val"},
    "rule:fc5_cno_h0": {"objective": "H0 rule on the FC5 CNO development training", "population": "dev_val"},
}


# ---------------------------------------------------------------------------------------------------------------- scrub
_PATH = re.compile(r"(/lustre/[^\s\"']+|/home/[^\s\"']+|/scratch/[^\s\"']+|[A-Za-z]:[\\/][^\s\"']+)")
SCRUB_KEYS = ("host", "hostname", "user", "account", "job", "slurm_job_id", "partition", "node")


def scrub(obj: Any, *, extra_names: Sequence[str] = ()) -> Any:
    """Copy of a receipt with hostnames, account names, job ids and absolute paths replaced by placeholders."""
    names = {socket.gethostname(), os.environ.get("USER", ""), os.environ.get("USERNAME", "")} | set(extra_names)
    names = {n for n in names if n and len(n) > 2}

    def s(x):
        if isinstance(x, Mapping):
            return {k: ("<scrubbed>" if str(k).lower() in SCRUB_KEYS else s(v)) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [s(v) for v in x]
        if isinstance(x, str):
            y = _PATH.sub("<path>", x)
            for n in names:
                y = y.replace(n, "<name>")
            return y
        return x
    return s(obj)


__all__ = ["FrozenRule", "NAMED_RULES", "RULE_SCHEMA", "SelectionRule", "canonical_json", "code_sha", "freeze", "require_frozen", "scrub",
           "select", "sha256_file", "sha256_text", "utc", "write_once_json"]
