"""Per-record tables (schema ``pdeobs-per-record/1``) and readers of the stored per-record layouts (component E08).

One row per (run, view, record, metric) with the labels that travel with every number: cohort, method, method status,
policy, seed, dataset, part, view, sample id, parent id, regime, metric, value, status and permissions. A non-finite
value is kept with ``status = "failed"``; nothing is dropped and denominators never change.

Readers (read only; files are never modified):
  read_october_per_record   October exports ``per_record/<suite>.csv.gz`` (run_id, view, sample_id, error)
  read_grid_per_identity    grid ``per_identity_<pde>.jsonl.gz`` (model, test_view, identity, rel_l2_joint[, rel_l2_by_horizon])
  read_rev_csv              follow-up ``rev_*`` per-record csv(.gz) (task, view, noise, sample_id, regime, rel_l2)
  read_score_json           rev8k block score files ``<view>.score.json`` (per_record [[id, error], ...])
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = "pdeobs-per-record/1"
COLUMNS = ("run_id", "cohort", "method", "method_status", "policy", "seed", "dataset", "part", "view", "sample_id", "parent_id", "regime",
           "metric", "value", "status", "permissions")


class PoolingError(ValueError):
    """An aggregate that would pool cohorts, rank a privileged diagnostic or mix populations."""


def _open(path: str | Path):
    p = str(path)
    return gzip.open(p, "rt", encoding="utf-8", newline="") if p.endswith(".gz") else open(p, "r", encoding="utf-8", newline="")


def _f(x: Any) -> float:
    if x is None or x == "":
        return float("nan")
    return float(x)


@dataclass
class PerRecordTable:
    rows: list[dict[str, Any]] = field(default_factory=list)
    source: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.rows)

    def add(self, **row: Any) -> None:
        unknown = set(row) - set(COLUMNS)
        if unknown:
            raise ValueError(f"unknown per-record columns {sorted(unknown)}")
        r = {c: row.get(c) for c in COLUMNS}
        v = _f(r["value"])
        r["value"] = v
        r["status"] = r.get("status") or ("ok" if math.isfinite(v) else "failed")
        self.rows.append(r)

    def filter(self, **eq: Any) -> "PerRecordTable":
        return PerRecordTable([r for r in self.rows if all(r.get(k) == v for k, v in eq.items())], dict(self.source))

    def view(self, view: str) -> "PerRecordTable":
        return self.filter(view=view)

    def distinct(self, column: str) -> list[Any]:
        return sorted({r.get(column) for r in self.rows}, key=lambda x: (x is None, str(x)))

    def values(self, *, metric: str | None = None) -> dict[str, float]:
        """{sample_id: value} of a table holding one run, one view and one metric (refuses anything else)."""
        t = self if metric is None else self.filter(metric=metric)
        for col in ("run_id", "view", "metric", "cohort"):
            vals = t.distinct(col)
            if len(vals) > 1:
                raise PoolingError(f"values() needs one {col}; the table holds {vals[:5]} (filter first)")
        out: dict[str, float] = {}
        for r in t.rows:
            sid = str(r["sample_id"])
            if sid in out:
                raise ValueError(f"record {sid} occurs twice in one (run, view, metric) block")
            out[sid] = r["value"]
        return out

    def labels(self) -> dict[str, Any]:
        return {c: self.distinct(c) for c in ("cohort", "method", "method_status", "permissions", "part")}

    def write(self, path: str | Path) -> Path:
        target = Path(path)
        if target.exists():
            raise FileExistsError(f"refusing to overwrite {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(COLUMNS)
        for r in self.rows:
            w.writerow(["" if r.get(c) is None else (json.dumps(r[c]) if isinstance(r[c], (list, tuple, dict)) else r[c]) for c in COLUMNS])
        data = buf.getvalue().encode("utf-8")
        if str(target).endswith(".gz"):
            with gzip.open(target, "wb") as fh:
                fh.write(data)
        else:
            target.write_bytes(data)
        return target


def read_table(path: str | Path) -> PerRecordTable:
    """A table written by :meth:`PerRecordTable.write` (schema pdeobs-per-record/1)."""
    t = PerRecordTable(source={"path": str(path), "layout": SCHEMA})
    with _open(path) as fh:
        rd = csv.DictReader(fh)
        missing = set(COLUMNS) - set(rd.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: not a {SCHEMA} table (missing {sorted(missing)})")
        for r in rd:
            row = {c: (r[c] if r[c] != "" else None) for c in COLUMNS}
            if row["seed"] is not None:
                row["seed"] = int(row["seed"])
            if row["permissions"] and row["permissions"].startswith("["):
                row["permissions"] = tuple(json.loads(row["permissions"]))
            t.add(**row)
    return t


def read_october_per_record(path: str | Path, run_ids: Iterable[str] | None = None, *, cohort: str | None = None, part: str = "test",
                            labels: Mapping[str, Any] | None = None) -> PerRecordTable:
    """October export (columns run_id, view, sample_id, error). A repeated (run, view, sample) key is refused."""
    want = None if run_ids is None else set(run_ids)
    t = PerRecordTable(source={"path": str(path), "layout": "october per_record csv(.gz)"})
    seen = set()
    with _open(path) as fh:
        rd = csv.reader(fh)
        header = next(rd)
        col = {n: i for i, n in enumerate(header)}
        for need in ("run_id", "view", "sample_id", "error"):
            if need not in col:
                raise ValueError(f"{path}: column {need} missing (columns {header})")
        for row in rd:
            run = row[col["run_id"]]
            if want is not None and run not in want:
                continue
            key = (run, row[col["view"]], row[col["sample_id"]])
            if key in seen:
                raise ValueError(f"{path}: repeated per-record key {key}")
            seen.add(key)
            seed = None
            tail = run.rsplit("__s", 1)
            if len(tail) == 2 and tail[1].isdigit():
                seed = int(tail[1])
            t.add(run_id=run, cohort=cohort or run.split("__", 1)[0], seed=seed, part=part, view=key[1], sample_id=key[2],
                  metric="rel_l2", value=_f(row[col["error"]]), **dict(labels or {}))
    return t


def read_grid_per_identity(path: str | Path, *, horizons: bool = False, labels: Mapping[str, Any] | None = None) -> PerRecordTable:
    """Grid per-identity export (one JSON object per line: model '<pde>/<method>/<train view>', test_view, identity,
    rel_l2_joint, rel_l2_by_horizon for rollouts). ``horizons`` adds one row per horizon (metric rel_l2_h<k>)."""
    t = PerRecordTable(source={"path": str(path), "layout": "grid per_identity jsonl.gz"})
    seen = set()
    with _open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["model"], r["test_view"], r["identity"])
            if key in seen:
                raise ValueError(f"{path}: duplicate identity {key}")
            seen.add(key)
            pde, method, train = r["model"].split("/")
            base = dict(run_id=r["model"], cohort="s_grid", method=method, policy=f"specialist:{train}", dataset=f"paper:{pde}", part="test",
                        view=r["test_view"], sample_id=r["identity"], **dict(labels or {}))
            t.add(metric="rel_l2_joint", value=_f(r["rel_l2_joint"]), **base)
            if horizons and r.get("rel_l2_by_horizon") is not None:
                for h, v in enumerate(r["rel_l2_by_horizon"]):
                    t.add(metric=f"rel_l2_h{h + 1}", value=_f(v), **base)
    return t


def read_rev_csv(path: str | Path, *, cohort: str = "rev", labels: Mapping[str, Any] | None = None) -> PerRecordTable:
    """Follow-up per-record files (columns task, view, noise, sample_id, regime, rel_l2); the noise level is kept in the view
    label as '<view>__noise<level>' (rino30 labels) so clean and noisy blocks never mix."""
    t = PerRecordTable(source={"path": str(path), "layout": "rev_* per-record csv(.gz)"})
    with _open(path) as fh:
        rd = csv.DictReader(fh)
        for need in ("task", "view", "sample_id", "rel_l2"):
            if need not in (rd.fieldnames or ()):
                raise ValueError(f"{path}: column {need} missing")
        for r in rd:
            nz = (r.get("noise") or "").strip()
            view = r["view"] if not nz else f"{r['view']}__noise{nz}"
            seed = None
            tail = r["task"].rsplit("__s", 1)
            if len(tail) == 2 and tail[1].isdigit():
                seed = int(tail[1])
            t.add(run_id=r["task"], cohort=cohort, seed=seed, part="test", view=view, sample_id=r["sample_id"], regime=r.get("regime"),
                  metric="rel_l2", value=_f(r["rel_l2"]), **dict(labels or {}))
    return t


def read_score_json(path: str | Path, *, run_id: str, view: str, cohort: str | None = None, labels: Mapping[str, Any] | None = None) -> PerRecordTable:
    """A rev8k block score file (``eval/<suite>/<view>.score.json``): valid blocks only; an invalid block raises.

    Both stored layouts are read: ``per_record`` entries ``[id, error]`` (the scorer's own output) and ``[id, error,
    regime]`` (the October evaluation blocks, which append the record's regime before writing the file). Rows keep the
    stored order, the stored error value exactly (as parsed from the file) and the stored regime when present; any other
    entry shape is refused."""
    sc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not sc.get("valid"):
        raise ValueError(f"{path}: the stored block is not valid ({sc.get('reason')})")
    t = PerRecordTable(source={"path": str(path), "layout": "rev8k score.json", "scorer_version": sc.get("scorer_version")})
    fixed = {k: v for k, v in dict(labels or {}).items() if k not in ("run_id", "cohort", "view", "sample_id", "metric", "value", "part", "regime")}
    for k, entry in enumerate(sc.get("per_record") or []):
        if not isinstance(entry, (list, tuple)) or len(entry) not in (2, 3):
            raise ValueError(f"{path}: per_record entry {k} is neither [id, error] nor [id, error, regime]: {entry!r}")
        regime = entry[2] if len(entry) == 3 else None
        t.add(run_id=run_id, cohort=cohort, view=view, sample_id=str(entry[0]), metric="rel_l2", value=_f(entry[1]), part="test",
              regime=None if regime is None else str(regime), **fixed)
    return t


def from_report(report, *, run_id: str, view: str, metric: str | None = None, cohort: str | None = None, part: str = "test",
                regimes: Mapping[str, str] | None = None) -> PerRecordTable:
    """A bench :class:`~pdeobs.bench.evaluate.ScoreReport` as a per-record table (labels from the report)."""
    lab = report.labels
    t = PerRecordTable(source={"scorer": report.scorer})
    metrics = [metric] if metric else list(report.summaries.get("metrics", []))
    for sid, row in report.per_record.items():
        for m in metrics:
            t.add(run_id=run_id, cohort=cohort or lab.get("cohort"), method=lab.get("method"), method_status=lab.get("method_status"),
                  permissions=tuple(lab.get("permissions") or ()), part=part, view=view, sample_id=sid,
                  regime=(regimes or {}).get(sid), metric=m, value=row.get(m))
    return t


__all__ = ["COLUMNS", "PerRecordTable", "PoolingError", "SCHEMA", "from_report", "read_grid_per_identity", "read_october_per_record",
           "read_rev_csv", "read_score_json", "read_table"]
