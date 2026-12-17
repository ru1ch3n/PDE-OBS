"""The phase-2a merge fragment (src/pdeobs/bench/_fragments/p2a.json) names existing components, importable modules and
functions, and registry keys; after the phase-2 merge every registry entry of the fragment is in the catalogue with its
component and status, including the keys it declared new (synthetic; no data)."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

from pdeobs.bench import catalog as K

FRAGMENT = Path(__file__).resolve().parents[1] / "src" / "pdeobs" / "bench" / "_fragments" / "p2a.json"


def _load():
    return json.loads(FRAGMENT.read_text(encoding="utf-8"))


def test_fragment_cards_point_to_existing_components_modules_and_functions():
    frag = _load()
    assert frag["schema"] == "pdeobs-bench-fragment/1" and frag["part"] == "p2a"
    owned = {c["id"] for c in frag["components"]}
    shared = {c["id"] for c in frag["shared_cards"]}
    assert not owned & shared
    for m in frag["modules"]:
        importlib.import_module(m["module"])
        assert (FRAGMENT.parents[4] / m["file"]).is_file(), m["file"]
        assert set(m["components"]) <= set(K.COMPONENTS) and set(m.get("shared_cards", [])) <= shared, m["module"]
    keys = {e["key"] for e in frag["registry_entries"]}
    for c in frag["shared_cards"]:                       # append-only: another fragment (or phase 1) owns the card fields
        assert c["id"] in K.COMPONENTS and not {"status", "receipts", "receipt_status"} & set(c), c["id"]
        mod = importlib.import_module(c["module"])
        assert all(hasattr(mod, fn) for fn in c["functions"]) and set(c["registry_entries"]) <= keys, c["id"]
    for c in frag["components"]:
        assert c["id"] in K.COMPONENTS, c["id"]
        assert c["tier"] in K.TIERS and c["status"] in K.STATUSES, c["id"]
        assert set(c.get("receipts", [])) <= {f"R{i:02d}" for i in range(1, 20)} | {"c147"}, c["id"]
        mod = importlib.import_module(c["module"])
        for fn in c["functions"]:
            if ":" in fn:
                name, attr = fn.split(":", 1)
                assert hasattr(importlib.import_module(name), attr), (c["id"], fn)
            else:
                assert hasattr(mod, fn), (c["id"], fn)


def test_fragment_registry_entries_are_applied_after_the_merge():
    frag = _load()
    for e in frag["registry_entries"]:
        assert e["kind"] in K.REGISTRY_KINDS and e["component"] in K.COMPONENTS and e["status"] in K.STATUSES, e["key"]
        reg = K.REGISTRIES[e["kind"]]
        assert e["key"] in reg, e["key"]                                   # the keys declared new are registered now
        got = reg.get(e["key"])
        assert (got.component, got.status) == (e["component"], e["status"]), (e["key"], got.component, got.status)
        if e.get("method_status"):
            assert got.method_status == e["method_status"], e["key"]
    from pdeobs.bench import cli_p2a
    assert set(cli_p2a.COMMANDS) == {"plan", "plan-task", "policy", "classical"}
