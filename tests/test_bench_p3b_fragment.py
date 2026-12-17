"""The phase-3b fragment (src/pdeobs/bench/_fragments/p3b.json) names existing components, importable modules and functions,
valid registry kinds and the CLI commands (synthetic; no data). After the merge step has applied it, its card statuses and
registry entries are in the catalogue (that test skips, with its reason, while the fragment is not applied yet: a skip is
not a pass)."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from pdeobs.bench import catalog as K

FRAGMENT = Path(__file__).resolve().parents[1] / "src" / "pdeobs" / "bench" / "_fragments" / "p3b.json"


def _load():
    return json.loads(FRAGMENT.read_text(encoding="utf-8"))


def test_fragment_names_existing_components_modules_and_functions():
    frag = _load()
    assert frag["schema"] == "pdeobs-bench-fragment/1" and frag["part"] == "p3b"
    for m in frag["modules"]:
        importlib.import_module(m["module"])
        assert (FRAGMENT.parents[4] / m["file"]).is_file(), m["file"]
        assert set(m["components"]) <= set(K.COMPONENTS), m["module"]
    owned = {c["id"] for c in frag["components"]}
    shared = {c["id"] for c in frag["shared_cards"]}
    assert not owned & shared and owned == {"M12", "T09"}
    for c in frag["components"]:
        assert c["id"] in K.COMPONENTS and c["tier"] in K.TIERS and c["status"] in K.STATUSES, c["id"]
        assert c["receipt_status"].startswith("planned"), c["id"]
        mod = importlib.import_module(c["module"])
        for fn in c["functions"]:
            if ":" in fn:
                name, attr = fn.split(":", 1)
                assert hasattr(importlib.import_module(name), attr), (c["id"], fn)
            else:
                assert hasattr(mod, fn), (c["id"], fn)
    for c in frag["shared_cards"]:
        assert c["id"] in K.COMPONENTS and not {"status", "receipts", "receipt_status"} & set(c), c["id"]
        mod = importlib.import_module(c["module"])
        assert all(hasattr(mod, fn) for fn in c["functions"]), c["id"]
    keys = {e["key"] for e in frag["registry_entries"]}
    for e in frag["registry_entries"]:
        assert e["kind"] in K.REGISTRY_KINDS and e["component"] in K.COMPONENTS and e["status"] in K.STATUSES, e["key"]
        if not e.get("new"):
            assert e["key"] in K.REGISTRIES[e["kind"]], e["key"]                   # an existing key changes status only
    assert {"method:retrieval_obs", "suite:e5compose", "suite:v2eval7_prefix_pass250", "mix:mixed_nine_views"} <= keys
    from pdeobs.bench import cli_p3b
    assert set(cli_p3b.COMMANDS) == {c["command"].split()[3] for c in frag["cli"]}


def test_diagnostic_rule_of_the_fragment():
    frag = _load()
    for e in frag["registry_entries"]:
        if e["kind"] == "methods":
            assert e["key"].startswith("method:") and e.get("method_status", "reference") != "privileged_diagnostic", e["key"]
        if e["key"] == "suite:e5compose":
            assert e["component"] == "F10" and "diag:" in e["note"]
    from pdeobs.bench.analyses import e125 as E
    assert all(v.startswith("diag:") for v in E.E5_ARMS.values())


def test_fragment_applied_after_the_merge():
    frag = _load()
    if K.COMPONENTS["M12"].status == "phase2":
        pytest.skip("fragment p3b not applied to catalog.py yet (merge step pending)")
    for c in frag["components"]:
        card = K.COMPONENTS[c["id"]]
        assert card.status == c["status"] and card.implementation == c["implementation"] and card.receipt_status == c["receipt_status"], c["id"]
    for e in frag["registry_entries"]:
        got = K.REGISTRIES[e["kind"]].get(e["key"])
        assert (got.component, got.status) == (e["component"], e["status"]), e["key"]
        if e.get("method_status"):
            assert got.method_status == e["method_status"], e["key"]
