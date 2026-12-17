"""The part-p3d merge fragment (src/pdeobs/bench/_fragments/p3d.json) names existing components, importable modules and functions,
and registry keys; after the merge the cards and registry entries of the fragment are in the catalogue (synthetic; no data)."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from pdeobs.bench import catalog as K

FRAGMENT = Path(__file__).resolve().parents[1] / "src" / "pdeobs" / "bench" / "_fragments" / "p3d.json"


def _load():
    return json.loads(FRAGMENT.read_text(encoding="utf-8"))


def _function_exists(default_module, fn: str) -> bool:
    if ":" in fn:
        mod, name = fn.split(":", 1)
        return hasattr(importlib.import_module(mod), name)
    return hasattr(default_module, fn)


def test_fragment_cards_modules_functions_and_registry_keys():
    frag = _load()
    assert frag["schema"] == "pdeobs-bench-fragment/1" and frag["part"] == "p3d" and frag["base_commit"] == "ba7517a"
    for m in frag["modules"]:
        importlib.import_module(m["module"])
        assert (FRAGMENT.parents[4] / m["file"]).is_file(), m["file"]
        assert set(m["components"]) <= set(K.COMPONENTS), m["module"]
    assert {c["id"] for c in frag["components"]} == {"T02", "T07", "A13"}
    for c in frag["components"]:
        assert c["id"] in K.COMPONENTS and c["tier"] in K.TIERS and c["status"] in K.STATUSES and c["availability"] in K.AVAILABILITY, c["id"]
        assert set(c["receipts"]) <= {f"R{i:02d}" for i in range(1, 20)}, c["id"]
        assert c["receipt_status"] == "planned (phase-3 cluster checks)"
        mod = importlib.import_module(c["module"])
        missing = [fn for fn in c["functions"] if not _function_exists(mod, fn)]
        assert not missing, (c["id"], missing)
        assert importlib.import_module(c["implementation"]) is not None
    for e in frag["registry_entries"]:
        assert e["kind"] in K.REGISTRY_KINDS and e["component"] in K.COMPONENTS and e["status"] in K.STATUSES, e["key"]
        if not e.get("new"):
            K.REGISTRIES[e["kind"]].get(e["key"])                 # an existing key must already be registered
    for name in frag["init_exports"]["modules"]:
        importlib.import_module("pdeobs.bench." + name)
    for key, (module, selector) in frag["analyses_init"]["ENTRIES"].items():
        m = importlib.import_module("pdeobs.bench.analyses." + module)
        assert m.run({"analysis": selector, "step": "describe"})["study"] == key
    cli = importlib.import_module("pdeobs.bench.cli_p3d")
    assert set(cli.COMMANDS) == {"x5", "oct-old"} and callable(cli.add_parsers) and callable(cli.dispatch)
    assert (FRAGMENT.parents[4] / frag["docs"]["file"]).is_file() and (FRAGMENT.parents[4] / frag["receipts_doc"]).is_file()
    for t in frag["tests"]:
        assert (FRAGMENT.parents[4] / t["file"]).is_file(), t["file"]


def test_after_the_merge_the_cards_and_entries_follow_the_fragment():
    frag = _load()
    if K.COMPONENTS["A13"].status != "bench":
        pytest.skip("the p3d fragment is not merged into catalog.py yet (this checks the merged state)")
    for c in frag["components"]:
        card = K.COMPONENTS[c["id"]]
        assert (card.tier, card.availability, card.status, card.implementation) == (c["tier"], c["availability"], c["status"], c["implementation"])
        assert card.receipt_status == c["receipt_status"]
    for e in frag["registry_entries"]:
        got = K.REGISTRIES[e["kind"]].get(e["key"])
        assert got.status == e["status"] and got.component == e["component"], e["key"]
    from pdeobs.bench import analyses as A
    assert {"static5", "forecast5", "real5"} <= set(A.EXECUTABLE)
