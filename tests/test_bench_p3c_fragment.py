"""The phase-3c merge fragment (src/pdeobs/bench/_fragments/p3c.json) names existing components, importable modules and
functions, analysis entries, registry keys and command-line commands; the command line builds exactly the configs the API
receives. After the merge the cards, registry entries and the analysis dispatcher follow the fragment (that test skips
while A06 is still phase 2). Synthetic; no data."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import pytest

from pdeobs.bench import catalog as K

FRAGMENT = Path(__file__).resolve().parents[1] / "src" / "pdeobs" / "bench" / "_fragments" / "p3c.json"


def _load():
    return json.loads(FRAGMENT.read_text(encoding="utf-8"))


def test_fragment_names_existing_components_modules_functions_and_entries():
    frag = _load()
    repo = FRAGMENT.parents[4]
    assert frag["schema"] == "pdeobs-bench-fragment/1" and frag["part"] == "p3c"
    owned = {c["id"] for c in frag["components"]}
    shared = {c["id"] for c in frag["shared_cards"]}
    assert owned == {"A06", "A10"} and not owned & shared
    for m in frag["modules"]:
        importlib.import_module(m["module"])
        assert (repo / m["file"]).is_file(), m["file"]
        assert set(m["components"]) <= set(K.COMPONENTS) and set(m.get("shared_cards", [])) <= shared, m["module"]
    for c in frag["components"]:
        assert c["id"] in K.COMPONENTS and c["tier"] in K.TIERS and c["status"] in K.STATUSES, c["id"]
        assert set(c["receipts"]) <= {f"R{i:02d}" for i in range(1, 20)} and c["receipt_status"].startswith("planned"), c["id"]
        mod = importlib.import_module(c["module"])
        assert c["implementation"] == c["module"]
        for fn in c["functions"]:
            assert hasattr(mod, fn), (c["id"], fn)
        assert set(c.get("cohorts", [])) <= set(K.COHORTS)
    for c in frag["shared_cards"]:                       # append-only: another part (or phase 1) owns the card fields
        assert c["id"] in K.COMPONENTS and not {"status", "receipts", "receipt_status"} & set(c), c["id"]
        mod = importlib.import_module(c["module"])
        assert all(hasattr(mod, fn) for fn in c["functions"]), c["id"]
    for key, spec in frag["analyses"]["dispatch"].items():
        mod, fn = spec["entry"].split(":")
        assert callable(getattr(importlib.import_module(mod), fn)), key
        assert f"analysis:{key}" in K.REGISTRIES["analyses"], key
    for e in frag["registry_entries"]:
        assert e["kind"] in K.REGISTRY_KINDS and e["component"] in K.COMPONENTS and e["status"] in K.STATUSES and e["key"] in K.REGISTRIES[e["kind"]], e["key"]
    from pdeobs.bench import cli_p3c
    assert set(cli_p3c.COMMANDS) == {c["command"].split()[3] for c in frag["cli"]}
    for t in frag["tests"]:
        assert (repo / t["file"]).is_file(), t["file"]
    assert (repo / frag["docs"]["file"]).is_file() and (repo / frag["receipts"]["file"]).is_file()


def test_command_line_builds_the_api_configs():
    from pdeobs.bench import cli_p3c
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    cli_p3c.add_parsers(sub)
    a = ap.parse_args(["confirm", "t7", "--task", "T.json", "--root", "/oct", "--c1-csv", "c1.csv", "--exclude-models", "not_in_stored"])
    assert cli_p3c.config_of(a) == ("t7_confirm", {"analysis": "t7_confirm", "task": "T.json", "expected_n": 600, "per_regime": 200, "strict": True,
                                                   "require_complete": True, "root": "/oct", "stored_c1_csv": "c1.csv", "exclude_models": "not_in_stored"})
    a = ap.parse_args(["confirm", "e4", "--root", "/oct", "--published", "none", "--lenient"])
    assert cli_p3c.config_of(a) == ("e4_rpb_paired", {"analysis": "e4_rpb_paired", "task": None, "expected_n": 256, "strict": False,
                                                      "require_complete": False, "root": "/oct", "published": False})
    a = ap.parse_args(["cost", "check", "--rex-results", "/rex", "--pf5-roots", "/a:/b"])
    assert cli_p3c.config_of(a) == ("cost", {"mode": "check", "rex_results": "/rex", "pf5_roots": ["/a", "/b"]})
    a = ap.parse_args(["cost", "plan", "--stamp", "S", "--no-pf5"])
    assert cli_p3c.config_of(a) == ("cost", {"mode": "plan", "stamp": "S", "pf5": False})
    rep = cli_p3c.run_report("cost", {"mode": "protocol"}, None)
    assert rep["schema"] == "pdeobs-bench-analysis/1" and rep["analysis"] == "cost" and rep["mode"] == "protocol"
    assert cli_p3c._exit("fail") == 2 and cli_p3c._exit("pass") == 0 and cli_p3c._exit(None) == 0 and cli_p3c._exit("not_found") == 1


def test_fragment_is_applied_after_the_merge():
    frag = _load()
    if K.COMPONENTS["A06"].status != "bench":
        pytest.skip("the p3c fragment is not merged yet (A06 is still phase 2)")
    for c in frag["components"]:
        card = K.COMPONENTS[c["id"]]
        assert card.status == "bench" and card.implementation == c["implementation"] and card.receipt_status.startswith("planned"), c["id"]
        assert set(card.receipts) >= set(c["receipts"]), c["id"]
    for e in frag["registry_entries"]:
        got = K.REGISTRIES[e["kind"]].get(e["key"])
        assert (got.component, got.status) == (e["component"], e["status"]), e["key"]
    from pdeobs.bench import analyses as AN
    for key, spec in frag["analyses"]["dispatch"].items():
        assert key in AN.EXECUTABLE and AN.ENTRIES[key][1] == (spec.get("config_set") or {}).get("analysis"), key
        mod, _ = spec["entry"].split(":")
        assert mod == f"pdeobs.bench.analyses.{AN.ENTRIES[key][0]}", key
