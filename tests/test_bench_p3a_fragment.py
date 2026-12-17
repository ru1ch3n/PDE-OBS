"""The phase-3a merge fragment (src/pdeobs/bench/_fragments/p3a.json) names existing components, importable modules and
functions, and registry keys; the source digests recorded by pdeobs.bench.load equal the files of this tree; after the
merge the cards M03 / M04 are served (status bench, receipt R05 planned) and every registry entry of the fragment is in
the catalogue (synthetic; no data). The after-merge test fails until the fragment is applied."""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

from pdeobs.bench import catalog as K

ROOT = Path(__file__).resolve().parents[1]
FRAGMENT = ROOT / "src" / "pdeobs" / "bench" / "_fragments" / "p3a.json"


def _load():
    return json.loads(FRAGMENT.read_text(encoding="utf-8"))


def test_fragment_cards_point_to_existing_components_modules_and_functions():
    frag = _load()
    assert frag["schema"] == "pdeobs-bench-fragment/1" and frag["part"] == "p3a"
    owned = {c["id"] for c in frag["components"]}
    shared = {c["id"] for c in frag["shared_cards"]}
    assert owned == {"M03", "M04"} and not owned & shared
    for m in frag["modules"]:
        importlib.import_module(m["module"])
        assert (ROOT / m["file"]).is_file(), m["file"]
        assert set(m["components"]) <= set(K.COMPONENTS) and set(m.get("shared_cards", [])) <= shared, m["module"]
    keys = {e["key"] for e in frag["registry_entries"]}
    for c in frag["shared_cards"]:
        assert c["id"] in K.COMPONENTS and not {"status", "receipts", "receipt_status"} & set(c), c["id"]
        mod = importlib.import_module(c["module"])
        assert all(hasattr(mod, fn) for fn in c["functions"]) and set(c["registry_entries"]) <= keys, c["id"]
    for c in frag["components"]:
        assert c["id"] in K.COMPONENTS and c["tier"] == K.COMPONENTS[c["id"]].tier and c["status"] == "bench", c["id"]
        assert set(c["receipts"]) == {"R05"} and c["receipt_status"] == "planned (phase-3 cluster checks)", c["id"]
        mod = importlib.import_module(c["module"])
        for fn in c["functions"]:
            if ":" in fn:
                name, attr = fn.split(":", 1)
                assert hasattr(importlib.import_module(name), attr), (c["id"], fn)
            else:
                assert hasattr(mod, fn), (c["id"], fn)
    m04 = next(c for c in frag["components"] if c["id"] == "M04")
    assert "Apache-2.0" in m04["licence"] and "academic research use only" in m04["licence"]
    from pdeobs.bench import cli_p3a
    assert set(cli_p3a.COMMANDS) == {c["command"].split()[3] for c in frag["cli"] if c["command"].startswith("python -m pdeobs.bench ")}


def test_recorded_source_digests_match_this_tree():
    from pdeobs.bench import load as L
    checked = 0
    for rel, rec in L.SOURCES.items():
        if rel.split("/", 1)[0] in ("src", "reproduce", "configs"):
            assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == rec["sha256"], rel
            checked += 1
    assert checked == 11
    frag = _load()
    assert {s["path"]: s["sha256"] for s in frag["sources"]} == {k: v["sha256"] for k, v in L.SOURCES.items()}


def test_fragment_is_applied_after_the_merge():
    frag = _load()
    for c in frag["components"]:
        card = K.COMPONENTS[c["id"]]
        assert card.status == "bench" and card.implementation == c["implementation"], c["id"]
        assert card.receipt_status == c["receipt_status"] and tuple(card.receipts) == tuple(c["receipts"]), c["id"]
    assert "academic research use only" in K.COMPONENTS["M04"].licence
    for e in frag["registry_entries"]:
        assert e["kind"] in K.REGISTRY_KINDS and e["component"] in K.COMPONENTS and e["status"] in K.STATUSES, e["key"]
        got = K.REGISTRIES[e["kind"]].get(e["key"])
        assert (got.component, got.status) == (e["component"], e["status"]), (e["key"], got.component, got.status)
    from pdeobs import bench as B
    assert B.require("method:fno_v2").id == "M03" and B.require("method:voronoi_cnn").id == "M04"
    assert callable(B.load) and B.load.load_run is not None
