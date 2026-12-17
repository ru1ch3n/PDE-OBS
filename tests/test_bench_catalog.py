"""pdeobs.bench catalogue and key grammar (synthetic; no data needed)."""
from __future__ import annotations

import warnings

import pytest

from pdeobs import bench as B
from pdeobs.bench import catalog as K
from pdeobs.bench import keys

# Appendix A of the API coverage inventory (2026-11-10): the 91 census study ids, kept here as an independent fixture.
CENSUS_STUDIES = """ARCHIVE-448 E1 E2 E3 E4 E5 E6 FAIL-AUDIT H0 H1 H2/P2 H3 H4 H5 H6 H7 H8 N1 N2 N3 N4 N5 N6 N7 N8 P3 P4 P4n-OCT P5 P6 P7
P8.2 PATH-D PF5 REBUTTAL-ACCOUNTING REPAIR-CNO2 REPAIR-FNO8 REV-BROAD REV-INFO REV-INFO-EXT REV-OVERLAP REV-PDEFIND REV-REAL REV-RINO
REV-SDIFT REV-SUB RPB S-GRID S-GRID-STATDIAG S-MIX5 S-SUB117 SEPT-PREDVERIFY SUPP-1001 SW-ANON SW-DEPOSITS SW-EQ17 SW-FULLTEST SW-LICENCE
SW-REBTESTS SW-RELEASE-1028 T7 T8 V2-BURGERS V2DATA V2dev V4-A V4-B V4-C V4-D V4-E V4-P6 V4-P7 V4CLS X5-FC5 X5-FC5-CTRL X5-INFO
X5-INFO-I1 X5-INFO-I2 X5-INFO-I3 X5-L11 X5-LEDGER X5-REAL5 X5-ST5 X5-STAGEA-RINO X5-STAGEA-SDIFT X5-STAGEA2 X5-STAGED X5-STAGEF-COST
X5-STAGEF-DEPLOY X5-STAGEF-OVERLAP X5-STAGEF-SUB""".split()
GROUP_COUNTS = {"datasets": 12, "observations": 15, "static_methods": 12, "forecasting": 10, "training": 9, "evaluation": 11,
                "analyses": 14, "infrastructure": 6}
RECEIPTS = {f"R{i:02d}" for i in range(1, 20)} | {"c147"}


def test_catalogue_covers_all_89_components_in_their_groups():
    assert len(K.COMPONENTS) == 89
    counts = {}
    for c in K.COMPONENTS.values():
        counts[c.group] = counts.get(c.group, 0) + 1
    assert counts == GROUP_COUNTS
    ids = sorted(K.COMPONENTS)
    for letter, n in (("D", 12), ("O", 15), ("M", 12), ("F", 10), ("T", 9), ("E", 11), ("A", 14), ("I", 6)):
        assert [i for i in ids if i[0] == letter] == [f"{letter}{k:02d}" for k in range(1, n + 1)]


def test_every_card_is_complete_and_uses_the_declared_vocabularies():
    for c in K.COMPONENTS.values():
        assert c.tier in K.TIERS, c.id
        assert c.availability in K.AVAILABILITY, c.id
        assert c.status in K.STATUSES, c.id
        assert c.licence and c.redistribution and c.status_note, c.id
        assert set(c.receipts) <= RECEIPTS, c.id
        assert set(c.permissions) <= set(K.PERMISSIONS), c.id
        assert set(c.cohorts) <= set(K.COHORTS), c.id
        if c.method_status is not None:
            assert c.method_status in K.METHOD_STATUSES, c.id
        if c.status == "bench":
            # served by pdeobs.bench; the one exception of the design's module map is the XW256 region module of the
            # measurement interface (O12, phase 2a: src/pdeobs/measurements/regions.py)
            assert c.implementation.startswith("pdeobs.bench") or (c.id == "O12" and c.implementation == "pdeobs.measurements.regions"), c.id


def test_catalogue_is_complete_against_the_census_study_list():
    assert len(CENSUS_STUDIES) == 91
    assert sorted(K.STUDY_COMPONENTS) == sorted(CENSUS_STUDIES)
    for study, comps in K.STUDY_COMPONENTS.items():
        assert comps, study
        for c in comps:
            assert c in K.COMPONENTS or c in K.STUDY_STATUS, (study, c)
    for sid in ("H4", "H6", "REV-BROAD"):
        assert all(c in K.STUDY_STATUS for c in K.STUDY_COMPONENTS[sid])
    assert K.COMPONENTS["D07"].status == "status" and K.COMPONENTS["D12"].status == "status"


def test_registry_entries_point_to_existing_components():
    for kind in K.REGISTRY_KINDS:
        for e in K.list_entries(kind):
            assert e.component in K.COMPONENTS, e.key
            assert e.status in K.STATUSES, e.key
            assert ":" in e.key


def test_tiers_and_licence_conditions_of_the_restricted_components():
    sdift = K.COMPONENTS["F05"]
    assert sdift.tier == "R" and sdift.availability == "results_only" and "withheld" in sdift.redistribution
    assert K.COMPONENTS["M05"].availability == "adapter" and "NVIDIA" in K.COMPONENTS["M05"].licence
    assert "academic" in K.COMPONENTS["M04"].licence
    assert K.COMPONENTS["I06"].status == "excluded"
    assert "CC BY-NC" in K.COMPONENTS["D11"].licence and "CC BY 4.0" in K.COMPONENTS["D08"].licence
    with pytest.raises(K.Unavailable, match="withheld"):
        B.require("grid:jeno")
    # phase 2, part C: the card is executable through the fail-closed adapter; the adapter itself refuses without a lock
    assert B.require("method:cno_classic").availability == "adapter"
    from pdeobs.bench.adapters.upstream import CNO_PIN, UpstreamUnpinned, expected_digests
    with pytest.raises(UpstreamUnpinned):
        expected_digests(CNO_PIN, None)
    # since the phase-3 merge no card and no registry entry is still planned (status phase2): A06 (p3c) and A13 (p3d) serve
    # their analysis keys, T02 is results_only (p3d); the non-executable paths are results-only, withheld, status, excluded
    assert [c.id for c in K.list_cards(status="phase2")] == []
    assert [e.key for kind in K.REGISTRY_KINDS for e in K.list_entries(kind) if e.status == "phase2"] == []
    assert B.require("analysis:cost").id == "A06" and B.require("analysis:static5").id == "A13"
    with pytest.raises(K.Unavailable, match="results-only"):
        B.require("method:sdift_local")
    with pytest.raises(K.Unavailable, match="results-only"):
        B.require("component:t02")                                   # October old-data H-blocks: a results reader only


def test_require_returns_the_card_of_executable_components():
    assert B.require("O08").id == "O08"
    assert B.require("scorer:rev8k_strict_v1").id == "E02"
    assert B.require("method:measured_fno").status == "existing"
    assert B.describe("component:a03").id == "A03"


def test_ambiguous_and_confusable_labels_are_refused():
    with pytest.raises(keys.AmbiguousKey):
        B.describe("U256")                      # v2:U256 vs piv:U256
    with pytest.raises(keys.AmbiguousKey):
        B.describe("MXR3")                      # old MXR3 vs MXR3_K256
    with pytest.raises(keys.AmbiguousKey):
        B.describe("MXR2")                      # REAL MXR2 vs RPB MXR2_K256
    with pytest.raises(keys.AmbiguousKey):
        B.describe("P4n")                       # October vs November P4n
    assert B.describe("v2:U256").component == "O04"
    assert B.describe("mix:MXR3_K256").component == "O05"
    assert B.describe("mix:old_MXR3").component == "O03"


def test_aliases_are_one_directional_and_announced():
    with pytest.warns(keys.AliasNotice, match="senseiver_v2"):
        e = B.describe("method:senseiver")
    assert e.key == "method:senseiver_v2"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert B.describe("method:senseiver_v2").key == "method:senseiver_v2"


def test_key_grammar_normalises_and_rejects_malformed_keys():
    assert keys.split_key("V2:C256") == ("v2", "c256")
    assert keys.canonical("mix:MXR6_K256_K1024") == "mix:mxr6_k256_k1024"
    for bad in ("", "a:b:c", ":x", "x:"):
        with pytest.raises(keys.BenchKeyError):
            keys.split_key(bad)
    reg = keys.KeyedRegistry("demo")
    reg.add("a:x", 1)
    reg.add("b:x", 2)
    reg.add("a:y", 3)
    assert reg.get("y") == 3
    with pytest.raises(keys.AmbiguousKey):
        reg.get("x")
    with pytest.raises(keys.BenchKeyError):
        reg.add("A:X", 4)


def test_filters_and_generated_catalogue_page():
    assert {c.id for c in B.list("datasets")} == {f"D{i:02d}" for i in range(1, 13)}
    assert all(c.availability == "adapter" for c in B.list(availability="adapter"))
    assert "A03" in {c.id for c in B.list(study="X5-STAGEF-DEPLOY")}
    md = B.catalog_markdown()
    for cid in K.COMPONENTS:
        assert f"| {cid} |" in md
    c = B.counts()
    assert c["components"] == 89 and c["studies"] == 91


def test_bench_leaves_the_global_registries_unchanged():
    from pdeobs.registry import REGISTRIES
    assert set(REGISTRIES) == {"pdes", "settings", "masks", "methods", "metrics"}
    for reg in REGISTRIES.values():
        assert not any(name.startswith("bench") for name in reg.names())
