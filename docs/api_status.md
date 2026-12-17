# API status of `pdeobs.bench` (implemented / tested / replay-verified / accessible / released)

This page separates what is implemented from what has been verified and from what has been released. A test that passes
on one commit does not certify every component or every historical run; a catalogue entry is not proof of availability
or of scientific qualification; a compatible data adapter is not proof that a checkpoint generalizes.

**Machine differences.** A replayed value that differs from the stored one by less than 1 % (relative) when the code is
identical is classified as a machine / numeric-environment difference (other CPU, BLAS / LAPACK build, kernel choice,
thread count), not as a failure. Such differences are still recorded with their maxima.

The catalogue (`python -m pdeobs.bench list`, `B.describe("<id>")`) holds the per-component status and receipt status.
This page summarizes them by part.

## Status by part

| Part | Components | Implemented | Tested (repository suite) | Replay-verified against stored results | In this repository | In a tagged release |
|---|---|---|---|---|---|---|
| Phase 1 (`bench_*`) | catalogue, data, observation, evaluation, statistics, rules, three analyses | yes | yes | yes: every phase-1 path has a passing receipt (R01-R03, R16 and the c147 measurement-interface verification) | yes | no |
| Phase 2a | classical references M08-M10, evaluation plans O06-O09 / O15, training policies T03-T06, XW256 regions O12 | yes | yes | yes: P2-A5 passed; P2-A2 / P2-A3 reproduce the stored classical outputs; the remaining differences are rounding flips in the last stored decimal (machine differences, counted with maxima) | yes | no |
| Phase 2b | KS 1-D data and layouts, 1-D networks with their gate, PF5 references, PDE-FIND hybrid, full-state control | yes | yes | yes: P2-B1 (campaign fixtures, bitwise), P2-B4 (hybrid evaluation within 1e-6 on every record); P2-B0 reports a mismatch that P2-B1 decides | yes | no |
| Phase 2c | CNO classic / Senseiver fail-closed adapters, campaign bridge, RINO v1 / v2, SDIFT readers, SUB, OVERLAP, INFO-EXT, INFO-fix, E1 / E2 / E5 | yes | yes | yes: P2-C2, P2-C3 and the GPU forward checks P2-G0 to P2-G3; the x5B RINO replay differs from the stored values by at most 9.7e-5 (a machine difference, recorded) | yes | no |
| Phase 3a | `bench.load`: October FNO (M03), Voronoi-CNN (M04), REV-REAL loader | yes | yes | planned: receipt R05 (`reproduce/bench/receipts_p3a.md`) | yes | no |
| Phase 3b | observation-only retrieval M12, health checks T09, suites `e5compose` / `v2eval7_prefix_pass250`, `mix:mixed_nine_views` | yes | yes | planned: P3B-M1, T1-T3, S1, S2, O1 (`reproduce/bench/receipts_p3b.md`) | yes | no |
| Phase 3c | cost timing A06, T7 / E4 confirmation statistics A10 | yes | yes | planned: R04 (T7 / E4) and R19 (`reproduce/bench/receipts_p3c.md`) | yes | no |
| Phase 3d | x5 policies and choosers T07, STATIC-5 / FORECAST-5 / REAL-5 aggregations A13, October old-data results reader T02 | yes | yes | planned: the STATIC-5 part of R04, the FC5 parts of R11, the A13 replays (`reproduce/bench/receipts_p3d.md`) | yes | no |

Not served by an executable path (results only or status only): SDIFT (F05, no licence), D07, D12, A14 (counts), I06
(excluded), and the old-data H-block training itself (T02 stays the campaign bridge; its results are read by
`bench.results_oct_old`).

## Test record of this revision

Repository suite on a CPU-only node (4x V100S node, no GPU requested), Python 3.11.5, numpy 2.4.6, scipy 1.17.1,
torch 2.7.1, h5py 3.16.0, pytest 9.2.0, with the campaign-code fixtures enabled (October code and stack, follow-up code
and stack, five-family code, expansion code) and the paper temporal data:

- `tests/` without the part-B campaign file: 1,251 passed, 72 skipped, and 1 machine difference (below).
- `tests/test_bench_p2b_campaign.py` with the follow-up stack (the phase-2 setting): 8 passed.
- Machine difference: `test_bench_p2c_rino.py::test_fixture_diagnostics_and_rules_equal_rex` checks a float64 least-squares
  map computed in two processes for exact equality; on this node 77 of 100 values differ by at most 1.8e-15 (relative
  5.6e-14). Every other comparison of the test is bitwise equal, the two implementations are textually identical, and
  the same test passed bitwise in the phase-2 cluster run. The exact-equality criterion of the test is left unchanged.
- Skips are data-gated tests whose stores were not mounted on that node (V2 store, October run roots, follow-up and
  expansion results, PF5 results, REV-REAL store, pinned CNO / Senseiver checkouts). A skip is not a pass; these tests and
  the phase-3 receipts run in the cluster job described in the receipt plans.
