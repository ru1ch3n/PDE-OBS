"""Catalogue of every PDE-OBS component (the 89 components of the API coverage inventory of 2026-11-10) and the
``namespace:label`` registries of :mod:`pdeobs.bench`.

A :class:`Card` exists for every component, executable or not: its tier, availability, phase-1 status, licence and
redistribution terms, information permissions, cohorts, studies and receipts. ``require(key)`` explains why something is
not executable (adapter, data, licence or decision missing) instead of failing silently.

Tiers (inventory section 1): P0 public already; P port into pdeobs; A fail-closed adapter to a pinned user checkout;
B campaign bridge (internal, receipts only); R results-only reader; X stays out.
Availability: public | adapter | bridge | results_only | withheld | status_only.
Status: ``bench`` (served by pdeobs.bench: phase 1, phase 2 parts A / B / C, or phase 3 parts A / B / C / D),
``existing`` (documented public API outside bench, unchanged), ``phase2`` (planned; no card holds it since the phase-3
merge), ``results_only``, ``withheld``, ``status`` (no executable path), ``excluded``.
Receipts R01-R19 (inventory section 3.8) prove equivalence with the stored campaign results; ``receipt_status`` says
whether a receipt has run (``c147`` = verified by the measurement-interface replay) or is pending / planned (every
phase-2 card says ``planned`` until its cluster receipt exists; every phase-3 card says ``planned (phase-3 cluster
checks)``).

Phase 2 (merge of the fragments src/pdeobs/bench/_fragments/p2a.json, p2b.json, p2c.json): part A classical references,
evaluation plans, training policies and XW256 (bench.classical, bench.suites_p2, bench.policies, measurements.regions);
part B forecasting (bench.forecast); part C adapters, campaign bridge, RINO, SDIFT readers and the SUB / OVERLAP /
INFO-EXT / INFO-fix / E1 / E2 / E5 analyses (bench.adapters, bench.rino, bench.rino_store, bench.sdift, bench.analyses).

Phase 3 (merge of the fragments p3a.json, p3b.json, p3c.json, p3d.json):
  phase 3, part A: the October checkpoint loader (bench.load, bench.load_receipts; M03, M04)
  phase 3, part B: observation-only retrieval (bench.forecast.retrieval_obs; M12), health checks and the failure policy
                   (bench.health; T09), the suites e5compose / v2eval7_prefix_pass250 (bench.suites_p3) and the S-MIX5
                   training mixture mix:mixed_nine_views (bench.policies_p3)
  phase 3, part C: the COST timing protocol (bench.analyses.cost; A06) and the T7 / E4 confirmation statistics
                   (bench.analyses.confirm; A10)
  phase 3, part D (p3d): the x5 policies and choosers (bench.policies_x5; T07), the x5 study aggregations STATIC-5 /
                   FORECAST-5 / REAL-5 (bench.analyses.x5; A13) and the October old-data results reader
                   (bench.results_oct_old; T02, results only)
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping

from .keys import BenchKeyError, KeyedRegistry, split_key

CATALOG_VERSION = "pdeobs-bench-catalog/1"
TIERS = ("P0", "P", "A", "B", "R", "X")
AVAILABILITY = ("public", "adapter", "bridge", "results_only", "withheld", "status_only")
STATUSES = ("bench", "existing", "phase2", "results_only", "withheld", "status", "excluded")
METHOD_STATUSES = ("qualified", "labelled_adaptation", "unqualified", "privileged_diagnostic", "reference", "withheld")
PERMISSIONS = {"P-STAT": "static: partial solution values and coordinates at test; complete training targets",
               "P-FCST": "forecast: partial frame 0; frames 1-3 predicted",
               "P-FCST+u0": "P-FCST plus complete training-u0 supervision",
               "P-PARAM": "a parameter is supplied",
               "P-ORACLE": "true u0 or true parameters; diagnostics only",
               "P-FULLFIELD-TRAIN": "a dictionary fitted on complete training fields",
               "P-PRIOR-FRAMES": "a prior fitted on complete training frames 0-3",
               "P-MEAS": "measured target, withheld subset"}
COHORTS = {"s_grid": "September grid (441 rows)", "s_mix5": "S-MIX5 nine-view mixture study", "oct_old": "October old-data H-blocks",
           "oct_v2": "October V2 frozen recipes (P4 / P5 ...)", "oct_v4": "October method-tuned V4 recipes",
           "oct_posthoc": "post-hoc seeds s1104 / s1105 (never in means)", "path_d": "path-D retraining",
           "repair_nov": "November repairs (incl. November P4n)", "rev": "follow-up studies (rev_*)", "pf5": "PDE-FIND five-family cohort pf5-20261109",
           "x5": "expansion cohort x5-20261110", "supp1001": "SUPP-1001 (superseded)"}
GROUPS = {"D": "datasets", "O": "observations", "M": "static_methods", "F": "forecasting", "T": "training", "E": "evaluation",
          "A": "analyses", "I": "infrastructure"}

# licence / redistribution phrases
OWN = "PDE-OBS own code, MIT (LICENSE); the code licence does not cover data"
OWN_DATA = "own generated data; Hugging Face deposit ru1ch3n/PDE-OBS, terms declared at deposit (the code licence does not cover data)"
RPB_LIC = "CC BY 4.0 (Zenodo 10406879, md5 recorded); PDE-OBS does not redistribute: the user downloads and converts"
REAL_LIC = "CC BY-NC 4.0 (RealPDEBench rev 0ae44260); never redistributed; weights trained on it need a licence decision"
NO_REDIST = "nothing third-party is redistributed"


class Unavailable(RuntimeError):
    """The component exists in the catalogue but is not executable here; the message says why and what is needed."""


@dataclass(frozen=True)
class Card:
    """One catalogue entry."""

    id: str
    name: str
    group: str
    tier: str
    availability: str
    status: str
    status_note: str
    implementation: str
    api_today: str
    licence: str
    redistribution: str
    permissions: tuple[str, ...] = ()
    cohorts: tuple[str, ...] = ()
    receipts: tuple[str, ...] = ()
    receipt_status: str = "pending"
    method_status: str | None = None
    contract: str | None = None
    source: Mapping[str, str] = field(default_factory=dict)
    notes: str = ""
    entries: tuple[str, ...] = ()
    studies: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        return f"component:{self.id.lower()}"

    @property
    def executable(self) -> bool:
        return self.status in ("bench", "existing")

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "id": self.id, "name": self.name, "group": self.group, "tier": self.tier,
                "availability": self.availability, "status": self.status, "status_note": self.status_note,
                "implementation": self.implementation, "api_today": self.api_today, "licence": self.licence,
                "redistribution": self.redistribution, "permissions": list(self.permissions), "cohorts": list(self.cohorts),
                "receipts": list(self.receipts), "receipt_status": self.receipt_status, "method_status": self.method_status,
                "contract": self.contract, "source": dict(self.source), "notes": self.notes, "entries": list(self.entries),
                "studies": list(self.studies)}


def _c(id, name, tier, avail, status, note, impl, api, lic=OWN, redis=NO_REDIST, perms=(), cohorts=(), receipts=(), rstat=None,
       ms=None, contract=None, src=None, notes="") -> Card:
    if rstat is None:
        rstat = "pending (phase-1 cluster job)" if status == "bench" and receipts else ("phase 3" if receipts else "none planned")
    return Card(id=id, name=name, group=GROUPS[id[0]], tier=tier, availability=avail, status=status, status_note=note,
                implementation=impl, api_today=api, licence=lic, redistribution=redis, permissions=tuple(perms),
                cohorts=tuple(cohorts), receipts=tuple(receipts), receipt_status=rstat, method_status=ms, contract=contract,
                source=dict(src or {}), notes=notes)


P2 = "planned phase 2"
P2A = "planned (phase-2a cluster checks)"
P3 = "planned (phase-3 cluster checks)"          # receipt_status of every phase-3 card until its receipt has run
_COMPONENTS: tuple[Card, ...] = (
    # ------------------------------------------------------------------------------------------------ datasets
    _c("D01", "original 7 families + generator (128^2, 15 frames, S0-S9)", "P0", "public", "bench",
       "bench.data.dataset('paper:<pde>') over pdeobs.api.load_dataset", "pdeobs.bench.data.dataset", "DOC", OWN + "; " + OWN_DATA,
       cohorts=("s_grid", "s_mix5", "oct_old", "rev", "pf5", "x5"), receipts=(), contract="pdeobs-easy-api/v1"),
    _c("D02", "paper-evaluated slice 14,000 records; dev partition 1,500 / 300 (seed 9101)", "P0", "public", "bench",
       "bench.data.dev_partition over pdeobs.revision.contracts.dev_partition (identity split: pdeobs.splits)",
       "pdeobs.bench.data.dev_partition", "DOC+LIB", OWN + "; " + OWN_DATA, cohorts=("s_grid", "oct_old", "pf5", "x5"),
       contract="rev8k-contracts-D0001-v1"),
    _c("D03", "V2 static slices Poisson / Darcy x ell022 / ell009 / ell0025", "P0", "public", "bench",
       "bench.data.dataset('v2:<pde>_<ell>_ref128') over revision.data.v2_config / v2_split", "pdeobs.bench.data.dataset", "LIB+SCR",
       OWN + "; " + OWN_DATA, cohorts=("oct_v2", "oct_v4", "rev", "x5"), receipts=("R16",), contract="pdeobs.rev8k.v2.data/1"),
    _c("D04", "V2 NS slices (vorticity, u0 -> frames 1-3, __t4 view)", "P0", "public", "bench",
       "bench.data.dataset('v2:ns_<ell>_ref128')", "pdeobs.bench.data.dataset", "LIB+SCR", OWN + "; " + OWN_DATA,
       cohorts=("oct_v2", "oct_v4", "rev", "x5"), receipts=("R16",), contract="pdeobs.rev8k.v2.data/1"),
    _c("D05", "V2 resolution views 64^2 / 256^2 (Poisson rough, NS rough)", "P0", "public", "bench",
       "bench.data.dataset(..., grid=64 | 256)", "pdeobs.bench.data.dataset", "LIB+SCR", OWN + "; " + OWN_DATA,
       cohorts=("oct_v2",), receipts=("R16",)),
    _c("D06", "V2 confirmation set (200 sealed parents per regime)", "P0", "public", "bench",
       "bench.data.dataset(..., part='confirm'); the population is sealed: never used for a fit or a choice",
       "pdeobs.bench.data.dataset", "LIB", OWN + "; " + OWN_DATA, cohorts=("oct_v4",), receipts=("R16",)),
    _c("D07", "V2 Burgers (failed the numerical gate, never used)", "R", "status_only", "status",
       "status card: no executable path", "", "NO", OWN, cohorts=("oct_v2",)),
    _c("D08", "external RPB Poisson (64^2; 1,024 / 128 / 256 ID + 256 OOD)", "P0", "public", "bench",
       "bench.data.dataset('rpb:poisson_rpb_ref128') on the user's converted store (revision.external.rpb)",
       "pdeobs.bench.data.dataset", "LIB+SCR", RPB_LIC, "converter only; the RPB files are never redistributed",
       cohorts=("oct_v4", "x5"), receipts=("R16",), notes="the dataset id says ref128 but the stored grid is 64^2; grid=128 is refused"),
    _c("D09", "PF5 2D forecasting view of the paper data (frame 0 -> 1-3)", "P0", "public", "bench",
       "alias: the public rollout task view of D01 / D02 (bench.data.dataset('paper:<pde>', task='forecast'))",
       "pdeobs.bench.data.dataset", "DOC", OWN + "; " + OWN_DATA, cohorts=("pf5", "x5"), receipts=("R16",)),
    _c("D10", "KS native 1D pf5_ks_v1 (2,400 parents)", "P", "public", "bench",
       "bench.forecast.ks1d: port of pf5/ks.py (generator, frame-spacing qualification, store, receipt); grid kind grid:periodic_1d "
       "(PROVISIONAL label, PI decision 6, renamable through bench.forecast.grids); 1-D record contract pdeobs-bench-ks1d/1 (Inputs1D "
       "float64, Targets (N, 3, 128, 1))",
       "pdeobs.bench.forecast.ks1d", "NO", OWN, cohorts=("pf5", "x5"), receipts=("R10",),
       rstat="planned (phase-2 CPU job: store digest T0, regeneration T1, qualification T1)", contract="pdeobs-bench-ks1d/1",
       src={"ported_from": "pf5/ks.py@a735a9ec (bundle pf5_c26b64208ead); seed function reb/common.py::seed64@38e11b7c"},
       notes="regenerated by the ported generator (not deposited); the npz file digest changes between runs (zip time stamps), "
             "state_sha256 does not"),
    _c("D11", "measured cylinder PIV, RealPDEBench measured branch", "P0", "public", "bench",
       "bench.data.measured(...) over pdeobs.measurements.realpdebench (documented interface, verified by c147)",
       "pdeobs.bench.data.measured", "DOC", REAL_LIC, "adapter only; no data, converted package or store in any artifact",
       perms=("P-MEAS",), cohorts=("rev", "x5"), receipts=("c147",), rstat="verified c147 (8,000 / 8,000 layouts; 752,000 comparisons)",
       contract="pdeobs-measurements/1"),
    _c("D12", "SUPP-1001 rough / smooth paired sets (superseded)", "R", "status_only", "status",
       "status card: superseded, no executable path", "", "NO", OWN, cohorts=("supp1001",)),
    # ------------------------------------------------------------------------------------------------ observations
    _c("O01", "nine frozen paper views R50 ... CL", "P0", "public", "bench", "bench.observation('paper:R50') (wraps pdeobs.api)",
       "pdeobs.bench.observe.observation", "DOC", cohorts=("s_grid", "oct_old", "rev", "pf5", "x5"), receipts=("R01",),
       contract="pdeobs-observation-paper"),
    _c("O02", "general namespace, custom, stored", "P0", "public", "bench", "bench.observation('general:...') (wraps pdeobs.api)",
       "pdeobs.bench.observe.observation", "DOC"),
    _c("O03", "old-data mixtures MXR3 / MXF3 / MXC3 / MXC2; S-MIX5 nine-view mixture", "P", "public", "bench",
       "old-data MXF3 / MXC3 / MXR3 masks per (record, epoch): the paper view bank (derive_seed(20260804, 'mask', record, protocol)), "
       "MXR3 re-drawn for epoch >= 1 (mxr3_seed); MXC2 declared but never executed (refused); old-data training stays the T02 bridge; "
       "S-MIX5: tools/mixed_pattern_study; positions and per-epoch component: bench.observe (phase 1); S-MIX5 nine-view training "
       "mixture mix:mixed_nine_views served by bench.policies_p3 (training only): the stored spec of the nine frozen views, one "
       "component per training record fixed over the epochs ((regime_sample_index + derive_seed(20260804, 'mask_mixture', spec, pde, "
       "boundary, setting, regime)) mod 9, the package's own BenchmarkDataset._spec_mask path), the record's per-pattern sensors, the "
       "matched budget (only name and data.mask differ from the frozen random_50pct row; settings-v3 for poisson / ufno_2d with its "
       "recorded patch); training through tools/mixed_pattern_study (not ported; a retrain is class T4)",
       "pdeobs.bench.policies.old_mixture_mask", "LIB+SCR", cohorts=("oct_old", "s_mix5", "pf5"), receipts=("R01",), rstat=P2A,
       contract="rev8k-contracts-D0001-v1", src={"ported_from": "supp/data.py:439-457; supp/masks.py:24-48"}),
    _c("O04", "V2 single layouts U / C / L / G <K> (Dirichlet ring never observed)", "P0", "public", "bench",
       "bench.observation('v2:C256', rep=0); bench.masks", "pdeobs.bench.observe.masks", "LIB", cohorts=("oct_v2", "oct_v4", "rev", "x5"),
       receipts=("R01",), contract="pdeobs.rev8k.v2.masks/1"),
    _c("O05", "V2 mixtures MXR3_K256 / MXR6_K256_K1024 / MXR2_K256", "P", "public", "bench",
       "mixture masks per (record, epoch) with the ranks of the WHOLE training list (a nested subset keeps the full-list ranks, "
       "supp/data.py:300-305); the mixture training policy (bench.policies.train); bench.masks (phase 1)",
       "pdeobs.bench.policies.layout_function", "LIB", cohorts=("oct_v2", "oct_v4", "rev", "x5"), receipts=("R01",), rstat=P2A,
       contract="pdeobs.rev8k.v2.masks/1", src={"ported_from": "supp/data.py:274-320"}),
    _c("O06", "nested count sets (n5nested, x5nested, INFO-MONO K)", "P", "public", "bench",
       "bench.suite('n5nested' | 'x5nested') + executable plans bench.suites_p2.plan / run_plan (prefixes of one per-parent "
       "ordering)", "pdeobs.bench.suites", "LIB+SCR", cohorts=("oct_v2", "rev", "x5"), receipts=("R01", "R05"), rstat=P2A,
       contract="pdeobs.rev8k.v2.masks/1"),
    _c("O07", "grid geometry G256 / GT / GJ, GJ2 augmentation, RPB rules", "P", "public", "bench",
       "test layouts, GJ2 augmentation masks (bench.policies, policy:augmentation), the x5 RPB rules; executable n3geom / x5geom plans",
       "pdeobs.bench.suites.x5_views", "LIB", cohorts=("oct_v2", "rev", "x5"), receipts=("R01", "R05"), rstat=P2A,
       contract="pdeobs.rev8k.v2.masks/1"),
    _c("O08", "sensor noise on visible inputs (sd = level x s_train), h64 seed rule", "P", "public", "bench",
       "noise rules (bench.noise) and executable n2noise / v2noise14 / x5noise plans (s_train of the EVALUATED slice; x5noise: the "
       "declaration must equal the root record)", "pdeobs.bench.noise", "NO",
       cohorts=("oct_v2", "oct_v4", "rev", "x5"), receipts=("R02", "R05"), rstat=P2A,
       src={"ported_from": "supp/data.py::_h64,_noisy,read_noise_scale,test_noise_fn,train_noise_fn; rev8k/evalsuite.py::n2_noise_fn; "
                           "rev8k/v2noise.py::scale_of; reb/rino.py::noise_draws"}),
    _c("O09", "construction shift (train on one ell, test on another)", "P", "public", "bench",
       "executable n4shift plan: the test split of the other construction (ell009 <-> ell0025 of the same static PDE), "
       "source-trained weights and normaliser", "pdeobs.bench.suites", "NO", cohorts=("oct_v2",), receipts=("R05",), rstat=P2A),
    _c("O10", "thinning of acquired locations (8 deterministic draws)", "P", "public", "bench",
       "port of reb.thin (operator, bench.thin); the SUB arms are in bench.analyses.sub (plan_arms, thinned_masks, evaluate_model)",
       "pdeobs.bench.thin", "NO", cohorts=("rev", "x5"), receipts=("R12",), rstat="planned (R12: thinned-mask digests, phase-2 CPU job)",
       contract="pdeobs.rebuttal.thin/1", src={"ported_from": "reb/thin.py, reb/common.py::seed64,rng_of"}),
    _c("O11", "PIV layouts U / C / G <K> inside the frozen support", "P0", "public", "bench",
       "PIV layouts (c147) and the REV-REAL MXR2 training rule: component (seed64('rev_real_mix', key) + epoch) mod 2, replicate 0 at "
       "epoch 0 then 1 + epoch (bench.policies.piv_mixture_cells)",
       "pdeobs.bench.observe.masks", "DOC", REAL_LIC, cohorts=("rev", "x5"), receipts=("R01", "c147"),
       rstat="verified c147 (layouts); planned (MXR2 cells)", src={"ported_from": "reb/real_study.py:318-327"}),
    _c("O12", "XW256 near-wake exclusion layout and region scoring", "P", "public", "bench",
       "XW256 near-wake exclusion (E-0007): E = 0.75 D < x - x_c <= 5 D, |y - y_c| <= 1.5 D from the train-frozen centre (1,683 "
       "cells, columns 46-96 x rows 17-49); XW256 = the first 256 cells outside E of the record's U permutation; the predeclared "
       "partition rel_E_hidden / rel_outE_hidden; the REAL-5 classical references and their validation selection",
       "pdeobs.measurements.regions", "NO",
       "PDE-OBS own code, MIT; applied to CC BY-NC 4.0 data (RealPDEBench rev 0ae44260) that PDE-OBS never redistributes",
       cohorts=("x5",), receipts=("R15",), rstat=P2A,
       src={"ported_from": "rex/real5.py:58-87,229-260,465-499,621-743,746-808; reb/real_study.py:248-256,476-527"}),
    _c("O13", "KS 1D layouts KU64 / KL64 / KC64 (+ KU32 / KU96), 1D MXR3", "P", "public", "bench",
       "bench.forecast.ks1d: ks1d:KU64 / KL64 / KC64 / KU32 / KU96 (draw 0 = evaluation masks), mix:ks_MXR3 (layout (j + epoch) "
       "mod 3 of a seeded permutation, draw = epoch), suites ks_primary / ks_supplementary",
       "pdeobs.bench.forecast.ks1d.mask_block", "NO", cohorts=("pf5", "x5"), receipts=("R01", "R10"),
       rstat="planned (phase-2 CPU job: campaign-process fixture, bitwise)", contract="pf5-ks-mask-v1",
       src={"ported_from": "pf5/ks.py::mask,masks,mixture_masks@a735a9ec"}),
    _c("O14", "PF5 2D views (= O01)", "P0", "public", "bench", "alias of O01: bench.suite('pf5_primary' | 'pf5_supplementary')",
       "pdeobs.bench.suites", "DOC", cohorts=("pf5",), receipts=("R01",)),
    _c("O15", "evaluation suites as named view collections", "P", "public", "bench",
       "executable evaluation plans of v2eval7, v2noise14, n2noise, n3geom, n4shift, n5nested, n7confirm, rpbood, v2full1, x5nested, "
       "x5geom, x5noise, x5eval7: stored block labels, eval ids, contracts, the <label>.score.json layout ([id, error, regime], "
       "mean_by_regime, the E2 dc split on valid static clean blocks); bench.suite(key) lists every declared suite (phase 1); "
       "network replays of the evaluation plans (receipt R05): bench.load_receipts.replay (plan -> inputs -> bench.load predictor -> "
       "rev8k_strict_v1 -> the stored per-record errors, T2-OCT / T3, negative controls); executable plan of v2eval7_prefix_pass250 "
       "(bench.suites_p3): the v2eval7 blocks of the P6 / V4P6 prefix state (checkpoint prefix_pass250.pt after 250 N / "
       "records_per_epoch epochs), eval ids <run>__v2_test__prefix_pass250__<label>, run by suites_p2.run_plan with the prefix "
       "state's predictor; 14 run groups x 3 seeds",
       "pdeobs.bench.suites_p2", "SCR", cohorts=("oct_old", "oct_v2", "oct_v4", "rev", "pf5", "x5"), receipts=("R05",), rstat=P2A,
       src={"ported_from": "rev8k/evalsuite.py:24-185; rev8k/evalblock.py:74-376; rex/x5suite.py:53-97; rex/stageD.py:225-232,556,712-827"}),
    # ------------------------------------------------------------------------------------------------ static methods
    _c("M01", "original learned grid methods (7 public; JENO withheld)", "P0", "public", "existing",
       "documented public API: pdeobs.api (easy list / describe / train), paper-row", "pdeobs.api", "DOC",
       OWN + "; upstream licences recorded in configs/method/all_pde_source_faithful_registry.yaml", "independent implementations; JENO withheld",
       perms=("P-STAT",), cohorts=("s_grid", "s_mix5"), receipts=("R18",), ms="qualified"),
    _c("M02", "classical grid baselines and fail-closed paper_* wrappers", "P0", "public", "existing",
       "documented public API: pdeobs.methods", "pdeobs.methods", "DOC", perms=("P-STAT",), cohorts=("s_grid", "oct_old"), ms="reference"),
    _c("M03", "October FNO (CompactFNO2d, NormWrap, rollout wrapper)", "P0", "public", "bench",
       "bench.load: B.load('method:fno_v2', checkpoint, recipe=<run id>, expected_sha256= | models_manifest=) or "
       "bench.load.load_run(<root>/runs/<run id>) (completion record, identity task, receipt); CompactFNO2d (zero fill + mask + "
       "geometry channels; width 32, 12 modes, 4 layers) through revision.models.build_model, the V4 NormWrap with the normaliser "
       "guard (buffers equal the frozen records, never recomputed), the rollout wrapper (frames 1-3); fail-closed digest, "
       "architecture (strict load), grid, channel, PDE, task and fill checks; fft auto | native | cufft_compat (the cuFFT-compatible "
       "CPU option of pdeobs.revision.fftcompat); the REV-REAL 2-channel FNO through bench.load.load_rev_real (a pdeobs.measurements "
       "predictor, digest checked); V4-E parameter-channel runs refused (results only); receipt R05 helpers in bench.load_receipts",
       "pdeobs.bench.load.load", "LIB+SCR", OWN, perms=("P-STAT", "P-FCST"),
       cohorts=("oct_v2", "oct_v4", "path_d", "repair_nov", "rev", "x5"), receipts=("R05",), rstat=P3, ms="qualified",
       src={"ported_from": "rev8k/evalsuite.py:120-138,155-157 (parent loading: completion status, checkpoint digest, identity task, "
                           "V4NORM guard, same PDE); supp/train.py:36-41,132-159,359,428-442,495-498; supp/v4norm.py:29-30,80-106; "
                           "supp/data.py:47-70; rev8k/evalblock.py:44-59; reb/real_study.py:355,359-360; reuses revision/models.py, "
                           "revision/data.py, revision/fftcompat.py, training.py (_to_tensor, _forward), measurements/predictors.py and "
                           "realpdebench.py, bench/policies.py, bench/adapters/external.py (sha256 values in pdeobs.bench.load.SOURCES)"}),
    _c("M04", "Voronoi-CNN (port of kfukami/Voronoi-CNN @99f043dc)", "P0", "public", "bench",
       "bench.load: B.load('method:voronoi_cnn', checkpoint, recipe=<run id>, ...) / load_run(<run dir>); the PyTorch port of "
       "kfukami/Voronoi-CNN @99f043dc (pdeobs.revision.models.VoronoiCNN = rev8k/adapters.py H3: 7 hidden 7x7 convolutions with 48 "
       "filters + a linear 3x3 output) on the nearest-observation fill (Euclidean on Dirichlet slices, torus on periodic slices; ties "
       "to the smallest flat index) + mask + boundary-ring geometry; NormWrap(filled) for RPBn; the rollout wrapper for NS; the "
       "REV-REAL 2-channel Voronoi-CNN through load_rev_real; receipt R05",
       "pdeobs.bench.load.load", "LIB",
       "port of kfukami/Voronoi-CNN @99f043dc (Fukami et al., Nature Machine Intelligence 2021): upstream Apache-2.0 LICENSE; the "
       "upstream README asks for academic research use only (no commercial use without the authors' permission) - condition repeated "
       "here; the PyTorch port is PDE-OBS own code (MIT)", "port already public",
       perms=("P-STAT",), cohorts=("oct_old", "oct_v2", "oct_v4", "rev", "x5"), receipts=("R05",), rstat=P3, ms="qualified",
       src={"upstream": "kfukami/Voronoi-CNN@99f043dc (Voronoi-CNN-ch2Dxysec.py; Apache-2.0)",
            "ported_from": "rev8k/adapters.py:7-9,22-35,56-101,128-140 (the H3 port; public revision/models.py:27-62,98-118 is the same "
                           "network and arithmetic); revision/fill.py:24-62 (the pre-locked nearest rule); rev8k/evalsuite.py:120-138; "
                           "supp/v4norm.py:80-106 (the filled NormWrap)"}),
    _c("M05", "CNO classic (camlab CNO2d_classic @6e765198)", "A", "adapter", "bench",
       "fail-closed adapter: bench.adapters.cno.load(checkpoint, checkout=<your clone @6e765198>, lock=<upstream lock>); refuses "
       "without an attested checkout, on CPU (filtered_lrelu reference path) and without the CUDA toolchain; never vendored",
       "pdeobs.bench.adapters.cno", "LIB (adapter)",
       "CNO MIT + NVIDIA StyleGAN3 filtered_lrelu (NVIDIA Source Code Licence, non-commercial research only)", "never vendored",
       perms=("P-STAT",), cohorts=("oct_v2", "oct_v4", "repair_nov", "x5"), receipts=("R06",),
       rstat="planned (phase-2 GPU forward check, 3 checkpoints; R06 in phase 3)", ms="qualified",
       src={"upstream": "camlab-ethz/ConvolutionalNeuralOperator@6e765198aa02b56352e0a3437104b9d9e337176e (CNO2d_classic/CNOModule.py class CNO)",
            "ported_from": "rev8k/cno_up.py:20-71, rev8k/adapters.py:56-75,128-154, supp/train.py:144-159"},
       notes="upstream file digests are recorded once from the campaign clone (upstream lock, write-once); in_size = grid (ST5 patch) "
             "labelled 'new, not evaluated' when not 128"),
    _c("M06", "Senseiver (OrchardLANL @e443eb0c), senseiver_v2", "A", "adapter", "bench",
       "fail-closed adapter (the default of the open PI decision on vendoring): bench.adapters.senseiver.load(checkpoint, checkout=<your "
       "clone @e443eb0c>, lock=<upstream lock>); run-id token 'senseiver' resolves to senseiver_v2 (announced alias)",
       "pdeobs.bench.adapters.senseiver", "LIB (adapter)",
       "BSD-3-Clause (Triad) + Apache-2.0 (perceiver-io)", "not redistributed under the current policy", perms=("P-STAT",),
       cohorts=("oct_old", "oct_v4", "x5"), receipts=("R06",), rstat="planned (phase-2 GPU forward check, 3 checkpoints; R06 in phase 3)",
       ms="qualified",
       src={"upstream": "OrchardLANL/Senseiver@e443eb0ca188b5e83a0e6ce5afb8db7d90393de1 (model.py, positional.py)",
            "ported_from": "rev8k/senseiver_up.py:18-78, rev8k/senseiver_v2.py:23-36, rev8k/adapters.py:47-51,112-125"},
       notes="needs einops (never installed by PDE-OBS: extra_site=); CPU replays of GPU-trained checkpoints are class T3"),
    _c("M07", "RINO adaptation (own reimplementation of Bahmani et al. 2025)", "P", "public", "bench",
       "labelled adaptation 'RINO, PDE-OBS task adaptation (v2 dictionary), fidelity limits stated': bench.rino (port) + "
       "bench.rino_store (stored dictionaries / maps, replay, readers); v1 verdict adaptation_with_fidelity_gap, v2 verdict pending; "
       "unpublished: PI decision 3 open; RPB / any grid other than 128 labelled 'new, not evaluated'",
       "pdeobs.bench.rino", "LIB (port)", OWN,
       perms=("P-STAT", "P-FULLFIELD-TRAIN"), cohorts=("rev", "x5"), receipts=("R08",),
       rstat="planned (R08: stored dictionaries and maps, class T2)", ms="labelled_adaptation",
       src={"ported_from": "reb/rino.py, rex/rino_qual.py, reb/common.py (sha256 values in pdeobs.bench.rino.SOURCES)"},
       notes="regrowth / retraining is class T4 (a reproduction, never an equivalence receipt); the paper-data fidelity check stays "
             "open (R1: download not approved; no fetch code)"),
    _c("M08", "covariance-weighted linear reconstruction cov_linear (V4cls)", "P0", "public", "bench",
       "V4cls: basis pod_eig at 2,048 modes, the gappy rule then rule:cov_reg_grid on validation (views that exist on the grid), "
       "the K-space Cholesky solve; run_v4cls reproduces v4_classical.json (per-record raw / dc, skill_mu); "
       "fit_reference('cov_linear') gives the fitted predictor",
       "pdeobs.bench.classical.run_v4cls", "LIB+SCR", perms=("P-STAT",), cohorts=("oct_v4", "x5"), receipts=("R07",), rstat=P2A,
       ms="reference", src={"ported_from": "rev8k/v4classical.py:33-259; rev8k/v2classical.py:39-135"}),
    _c("M09", "covariance variants cov_n1 / noise-aware / E1 curves / INFO-EXT variants", "P", "public", "bench",
       "N1 cov_n1 (latent Woodbury / eigendecomposition solve; eigenvalue and isotropic priors x rank 32-2,048, the untruncated "
       "covariance, nested training sizes 1,800 / 5,400 / 9,000 at rank 1,024, the 48-parent input checks); N2 noise-aware "
       "(rule:n2_noise_aware, n2_val_noise draws; the eigh K-space test solve); N7 confirmation; INFO-EXT cov_oct / cov_pinv / "
       "cov_fixed_noise over pdeobs.revision.information.Layout; the E1 regulariser curves are analysis A07 (bench.analyses.e125, "
       "part C) over the same kernels",
       "pdeobs.bench.classical.run_n1", "NO", perms=("P-STAT",), cohorts=("oct_v4", "rev", "x5"), receipts=("R07",), rstat=P2A,
       ms="reference", src={"ported_from": "rev8k/nclassical.py:32-113,156-162,166-427,742-790; reb/analyze_information.py:92-93,137-166"},
       notes="one implementation of the covariance kernels since the phase-2 merge: bench.classical (pod_eig, ridge_multi, cov_multi; "
             "bench.analyses.e125 imports them) and of the INFO-EXT estimators (info_ext_predictions / info_ext_score / "
             "info_ext_s_train; bench.analyses.info_ext.covariance_variants / score / fit_prior call them)"),
    _c("M10", "gappy POD ridge, interpolation with nearest fallback, observed / train mean, zero", "P0", "public", "bench",
       "P3 rule rule:p3_gappy (rank <= 128, FloatingPointError -> inf) and V4cls rule rule:gappy_rank_reg (ranks 16-512, LinAlgError "
       "too) over pdeobs.revision.classical; linear interpolation with nearest fallback, observed / train mean and zero through the "
       "same runners",
       "pdeobs.bench.classical.run_p3", "LIB", perms=("P-STAT",),
       cohorts=("oct_old", "oct_v2", "oct_v4", "rev", "x5"), receipts=("R07",), rstat=P2A, ms="reference",
       contract="pdeobs.rev8k.v1.classical/1", src={"ported_from": "rev8k/v2classical.py:30-226"}),
    _c("M11", "measured-data predictors (2-channel FNO, Voronoi 2+2+1, covariance)", "P0", "public", "existing",
       "documented public API: pdeobs.measurements (verified by c147); bench.load.load_rev_real verifies the SHA-256 of a REV-REAL "
       "checkpoint (its completion record carries none) and returns the pdeobs.measurements TorchFieldPredictor of "
       "realpdebench.predictor_from_checkpoint (fft auto = cuFFT-compatible on a CPU for the FNO)", "pdeobs.measurements", "DOC", REAL_LIC,
       "weights trained on CC BY-NC data need a licence decision (PI decision 8)", perms=("P-MEAS",), cohorts=("rev", "x5"),
       receipts=("c147",), rstat="verified c147", ms="qualified"),
    _c("M12", "observation-only retrieval (nearest training state)", "P", "public", "bench",
       "observation-only retrieval wired as a target-free forecast predictor (bench.forecast.retrieval_obs; contract of "
       "bench.forecast.predictors): the training state(s) nearest to frame 0 on the OBSERVED cells, continuation frames 1-3; mode / k "
       "/ weight chosen on the development partition per (PDE, view) and written once before any test record (select_on_dev); bank = "
       "frame 0 of the 1,800 training trajectories (a training-only copy); method:retrieval_obs_extended_bank = the extra-training-"
       "information arm (every stored frame t <= T - 4, refused unless the stored time offsets allow it); 2-D paper families heat / "
       "RD / Burgers / NS; P-FCST; numpy core = bench.analyses.overlap (not copied)",
       "pdeobs.bench.forecast.retrieval_obs.retrieval_obs", "LIB (port)", perms=("P-FCST",), cohorts=("rev",), receipts=("R13",),
       rstat=P3, ms="reference",
       src={"ported_from": "reb/overlap.py:144-229,232-242,278-288,334-373 (sha256 7fb295c79a6781e88f8f123c2c7db760a483aaf2bb64052e85a92349381cc053); "
                           "reb/common.py:114-134 (sha256 62a8342d388128f12ec38ba30198a6982142923514b94038684fc3ab0b93115e)"},
       notes="the M12 core stays in bench.analyses.overlap (A05); this module adds the predictor contract, the population checks, the "
             "view check and the receipt core; the PF5 KS retrieval reference is method:retrieval_traj (F08)"),
    # ------------------------------------------------------------------------------------------------ forecasting
    _c("F01", "PDE-FIND + IC-inference hybrid (discovery, encoder, refinement, rollout)", "P", "public", "bench",
       "bench.forecast: discovery (pdefind: TrainSTRidge, consensus support, recipes A-D by development rollout, K = 3 prior), parameter "
       "policy P1 / P2 / P3 (pdefind.step_policy), encoders E1-E4 + closed-form refinement (encoders), solvers (solvers1d ETDRK4; "
       "solvers2d pf5 IF-RK4 and the REV-PDEFIND solver), evaluation (evaluate.step_evaluate; REV-PDEFIND cohort: "
       "evaluate.step_evaluate_rev), integral and frame-arm variants, target-free predictors (predictors.hybrid, "
       "predictors.cov_discovered); own TrainSTRidge only (upstream PDE-FIND has no licence)",
       "pdeobs.bench.forecast.pdefind", "NO", OWN,
       "no upstream PDE-FIND content; burgers.mat never redistributed", perms=("P-FCST", "P-FCST+u0"), cohorts=("rev", "pf5", "x5"),
       receipts=("R09",), rstat="planned (phase-2 CPU job: campaign-process fixtures bitwise; stored KS / Heat / Burgers artefacts T1 / T2; "
                                "RD / NS on the second account)", ms="qualified",
       src={"ported_from": "pf5/{discover,encoders,evaluate,lib1d,lib2d}.py (pf5_c26b64208ead); reb/pdefind.py@fc271bf7 (regression, "
                           "prior, encoder 2-D, REV-PDEFIND solver and evaluation); reb/overlap.py@ef07e4cb (data, masks)"},
       notes="Heat / Burgers reuse the REV-PDEFIND discovery and encoders (cohort rev_pdefind_v1, 18-term library); pf5 evaluated them "
             "with the pf5 solver. KS E3 / E4 encoder recipes recorded infeasible (pf5 contract amendment 2026-11-09T09:45Z)"),
    _c("F02", "FNO forecaster (2D AutoregressiveModel; KS FNO1d)", "P", "public", "bench",
       "1-D: bench.forecast.neural1d FNO1d (pf5 neural1d protocol, H0 rule, gate); 2-D: documented pdeobs.api architecture + replay of "
       "the PF5 MXR3 campaign checkpoints (predictors.fno_ar_campaign, control.load_campaign_fno, cuFFT-compatible CPU inverse FFT); "
       "the 2-D MXR3 training stays with the campaign trainer (bridge, T05)",
       "pdeobs.bench.forecast.neural1d", "DOC (2D) / bench (1D)",
       perms=("P-FCST",), cohorts=("s_grid", "pf5", "x5"), receipts=("R11",),
       rstat="planned (phase-2 CPU job: stored KS FNO1d checkpoints vs per_record_neural, T2)", ms="qualified",
       src={"ported_from": "pf5/neural1d.py@8a867501; rex/fc5.py@7858dbb3 (campaign FNO loading, predict_ar)"}),
    _c("F03", "DeepONet forecaster (2D; DeepONet1d)", "P", "public", "bench",
       "1-D: bench.forecast.neural1d DeepONet1d (pf5 protocol, gate); 2-D: documented pdeobs.api (VariableSensorDeepONet); a bench "
       "loader of the PF5 2-D DeepONet campaign checkpoints is not written (open)", "pdeobs.bench.forecast.neural1d",
       "DOC (2D) / bench (1D)", OWN + "; upstream CC-BY-NC-SA (independent implementation)", perms=("P-FCST",), cohorts=("s_grid", "pf5", "x5"),
       receipts=("R11",), rstat="planned (phase-2 CPU job: stored KS DeepONet1d checkpoints vs per_record_neural, T2)", ms="qualified",
       src={"ported_from": "pf5/neural1d.py@8a867501"}),
    _c("F04", "CNO-family forecaster (CompactCNO2d rollout; CompactCNO1d UNQUALIFIED)", "P", "public", "bench",
       "1-D: bench.forecast.neural1d CompactCNO1d (labelled native-1D adaptation, 35,043 parameters) with the pre-declared gate; the KS "
       "gate FAILED (E-0010: small-data fit 0.1168 > 0.1; observation use 1.119 and reload 0.0 passed): the formal step and the "
       "predictor raise GateFailed with the record (neural1d.CNO1D_GATE_E0010); 2-D: documented pdeobs.api CompactCNO2d, X5 CNO MXR3 "
       "runs by the campaign trainer", "pdeobs.bench.forecast.neural1d", "DOC (2D) / bench (1D, unqualified)",
       perms=("P-FCST",), cohorts=("x5",), receipts=("R11",),
       rstat="planned (phase-2 CPU job: stored choice.json vs the E-0010 record; optional gate recomputation)", ms="unqualified",
       src={"ported_from": "rex/fc5.py@7858dbb3 (CompactCNO1d, train_1d, qualify_1d, frozen_ks_cno rule)"}),
    _c("F05", "SDIFT local adaptation", "R", "results_only", "results_only",
       "results-only readers (rev_sdift_v1, stageA_sdift/forecast5, FC5 SDIFT rows, Stage A verdict / admission) + SDIFTPlugin "
       "protocol for the user's own code; the upstream code has no licence: no upstream code, notebook, demo or weights in PDE-OBS; "
       "COST: the user's own SDIFT stages can be timed by bench.analyses.cost.sdift_cost (protocol only; PLUGIN_LABEL); no SDIFT code",
       "pdeobs.bench.sdift", "LIB (reader + protocol)", "upstream OceanSTARLab/SDIFT @fa0eddeb has NO licence (internal use only)",
       "withheld: licence (code, notebook cells, demo files, ftm.pt / gpsd.pt never redistributed)", perms=("P-FCST", "P-PRIOR-FRAMES"),
       cohorts=("rev", "x5"), receipts=("R17",), rstat="planned (R17: T0 counts, ids, labels)", ms="unqualified",
       notes="verdict unqualified_local_adaptation (s8 v1, v2); the label travels in the per-record 'policy' column; KS is a recorded "
             "gap; plugin predictions are named user_plugin:<name> and carry 'user plugin: not the campaign SDIFT'"),
    _c("F06", "same-supervision full-state control", "P", "public", "bench",
       "bench.forecast.control: KS full-state FNO1d (lr 1e-3, 500 epochs, every site observed) and compose_ks; 2-D compose2d with the "
       "two replay gates (X5C h5 FULL and PF5 FNO old9 R50, 1e-3) on CPU with the cuFFT-compatible inverse FFT; the 2-D X5C FULL "
       "training stays with the campaign trainer (bridge)",
       "pdeobs.bench.forecast.control", "NO", perms=("P-FCST", "P-FCST+u0"), cohorts=("x5",), receipts=("R11",),
       rstat="planned (phase-2 CPU job: compose_ks vs stored, T2; compose2d on the second account after the X5C runs)", ms="reference",
       src={"ported_from": "rex/fc5.py@7858dbb3 (ks-ctrl-train, compose-ks, compose2d)"}),
    _c("F07", "latent-linear and POD affine / persistence dynamics references", "P", "public", "bench",
       "PF5 latent-linear reference (bench.forecast.baselines: covariance u0 + per-horizon ridge maps in POD space, rank / ridge "
       "chosen on development); the October V2 affine dynamics (pod_affine_dynamics, cov_affine_dynamics) belong to the classical "
       "wrappers (part A); the October V2 NS references (pod_affine_dynamics, cov_affine_dynamics, mean_future_trajectory) are served "
       "by bench.classical (part A: POD basis of the training frames 1-3 with the dsyrk covariance path; receipt R07 planned)",
       "pdeobs.bench.forecast.baselines", "LIB (V2) / NO (PF5)",
       perms=("P-FCST",), cohorts=("oct_v2", "oct_v4", "pf5"), receipts=("R11",), rstat="planned (phase-2 CPU job: per_record_baselines T1)",
       ms="reference", src={"ported_from": "pf5/baselines.py@3bdb4b00"}),
    _c("F08", "retrieval forecaster (observation-only k-NN)", "P", "public", "bench",
       "PF5 retrieval forecaster (bench.forecast.baselines.retrieve_all: raw / scaled masked distance, k in {1, 4, 16}, uniform / "
       "inverse weights, chosen on development); the REV-OVERLAP retrieval (k up to 32, extended bank) belongs to M12 / A05 (part C)",
       "pdeobs.bench.forecast.baselines", "NO", perms=("P-FCST",), cohorts=("pf5", "rev"), receipts=("R11",),
       rstat="planned (phase-2 CPU job: per_record_baselines T1)", ms="reference", src={"ported_from": "pf5/baselines.py::retrieve_all@3bdb4b00"}),
    _c("F09", "persistence references", "P", "public", "bench",
       "PF5 persistence (covariance u0 held; bench.forecast.baselines); the public interpolation Persistence stays pdeobs.methods; "
       "pod_persistence / interp_persistence (V2 P3) belong to part A; the October V2 POD / interpolation persistence are served by "
       "the bench.classical runners (part A; receipt R07 planned)",
       "pdeobs.bench.forecast.baselines", "DOC / LIB / NO", perms=("P-FCST",), cohorts=("s_grid", "oct_v2", "pf5"), receipts=("R11",),
       rstat="planned (phase-2 CPU job: per_record_baselines T1)", ms="reference", src={"ported_from": "pf5/baselines.py@3bdb4b00"}),
    _c("F10", "labelled privileged diagnostics (true u0, true parameters, extra frames, E5)", "P", "public", "bench",
       "PF5 / FC5 labelled diagnostics under diag: only: true_equation_true_params, true_u0_discovered (evaluate.step_evaluate), "
       "supplied_parameter (evaluate.step_evaluate_rev), true_u0_fullstate and enc_mxr3fno_ones (control, predictors), dense_time (the "
       "all-15-frames discovery arm); never ranked; the E5 composition (diag:e5_compose_*) is part C; executable plan of "
       "suite:e5compose (bench.suites_p3): per seed the blocks true_full and <view>__cov / <view>__nearest with the block-contract "
       "mask definitions, eval ids E5compose__ns__ell0025__s<seed>__v2_test__parent_last__<label>, run through "
       "bench.analyses.e125.run_e5; every arm a diag: key (diag:e5_compose_cov, diag:e5_compose_nearest, diag:true_u0_fullstate), "
       "never a ranked method",
       "pdeobs.bench.forecast.evaluate", "NO (E5: RJ)",
       perms=("P-ORACLE", "P-PARAM"), cohorts=("oct_v4", "oct_old", "pf5", "x5"), receipts=("R09", "R11"), rstat="planned (with F01 / F06)",
       ms="privileged_diagnostic",
       notes="E5 composition served by bench.analyses.e125.run_e5 (diag:e5_compose_cov, diag:e5_compose_nearest; true_full = "
             "diag:true_u0_fullstate); the other diag: arms are part B's (status note); never ranked"),
    # ------------------------------------------------------------------------------------------------ training
    _c("T01", "grid row training (500 epochs, final checkpoint, preflight gates)", "P0", "public", "existing",
       "documented public API: pdeobs.api.train, paper-row", "pdeobs.api", "DOC", cohorts=("s_grid",)),
    _c("T02", "October old-data H-blocks (H0 lr rule, 12 protocols x 3 seeds, H3, H5, H7)", "B", "results_only", "results_only",
       "October old-data H-blocks: results-only reader (bench.results_oct_old: the stored old9 / h5 / dev_eval per-record results of "
       "H0dev / H2 / P2 / H3 / H5 / H7 with cohort oct_old or oct_posthoc (seeds 1104 / 1105, never in a mean), method status, "
       "permissions P-STAT / P-FCST (+ P-PARAM supplied slot, + P-ORACLE FULL input: privileged diagnostics), checkpoint status purged "
       "(Navier-Stokes) / excluded archive; failed and invalid blocks kept as states); ports of the H0 rule and the old-data mixtures "
       "in part A (bench.policies.h0_lr_rule, old_mixture_mask); the old-data training stays the campaign bridge (PI decision 7: "
       "bench.adapters.campaign, bundle oct; internal)", "pdeobs.bench.results_oct_old", "LIB (reader)",
       cohorts=("oct_old",), receipts=("R03",), rstat=P3,
       src={"ported_from": "supp/train.py:22-27,250-287,428-542 (208cb431); supp/data.py:416-562 (5d78a37a); supp/masks.py:24-36 "
                           "(a7995e50); supp/pool.py:10-12,140-158 (1b3b9ed5); rev8k/evalblock.py:162-284 (8442612d)"},
       notes="NS checkpoints purged (results kept); the other old-data weights only in the excluded-checkpoint archive (Hugging Face, "
             "not public); campaign bridge for the old-data stack: bench.adapters.campaign (bundle oct; internal)"),
    _c("T03", "V2 frozen and method-tuned V4 recipes (NormWrap), path-D, November repairs", "P", "public", "bench",
       "frozen V2 / method-tuned V4 recipes (configs/paper/october/recipes.yaml, NormWrap, nmse loss) trained by bench.policies.train: "
       "reproduce/october/train_run.py generalised to every V2 / RPB policy (reproduction path D, class T4); CNO classic / Senseiver "
       "go through their adapters; the V2 development LR rule D-0025", "pdeobs.bench.policies.train", "SCR",
       cohorts=("oct_v2", "oct_v4", "path_d", "repair_nov"),
       rstat="none planned (retraining is a reproduction, never an equivalence receipt)"),
    _c("T04", "specialists on the fixed rep-0 layout", "P", "public", "bench",
       "specialists on the parent's fixed rep-0 layout (U / C / L / G <K>, and the paper views for the old data)",
       "pdeobs.bench.policies", "SCR", cohorts=("oct_v2", "oct_v4", "rev"), receipts=("R01",), rstat=P2A),
    _c("T05", "mixture training policies (V2, old data, PIV, KS)", "P", "public", "bench",
       "V2 MXR3_K256 / MXR6_K256_K1024 / MXR2_K256 (training through bench.policies.train), old-data MXF3 / MXC3 / MXR3 masks, PIV "
       "MXR2 cells; the KS 1D MXR3 analogue belongs to the KS port (D10 / O13: bench.forecast.ks1d, mix:ks_MXR3)",
       "pdeobs.bench.policies", "NO", cohorts=("oct_old", "oct_v2", "oct_v4", "rev", "pf5", "x5"), receipts=("R01",), rstat=P2A,
       src={"ported_from": "supp/data.py:73-89,270-320,416-457; supp/train.py:108-129,175-247"}),
    _c("T06", "one-factor training variants (size, noise, fill, jitter, grid, normaliser, full state)", "P", "public", "bench",
       "one-factor variants: training size with the fixed optimizer horizon and the prefix checkpoint (P6 PassSampler), noise-trained "
       "(P7), nearest fill (H7 / E6 / X5F), GJ2 augmentation (N3GJ2), grid 64 / 256 (N8), train_scalar normaliser + nmse (V4 / N6 / "
       "RPBn), full state and the parameter channel (V4-E; old-data H5 masks only)", "pdeobs.bench.policies",
       "partial LIB", cohorts=("oct_old", "oct_v2", "oct_v4", "x5"), rstat="none planned",
       src={"ported_from": "supp/data.py:92-153,171-245,375-413,487-515; supp/train.py:132-160; supp/v4norm.py:33-124"}),
    _c("T07", "x5 policies and choosers (STATIC-5, FC5, RINO x5B, SDIFT fc5)", "P", "public", "bench",
       "x5 policies and choosers (tier P since the campaign froze them): STATIC-5 screens (15: PR / DM / RPB x CNO {n1, m1} + "
       "Senseiver {n1, m1, n3}, MXR3_K256 / MXR2_K256, seed 9101, 20,000 updates) and their chooser st5_choose (lowest validation "
       "selection_score; a failed run loses; ties n1 > m1 > n3) -> the 36 formal X5S tasks; CNO in_size / Senseiver image_size = grid "
       "(E-0005); the 30 X5F nearest-fill arms (zero-fill task + fill_input nearest, E-0006); FC5 2-D CNO development (8 runs) with "
       "the H0 rule (bench.policies.h0_lr_rule, E-0003) -> the 12 formal X5 CNO runs; RINO x5B (48 = 4 datasets x U256 / C256 / L256 "
       "/ MXR3_K256 x 3 seeds, 24 admitted to STATIC-5; the R1-identity rule, the recipe rule, choose_on_validation; r6 / d2 choices "
       "from bench.rino); SDIFT fc5 settings (R 48, FTM 1,000 epochs, GPSD 15,001 steps, Heun 20, 8 draws) and the T choice on dev-val "
       "(T in {0.5, 1, 2} <= 2; fewest non-finite records, objective, smaller T). The cluster tools x5_choose_st5.py / x5_choose_cno.py "
       "are not public: their rules are derived from E-0003 / E-0005 and rex/static5.py (policies_x5.DERIVED_RULES, ASSUMPTIONS); rules "
       "only, no SDIFT code", "pdeobs.bench.policies_x5", "LIB (port)", cohorts=("x5",), receipts=("R04", "R08", "R11"), rstat=P3,
       src={"ported_from": "rex/static5.py:154-166,316-391 (a2d1d23b); rex/fc5.py:264-272,766-770 (4dde357b); rex/rino_qual.py:68,73,"
                           "629-632,1349-1371,1839-1868 (d98d6f9d); rex/sdift_fc5.py:53-77,118-121,159-176,371-377,511-524 (e4779d22); "
                           "supp/train.py:250-305 (208cb431); STATE.md E-0003 / E-0004 / E-0005 / E-0006",
            "derived": "tools/x5_choose_st5.py, tools/x5_choose_cno.py (cluster only; not on the porting PC)"},
       notes="choices at the freeze (recorded from the formal runs' identity.json): CNO n1 and Senseiver n3 on PR / DM / RPB; 2-D CNO lr "
             "3e-4 in all four families; the receipts check that st5_choose / fc5_cno_choose / sdift_choose_family reproduce them from "
             "the stored screens, dev runs and dev files (class T0)"),
    _c("T08", "selection rules as objects with a population guard", "P", "public", "bench",
       "SelectionRule objects with the population guard (phase 1) and the semantics of rule:cov_reg_grid, rule:gappy_rank_reg, "
       "rule:h0_lr, rule:p3_gappy, rule:n1_cov_reg, rule:n2_noise_aware, rule:v2_dev_lr, rule:real5_classical (first minimum in "
       "candidate order; a failed solve scores inf); the PF5 rules (bench.forecast) and the RINO rules (bench.rino) under their keys",
       "pdeobs.bench.rules.SelectionRule", "partial LIB", cohorts=tuple(COHORTS), receipts=("R07",), rstat=P2A),
    _c("T09", "health checks and failure policy (collapse, pathology detectors)", "P", "public", "bench",
       "health checks and the failure policy (bench.health): the Trainer's monitors replayed on recorded values (sustained loss spike, "
       "constant-output collapse, sustained large gradient, non-finite loss / gradients / parameters, insufficient validation "
       "improvement; policies off / record / fail; thresholds = pdeobs.training.TrainingConfig fields); the campaign completion gate "
       "(epochs, ceil(draws / batch) x epochs optimizer steps, no health event, finite losses; failed_gate kept); the STATIC-5 "
       "pathology detectors (input-independent output, near-constant output, own-view error >= 1, own-view error above the training "
       "mean) and the known October pathologies; failures kept and counted, never replaced (population_stats, FailureLedger); "
       "failures kept and counted in bench.evaluate since phase 1", "pdeobs.bench.health", "LIB (port)", perms=(),
       cohorts=("x5", "oct_v4"), receipts=(), rstat=P3,
       src={"ported_from": "src/pdeobs/training.py:75-84,168-185,635-638,654-686,757-850,864-880,889-890,945-953 (sha256 "
                           "48d421a1729852261b0992db5cbaab764926b862d77e61a8f6bfe249e9a3400d; health lines identical to the campaign stack "
                           "copy 9d7758dd...); supp/train.py:191-203,483-500 (sha256 "
                           "208cb43198e4c7905464e41d8426c3330d111cd63934ab575b63c7346261d744); rex/static5.py:65-66,91-111,171-184,194-203,"
                           "1158-1168,1266-1296,1317-1328,1363-1370,1601-1620 (sha256 "
                           "a2d1d23bba6b9d52a71666aa89c11b19424fe321244b5207e82b81871c904736)"},
       notes="the monitors replay recorded values: a stored history holds per-epoch values only, so only the epoch-scope loss spike is "
             "replayable from it (the October and S-MIX5 configurations use loss_spike_scope epoch); batch-scope monitors need per-batch "
             "records"),
    # ------------------------------------------------------------------------------------------------ evaluation
    _c("E01", "pdeobs-strict-v1 scorer (grid)", "P0", "public", "existing", "documented public API: pdeobs strict-score / api.evaluate",
       "pdeobs.strict_score", "DOC", cohorts=("s_grid", "s_mix5"), contract="pdeobs-strict-v1"),
    _c("E02", "rev8k-strict-v1 block scorer", "P0", "public", "bench", "bench.score(..., scorer='rev8k_strict_v1')",
       "pdeobs.bench.evaluate.score", "LIB", cohorts=("oct_old", "oct_v2", "oct_v4", "rev", "x5"), receipts=("R03",),
       contract="rev8k-strict-v1"),
    _c("E03", "observed / hidden / data-consistent split (static, noise-free)", "P0", "public", "bench",
       "bench.score(..., scorer='rev8k_stationary_1', masks=...)", "pdeobs.bench.evaluate.score", "LIB+SCR",
       cohorts=("s_grid", "oct_v2", "oct_v4"), receipts=("R03",), contract="pdeobs.rev8k.stationary/1"),
    _c("E04", "measured-data scoring (hidden = support minus available)", "P0", "public", "bench",
       "bench.score(..., scorer='pdeobs_measurements_1') delegates to pdeobs.measurements.score", "pdeobs.bench.evaluate.score", "DOC",
       REAL_LIC, cohorts=("rev", "x5"), receipts=("c147", "R15"), rstat="verified c147 (752,000 same-kernel comparisons)",
       contract="pdeobs-measurements/1"),
    _c("E05", "PF5 / FC5 forecast scoring (joint frames 1-3 + horizons, failures counted)", "P", "public", "bench",
       "bench.score(..., scorer='pf5_joint_h3'): port of reb.pdefind.score_records", "pdeobs.bench.evaluate.score", "partial LIB",
       cohorts=("pf5", "x5"), receipts=("R03",), src={"ported_from": "reb/pdefind.py::score_records, reb/common.py::per_record_rel_l2"}),
    _c("E06", "paired statistics and named presets", "P", "public", "bench",
       "bench.resamples / bench.paired / presets; the T7 / E4 statistics run on this engine (bench.analyses.confirm, A10): Slice = "
       "bench.stats.resamples with the campaign's regime strings (presets oct_t7 / rpb_e4), paired = revision.stats.paired_difference",
       "pdeobs.bench.stats", "LIB+DOC", cohorts=tuple(COHORTS), receipts=("R04",),
       src={"engine": "pdeobs.revision.stats.ParentResamples; pf5_fc5: port of pf5.aggregate.paired / rex.fc5.paired"}),
    _c("E07", "seed handling (formal 1101-1103, dev 9101, post-hoc outside means)", "P", "public", "bench",
       "bench.stats.seed_summary refuses post-hoc seeds in means", "pdeobs.bench.stats.seed_summary", "LIB", cohorts=tuple(COHORTS)),
    _c("E08", "per-record exports and readers (schema pdeobs-per-record/1)", "P", "public", "bench",
       "bench.per_record readers: October per_record csv.gz, grid per_identity jsonl.gz, rev_* csv.gz, rev8k score.json; per-record "
       "tables are an input route of the T7 / E4 analyses (bench.analyses.confirm.t7_inputs_from_tables / e4_inputs_from_table; the "
       "October exports need the regimes supplied)",
       "pdeobs.bench.records", "SCR / NO", cohorts=tuple(COHORTS), receipts=("R03", "R04")),
    _c("E09", "frozen rules and gate files (write-once, sha, utc, code sha)", "P", "public", "bench", "bench.freeze / bench.require_frozen",
       "pdeobs.bench.rules", "NO", cohorts=("x5", "pf5", "rev"), src={"ported_from": "rex/paths.py::write_json, rex/stageF.py::require_frozen"}),
    _c("E10", "cohort and method-status label enforcement", "P", "public", "bench",
       "labels on every ScoreReport / PerRecordTable / Comparison; aggregates refuse cross-cohort pooling and diag ranking",
       "pdeobs.bench.stats", "NO", cohorts=tuple(COHORTS)),
    _c("E11", "information-permission codes P-STAT ... P-MEAS", "P", "public", "bench",
       "Card.permissions; printed with every bench score", "pdeobs.bench.catalog.PERMISSIONS", "NO", cohorts=tuple(COHORTS)),
    # ------------------------------------------------------------------------------------------------ analyses
    _c("A01", "REV-INFO Gaussian information and coverage proxies", "P", "public", "bench",
       "bench.analyze('info') over pdeobs.revision.information (the information-measure module, byte-identical copy)",
       "pdeobs.bench.analyses.info", "B17", cohorts=("rev", "x5"), receipts=("R14",)),
    _c("A02", "INFO-EXT / INFO-fix (geometry, risk, nested sets, difficulty prediction, I1-I10)", "P", "public", "bench",
       "bench.analyses.info_ext (REV-INFO-EXT port, reproduces its recorded defects) and bench.analyses.info_fix (X5-INFO I1-I10, the "
       "corrected analysis); I6 / I7 replays stay on the bridge; the INFO-EXT linear estimators (cov_oct / cov_pinv / cov_fixed_noise) "
       "and their score are in bench.classical (part A, reb/analyze_information.py:92-93,137-166); the INFO-EXT / INFO-fix tables "
       "belong to part C", "pdeobs.bench.analyses.info_ext", "LIB (port)", cohorts=("rev", "x5"), receipts=("R14",),
       rstat="planned (R14, class T1)",
       src={"ported_from": "reb/analyze_information.py, reb/info.py, reb/information.py, 75f3de3:reproduce/october/analyze_information.py, "
                           "rex/info_fix.py (sha256 values in info_ext.SOURCES / info_fix.SOURCES)"}),
    _c("A03", "deployment risk R_deploy (equal / skew_U256 weightings)", "P", "public", "bench",
       "bench.analyze('deploy'): port of the numpy core of rex/stageF.py deploy (deploy_risk, matrix_stats)",
       "pdeobs.bench.analyses.deploy", "NO", cohorts=("rev", "x5"), receipts=("R14",),
       src={"ported_from": "rex/stageF.py::deploy_risk,matrix_stats (frozen_deploy weightings)"}),
    _c("A04", "thinning SUB (four error kinds, repair fraction, verdicts)", "P", "public", "bench",
       "bench.analyses.sub: arms, thinned masks (bench.thin), the four error kinds, repair fraction / unrepaired share intervals, "
       "verdicts and flags; diag:static_projection is a labelled secondary diagnostic", "pdeobs.bench.analyses.sub", "LIB (port)",
       cohorts=("rev", "x5"), receipts=("R12",), rstat="planned (R12)",
       src={"ported_from": "reb/sub_old.py, reb/sub_v2.py, reb/sub_aggregate.py, reb/sub_status.py, reb/fftsem.py, rex/stageF.py (sub, sub-thin)"}),
    _c("A05", "OVERLAP nearest-state audit", "P", "public", "bench",
       "bench.analyses.overlap: exact hashes, exhaustive float64 FFT distances, banks, symmetry groups, two-sample statistics, "
       "provenance lineage; the M12 observation-only retrieval core (retrieve / select_on_dev)", "pdeobs.bench.analyses.overlap",
       "LIB (port)", cohorts=("rev", "x5"), receipts=("R13",), rstat="planned (R13)",
       src={"ported_from": "reb/overlap.py, reb/provenance.py, rex/stageF.py (overlap)"}),
    _c("A06", "cost timing (T8, x5 COST, PF5 stages)", "P", "public", "bench",
       "COST timing PROTOCOL (class T5; the numbers are environment records, never replayed): the frozen x5 definition (rex/stageF.py "
       "frozen_cost_def), the T8 protocol and task files (rev8k/costbench.py, plan8k/make_t78.py), plans and protocol digests (same "
       "plan -> same digest), the timers (one warm-up, synchronize, medians; pool input cold / warm, inference, whole at batch 1 / 32 / "
       "128; T8 cold / warm / batch 1), T8 classical (cov_n1 + gappy POD; its mean error equals the N7 mean, T1), RINO and PF5 stage "
       "timers over bench.rino / bench.forecast, readers of the stored timing records (public view: no host, job, partition, path or "
       "GPU UUID), the PF5 stage seconds (pf5/aggregate.py table5_stages, T0) and accounting rows (identifying columns dropped), the "
       "R19 protocol check", "pdeobs.bench.analyses.cost", "LIB (protocol port)",
       cohorts=("oct_v4", "pf5", "x5"), receipts=("R19",), rstat=P3,
       src={"ported_from": "rev8k/costbench.py:22-169; rex/x5cost.py:37-291; rex/stageF.py:542,1240-1583,1620-1621; rex/stageD.py:53-75,"
                           "999-1009; pf5/aggregate.py:24-26,348-363,436-503,539-549; plan8k/make_t78.py:14-37 (sha256 in "
                           "pdeobs.bench.analyses.cost.SOURCES)"},
       notes="SDIFT: protocol and plugin hook only (sdift_cost times the user's own SDIFTCostStages and labels it "
             "bench.sdift.PLUGIN_LABEL); no SDIFT code; the campaign's SDIFT timings ran the unlicensed upstream internally and stay "
             "stored environment records (read_cost_record). The neural timers take the user's loader / prepare / forward callables "
             "(the October networks themselves load through bench.load, phase 3a). Training GPU-seconds are attributed "
             "(training_cost; indicative, never a method cost)."),
    _c("A07", "E1 RPB OOD diagnosis", "P", "public", "bench",
       "bench.analyses.e125.run_e1: port of rev8k/rpbdiag.py (post hoc; OOD never selects anything); results in "
       "results/revision_october/final_analyses/e1_*.json", "pdeobs.bench.analyses.e125", "LIB (port)", cohorts=("oct_v4",),
       receipts=("R07",), rstat="planned (phase-2 CPU job: E1 full run against the published comparison)"),
    _c("A08", "E2 data-consistent transfer (D / C under raw, hid, hid_rel)", "P", "public", "bench",
       "bench.analyses.e125.run_e2: port of rev8k/dcscore.py over E03 (dc_split) + E06", "pdeobs.bench.analyses.e125", "LIB (port)",
       cohorts=("oct_old", "oct_v2", "oct_v4"), receipts=("R03", "R04"), rstat="planned (phase-2 CPU job: E2 per-record mode, exact)"),
    _c("A09", "numerical quality (reference route, pilots, gates, manufactured solutions)", "P0", "public", "existing",
       "public CLI: python -m pdeobs.revision numcheck / v2-pilot; pdeobs.quality", "pdeobs.revision.numchecks", "LIB+CLI",
       cohorts=("oct_v2", "oct_old")),
    _c("A10", "confirmation and paired statistics (T7 1,425 comparisons; E4 RPB)", "P", "public", "bench",
       "T7 (rev8k/n7stats.py, verbatim): describe (n, missing / non-finite, mean, median, p90, p95, max, failure rate rel L2 >= 1, "
       "Skill_mu vs the training mean), the regime-stratified parent bootstrap shared by every method / view / seed of a slice (seed = "
       "the task seed + the slice's index in the sorted slice list), C1 (the 1,425 per-seed cov_n1 comparisons of "
       "label_t7_c1_1425.csv), C2 (D3 / C3, MXR3), C3 (grid jitter), C4 (NS nested K), C5 (V4-E); E4 (rev8k/rpbstats.py, verbatim): "
       "MXR2 vs the destination specialist, neural vs covariance / gappy POD / interpolation, FNO vs Voronoi-CNN + normaliser, ID and "
       "OOD separately (plain bootstrap, B 2000, seed 20261016); over E06 (bench.stats.resamples presets oct_t7 / rpb_e4, "
       "revision.stats.paired_difference) and E08 (PerRecordTable input routes); population guards refuse duplicated ids, incomplete "
       "blocks and changed denominators", "pdeobs.bench.analyses.confirm", "LIB (port)", cohorts=("oct_v2", "oct_v4"),
       receipts=("R04",), rstat=P3,
       src={"ported_from": "rev8k/n7stats.py:26-349; rev8k/rpbstats.py:18-101; plan8k/make_t78.py:21-23 (sha256 in "
                           "pdeobs.bench.analyses.confirm.SOURCES)"}),
    _c("A11", "transfer cost D / C (matched vs off-pattern), grid and V2", "P0", "public", "bench",
       "bench.analyze('transfer_dc') over pdeobs.revision.stats.matched_offpattern", "pdeobs.bench.analyses.transfer", "LIB+SCR",
       cohorts=("s_grid", "oct_v2", "oct_v4"), receipts=("R04",)),
    _c("A12", "grid result analyses (prediction verification, archived index, difficulty)", "P0", "public", "existing",
       "public results + tools/prediction_analysis, tools/archived_results.py", "tools/prediction_analysis", "SCR+DOC",
       cohorts=("s_grid", "s_mix5")),
    _c("A13", "study aggregations STATIC-5 / FORECAST-5 / REAL-5", "P", "public", "bench",
       "study aggregations (tier P since the aggregates are frozen): STATIC-5 (bench.analyses.x5_static5: 180 coverage rows = 150 slots "
       "+ 30 X5F arms, statuses REUSE / REUSE-WITH-CAVEAT / UNQUALIFIED / NEW-X5S / PENDING / MISSING + ADAPTATION-ADMITTED; no new "
       "score read before the freeze; the 1,140 frozen named comparisons with the parent bootstrap B 10,000 seed 20261110 and the 196 "
       "of the admitted RINO adaptation; detectors; per-record export; recompute_named = the STATIC-5 part of R04), FORECAST-5 "
       "(bench.analyses.x5_fc5: 75 + 15 slots EXISTS / NEW / MISSING / ADAPTATION-ADMITTED, paired comparisons against the hybrid with "
       "bench.stats.pf5_paired, horizons, seeds, extra pairs, the SDIFT admission, the frozen-rule check, ks_collect), REAL-5 "
       "(bench.analyses.x5_real5: N1-N6 = 130 paired comparisons on the physical-run bootstrap B 2,000 seed 0, cells, 120 coverage "
       "rows). Pure functions over stored files; every root is an argument or an environment variable; bench.analyze('static5' | "
       "'forecast5' | 'real5', config)", "pdeobs.bench.analyses.x5", "LIB (port)", cohorts=("x5",), receipts=("R04", "R11"), rstat=P3,
       src={"ported_from": "rex/static5.py:58-1830 (a2d1d23bba6b9d52a71666aa89c11b19424fe321244b5207e82b81871c904736); "
                           "rex/fc5.py:59-97,151-247,379-426,833-860,1587-2327 (4dde357b0e4bf4995881a2f05c9b8eb34125a49f243f11e6b23a5a3f84c82bf8); "
                           "rex/real5.py:65-89,149-221,321-339,845-1031 (736a7d54388cc6ca9afb64cfb00520aeaf6831f3857b268ffabd99995e8158bd)"},
       notes="final read-outs: results/static5/aggregate/20261113T032817Z_adm1 (coverage 20261113T032816Z_postadmit: REUSE 48, "
             "REUSE-WITH-CAVEAT 36, ADAPTATION-ADMITTED 24, NEW-X5S 66, MISSING 6; named 874 computed + 266 withheld; named_adapted 196), "
             "results/fc5/aggregate/x5final_adm_20261112 (EXISTS 45, NEW 12, ADAPTATION-ADMITTED 15, MISSING 3; crosscheck 43,200 / 0; "
             "reuse 1,025 / 0), results/real5/x5-20261110/aggregate/main (632 cells, 130 comparisons, 120 coverage rows); the rex step "
             "admit and the RINO-PIV gate are not ported (one-time PI action; no RINO-PIV code)"),
    _c("A14", "run registry, census and cost accounting", "R", "results_only", "results_only",
       "counts only; raw records (account and job ids) stay out", "", "NO", cohorts=("rev", "x5"),
       notes="the PF5 accounting rows reader drops account / user / job / node / path columns: bench.analyses.cost.read_accounting_rows "
             "(A06)"),
    # ------------------------------------------------------------------------------------------------ infrastructure
    _c("I01", "bring-your-own measurement data (pdeobs-measurements/1)", "P0", "public", "existing",
       "documented public API: pdeobs.measurements (verified by c147)", "pdeobs.measurements", "DOC", OWN + "; adapter reads the user's CC BY-NC copy",
       cohorts=("rev", "x5"), receipts=("c147",), rstat="verified c147", contract="pdeobs-measurements/1"),
    _c("I02", "bring-your-own-method scoring on V2 / RPB", "P", "public", "bench",
       "bench.from_callable / bench.predict (target-free) / bench.score; built-ins zero and nearest; covariance reference as a "
       "bring-your-own predictor: bench.classical.fit_reference('cov_linear').predictor() (float32 predictions through bench.predict; "
       "exact float64 replays through the runners)",
       "pdeobs.bench.methods", "SCR", cohorts=("oct_v4",)),
    _c("I03", "replay and retraining tools (path-C replay, path-D, HF inventory, evidence)", "P0", "public", "existing",
       "reproduce/october/*.py, pdeobs.evidence", "reproduce/october", "SCR+DOC", cohorts=("path_d",)),
    _c("I04", "FFT semantics (cuFFT-compatible CPU inverse FFT; dropping semantics)", "P0", "public", "existing",
       "pdeobs.revision.fftcompat; the bench fft= option is bench.load(..., fft='auto' | 'native' | 'cufft_compat') (phase 3a)",
       "pdeobs.revision.fftcompat", "LIB",
       notes="dropping semantics of the grid verification: bench.analyses.sub.irfft2_drop / fft_context"),
    _c("I05", "provenance and receipts (hostname scrub for anything public)", "P", "public", "bench",
       "bench.rules.scrub (hostname, account and absolute-path scrub of receipts)", "pdeobs.bench.rules.scrub", "DOC"),
    _c("I06", "cluster execution layers (lanes, pools, payloads, choosers)", "X", "withheld", "excluded",
       "never public API (holds account and scheduler detail)", "", "NO", redis="excluded"),
)

# Appendix A of the inventory: the 91 census study ids -> components ("status:" entries are study status cards).
STUDY_COMPONENTS: Mapping[str, tuple[str, ...]] = {
    "ARCHIVE-448": ("A12", "T02"), "E1": ("A07", "M09"), "E2": ("A08", "E03"), "E3": ("A09",), "E4": ("A10", "E06"),
    "E5": ("F10", "M08"), "E6": ("T06", "O07", "O15"), "FAIL-AUDIT": ("T09", "E10"), "H0": ("T02", "T08"), "H1": ("M02", "M10"),
    "H2/P2": ("T02", "O03"), "H3": ("M04", "M06", "T02"), "H4": ("status:h4",), "H5": ("T06", "F10"), "H6": ("status:h6",),
    "H7": ("T06", "O01"), "H8": ("A09",), "N1": ("M09",), "N2": ("O08", "M09"), "N3": ("O07", "T06"), "N4": ("O09",),
    "N5": ("O06", "T05"), "N6": ("T06",), "N7": ("D06", "O15"), "N8": ("D05", "T06"), "P3": ("M10", "F07"),
    "P4": ("T03", "M03", "M04"), "P4n-OCT": ("T03",), "P5": ("M05", "T03"), "P6": ("T06",), "P7": ("O08", "T06"), "P8.2": ("A09",),
    "PATH-D": ("T03", "I03"), "PF5": ("D09", "D10", "O13", "O14", "F01", "F02", "F03", "F04", "F07", "F08", "F09", "F10", "E05"),
    "REBUTTAL-ACCOUNTING": ("A14",), "REPAIR-CNO2": ("M05", "T03"), "REPAIR-FNO8": ("M03", "T03"), "REV-BROAD": ("status:rev_broad",),
    "REV-INFO": ("A01",), "REV-INFO-EXT": ("A02", "A03", "M09"), "REV-OVERLAP": ("A05", "M12", "F08"), "REV-PDEFIND": ("F01", "F10"),
    "REV-REAL": ("D11", "O11", "M11", "E04", "I01"), "REV-RINO": ("M07", "O15"), "REV-SDIFT": ("F05",), "REV-SUB": ("O10", "A04"),
    "RPB": ("D08", "O05", "T03"), "S-GRID": ("D01", "D02", "O01", "M01", "M02", "T01", "E01"), "S-GRID-STATDIAG": ("E03",),
    "S-MIX5": ("O03", "T05", "A12"), "S-SUB117": ("M01", "status:s_sub117"), "SEPT-PREDVERIFY": ("A12", "I04"), "SUPP-1001": ("D12",),
    "SW-ANON": ("I05",), "SW-DEPOSITS": ("I03",), "SW-EQ17": ("A01", "A02"), "SW-FULLTEST": ("status:sw_fulltest",),
    "SW-LICENCE": ("status:sw_licence",), "SW-REBTESTS": ("status:sw_rebtests",), "SW-RELEASE-1028": ("I03",), "T7": ("A10", "M09"),
    "T8": ("A06",), "V2-BURGERS": ("D07",), "V2DATA": ("D03", "A09"), "V2dev": ("T08",), "V4-A": ("A14", "E10"), "V4-B": ("T03", "T08"),
    "V4-C": ("T03", "M03", "M04", "M05", "M06"), "V4-D": ("T04", "M08", "M10"), "V4-E": ("T06", "F10"), "V4-P6": ("T06",),
    "V4-P7": ("T06", "O08"), "V4CLS": ("M08", "M10", "F07"), "X5-FC5": ("F02", "F03", "F04", "F05", "A13"), "X5-FC5-CTRL": ("F06",),
    "X5-INFO": ("A02",), "X5-INFO-I1": ("A01", "A02"), "X5-INFO-I2": ("A02",), "X5-INFO-I3": ("A02", "M06"), "X5-L11": ("I01",),
    "X5-LEDGER": ("status:x5_ledger",), "X5-REAL5": ("O12", "A13", "E04"), "X5-ST5": ("T07", "A13", "M03", "M04", "M05", "M06", "M07", "M08"),
    "X5-STAGEA-RINO": ("M07", "E09"), "X5-STAGEA-SDIFT": ("F05", "E09"), "X5-STAGEA2": ("M07", "F05"),
    "X5-STAGED": ("O06", "O07", "O08", "O09", "O15"), "X5-STAGEF-COST": ("A06",), "X5-STAGEF-DEPLOY": ("A03",),
    "X5-STAGEF-OVERLAP": ("A05",), "X5-STAGEF-SUB": ("A04",),
}

# Study status cards: studies with no executable component (inventory 2.9 and appendix A).
STUDY_STATUS: Mapping[str, str] = {
    "status:h4": "H4: status-only study of the October old-data blocks; no executable path (census disposition)",
    "status:h6": "H6: status-only study of the October old-data blocks; no executable path (census disposition)",
    "status:rev_broad": "REV-BROAD: status-only follow-up item; no executable path",
    "status:s_sub117": "S-SUB117: the fixed 13-pair, 117-model configuration-matched subset of the grid (a subset card of M01)",
    "status:sw_fulltest": "SW-FULLTEST: software record (repository test runs); not a component",
    "status:sw_rebtests": "SW-REBTESTS: software record (follow-up test runs); not a component",
    "status:sw_licence": "SW-LICENCE: licence and redistribution record (inventory section 2.10); carried by every card's licence field",
    "status:x5_ledger": "X5-LEDGER: expansion ledger (results-only reader, counts and labels only)",
}


def _with_studies(cards: Iterable[Card]) -> dict[str, Card]:
    inv: dict[str, list[str]] = {}
    for study, comps in STUDY_COMPONENTS.items():
        for c in comps:
            inv.setdefault(c, []).append(study)
    return {c.id: replace(c, studies=tuple(sorted(inv.get(c.id, ())))) for c in cards}


COMPONENTS: dict[str, Card] = _with_studies(_COMPONENTS)


# ---------------------------------------------------------------------------------------------------------------- registries
@dataclass(frozen=True)
class Entry:
    """A registry entry ``namespace:label`` and the component that serves it."""

    key: str
    component: str
    status: str
    note: str = ""
    method_status: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "component": self.component, "status": self.status, "note": self.note, "method_status": self.method_status}


REGISTRY_KINDS = ("datasets", "observations", "suites", "methods", "diagnostics", "policies", "scorers", "statistics", "analyses",
                  "cohorts", "grids")
REGISTRIES: dict[str, KeyedRegistry[Entry]] = {k: KeyedRegistry(k) for k in REGISTRY_KINDS}


def _status_of(component: str) -> str:
    return COMPONENTS[component].status


def _add(kind: str, key: str, component: str, *, status: str | None = None, note: str = "", ms: str | None = None) -> None:
    REGISTRIES[kind].add(key, Entry(key=key, component=component, status=status or _status_of(component), note=note, method_status=ms))


PAPER_PDES = ("darcy", "poisson", "helmholtz", "heat", "reaction_diffusion", "burgers", "navier_stokes")
V2_ELLS = ("ell022", "ell009", "ell0025")
for _p in PAPER_PDES:
    _add("datasets", f"paper:{_p}", "D01")
for _p in ("poisson", "darcy"):
    for _e in V2_ELLS:
        _add("datasets", f"v2:{_p}_{_e}_ref128", "D03")
for _e in V2_ELLS:
    _add("datasets", f"v2:ns_{_e}_ref128", "D04")
    _add("datasets", f"v2:burgers_{_e}_ref128", "D07", note="status only: failed the numerical gate")
_add("datasets", "rpb:poisson_rpb_ref128", "D08", note="stored grid 64^2")
_add("datasets", "pf5:paper_forecast_2d", "D09", note="alias of the paper rollout view")
_add("datasets", "pf5:ks_v1", "D10", note="pdeobs.bench.forecast.ks1d.dataset (parts train / validation / test / dev_train / dev_val; "
                                         "grid:periodic_1d)")
_add("datasets", "measured:realpdebench_cylinder_piv", "D11")
_add("datasets", "supp1001:rough_smooth_pairs", "D12")

for _lab in ("r50", "r65", "r80", "bl", "li", "h", "v", "bd", "cl"):
    _add("observations", f"paper:{_lab}", "O01")
for _lab in ("random", "grid", "block", "line", "horizontal", "vertical", "boundary", "clustered", "full"):
    _add("observations", f"general:{_lab}", "O02")
_add("observations", "custom:any", "O02", note="a factory registered in pdeobs.registry.MASK_REGISTRY")
_add("observations", "stored:mask", "O02", note="the mask carried by an inference input package")
for _k in (64, 128, 256, 512, 1024, 2048, 4096, 16384):
    _add("observations", f"v2:u{_k}", "O04" if _k in (256, 1024, 16384) else "O06")
for _lab in ("c256", "c1024", "l256", "l1024", "g256"):
    _add("observations", f"v2:{_lab}", "O04")
for _lab in ("gt1x_k256", "gt1y_k256", "gt2x_k256", "gt2y_k256") + tuple(f"gj{r}_k256_r{q}" for r in (1, 2, 3) for q in (0, 1, 2)):
    _add("observations", f"v2:{_lab}", "O07")
_add("observations", "v2aug:gj2_k256", "O07", note="training augmentation only: a fresh jitter per (parent, epoch)")
for _lab in ("mxr3_k256", "mxr6_k256_k1024", "mxr2_k256"):
    _add("observations", f"mix:{_lab}", "O05")
for _lab in ("old_mxr3", "old_mxf3", "old_mxc3"):
    _add("observations", f"mix:{_lab}", "O03", status="bench", note="bench.policies.old_mixture_mask")
_add("observations", "mix:old_mxc2", "O03", status="status", note="declared, never executed (no mask rule in the campaign)")
_add("observations", "mix:mixed_nine_views", "O03", status="bench",
     note="pdeobs.bench.policies_p3 (training only; S-MIX5 nine-view mixture, fixed per record)")
_add("observations", "mix:ks_mxr3", "O13", note="pdeobs.bench.forecast.ks1d.mixture_masks (training only)")
_add("observations", "mix:piv_mxr2", "O11", status="bench", note="bench.policies.piv_mixture_cells (training only)")
for _lab in ("ku64", "kl64", "kc64", "ku32", "ku96"):
    _add("observations", f"ks1d:{_lab}", "O13", note="pdeobs.bench.forecast.ks1d (draw 0 = evaluation masks)")
for _lab in ("u256", "c256", "u1024", "g256"):
    _add("observations", f"piv:{_lab}", "O11")
_add("observations", "piv:xw256", "O12", status="bench", note="pdeobs.measurements.regions.xw_cells / xw_inputs")

_SUITE_COMPONENT = {"v2eval7": "O15", "n2noise": "O08", "v2noise14": "O08", "n3geom": "O07", "n4shift": "O09", "n5nested": "O06",
                    "n7confirm": "O15", "v2full1": "O15", "e5compose": "F10", "rpbood": "O15", "v2eval7_prefix_pass250": "O15",
                    "old9": "O01", "h5": "O15", "x5nested": "O06", "x5geom": "O07", "x5noise": "O08", "x5eval7": "O15",
                    "pf5_primary": "O14", "pf5_supplementary": "O14", "ks_primary": "O13", "ks_supplementary": "O13", "real4": "O11",
                    "real_xw256": "O12", "rino30": "O15", "sub_grid": "O10", "sub_v2": "O10"}
_SUITES_PHASE2: set[str] = set()          # phase 3, part B serves the last two (e5compose, v2eval7_prefix_pass250)
_SUITE_NOTES = {"ks_primary": "pdeobs.bench.forecast.ks1d.suite", "ks_supplementary": "pdeobs.bench.forecast.ks1d.suite",
                "real_xw256": "pdeobs.measurements.regions.VIEWS5 / view_cells (U256, C256, G256, U1024, XW256)",
                "sub_grid": "arm declarations: pdeobs.bench.analyses.sub.suite('sub_grid') (a dict; ObservationSuite cannot hold a ThinSpec)",
                "sub_v2": "arm declarations: pdeobs.bench.analyses.sub.suite('sub_v2')",
                # phase 3, part B (bench.suites_p3)
                "e5compose": "pdeobs.bench.suites_p3.plan_e5 / run_e5_plan / check_e5_against_stored; arms under diag: only "
                             "(diag:e5_compose_cov, diag:e5_compose_nearest, diag:true_u0_fullstate), never ranked",
                "v2eval7_prefix_pass250": "pdeobs.bench.suites_p3.plan_prefix / plan_prefix_from_task (P6 / V4P6 prefix state; run by "
                                          "suites_p2.run_plan)"}
for _s, _comp in _SUITE_COMPONENT.items():
    _add("suites", f"suite:{_s}", _comp, status="phase2" if _s in _SUITES_PHASE2 else "bench", note=_SUITE_NOTES.get(_s, ""))

_METHODS = {
    # the public grid methods keep their existing pdeobs.api names (MODEL_SPECS)
    "grid:ufno_2d": ("M01", "qualified"), "grid:fno": ("M01", "qualified"), "grid:cno": ("M01", "qualified"),
    "grid:deeponet": ("M01", "qualified"), "grid:gnot": ("M01", "qualified"), "grid:transolver": ("M01", "qualified"),
    "grid:pino": ("M01", "qualified"), "grid:jeno": ("M01", "withheld"),
    "method:fno_v2": ("M03", "qualified"), "method:voronoi_cnn": ("M04", "qualified"), "method:cno_classic": ("M05", "qualified"),
    "method:senseiver_v2": ("M06", "qualified"), "method:rino_v1": ("M07", "labelled_adaptation"),
    "method:rino_v2": ("M07", "labelled_adaptation"), "method:cov_linear": ("M08", "reference"), "method:cov_n1": ("M09", "reference"),
    "method:cov_noise_aware": ("M09", "reference"), "method:cov_pinv": ("M09", "reference"), "method:cov_fixed_noise": ("M09", "reference"),
    "method:gappy_pod_ridge": ("M10", "reference"), "method:linear_interp_nearest_fallback": ("M10", "reference"),
    "method:observed_mean": ("M10", "reference"), "method:train_mean": ("M10", "reference"), "method:zero_output": ("M10", "reference"),
    "method:retrieval_obs": ("M12", "reference"), "method:retrieval_obs_extended_bank": ("M12", "reference"),
    "method:pod_affine_dynamics": ("F07", "reference"),
    "method:cov_affine_dynamics": ("F07", "reference"), "method:mean_future_trajectory": ("F07", "reference"),
    "method:pod_persistence": ("F09", "reference"),
    "method:interp_persistence": ("F09", "reference"), "method:pdefind_hybrid": ("F01", "qualified"),
    "method:pdefind_cov_discovered": ("F01", "qualified"), "method:fno_ar": ("F02", "qualified"), "method:deeponet_ar": ("F03", "qualified"),
    "method:cno_ar": ("F04", "qualified"), "method:fno1d_ks": ("F02", "qualified"), "method:deeponet1d_ks": ("F03", "qualified"),
    "method:cno1d_ks": ("F04", "unqualified"), "method:latent_linear": ("F07", "reference"), "method:retrieval_traj": ("F08", "reference"),
    "method:persistence_cov": ("F09", "reference"), "method:fullstate_control": ("F06", "reference"),
    "method:fullstate_control_cov": ("F06", "reference"), "method:sdift_local": ("F05", "unqualified"),
    "method:measured_fno": ("M11", "qualified"), "method:measured_voronoi": ("M11", "qualified"),
    "method:measured_covariance": ("M11", "reference"),
    "method:zero_fill": ("I02", "reference"), "method:nearest_fill": ("I02", "reference"),
}
# entry statuses that differ from the component status, and the entry notes (phase-2 fragments p2a / p2b / p2c)
_METHOD_STATUS = {"method:deeponet_ar": "existing", "method:cno_ar": "existing"}
_METHOD_NOTES = {
    # part A: classical references (bench.classical)
    "method:cov_linear": "V4cls rule; bench.classical.run_v4cls / fit_reference",
    "method:cov_n1": "bench.classical.run_n1 / run_n7 / fit_reference",
    "method:cov_noise_aware": "bench.classical.run_n2 / fit_reference(level, s_train)",
    "method:cov_pinv": "bench.classical.info_ext_predictions",
    "method:cov_fixed_noise": "bench.classical.info_ext_predictions",
    "method:gappy_pod_ridge": "P3 / V4cls rules",
    "method:linear_interp_nearest_fallback": "bench.classical runners",
    "method:observed_mean": "bench.classical runners",
    "method:train_mean": "bench.classical runners",
    "method:zero_output": "bench.classical runners",
    "method:pod_affine_dynamics": "V2 NS: bench.classical runners",
    "method:cov_affine_dynamics": "V2 NS: bench.classical.run_v4cls",
    "method:mean_future_trajectory": "the training mean of frames 1-3 (dynamic train_mean), bench.classical runners",
    "method:pod_persistence": "V2 NS: bench.classical runners",
    "method:interp_persistence": "V2 NS: bench.classical runners; the public interpolation Persistence: pdeobs.methods",
    # part B: forecasting (a predictor needs stored artefacts: bench.method(key) returns the card with this constructor)
    "method:pdefind_hybrid": "pdeobs.bench.forecast.predictors.hybrid (stored artefacts) / pdefind + encoders steps; seeds = encoder seeds on "
                             "one discovery fit",
    "method:pdefind_cov_discovered": "pdeobs.bench.forecast.predictors.cov_discovered",
    "method:fno1d_ks": "pdeobs.bench.forecast.neural1d (load_model + predictors.neural1d)",
    "method:deeponet1d_ks": "pdeobs.bench.forecast.neural1d",
    "method:cno1d_ks": "UNQUALIFIED: pre-declared gate failed (E-0010, 0.1168 > 0.1); predictors.neural1d / neural1d.step_final raise GateFailed",
    "method:latent_linear": "pdeobs.bench.forecast.predictors.references (pf5 linear_ref)",
    "method:retrieval_traj": "pdeobs.bench.forecast.predictors.references (pf5 retrieval)",
    "method:persistence_cov": "pdeobs.bench.forecast.predictors.references (pf5 persistence)",
    "method:fullstate_control": "pdeobs.bench.forecast.predictors.fullstate_control_ks / fullstate_control_2d; control.compose_ks / step_compose2d",
    "method:fullstate_control_cov": "pdeobs.bench.forecast.control (with_cov)",
    "method:fno_ar": "pdeobs.bench.forecast.predictors.fno_ar_campaign (replay of PF5 MXR3 campaign checkpoints); training: campaign bridge",
    "method:deeponet_ar": "documented pdeobs.api; PF5 2-D campaign checkpoints: no bench loader (open)",
    "method:cno_ar": "documented pdeobs.api; X5 CNO 2-D runs by the campaign trainer",
    # part C: adapters, RINO, SDIFT, OVERLAP
    "method:cno_classic": "fail-closed adapter pdeobs.bench.adapters.cno (CNO MIT + NVIDIA Source Code License, non-commercial); never vendored",
    "method:senseiver_v2": "fail-closed adapter pdeobs.bench.adapters.senseiver; the run-id token 'senseiver' resolves here (announced alias)",
    "method:rino_v1": "RINO, PDE-OBS task adaptation (v1): pdeobs.bench.rino; verdict adaptation_with_fidelity_gap; unpublished: PI decision 3 open",
    "method:rino_v2": "RINO, PDE-OBS task adaptation (v2 dictionary), fidelity limits stated: pdeobs.bench.rino; verdict pending (r7v2); "
                      "unpublished: PI decision 3 open; RPB: new, not evaluated",
    "method:sdift_local": "stays results_only (require() raises 'results-only'); readers and the plugin protocol: pdeobs.bench.sdift; label "
                          "unqualified_local_adaptation",
    # phase 3, part A: the October checkpoint loader (bench.load)
    "method:fno_v2": "pdeobs.bench.load: B.load('method:fno_v2', ckpt, recipe=<run id>, expected_sha256=...) | load_run(<run dir>); "
                     "CompactFNO2d + NormWrap + rollout wrapper; fft auto | native | cufft_compat",
    "method:voronoi_cnn": "pdeobs.bench.load (nearest-observation fill input); port of kfukami/Voronoi-CNN @99f043dc: Apache-2.0, README "
                          "asks for academic research use only",
    # phase 3, part B: observation-only retrieval (bench.forecast.retrieval_obs)
    "method:retrieval_obs": "pdeobs.bench.forecast.retrieval_obs.retrieval_obs / predict (target-free; P-FCST; t0 bank; development choice)",
    "method:retrieval_obs_extended_bank": "pdeobs.bench.forecast.retrieval_obs.retrieval_obs(..., ext=True): extra training-information arm "
                                          "(every stored training frame t <= T - 4); refused unless the stored time offsets allow it",
}
for _k, (_comp, _ms) in _METHODS.items():
    _st = "bench" if _k in ("method:zero_fill", "method:nearest_fill") else ("withheld" if _ms == "withheld" else None)
    if _comp == "M01" and _ms != "withheld":
        _st = "existing"
    _add("methods", _k, _comp, status=_METHOD_STATUS.get(_k, _st), ms=_ms, note=_METHOD_NOTES.get(_k, ""))

_DIAG_NOTES = {
    "diag:true_u0_fullstate": "pdeobs.bench.forecast.control / predictors.true_u0_fullstate_ks (privileged: complete true u0)",
    "diag:true_u0_discovered": "pdeobs.bench.forecast.evaluate / predictors.true_u0_discovered",
    "diag:true_equation_true_params": "pdeobs.bench.forecast.evaluate / predictors.true_equation_true_params (true per-record parameters "
                                      "supplied explicitly)",
    "diag:supplied_parameter": "pdeobs.bench.forecast.evaluate.step_evaluate_rev (REV-PDEFIND discovered_supplied arm)",
    "diag:dense_time": "pdeobs.bench.forecast.pdefind.step_discover arm extra_information_all_15_frames (discovery only, sensitivity)",
    "diag:enc_mxr3fno_ones": "pdeobs.bench.forecast.control / predictors.enc_mxr3fno_ones_ks; ordinary information, zero-training diagnostic "
                             "(campaign label); kept under diag: and never ranked",
    "diag:e5_compose_cov": "pdeobs.bench.analyses.e125.run_e5 (E5 covariance-u0 arm; never ranked)",
    "diag:e5_compose_nearest": "pdeobs.bench.analyses.e125.run_e5 (E5 nearest-fill-u0 arm; never ranked)",
}
for _lab in ("true_u0_fullstate", "true_u0_discovered", "true_equation_true_params", "supplied_parameter", "dense_time",
             "enc_mxr3fno_ones", "e5_compose_cov", "e5_compose_nearest"):
    _add("diagnostics", f"diag:{_lab}", "F10", ms="privileged_diagnostic", note=_DIAG_NOTES[f"diag:{_lab}"])
_add("diagnostics", "diag:static_projection", "A04", ms="privileged_diagnostic", note="pdeobs.bench.analyses.sub (labelled secondary diagnostic)")
_add("diagnostics", "diag:rino_projection_floor", "M07", ms="privileged_diagnostic", note="validation only")
_add("diagnostics", "diag:oracle_full_u0", "A05", status="bench", ms="privileged_diagnostic",
     note="OVERLAP oracle arm (true full u0); P-ORACLE; never ranked")
_add("diagnostics", "diag:oracle_full_u0_extended_bank", "A05", status="bench", ms="privileged_diagnostic",
     note="OVERLAP oracle arm on the extended bank; P-ORACLE; never ranked")

for _lab in ("specialist", "mixture", "full_state"):
    _add("policies", f"policy:{_lab}", "T05" if _lab == "mixture" else "T04" if _lab == "specialist" else "T06", note="bench.policies")
_add("policies", "policy:augmentation", "T06", status="bench", note="GJ2_K256 per (parent, epoch) jitter (N3GJ2, E6)")
_RULE_NOTES = {
    "cov_reg_grid": "bench.classical.select_cov (rev8k/v4classical.py:149-172)",
    "gappy_rank_reg": "bench.classical.select_gappy (rev8k/v4classical.py:129-148)",
    "h0_lr": "bench.policies.h0_lr_rule (D-0005)",
    "pf5_recipe": "pdeobs.bench.forecast.pdefind.RULE_RECIPE (step_discover)",
    "pf5_policy": "pdeobs.bench.forecast.pdefind.RULE_POLICY (step_policy)",
    "pf5_encoder": "pdeobs.bench.forecast.encoders.RULE_ENCODER (choose_recipe)",
    "rino_r6": "semantics in bench.rino (r6_shortlist / r6_choose)",
    # phase 3, part D: the x5 choosers (bench.policies_x5)
    "st5_chooser": "pdeobs.bench.policies_x5.st5_choose (E-0005: lowest validation selection_score at 20k updates; a failed run loses; "
                   "ties n1 > m1 > n3; derived, the cluster tool is not public)",
    "sdift_t": "pdeobs.bench.policies_x5.sdift_choose (rex/sdift_fc5.py:371-377; T <= 2 on dev-val; rules only, no SDIFT code)",
    "fc5_cno_h0": "KS CNO1d: pdeobs.bench.forecast.neural1d.h0_choice; 2-D FC5 CNO: pdeobs.bench.policies_x5.fc5_cno_choose (D-0005 "
                  "through bench.policies.h0_lr_rule)",
}
for _lab in ("h0_lr", "v4_top2", "st5_chooser", "pf5_recipe", "pf5_policy", "pf5_encoder", "cov_reg_grid", "gappy_rank_reg", "rino_r6",
             "sdift_t", "fc5_cno_h0"):
    _add("policies", f"rule:{_lab}", "T08", note=_RULE_NOTES.get(_lab, "declared; semantics " + P2))
for _lab, _note in (("p3_gappy", "bench.classical.run_p3 (rev8k/v2classical.py:158-180)"),
                    ("n1_cov_reg", "bench.classical.select_cov_multi (rev8k/nclassical.py:191-214)"),
                    ("n2_noise_aware", "bench.classical.run_n2 (rev8k/nclassical.py:360-379)"),
                    ("v2_dev_lr", "bench.policies.v2_dev_lr_rule (D-0025)"),
                    ("real5_classical", "pdeobs.measurements.regions.classical_selection (rex/real5.py:774-803)")):
    _add("policies", f"rule:{_lab}", "T08", status="bench", note=_note)
_add("policies", "rule:rino_v1_develop", "M07", status="bench", note="v1 recipe choice on development (reb/rino.py:566-570)")
_add("policies", "rule:rino_v2_dictionary", "M07", status="bench", note="v2 dictionary choice c0-c6 on validation (rex/rino_qual.py:1602-1607)")
# phase 3, part B: the M12 development choice and the T09 completion gate
_add("policies", "rule:retrieval_obs_dev", "M12", status="bench",
     note="development choice of the retrieval setting (mode, k, weight): bench.analyses.overlap.select_on_dev via "
          "bench.forecast.retrieval_obs (reb/overlap.py:194-215)")
_add("policies", "rule:completion_gate", "T09", status="bench",
     note="pdeobs.bench.health.completion_gate (supp/train.py:483-500): epochs, ceil(draws / batch) x epochs steps, no health event, "
          "finite losses")
# phase 3, part D: the x5 policies (bench.policies_x5)
_add("policies", "policy:x5f_nearest_fill", "T07", status="bench",
     note="X5F arms: zero-fill task + fill_input nearest, same recipe / init group / seed (E-0006; pdeobs.bench.policies_x5.x5f_task / "
          "check_x5f_task)")
_add("policies", "rule:x5b_recipe", "T07", status="bench",
     note="x5B v2 recipe from choice_d2 + r6 choice_v2; R1 identity -> reuse note (rex/rino_qual.py:1855-1868; "
          "pdeobs.bench.policies_x5.x5b_recipe)")

_add("scorers", "scorer:pdeobs_strict_v1", "E01")
_add("scorers", "scorer:rev8k_strict_v1", "E02")
_add("scorers", "scorer:rev8k_stationary_1", "E03")
_add("scorers", "scorer:pdeobs_measurements_1", "E04")
_add("scorers", "scorer:pf5_joint_h3", "E05")
_add("scorers", "scorer:xw256_partition", "O12", note="pdeobs.measurements.regions.partition_errors / partition_score")

for _lab in ("parent_bootstrap", "plain_bootstrap", "run_bootstrap"):
    _add("statistics", f"stat:{_lab}", "E06")
for _lab in ("oct_t7", "rpb_e4", "st5_frozen", "pf5_fc5", "grid_tools", "sub", "real_runs"):
    _add("statistics", f"preset:{_lab}", "E06")

_ANALYSES = {"info": "A01", "info_ext": "A02", "info_fix": "A02", "deploy": "A03", "sub": "A04", "overlap": "A05", "cost": "A06",
             "e1_rpb_ood": "A07", "e2_dc_transfer": "A08", "e3_finer_targets": "A09", "e4_rpb_paired": "A10", "e5_compose": "F10",
             "t7_confirm": "A10", "transfer_dc": "A11", "numchecks": "A09", "static5": "A13", "forecast5": "A13", "real5": "A13"}
_ANALYSIS_NOTES = {"sub": "pdeobs.bench.analyses.sub:run", "overlap": "pdeobs.bench.analyses.overlap:run",
                   "info_ext": "pdeobs.bench.analyses.info_ext:run", "info_fix": "pdeobs.bench.analyses.info_fix:run",
                   "e1_rpb_ood": "pdeobs.bench.analyses.e125:run (analysis e1_rpb_ood)",
                   "e2_dc_transfer": "pdeobs.bench.analyses.e125:run (analysis e2_dc_transfer)",
                   "e5_compose": "pdeobs.bench.analyses.e125:run (analysis e5_compose; privileged diagnostic arms)",
                   # phase 3, part C (COST, T7 / E4) and part D (x5 study aggregations)
                   "cost": "pdeobs.bench.analyses.cost:run (modes protocol, plan, check, read, stages, t8_classical)",
                   "t7_confirm": "pdeobs.bench.analyses.confirm:run (analysis t7_confirm)",
                   "e4_rpb_paired": "pdeobs.bench.analyses.confirm:run (analysis e4_rpb_paired)",
                   "static5": "pdeobs.bench.analyses.x5:run (analysis static5)",
                   "forecast5": "pdeobs.bench.analyses.x5:run (analysis forecast5)",
                   "real5": "pdeobs.bench.analyses.x5:run (analysis real5)"}
for _lab, _comp in _ANALYSES.items():
    _add("analyses", f"analysis:{_lab}", _comp, note=_ANALYSIS_NOTES.get(_lab, ""))

for _lab in COHORTS:
    _add("cohorts", f"cohort:{_lab}", "E10", status="bench", note=COHORTS[_lab])

# grid kinds (part B; the same three kinds as pdeobs.bench.forecast.grids.GRID_KINDS)
_add("grids", "grid:regular_2d", "D03", status="bench", note="pdeobs.bench.forecast.grids")
_add("grids", "grid:periodic_2d", "D01", status="bench", note="pdeobs.bench.forecast.grids")
_add("grids", "grid:periodic_1d", "D10", status="bench", note="PROVISIONAL label (PI decision on the KS grid kind); rename = new key + "
                                                            "one-directional alias in forecast.grids.GRID_ALIASES")


# ---------------------------------------------------------------------------------------------------------------- queries
def cards() -> list[Card]:
    return [COMPONENTS[k] for k in sorted(COMPONENTS)]


def list_cards(kind: str | None = None, *, availability: str | None = None, tier: str | None = None, cohort: str | None = None,
               study: str | None = None, status: str | None = None) -> list[Card]:
    """Component cards filtered by group (``datasets`` ... or the letter D / O / ...), availability, tier, cohort, study, status."""
    out = cards()
    if kind:
        k = kind.lower()
        out = [c for c in out if c.group == k or c.id[0].lower() == k or GROUPS.get(kind.upper()) == c.group]
    if availability:
        out = [c for c in out if c.availability == availability]
    if tier:
        out = [c for c in out if c.tier == tier]
    if cohort:
        out = [c for c in out if cohort in c.cohorts]
    if study:
        out = [c for c in out if study in c.studies]
    if status:
        out = [c for c in out if c.status == status]
    return out


def list_entries(kind: str) -> list[Entry]:
    if kind not in REGISTRIES:
        raise BenchKeyError(f"unknown registry {kind!r}; registries: {', '.join(REGISTRY_KINDS)}")
    return [e for _, e in REGISTRIES[kind].items()]


def find_entry(key: str) -> tuple[str, Entry]:
    """(registry kind, entry) of a ``namespace:label`` key; a bare label must be unique over every registry."""
    ns, _ = split_key(key)
    hits: list[tuple[str, str]] = []
    errors: list[str] = []
    for kind, reg in REGISTRIES.items():
        try:
            hits.append((kind, reg.resolve(key, warn=True)))
        except BenchKeyError as exc:
            errors.append(str(exc))
            if "confusable" in str(exc) or "several namespaces" in str(exc):
                raise
    if not hits:
        raise BenchKeyError(f"{key!r} is not in any registry (python -m pdeobs.bench list --entries <kind>)")
    if len(hits) > 1 and ns is None:
        raise BenchKeyError(f"{key!r} is held by several registries: {hits}; qualify it")
    kind, full = hits[0]
    return kind, REGISTRIES[kind].get(full)


def describe(key: str) -> Card | Entry:
    """A component card (``component:o08`` or ``O08``) or a registry entry (``v2:C256``, ``method:cno_classic`` ...)."""
    text = key.strip()
    if text.upper() in COMPONENTS:
        return COMPONENTS[text.upper()]
    ns, label = split_key(text)
    if ns == "component" and label.upper() in COMPONENTS:
        return COMPONENTS[label.upper()]
    return find_entry(text)[1]


def require(key: str) -> Card:
    """The component card of ``key`` if it is executable in this package; otherwise :class:`Unavailable` with the reason."""
    obj = describe(key)
    card = COMPONENTS[obj.component] if isinstance(obj, Entry) else obj
    status = obj.status if isinstance(obj, Entry) else card.status
    if status in ("bench", "existing"):
        return card
    reason = {"phase2": "not implemented yet (" + P2 + ")", "results_only": "results-only: no executable path",
              "withheld": "withheld", "status": "status card: no executable path", "excluded": "excluded from the public API"}[status]
    raise Unavailable(f"{key}: {reason}. {card.id} {card.name}: {card.status_note}. Licence: {card.licence}. "
                      f"Redistribution: {card.redistribution}.")


def counts() -> dict[str, Any]:
    by_group: dict[str, int] = {}
    by_status: dict[str, int] = {}
    for c in COMPONENTS.values():
        by_group[c.group] = by_group.get(c.group, 0) + 1
        by_status[c.status] = by_status.get(c.status, 0) + 1
    return {"components": len(COMPONENTS), "by_group": by_group, "by_status": by_status,
            "entries": {k: len(v) for k, v in REGISTRIES.items()}, "studies": len(STUDY_COMPONENTS)}


def catalog_markdown() -> str:
    """docs/bench_catalog.md content (generated, never hand-edited)."""
    lines = ["# PDE-OBS component catalogue (generated by `python -m pdeobs.bench catalog-md`)", "",
             f"Catalogue version `{CATALOG_VERSION}`; {len(COMPONENTS)} components; {len(STUDY_COMPONENTS)} census studies.", "",
             "| ID | Component | Tier | Availability | Status | Implementation | Licence | Permissions | Receipts (status) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for c in cards():
        rec = ", ".join(c.receipts) or "-"
        lines.append(f"| {c.id} | {c.name} | {c.tier} | {c.availability} | {c.status}: {c.status_note} | {c.implementation or '-'} | "
                     f"{c.licence} | {', '.join(c.permissions) or '-'} | {rec} ({c.receipt_status}) |")
    lines += ["", "## Registries", ""]
    for kind in REGISTRY_KINDS:
        lines.append(f"### {kind}")
        lines.append("")
        lines += [f"- `{e.key}` -> {e.component} ({e.status}{'; ' + e.note if e.note else ''})" for e in list_entries(kind)]
        lines.append("")
    lines += ["## Study status cards", ""] + [f"- `{k}`: {v}" for k, v in STUDY_STATUS.items()]
    return "\n".join(lines) + "\n"


__all__ = ["AVAILABILITY", "CATALOG_VERSION", "COHORTS", "COMPONENTS", "Card", "Entry", "GROUPS", "METHOD_STATUSES", "PERMISSIONS",
           "REGISTRIES", "REGISTRY_KINDS", "STATUSES", "STUDY_COMPONENTS", "STUDY_STATUS", "TIERS", "Unavailable", "cards",
           "catalog_markdown", "counts", "describe", "find_entry", "list_cards", "list_entries", "require"]
