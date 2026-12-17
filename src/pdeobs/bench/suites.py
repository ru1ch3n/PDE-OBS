"""Evaluation suites as named view collections (component O15). Constants are copied verbatim from the sources:

  rev8k/evalsuite.py   N2_LEVELS, N2_VIEWS, N3_VIEWS, N5_K; views_of (n2noise, n3geom, n4shift, n7confirm, rpbood, n5nested)
  rev8k/evalblock.py   V2_EVAL_VIEWS, feasible_views (v2eval7), v2_noise (v2noise14), v2_full1, old9, h5
  rex/stageD.py        RPB_K, RPB_EVAL7, build_frozen_geometry / jitter_candidates / analyse_geometry (x5nested, x5geom, x5noise)
  pf5 contract.yaml    paper_primary, paper_supplementary, ks_primary, ks_supplementary
  reb/rino.py          TEST_VIEWS, JITTER_VIEWS, NOISE_LEVELS (rino30)
  pdeobs.measurements.realpdebench.VIEWS (real4)

A view is (stored block label, observation key, layout replicate, noise). The labels are the ones the stored campaign
blocks and per-record exports use, so a suite can be compared record by record with the stored results.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .catalog import Unavailable
from .observe import NoiseSpec

N2_LEVELS = (0.001, 0.01, 0.05)
N2_VIEWS = ("U256", "C256", "L256", "U1024")
N3_VIEWS = (("G256", "G256"), ("GT1x_K256", "GT1x_K256"), ("GT1y_K256", "GT1y_K256"), ("GT2x_K256", "GT2x_K256"),
            ("GT2y_K256", "GT2y_K256")) + tuple((f"GJ{r}_K256_r{q}", f"GJ{r}_K256_r{q}") for r in (1, 2, 3) for q in (0, 1, 2)) \
    + (("U256", "U256"),)
N5_K = (64, 128, 256, 512, 1024, 4096)
V2_EVAL_VIEWS = ("U256", "C256", "L256", "U1024", "C1024", "L1024", "G256")
P7_TEST_LEVELS = (0.01, 0.05)
REPS = (0, 1, 2)
RPB_K = (64, 128, 256, 512, 1024, 2048)
RPB_EVAL7 = ("U256", "C256", "U1024", "C1024", "G256")
OLD9 = ("R50", "R65", "R80", "BL", "LI", "H", "V", "BD", "CL")
PF5_PRIMARY = ("R50", "H", "CL")
PF5_SUPPLEMENTARY = ("R65", "R80", "BL", "LI", "V", "BD")
KS_PRIMARY = ("KU64", "KL64", "KC64")
KS_SUPPLEMENTARY = ("KU32", "KU96")
RINO_TEST_VIEWS = ("U256", "C256", "L256", "G256", "U1024", "C1024", "L1024")
RINO_JITTER_VIEWS = tuple("GJ%d_K256_r%d" % (r, q) for r in (1, 2, 3) for q in (0, 1, 2))
RINO_NOISE_LEVELS = (0.01, 0.05)
REAL_VIEWS = ("U256", "C256", "U1024", "G256")


@dataclass(frozen=True)
class SuiteView:
    label: str
    observation: str
    rep: int = 0
    noise: NoiseSpec | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "observation": self.observation, "rep": int(self.rep),
                "noise": None if self.noise is None else self.noise.to_dict()}


@dataclass(frozen=True)
class ObservationSuite:
    key: str
    views: tuple[SuiteView, ...]
    population: str
    contract: str
    source: str
    note: str = ""

    def labels(self) -> list[str]:
        return [v.label for v in self.views]

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "population": self.population, "contract": self.contract, "source": self.source, "note": self.note,
                "views": [v.to_dict() for v in self.views]}


V2C = "pdeobs.rev8k.v2.masks/1"


def feasible_views(views: Sequence[str], pde: str, grid: int = 128) -> tuple[list[str], list[str]]:
    """rev8k.evalblock.feasible_views: (views that exist on this grid, views that do not)."""
    from ..revision import v2masks as VM
    ok, skip = [], []
    for v in views:
        try:
            VM.protocol_mask(v, pde, "feasibility-check", rep=0, n=int(grid))
            ok.append(v)
        except ValueError:
            skip.append(v)
    return ok, skip


def jitter_candidates(pde: str, n: int, r: int) -> list:
    """rex.stageD.jitter_candidates: candidate cells of every grid point for within-bin jitter r (the n3_mask rule)."""
    from ..revision import v2masks as VM
    el = VM.eligible(pde, n)
    ind, bins = VM.grid_bins(256, pde, n)
    out = []
    for i, ci in enumerate(ind):
        for j, cj in enumerate(ind):
            (rlo, rhi), (clo, chi) = bins[i], bins[j]
            out.append(tuple((int(x), int(y)) for x in range(max(rlo, int(ci) - r), min(rhi, int(ci) + r) + 1)
                             for y in range(max(clo, int(cj) - r), min(chi, int(cj) + r) + 1) if bool(el[x, y])))
    return out


def x5_views(pde: str = "poisson", n: int = 64, gj3_policy: str = "drop_if_bin_capped") -> dict[str, list[dict]]:
    """The x5 suite views of rex.stageD.build_frozen_geometry (the RPB 64^2 rules): count list from RPB_K feasible on the
    grid, coherent shifts that stay on eligible cells, jitter severities without bin-capped duplicates, N2 noise views
    that exist on the grid. Compare with the stored frozen_rpb_geometry.json (receipt R01)."""
    from ..revision import v2masks as VM

    def ok(proto):
        try:
            VM.protocol_mask(proto, pde, "feasibility-check", rep=0, n=n)
            return True
        except ValueError:
            return False

    shifts = {}
    for d in (1, 2, 3):
        for axis in ("x", "y"):
            proto = "GT%d%s_K256" % (d, axis)
            try:
                VM.n3_mask(proto, pde, "", 0, n=n)
                shifts[proto] = True
            except ValueError:
                shifts[proto] = False
    cand = {r: jitter_candidates(pde, n, r) for r in (1, 2, 3)}
    k_list = [k for k in RPB_K if ok("U%d" % k)]
    noise_views = [v for v in N2_VIEWS if ok(v)]
    views = {"x5nested": [{"label": "U%d__q%d" % (k, q), "proto": "U%d" % k, "layout_rep": q, "nested": True} for k in k_list for q in REPS]}
    geom = [{"label": "G256", "proto": "G256", "layout_rep": 0, "grid_layout": True}]
    for proto in ("GT1x_K256", "GT1y_K256", "GT2x_K256", "GT2y_K256"):
        if shifts[proto]:
            geom.append({"label": proto, "proto": proto, "layout_rep": 0, "grid_layout": True})
    for r in (1, 2, 3):
        capped = bool(r > 1 and cand[r] == cand[r - 1])
        if (not capped) or gj3_policy == "keep":
            geom += [{"label": "GJ%d_K256_r%d" % (r, q), "proto": "GJ%d_K256_r%d" % (r, q), "layout_rep": 0, "grid_layout": True} for q in REPS]
    geom.append({"label": "U256", "proto": "U256", "layout_rep": 0})
    views["x5geom"] = geom
    views["x5noise"] = [{"label": "%s__noise%s__q%d" % (v, lev, q), "proto": v, "layout_rep": 0, "noise_level": lev, "noise_rep": q}
                        for v in noise_views for lev in N2_LEVELS for q in REPS]
    return views


def _v(label, proto, rep=0, noise=None, ns="v2"):
    return SuiteView(label, f"{ns}:{proto}", int(rep), noise)


def suite(key: str, *, pde: str = "poisson", grid: int = 128, views: Sequence[tuple[str, int]] | None = None,
          s_train: float | None = None) -> ObservationSuite:
    """A declared suite. ``views`` (n7confirm, rpbood) is the (protocol, rep) list of the evaluation task file; ``s_train``
    (noise suites) the frozen training scale of the slice, recorded on every noisy view."""
    k = key.split(":", 1)[1] if key.startswith("suite:") else key
    k = k.strip().lower()
    src = "rev8k/evalsuite.py::views_of"
    if k == "v2eval7":
        ok, skip = feasible_views(V2_EVAL_VIEWS, pde, grid)
        return ObservationSuite("v2eval7", tuple(_v(f"{v}__rep0", v) for v in ok), "test", V2C, "rev8k/evalblock.py::v2_eval7",
                                note=f"views absent on {grid}^2: {skip}" if skip else "")
    if k == "v2noise14":
        vs = tuple(_v(f"{v}__rep0__noise{lev}", v, 0, NoiseSpec(lev, 0, "p7", s_train)) for v in V2_EVAL_VIEWS for lev in P7_TEST_LEVELS)
        return ObservationSuite("v2noise14", vs, "test", V2C, "rev8k/evalblock.py::v2_noise")
    if k == "n2noise":
        vs = tuple(_v(f"{v}__noise{lev}__q{rep}", v, 0, NoiseSpec(lev, rep, "n2", s_train)) for v in N2_VIEWS for lev in N2_LEVELS for rep in REPS)
        return ObservationSuite("n2noise", vs, "test", V2C, src)
    if k == "n3geom":
        return ObservationSuite("n3geom", tuple(_v(label, proto) for label, proto in N3_VIEWS), "test", V2C, src,
                                note="grid layouts are shared by every parent; U256 belongs to the parent")
    if k == "n4shift":
        return ObservationSuite("n4shift", tuple(_v(f"{v}__rep0", v) for v in N2_VIEWS), "test", V2C, src,
                                note="test split of another construction (test_dataset_id); source-trained weights and normaliser")
    if k == "n5nested":
        return ObservationSuite("n5nested", tuple(_v(f"U{kk}__q{rep}", f"U{kk}", rep) for kk in N5_K for rep in REPS), "test", V2C, src,
                                note="U<K> of realization q is a prefix of one per-parent ordering")
    if k in ("n7confirm", "rpbood"):
        if views is None:
            raise ValueError(f"{k}: give the (protocol, rep) views of the evaluation task file")
        pop = "confirm" if k == "n7confirm" else "ood"
        return ObservationSuite(k, tuple(_v(f"{p}__q{int(r)}", p, int(r)) for p, r in views), pop, V2C, src)
    if k == "v2full1":
        return ObservationSuite("v2full1", (_v("U16384__rep0", "U16384"),), "test", V2C, "rev8k/evalblock.py::v2_full1",
                                note="every cell of the initial state observed (NS 128^2)")
    if k == "old9":
        return ObservationSuite("old9", tuple(SuiteView(f"{v}__rep0", f"paper:{v}") for v in OLD9), "test", "pdeobs-observation-paper",
                                "rev8k/evalblock.py (old9)")
    if k == "h5":
        return ObservationSuite("h5", tuple(SuiteView(f"R50__rep{r}", "paper:R50", r) for r in REPS), "test", "pdeobs-observation-paper",
                                "rev8k/evalblock.py (h5)", note="rep 0 = mask bank; rep 1-2: random_3pct(ratio 0.5), seed64('eval_mask_replica', pde, record, 'R50', rep); FULL-protocol runs use the all-one mask")
    if k in ("x5nested", "x5geom", "x5noise"):
        spec = x5_views(pde, grid if grid != 128 else 64)[k]
        out = []
        for s in spec:
            nz = NoiseSpec(float(s["noise_level"]), int(s["noise_rep"]), "n2", s_train) if s.get("noise_level") else None
            out.append(_v(s["label"], s["proto"], int(s.get("layout_rep", 0)), nz))
        return ObservationSuite(k, tuple(out), "test", V2C, "rex/stageD.py::build_frozen_geometry",
                                note="compare with the stored frozen_rpb_geometry.json before use")
    if k == "x5eval7":
        ok, _ = feasible_views(V2_EVAL_VIEWS, pde, grid)
        return ObservationSuite("x5eval7", tuple(_v(f"{v}__rep0", v) for v in ok), "test", V2C, "rex/x5suite.py (fallback)")
    if k in ("pf5_primary", "pf5_supplementary"):
        vs = PF5_PRIMARY if k == "pf5_primary" else PF5_SUPPLEMENTARY
        return ObservationSuite(k, tuple(SuiteView(v, f"paper:{v}") for v in vs), "test", "pdeobs-observation-paper", "pf5 contract.yaml")
    if k == "real4":
        return ObservationSuite("real4", tuple(SuiteView(v, f"piv:{v}") for v in REAL_VIEWS), "test_in+test_out",
                                "REV-REAL layout rule", "pdeobs.measurements.realpdebench.VIEWS")
    if k == "rino30":
        vs = [_v(v, v) for v in RINO_TEST_VIEWS] + [_v(v, v) for v in RINO_JITTER_VIEWS]
        vs += [_v(f"{v}__noise{lev}", v, 0, NoiseSpec(lev, 0, "p7", s_train)) for v in RINO_TEST_VIEWS for lev in RINO_NOISE_LEVELS]
        return ObservationSuite("rino30", tuple(vs), "test", V2C, "reb/rino.py (TEST_VIEWS, JITTER_VIEWS, NOISE_LEVELS)",
                                note="per-record files store the view and the noise level in separate columns")
    if k in ("ks_primary", "ks_supplementary"):
        from .forecast import ks1d                     # phase 2, part B: the 1-D KS views (grid kind grid:periodic_1d)
        return ks1d.suite(k)
    if k == "real_xw256":
        raise Unavailable("suite real_xw256: its XW256 view needs the near-wake exclusion region E; the five views and their cells "
                          "are pdeobs.measurements.regions.VIEWS5 / view_cells (component O12)")
    if k in ("sub_grid", "sub_v2"):
        raise Unavailable(f"suite {k}: the SUB arms are thinning declarations (an ObservationSuite cannot hold a ThinSpec): "
                          f"pdeobs.bench.analyses.sub.suite('{k}') (component A04)")
    if k in ("e5compose", "v2eval7_prefix_pass250"):
        from .suites_p3 import suite as _suite_p3      # phase 3, part B: executable plans in bench.suites_p3
        return _suite_p3(k, pde=pde, grid=grid)
    raise KeyError(f"unknown suite {key!r}")


SUITES = ("v2eval7", "v2noise14", "n2noise", "n3geom", "n4shift", "n5nested", "n7confirm", "rpbood", "v2full1", "old9", "h5", "x5nested",
          "x5geom", "x5noise", "x5eval7", "pf5_primary", "pf5_supplementary", "real4", "rino30", "ks_primary", "ks_supplementary",
          "e5compose", "v2eval7_prefix_pass250")

__all__ = ["KS_PRIMARY", "KS_SUPPLEMENTARY", "N2_LEVELS", "N2_VIEWS", "N3_VIEWS", "N5_K", "ObservationSuite", "OLD9", "PF5_PRIMARY",
           "PF5_SUPPLEMENTARY", "REAL_VIEWS", "RINO_JITTER_VIEWS", "RINO_NOISE_LEVELS", "RINO_TEST_VIEWS", "RPB_EVAL7", "RPB_K", "SUITES",
           "SuiteView", "V2_EVAL_VIEWS", "feasible_views", "jitter_candidates", "suite", "x5_views"]
