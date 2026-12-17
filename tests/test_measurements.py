"""Tests of the measurement interface (pdeobs.measurements) on synthetic data; no third-party data are needed."""
from __future__ import annotations

import inspect
import json

import numpy as np
import pytest

from pdeobs import measurements as M
from pdeobs.measurements import realpdebench as R
from pdeobs.measurements.contract import MeasurementContractError
from pdeobs.measurements.predictors import IncompatibleInputs

H, W = 8, 12
GRID = M.GridSpec(shape=(H, W), spacing=(1.0, 2.0), origin=(0.0, 0.0), units="mm")
CH = ["u", "v"]


def fields(n, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")
    modes = np.stack([np.sin(np.pi * (i + 1) * x) * np.cos(np.pi * j * y) for i in range(2) for j in range(3)])
    a = rng.normal(size=(n, len(modes), 2))
    return np.einsum("nmc,mhw->nhwc", a, modes).astype(np.float32)


def records(n, runs=2, split="test"):
    return M.RecordTable(record_id=[f"r{k % runs}/{k}" for k in range(n)], run_id=[f"r{k % runs}" for k in range(n)],
                         frame_id=list(range(n)), split=[split] * n)


def cells_mask(n, k=10, seed=1, domain=None):
    rng = np.random.default_rng(seed)
    dom = np.ones((H, W), bool) if domain is None else domain
    idx = np.flatnonzero(dom.ravel())
    return M.availability([np.sort(rng.choice(idx, k, replace=False)) for _ in range(n)], (H, W))


def make_inputs(f, avail, **kw):
    return M.MeasurementInputs(values=np.where(avail[..., None], f, np.nan), available=avail, channels=CH, grid=GRID, records=records(len(f)), **kw)


def make_reference(f, support=None, **kw):
    sup = np.ones((H, W), bool) if support is None else support
    return M.EvaluationReference(values=f, channels=CH, grid=GRID, records=records(len(f)), scoring_support=sup, **kw)


class Identity:
    """A 'model' that returns its (normalised) observation input: lets the input encoding be checked exactly."""

    def __init__(self):
        import torch
        self.p = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        return [self.p]

    def to(self, dev):
        return self

    def eval(self):
        return self

    def __call__(self, x, mask=None, geometry=None):
        return x


def torch_predictor(encoding="zero_fill", **kw):
    norm = M.ChannelNormaliser((0.5, -1.0), (2.0, 4.0), source="synthetic training statistics")
    return M.TorchFieldPredictor(Identity(), channels=CH, grid_shape=(H, W), normaliser=norm, encoding=encoding, **kw)


# ---------------------------------------------------------------- contract


def test_counts_locations_versus_scalar_readings_and_roundtrip(tmp_path):
    f = fields(4)
    inp = make_inputs(f, cells_mask(4, k=10), observation={"locations_per_record": 10})
    assert inp.locations_per_record.tolist() == [10] * 4
    assert inp.readings_per_record.tolist() == [20] * 4  # two channels at every location
    p = inp.save(tmp_path / "inputs.npz")
    back = M.load_inputs(p)
    assert back.sha256() == inp.sha256()
    assert back.summary()["scalar_readings_per_record"] == {"min": 20, "max": 20}
    assert np.isnan(back.values[~back.available]).all()  # unavailable entries are not inputs


def test_declared_count_must_match_the_mask():
    f = fields(2)
    with pytest.raises(MeasurementContractError, match="locations per record"):
        make_inputs(f, cells_mask(2, k=9), observation={"locations_per_record": 10})


def test_channel_and_shape_mismatch():
    f = fields(2)
    with pytest.raises(MeasurementContractError, match="channel"):
        M.MeasurementInputs(values=f, available=cells_mask(2), channels=["u", "v", "p"], grid=GRID, records=records(2))
    with pytest.raises(MeasurementContractError, match="grid"):
        M.MeasurementInputs(values=f, available=cells_mask(2), channels=CH, grid=M.GridSpec(shape=(H + 1, W)), records=records(2))
    with pytest.raises(MeasurementContractError, match="available"):
        M.MeasurementInputs(values=f, available=np.ones((2, H, W - 1), bool), channels=CH, grid=GRID, records=records(2))


def test_predictor_channel_order_and_grid_are_checked():
    f = fields(2)
    inp = M.MeasurementInputs(values=f[..., ::-1], available=cells_mask(2), channels=["v", "u"], grid=GRID, records=records(2))
    with pytest.raises(IncompatibleInputs, match="channels"):
        M.predict(torch_predictor(), inp)
    other = M.TorchFieldPredictor(Identity(), channels=CH, grid_shape=(H, W + 2), normaliser=M.ChannelNormaliser((0, 0), (1, 1), "x"), encoding="zero_fill")
    with pytest.raises(IncompatibleInputs, match="grid"):
        M.predict(other, make_inputs(f, cells_mask(2)))


def test_nonfinite_values_at_used_locations_are_refused_but_unused_ones_are_ignored():
    f = fields(2)
    avail = cells_mask(2)
    bad = f.copy()
    k = np.argwhere(avail)[0]
    bad[k[0], k[1], k[2], 0] = np.nan
    with pytest.raises(MeasurementContractError, match="non-finite"):
        M.MeasurementInputs(values=bad, available=avail, channels=CH, grid=GRID, records=records(2))
    ok = f.copy()
    ok[~avail] = np.inf
    M.MeasurementInputs(values=ok, available=avail, channels=CH, grid=GRID, records=records(2))


def test_unsupported_geometry_and_coordinate_adapter():
    with pytest.raises(MeasurementContractError, match="not supported"):
        M.GridSpec(shape=(H, W), kind="unstructured_mesh")
    ys, xs = GRID.cell_centres()
    pts = np.array([[ys[2], xs[3]], [ys[5], xs[0]]])
    assert M.cells_from_coordinates(pts, GRID).tolist() == [2 * W + 3, 5 * W + 0]
    with pytest.raises(MeasurementContractError, match="not on a cell centre"):
        M.cells_from_coordinates(pts + np.array([0.0, 0.8]), GRID)
    with pytest.raises(MeasurementContractError, match="outside"):
        M.cells_from_coordinates(np.array([[100.0, 0.0]]), GRID)
    with pytest.raises(MeasurementContractError, match="same grid cell"):
        M.cells_from_coordinates(np.array([[ys[1], xs[1]], [ys[1], xs[1]]]), GRID)
    with pytest.raises(MeasurementContractError, match="spacing and origin"):
        M.cells_from_coordinates(pts, M.GridSpec(shape=(H, W)))


def test_runs_must_not_cross_splits_and_grouping():
    with pytest.raises(MeasurementContractError, match="more than one split"):
        M.RecordTable(record_id=["a", "b"], run_id=["r", "r"], split=["train", "test"])
    rt = records(6, runs=3)
    assert {k: len(v) for k, v in rt.groups().items()} == {"r0": 2, "r1": 2, "r2": 2}
    with pytest.raises(MeasurementContractError, match="unique"):
        M.RecordTable(record_id=["a", "a"])


def test_validity_unknown_is_never_invented():
    with pytest.raises(MeasurementContractError):
        M.Validity("unknown", mask=np.ones((1, H, W), bool))
    with pytest.raises(MeasurementContractError):
        M.Validity("provided")
    f = fields(2)
    inp = make_inputs(f, cells_mask(2))
    assert inp.validity.status == "unknown" and inp.validity.mask is None


# ---------------------------------------------------------------- prediction and isolation


def test_target_free_prediction_has_no_reference_argument_and_no_score():
    assert "reference" not in inspect.signature(M.predict).parameters
    f = fields(3)
    res = M.run(torch_predictor(), make_inputs(f, cells_mask(3)))
    assert res["score"] is None and res["prediction"].provenance["reference_used"] is False


def test_reference_isolation():
    f = fields(3)
    inp = make_inputs(f, cells_mask(3))
    pred_a = M.predict(torch_predictor("nearest_fill"), inp)
    pred_b = M.predict(torch_predictor("nearest_fill"), inp)
    assert np.array_equal(pred_a.values, pred_b.values)
    s1 = M.score(pred_a, make_reference(f))
    s2 = M.score(pred_b, make_reference(f * 2.0 + 1.0))
    assert s1["aggregate"]["hidden"]["record_mean"] != s2["aggregate"]["hidden"]["record_mean"]


def test_input_encodings_and_frozen_normaliser():
    f = fields(2)
    avail = cells_mask(2)
    inp = make_inputs(f, avail)
    zero = M.predict(torch_predictor("zero_fill"), inp).values
    mean = np.array([0.5, -1.0], np.float32)
    assert np.allclose(zero[avail], f[avail], atol=1e-6)            # observed values come back unchanged
    assert np.allclose(zero[~avail], np.broadcast_to(mean, zero[~avail].shape))  # zero in normalised units = the frozen mean
    near = M.predict(torch_predictor("nearest_fill"), inp).values
    from pdeobs.revision.fill import nearest_index
    j = nearest_index(avail[0], False).reshape(H, W)
    assert np.allclose(near[0], f[0].reshape(-1, 2)[j.ravel()].reshape(H, W, 2), atol=1e-6)
    assert not hasattr(M.ChannelNormaliser, "from_inputs")


def test_prediction_does_not_depend_on_the_batch():
    f = fields(5)
    inp = make_inputs(f, cells_mask(5))
    whole = M.predict(torch_predictor("nearest_fill", batch_size=5), inp).values
    one = M.predict(torch_predictor("nearest_fill", batch_size=5), inp.subset([3])).values
    assert np.array_equal(whole[3], one[0])


def test_covariance_predictor_domain_and_definition():
    train = fields(80, seed=3)
    domain = np.ones((H, W), bool)
    domain[2:4, 2:5] = False
    cov = M.fit_covariance(train, channels=CH, domain=domain, reg=1e-8, rank=12)
    test = fields(3, seed=9)
    inp = make_inputs(test, cells_mask(3, k=24, domain=domain), domain=domain)
    pred = M.predict(cov, inp)
    assert np.array_equal(pred.defined, domain) and np.isnan(pred.values[:, ~domain]).all()
    rep = M.score(pred, make_reference(test, support=domain))
    assert rep["regions_scored"] == ["hidden", "support"]                   # 'all' is not scored where the prediction is undefined
    assert rep["aggregate"]["hidden"]["record_mean"] < 1e-3                  # the toy fields lie in the training span
    outside = cells_mask(1, k=5)
    outside[0, 2, 2] = True
    with pytest.raises(MeasurementContractError):
        make_inputs(fields(1), outside, domain=domain)


# ---------------------------------------------------------------- scoring


def test_hidden_region_is_support_minus_available_not_the_availability_mask():
    f = fields(2)
    avail = cells_mask(2, k=20)
    support = np.ones((H, W), bool)
    support[0, :] = False
    pred = M.MeasurementPrediction(values=np.where(avail[..., None], f, 0.0), defined=np.ones((H, W), bool), available=avail, channels=CH,
                                   grid=GRID, records=records(2))
    rep = M.score(pred, make_reference(f, support=support), group_by=None)
    for k in range(2):
        hid = support & ~avail[k]
        expect = np.sqrt((f[k][hid] ** 2).sum()) / np.sqrt((f[k][hid] ** 2).sum())
        assert rep["per_record"]["hidden"][k] == pytest.approx(expect)  # zero prediction on hidden cells -> relative error 1
        assert rep["per_record"]["support"][k] < 1.0                     # observed cells are exact


def test_run_aggregation_mean_of_run_means_and_failures_are_counted():
    f = fields(6)
    avail = cells_mask(6)
    vals = np.where(avail[..., None], f, 0.0).astype(np.float64)
    vals[5, ~avail[5]] = np.nan
    pred = M.MeasurementPrediction(values=vals, defined=np.ones((H, W), bool), available=avail, channels=CH, grid=GRID,
                                   records=M.RecordTable(record_id=[f"k{i}" for i in range(6)], run_id=["a", "a", "a", "a", "b", "b"]))
    ref = M.EvaluationReference(values=f, channels=CH, grid=GRID, records=M.RecordTable(record_id=[f"k{i}" for i in range(6)]),
                                scoring_support=np.ones((H, W), bool))
    rep = M.score(pred, ref, bootstrap=200)
    agg = rep["aggregate"]["hidden"]
    assert agg["failed_records"] == 1 and len(rep["failures"]) >= 1
    per = rep["per_record"]["hidden"]
    assert agg["mean_of_group_means"] == pytest.approx(np.mean([np.mean(per[:4]), per[4]]))
    assert agg["run_bootstrap"]["n_groups"] == 2


def test_validity_restricts_scoring_when_provided():
    f = fields(1)
    avail = cells_mask(1)
    valid = np.ones((1, H, W), bool)
    valid[0, :, :3] = False
    pred = M.MeasurementPrediction(values=np.zeros_like(f), defined=np.ones((H, W), bool), available=avail, channels=CH, grid=GRID, records=records(1))
    rep = M.score(pred, make_reference(f, validity=M.Validity("provided", valid)), group_by=None)
    assert rep["reference"]["validity_used"].startswith("restricted")
    rep2 = M.score(pred, make_reference(f), group_by=None)
    assert rep2["reference"]["validity_used"].startswith("not restricted: source validity unknown")


def test_score_aligns_by_identity_and_refuses_population_changes():
    f = fields(4)
    inp = make_inputs(f, cells_mask(4))
    pred = M.predict(torch_predictor(), inp)
    rev = M.EvaluationReference(values=f[::-1].copy(), channels=CH, grid=GRID, records=records(4).subset([3, 2, 1, 0]), scoring_support=np.ones((H, W), bool))
    a, b = M.score(pred, make_reference(f)), M.score(pred, rev)
    assert a["per_record"]["hidden"] == b["per_record"]["hidden"]
    short = make_reference(f).subset([0, 1, 2])
    assert M.score(pred, short)["status"] == "invalid"


def test_files_keep_inputs_and_references_apart(tmp_path):
    f = fields(2)
    ref = make_reference(f)
    p = ref.save(tmp_path / "reference.npz")
    with pytest.raises(MeasurementContractError, match="separate files"):
        M.load_inputs(p)
    inp = make_inputs(f, cells_mask(2))
    q = inp.save(tmp_path / "inputs.npz")
    with np.load(q) as d:
        arrays = {k: d[k] for k in d.files}
    arrays["reference_values"] = f
    np.savez(tmp_path / "tampered.npz", **arrays)
    with pytest.raises(MeasurementContractError, match="undeclared"):
        M.load_inputs(tmp_path / "tampered.npz")


def test_cli_matches_the_api(tmp_path):
    from pdeobs.measurements.cli import main
    train = fields(60, seed=4)
    cov = M.fit_covariance(train, channels=CH, domain=np.ones((H, W), bool), reg=1e-6, rank=10)
    test = fields(3, seed=5)
    inp = make_inputs(test, cells_mask(3, k=20))
    ref = make_reference(test)
    inp.save(tmp_path / "i.npz")
    ref.save(tmp_path / "r.npz")
    cov.save(str(tmp_path / "c.npz"))
    assert main(["predict", "--inputs", str(tmp_path / "i.npz"), "--covariance", str(tmp_path / "c.npz"), "--out", str(tmp_path / "p.npz")]) == 0
    assert main(["score", "--prediction", str(tmp_path / "p.npz"), "--reference", str(tmp_path / "r.npz"), "--out", str(tmp_path / "s.json")]) == 0
    cli = json.loads((tmp_path / "s.json").read_text())
    api = M.score(M.predict(cov, inp), ref)
    assert cli["per_record"]["hidden"] == api["per_record"]["hidden"]


def test_checkpoint_loading_needs_a_registered_architecture_and_a_stored_normaliser(tmp_path):
    import torch
    with pytest.raises(IncompatibleInputs, match="unknown architecture"):
        M.load_torch_predictor("no_such_model", str(tmp_path / "x.pt"), grid_shape=(H, W))
    model = R._build_fno()
    torch.save({"model": model.state_dict()}, tmp_path / "ck.pt")
    with pytest.raises(MeasurementContractError, match="normaliser"):
        M.load_torch_predictor("realpdebench_piv_fno", str(tmp_path / "ck.pt"), geometry=np.ones((64, 128), np.float32), grid_shape=(64, 128))


def test_fft_option_is_explicit_and_both_kernels_run():
    with pytest.raises(ValueError, match="fft"):
        torch_predictor(fft="bogus")
    import torch
    torch.manual_seed(0)
    model = R._build_fno()
    support = np.ones((R.H, R.W), bool)
    norm = M.ChannelNormaliser((0.2, 0.0), (0.06, 0.07), source="synthetic")
    rng = np.random.default_rng(0)
    f = rng.normal(size=(2, R.H, R.W, 2)).astype(np.float32)
    avail = M.availability([np.sort(rng.choice(R.H * R.W, 256, replace=False)) for _ in range(2)], (R.H, R.W))
    inp = M.MeasurementInputs(values=np.where(avail[..., None], f, np.nan), available=avail, channels=R.CHANNELS, grid=R.GRID,
                              records=M.RecordTable(record_id=["a", "b"]))
    outs = {}
    for fft in ("native", "cufft_compat"):
        p = M.TorchFieldPredictor(model, channels=R.CHANNELS, grid_shape=(R.H, R.W), normaliser=norm, encoding="zero_fill",
                                  geometry=support.astype(np.float32), geometry_semantics="test", fft=fft)
        outs[fft] = M.predict(p, inp).values
        assert np.isfinite(outs[fft]).all() and M.predict(p, inp).predictor["fft"] == fft
    from pdeobs.revision import fftcompat
    assert torch.fft.irfft2 is fftcompat._NATIVE_IRFFT2  # the compatibility patch is undone after the call


# ---------------------------------------------------------------- RealPDEBench adapter (no data needed)


REMAIN = ["10031", "10125", "10218", "10312", "10406", "10500", "10593", "10687", "10781", "10875", "10968", "11437", "11531", "11812",
          "2062", "2250", "2343", "2437", "2718", "2812", "2906", "3000", "3187", "3281", "3375", "3468", "3843", "3937", "4031", "4218",
          "4312", "4406", "4500", "4593", "4687", "4781", "4875", "5250", "5343", "5531", "5625", "5718", "6000", "6093", "6187", "6562",
          "6656", "6843", "7125", "7218", "7406", "7500", "7781", "7875", "8062", "8156", "8250", "8343", "8531", "8625", "8718", "8812",
          "8906", "9000", "9093", "9187", "9281", "9375", "9468", "9562", "9843", "9937"]


def test_realpdebench_split_rule_reproduces_the_recorded_split():
    sp = R.split_remain(REMAIN)
    assert sp["validation"] == ["2437", "3375", "4406", "5343", "6562", "7781", "8625", "9281", "10125", "10781"]
    assert len(sp["train"]) == 62 and not set(sp["train"]) & set(sp["validation"])
    assert not (set(REMAIN) & set(R.TEST_IN + R.TEST_OUT))
    assert len(R.FRAMES) == 100 and R.FRAMES[0] == 20 and R.FRAMES[-1] == 3980


def test_realpdebench_layouts_inside_support_and_deterministic():
    support = np.ones((R.H, R.W), bool)
    support[:2] = support[-2:] = False
    support[:, :2] = support[:, -2:] = False
    for view in R.VIEWS:
        a = R.layout_cells(view, "3093/20", support)
        b = R.layout_cells(view, "3093/20", support)
        c = R.layout_cells(view, "3093/60", support)
        kind, k = R.parse_view(view)
        assert np.array_equal(a, b) and len(a) == k and support.ravel()[a].all()
        assert kind == "G" or not np.array_equal(a, c)
    with pytest.raises(MeasurementContractError):
        R.parse_view("X256")


# Golden values from the REV-REAL study's own layout function (reb.real_study.layout_cells, campaign bundle reb_d2f5b82a8252)
# on a synthetic support (all cells except the two outermost rows and columns): n, first 8, last 4, sum of the flat indices.
GOLDEN = {
    ("3093/20", "U256", 0): (256, [272, 306, 317, 326, 410, 414, 415, 520], [7771, 7816, 7857, 7928], 1134912),
    ("3093/20", "C256", 0): (256, [1925, 1933, 2073, 2204, 2436, 2445, 2464, 2468], [6282, 6290, 6404, 6685], 1199936),
    ("3093/20", "U1024", 0): (1024, [258, 272, 275, 276, 286, 290, 292, 294], [7912, 7916, 7922, 7928], 4267625),
    ("3093/20", "G256", 0): (256, [260, 268, 276, 284, 292, 300, 308, 316], [7908, 7916, 7924, 7932], 1062912),
    ("3093/20", "C256", 7): (256, [330, 335, 339, 351, 352, 353, 465, 466], [3825, 4061, 4180, 4440], 520022),
    ("1781/3980", "U256", 0): (256, [274, 321, 338, 356, 377, 389, 459, 467], [7813, 7829, 7837, 7852], 1019635),
    ("1781/3980", "C256", 0): (256, [697, 1459, 1460, 1592, 1711, 1724, 1846, 1850], [7449, 7455, 7459, 7580], 1095317),
    ("1781/3980", "U1024", 0): (1024, [274, 287, 289, 303, 321, 322, 329, 332], [7852, 7868, 7892, 7895], 4159967),
    ("1781/3980", "C256", 7): (256, [487, 501, 620, 622, 624, 626, 627, 629], [6883, 6893, 7000, 7030], 1119196),
}


def test_realpdebench_layouts_match_the_study_code_golden_values():
    support = np.ones((R.H, R.W), bool)
    support[:2] = support[-2:] = False
    support[:, :2] = support[:, -2:] = False
    for (key, view, rep), (n, first, last, total) in GOLDEN.items():
        cells = R.layout_cells(view, key, support, rep)
        assert (len(cells), cells[:8].tolist(), cells[-4:].tolist(), int(cells.sum())) == (n, first, last, total), (key, view, rep)


def test_realpdebench_conversion_separates_inputs_and_reference():
    support = np.ones((R.H, R.W), bool)
    support[:2] = False
    rng = np.random.default_rng(0)
    frames = {"u": rng.normal(size=(3, R.H, R.W)).astype(np.float32), "v": rng.normal(size=(3, R.H, R.W)).astype(np.float32),
              "run": np.array(["3093"] * 3), "frame": np.array([20, 60, 100])}
    inp, ref = R.to_measurements(frames, "test_in", "U256", support, {"cells_in_V": int(support.sum())})
    assert inp.locations_per_record.tolist() == [256] * 3 and inp.readings_per_record.tolist() == [512] * 3
    assert inp.records.record_id == ["3093/20", "3093/60", "3093/100"] and inp.records.summary()["runs"] == 1
    assert np.isnan(inp.values[~inp.available]).all()
    assert inp.validity.status == "unknown" and ref.validity.status == "unknown"
    assert np.array_equal(ref.scoring_support, support)
    assert R.CHANNELS[0].name == "u" and R.CHANNELS[1].name == "v"
