"""pdeobs.bench.forecast, part B: the 1-D networks (FNO1d, DeepONet1d, CompactCNO1d), the H0 rule and the qualification
gate, including the reported E-0010 failure of the KS CNO1d (synthetic; torch required)."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pdeobs.bench.forecast import ks1d as KS  # noqa: E402
from pdeobs.bench.forecast import neural1d as N1  # noqa: E402
from pdeobs.bench.forecast import predictors as PR  # noqa: E402


def tiny_ks(n_train=40, n_test=6, seed=0):
    rng = np.random.default_rng(seed)
    x = np.arange(128) * 22.0 / 128
    n = n_train + n_test
    a = rng.normal(size=(n, 3))
    u = np.zeros((n, 4, 128))
    for t in range(4):
        for m in range(1, 4):
            u[:, t] += a[:, m - 1:m] * np.sin(2 * np.pi * m * (x - 0.5 * t) / 22.0) * np.exp(-0.1 * t)
    ids = ["ks_v1/train/%05d" % i for i in range(n_train)] + ["ks_v1/test/%05d" % i for i in range(n_test)]
    return {"family": "kuramoto_sivashinsky", "dim": 1, "traj": u, "metas": [{"sample_id": s, "regime": "ks"} for s in ids],
            "train": np.arange(n_train), "dev_train": np.arange(n_train), "dev_val": np.arange(n_train - 8, n_train), "test": np.arange(n_train, n),
            "dt": 1.0, "receipt": {}, "dev_receipt": {}}


def test_parameter_counts_match_the_campaign_records():
    for name, n in N1.PARAMS.items():
        assert sum(p.numel() for p in N1.builder(name)().parameters()) == n, name
    assert N1.PARAMS["fno1d"] == 287811 and N1.PARAMS["cno1d"] == N1.CNO1D_GATE_E0010["params"] == 35043


def test_networks_map_the_four_input_channels_to_three_frames():
    for name in N1.METHODS:
        assert N1.builder(name)()(torch.zeros(2, 4, 128)).shape == (2, 3, 128), name
    with pytest.raises(KeyError):
        N1.builder("unet1d")


def test_periodic_upsampling_and_low_pass():
    x = torch.arange(8.0).reshape(1, 1, 8)
    y = N1.upsample1d(x, 16)
    assert y.shape == (1, 1, 16) and abs(float(y[0, 0, 0]) - 1.75) < 1e-6 and abs(float(y[0, 0, 1]) - 0.25) < 1e-6
    lp = N1.lowpass1d(torch.ones(1, 3, 8))
    assert torch.allclose(lp, torch.ones(1, 3, 8))


def test_inputs_zero_hidden_values():
    rng = np.random.default_rng(1)
    u = rng.normal(size=(3, 128)).astype(np.float32)
    m = rng.random((3, 128)) < 0.5
    v = u.copy()
    v[~m] = 42.0
    a, b = N1.inputs(u, m, (0.2, 1.5), "cpu"), N1.inputs(v, m, (0.2, 1.5), "cpu")
    assert torch.equal(a, b) and a.shape == (3, 4, 128)


def test_gate_rules_and_the_e0010_record():
    q = dict(N1.CNO1D_GATE_E0010["qualification"])
    assert q["small_data_fit_rel_l2"] > N1.GATE["fit"] and not N1.qualified(q)
    rep = N1.gate_report(q, method="cno1d")
    assert rep["method_status"] == "unqualified" and rep["method"] == "method:cno1d_ks" and rep["qualified"] is False
    with pytest.raises(N1.GateFailed) as err:
        N1.require_qualified({"lr": 1e-3, "qualification": q, "qualified": False}, method="cno1d")
    assert err.value.record["qualified"] is False and err.value.record["checks"]["fit"][3] is False
    N1.require_qualified({"qualification": dict(q, small_data_fit_rel_l2=0.05, pass_fit=True)}, method="fno1d")   # a passed gate
    assert N1.h0_choice({1e-3: 0.2, 3e-4: 0.2}) == 1e-3                       # an exact tie keeps 1e-3
    assert N1.h0_choice({1e-3: float("nan"), 3e-4: 0.3}) == 3e-4 and N1.h0_choice({1e-3: 0.3, 3e-4: 0.2}) == 3e-4
    model = {"net": N1.build_cno1d().eval(), "sc_in": (0.0, 1.0), "sc_out": (0.0, 1.0)}
    with pytest.raises(N1.GateFailed):
        PR.neural1d(model, "cno1d")                                           # no qualified CNO1d exists: refused, reported


def test_training_is_seeded_and_predictions_are_float64():
    d = tiny_ks()
    rows = d["train"][:8]
    m1 = N1.train(d, "fno1d", 1e-3, 1101, 2, "cpu", rows=rows, log=lambda *_: None)
    m2 = N1.train(d, "fno1d", 1e-3, 1101, 2, "cpu", rows=rows, log=lambda *_: None)
    assert all(torch.equal(a, b) for a, b in zip(m1["net"].state_dict().values(), m2["net"].state_dict().values()))
    assert m1["params"] == N1.PARAMS["fno1d"] and len(m1["history"]) == 2
    ids = [d["metas"][int(i)]["sample_id"] for i in d["test"]]
    p = N1.predict(m1, d["traj"][d["test"], 0], KS.masks("KU64", ids, 0), "cpu")
    assert p.shape == (6, 3, 128) and p.dtype == np.float64
    d_bad = dict(d, test=rows[:2])
    with pytest.raises(Exception):
        N1.train(d_bad, "fno1d", 1e-3, 1101, 1, "cpu", rows=rows)            # a training row set touching the test rows


def test_qualification_mechanics_and_the_formal_refusal(tmp_path, monkeypatch):
    d = tiny_ks()
    monkeypatch.setattr(N1, "QUAL_EPOCHS", 2)
    q = N1.qualify(d, "cno1d", 1e-3, "cpu")
    assert set(q) >= {"small_data_fit_rel_l2", "pass_fit", "observation_use_rel_change", "pass_observation_use", "checkpoint_reload_max_abs_diff",
                      "pass_reload"} and q["checkpoint_reload_max_abs_diff"] < 1e-5
    out = tmp_path / "cno"
    out.mkdir()
    from pdeobs.bench.forecast import common as C
    C.write_json_once(out / "choice.json", {"lr": 1e-3, "qualification": dict(N1.CNO1D_GATE_E0010["qualification"]), "qualified": False})
    with pytest.raises(N1.GateFailed):
        N1.step_final(d, out, "cno1d", 1101, "cpu")
    assert not (out / "final_s1101.pt").exists()                              # nothing trained, nothing scored
