import numpy as np
import pytest
import torch

from src.cli.sc_fm.exp_080 import mean_projection, project_mean
from src.utils.config import load_config


def test_readout_recovers_training_axis_means():
    rng = np.random.default_rng(44)
    x = rng.normal(size=(13, 11))
    b = rng.normal(size=11)
    u = np.linalg.qr(rng.normal(size=(11, 6)))[0]
    scale = np.arange(1, 7, dtype=float)
    h = np.c_[np.ones(len(x)), ((x - b) @ u) / scale]
    r = h.T @ h / len(h)
    endpoint = np.c_[r, rng.normal(size=(len(r), 20))]
    pred = mean_projection(torch.from_numpy(endpoint), torch.from_numpy(scale))
    np.testing.assert_allclose(pred.numpy(), project_mean(x.mean(0), b, u), atol=1e-12)
    endpoint[0, 0] = 0
    with pytest.raises(ValueError):
        mean_projection(torch.from_numpy(endpoint), torch.from_numpy(scale))


def test_original_compatibility():
    cfg = load_config("configs/experiments/exp_080.yaml")
    original = load_config(cfg["source"]["config"])
    assert cfg["cellflow"] == original["cellflow"]
    assert cfg["runtime"]["output_root"] == original["runtime"]["output_root"] == "outputs"
    assert cfg["runtime"]["exp_name"] == "exp_080"
    assert original["runtime"]["exp_name"] == "exp_079"
    assert cfg["source"]["root"] == "outputs/exp_079"
    assert cfg["seeds"] == original["seeds"]


def test_replay_saved_identity_flow(tmp_path, monkeypatch):
    from src.cli.sc_fm import exp_080 as task
    from src.data.scp_fm.epsilon_cellflow import Query
    from src.nn.pop_fm.epsilon import PopFMBlocks
    from src.nn.sc_fm.epsilon_flow import EpsilonVelocity
    from src.review.epsilon.shared import hash_array

    cfg = load_config("configs/experiments/exp_080.yaml")
    cfg["sc_fm"].update(model_dim=16, num_heads=2, num_layers=1, control_features=5)
    names = tuple(f"g{i}" for i in range(23))
    x = np.random.default_rng(43).random((36, 23), dtype=np.float32)
    codec = PopFMBlocks.fit(
        x,
        genes=names,
        conditions=np.repeat(["a", "b", "c"], 12),
        config=dict(capacity=6, depth=7, fit_block=20, seed=17),
    )
    codec.save(tmp_path / "epsilon.npz")
    query = Query(x[:6], ("g2+ctrl",))
    net = EpsilonVelocity(6, len(names), cfg["sc_fm"])
    src = task.control_state(codec, query)
    state = dict(
        velocity=net.state_dict(),
        features=torch.zeros(len(names), 6),
        step=1,
        anchor=src.float(),
        scale=1.0,
        codec_sha256="a",
        run_id="b",
    )
    torch.save(state, tmp_path / "velocity.pt")
    code = codec.encode(query.controls, genes=names)
    ids = codec._net.support_leaves(codec._net.recover(code.moments), 6)
    np.save(tmp_path / "predictions.npy", ids.numpy()[None])
    fit = dict(sha={"epsilon.npz": "a"}, run_id="b", best_step=1)
    gen = dict(
        conditions=list(query.targets),
        control_sha=hash_array(query.controls),
        inputs=6,
        cells=6,
        sha256="c",
    )
    monkeypatch.setattr(task, "original", lambda *args: (tmp_path, fit, gen))
    monkeypatch.setattr(task, "test_query", lambda *args: (query, names, names))
    _, info = task.replay(cfg, tmp_path, 1, 17, tmp_path, torch.device("cpu"))
    assert info["different_codes"] == 0
    with np.load(tmp_path / "means.npz") as z:
        np.testing.assert_allclose(z["control"], z["before"][0], atol=1e-6)
        np.testing.assert_array_equal(z["after"], z["archived"])
