"""Synthetic checks, including a complete mean-flow training job on CPU."""

import numpy as np
import pytest
import torch
from sklearn.linear_model import LinearRegression, Ridge

from src.cli.sc_fm import exp_002 as main
from src.data.scp_fm.epsilon_cellflow import Query, TrainingData
from src.nn.sc_fm.mean_baselines import design, fit_responses
from src.nn.sc_fm.mean_flow import integrate
from src.utils.config import load_config


def test_unordered_design_and_missing_target():
    features = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 2.0]])
    x = design(["g1+ctrl", "g1+g2", "g2+g1"], ["g1", "g2", "g3"], features)
    np.testing.assert_array_equal(x, [[1, 0, 1], [1, 1, 2], [1, 1, 2]])


def test_rank_deficient_regression_matches_sklearn():
    rng = np.random.default_rng(43)
    x, y, t = rng.normal(size=(11, 16)), rng.normal(size=(11, 7)), rng.normal(size=(3, 16))
    x[-1] = x[0]
    valid = rng.normal(size=(3, 7))
    ctrl = rng.normal(size=7)
    fits, stats = fit_responses(x, y, t, valid, ctrl)
    assert stats["rank"] == 9
    for key, model in [
        ("ols", LinearRegression()),
        ("ridge", Ridge(alpha=stats["selection"]["alpha"])),
    ]:
        fitted = model.fit(x, y)
        np.testing.assert_allclose(
            (t - fits["center"]) @ fits[key] + fits["intercept"], fitted.predict(t), atol=1e-10
        )
    assert stats["selection"]["r2"] == max(q["r2"] for q in stats["validation"])


def test_secant_and_heun_are_distinct_queries():
    x = torch.randn(4, 1, 7)

    def velocity(x, t, d, mask, values):
        return (t + 2 * d)[:, None, None].expand_as(x)

    assert torch.allclose(integrate(velocity, x, None, None, None), x + 2)
    assert torch.allclose(integrate(velocity, x, None, None, 32), x + 0.5, atol=1e-6)
    with pytest.raises(ValueError):
        integrate(velocity, x, None, None, 0)


def test_tiny_run_saves_checkpoint_and_validation_without_test_data(monkeypatch, tmp_path):
    cfg = load_config("configs/experiments/sc_fm/exp_002.yaml")
    cfg["train"].update(
        steps=12,
        validate_every=4,
        cal_warmup_steps=1,
        cells=6,
        b_cond=4,
        k_pop=4,
        log_every=2,
        bf16=False,
    )
    cfg["sc_fm"].update(
        model_dim=12, num_heads=2, num_layers=1, control_features=3, max_dyadic_m=2
    )
    rng = np.random.default_rng(22)
    symbols = tuple(f"g{i}" for i in range(13))
    x = rng.random((34, 13), dtype=np.float32)
    labels = np.repeat(["control", "g1+ctrl", "g2+ctrl", "g1+g2", "g3+g4"], [12, 6, 6, 5, 5])
    training = TrainingData(x, labels, symbols, symbols)
    controls = rng.random((6, 13), dtype=np.float32)
    validation = Query(controls, ("g4+ctrl", "g1+g4"))
    truth = rng.random((2, 13))
    query = Query(controls, ("g0+ctrl", "g2+g5", "g1+g3"))
    monkeypatch.setattr(main, "train_validation", lambda *args: (training, validation, truth))
    monkeypatch.setattr(main, "test_query", lambda *args: (query, symbols, symbols))
    files, stats = main.run(cfg, tmp_path, 1, 17, tmp_path, torch.device("cpu"))
    assert all((tmp_path / f).is_file() for f in files)
    assert stats["training_cells"] == len(x)
    assert stats["input_count"] == len(controls)
    assert stats["test_count"] == len(query.targets)
    with np.load(tmp_path / "predicted.npz") as data:
        for method in (*main.MODELS, *main.FIXED):
            assert data[method].shape == (3, 13)
            assert np.isfinite(data[method]).all()
        np.testing.assert_allclose(data["control"][0], controls.mean(0, dtype="f8"))
    with np.load(tmp_path / "validation_means.npz") as data:
        scores = 1 - ((truth - data["estimate"]) ** 2).sum(1) / truth.var(1) / truth.shape[1]
        assert stats["validation_r2"] == pytest.approx(np.median(scores))
