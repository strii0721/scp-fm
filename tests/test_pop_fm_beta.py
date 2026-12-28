"""Synthetic checks of the beta architecture, its training features and stored models."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.cli.pop_fm.run_pop_fm_val import config, train_one
from src.data.pop_fm.pop_v2 import training_pair
from src.evaluation.pop_fm.pop_v2_monitor import validation_scores
from src.nn.pop_fm.beta import PopulationV2, load_population_v2
from src.nn.pop_fm.beta.pop_v2 import random_ranks
from src.nn.pop_fm.beta.pop_v2_encoder import Layout
from src.nn.pop_fm.beta.rank_decoder import quantile_moments, quantile_sample
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.utils.config import load_config, save_effective_config

CONFIG = Path(__file__).resolve().parents[1] / "configs/base/pop_v2.yaml"


def synthetic_config():
    cfg = load_config(CONFIG)
    m = cfg["model"]
    m.update(
        num_centers=2,
        latent_dim=17,
        projection_dim=2,
        selected_genes=4,
        dec_model_dim=12,
        enc_hidden_dim=10,
        active_centers=1,
        dec_heads=2,
        nonlinear_hidden_dim=9,
        quantile_segments=4,
    )
    return cfg


def synthetic_model(method="pop"):
    m = synthetic_config()["model"]
    features = {
        "means": torch.full((1, 7), 0.4),
        "positive": torch.full((1, 7), 0.65),
        "knots": torch.ones(1, 7, 4),
        "selected": torch.arange(4),
        "basis": torch.eye(7)[:, :2],
        "components": torch.eye(7)[:3].unsqueeze(0),
        "variances": torch.ones(1, 7),
    }
    return PopulationV2(7, m, method, features)


def test_alpha_launcher_rejects_beta_config(tmp_path):
    message = r"src\.nn\.pop_fm\.beta\.PopulationV2"
    with pytest.raises(ValueError, match=message):
        config(SimpleNamespace(config=CONFIG, cache=None, resume=False))
    with pytest.raises(ValueError, match=message):
        train_one(synthetic_config(), ("B1", 17, "pop"), tmp_path, "test", "key", None)
    assert not list(tmp_path.iterdir())


def test_no_overlap():
    for count in (128, 129, 224, 256, 2000):
        pair = training_pair(np.arange(count), 128, np.random.default_rng(7))
        assert pair.shape == (2, min(128, count // 2))
        assert np.unique(pair).size == pair.size


def test_ranks_and_padding():
    x = torch.tensor([[[0.0, 3.0], [0.0, 1.0], [2.0, 3.0], [0.0, 0.0]]])
    valid = torch.tensor([[True, True, True, False]])
    ranks = random_ranks(x, valid, torch.full_like(x, 0.5))
    expected = torch.tensor(
        [[[1 / 3, 2 / 3], [1 / 3, 1 / 6], [5 / 6, 2 / 3], [0.5, 0.5]]]
    )
    torch.testing.assert_close(ranks, expected)


def test_inverse_quantile():
    p = torch.tensor([[0.25, 1.0, 0.0]])
    q = torch.tensor([[[0.0, 1.0, 2.0]]]).expand(1, 3, 3)
    mean, second = quantile_moments(p, q)
    torch.testing.assert_close(mean, p)
    torch.testing.assert_close(second, p * 4 / 3)
    sample = quantile_sample(torch.tensor([[[0.875, 0.25, 0.9]]]), p, q)
    torch.testing.assert_close(sample, torch.tensor([[[1.0, 0.5, 0.0]]]))


@pytest.mark.parametrize("method", ["pop", "raw", "nonlinear"])
def test_cellwise_mean_and_identical_decoder_initialization(method):
    torch.manual_seed(209)
    model = synthetic_model(method)
    torch.manual_seed(209)
    other = synthetic_model("raw")
    for k, t in model.decoder.state_dict().items():
        torch.testing.assert_close(t, other.decoder.state_dict()[k])
    x = torch.rand((2, 5, 7))
    x[:, 0, :2] = 0
    p = model.encoder(x)
    torch.testing.assert_close(
        p, (model.encoder(x[:, :2]) * 2 + model.encoder(x[:, 2:]) * 3) / 5
    )
    padded = model.encoder(x, torch.tensor([3, 4]))
    torch.testing.assert_close(padded[0], model.encoder(x[:1, :3])[0])
    mean, zero, second, centers = model.encoder.layout.split(p)
    torch.testing.assert_close(mean, x.mean(1))
    if method == "pop":
        torch.testing.assert_close(zero, (x[:, :, :4] == 0).float().mean(1))
        torch.testing.assert_close(second, x[:, :, :4].square().mean(1))
        agg = centers.sum(1)
        torch.testing.assert_close(agg[:, 0], torch.ones(2))
        torch.testing.assert_close(agg[:, 1:3], x[:, :, :2].mean(1) - 0.4)
        torch.testing.assert_close(
            agg[:, 4], ((x[:, :, 0] - 0.4) * (x[:, :, 1] - 0.4)).mean(1)
        )
    model.encoder.set_scale(p.detach())
    model.decoder.scale.copy_(model.encoder.scale)
    torch.testing.assert_close(model.encoder(x) / model.decoder.scale, p)
    batch = (
        torch.stack((x, x.flip(0)), dim=1),
        torch.tensor([4, 5]),
        torch.zeros(2, dtype=torch.long),
    )
    spec = load_config(CONFIG)["train"]["loss"]
    spec.update(mmd_samples=4, mmd_directions=2, mmd_heun_steps=2)
    loss, parts = model.paired_losses(
        batch, torch.Generator().manual_seed(77), spec, True
    )
    loss.backward()
    assert torch.isfinite(parts).all()
    assert all(
        t.grad is not None and torch.isfinite(t.grad).all() for t in model.parameters()
    )
    assert model.decoder.velocity_gate.weight.grad.norm() > 0
    assert model.decoder.marginal.net[-1].weight.grad.norm() > 0


def test_full_encoder_budgets():
    cfg = load_config(CONFIG)["model"]
    from src.nn.pop_fm.beta.pop_v2_encoder import MomentEncoder

    shape = Layout.from_config(6836, cfg)
    with torch.device("meta"):
        features = {
            "selected": torch.arange(1024),
            "means": torch.zeros(3, 6836),
            "basis": torch.zeros(6836, 20),
        }
        for method, budget in (("pop", 11322471), ("raw", 0), ("nonlinear", 11320453)):
            encoder = MomentEncoder(shape, cfg, features, method)
            assert sum(t.numel() for t in encoder.parameters()) == budget
    assert (shape.centers + 1, shape.width) == (33, 512)


def test_flow_sampling_independent_of_other_cells():
    model = synthetic_model().eval()
    x = torch.rand(2, 4, 7)
    noise = torch.randn(2, 6, 7)
    generated = model.reconstruct_from_population(x, 6, 2, noise=noise)
    prefix = model.reconstruct_from_population(x, 2, 2, noise=noise[:, :2])
    torch.testing.assert_close(generated[:, :2], prefix)
    assert torch.isfinite(generated).all() and (generated >= 0).all()


def test_exact_covariance_subspace(tmp_path):
    from src.data.pop_fm.pop_v2 import fold_features

    rng = np.random.default_rng(0)
    x = rng.standard_normal((31, 6)).astype("float32") ** 2
    groups = [np.arange(0, 9), np.arange(9, 20), np.arange(20, 28)]
    x[28:] = 10000
    stats = tmp_path / "features.npz"
    np.savez(
        stats, mean=x[:28].mean(0), variance=x[:28].var(0), components=np.eye(6)[:3]
    )
    data = SimpleNamespace(
        gene_dim=6,
        case_index=0,
        lines=[SimpleNamespace(stats_path=stats, train=groups, x=x)],
    )
    cfg = {
        "projection_dim": 3,
        "selected_genes": 2,
        "prior_cells": 50,
        "quantile_segments": 4,
    }
    f = fold_features(data, cfg, torch.device("cpu"))
    expected = sum(np.cov(x[ids].T) for ids in groups) / len(groups)
    w = f["basis"].numpy()
    np.testing.assert_allclose(w.T @ expected @ w, np.eye(3), atol=2e-5)
    assert f["knots"].max() < 10000


@pytest.mark.parametrize("method", ["pop", "raw", "nonlinear"])
def test_load_frozen_beta_checkpoint(tmp_path, method):
    cfg = synthetic_config()
    cfg["methods"] = [method]
    model = synthetic_model(method).eval()
    inputs = torch.rand(2, 5, 7)
    model.encoder.set_scale(model.encode(inputs).detach())
    model.decoder.scale.copy_(model.encoder.scale)
    noise = torch.randn(2, 3, 7)

    save_effective_config(cfg, tmp_path / "config.yaml")
    weights = tmp_path / "best.pt"
    torch.save(model.state_dict(), weights)
    record = {
        "job": [cfg["cases"][0], cfg["seeds"][0], method],
        "fit": {"weights_sha256": checksum(weights)},
    }
    (tmp_path / "done.json").write_text(json.dumps(record))

    restored = load_population_v2(tmp_path)
    assert not restored.training and not any(
        p.requires_grad for p in restored.parameters()
    )
    torch.testing.assert_close(restored.encode(inputs), model.encode(inputs))
    torch.testing.assert_close(
        restored.reconstruct_from_population(inputs, 3, 2, noise=noise),
        model.reconstruct_from_population(inputs, 3, 2, noise=noise),
    )

    weights.write_bytes(b"bad checkpoint")
    with pytest.raises(ValueError, match="Invalid v2 run"):
        load_population_v2(tmp_path)


def test_beta_validation_on_identical_groups():
    x = torch.rand(2, 5, 7)
    stats = {
        "components": torch.eye(7)[:3],
        "directions": torch.eye(3),
        "mean": torch.zeros(7),
        "selected": torch.arange(4),
    }
    scores = validation_scores(x, x, x, stats)
    for values in scores.values():
        torch.testing.assert_close(values, torch.zeros(2))
