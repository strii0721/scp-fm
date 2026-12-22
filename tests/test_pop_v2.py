"""Synthetic regression tests for the second series. No study cells are used."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from test_pop_tasks import fixture_input, load, mini_config

from src.cli.eval_pop_fm import summarize
from src.cli.preprocess import prepare
from src.cli.run_pop_fm_val import identity, job_id, paths, train_one
from src.data.pop_v2 import training_pair
from src.nn.pop_v2 import PopulationV2, random_ranks
from src.nn.pop_v2_encoder import Layout
from src.nn.pop_v2_restore import load_population_v2
from src.nn.rank_decoder import quantile_moments, quantile_sample


def synthetic_model(method="pop"):
    m = load("exp_005")[0]["model"]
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


def test_new_series_keeps_sampling():
    for i in range(1, 5):
        old, a = load(f"exp_00{i}")
        new, b = load(f"exp_00{i + 4}")
        assert a == b
        assert old["evaluation"] == new["evaluation"]
        assert old["preprocess"] == new["preprocess"]
        assert new["train"]["monitor"]["cells"] == 128
        assert new["train"]["selection"] == "reconstruction"
        assert Layout.from_config(6836, new["model"]).other == 10047
        assert Path(f"tasks/exp_00{i + 4}.sh").is_file()


def test_no_overlap():
    for count in (128, 129, 224, 256, 2000):
        pair = training_pair(np.arange(count), 128, np.random.default_rng(7))
        assert pair.shape == (2, min(128, count // 2))
        assert np.unique(pair).size == pair.size


def test_ranks_and_padding():
    x = torch.tensor([[[0.0, 3.0], [0.0, 1.0], [2.0, 3.0], [0.0, 0.0]]])
    valid = torch.tensor([[True, True, True, False]])
    ranks = random_ranks(x, valid, torch.full_like(x, 0.5))
    expected = torch.tensor([[[1 / 3, 2 / 3], [1 / 3, 1 / 6], [5 / 6, 2 / 3], [0.5, 0.5]]])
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
    torch.testing.assert_close(p, (model.encoder(x[:, :2]) * 2 + model.encoder(x[:, 2:]) * 3) / 5)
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
        torch.testing.assert_close(agg[:, 4], ((x[:, :, 0] - 0.4) * (x[:, :, 1] - 0.4)).mean(1))
    model.encoder.set_scale(p.detach())
    model.decoder.scale.copy_(model.encoder.scale)
    torch.testing.assert_close(model.encoder(x) / model.decoder.scale, p)
    batch = (
        torch.stack((x, x.flip(0)), dim=1),
        torch.tensor([4, 5]),
        torch.zeros(2, dtype=torch.long),
    )
    spec = load("exp_005")[0]["train"]["loss"]
    spec.update(mmd_samples=4, mmd_directions=2, mmd_heun_steps=2)
    loss, parts = model.paired_losses(batch, torch.Generator().manual_seed(77), spec, True)
    loss.backward()
    assert torch.isfinite(parts).all()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in model.parameters())
    assert model.decoder.velocity_gate.weight.grad.norm() > 0
    assert model.decoder.marginal.net[-1].weight.grad.norm() > 0


def test_all_v2_tasks_end_to_end(tmp_path):
    fixture_input(tmp_path / "toy.h5")
    hashes = {}
    for i in (4, 1, 2, 3):
        cfg = mini_config(f"exp_00{i}", tmp_path)
        base = load(f"exp_00{i + 4}")[0]
        cfg["runtime"]["exp_name"] = base["runtime"]["exp_name"]
        cfg["train"].update(selection="reconstruction", lambda_orth=0.0, loss=base["train"]["loss"])
        cfg["train"]["monitor"].update(every=1, cells=4, batch_size=3)
        cfg["train"]["loss"].update(mmd_samples=4, mmd_heun_steps=2, mmd_start_epoch=1, mmd_every=1)
        cfg["model"] = base["model"]
        cfg["model"].update(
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
        prepare(cfg)
        root = paths(cfg)[0]
        for case in cfg["cases"]:
            for method in cfg["methods"]:
                job = (case, 11, method)
                dest = root / job_id(job)
                dest.mkdir(parents=True)
                train_one(cfg, job, dest, "test", identity(cfg, job), None, device="cpu")
                f = json.loads((dest / "fit.json").read_text())
                assert f["weights_sha256"] == hashes.setdefault(job, f["weights_sha256"])
                m = f["best_monitor"]
                assert "control" in m
                assert f["best"]["validation"] == max(
                    m["generated_holdout_sw2"], m["generated_input_sw2"]
                )
                assert f["best"]["mmd_steps"] == 1
                reloaded = load_population_v2(dest)
                assert not reloaded.training and not any(
                    p.requires_grad for p in reloaded.parameters()
                )
                assert reloaded.encoder.method == method
                out = reloaded.reconstruct_from_population(torch.rand(1, 4, 7), 3, num_steps=2)
                assert out.shape == (1, 3, 7) and torch.isfinite(out).all()
        summarize(cfg, root)
        report = json.loads((root.parent / "summary/summary.json").read_text())
        assert "controls" not in report
        assert "non-targeting" not in (root.parent / "summary/draws.csv").read_text()
        assert report["records"] == (36 if i == 1 else 12)
    assert len(hashes) == 9


def test_full_encoder_budgets():
    cfg = load("exp_005")[0]["model"]
    from src.nn.pop_v2_encoder import MomentEncoder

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
    from types import SimpleNamespace

    from src.data.pop_v2 import fold_features

    rng = np.random.default_rng(0)
    x = rng.standard_normal((31, 6)).astype("float32") ** 2
    groups = [np.arange(0, 9), np.arange(9, 20), np.arange(20, 28)]
    x[28:] = 10000
    stats = tmp_path / "features.npz"
    np.savez(stats, mean=x[:28].mean(0), variance=x[:28].var(0), components=np.eye(6)[:3])
    data = SimpleNamespace(
        gene_dim=6, case_index=0, lines=[SimpleNamespace(stats_path=stats, train=groups, x=x)]
    )
    cfg = {"projection_dim": 3, "selected_genes": 2, "prior_cells": 50, "quantile_segments": 4}
    f = fold_features(data, cfg, torch.device("cpu"))
    expected = sum(np.cov(x[ids].T) for ids in groups) / len(groups)
    w = f["basis"].numpy()
    np.testing.assert_allclose(w.T @ expected @ w, np.eye(3), atol=2e-5)
    assert f["knots"].max() < 10000
