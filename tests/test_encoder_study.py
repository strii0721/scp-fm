"""Contract tests for the Pop-FM encoder study. All inputs here are artificial."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn.functional import cross_entropy

from src.cli.pop_fm.encoder.exp_083 import jobs
from src.cli.pop_fm.encoder.train import fit
from src.data.pop_fm.encoder_simulation import balanced_masks, coefficients, simulate
from src.nn.pop_fm.alpha.encoder_study import build_encoder, retrieval_loss
from src.utils.config import load_config
from src.utils.io import read_json


@pytest.fixture
def cfg():
    c = load_config("configs/experiments/exp_083.yaml")
    c["model"].update(num_centers=3, latent_dim=8, enc_hidden_dim=12)
    c["preprocess"]["expected_genes"] = 20
    c["cells"] = 16
    c["train"].update(epochs=2, steps_per_epoch=3, min_epochs=2, warmup_steps=1)
    c["study"].update(nonlinear_hidden=10, rounds=2)
    return c


@pytest.mark.parametrize("kind", ["retrieval", "ordering"])
def test_distribution_invariants(cfg, kind):
    x = torch.rand(2, 16, 20, dtype=torch.float64)
    mask = torch.tensor(balanced_masks(np.random.default_rng(3), 2, 20))
    assert (mask.sum(1) == 10).all()
    coef = coefficients(cfg["study"][kind], "cpu", torch.float64)
    p = simulate(x, mask, coef)
    mu = x.reshape(2, 2, 8, 20).mean(2)
    assert p.min() >= 0
    torch.testing.assert_close(
        p.mean(-2), mu[:, None, :, None, :].expand_as(p.mean(-2))
    )
    v, c, s = p.unbind(1)
    a = coef[0].flatten()
    var = v.var(-2) / a[None, None, :, None].square()
    torch.testing.assert_close(var, var[:, :, :1, :].expand_as(var))
    marg = c.sort(dim=-2).values
    torch.testing.assert_close(marg, marg[:, :, :1].expand_as(marg))

    def cov(y):
        r = y - y.mean(-2, keepdim=True)
        return r.transpose(-1, -2) @ r / (y.size(-2) - 1)

    assert (cov(c)[:, :, 1:] - cov(c)[:, :, :-1]).abs().sum((-1, -2)).min() > 0
    torch.testing.assert_close(cov(s), cov(s)[:, :, :1].expand_as(cov(s)))
    fourth = (s - s.mean(-2, keepdim=True)).pow(4).mean(-2)
    assert (fourth[:, :, 1:] - fourth[:, :, :-1]).abs().sum(-1).min() > 0


def test_paired_ablations(cfg):
    x = torch.rand(4, 16, 20)
    models = {s: build_encoder(cfg, s, 17) for s in cfg["study"]["models"]}
    p = models["full"](x)
    product = models["product"](x)
    torch.testing.assert_close(product[:, :, 1:], p[:, :, :1] * p[:, :1, 1:])
    assert not torch.equal(product, p)
    torch.testing.assert_close(models["single"](x), p[:, :2], atol=1e-6, rtol=1e-5)
    fixed = models["fixed"]
    torch.testing.assert_close(fixed(x), p)
    before = fixed(x, return_weights=True)[1]
    opt = torch.optim.AdamW([p for p in fixed.parameters() if p.requires_grad])
    fixed(x).sum().backward()
    opt.step()
    assert torch.equal(before, fixed(x, return_weights=True)[1])
    assert not torch.equal(fixed(x), p)
    assert models["nonlinear"](x).shape == p.shape


def test_retrieval_matches_both_classifications():
    z = torch.randn(3, 3, 2, 3, 17, dtype=torch.float64, requires_grad=True)
    d = (z[:, :, 0, :, None, :] - z[:, :, 1, None, :, :]).square().sum(-1)
    targets = torch.arange(3).repeat(9)
    expected = torch.stack(
        [
            cross_entropy((-a / a.mean(-1, keepdim=True)).reshape(-1, 3), targets)
            for a in (d, d.transpose(-1, -2))
        ]
    ).mean()
    order = torch.rand(3, 3, 2, 3, 3).argsort(-1)
    actual = retrieval_loss(z, order).mean()
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert torch.isfinite(z.grad).all()
    assert retrieval_loss(z * 0).mean().item() == pytest.approx(np.log(3))


def test_partition_and_fit(cfg, tmp_path):
    rng = np.random.default_rng(27)
    rows = {"a": np.arange(24), "b": np.arange(24, 48)}
    lines = [
        SimpleNamespace(
            x=rng.random((48, 20), dtype="f"),
            part=SimpleNamespace(fit=rows, validation=rows),
        )
    ]
    assert len({j for i in range(4) for j in jobs(cfg, "all", i, 4)}) == 18
    val = set()
    for method in cfg["study"]["models"]:
        path = tmp_path / method
        fit(lines, cfg, method, 17, path, "mock", "test", torch.device("cpu"))
        result = read_json(path / "trained.json")
        assert result["epochs"] == 2
        assert result["best_loss"] == min(
            r["validation"] for r in read_json(path / "history.json")
        )
        val.add(result["validation_plan"])
    assert len(val) == 1


def test_weighting_rule_and_shared_parameters(cfg):
    model = build_encoder(cfg, "full", 43)
    gaussian = build_encoder(cfg, "gaussian", 43)
    assert sum(p.numel() for p in model.parameters()) == sum(
        p.numel() for p in gaussian.parameters()
    )
    for name, v in gaussian.state_dict().items():
        if name != "log_tau":
            assert torch.equal(v, model.state_dict()[name])
    assert torch.count_nonzero(model.center_bias) == 0
    assert not hasattr(model, "log_tau")
    k = torch.randn(2, 5, model.latent_dim, requires_grad=True)
    sigma = model.compute_kernel_weights(k)
    cos = torch.nn.functional.cosine_similarity(
        k[:, :, None, :], model.centers[None, None], dim=-1
    )
    torch.testing.assert_close(sigma, torch.sigmoid(model.latent_dim**0.5 * cos))
    torch.testing.assert_close(sigma, model.compute_kernel_weights(2 * k))
    assert torch.isfinite(model.compute_kernel_weights(k * 0)).all()
    sigma.sum().backward()
    for v in (model.centers, model.center_bias, k):
        assert (
            v.grad is not None
            and torch.isfinite(v.grad).all()
            and v.grad.abs().sum() > 0
        )
    with torch.no_grad():
        model.center_bias[0] += 1.0
        updated = model.compute_kernel_weights(k)
        torch.testing.assert_close(sigma[..., 1:], updated[..., 1:])
        assert torch.all(updated[..., 0] > sigma[..., 0])


def test_weighted_mean_is_additive_over_disjoint_samples(cfg):
    model = build_encoder(cfg, "full", 43)
    x = torch.randn(2, 16, 20)
    torch.testing.assert_close(
        model(x), (3 * model(x[:, :3]) + 13 * model(x[:, 3:])) / 16
    )
