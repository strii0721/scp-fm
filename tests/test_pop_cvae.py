"""Synthetic checks of the registered cell likelihood, latent KL and prior sampling."""

import numpy as np
import pytest
import torch
from torch.distributions import Gamma, Normal, kl_divergence

from src.nn.pop_cvae import ConditionalCellVAE, expression_nll


@pytest.fixture
def decoder():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        return ConditionalCellVAE(
            5,
            {"num_centers": 2, "latent_dim": 6, "dec_model_dim": 8, "dec_heads": 2},
        )


def test_loss_matches_distribution_definitions_with_gene_normalized_kl(decoder):
    x = torch.tensor([[[0.0, 1.0, 0.0, 0.4, 2.0], [3.0, 0.0, 0.0, 0.2, 0.0]]])
    p = torch.linspace(-1, 1, 18).reshape(1, 3, 6).requires_grad_()
    mu, sigma = decoder.posterior(x, p)
    eps = torch.randn(mu.shape, generator=torch.Generator().manual_seed(75))
    logits, m, k = decoder.decode(mu + sigma * eps, p)
    pos = x > 0
    log_joint = (1 - logits.sigmoid()[~pos]).log().sum()
    log_joint += logits.sigmoid()[pos].log().sum()
    log_joint += Gamma(k[pos], k[pos] / m[pos]).log_prob(x[pos]).sum()
    prior = Normal(torch.zeros_like(mu), torch.ones_like(sigma))
    nll, kl = decoder.loss_components(x, p, torch.Generator().manual_seed(75))
    torch.testing.assert_close(nll, -log_joint / x.numel())
    torch.testing.assert_close(
        kl, kl_divergence(Normal(mu, sigma), prior).sum() / x.numel()
    )
    (nll + kl).backward()
    for param in [p, *decoder.parameters()]:
        assert param.grad is not None and torch.isfinite(param.grad).all()
    assert p.grad.abs().sum() > 0
    for layer in (
        decoder.cell_in,
        decoder.mean_head,
        decoder.detection_head,
        decoder.shape_head,
    ):
        assert layer.weight.grad.abs().sum() > 0


def test_zeros_only_affect_detection_even_at_extreme_logits():
    x = torch.zeros(3, 2, 5)
    logits = torch.full_like(x, 1000.0, requires_grad=True)
    m = torch.full_like(x, 0.01, requires_grad=True)
    k = torch.full_like(x, 2.0, requires_grad=True)
    loss = expression_nll(x, logits, m, k)
    loss.backward()
    assert loss.item() == 1000.0
    assert torch.count_nonzero(m.grad) == torch.count_nonzero(k.grad) == 0
    torch.testing.assert_close(logits.grad, torch.full_like(x, 1 / x.numel()))


def test_autocast_preserves_finite_fp32_losses_and_replay(decoder):
    x = torch.zeros(1, 2, 5)
    x[0, 0, 3] = 0.05
    p = torch.ones(1, 3, 6)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        a = decoder.loss_components(x, p, torch.Generator().manual_seed(40))
        b = decoder.loss_components(x, p, torch.Generator().manual_seed(40))
    assert all(t.dtype == torch.float32 and torch.isfinite(t) for t in a)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    sum(a).backward()
    assert all(torch.isfinite(v.grad).all() for v in decoder.parameters())


def test_cellwise_decoder_with_three_population_attention_blocks(decoder):
    p = torch.ones(2, 3, 6)
    z = torch.randn(2, 4, decoder.model_dim)
    assert len(decoder.blocks) == 3
    original = decoder.decode(z, p)
    z[:, 0] *= -1
    changed = decoder.decode(z, p)
    for a, b in zip(original, changed, strict=True):
        assert a.shape == (2, 4, decoder.gene_dim)
        assert not torch.equal(a[:, 0], b[:, 0])
        torch.testing.assert_close(a[:, 1:], b[:, 1:])


def test_generation_matches_independent_detection_and_gamma_draws(decoder, monkeypatch):
    def fail(*args):
        raise AssertionError("the posterior must be unused during generation")

    monkeypatch.setattr(decoder, "posterior", fail)
    p = torch.ones(2, 3, 6)
    z = torch.zeros(2, 4, 8)
    with torch.no_grad():
        logits, m, k = decoder.decode(z, p)
        pi = logits.sigmoid().numpy()
        detected = np.random.default_rng(6).random(pi.shape, dtype=np.float32) < pi
        assert detected.any() and not detected.all()
        mean, shape = (
            m.numpy()[detected].astype(float),
            k.numpy()[detected].astype(float),
        )
        expected = (
            np.random.default_rng(7).gamma(shape, mean / shape).astype(np.float32)
        )
    got = decoder.sample(
        p, z, detection_rng=np.random.default_rng(6), gamma_rng=np.random.default_rng(7)
    )
    np.testing.assert_array_equal(got.numpy() > 0, detected)
    np.testing.assert_array_equal(got.numpy()[detected], expected)
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError, match="independent"):
        decoder.sample(p, z, detection_rng=rng, gamma_rng=rng)


def test_positive_draws_cannot_underflow_into_the_zero_mass(decoder):
    with torch.no_grad():
        decoder.detection_head.bias.fill_(1000.0)
        decoder.shape_head.bias.fill_(-1000.0)
    p = torch.zeros(1, 3, 6)
    z = torch.zeros(1, 4, 8)
    out = decoder.sample(
        p, z, detection_rng=np.random.default_rng(3), gamma_rng=np.random.default_rng(4)
    )
    assert (out > 0).all() and torch.isfinite(out).all()
