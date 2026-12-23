import numpy as np
import pytest
import torch
from torch.distributions import Bernoulli, Gamma, Normal, kl_divergence

from src.nn.variant_013 import build


def model_and_data():
    cfg = {
        "model": {
            "num_centers": 2,
            "latent_dim": 8,
            "enc_hidden_dim": 8,
            "enc_layers": 2,
            "dec_model_dim": 8,
            "dec_heads": 2,
            "dec_layers": 3,
        },
        "preprocess": {"expected_genes": 6},
        "variant": {"generation_seeds": [13017, 13018]},
    }
    torch.manual_seed(17)
    return build(cfg, 17, "cpu", None), torch.randint(0, 3, (2, 5, 6)).float()


def test_mixed_likelihood_and_kl_with_fixed_posterior_noise():
    model, x = model_and_data()
    actual, orth = model.losses(x, torch.Generator().manual_seed(43))
    with torch.no_grad():
        p = model.encoder(x)
        mu, sigma = model.decoder.posterior(x, p)
        eps = torch.randn(mu.shape, generator=torch.Generator().manual_seed(43))
        logits, mean, shape = model.decoder.decode(mu + sigma * eps, p)
        kl = kl_divergence(Normal(mu, sigma), Normal(0.0, 1.0)).sum(-1)
        logp = Bernoulli(logits=logits).log_prob((x > 0).float())
        detected = x > 0
        logp[detected] += Gamma(
            shape[detected], shape[detected] / mean[detected]
        ).log_prob(x[detected])
        expected = (kl - logp.sum(-1)).mean() / x.shape[-1]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(orth, model.encoder.orthogonality_loss())
    (actual + orth).backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
    )


def test_uses_prior_only_and_independent_registered_draws(monkeypatch):
    model, x = model_and_data()
    model.eval()

    def forbid_posterior(*args):
        pytest.fail("No posterior during generation")

    monkeypatch.setattr(model.decoder, "posterior", forbid_posterior)
    for stage, seed in enumerate([13017, 13018]):
        actual = model.generate(x, None, [stage, 89, 2, 3])["pop"]
        key = [seed, 89, 2, 3]
        z = np.random.default_rng([*key, 0]).standard_normal(
            (2, 5, 8), dtype=np.float32
        )
        expected = model.decoder.sample(
            model.encoder(x),
            torch.from_numpy(z),
            detection_rng=np.random.default_rng([*key, 1]),
            gamma_rng=np.random.default_rng([*key, 2]),
        )
        assert (
            actual.shape == x.shape
            and torch.isfinite(actual).all()
            and (actual >= 0).all()
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="latent"):
        model.generate(x, x, [1])
