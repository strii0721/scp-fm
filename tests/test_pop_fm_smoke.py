"""Regression tests for the independent Pop-FM validation protocol."""

import pytest
import torch

from src.nn.pop_autoencoder import PopAutoencoder

SPEC = {
    "num_centers": 3,
    "latent_dim": 12,
    "enc_hidden_dim": 16,
    "dec_model_dim": 16,
    "dec_layers": 1,
    "dec_heads": 2,
    "dec_param_mode": "v_skip",
}


@pytest.mark.parametrize("method", ["pop", "raw", "nonlinear"])
def test_population_and_velocity(method):
    torch.manual_seed(11)
    m = PopAutoencoder(7, SPEC, method)
    x = torch.rand(2, 9, 7)
    p = m.encode(x)
    assert p.shape == (2, 4, 12)
    torch.testing.assert_close(p[:, 0, 0], torch.ones(2))
    torch.testing.assert_close(p, m.encode(x[:, :3]) / 3 + m.encode(x[:, 3:]) * 2 / 3)
    if method == "pop":
        _, weights = m.encode(x, return_weights=True)
        torch.testing.assert_close(p[:, 1:, 0], weights.mean(1))
        _, v = m.encoder.compute_keys_and_values(x)
        torch.testing.assert_close(p[:, 0, 1:], v.mean(1))
        torch.testing.assert_close(p[:, 1:, 1:], weights.transpose(1, 2) @ v / 9)
    if method == "raw":
        torch.testing.assert_close(p.flatten(1)[:, 1:8], x.mean(1))
    dec, orth = m.losses(x, torch.Generator().manual_seed(8))
    (dec + orth).backward()
    assert m.decoder.velocity_gate.weight.grad.abs().sum() > 0
    assert all(
        torch.isfinite(param.grad).all() for param in m.parameters() if param.grad is not None
    )
    z = torch.randn(2, 4, 7)
    y = m.reconstruct_from_population(x, 4, 2, noise=z)
    assert y.min() >= 0
    torch.testing.assert_close(y, m.reconstruct_from_population(x, 4, 2, noise=z))


def test_parameter_counts_and_matched_decoder():
    from src.utils.config import load_config

    cfg = load_config("configs/experiments/exp_004.yaml")
    with torch.device("meta"):
        for method, expected in [("pop", 11322503), ("raw", 0), ("nonlinear", 11327951)]:
            model = PopAutoencoder(6836, cfg["model"], method)
            assert sum(p.numel() for p in model.encoder.parameters()) == expected
            assert sum(p.numel() for p in model.decoder.parameters()) == 17646800
    for method in ("pop", "raw", "nonlinear"):
        torch.manual_seed(17)
        state = PopAutoencoder(7, SPEC, method).decoder.state_dict()
        if method == "pop":
            initial = state
        else:
            for name, value in state.items():
                torch.testing.assert_close(value, initial[name], atol=0, rtol=0)
