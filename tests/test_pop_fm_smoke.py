"""Regression tests for the independent Pop-FM validation protocol."""

import json

import pytest
import torch

from src.nn.pop_fm.alpha.pop_autoencoder import PopAutoencoder
from src.nn.pop_fm.alpha.pop_restore import load_population
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.utils.config import save_effective_config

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
    prefix = m.reconstruct_from_population(x, 2, 2, noise=z[:, :2])
    torch.testing.assert_close(y[:, :2], prefix)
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


@pytest.mark.parametrize("method", ["pop", "raw", "nonlinear"])
def test_reload_from_run_without_training_cache(tmp_path, method):
    original = PopAutoencoder(7, SPEC, method).eval()
    cfg = {
        "cases": ["B1"],
        "seeds": [17],
        "methods": [method],
        "preprocess": {"expected_genes": 7},
        "model": SPEC,
    }
    save_effective_config(cfg, tmp_path / "config.yaml")
    weights = tmp_path / "best.pt"
    torch.save(original.state_dict(), weights)
    done = {"job": ["B1", 17, method], "fit": {"weights_sha256": checksum(weights)}}
    (tmp_path / "done.json").write_text(json.dumps(done))
    rng = torch.get_rng_state()
    restored = load_population(tmp_path)
    assert torch.equal(torch.get_rng_state(), rng)
    assert not restored.training and not any(p.requires_grad for p in restored.parameters())
    x, z = torch.rand(1, 5, 7), torch.randn(1, 3, 7)
    torch.testing.assert_close(restored.encode(x), original.encode(x))
    torch.testing.assert_close(
        restored.reconstruct_from_population(x, 3, 2, noise=z),
        original.reconstruct_from_population(x, 3, 2, noise=z),
    )
    weights.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Invalid Pop-FM run"):
        load_population(tmp_path)
