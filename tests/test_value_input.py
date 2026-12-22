"""Check that EXP_010 changes only the input to the encoder's value branch."""

import json

import pytest
import torch

from src.nn.pop_autoencoder import PopAutoencoder
from src.nn.pop_restore import load_population
from src.preprocess.pop_fm_preprocess import checksum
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


def make_model(**options):
    torch.manual_seed(17)
    return PopAutoencoder(7, {**SPEC, **options})


@pytest.mark.parametrize("fourier", [False, True])
def test_value_input_and_unchanged_initialization(fourier):
    opts = {"use_fourier_features": fourier, "fourier_dim": 8}
    baseline = make_model(**opts)
    bypass = make_model(**opts, normalize_value_input=False)
    torch.testing.assert_close(baseline.state_dict(), bypass.state_dict(), rtol=0, atol=0)
    x = torch.rand(2, 5, 7)
    norm = baseline.encoder.input_norm(x)
    keys = baseline.encoder.key_norm(baseline.encoder.key_mlp(norm))
    weights = baseline.encoder.compute_kernel_weights(keys)
    for model, value_input in ((baseline, norm), (bypass, x)):
        enc = model.encoder
        if fourier:
            angles = 2 * torch.pi * (value_input @ enc.fourier_proj)
            value_input = torch.cat([value_input, angles.sin(), angles.cos()], dim=-1)
        values = enc.value_mlp(value_input)
        torch.testing.assert_close(enc.compute_keys_and_values(x), (keys, values))
        ones = torch.ones_like(x[..., :1])
        w = torch.cat([ones, weights], dim=2)
        v = torch.cat([ones, values], dim=2)
        torch.testing.assert_close(model.encode(x), w.transpose(1, 2) @ v / x.size(1))


def test_value_bypass_preserves_joint_training():
    model = make_model(normalize_value_input=False)
    x = torch.rand(2, 5, 7)
    enc = model.encoder
    _, values = enc.compute_keys_and_values(x)
    values.sum().backward()
    assert all(p.grad is None for p in enc.input_norm.parameters())

    model.zero_grad(set_to_none=True)
    flow, _ = model.losses(x, torch.Generator().manual_seed(43))
    flow.backward()
    for module in (enc.input_norm, enc.key_mlp, enc.key_norm, enc.value_mlp, model.decoder):
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
            for p in module.parameters()
        )


def test_reload_value_bypass(tmp_path):
    model = make_model(normalize_value_input=False).eval()
    cfg = {
        "cases": ["B1"],
        "seeds": [17],
        "methods": ["pop"],
        "preprocess": {"expected_genes": 7},
        "model": {**SPEC, "normalize_value_input": False},
    }
    save_effective_config(cfg, tmp_path / "config.yaml")
    weights = tmp_path / "best.pt"
    torch.save(model.state_dict(), weights)
    done = {"job": ["B1", 17, "pop"], "fit": {"weights_sha256": checksum(weights)}}
    (tmp_path / "done.json").write_text(json.dumps(done))
    restored = load_population(tmp_path)
    x, z = torch.rand(2, 5, 7), torch.randn(2, 3, 7)
    torch.testing.assert_close(restored.encode(x), model.encode(x))
    torch.testing.assert_close(
        restored.reconstruct_from_population(x, 3, 2, noise=z),
        model.reconstruct_from_population(x, 3, 2, noise=z),
    )


def test_reject_quoted_boolean():
    with pytest.raises(TypeError, match="normalize_value_input"):
        make_model(normalize_value_input="false")
