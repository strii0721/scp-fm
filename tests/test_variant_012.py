import numpy as np
import pytest
import torch
from torch.nn import functional as F

from src.nn.pop_autoencoder import PopAutoencoder
from src.nn.variant_012 import build


def tiny():
    return {
        "model": {
            "num_centers": 2,
            "latent_dim": 8,
            "enc_hidden_dim": 8,
            "dec_model_dim": 8,
            "dec_heads": 2,
            "dec_layers": 1,
            "dec_param_mode": "v_skip",
        },
        "preprocess": {"expected_genes": 6},
        "generation": {"method": "heun", "steps": 30},
        "variant": {"gate_seeds": [12017, 12018]},
    }


def test_same_velocity_and_auxiliary_supervision():
    cfg = tiny()
    torch.manual_seed(17)
    base = PopAutoencoder(6, cfg["model"])
    torch.manual_seed(17)
    model = build(cfg, 17, "cpu", None)
    x = torch.randint(0, 3, (2, 5, 6)).float()
    for key, value in base.state_dict().items():
        torch.testing.assert_close(model.state_dict()[key], value)
    with torch.no_grad():
        gen = torch.Generator().manual_seed(15)
        start = torch.randn(x.shape, generator=gen)
        u = torch.rand(x.shape[:2], generator=gen)
        state = (1 - u[..., None]) * start + u[..., None] * x
        hidden = []
        handle = base.decoder.out_norm.register_forward_hook(
            lambda m, args, h: hidden.append(h)
        )
        speed = base.decoder(state, u, base.encoder(x))
        handle.remove()
        logits = model.decoder.detection_head(hidden[0])
        amount = F.softplus(model.decoder.expression_head(hidden[0]))
        detected = (x > 0).float()
        expected = F.mse_loss(speed, x - start) + F.binary_cross_entropy_with_logits(
            logits, detected
        )
        expected += ((x - amount).square() * detected).mean()
    gen2 = torch.Generator().manual_seed(15)
    actual, orth = model.losses(x, gen2)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(orth, base.encoder.orthogonality_loss())
    torch.testing.assert_close(gen2.get_state(), gen.get_state())
    (actual + orth).backward()
    for layer in [
        model.encoder.key_mlp.net[0],
        model.decoder.detection_head,
        model.decoder.expression_head,
        model.decoder.velocity_gate,
    ]:
        assert layer.weight.grad.abs().sum() > 0


def test_gate_replaces_thirtieth_step_and_uses_an_independent_stream():
    cfg = tiny()
    model = build(cfg, 17, "cpu", None).eval()
    x = torch.randn(2, 5, 6)
    noise = torch.randn_like(x)
    torch.nn.init.zeros_(model.decoder.detection_head.weight)
    torch.nn.init.zeros_(model.decoder.detection_head.bias)
    times = []
    handle = model.decoder.time_mlp.register_forward_pre_hook(
        lambda m, args: times.append(args[0])
    )
    actual = model.generate(x, noise, [1, 17, 4])["pop"]
    handle.remove()
    assert len(times) == 59
    # First time embedding coordinate is sin(u) for the unscaled first frequency.
    torch.testing.assert_close(times[-1][..., 0], torch.full((2, 5), 29 / 30).sin())
    for stage, seed in enumerate([12017, 12018]):
        uniforms = np.random.default_rng([seed, 17, 4]).random(
            x.shape, dtype=np.float32
        )
        result = model.generate(x, noise, [stage, 17, 4])["pop"]
        torch.testing.assert_close(result > 0, torch.from_numpy(uniforms < 0.5))
        if stage == 1:
            torch.testing.assert_close(actual, result)
    with pytest.raises(ValueError, match="noise"):
        model.generate(x, None, [1])
