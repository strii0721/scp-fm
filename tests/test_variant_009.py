import pytest
import torch

from src.nn.pop_fm.alpha.pop_autoencoder import PopAutoencoder
from src.nn.pop_fm.alpha.mlp.variant_009 import build, gaussian_mmd2


def test_signed_mmd_exact_median_per_input():
    # Both populations have an even number of pairs and distinct middle values.
    x = torch.tensor([[[0.0], [1.0], [3.0], [7.0]], [[1.0], [11.0], [25.0], [27.0]]])
    pred = (x + 0.3).requires_grad_()
    estimates = []
    for y, z in zip(x, pred, strict=True):
        yy = torch.pdist(y).square()
        factor = -0.5 / torch.quantile(yy, 0.5)
        estimates.append(
            (yy * factor).exp().mean()
            + (torch.pdist(z).square() * factor).exp().mean()
            - 2 * (torch.cdist(y, z).square() * factor).exp().mean()
        )
    result = gaussian_mmd2(pred, x)
    assert result < 0
    torch.testing.assert_close(result, torch.stack(estimates).mean())
    result.backward()
    assert pred.grad.isfinite().all() and pred.grad.abs().sum() > 0


def test_reuses_frozen_encoder_and_supervises_with_x(tmp_path):
    c = {
        "num_centers": 2,
        "latent_dim": 8,
        "enc_hidden_dim": 8,
        "dec_model_dim": 8,
        "dec_heads": 2,
        "dec_layers": 1,
    }
    cfg = {
        "model": c,
        "preprocess": {"expected_genes": 5},
        "variant": {
            "encoder_checkpoint": str(tmp_path / "seed_{seed}.pt"),
            "mlp": {"width": 8, "hidden": 12, "blocks": 2},
        },
    }
    checkpoint = tmp_path / "seed_17.pt"
    base = PopAutoencoder(5, c)
    torch.save(base.state_dict(), checkpoint)
    model = build(cfg, 17, "cpu", None).train()
    assert model.encoder_source == checkpoint
    x = torch.rand(2, 4, 5)
    assert not model.encoder.training and model.decoder.training
    torch.testing.assert_close(model.encoder(x), base.encoder(x))
    assert not any(p.requires_grad for p in model.encoder.parameters())
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(12))
    pred = model.generate(x, noise, [1])["pop"]
    assert pred.shape == x.shape and (pred >= 0).all()
    loss, orth = model.losses(x, torch.Generator().manual_seed(12))
    torch.testing.assert_close(loss, gaussian_mmd2(pred, x))
    assert orth == 0
    loss.backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert all(
        p.grad is not None and p.grad.isfinite().all()
        for p in model.decoder.parameters()
    )
    with pytest.raises(FileNotFoundError):
        build(cfg, 43, "cpu", None)
    with pytest.raises(ValueError, match="noise"):
        model.generate(x, None, [1])


def test_alpha_checkpoint_transfers_between_decoders():
    """The EXP_002 and EXP_019 encoder parameter layouts are identical."""
    from src.nn.pop_fm import alpha

    cfg = dict(num_centers=2, latent_dim=8, enc_hidden_dim=8,
               dec_model_dim=8, dec_heads=2, dec_layers=1)
    flow = alpha.PopAutoencoder(5, cfg).eval()
    direct = alpha.NormanPopulationMLP(5, cfg, dict(width=8, hidden=8, blocks=1)).eval()
    direct.encoder.load_state_dict(flow.encoder.state_dict(), strict=True)
    x = torch.arange(40, dtype=torch.float32).reshape(2, 4, 5) / 10
    with torch.no_grad():
        torch.testing.assert_close(direct.encoder(x), flow.encode(x), rtol=0, atol=0)
