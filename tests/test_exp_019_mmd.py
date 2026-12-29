"""EXP_019 loss comparison. Reference implementation: scDFM 8de47e7d."""

import pytest
import torch

from src.nn.pop_fm.alpha.mlp.variant_019 import build, scdfm_mmd2
from src.utils.config import load_config


def _reference(x, y):
    # Explicit per-population and per-kernel version of scDFM's calculation.
    n = len(y)
    mask = ~torch.eye(n, device=y.device, dtype=torch.bool)
    dyy = torch.cdist(y, y).square()
    median = torch.median(dyy[mask]).clamp_min(1e-12)
    values = []
    for scale in (0.5, 1, 2, 4):
        sigma = (scale * median).sqrt().item()
        beta = 1.0 / (2 * sigma**2 + 1e-12)
        xx = (-beta * torch.cdist(x, x).square()).exp()[mask].mean()
        yy = (-beta * dyy).exp()[mask].mean()
        xy = (-beta * torch.cdist(x, y).square()).exp().mean()
        values.append(xx + yy - 2 * xy)
    return torch.stack(values).mean()


@pytest.mark.parametrize("cells", [2, 3, 4, 48, 128])
def test_scdfm_values_and_gradients(cells):
    rng = torch.Generator().manual_seed(53)
    x = torch.randn(3, cells, 7, generator=rng, requires_grad=True)
    y = torch.randn(3, cells, 7, generator=rng)
    y[1] *= 5
    y[2].zero_()
    actual = scdfm_mmd2(x, y, torch.tensor([0.5, 1, 2, 4]))
    expected = torch.stack([_reference(a, b) for a, b in zip(x, y, strict=True)]).mean()
    torch.testing.assert_close(actual, expected)
    (grad,) = torch.autograd.grad(actual, x)
    (reference_grad,) = torch.autograd.grad(expected, x)
    torch.testing.assert_close(grad, reference_grad)


def test_identical_groups_can_have_negative_unbiased_estimate():
    x = torch.arange(4.0).view(1, 4, 1)
    assert scdfm_mmd2(x, x, torch.tensor([0.5, 1, 2, 4])) < 0


def test_paired_experiments():
    single = load_config("configs/experiments/exp_019.yaml")
    multi = load_config("configs/experiments/exp_019_mk_mmd.yaml")
    assert multi["runtime"]["exp_name"] == "exp_019/mk_mmd"
    assert multi["variant"]["scdfm_mmd_scales"] == [0.5, 1, 2, 4]
    for cfg in (single, multi):
        cfg["model"].update(num_centers=2, latent_dim=8, enc_hidden_dim=8)
        cfg["variant"]["mlp"].update(width=8, hidden=16)
    torch.manual_seed(17)
    model = build(multi, 6, "cpu")
    torch.manual_seed(17)
    baseline = build(single, 6, "cpu")
    torch.testing.assert_close(model.state_dict(), baseline.state_dict())
    x = torch.rand(3, 8, 6)
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(12))
    pred = model(x, noise)
    expected = torch.stack(
        [_reference(a, b) for a, b in zip(pred, x, strict=True)]
    ).mean()
    actual, orth = model.losses(x, torch.Generator().manual_seed(12))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(orth, baseline.encoder.orthogonality_loss())
    actual.backward()
    for module in (model.encoder, model.decoder):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert all(g.isfinite().all() for g in grads)
        assert sum(g.abs().sum() for g in grads) > 0
    del multi["variant"]["scdfm_mmd_scales"]
    multi["runtime"]["exp_name"] = single["runtime"]["exp_name"]
    assert multi == single
