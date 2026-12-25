import numpy as np
import pytest
import torch
from src.nn.population_loss import encode, masked_mmd
from src.nn.variant_009 import gaussian_mmd2
from src.nn.variant_019 import scdfm_mmd2, build
from src.data.registered import select, validation_plan


@pytest.mark.parametrize("multi", [True, False])
def test_exact_small_populations(multi):
    torch.manual_seed(132)
    scales = torch.tensor([0.5, 1.0, 2.0, 4.0]) if multi else None
    counts = [2, 3, 4, 5, 8, 13, 30, 37]
    x = torch.rand(len(counts), 37, 16)
    y = torch.rand_like(x, requires_grad=True)
    mask = torch.arange(37)[None, :] < torch.tensor(counts)[:, None]
    loss = masked_mmd(y, x, mask, scales)

    def criterion(i, n):
        a, b = y[i : i + 1, :n], x[i : i + 1, :n]
        return gaussian_mmd2(a, b) if not multi else scdfm_mmd2(a, b, scales)

    ref = torch.stack([criterion(i, n) for i, n in enumerate(counts)]).mean()
    torch.testing.assert_close(loss, ref, atol=1e-6, rtol=1e-5)
    (g1,) = torch.autograd.grad(loss, y)
    (g2,) = torch.autograd.grad(ref, y)
    torch.testing.assert_close(g1, g2, atol=5e-7, rtol=1e-5)
    assert not g1[~mask].any()


def test_empirical_means_exclude_padding():
    cfg = {
        "variant": {"mlp": {"width": 16, "hidden": 8, "blocks": 1}},
        "model": {
            "num_centers": 4,
            "latent_dim": 8,
            "enc_hidden_dim": 16,
            "enc_layers": 2,
            "use_fourier_features": False,
            "normalize_keys": False,
        },
    }
    m = build(cfg, 19, torch.device("cpu"))
    x = torch.rand(3, 10, 19)
    mask = torch.arange(10)[None, :] < torch.tensor([3, 6, 10])[:, None]
    ref = torch.cat([m.encoder(x[i : i + 1, :n]) for i, n in enumerate([3, 6, 10])])
    z = encode(m.encoder, x, mask)
    torch.testing.assert_close(z, ref)
    assert m.decoder(z, torch.randn(3, 128, 19)).size() == (3, 128, 19)


def test_preserve_the_original_sample():
    rows = np.arange(10)
    np.testing.assert_array_equal(select(rows, 128, [17, 0]), rows)
    groups = [rows, np.arange(1000)]
    a = validation_plan(groups, 128, {"validation_seed": 12, "validation_batches": 12})
    assert a.shape == (12, 2, 128)
    assert np.all(a[:, 0, 10:] == -1)
    assert all(len(set(x)) == 128 for x in a[:, 1])
