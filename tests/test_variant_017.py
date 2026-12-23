"""Synthetic likelihood and sampling checks for EXP_017."""

import json

import numpy as np
import pytest
import torch
from torch.distributions import NegativeBinomial, Normal, kl_divergence

from src.cli.preprocess import digest
from src.data.refine_counts import load_counts, verify_counts
from src.nn.pop_nb import CountCellVAE, count_nll
from src.nn.variant_017 import build
from src.preprocess.pop_fm_preprocess import checksum
from src.preprocess.transforms import cp10k_log1p


@pytest.fixture
def decoder():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        return CountCellVAE(
            3,
            {"num_centers": 2, "latent_dim": 6, "dec_model_dim": 8, "dec_heads": 2},
        )


@pytest.fixture
def batch():
    counts = torch.tensor([[[3, 0, 1, 6], [0, 0, 0, 1], [5, 4, 1, 0]]])
    x = (counts[..., :-1] * 10000 / counts.sum(-1, keepdim=True)).log1p()
    p = torch.linspace(-1, 1, 18).reshape(1, 3, 6).requires_grad_()
    return x, counts, p


def test_uses_observed_depth_and_normalizes_all_terms_by_d(decoder, batch):
    x, counts, p = batch
    mu, sigma = decoder.posterior(x, p)
    eps = torch.randn(mu.shape, generator=torch.Generator().manual_seed(45))
    logits, log_theta, location, scale = decoder.decode(mu + sigma * eps, p)
    depth = counts.sum(dim=-1).float()
    torch.testing.assert_close(location, torch.full_like(depth, np.log(4)))
    torch.testing.assert_close(scale, torch.ones_like(scale))
    mean = depth.unsqueeze(-1) * logits.softmax(dim=-1)
    dist = NegativeBinomial(log_theta.exp(), logits=mean.log() - log_theta)
    joint = (
        dist.log_prob(counts).sum()
        + Normal(location, scale).log_prob(depth.log()).sum()
    )
    nll, kl = decoder.loss_components(
        x, p, torch.Generator().manual_seed(45), counts=counts
    )
    prior = Normal(torch.zeros_like(mu), torch.ones_like(sigma))
    torch.testing.assert_close(nll, -joint / counts.numel())
    torch.testing.assert_close(
        kl, kl_divergence(Normal(mu, sigma), prior).sum() / counts.numel()
    )
    (nll + kl).backward()
    for param in (p, *decoder.parameters()):
        assert param.grad is not None and torch.isfinite(param.grad).all()
    for layer in (
        decoder.cell_in,
        decoder.share_head,
        decoder.dispersion_head,
        decoder.depth_head,
    ):
        assert layer.weight.grad.abs().sum() > 0
    assert p.grad.abs().sum() > 0


def test_nll_stable_for_extreme_shares_and_large_other_column():
    counts = torch.tensor([[[0, 1, 50000]]])
    logits = torch.tensor([[[-200.0, -150.0, 0.0]]], requires_grad=True)
    log_theta = torch.zeros_like(logits, requires_grad=True)
    location = counts.sum(dim=-1).float().log()
    scale = torch.ones_like(location)
    value = count_nll(counts, logits, log_theta, location, scale)
    value.backward()
    assert torch.isfinite(value) and value > 0
    assert torch.isfinite(logits.grad).all() and torch.isfinite(log_theta.grad).all()
    assert logits.grad[0, 0, 1] < 0


def test_autocast_replays_validation_noise_and_preserves_gradients(decoder, batch):
    x, counts, p = batch
    with torch.autocast("cpu", dtype=torch.bfloat16):
        first, second = [
            decoder.loss_components(
                x, p, torch.Generator().manual_seed(73), counts=counts
            )
            for _ in range(2)
        ]
    assert all(t.dtype == torch.float32 and torch.isfinite(t) for t in first)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    sum(first).backward()
    assert all(torch.isfinite(v.grad).all() for v in decoder.parameters())
    with pytest.raises(ValueError, match="non-shared"):
        decoder.loss_components(x, p, torch.Generator(), counts=counts[..., :-1])


def test_prior_generates_matched_draws_and_unrounded_means(decoder, monkeypatch):
    def fail(*args):
        raise AssertionError("Prior generation must not use the cell posterior")

    monkeypatch.setattr(decoder, "posterior", fail)
    p = torch.ones(2, 3, 6)
    z = torch.randn(2, 32, 8, generator=torch.Generator().manual_seed(55))
    with torch.no_grad():
        logits, log_theta, location, scale = decoder.decode(z, p)
        share = logits.double().softmax(-1)
        z_depth = torch.randn(
            location.shape,
            dtype=torch.float64,
            generator=torch.Generator().manual_seed(6),
        )
        depth = torch.exp(location + scale * z_depth)
        mean = share * depth[..., None]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            draws = NegativeBinomial(
                log_theta.double().exp(), logits=mean.log() - log_theta
            ).sample()
    assert (draws.sum(axis=-1) == 0).any()
    assert (draws[..., -1] > 0).any()
    sampled, expected = decoder.sample_pair(
        p,
        z,
        depth_rng=torch.Generator().manual_seed(6),
        count_rng=torch.Generator().manual_seed(7),
    )
    assert sampled.shape == expected.shape == (2, 32, 3)
    denominator = draws.sum(-1, keepdim=True).clamp_min(1)
    torch.testing.assert_close(
        sampled, torch.log1p(10000 * draws[..., :-1] / denominator).float()
    )
    torch.testing.assert_close(expected, torch.log1p(10000 * share[..., :-1]).float())
    rng = torch.Generator().manual_seed(32)
    with pytest.raises(ValueError, match="independent"):
        decoder.sample_pair(p, z, depth_rng=rng, count_rng=rng)


def test_large_aggregate_column_matches_double_precision_reference():
    counts = torch.tensor([[[0, 1, 100_000]]])
    logits = torch.tensor([[[-10.0, 0.0, 11.0]]])
    log_theta = torch.tensor([[[0.0, 0.0, 4.5]]])
    location = counts.sum(-1).float().log()
    scale = torch.ones_like(location)
    actual = count_nll(counts, logits, log_theta, location, scale)
    depth = counts.double().sum(-1)
    mean = depth.unsqueeze(-1) * logits.double().softmax(-1)
    nb = NegativeBinomial(log_theta.double().exp(), logits=mean.log() - log_theta)
    ref = nb.log_prob(counts.double()).sum()
    ref += Normal(location.double(), scale.double()).log_prob(depth.log()).sum()
    torch.testing.assert_close(actual, (-ref / counts.numel()).float())


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="Requires CUDA"
            ),
        ),
    ],
)
def test_count_model_replays_stream_and_backpropagates(batch, device):
    cfg = {
        "preprocess": {"expected_genes": 3},
        "model": {
            "num_centers": 2,
            "latent_dim": 6,
            "dec_model_dim": 8,
            "dec_heads": 2,
            "enc_hidden_dim": 16,
            "enc_layers": 2,
        },
        "variant": {"monitor_seed": 17017, "test_seed": 17018},
    }
    model = build(cfg, 17, device, None)
    x, counts, _ = batch
    x = x.to(device)
    with pytest.raises(ValueError, match="raw counts"):
        model.losses(x, torch.Generator(device=device))
    dec, orth = model.losses(
        x, torch.Generator(device=device).manual_seed(1), counts.to(device)
    )
    assert dec.ndim == orth.ndim == 0
    (dec + 0.1 * orth).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    model.eval()
    state = torch.random.get_rng_state()
    first = model.generate(x, None, [1, 17, 1])
    second = model.generate(x, None, [1, 17, 1])
    assert set(first) == {"pop", "mean"}
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    torch.testing.assert_close(torch.random.get_rng_state(), state)
    for stream in [[1, 17, 2], [1, 43, 1], [0, 17, 1]]:
        assert not torch.equal(first["mean"], model.generate(x, None, stream)["mean"])
    with pytest.raises(ValueError, match="random stream"):
        model.generate(x, x, [1, 17, 1])


def small_cache(root, dtype):
    directory = root / "counts"
    directory.mkdir()
    counts = np.array([[1, 2, 0, 2], [9, 0, 2, 1], [2, 0, 0, 8]], dtype=dtype)
    np.save(directory / "abc.npy", counts)
    np.save(root / "abc.npy", cp10k_log1p(counts)[:, :-1])
    item = {
        "name": "abc",
        "shape": [3, 4],
        "dtype": counts.dtype.name,
        "empty_cells": 0,
        "sha256": checksum(directory / "abc.npy"),
    }
    index = {"version": 1, "data_id": "old", "datasets": [item]}
    index["counts_id"] = digest(index)
    (directory / "counts.json").write_text(json.dumps(index))
    entry = {
        "name": "abc",
        "empty_cells": 0,
        "sha256": checksum(root / "abc.npy"),
        "original_shape": [3, 6],
    }
    cfg = {
        "variant": {"counts_id": index["counts_id"]},
        "preprocess": {
            "output_root": str(root),
            "expected_genes": 3,
            "chunk_size": 2,
            "cp10k_target_sum": 10000.0,
        },
    }
    return counts, cfg, entry


@pytest.mark.parametrize("dtype", [np.uint16, np.int32])
def test_raw_count_cache_preserves_order_and_rejects_corruption(tmp_path, dtype):
    raw, cfg, entry = small_cache(tmp_path, dtype)
    assert verify_counts(cfg, entry) == cfg["variant"]["counts_id"]
    matrix = load_counts(cfg, entry)
    assert isinstance(matrix, np.memmap) and not matrix.flags.writeable
    np.testing.assert_array_equal(matrix, raw)
    with pytest.raises(ValueError, match="metadata"):
        load_counts(cfg, {**entry, "original_shape": [4, 6]})
    np.save(tmp_path / "abc.npy", cp10k_log1p(raw[::-1])[:, :-1])
    with pytest.raises(ValueError, match="Changed"):
        verify_counts(cfg, entry)
    with pytest.raises(ValueError, match="mismatch"):
        verify_counts(cfg, {**entry, "sha256": checksum(tmp_path / "abc.npy")})
    cfg["variant"]["counts_id"] = "changed"
    with pytest.raises(ValueError, match="Incompatible"):
        load_counts(cfg, entry)
