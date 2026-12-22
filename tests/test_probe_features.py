"""Verify the frozen-feature shortcut independently of the training code."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.data.probe_features import ProbeFeatures, PseudobulkFeatures
from src.nn.pop_encoder import PopulationEncoder


@pytest.fixture
def synthetic():
    # Nonconsecutive row IDs, with unselected genes and held-out rows.
    x = np.random.default_rng(5).random((18, 9), dtype=np.float32)
    x[[0, 1, 5, 6], 7] = 0.1
    x[[2, 4, 9, 13], 3] = 0
    x[[10, 8, 14, 12]] = 0.1
    line = SimpleNamespace(
        x=x,
        train=[np.array([1, 6, 0, 5]), np.array([13, 2, 4, 9])],
        validation=[np.array([14, 8, 10, 12])],
    )
    ids = torch.as_tensor(np.stack(line.train + line.validation))
    selected = np.array([7, 3, 1, 5, 8])
    encoder = PopulationEncoder(9, 3, 8, 16)
    return line, ids, selected, encoder


@pytest.mark.parametrize("chunk", [1, 5, 128])
def test_frozen_population_matches_direct_encoder_and_can_train_a_head(
    synthetic, chunk
):
    line, ids, selected, encoder = synthetic
    cache = ProbeFeatures(line, encoder, selected, torch.device("cpu"), chunk)
    expected = encoder(torch.from_numpy(line.x[ids.numpy()]))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        pop, target, valid = cache.batch(ids)
        second = cache.population(ids)
    torch.testing.assert_close(pop, expected)
    torch.testing.assert_close(pop, second, rtol=0, atol=0)
    assert pop.dtype == target.dtype == torch.float32
    assert valid.dtype == torch.bool
    assert not pop.requires_grad and not target.requires_grad
    assert not encoder.training and all(
        not p.requires_grad for p in encoder.parameters()
    )
    head = torch.nn.Linear(pop[0].numel(), target.shape[-1])
    (head(pop.flatten(1)) - target).square()[valid].mean().backward()
    assert head.weight.grad is not None and torch.isfinite(head.weight.grad).all()


def test_correlations_follow_gene_order_and_mask_constants_per_draw(synthetic):
    line, ids, selected, encoder = synthetic
    probe = ProbeFeatures(line, encoder, selected, torch.device("cpu"), 5)
    _, y, mask = probe.batch(ids)
    assert mask.sum(dim=1).tolist() == [6, 6, 0]
    assert torch.isfinite(y).all()
    assert (y[~mask] == 0).all()
    for rows, target, valid in zip(ids.numpy(), y, mask, strict=True):
        genes = line.x[rows][:, selected].astype(np.float64)
        i, j = np.triu_indices(len(selected), 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(genes.T)[i, j]
        np.testing.assert_array_equal(valid.numpy(), np.isfinite(corr))
        np.testing.assert_allclose(
            target[valid].numpy(), corr[valid.numpy()], atol=3e-7
        )


@pytest.mark.parametrize("pseudobulk", [False, True])
def test_held_out_rows_not_read_or_addressable(synthetic, pseudobulk):
    line, ids, selected, encoder = synthetic
    matrix = line.x
    seen = []

    class ReadLog:
        shape = matrix.shape

        def __len__(self):
            return len(matrix)

        def __getitem__(self, index):
            assert len(index) <= 5
            seen.extend(index)
            return matrix[index]

    line.x = ReadLog()
    if pseudobulk:
        probe = PseudobulkFeatures(line, selected, torch.device("cpu"), 5)
    else:
        probe = ProbeFeatures(line, encoder, selected, torch.device("cpu"), 5)
    assert sorted(seen) == sorted(ids.flatten().tolist())
    for row in [-1, 3, 17, 18]:
        with pytest.raises((IndexError, RuntimeError)):
            probe.batch(torch.tensor([[0, row]]))


def test_200_gene_pair_count_and_zero_variance(synthetic):
    line, ids, _, _ = synthetic
    line.x = np.zeros((len(line.x), 200), dtype=np.float32)
    cache = ProbeFeatures(
        line, PopulationEncoder(200, 3, 8, 16), np.arange(200), torch.device("cpu"), 8
    )
    _, target, valid = cache.batch(ids)
    assert target.shape == valid.shape == (3, 19900)
    assert not valid.any() and not target.any()


@pytest.mark.parametrize("chunk", [1, 5, 128])
def test_pseudobulk_uses_all_genes_but_shares_single_cell_targets(synthetic, chunk):
    line, ids, selected, encoder = synthetic
    device = torch.device("cpu")
    probe = ProbeFeatures(line, encoder, selected, device, chunk)
    control = PseudobulkFeatures(line, selected, device, chunk)
    expected = torch.from_numpy(line.x[ids.numpy()]).mean(dim=1)
    _, expected_target, expected_mask = probe.batch(ids)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        means, target, valid = control.batch(ids)
        inputs = control.population(ids)
    assert means.shape == (len(ids), line.x.shape[1])
    assert not means.requires_grad
    torch.testing.assert_close(means, expected, rtol=0, atol=0)
    torch.testing.assert_close(inputs, expected, rtol=0, atol=0)
    torch.testing.assert_close(target, expected_target, rtol=0, atol=0)
    torch.testing.assert_close(valid, expected_mask)
