"""Independent checks of the signed, all-gene Gaussian MMD² U-statistic."""

import numpy as np
import pytest

from src.data.pop_fm.pop_dataset import sample_pair
from src.evaluation import ReconstructionEvaluator
from src.evaluation.pop_fm.metrics.pop_mmd import fit_bandwidths, mmd2, reference_mmd2
from src.evaluation.pop_fm.pop_fm_eval import score_row
from src.evaluation.pop_fm.pop_reference import reference_positions, threshold
from src.evaluation.pop_fm.reports.reconstruction_report import round_means


def direct(u, v, bandwidths):
    """Literal sums over distinct indices within batches and all pairs across them."""

    def kernel(a, b):
        d2 = np.square(a.astype(float) - b).sum()
        return np.mean([np.exp(-d2 / (2 * sigma**2)) for sigma in bandwidths])

    def within(batch):
        return np.mean(
            [kernel(x, y) for i, x in enumerate(batch) for j, y in enumerate(batch) if i != j]
        )

    return within(u) + within(v) - 2 * np.mean([kernel(x, y) for x in u for y in v])


def test_unbiased_kernel_keeps_duplicate_cells_and_negative_rounds():
    # Two equal vectors at distinct indices must still contribute to the within term.
    u = np.array([[[0, 1], [0, 1], [3, 2]], [[0, 1], [0, 1], [0, 1]]], dtype=np.float32)
    v = np.array([u[0], u[1] + 2])
    sigmas = [0.3, 1.1, 4.0]
    expected = [direct(a, b, sigmas) for a, b in zip(u, v, strict=True)]
    assert expected[0] < 0 < expected[1]
    for lhs, rhs in ((u, v), (v, u)):
        np.testing.assert_allclose(mmd2(lhs, rhs, sigmas), expected, atol=1e-12)
    scores = ReconstructionEvaluator.score(
        u, y=v, stats={"mmd_bandwidths": sigmas}, metrics=["mmd2"]
    )
    assert set(scores) == {"generated_holdout_mmd2"}
    assert score_row(scores, 0)["generated_holdout_mmd2"] == pytest.approx(expected[0])


def test_training_pairs_fix_bandwidths_independently_of_other_cells():
    x = np.random.default_rng(463).normal(size=(30, 8)).astype(np.float32)
    train = [np.array([11, 5, 12, 14]), np.array([2, 6, 4])]
    rows = np.sort(np.concatenate(train))
    scales = np.array([0.5, 1, 2])
    order = np.random.default_rng(54).permutation(rows)
    # A trailing unpaired cell is omitted when the training set has odd size.
    a, b = x[order[:-1].reshape(-1, 2)].astype(float).transpose(1, 0, 2)
    expected = scales * np.median(np.linalg.norm(a - b, axis=1))
    fitted = fit_bandwidths(x, train, seed=54, scales=scales)
    np.testing.assert_allclose(fitted, expected, rtol=1e-12)
    x[np.setdiff1d(np.arange(len(x)), rows)] = np.nan
    np.testing.assert_array_equal(fit_bandwidths(x, train, seed=54, scales=scales), fitted)
    with pytest.raises(ValueError):
        fit_bandwidths(x, [rows, rows[:1]], seed=54, scales=scales)


@pytest.mark.parametrize("count", [25, 5000])  # Full kernel cache and bounded blocks.
def test_shared_references_use_same_kernel_on_all_draws_without_pca(count):
    x = np.random.default_rng(72).normal(size=(count, 7)).astype(np.float32)
    pools = np.arange(count // 2)[::-1], np.arange(count // 2, count)[::-1]
    ids = sample_pair(pools, 4, 2, [21])
    positions = reference_positions(pools, ids, 5, [80])
    bandwidths = [1.3, 3.2, 4.8]
    draws = np.concatenate([pools[s][positions[:, :, s]] for s in range(2)], axis=2)
    expected = np.array(
        [[direct(x[c], x[ids[1, r]], bandwidths) for c in row] for r, row in enumerate(draws)]
    )
    for size in (1, 3, 10):
        refs = reference_mmd2(x, pools, ids, positions, bandwidths, size)
        np.testing.assert_allclose(refs, expected[..., None], atol=1e-12)
    cfg = {"evaluation": {"reference": {"batch_size": 3, "quantile": 0.8, "repeats": 5}}}
    evaluator = ReconstructionEvaluator(cfg)
    result = evaluator.evaluate_condition(
        x[ids[0]], x, pools, ids, {"mmd_bandwidths": bandwidths}, stream=[80], metrics=["mmd2"]
    )
    assert set(result) == {"mmd2"}
    assert result["mmd2"]["tau"] == pytest.approx(np.sort(expected.mean(axis=0))[3])


@pytest.mark.parametrize("widths", [[], [0], [-0.5], [1, np.nan], [np.inf]])
def test_reject_invalid_bandwidths(widths):
    x = np.zeros((1, 2, 3))
    with pytest.raises(ValueError):
        mmd2(x, x, widths)


def test_mmd_requires_distinct_indices_and_fixed_bandwidths():
    x = np.zeros((1, 2, 3))
    with pytest.raises(ValueError):
        mmd2(x[:, :1], x[:, :1], [1.0])
    with pytest.raises(ValueError):
        ReconstructionEvaluator.score(x, y=x, stats={}, metrics=["mmd2"])


def test_signed_rounds_are_specific_to_mmd():
    model = np.array([[-0.5], [0.125]])
    refs = np.array([[[-0.25], [-0.625]], [[-0.125], [0.125]]])
    a, b = round_means("mmd2", model, refs, 2)
    assert threshold(a, b, 0.95, metric="mmd2")["tau"] == -0.1875
    with pytest.raises(ValueError):
        round_means("w2", model, refs, 2)
    with pytest.raises(ValueError):
        threshold(a, b, 0.95, metric="sw2")
    with pytest.raises(FloatingPointError):
        score_row({"generated_holdout_w2": model[:, 0]}, 0)
    with pytest.raises(FloatingPointError):
        score_row({"generated_holdout_mmd2": [np.nan]}, 0)
