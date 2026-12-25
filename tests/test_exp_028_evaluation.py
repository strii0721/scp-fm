import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.stats import ttest_ind

from src.evaluation.primeflow import (
    Distribution,
    aggregated,
    describe,
    energy_matrix,
    pca_fit,
    relative_rank,
    similarities,
)


def test_unequal_energy():
    rng = np.random.default_rng(178)
    pred = [rng.standard_normal((n, 12), dtype=np.float32) for n in [11, 33, 108]]
    ref = [rng.standard_normal((n, 12), dtype=np.float32) for n in [41, 9, 14]]

    def blocks(seq):
        return Distribution.build(torch.from_numpy(np.vstack(seq)), list(map(len, seq)))

    result = energy_matrix(blocks(pred), blocks(ref))

    def d(x, y):
        return np.maximum(cdist(x, y), 1e-4).mean()

    expected = [[d(x, y) - 0.5 * d(x, x) - 0.5 * d(y, y) for y in ref] for x in pred]
    np.testing.assert_allclose(result, expected, atol=0.00015)


def test_identical_population_matches_itself_among_unequal_candidates():
    rng = np.random.default_rng(8765)
    data = torch.from_numpy(rng.standard_normal((211, 5575), dtype=np.float32))
    ref = Distribution.build(data, [43, 67, 101])
    x = Distribution.build(
        torch.cat([data[:43], data[45:85], data[110:]]), [43, 40, 101]
    )
    mat = energy_matrix(x, ref)
    assert mat[0, 0] == mat[2, 2] == 0
    assert mat[1, 1] > 0


def test_sorted_genes_and_top_50():
    rng = np.random.default_rng(466)
    x = rng.exponential(size=(87, 109)).astype(np.float32)
    y = rng.exponential(size=(87, 109)).astype(np.float32)
    ctrl = rng.exponential(size=(143, 109)).astype(np.float32)
    gene_order = rng.permutation(x.shape[1])
    control = describe(torch.from_numpy(ctrl))

    def measure(z):
        return aggregated(torch.from_numpy(z), [len(z)], control, gene_order)

    pred, ref = measure(x), measure(y)
    expected_fc = np.log2(x.mean(0) + 0.1) - np.log2(ctrl.mean(0) + 0.1)
    np.testing.assert_allclose(pred[1][0], expected_fc, atol=2e-6)

    def genes(z):
        scores = (
            ttest_ind(z, ctrl, equal_var=False).statistic
            if len(z) == len(ctrl)
            else (z.mean(0) - ctrl.mean(0))
            / np.sqrt(z.var(0, ddof=1) + ctrl.var(0, ddof=1))
        )
        return set(np.argsort(abs(scores))[-50:])

    assert similarities(pred, ref)["recall_deg"][0, 0] == len(genes(x) & genes(y)) / 50
    np.testing.assert_allclose(
        similarities(pred, ref)["rmse"][0, 0],
        np.linalg.norm(x.mean(0) - y.mean(0)) / np.sqrt(x.shape[1]),
        atol=1e-6,
    )


def test_reference_columns_and_ties():
    a = np.array([[0.6, 0.9, 0.8], [0.4, 0.7, 0.5], [0.1, 0.2, 0.3]])
    np.testing.assert_array_equal(
        relative_rank(a, True, np.random.RandomState(2)), [0, 0.5, 1]
    )
    np.testing.assert_array_equal(
        relative_rank(a, False, np.random.RandomState(2)), [1, 0.5, 0]
    )
    a = np.ones((3, 3))
    assert np.array_equal(
        relative_rank(a, True, np.random.RandomState(4)),
        relative_rank(a, True, np.random.RandomState(4)),
    )


def test_projection_uses_only_reference_rows_and_hvgs():
    rng = np.random.default_rng(245)
    x = rng.normal(size=(100, 32)).astype(np.float32)
    rows = np.arange(0, len(x), 2)
    hvg = np.arange(5, 26)
    pc = pca_fit(x, rows, hvg, "cpu", 5)
    selected = x[np.ix_(rows, hvg)].astype(float)
    _, s, vh = np.linalg.svd(selected - selected.mean(0), full_matrices=False)
    np.testing.assert_allclose(pc["variance"], s[:5] ** 2 / (len(rows) - 1))
    np.testing.assert_allclose(abs(pc["basis"].T @ vh[:5].T), np.eye(5), atol=1e-6)
