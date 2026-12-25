import numpy as np
import pytest

from src.evaluation import state_replogle as pd


def test_identity_and_target_coverage(tmp_path):
    _require()
    rng = np.random.default_rng(1)
    control = np.log1p(rng.poisson(2, size=(90, 32))).astype("f")
    groups = {}
    for i, k in enumerate("ABCD"):
        a = control.copy()
        a[:, : i * 3] += 3
        groups[k] = a
    genes = [f"g{j}" for j in range(32)]
    ref = pd._reference(control)
    real_de = pd._de(groups, ref, genes, 1)
    scores, official = pd.measure(
        groups, groups, control, genes, ref, real_de, 1, tmp_path
    )
    assert scores == pytest.approx(
        {"discrimination_score_l1": 1, "overlap_at_N": 1, "de_spearman_sig": 1}
    )
    assert official["overlap_at_N"] == 0.75


def _require():
    pytest.importorskip("cell_eval")
    from importlib.metadata import version

    if version("cell-eval") != "0.6.6" or version("pdex") != "0.1.26":
        pytest.skip("requires EXP_025 evaluation dependencies")


def test_wilcoxon_bh_matches_pdex():
    _require()
    from pdex import parallel_differential_expression

    rng = np.random.default_rng(53)
    control = rng.random((81, 19), dtype=np.float32)
    genes = [f"g{i}" for i in range(control.shape[1])]
    groups = {
        k: rng.random((n, 19), dtype=np.float32)
        for k, n in (("A", 4), ("B", 25), ("C", 128))
    }
    for block in (control, *groups.values()):
        block[:, :10] = np.round(block[:, :10] * 3)
        block[:, 0] = 0
    control[:, 1] = 0
    groups["A"][:, 2] = 0
    groups["B"][:, 7:] += 1
    official = parallel_differential_expression(
        adata=pd._adata(groups, control, genes),
        groupby_key="gene",
        reference="non-targeting",
        metric="wilcoxon",
        is_log1p=True,
        num_workers=1,
        as_polars=True,
    )
    fast = pd._de(groups, pd._reference(control), genes, 2)
    for key in ("target", "feature", "p_value", "fdr", "fold_change"):
        assert fast[key].dtype == official[key].dtype
        np.testing.assert_array_equal(fast[key].to_numpy(), official[key].to_numpy())
