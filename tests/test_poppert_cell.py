"""Check the optimized PopPert pipeline against unmodified cell-eval defaults."""

from importlib.metadata import version
from types import SimpleNamespace

import numpy as np
import pytest

from src.evaluation import poppert_cell as pc


@pytest.fixture(autouse=True)
def _dependencies():
    pytest.importorskip("cell_eval")
    if version("cell-eval") != "0.8.2" or version("pdex") != "0.3.0":
        pytest.skip("Requires EXP_029 evaluation dependencies")


def _sample():
    rng = np.random.default_rng(17)
    control = np.log1p(rng.poisson(1, (237, 343))).astype("f")
    control[:, 0] = 0
    control[:, 1] = 0
    real = {
        "B": control[:100].copy(),
        "A": control[100:179].copy(),
        "C": control.copy(),
    }
    pred = {k: control[:128].copy() for k in real}
    for groups in [real, pred]:
        groups["A"][:, 1:265] += rng.uniform(0.8, 2.4, 264)
        groups["B"][:, 2:38] += rng.uniform(0.8, 2.4, 36)
        groups["B"][:, 40] = 0
    genes = [f"g{i}" for i in range(control.shape[1])]
    return SimpleNamespace(data=SimpleNamespace(genes=genes)), pred, real, control


def test_observed_de_matches_pdex():
    from pdex import pdex

    pop, pred, real, control = _sample()
    genes = pop.data.genes
    ref = pc._reference(control)
    for groups in [real, pred]:
        direct = pdex(
            adata=pc._adata(groups, control, genes),
            groupby="target_gene",
            mode="ref",
            reference="non-targeting",
            epsilon=0.0,
            is_log1p=True,
            threads=1,
        )
        optimized = pc._de(groups, ref, genes, threads=2)
        for col in optimized.columns:
            np.testing.assert_array_equal(
                direct[col].to_numpy(), optimized[col].to_numpy()
            )


def test_six_scores_match_cell_eval(tmp_path, monkeypatch):
    from cell_eval import MetricsEvaluator, metrics_registry

    pop, pred, real, control = _sample()
    direct = MetricsEvaluator(
        adata_real=pc._adata(real, control, pop.data.genes),
        adata_pred=pc._adata(pred, control, pop.data.genes),
        control_pert="non-targeting",
        pert_col="target_gene",
        outdir=str(tmp_path / "official"),
        num_threads=1,
    )
    rows, _ = direct.compute(
        skip_metrics=[
            k for k in metrics_registry.list_metrics() if k not in pc.METRICS
        ],
        write_csv=False,
        break_on_error=True,
    )
    actual = pc.cell_scores(pop, pred, real, control, threads=2)
    assert set(actual) == set(real)
    assert actual["C"]["pr_auc"] is None
    assert actual["C"]["overlap_at_100"] == 0
    assert actual["A"]["overlap_at_100"] != actual["A"]["overlap_at_200"]
    for row in rows.iter_rows(named=True):
        values = actual[row["perturbation"]]
        assert tuple(values) == pc.METRICS
        for key, val in values.items():
            if row[key] is None or np.isnan(row[key]):
                assert val is None
            else:
                assert val == pytest.approx(row[key], abs=1e-6), key
    cache = pop._poppert_de
    pc.cell_scores(pop, real, real, control.copy(), threads=2)
    assert cache is pop._poppert_de
    head = control.copy()
    head[0, 0] = 1
    pc.cell_scores(pop, pred, real, head, threads=2)
    assert cache is not pop._poppert_de


@pytest.mark.parametrize(
    "bad", ["label", "control", "genes", "negative", "empty", "nan"]
)
def test_reject_invalid_inputs(bad):
    pop, pred, real, control = _sample()
    if bad == "label":
        pred.pop("A")
    elif bad == "genes":
        pop.data.genes[1] = pop.data.genes[0]
    elif bad == "negative":
        pred["B"][0, 0] = -1
    elif bad == "empty":
        pred["B"] = pred["B"][:0]
    elif bad == "control":
        control = control[:, 1:]
    else:
        pred["A"][0, 0] = np.nan
    with pytest.raises(ValueError):
        pc.cell_scores(pop, pred, real, control)
