"""Check PerturbDiff scores and compare the optimized DE step to pdex."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.evaluation import perturbdiff as pd


def _population():
    rng = np.random.default_rng(17)
    controls = np.log1p(rng.poisson(1, size=(80, 12))).astype("f")
    offsets = [len(controls)]
    cells = [controls]
    test = {}
    for k, n, changed in (("A", 40, 2), ("B", 65, 4), ("C", 80, 0)):
        group = controls[:n].copy()
        group[:, :changed] += np.arange(1, changed + 1, dtype="f")
        test[k] = np.arange(offsets[-1], offsets[-1] + n)
        offsets.append(offsets[-1] + n)
        cells.append(group)
    data = SimpleNamespace(
        x=np.concatenate(cells),
        test=test,
        control=np.arange(len(controls)),
        genes=["A", "B", "C", *[f"g{j}" for j in range(9)]],
    )
    return SimpleNamespace(data=data, inputs=[test], cells=128)


def test_weight_observed_sizes_before_control():
    real = {"A": np.array([[1, 1, 2]]), "B": np.array([[1, 4, 5]] * 3)}
    pred = {"A": np.array([[3, 0, 3]] * 2), "B": np.array([[0, 2, 5]] * 2)}
    obs = np.array([1, 3.25, 4.25])
    fit = np.array([0.75, 1.5, 4.5])
    expected = 1 - np.sum((obs - fit) ** 2) / np.sum((obs - obs.mean()) ** 2)
    assert pd._weighted_r2(pred, real) == pytest.approx(expected)


@pytest.mark.parametrize("bad", ["keys", "sizes", "genes", "nan", "negative"])
def test_invalid_candidates(tmp_path, bad):
    pop = _population()
    pred = {k: pop.data.x[v] for k, v in pop.data.test.items()}
    if bad == "keys":
        del pred["A"]
    elif bad == "sizes":
        pred["A"] = pred["A"][:-1]
    elif bad == "genes":
        pred["B"] = pred["B"][:, :-1]
    else:
        pred["A"][0, 0] = -1 if bad == "negative" else np.nan
    with pytest.raises(ValueError):
        pd.evaluate(pop, pred, tmp_path, 0, 1)


def _require():
    pytest.importorskip("cell_eval")
    from importlib.metadata import version

    if version("cell-eval") != "0.6.6" or version("pdex") != "0.1.26":
        pytest.skip("requires EXP_026 evaluation dependencies")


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


def test_scores_and_coverage(tmp_path):
    _require()
    pop = _population()
    scores = pd.evaluate(pop, None, tmp_path / "input", 0, 2)
    assert tuple(scores) == pd.METRICS
    assert scores["mse"] == pytest.approx(0, abs=1e-10)
    assert scores["r2"] == pytest.approx(1)
    assert scores["de_spearman_sig"] == pytest.approx(1)
    assert scores["de_spearman_lfc_sig"] == pytest.approx(1)
    assert scores["overlap_at_N"] == pytest.approx(2 / 3)
    coverage = json.loads((tmp_path / "input" / "coverage.json").read_text())
    assert coverage["total"] == 3
    assert coverage["valid"] == coverage["valid_by_metric"]["pr_auc"] == 2
    with (tmp_path / "input" / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["perturbation"] for r in rows] == ["A", "B", "C"]
    assert rows[-1]["de_direction_match"] == rows[-1]["roc_auc"] == ""
    cached = pop._perturbdiff_de
    fixed = {k: np.resize(pop.data.x[v], (128, 12)) for k, v in pop.data.test.items()}
    scores = pd.evaluate(pop, fixed, tmp_path / "fixed", 0, 1)
    assert scores["r2"] > 0.95
    assert cached is pop._perturbdiff_de
    with (tmp_path / "fixed" / "agg_results.csv").open() as f:
        assert tuple(next(csv.DictReader(f))) == pd.METRICS


def test_no_significant_genes(tmp_path):
    _require()
    pop = _population()
    for rows in pop.data.test.values():
        pop.data.x[rows] = pop.data.x[pop.data.control[: len(rows)]]
    scores = pd.evaluate(pop, None, tmp_path, 0, 1)
    for key in ("de_direction_match", "de_spearman_lfc_sig", "pr_auc", "roc_auc"):
        assert scores[key] is None
    assert scores["overlap_at_N"] == scores["precision_at_N"] == 0
    assert json.loads((tmp_path / "coverage.json").read_text())["valid"] == 0


def test_13_metrics_match_cell_eval(tmp_path):
    _require()
    from cell_eval import MetricsEvaluator, metrics_registry

    pop = _population()
    control = pop.data.x[pop.data.control]
    genes = pop.data.genes
    observed = {k: pop.data.x[v] for k, v in pop.data.test.items()}
    pred = {k: np.resize(x, (128, len(genes))) for k, x in observed.items()}
    pred["A"][:, 0] += 0.25
    pred["B"][:, 1] = 0
    pred["C"][:, 1] += 1
    # No DE frame supplied here: exercise the complete stock pdex path.
    evaluator = MetricsEvaluator(
        adata_pred=pd._adata(pred, control, genes),
        adata_real=pd._adata(observed, control, genes),
        control_pert="non-targeting",
        pert_col="gene",
        num_threads=1,
        outdir=str(tmp_path / "official"),
    )
    rows, _ = evaluator.compute(
        skip_metrics=[
            k for k in metrics_registry.list_metrics() if k not in pd.METRICS
        ],
        write_csv=False,
        break_on_error=True,
    )
    actual = pd.evaluate(pop, pred, tmp_path / "ours", 0, 2)
    with (tmp_path / "ours" / "results.csv").open() as f:
        saved = {r["perturbation"]: r for r in csv.DictReader(f)}
    for key in pd.METRICS[1:]:
        valid = []
        for row in rows.iter_rows(named=True):
            v = row[key]
            result = saved[row["perturbation"]][key]
            if v is not None and np.isfinite(v):
                valid.append(v)
                assert float(result) == pytest.approx(v, abs=1e-6), key
            else:
                assert result == "", key
        assert actual[key] == pytest.approx(np.mean(valid), abs=1e-6), key
