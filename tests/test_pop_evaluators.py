"""Reusable evaluators, with no model fitting, GPU, or saved experiment outputs."""

import csv
import json

import numpy as np
import pytest
import torch

from src.cli.pop_fm.run_pop_fm_val import job_id
from src.data.pop_fm.pop_dataset import sample_pair
from src.evaluation import LatentEvaluator, ReconstructionEvaluator, pop_evaluator
from src.evaluation.pop_fm.pop_fm_eval import METRIC_FIELDS, SCORE_FIELDS
from src.evaluation.pop_fm.pop_reference import threshold
from src.evaluation.pop_fm.reports.reconstruction_report import _decisions, round_means
from src.utils.config import load_config


def setup_inputs():
    rng = np.random.default_rng(43)
    x = rng.integers(0, 5, (31, 7)).astype(np.float32)
    order = rng.permutation(len(x))
    pools = (order[:14], order[14:])
    ids = sample_pair(pools, 4, 3, [21])
    stats = {
        "selected": np.array([1, 2, 3, 4]),
        "mean": x.mean(axis=0),
        "components": np.eye(7)[:3],
        "directions": np.eye(3),
        "mmd_bandwidths": [1.5, 3.0, 6.0],
    }
    cfg = load_config("configs/experiments/exp_002.yaml")
    cfg["evaluation"]["reference"].update(repeats=20, batch_size=7)
    return ReconstructionEvaluator(cfg), x, pools, ids, stats


def test_dispatch_and_gene_outside_pca():
    assert isinstance(pop_evaluator({"evaluation": {"task": "latent"}}), LatentEvaluator)
    assert isinstance(
        pop_evaluator({"evaluation": {"task": "reconstruction"}}), ReconstructionEvaluator
    )
    with pytest.raises(ValueError):
        pop_evaluator({"evaluation": {"task": "other"}})
    evaluator, cells, _, ids, stats = setup_inputs()
    x = cells[ids[0]]
    z = x.copy()
    z[..., -1] += 2
    scores = evaluator.score(z, x, x, stats)
    assert set(scores) == set(SCORE_FIELDS)
    for field, values in scores.items():
        if field == "generated_holdout_mmd2":
            original = evaluator.score(x, y=x, stats=stats, metrics=["mmd2"])
            assert np.all(values > original[field])
            continue
        if field == "generated_holdout_zero_mae":
            # The shifted last gene loses every zero, even outside the HVGs.
            np.testing.assert_allclose(values, (x[..., -1] == 0).mean(axis=1) / x.shape[-1])
            continue
        affected = field in {"generated_holdout_w2", "generated_holdout_mean_l2"}
        np.testing.assert_allclose(values, 2 if affected else 0, atol=1e-12)


def test_only_correlation_uses_the_training_gene_subset():
    stats = {"selected": np.array([5, 1, 3])}
    y = np.zeros((1, 4, 7), dtype=np.float32)
    y[0, :, 1] = y[0, :, 5] = [0, 1, 2, 3]
    # Genes 1 and 5 form the only eligible pair. Their correlation changes
    # from 1 to -1 without changing the two marginal distributions.
    pred = y.copy()
    pred[0, :, 5] = [3, 2, 1, 0]
    names = ["variance_mae", "zero_mae", "corr_rmse"]
    before = ReconstructionEvaluator.score(pred, y=y, stats=stats, metrics=names)
    np.testing.assert_allclose(before["generated_holdout_corr_rmse"], 2)
    np.testing.assert_array_equal(before["generated_holdout_variance_mae"], 0)
    np.testing.assert_array_equal(before["generated_holdout_zero_mae"], 0)

    # Only gene 6 changes. Small positive expression must not count as zero.
    pred[0, :, 6] = [0, 0, 1e-12, 4]
    after = ReconstructionEvaluator.score(pred, y=y, stats=stats, metrics=names)
    expected_var = pred[0, :, 6].var(dtype=np.float64, ddof=1) / y.shape[-1]
    np.testing.assert_allclose(after["generated_holdout_variance_mae"], expected_var)
    np.testing.assert_allclose(after["generated_holdout_zero_mae"], 0.5 / y.shape[-1])
    np.testing.assert_array_equal(
        after["generated_holdout_corr_rmse"], before["generated_holdout_corr_rmse"]
    )


@pytest.mark.parametrize("with_corr", [False, True])
def test_gene_errors_match_direct_calculations_on_shared_draws(with_corr):
    evaluator, cells, pools, ids, _ = setup_inputs()
    cells = np.log1p(cells)
    # Selected genes 5 and 1 vary in every sample. Gene 3 is constant in Y
    # and may vary in C, so it is ineligible for the correlation comparison.
    cells[:, 1] = np.arange(len(cells)) / 10
    cells[:, 5] = np.arange(len(cells)) ** 2 / 100
    cells[ids[1], 3] = 0
    names = ["variance_mae", "zero_mae"]
    stats = None
    if with_corr:
        names.append("corr_rmse")
        stats = {"selected": np.array([5, 1, 3])}
    x, y = cells[ids]
    draws, refs = evaluator.references(cells, pools, ids, stats, stream=[61], metrics=names)
    c = cells[np.concatenate([pools[s][draws[:, :, s]] for s in range(2)], axis=2)]
    scores = evaluator.score(x, y=y, stats=stats, metrics=names)
    results = evaluator.evaluate_condition(x, cells, pools, ids, stats, stream=[61], metrics=names)

    def direct(u, v):
        var_diff = u.var(axis=-2, dtype=float, ddof=1) - v.var(axis=-2, dtype=float, ddof=1)
        zero_diff = (u == 0).mean(axis=-2) - (v == 0).mean(axis=-2)
        return {
            "variance_mae": np.abs(var_diff).mean(axis=-1),
            "zero_mae": np.abs(zero_diff).mean(axis=-1),
        }

    expected = direct(x, y)
    expected_ref = direct(c, y[:, None])
    if with_corr:

        def corr(a):
            return np.corrcoef(a[:, 5], a[:, 1])[0, 1]

        expected["corr_rmse"] = np.array(
            [abs(corr(a) - corr(b)) for a, b in zip(x, y, strict=True)]
        )
        expected_ref["corr_rmse"] = np.array(
            [[abs(corr(a) - corr(b)) for a in batch] for batch, b in zip(c, y, strict=True)]
        )
    assert set(refs) == set(results) == set(names)
    for m in names:
        np.testing.assert_allclose(scores[f"generated_holdout_{m}"], expected[m], atol=1e-12)
        np.testing.assert_allclose(refs[m][..., 0], expected_ref[m], atol=1e-12)
        assert results[m]["t_model"] == pytest.approx(expected[m].mean())
        assert results[m]["tau"] == pytest.approx(np.sort(expected_ref[m].mean(axis=0))[18])


def test_centered_w2_per_round_uses_genes_outside_pca_and_selected_genes():
    evaluator, cells, pools, ids, stats = setup_inputs()
    # Only the last gene varies between the populations. It is absent from both
    # the PCA and gene subset. Its shift and dispersion differ across rounds.
    cells[:, -1] = 0
    y = cells[ids[1]]
    pred = y.copy()
    shift = np.array([1, 6, 8])
    spread = np.array([0, 1, 5])
    pred[..., -1] = shift[:, None] + spread[:, None] * np.array([-1, 1, -1, 1])
    scores = evaluator.score(pred, y=y, stats=stats)
    np.testing.assert_allclose(scores["generated_holdout_mean_l2"], shift)
    np.testing.assert_allclose(scores["generated_holdout_w2"], np.hypot(shift, spread))
    np.testing.assert_allclose(scores["generated_holdout_centered_w2"], spread, atol=1e-12)
    np.testing.assert_array_equal(scores["generated_holdout_centered_sw2"], 0)
    metrics = evaluator.evaluate_condition(pred, cells, pools, ids, stats, stream=[80])
    assert metrics["centered_w2"]["t_model"] == pytest.approx(spread.mean())


def test_mean_l2_only_uses_all_genes_before_averaging(monkeypatch):
    evaluator, cells, pools, ids, _ = setup_inputs()
    y = cells[ids[1]]
    pred = y.copy()
    # Both shifted genes are outside the selected subset and the PCA basis.
    pred[..., -2:] += np.array([[3, 4], [0, 0], [5, 12]])[:, None, :]

    def unexpected(*args, **kwargs):
        pytest.fail("Mean error requires neither optimal assignment nor PCA")

    monkeypatch.setattr("src.evaluation.pop_fm.metrics.pop_w2.linear_sum_assignment", unexpected)
    monkeypatch.setattr("src.evaluation.pop_fm.pop_fm_eval.project", unexpected)
    monkeypatch.setattr("src.evaluation.pop_fm.pop_reference.project", unexpected)
    chosen = ["mean_l2"]
    scores = evaluator.score(pred, y=y, stats=None, metrics=chosen)
    assert set(scores) == {"generated_holdout_mean_l2"}
    np.testing.assert_array_equal(scores["generated_holdout_mean_l2"], [5, 0, 13])
    pos, refs = evaluator.references(cells, pools, ids, None, stream=[65], metrics=chosen)
    c = cells[np.concatenate([pools[s][pos[:, :, s]] for s in range(2)], axis=2)]
    expected = np.linalg.norm(c.mean(axis=2, dtype=float) - y.mean(axis=1)[:, None], axis=-1)
    assert set(refs) == set(chosen)
    np.testing.assert_allclose(refs["mean_l2"][..., 0], expected, atol=1e-12)
    results = evaluator.evaluate_condition(
        pred, cells, pools, ids, None, stream=[65], metrics=chosen
    )
    assert set(results) == set(chosen)
    assert results["mean_l2"]["t_model"] == 6
    assert results["mean_l2"]["tau"] == pytest.approx(np.sort(expected.mean(axis=0))[18])


@pytest.mark.parametrize("chosen", [[], ["unknown"], ["mean_l2", "mean_l2"]])
def test_reject_invalid_metric_selection(chosen):
    evaluator, cells, pools, ids, stats = setup_inputs()
    x, y = cells[ids]
    with pytest.raises(ValueError):
        evaluator.score(x, y=y, stats=stats, metrics=chosen)
    with pytest.raises(ValueError):
        evaluator.references(cells, pools, ids, stats, stream=[65], metrics=chosen)


def test_metric_subsets_agree_with_full_evaluation():
    evaluator, cells, pools, ids, stats = setup_inputs()
    x, y = cells[ids]
    full = evaluator.score(x, y=y, stats=stats)
    draws, references = evaluator.references(cells, pools, ids, stats, stream=[80])
    for chosen in [[m] for m in METRIC_FIELDS] + [["mean_l2", "mmd2", "zero_mae", "centered_sw2"]]:
        scores = evaluator.score(x, y=y, stats=stats, metrics=chosen)
        positions, refs = evaluator.references(
            cells, pools, ids, stats, stream=[80], metrics=chosen
        )
        np.testing.assert_array_equal(positions, draws)
        assert set(scores) == {f"generated_holdout_{name}" for name in chosen}
        assert set(refs) == set(chosen)
        for name in chosen:
            field = f"generated_holdout_{name}"
            np.testing.assert_allclose(scores[field], full[field], atol=1e-12)
            np.testing.assert_allclose(refs[name], references[name], atol=1e-12)


def test_all_scores_depend_on_y_and_ignore_x():
    evaluator, cells, _, ids, stats = setup_inputs()
    x, y = cells[ids]
    # In Y only selected genes 3 and 4 vary and they are anticorrelated.
    y[..., 1:3] = 0
    y[..., 3] = np.arange(4)
    y[..., 4] = np.arange(4)[::-1]
    pred = np.broadcast_to(np.arange(4, dtype=x.dtype)[None, :, None], x.shape)
    before = evaluator.score(pred, y=y, stats=stats)
    changed_x = evaluator.score(pred, np.zeros_like(x), y, stats)
    changed_y = evaluator.score(pred, x, pred, stats)
    assert len(before) == len(changed_x) == len(changed_y) == 9
    for metric, columns in METRIC_FIELDS.items():
        assert columns == (f"generated_holdout_{metric}",)
        (field,) = columns
        np.testing.assert_array_equal(before[field], changed_x[field])
        if metric == "mmd2":
            assert np.all(changed_y[field] < 0)
            assert np.all(before[field] > changed_y[field])
            continue
        assert np.any(before[field] > 0)
        np.testing.assert_allclose(changed_y[field], 0, atol=1e-12)
    np.testing.assert_allclose(before["generated_holdout_corr_rmse"], 2)
    with pytest.raises(ValueError):
        evaluator.score(pred, x=x, stats=stats)


def test_reference_values_ignore_excluded_input_cells():
    evaluator, cells, pools, ids, stats = setup_inputs()
    # A cell excluded from C in this one round may be eligible in another round.
    ids = ids[:, :1]
    pos, before = evaluator.references(cells, pools, ids, stats, stream=[80])
    cells[ids[0]] = 100
    repeated, after = evaluator.references(cells, pools, ids, stats, stream=[80])
    np.testing.assert_array_equal(repeated, pos)
    for metric in METRIC_FIELDS:
        assert before[metric].shape == (1, 20, 1)
        np.testing.assert_allclose(after[metric], before[metric], atol=1e-12)


def test_shared_c_nine_bounds_match_direct_scoring():
    evaluator, cells, pools, ids, stats = setup_inputs()
    x, y = cells[ids]
    positions, references = evaluator.references(cells, pools, ids, stats, stream=[80])
    # Materialize each C only in this tiny fixture. No projection or gene cache.
    c = cells[np.concatenate([pools[s][positions[:, :, s]] for s in range(2)], axis=2)]
    direct = evaluator.score(c.reshape(-1, 4, 7), y=y.repeat(20, axis=0), stats=stats)
    metrics = evaluator.evaluate_condition(y, cells, pools, ids, stats, stream=[80])
    assert set(metrics) == set(references) == set(METRIC_FIELDS)
    for name, columns in METRIC_FIELDS.items():
        table = np.stack([direct[col].reshape(3, 20) for col in columns], axis=2)
        np.testing.assert_allclose(references[name], table, atol=1e-12)
        # 19th sorted mean of the C versus Y comparisons, without interpolation.
        assert table.shape == (3, 20, 1)
        tau = np.sort(table.mean(axis=0)[:, 0])[18]
        assert metrics[name]["tau"] == pytest.approx(tau)
        assert metrics[name]["supported"] == (metrics[name]["t_model"] <= tau)
        if name == "mmd2":
            # The cross term still includes all self-similarities when U == Y.
            assert metrics[name]["holdout"] < 0
        else:
            assert metrics[name]["holdout"] == pytest.approx(0, abs=1e-12)
        assert "input" not in metrics[name]
        assert metrics[name]["t_model"] == metrics[name]["holdout"]
    # Replace predictions, keeping the exact same calibration.
    changed = evaluator.evaluate_condition(x, cells, pools, ids, stats, stream=[80])
    for name in metrics:
        assert changed[name]["tau"] == metrics[name]["tau"]
        assert changed[name]["holdout"] > metrics[name]["holdout"]
        assert changed[name]["t_model"] == changed[name]["holdout"]


@pytest.mark.parametrize("side", [0, 1])
def test_missing_corr_rounds_do_not_change_other_metrics(side):
    evaluator, cells, pools, ids, stats = setup_inputs()
    cells[pools[side]] = 0
    _, refs = evaluator.references(cells, pools, ids, stats, stream=[10])
    corr = refs["corr_rmse"]
    assert corr.shape == (3, 20, 1)
    scores = evaluator.evaluate_condition(cells[ids[0]], cells, pools, ids, stats, stream=[10])
    if side == 1:
        assert np.isnan(corr).all()
        assert scores["corr_rmse"]["supported"] is scores["corr_rmse"]["tau"] is None
    else:
        assert np.isfinite(corr).all()
        assert scores["corr_rmse"]["tau"] is not None
    assert all(r["tau"] is not None for m, r in scores.items() if m != "corr_rmse")
    with pytest.raises(ValueError, match="overlap"):
        evaluator.references(cells, (pools[0], pools[0]), ids, stats, stream=[10])


def test_paired_correlation_rounds_and_replica_masks():
    model = np.array([[np.nan], [np.nan], [0.25]])
    refs = np.repeat(model[:, None], 2, axis=1)
    refs[2] = [[0.25], [0.15]]
    a, b = round_means("corr_rmse", model, refs, 2)
    np.testing.assert_array_equal(a, model[2])
    np.testing.assert_array_equal(b, refs[2])
    # Even a skipped round must have a consistent mask for each sample and replicate.
    refs[0, 1, 0] = 0
    with pytest.raises(ValueError, match="unpaired"):
        round_means("corr_rmse", model, refs, 2)


def test_report_skips_only_rounds_with_undefined_y_correlations(tmp_path):
    cfg = load_config("configs/experiments/exp_002.yaml")
    cfg.update(cases=["B1"], seeds=[17, 43])
    cfg["evaluation"].update(repeats=3)
    cfg["evaluation"]["reference"].update(repeats=2)
    manifest = {"datasets": [{"name": "line", "reports": {"B1": {"candidates": ["gene"]}}}]}
    rows = []
    for r, error in enumerate([None, 0.375, 0.125]):
        row = dict.fromkeys(SCORE_FIELDS, float(r == 0))
        row["generated_holdout_corr_rmse"] = error
        row.update(line="line", condition="gene", sample_key="k", draw_hash=str(r), repeat=r)
        rows.append(row)
    refs = {"k_" + metric: np.zeros((3, 2, 1)) for metric in METRIC_FIELDS}
    refs["k_corr_rmse"][:, :, 0] = [[np.nan, np.nan], [0, 0.125], [0.25, 0.375]]
    for seed in cfg["seeds"]:
        folder = tmp_path / job_id(("B1", seed, "pop"))
        folder.mkdir()
        (folder / "scores.json").write_text(json.dumps(rows))
        np.savez(folder / "references.npz", **refs)
    report = ReconstructionEvaluator(cfg).report(tmp_path, tmp_path, manifest)
    assert report["skipped_corr_rounds"] == 1  # Count once across seeds.
    corr = report["metrics"]["corr_rmse"]
    assert "input" not in corr
    assert corr["holdout"] == corr["t_model"] == corr["tau"] == 0.25
    assert corr["supported"]
    assert report["metrics"]["variance_mae"]["t_model"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("use_config", [False, True])
@pytest.mark.parametrize(
    "metric,model,reference,tau",
    [
        ("mean_l2", [5, 13], [[2, 10], [14, 8]], 9),
        ("mmd2", [-0.5, 0.125], [[-0.25, -0.625], [-0.125, 0.125]], -0.1875),
    ],
)
def test_single_metric_report_from_partial_archive(
    tmp_path, use_config, metric, model, reference, tau
):
    cfg = load_config("configs/experiments/exp_002.yaml")
    cfg.update(cases=["B1"], seeds=[17])
    cfg["evaluation"].update(repeats=2)
    cfg["evaluation"]["reference"].update(repeats=2)
    manifest = {"datasets": [{"name": "L", "reports": {"B1": {"candidates": ["g"]}}}]}
    folder = tmp_path / job_id(("B1", 17, "pop"))
    folder.mkdir()
    rows = [
        {
            "line": "L",
            "condition": "g",
            "sample_key": "k",
            "draw_hash": str(r),
            "repeat": r,
            f"generated_holdout_{metric}": value,
        }
        for r, value in enumerate(model)
    ]
    (folder / "scores.json").write_text(json.dumps(rows))
    np.savez(folder / "references.npz", **{f"k_{metric}": np.array(reference)[..., None]})
    if use_config:
        cfg["evaluation"]["metrics"] = [metric]
    report = ReconstructionEvaluator(cfg).report(
        tmp_path, tmp_path, manifest, metrics=None if use_config else [metric]
    )
    assert "sw2" not in report and "skipped_corr_rounds" not in report
    assert set(report["metrics"]) == {metric}
    result = report["metrics"][metric]
    assert result["t_model"] == result["tau"] == tau
    assert result["supported"]
    with (tmp_path / "metric_references.csv").open() as f:
        refs = list(csv.DictReader(f))
    assert [r["metric"] for r in refs] == [metric, metric]
    np.testing.assert_array_equal([float(r["holdout"]) for r in refs], np.mean(reference, axis=0))


def test_equal_line_weights_before_reference_quantile():
    spec = {"repeats": 2, "quantile": 0.5}
    lines = [dict.fromkeys(SCORE_FIELDS, 1.0) | {"line": line} for line in ("A", "B")]
    conditions, real = [], {}
    for line, gene, values in [("A", "x", [8, 0]), ("A", "y", [0, 4]), ("B", "z", [0, 6])]:
        conditions.append({"line": line, "condition": gene, **dict.fromkeys(SCORE_FIELDS, 1.0)})
        for metric, columns in METRIC_FIELDS.items():
            real[metric, line, gene] = np.repeat(np.array(values)[:, None], len(columns), axis=1)
    decisions, _, _ = _decisions(conditions, lines, real, spec)
    # A averages to (4, 2). B averages to (0, 6). The two reference values are 2 and 4.
    assert all(d["tau"] == 2 for d in decisions.values())
    for key in METRIC_FIELDS["corr_rmse"]:
        conditions[-1][key] = None
    decisions, _, _ = _decisions(conditions, lines, real, spec)
    assert decisions["corr_rmse"]["missing_lines"] == ["B"]
    assert decisions["corr_rmse"]["tau"] is None


def test_reject_two_sided_decision_arrays():
    with pytest.raises(ValueError):
        threshold([0.25, 0.5], [[0.25, 0.5]], 0.95)
    with pytest.raises(ValueError):
        threshold([0.25], [[0.25, 0.5]], 0.95)
    with pytest.raises(ValueError):
        round_means("sw2", np.zeros((3, 1)), np.zeros((3, 2, 2)), 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_cuda_batched_reference_matches_cpu_at_full_gene_dimension():
    # The shape is realistic but every value is synthetic.
    rng = np.random.default_rng(710)
    cells = rng.integers(0, 5, size=(512, 6836), dtype=np.uint8).astype(np.float32)
    pools = (np.arange(256), np.arange(256, 512))
    ids = sample_pair(pools, 128, 1, [16])
    directions = rng.normal(size=(50, 256))
    stats = {
        "mean": cells.mean(axis=0),
        "components": np.eye(50, 6836, dtype=np.float32),
        "directions": directions / np.linalg.norm(directions, axis=0),
        "selected": np.arange(200),
        "mmd_bandwidths": [80.0, 160.0, 320.0],
    }
    cfg = load_config("configs/experiments/exp_002.yaml")
    cfg["evaluation"]["reference"].update(repeats=4, batch_size=3)
    evaluator = ReconstructionEvaluator(cfg)
    pos, scores = evaluator.references(cells, pools, ids, stats, stream=[29], device="cuda")
    c = cells[np.concatenate([pools[s][pos[0, :, s]] for s in range(2)], axis=1)]
    direct = evaluator.score(c, y=cells[ids[1]].repeat(4, axis=0), stats=stats)
    for name, columns in METRIC_FIELDS.items():
        truth = np.column_stack([direct[col] for col in columns])
        np.testing.assert_allclose(scores[name][0], truth, atol=2e-6, rtol=1e-5)
