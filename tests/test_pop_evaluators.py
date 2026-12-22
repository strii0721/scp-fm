"""Reusable evaluators, with no model fitting, GPU, or saved experiment outputs."""

import json

import numpy as np
import pytest
import torch

from src.cli.run_pop_fm_val import job_id
from src.data.pop_dataset import sample_pair
from src.evaluation import LatentEvaluator, ReconstructionEvaluator, pop_evaluator
from src.evaluation.pop_fm_eval import METRIC_FIELDS, SCORE_FIELDS
from src.evaluation.pop_reference import threshold
from src.evaluation.reconstruction_report import _decisions, round_means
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
        np.testing.assert_allclose(values, 2 if field.endswith("_w2") else 0, atol=1e-12)


def test_swap_observed_samples_swaps_every_score_column():
    evaluator, cells, _, ids, stats = setup_inputs()
    x, y = cells[ids]
    # Of the selected genes, only 1 and 2 vary in X, only 3 and 4 in Y.
    # These disjoint valid pair sets give errors 0 and 2 for the same prediction.
    x[..., 3:5] = y[..., 1:3] = 0
    x[..., 1] = x[..., 2] = y[..., 3] = np.arange(4)
    y[..., 4] = np.arange(4)[::-1]
    pred = np.broadcast_to(np.arange(4, dtype=x.dtype)[None, :, None], x.shape)
    before = evaluator.score(pred, x, y, stats)
    after = evaluator.score(pred, y, x, stats)
    assert len(before) == len(after) == 12
    for metric, columns in METRIC_FIELDS.items():
        assert columns == (f"generated_input_{metric}", f"generated_holdout_{metric}")
        i, j = columns
        np.testing.assert_allclose(before[i], after[j])
        np.testing.assert_allclose(before[j], after[i])
    np.testing.assert_allclose(before["generated_input_corr_rmse"], 0, atol=1e-12)
    np.testing.assert_allclose(before["generated_holdout_corr_rmse"], 2)


def test_shared_c_six_bounds_match_direct_scoring():
    evaluator, cells, pools, ids, stats = setup_inputs()
    x, y = cells[ids]
    positions, references = evaluator.references(cells, pools, ids, stats, stream=[80])
    # Materialize each C only in this tiny fixture. No projection or gene cache.
    c = cells[np.concatenate([pools[s][positions[:, :, s]] for s in range(2)], axis=2)]
    direct = evaluator.score(c.reshape(-1, 4, 7), x.repeat(20, axis=0), y.repeat(20, axis=0), stats)
    metrics = evaluator.evaluate_condition(y, cells, pools, ids, stats, stream=[80])
    assert set(metrics) == set(references) == set(METRIC_FIELDS)
    for name, columns in METRIC_FIELDS.items():
        table = np.stack([direct[col].reshape(3, 20) for col in columns], axis=2)
        np.testing.assert_allclose(references[name], table, atol=1e-12)
        # 19th sorted value, no interpolation. Take max only after averaging rounds.
        tau = np.sort(table.mean(axis=0).max(axis=1))[18]
        assert metrics[name]["tau"] == pytest.approx(tau)
        assert metrics[name]["supported"] == (metrics[name]["t_model"] <= tau)
        assert metrics[name]["holdout"] == pytest.approx(0, abs=1e-12)
        assert metrics[name]["input"] > 0
        assert metrics[name]["t_model"] == metrics[name]["input"]
    # Replace predictions, keeping the exact same calibration.
    changed = evaluator.evaluate_condition(x, cells, pools, ids, stats, stream=[80])
    for name in metrics:
        assert changed[name]["tau"] == metrics[name]["tau"]
        assert changed[name]["input"] == pytest.approx(0, abs=1e-12)
        assert changed[name]["t_model"] == changed[name]["holdout"]


@pytest.mark.parametrize("side", [0, 1])
def test_missing_corr_rounds_do_not_change_other_metrics(side):
    evaluator, cells, pools, ids, stats = setup_inputs()
    cells[pools[side]] = 0
    _, refs = evaluator.references(cells, pools, ids, stats, stream=[10])
    assert np.isnan(refs["corr_rmse"][..., side]).all()
    assert np.isfinite(refs["corr_rmse"][..., 1 - side]).all()
    scores = evaluator.evaluate_condition(cells[ids[0]], cells, pools, ids, stats, stream=[10])
    assert scores["corr_rmse"]["supported"] is scores["corr_rmse"]["tau"] is None
    assert all(r["tau"] is not None for m, r in scores.items() if m != "corr_rmse")
    with pytest.raises(ValueError, match="overlap"):
        evaluator.references(cells, (pools[0], pools[0]), ids, stats, stream=[10])


def test_paired_correlation_rounds_and_replica_masks():
    model = np.array([[np.nan, 1], [1, np.nan], [0.125, 0.25]])
    refs = np.repeat(model[:, None], 2, axis=1)
    refs[2] = [[0.15, 0.25], [0.25, 0.15]]
    a, b = round_means("corr_rmse", model, refs, 2)
    np.testing.assert_array_equal(a, model[2])
    np.testing.assert_array_equal(b, refs[2])
    # Even a skipped round must have a consistent mask for each sample and replicate.
    refs[0, 1, 0] = 0
    with pytest.raises(ValueError, match="unpaired"):
        round_means("corr_rmse", model, refs, 2)


def test_report_drops_both_sides_only_for_undefined_correlations(tmp_path):
    cfg = load_config("configs/experiments/exp_002.yaml")
    cfg.update(cases=["B1"], seeds=[17, 43])
    cfg["evaluation"].update(repeats=3)
    cfg["evaluation"]["reference"].update(repeats=2)
    manifest = {"datasets": [{"name": "line", "reports": {"B1": {"candidates": ["gene"]}}}]}
    rows = []
    for r, pair in enumerate([(None, 1), (1, None), (0.125, 0.25)]):
        row = dict.fromkeys(SCORE_FIELDS, float(r == 0))
        row.update(zip(METRIC_FIELDS["corr_rmse"], pair, strict=True))
        row.update(line="line", condition="gene", sample_key="k", draw_hash=str(r), repeat=r)
        rows.append(row)
    refs = {"k_" + metric: np.zeros((3, 2, 2)) for metric in METRIC_FIELDS}
    refs["k_corr_rmse"][:] = [
        [[np.nan, 1], [np.nan, 1]],
        [[1, np.nan], [1, np.nan]],
        [[0, 0.125], [0.25, 0]],
    ]
    for seed in cfg["seeds"]:
        folder = tmp_path / job_id(("B1", seed, "pop"))
        folder.mkdir()
        (folder / "scores.json").write_text(json.dumps(rows))
        np.savez(folder / "references.npz", **refs)
    report = ReconstructionEvaluator(cfg).report(tmp_path, tmp_path, manifest)
    assert report["skipped_corr_rounds"] == 2  # Count once across seeds.
    corr = report["metrics"]["corr_rmse"]
    assert (corr["input"], corr["holdout"]) == (0.125, 0.25)
    assert corr["t_model"] == corr["tau"] == 0.25
    assert corr["supported"]
    assert report["metrics"]["variance_mae"]["t_model"] == pytest.approx(1 / 3)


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


def test_max_only_after_line_means_for_all_six_metrics():
    spec = {"repeats": 2, "quantile": 0.5}
    lines, conditions, real = [], [], {}
    for line, values, draws in [
        ("A", (6, 0), [[6, 0], [0, 8]]),
        ("B", (0, 4), [[0, 4], [8, 0]]),
    ]:
        row = {"line": line}
        for metric, columns in METRIC_FIELDS.items():
            row.update(zip(columns, values, strict=True))
            real[metric, line, "gene"] = np.array(draws)
        lines.append(row)
        conditions.append(dict(row, condition="gene"))
    decisions, refs, _ = _decisions(conditions, lines, real, spec)
    # max(mean X, mean Y) is 3. Averaging the maxima would have given 5.
    for score in decisions.values():
        assert (score["input"], score["holdout"]) == (3, 2)
        assert score["t_model"] == score["tau"] == 3
        assert score["supported"]
    assert [row["t_real"] for row in refs] == [3, 4] * 6
    with pytest.raises(ValueError):
        threshold([0.25], [[0.25]], 0.95)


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
    }
    cfg = load_config("configs/experiments/exp_002.yaml")
    cfg["evaluation"]["reference"].update(repeats=4, batch_size=3)
    evaluator = ReconstructionEvaluator(cfg)
    pos, scores = evaluator.references(cells, pools, ids, stats, stream=[29], device="cuda")
    c = cells[np.concatenate([pools[s][pos[0, :, s]] for s in range(2)], axis=1)]
    direct = evaluator.score(c, *(cells[side].repeat(4, axis=0) for side in ids), stats)
    for name, columns in METRIC_FIELDS.items():
        truth = np.column_stack([direct[col] for col in columns])
        np.testing.assert_allclose(scores[name][0], truth, atol=2e-6, rtol=1e-5)
