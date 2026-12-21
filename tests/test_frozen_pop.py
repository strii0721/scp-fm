"""Small deterministic fixtures only. No trained weights, expression data or GPU jobs."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.cli import eval_frozen_pop as frozen
from src.cli.run_pop_fm_val import config, identity, job_id
from src.evaluation import latent_report as report
from src.evaluation import pop_fm_eval, pop_latent
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.config import load_config


def settings(name, tmp_path):
    cfg = load_config(f"configs/experiments/{name}.yaml")
    cfg["smoke"] = False
    cfg["runtime"]["output_root"] = str(tmp_path)
    return cfg


@pytest.mark.parametrize("flag", ["prepare", "smoke"])
def test_frozen_config_is_evaluation_only(flag, tmp_path):
    for name in ["exp_003", "exp_004"]:
        args = SimpleNamespace(
            config=f"configs/experiments/{name}.yaml",
            cache=tmp_path,
            smoke=False,
            prepare=False,
            resume=False,
        )
        cfg = config(args)
        assert cfg["runtime"]["exp_name"] == name
        assert "train" not in cfg and cfg["source"]["experiment"] == "exp_002"
        assert cfg["preprocess"]["output_root"] == str(tmp_path)
        setattr(args, flag, True)
        with pytest.raises(ValueError, match="no preprocessing"):
            config(args)
    cfg = settings("exp_004", tmp_path)
    cfg["evaluation"]["repeats"] = 101
    with pytest.raises(ValueError, match="more rounds"):
        frozen.validate_config(cfg)


def test_sample_pairs_replay_and_require_disjoint_pools():
    pools = np.arange(20), np.arange(20, 50)
    ids, seeds = pop_latent.sample_pair(pools, 8, 5, [10, 20])
    ids2, seeds2 = pop_latent.sample_pair(pools, 8, 5, [10, 20])
    np.testing.assert_array_equal(ids, ids2)
    np.testing.assert_array_equal(seeds, seeds2)
    assert ids.shape == (2, 5, 8)
    assert not np.intersect1d(*ids).size
    assert all(len(np.unique(r)) == 8 for r in ids.reshape(-1, 8))
    with pytest.raises(ValueError, match="overlap"):
        pop_latent.sample_pair((pools[0], np.arange(19, 30)), 8, 5, [10])
    with pytest.raises(ValueError, match="enough unique"):
        pop_latent.sample_pair((np.array([1, 1]), pools[1]), 2, 5, [10])


def test_marginals_and_independent_permutations():
    x = np.tile(np.arange(12)[None, :, None], (2, 1, 4))
    result = pop_latent.permute_genes(x, [17, 43])
    np.testing.assert_array_equal(np.sort(result, axis=1), x)
    assert not np.array_equal(result[0, :, 0], result[0, :, 1])
    assert not np.array_equal(result[0], result[1])
    np.testing.assert_array_equal(pop_latent.permute_genes(x[:1], [17]), result[:1])


def test_distances_pair_opposite_pools_and_preserve_sign():
    x, y, a, b = (torch.tensor([[t, 0.0]]) for t in (2.0, 3.0, 0.0, 1.0))
    values = pop_latent.distances(x, y, (a, b))
    assert values["within"].item() == values["control_within"].item() == 1
    assert values["D"].item() == 5 and values["W"].item() == 1
    assert values["difference"].item() == 4
    disagree = pop_latent.changes(x, -y)
    assert disagree["inner"].item() == -6 and disagree["H"].item() == 6.5
    assert pop_latent.distances(x, y, (y, x))["difference"].item() == -1


def test_ratio_of_means_and_undefined_denominators():
    rows = [
        {
            "within": w,
            "control_within": w,
            "W": w,
            "D": d,
            "difference": d - w,
            "D_gt_W": float(d > w),
            "H": 9,
            "inner": -2,
            "order_max_abs": 0,
        }
        for w, d in [(1, 5), (3, 1)]
    ]
    out = report.summarize_rounds(rows)
    assert out["R"] == 0.5 and out["D_gt_W"] == 0.5
    assert out["T"] == -1
    for row in rows:
        row.update(within=0, W=0)
    out = report.summarize_rounds(rows)
    assert out["R"] is None and out["T"] is None


def test_paired_interval_uses_targets_and_equal_line_weights(tmp_path):
    cfg = settings("exp_003", tmp_path)
    cfg["evaluation"]["bootstrap"] = 40
    rows = [
        {
            "split": "B",
            "line": line,
            "condition": target,
            "control": False,
            "method": method,
            "cells": 128,
            "R": value - i,
        }
        for line, target, value in [("a", "p", 4), ("a", "q", 2), ("b", "p", 7)]
        for i, method in enumerate(cfg["methods"])
    ]
    primary, values = report.primary_interval(rows, cfg)
    assert primary["n_targets"] == 2 and primary["n_conditions"] == 3
    assert primary["estimate"] == [5, 4, 3, 1]
    np.testing.assert_allclose(values[:, -1], 1)
    assert values.shape == (40, 4)
    rows[-1]["R"] = None
    primary, values = report.primary_interval(rows, cfg)
    assert primary["estimate"] is None and primary["excluded"] == [("p", "b")]


def test_column_shuffle_does_not_change_raw_mean():
    class Mean(torch.nn.Module):
        def forward(self, x):
            return x.mean(dim=1)

    x = np.arange(48, dtype=np.float32).reshape(16, 3)
    ids = np.arange(16).reshape(2, 2, 4)
    seeds = np.arange(4).reshape(2, 2)
    ev = {"sizes": [2, 4], "order_atol": 1e-5, "mean_atol": 1e-5}
    metrics, codes = pop_latent.score_batch(
        Mean(), SimpleNamespace(x=x), ids, seeds, ev, "cpu", None, True
    )
    assert set(metrics) == {2, 4}
    assert all(r["inner"] == r["H"] == 0 for r in metrics[4])
    assert "H" not in metrics[2][0]
    np.testing.assert_array_equal(codes[2].numpy(), x[ids.reshape(4, 4)[:, :2]].mean(1))


def test_checkpoint_metadata_must_match(tmp_path):
    cfg = settings("exp_003", tmp_path)
    job = ("A", 17, "pop")
    root = frozen.source_root(cfg) / "runs" / job_id(job)
    root.mkdir(parents=True)
    source = {
        "runtime": {"exp_name": "exp_002"},
        "smoke": False,
        "cells": 128,
        "train": {"epochs": 2},
    }
    history = [{"epoch": 1, "validation": 0.5}, {"epoch": 2, "validation": 0.7}]
    done = {
        "job": job,
        "fingerprint": identity(source, job),
        "data_id": cfg["source"]["data_id"],
        "best": history[0],
        "revision": "abc",
    }
    for name, obj in [("done.json", done), ("config.yaml", source), ("history.json", history)]:
        (root / name).write_text(json.dumps(obj))
    weights = root / "best.pt"
    weights.write_bytes(b"test bytes only")
    _, _, meta = frozen.source_run(cfg, job)
    assert meta["weights_sha256"] == checksum(weights) and meta["best_epoch"] == 1
    done["best"] = history[1]
    (root / "done.json").write_text(json.dumps(done))
    with pytest.raises(ValueError, match="model selection"):
        frozen.source_run(cfg, job)
    done["job"] = ("A", 43, "pop")
    (root / "done.json").write_text(json.dumps(done))
    with pytest.raises(ValueError, match="Wrong source"):
        frozen.source_run(cfg, job)


def test_only_paired_inputs_reach_decoder(tmp_path):
    """A test double records X. The reserved Y must never reach the model."""
    stats = tmp_path / "stats.npz"
    np.savez(
        stats, mean=np.zeros(2), components=np.eye(2), directions=np.eye(2), selected=np.arange(2)
    )
    line = SimpleNamespace(
        x=np.arange(32, dtype=np.float32).reshape(16, 2),
        name="line",
        control="ctrl",
        test={"treatment": None},
        stats_path=stats,
        background_indices=lambda n, rng: np.arange(n),
    )
    data = SimpleNamespace(case="B1", case_index=1, lines=[line], cells=2)
    cfg = settings("exp_004", tmp_path)
    cfg["evaluation"].update(repeats=2, batch_size=1)
    paired = np.array([[[2, 3], [4, 5], [6, 7]], [[8, 9], [10, 11], [12, 13]]])

    class Recorder:
        def eval(self):
            self.received = []

        def reconstruct_from_population(self, x, *args, **kwargs):
            self.received.append(x.numpy())
            return x

    model = Recorder()
    pop_fm_eval.evaluate(
        model, data, cfg, 17, tmp_path, "cpu", paired_draws={"line0_condition0": paired}
    )
    np.testing.assert_array_equal(np.concatenate(model.received), line.x[paired[0, :2]])
    with np.load(tmp_path / "draws.npz") as saved:
        np.testing.assert_array_equal(saved["line0_condition0"][:2], paired[:, :2])


def test_reject_modified_draws_or_mismatched_weights(tmp_path):
    cfg = settings("exp_004", tmp_path)
    paired = frozen.paired_settings(cfg)
    job = ("A", 17, "pop")
    source = {"weights_sha256": "expected"}
    root = tmp_path / "exp_003" / "runs" / job_id(job)
    root.mkdir(parents=True)
    line = SimpleNamespace(name="l", test={"p": (np.arange(140), np.arange(140, 300))})
    data = SimpleNamespace(case_index=0, lines=[line])
    _, _, key, ids, seeds = next(pop_latent.sampling_plan(data, paired))
    np.savez_compressed(root / "draws.npz", **{key: ids, key + "_shuffle": seeds})
    (root / "scores.json").write_text("[]")
    meta = {
        "job": job,
        "fingerprint": identity(paired, job),
        **source,
        "files": {k: checksum(root / k) for k in ["draws.npz", "scores.json"]},
    }
    (root / "done.json").write_text(json.dumps(meta))
    result, _ = frozen.paired_draws(cfg, job, source, data)
    np.testing.assert_array_equal(result[key], ids)
    with pytest.raises(ValueError, match="Incorrect task or source"):
        frozen.paired_draws(cfg, job, {"weights_sha256": "wrong"}, data)
    ids[0, 0, 0] = 299
    np.savez_compressed(root / "draws.npz", **{key: ids, key + "_shuffle": seeds})
    with pytest.raises(ValueError, match="Changed draws"):
        frozen.paired_draws(cfg, job, source, data)
    meta["files"]["draws.npz"] = checksum(root / "draws.npz")
    (root / "done.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="do not match"):
        frozen.paired_draws(cfg, job, source, data)


def test_round_report_rejects_missing_or_duplicate_rows(tmp_path):
    cfg = settings("exp_003", tmp_path)
    cfg["evaluation"].update(repeats=2, sizes=[128])
    obs = {
        "line": "line",
        "condition": "non-targeting",
        "control": True,
        "cells": 128,
        "within": 2,
        "H": 3,
        "inner": 1,
        "order_max_abs": 0,
        "sample_key": "line0_condition0",
    }
    manifest = {"datasets": [{"name": "line", "reports": {"A": {"candidates": ["non-targeting"]}}}]}
    path = tmp_path / "scores.json"
    path.write_text(json.dumps([dict(obs, repeat=i) for i in [0, 1]]))
    _, seeds = report.read_job(cfg, tmp_path, ("A", 17, "raw"), manifest)
    assert seeds[0]["T"] == 0.5 and seeds[0]["R"] is None
    for repeats in [[0], [0, 0], []]:
        path.write_text(json.dumps([dict(obs, repeat=i) for i in repeats]))
        with pytest.raises(ValueError, match="Missing"):
            report.read_job(cfg, tmp_path, ("A", 17, "raw"), manifest)


def test_report_excludes_undefined_pairs_without_losing_distances(tmp_path):
    cfg = settings("exp_003", tmp_path)
    cfg.update(cases=["B1"], seeds=[17, 43])
    cfg["evaluation"].update(repeats=1, sizes=[128], bootstrap=5)
    labels = ["A", "B", "non-targeting"]
    manifest = {"datasets": [{"name": "L", "reports": {"B1": {"candidates": labels}}}]}
    for seed in cfg["seeds"]:
        for method in cfg["methods"]:
            path = tmp_path / job_id(("B1", seed, method))
            path.mkdir()
            rows = []
            for j, label in enumerate(labels):
                control = label == "non-targeting"
                within = 0.0 if seed == 43 and method == "pop" and label != "A" else 2.0
                r = {
                    "line": "L",
                    "condition": label,
                    "control": control,
                    "cells": 128,
                    "within": within,
                    "repeat": 0,
                    "H": 0,
                    "inner": 0,
                    "order_max_abs": 0,
                    "sample_key": f"line0_condition{j}",
                }
                if not control:
                    w0 = 0.0 if seed == 43 and method == "pop" else 2.0
                    w = (within + w0) / 2
                    r.update(W=w, D=4.0, control_within=w0, difference=4.0 - w, D_gt_W=1.0)
                rows.append(r)
            (path / "scores.json").write_text(json.dumps(rows))
    report.latent_report(cfg, tmp_path, tmp_path, manifest)
    metrics = json.loads((tmp_path / "summary.json").read_text())
    assert metrics["records"] == 18
    assert metrics["primary"]["excluded"] == [["B", "L"]]
    assert metrics["primary"]["n_conditions"] == 1
    with (tmp_path / "undefined.csv").open() as f:
        missing = list(csv.DictReader(f))
    assert {(r["condition"], r["ratio"]) for r in missing} == {
        ("B", "R"),
        ("B", "T"),
        ("non-targeting", "T"),
    }
    with (tmp_path / "conditions.csv").open() as f:
        bad = next(r for r in csv.DictReader(f) if r["method"] == "pop" and r["condition"] == "B")
    assert bad["R"] == "" and float(bad["D"]) == 4.0


def test_registered_source_is_read_only_and_sizes_must_be_nested(tmp_path):
    cfg = settings("exp_003", tmp_path)
    cfg["runtime"]["exp_name"] = "exp_002"
    with pytest.raises(ValueError, match="frozen evaluation"):
        frozen.validate_config(cfg)
    cfg["runtime"]["exp_name"] = "exp_003"
    cfg["evaluation"]["sizes"] = [16, 64, 32, 128]
    with pytest.raises(ValueError, match="increase"):
        frozen.validate_config(cfg)
