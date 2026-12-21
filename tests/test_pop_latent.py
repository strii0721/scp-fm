"""CPU checks for the frozen Pop-FM encoder and EXP_001's R decision."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.cli.run_pop_fm_val import job_id
from src.evaluation import latent_report as report
from src.evaluation import pop_latent


@pytest.fixture
def cfg():
    return {
        "cases": ["B1"],
        "seeds": [17, 43, 89],
        "methods": ["pop"],
        "cells": 128,
        "preprocess": {"control_label": "ctrl"},
        "evaluation": {
            "sizes": [128],
            "repeats": 2,
            "batch_size": 2,
            "seed": 12121,
            "bootstrap": 80,
        },
    }


def test_opposite_pools_and_ratio_after_averaging_rounds():
    x, y, x0, y0 = (torch.tensor([[v, 0.0]]) for v in (2, 3, 0, 1))
    result = pop_latent.distances(x, y, (x0, y0))
    assert {k: v.item() for k, v in result.items()} == {"Wc": 1, "W0": 1, "W": 1, "D": 5}
    rows = [{"Wc": w, "W0": w, "W": w, "D": d} for w, d in [(1, 5), (3, 1)]]
    assert report.summarize_rounds(rows)["R"] == 0.5
    assert report.summarize_rounds([rows[1]])["R"] == pytest.approx(-2 / 3)
    assert report.summarize_rounds([{"Wc": 0, "W0": 0, "W": 0, "D": 1}])["R"] is None


def test_shared_control_draws_and_nested_sizes(cfg, tmp_path):
    class Encoder(torch.nn.Module):
        def forward(self, x):
            return x.mean(dim=1, keepdim=True)

    cfg["cells"] = 4
    cfg["evaluation"].update(sizes=[2, 4], repeats=5)
    line = SimpleNamespace(
        name="L",
        control="ctrl",
        x=np.arange(48, dtype=np.float32).reshape(48, 1),
        test={
            "ctrl": (np.arange(8), np.arange(8, 16)),
            "p": (np.arange(16, 24), np.arange(24, 32)),
            "q": (np.arange(32, 40), np.arange(40, 48)),
        },
    )
    data = SimpleNamespace(case="B1", case_index=1, lines=[line])
    pop_latent.evaluate(Encoder(), data, cfg, tmp_path, "cpu")
    rows = json.loads((tmp_path / "scores.json").read_text())
    assert len(rows) == 2 * 2 * 5
    with np.load(tmp_path / "draws.npz") as draws:
        assert len(draws.files) == 3
        control = draws["line0_condition0"]
        assert control.shape == (2, 5, 4)
        for row in rows:
            n, r = row["cells"], row["repeat"]
            ids = draws[row["sample_key"]]
            assert np.isin(ids[0, r], line.test[row["condition"]][0]).all()
            assert np.isin(ids[1, r], line.test[row["condition"]][1]).all()
            x, y = ids[:, r, :n].mean(axis=1)
            a, b = control[:, r, :n].mean(axis=1)
            assert row["Wc"] == (x - y) ** 2
            assert row["W0"] == (a - b) ** 2
            assert row["W"] == (row["Wc"] + row["W0"]) / 2
            assert row["D"] == ((x - b) ** 2 + (y - a) ** 2) / 2


def test_only_full_size_in_split_b_and_whole_target_resampling(cfg):
    def score(line, gene, r, split="B", cells=128):
        return {"line": line, "condition": gene, "R": r, "split": split, "cells": cells}

    rows = [
        score("a", "p", 2),
        score("a", "q", 4),
        score("b", "p", 6),
        score("b", "q", None),
        score("a", "p", -1, split="A"),
        score("a", "p", -1, cells=64),
    ]
    primary, values = report.primary_interval(rows, cfg, ["a", "b"])
    assert primary["estimate"] == 4.5
    assert primary["n_targets"] == 2 and primary["n_conditions"] == 3
    assert primary["excluded"] == [("q", "b")]
    assert primary["supported"] is True
    assert primary["resampled_empty_lines"] > 0
    assert values.shape == (80,)
    assert set(values) == {4, 4.5}
    np.testing.assert_allclose(primary["ci"], np.quantile(values, [0.025, 0.975]))
    primary, _ = report.primary_interval([score("a", "p", 0)], cfg, ["a"])
    assert primary["ci"] == [0, 0] and primary["supported"] is False


def test_missing_line_cannot_be_silently_dropped(cfg):
    seeds = []
    for line in ("a", "b"):
        for seed in cfg["seeds"]:
            w = 0 if line == "b" and seed == 89 else 1
            seeds.append(
                dict(
                    split="B",
                    method="pop",
                    cells=128,
                    line=line,
                    condition="p",
                    seed=seed,
                    **report.summarize_rounds([{"Wc": w, "W0": w, "W": w, "D": 2}]),
                )
            )
    conditions, by_line, overall = report.summarize_seeds(seeds, cfg, ["a", "b"])
    assert [row["R"] for row in by_line] == [1, None]
    assert overall[0]["R"] is None
    primary, values = report.primary_interval(conditions, cfg, ["a", "b"])
    assert primary["missing_lines"] == ["b"] and not values.size
    assert primary["estimate"] is primary["ci"] is primary["supported"] is None
    with pytest.raises(ValueError, match="Missing or duplicate seeds"):
        report.summarize_seeds(seeds[:-1], cfg, ["a", "b"])


def test_report_excludes_condition_with_one_undefined_seed(cfg, tmp_path):
    manifest = {"datasets": [{"name": "L", "reports": {"B1": {"candidates": ["a", "b", "ctrl"]}}}]}
    for seed, w, d in [(17, 1, 3), (43, 2, 4), (89, 8, 8)]:
        path = tmp_path / job_id(("B1", seed, "pop"))
        path.mkdir()
        rows = []
        for j, label in enumerate(["a", "b"]):
            within = 0 if label == "b" and seed == 43 else w
            for r in range(2):
                rows.append(
                    {
                        "line": "L",
                        "condition": label,
                        "cells": 128,
                        "repeat": r,
                        "sample_key": f"line0_condition{j}",
                        "Wc": 2 * within,
                        "W0": 0,
                        "W": within,
                        "D": d,
                    }
                )
        (path / "scores.json").write_text(json.dumps(rows))

    report.latent_report(cfg, tmp_path, tmp_path, manifest)
    result = json.loads((tmp_path / "summary.json").read_text())
    assert result["records"] == 12
    assert result["primary"]["excluded"] == [["b", "L"]]
    # Average of the three seed-level ratios (2, 1, 0), not a pooled ratio.
    assert result["primary"]["ci"] == [1, 1]
    assert result["overall"][0]["R"] == 1
    with (tmp_path / "undefined.csv").open() as f:
        assert [(r["condition"], r["seed"]) for r in csv.DictReader(f)] == [("b", "43")]
    with (tmp_path / "conditions.csv").open() as f:
        bad = next(r for r in csv.DictReader(f) if r["condition"] == "b")
        assert bad["R"] == "" and float(bad["D"]) == 5
    # Reject a corrupted report containing a double-counted sampling round.
    rows[-1]["repeat"] = 0
    (path / "scores.json").write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="Missing or duplicate rounds"):
        report.read_job(cfg, path, ("B1", 89, "pop"), manifest)
