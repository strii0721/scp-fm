import json
from types import SimpleNamespace

import numpy as np
import torch

from src.evaluation.exp_031 import evaluate, metrics, summarize
from src.evaluation.pop_diagnosis import DE, read_rows


def test_detection_and_rank_are_disjoint():
    def fixture(top):
        q = np.ones(180)
        q[top] = 0.001
        return DE(q, np.zeros(180), np.arange(180), q, np.asarray(top, dtype=int))

    a = fixture(list(range(116)))
    b = fixture(list(range(100, 155)) + list(range(70)))
    result = metrics(a, b)
    assert np.isclose(result["ov100"], 0.45)
    assert np.isclose(result["below_rank"], 0.25)
    assert np.isclose(result["not_significant"], 0.30)
    assert np.isclose(result["sig100"], 0.70)
    missing = metrics(fixture([]), b)
    assert (
        missing["ov100"] == 0
        and missing["ap"] is None
        and missing["not_significant"] is None
    )


def test_evaluate_real_and_generated_controls(tmp_path):
    cfg = {
        "evaluation": {
            "seed": 12,
            "rounds": 2,
            "comparison_cells": 88,
            "fdr": 0.05,
            "bootstrap": 100,
        }
    }
    x = np.random.default_rng(42).exponential(size=(222, 226)).astype("f")
    x[:60, :115] += 3
    x[60:123, :128] += 2
    data = SimpleNamespace(
        c2=np.arange(123, 222),
        test={"alpha": np.arange(60), "beta": np.arange(60, 123)},
        genes=[f"a{j}" for j in range(226)],
        x=x,
    )

    class Decoder:
        gene_dim = 226

        def __call__(self, p, z):
            return p.mean(1, keepdim=True) + z.abs() * 0.2

    model = SimpleNamespace(encoder=torch.nn.Identity(), decoder=Decoder())
    arms = [("mmd", 17), ("mk_mmd", 17)]
    for loss, seed in arms:
        out = tmp_path / loss / f"seed_{seed}"
        out.mkdir(parents=True)
        evaluate(cfg, data, model, seed, "cpu", out)
    summarize(cfg, tmp_path, arms)
    table = read_rows(tmp_path / "scores.csv")
    assert len(table) == 10
    assert float(table[4]["ov100"]) == 1
    assert len(read_rows(tmp_path / "by_target.csv")) == 20
    assert (
        json.loads((tmp_path / "paired.json").read_text())["mmd"]["ov100"]["n_valid"]
        == 2
    )


def test_audit_uses_actual_measured_denominator_and_checks_next_rank():
    from scripts.audit_exp_031_ranks import inspect_top

    top = np.array([0, 2, 3, -1])
    fc = np.array([np.inf, -np.inf, np.inf, 0])
    zeros = np.array([True, False, False, False])
    r = inspect_top(top, fc, 2, zeros)
    assert r["both_zero_fraction"] == 0.5
    assert r["infinite_fraction"] == 1
    assert r["boundary_infinite_tie"] == 1
    assert inspect_top(top, fc, 3, zeros)["boundary_infinite_tie"] == 0
