"""Integration checks for multiple splits and shared X draws."""

import csv
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from src.cli import paired
from src.cli.reconstruction import prepare_all


class Decoder(torch.nn.Module):
    def forward(self, x, noise):
        return noise.abs()


def test_grouped_reference_rounds_and_aggregation(tmp_path):
    calls = []

    def load(root, split, cfg):
        data = NS(
            x=np.ones((20, 3), dtype=np.float32),
            train={"control": np.arange(3)},
            valid={"v": np.arange(3, 6)},
            test={"a": np.arange(6, 11), "b": np.arange(11, 20)},
            eval_genes=np.arange(3),
            genes=np.array(["a", "b", "c"]),
            control=np.arange(3),
            fingerprint="sample",
            groups={"a": f"g{split}", "b": f"h{split}"},
        )
        return data

    dataset = NS(load_split=load, prepare=lambda *args: None)

    def evaluate(pop, pred, folder, r):
        calls.append((pop.split, r))
        for name in ("agg_results.csv", "results.csv", "coverage.json"):
            (folder / name).write_text("demo")
        return {
            label: {"score": float(i + r + pop.split)}
            for i, label in enumerate(pop.data.groups.values())
        }

    ev = NS(METRICS=("score",), evaluate=evaluate)
    cfg = {
        "benchmark": "demo",
        "demo": {"splits": [1, 2]},
        "runtime": {"archive": "data", "dataset_root": str(tmp_path / "root")},
        "evaluation": {"rounds": 2, "seed": 123},
        "train": {"validation_batches": 2, "batch_size": 1, "validation_seed": 234},
        "seeds": [17, 43],
        "cells": 128,
    }
    for loss in ("one", "two"):
        cfg["runtime"]["exp_name"] = loss
        out = tmp_path / loss
        prepare_all(cfg, out, "revision", dataset=dataset)
        stamp = paired._read(out / "prepared.json")
        args = NS(stage="reference", seed=None, split=None)
        paired.execute(args, cfg, out, stamp, None, None, dataset, ev, None)
        for split in [1, 2]:
            key, _, _ = paired._identity(cfg, out, stamp, split)
            pop = paired._load(cfg, split, dataset)
            for seed in cfg["seeds"]:
                dest = paired._run_dir(out, split, seed)
                dest.mkdir(parents=True)
                (dest / "best.pt").write_bytes(b"demo")
                (dest / "fit.json").write_text(json.dumps({"best_epoch": 1}))
                ident = paired.digest([key, seed])
                paired._evaluate(cfg, pop, ev, dest, ident, seed, Decoder(), "cpu")
                with np.load(dest / "round_00" / "reconstructed.npz") as f:
                    assert f["expression"].shape == (2, 128, 3)
                    assert f["labels"].tolist() == ["a", "b"]
        result = paired.summarize(cfg, out, stamp, ev.METRICS)
        assert result["sampled"] == result["pop"]
        assert result["pop"]["h2"]["score"] == 3.5
        assert result["pop"]["g1"]["score"] == 1.5
        with (out / "summary/scores.csv").open() as f:
            assert len(list(csv.DictReader(f))) == 40
    assert len(calls) == 20
    (dest / "round_00" / "results.csv").write_text("changed")
    with pytest.raises(ValueError, match="Invalid evaluation"):
        paired.summarize(cfg, out, stamp, ev.METRICS)


def test_incomplete_metric():
    with pytest.raises(ValueError):
        paired._mean([{"a": {"k": np.inf}}], ["a"], ["k"])
    with pytest.raises(ValueError):
        paired._mean([{"a": {"k": 1.0}}], ["a", "b"], ["k"])
    assert (
        paired._mean([{"a": {"k": None}}, {"a": {"k": 0.0}}], ["a"], ["k"])["a"]["k"]
        is None
    )
