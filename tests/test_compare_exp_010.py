"""Offline EXP_010 comparison with tiny synthetic archives and historical controls."""

import csv
import hashlib
import json

import numpy as np
import pytest

from scripts import compare_exp_010 as audit
from scripts.compare_pop_series import save
from src.cli.preprocess import digest
from src.preprocess.pop_fm_preprocess import checksum


@pytest.fixture
def pair(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "REPO", tmp_path)
    configs = tmp_path / "configs/experiments"
    configs.mkdir(parents=True)
    for n, model in enumerate(audit.MODELS):
        folder = tmp_path / model
        run = folder / "runs/B1_pop_17"
        run.mkdir(parents=True)
        data = folder / "data"
        cfg = {
            "cases": ["B1"],
            "seeds": [17],
            "methods": ["pop"],
            "cells": 4,
            "model": {"normalize_value_input": False} if n else {},
            "train": {"lr": 0.001},
            "runtime": {"exp_name": model},
            "preprocess": {"control_label": "ctrl", "expected_folds": [[2, 1]], "output_root": n},
            "evaluation": {"repeats": 2, "reference": {"repeats": 2, "quantile": 0.95}},
        }
        manifest = {"datasets": []}
        for line, targets in [("A", ["x", "y"]), ("B", ["z"])]:
            d = data / line
            d.mkdir(parents=True)
            (d / "rows.npz").write_bytes(b"rows")
            (d / "B1.npz").write_bytes(b"pca")
            manifest["datasets"].append(
                {
                    "name": line,
                    "row_hash": checksum(d / "rows.npz"),
                    "reports": {"B1": {"candidates": ["ctrl", *targets]}},
                    "statistics": {"B1": {"sha256": checksum(d / "B1.npz")}},
                }
            )
        manifest["data_id"] = digest(manifest)
        (data / "manifest.json").write_text(json.dumps(manifest))
        for path in (configs / f"{model}.yaml", data / "config.yaml", run / "config.yaml"):
            path.write_text(json.dumps(cfg))
        record = {
            "job": ["B1", 17, "pop"],
            "data_id": manifest["data_id"],
            "encoder_parameters": 3,
            "decoder_parameters": 5,
            "fit": {"key": model, "weights_sha256": f"weights-{n}"},
        }
        draws, ids, refs = [], {}, {}
        scale = 0.5 if n else 1
        for i, (line, label) in enumerate([("A", "x"), ("A", "y"), ("B", "z")]):
            key = f"set{i}"
            ids[key] = np.arange(16).reshape(2, 2, 4) + 16 * i
            refs[key + "_positions"] = np.arange(16).reshape(2, 2, 2, 2)
            refs[key + "_sw2"] = np.full((2, 2, 2), 0.35 + n * 1e-7)
            for r in range(2):
                draws.append(
                    {
                        "case": "B1",
                        "seed": 17,
                        "line": line,
                        "condition": label,
                        "repeat": r,
                        "sample_key": key,
                        "draw_hash": hashlib.sha256(ids[key][:, r].tobytes()).hexdigest(),
                        "noise_hash": f"z-{i}-{r}",
                        "generated_input_sw2": scale * [0.2, 0.4, 0.7][i],
                        "generated_holdout_sw2": scale * [0.4, 0.6, 0.1][i],
                    }
                )
        if not n:
            draws = [dict(row, control=False) for row in draws]
            draws.append(dict(draws[0], control=True, condition="ctrl", sample_key="extra"))
            ids["extra"] = ids["set0"] + 64
        else:
            draws.reverse()
        np.savez(run / "draws.npz", **ids)
        np.savez(run / "references.npz", **refs)
        summary = folder / "summary"
        save(summary, "draws.csv", draws)
        (summary / "training.json").write_text(json.dumps([record]))
        decision = {
            "input": 0.5 * scale,
            "holdout": 0.3 * scale,
            "t_model": 0.5 * scale,
            "tau": 0.35 + n * 1e-7,
            "rank": 2,
            "repeats": 2,
            "quantile": 0.95,
            "supported": bool(n),
        }
        (summary / "summary.json").write_text(json.dumps({"sw2": decision}))
    return tmp_path


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_retrained_models_are_paired_by_draw_and_weight_lines_equally(pair):
    dest = pair / "exp_010/analysis"
    audit.compare(pair, check_data_only=True)
    assert not dest.exists()
    audit.compare(pair)
    scores = read(dest / "comparison.csv")
    assert [r["line"] for r in scores] == ["A", "B", "overall"]
    assert scores[0]["exp_002_tau"] == scores[1]["exp_010_supported"] == ""
    assert float(scores[-1]["delta_t_model"]) == pytest.approx(-0.25)
    assert float(scores[-1]["delta_holdout"]) == pytest.approx(-0.15)
    assert scores[-1]["exp_002_supported"] == "False"
    assert scores[-1]["exp_010_supported"] == "True"
    assert len(read(dest / "paired_draws.csv")) == 6
    checks = read(dest / "checks.csv")
    assert len(checks) == 1 and checks[0]["reference_draws"] == "12"
    assert not (pair / "exp_002/analysis").exists()


@pytest.mark.parametrize(
    "error",
    [
        "normalization",
        "train",
        "evaluation",
        "pca",
        "rows",
        "noise_hash",
        "draw_hash",
        "missing",
        "control",
        "ids",
        "positions",
        "reference",
        "threshold",
        "reuse",
    ],
)
def test_comparison_rejects_mismatches(pair, error):
    folder = pair / "exp_010"
    run = folder / "runs/B1_pop_17"
    if error in {"normalization", "train", "evaluation"}:
        path = run / "config.yaml"
        cfg = json.loads(path.read_text())
        if error == "normalization":
            cfg["model"]["normalize_value_input"] = True
        else:
            cfg[error]["seed"] = 10
        path.write_text(json.dumps(cfg))
    elif error in {"pca", "rows"}:
        (folder / "data/A" / ("B1.npz" if error == "pca" else "rows.npz")).write_bytes(b"wrong")
    elif error in {"noise_hash", "draw_hash", "missing", "control"}:
        draws = read(folder / "summary/draws.csv")
        if error == "missing":
            draws.pop()
        elif error == "control":
            draws = [dict(d, control=False) for d in draws]
            draws.append(dict(draws[0], control=True, condition="ctrl"))
        else:
            draws[0][error] = "different"
        save(folder / "summary", "draws.csv", draws)
    elif error == "threshold":
        path = folder / "summary/summary.json"
        item = json.loads(path.read_text())
        item["sw2"]["tau"] += 0.01
        path.write_text(json.dumps(item))
    elif error == "reuse":
        path = folder / "summary/training.json"
        jobs = json.loads(path.read_text())
        jobs[0]["fit"]["key"] = "exp_002"
        path.write_text(json.dumps(jobs))
    else:
        path = run / ("draws.npz" if error == "ids" else "references.npz")
        with np.load(path) as f:
            arrays = dict(f)
        arrays[{"positions": "set0_positions", "reference": "set0_sw2", "ids": "set0"}[error]] += 1
        np.savez(path, **arrays)
    with pytest.raises(ValueError):
        audit.compare(pair, pair / "tables")
    assert not (pair / "tables").exists()
