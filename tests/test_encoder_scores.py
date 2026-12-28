"""Independent checks of ranking, model separation, weighting and stress."""

from itertools import combinations
from types import SimpleNamespace

import numpy as np
import torch

from src.data.pop_fm.encoder_inputs import Line
from src.evaluation.pop_fm.encoder.metrics import (
    bootstrap,
    checks,
    line_scores,
    nearest,
    ordering,
    stress,
    stress_terms,
)
from src.evaluation.pop_fm.encoder.reference import compute_round, plans
from src.evaluation.pop_fm.encoder.report import bulk
from src.evaluation.pop_fm.encoder.score import score_line
from src.nn.pop_fm.alpha.encoder_study import build_encoder
from src.utils.config import load_config


def naive_order(d, m, q):
    values = []
    for a, b in ((d, m), (d.T, m.T)):
        for j, k in combinations(set(range(len(a))) - {q}, 2):
            if a[q, j] == a[q, k]:
                continue
            if b[q, j] == b[q, k]:
                values.append(0.5)
            else:
                values.append(float((a[q, j] < a[q, k]) == (b[q, j] < b[q, k])))
    return values


def test_ranking_ties_and_two_directions():
    rng = np.random.default_rng(413)
    d = rng.integers(1, 7, (3, 2, 3, 4, 4))
    m = rng.integers(1, 7, d.shape)
    q = np.array(
        [
            np.mean([v for i in range(4) for v in naive_order(a, b, i)])
            for a, b in zip(d.reshape(-1, 4, 4), m.reshape(-1, 4, 4), strict=True)
        ]
    ).reshape(3, 2, 3)
    actual, ties, missing = ordering(d, m, simulation=True)
    np.testing.assert_allclose(actual, q)
    assert ties > 0 and missing == 0
    a = d[0, 0, 0]
    b = m[0, 0, 0]
    np.testing.assert_allclose(
        ordering(a, b, simulation=False)[0],
        [np.mean(naive_order(a, b, i)) for i in range(4)],
    )
    np.fill_diagonal(b, 500)
    np.testing.assert_allclose(ordering(d, m, simulation=True)[0], q)
    a = np.ones((3, 3))
    np.testing.assert_allclose(nearest(a), 1 / 3)
    np.testing.assert_array_equal(nearest(1 - np.eye(3)), 1.0)
    perfect = ordering(d, d, simulation=True)[0]
    np.testing.assert_allclose(perfect, 1.0)
    np.testing.assert_allclose(ordering(d, -d, simulation=True)[0], 0.0)
    np.testing.assert_allclose(ordering(d, d * 0, simulation=True)[0], 0.5)


def test_stress_calibrated_on_validation_only():
    sequence = []
    for n, k in ((5, 1), (6, 2), (7, 3)):
        v = np.ones((2, n, n))
        vt = v.copy()
        vt[:, np.arange(n), np.arange(n)] = 7000  # excluded
        sequence.append(
            stress_terms(
                {"valid_w2": v * k, "real_w2": v}, {"validation": vt, "real": vt * 2}
            )
        )
    assert stress(sequence) == {"scale": 2.0, "stress": 3.0}
    assert stress([(10.0, 5.0, np.array([6.0]), np.array([3.0]))])["stress"] == 0
    assert stress([(0.0, 0.0, np.array([6.0]), np.array([3.0]))])["stress"] is None
    assert stress([(3.0, 1.0, np.array([0.0]), np.array([3.0]))])["stress"] is None


def test_paired_bootstrap_and_aggregation():
    lines = np.repeat(["a", "b", "c"], [26, 23, 22])
    target = np.r_[np.arange(26), np.arange(23), np.arange(22)]
    scores = np.zeros((71, 6, 8))
    scores[lines == "a"] = 1
    scores[:, 0, :] += 0.1
    spec = load_config("configs/experiments/exp_079.yaml")["study"]["bootstrap"]
    avg, pt, lower, threshold, rank = bootstrap(scores, lines, target, spec)
    assert rank == 125 and lower.shape == (5, 8)
    np.testing.assert_allclose(pt[1:], 0.1)
    np.testing.assert_allclose(lower[1:], 0.1)
    np.testing.assert_allclose(avg[1:], 1 / 3)
    np.testing.assert_allclose(threshold[0, 3], np.mean([1 / 26, 1 / 23, 1 / 22]))


def test_full_evaluation_on_toy_inputs():
    cfg = load_config("configs/experiments/exp_079.yaml")
    cfg["study"]["rounds"] = 2
    cfg["model"].update(num_centers=3, latent_dim=8, enc_hidden_dim=12)
    cfg["cells"] = 16
    cfg["preprocess"]["expected_genes"] = 20
    data = np.random.default_rng(39).random((256, 20), dtype=np.float32)
    part = SimpleNamespace(
        validation={"a": np.arange(192, 224), "b": np.arange(224, 256)},
        draws={
            k: np.arange(i * 64, (i + 1) * 64).reshape(2, 2, 16)
            for i, k in enumerate("ABC")
        },
    )
    line = Line(cfg["preprocess"]["datasets"][0]["name"], part, data)
    p = plans(line, 0, cfg)
    raw = [compute_round(line, p, cfg, r) for r in range(2)]
    ref = {k: np.stack([s[k] for s in raw]) for k in raw[0]}
    with torch.inference_mode():
        test = score_line(
            cfg, line, 0, build_encoder(cfg, "full", 43), torch.device("cpu")
        )
    scores, _meta = line_scores(ref, test)
    assert scores.shape == (2, 3, 8) and np.isfinite(scores).all()
    assert checks(ref).shape == (2, 3, 4)
    assert stress([stress_terms(ref, test)])["stress"] > 0
    raw_score, _ = line_scores(ref, bulk(ref))
    np.testing.assert_allclose(raw_score[:, :, :3], 1 / 3)
    np.testing.assert_allclose(raw_score[:, :, 4:7], 0.5)


def test_summary_from_checkpoints_and_shared_draws(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    import pytest

    from src.cli.pop_fm.encoder.train import fit
    from src.evaluation.pop_fm.encoder import reference
    from src.evaluation.pop_fm.encoder.report import summarize
    from src.evaluation.pop_fm.encoder.score import score
    from src.review.epsilon.shared import read

    # Two small lines share the same query targets. A paired bootstrap
    # replicate always includes at least one query from each line.
    cfg = load_config("configs/experiments/exp_079.yaml")
    pp = cfg["preprocess"]
    pp["datasets"] = pp["datasets"][:2]
    pp["expected_targets"]["test"] = 3
    pp["expected_genes"] = 20
    cfg["study"].update(rounds=2, seeds=[17, 43], nonlinear_hidden=10)
    cfg["study"]["bootstrap"].update(resamples=800, chunk=61)
    cfg["train"].update(epochs=2, min_epochs=2, steps_per_epoch=2, warmup_steps=1)
    cfg["model"].update(num_centers=3, latent_dim=8, enc_hidden_dim=12)
    cfg["cells"] = 16
    rng = np.random.default_rng(6)
    lines = []
    for d in pp["datasets"]:
        pp["expected_conditions"][d["name"]][-1] = 3
        split = SimpleNamespace(
            validation={"a": np.arange(192, 224), "b": np.arange(224, 256)},
            fit={"train": np.arange(256, 300)},
            draws={
                k: np.arange(i * 64, (i + 1) * 64).reshape(2, 2, 16)
                for i, k in enumerate("ABC")
            },
        )
        lines.append(Line(d["name"], split, rng.random((300, 20), dtype=np.float32)))
    monkeypatch.setattr(reference, "load_lines", lambda _: lines)
    monkeypatch.setattr(
        reference, "ProcessPoolExecutor", lambda **_: ThreadPoolExecutor(max_workers=1)
    )
    monkeypatch.setattr(reference, "_context", None, raising=False)
    reference.reference(cfg, tmp_path, "signature", "ref", 1)
    for method in cfg["study"]["models"]:
        for seed in cfg["study"]["seeds"]:
            dest = tmp_path / "runs" / method / f"seed_{seed}"
            args = (
                lines,
                cfg,
                method,
                seed,
                dest,
                "signature",
                "rev",
                torch.device("cpu"),
            )
            fit(*args)
            score(*args)
    summarize(cfg, tmp_path, "signature", "summary")
    data = read(tmp_path / "summary" / "results.json")
    assert data["trained"] == 10 and data["conditions"] == 6 and data["targets"] == 3
    assert len(data["comparisons"]) == 40
    assert data["bootstrap"]["lower_rank"] == 1
    assert data["results"]["pseudobulk"]["C_4"] == 0.5
    assert data["results"]["pseudobulk"]["R_c"] == pytest.approx(1 / 3)
    assert len(data["results"]) == 6 and all(
        v["Stress"] >= 0 for v in data["results"].values()
    )
    from scripts.verify_pop_fm_079 import variance_order, verify

    audit = verify(tmp_path, cfg)
    assert audit["stress_pairs"] == {"test": 24, "validation": 4}
    assert audit["comparisons"] == 40
    diagnostic = variance_order(tmp_path, cfg)
    assert sum(diagnostic["valid_pairs"]) == 6 * 2 * 24
    np.testing.assert_allclose(
        np.mean(diagnostic["full_agreement_by_query"]), data["results"]["full"]["C_v"]
    )
    # An altered run must never silently contaminate a report.
    (dest / "distances" / (lines[0].name + ".npz")).write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Changed distance file"):
        summarize(cfg, tmp_path, "signature", "summary")
