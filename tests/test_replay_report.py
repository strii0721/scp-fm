"""Tiny EXP_011 archives, with unequal cell-line sizes and crossing distances."""

import csv

import numpy as np
import pytest

from src.evaluation.replay_report import summarize


@pytest.fixture
def sample(tmp_path):
    cfg = {
        "cases": ["B1", "B2"],
        "seeds": [17, 43],
        "sources": ["exp_002", "exp_006", "exp_009", "exp_010"],
        "evaluation": {"repeats": 2, "reference": {"repeats": 4, "quantile": 0.75}},
        "preprocess": {
            "datasets": [{"name": "X"}, {"name": "Y"}],
            "expected_folds": [[1, 1], [1, 0]],
            "control_label": "ctrl",
        },
    }
    root, dest = tmp_path / "runs", tmp_path / "summary"
    jobs = []
    for case, line, cond, key, x, change in (
        ("B1", "X", "a", "line0_condition0", 4, 4),
        ("B2", "X", "b", "line0_condition0", 8, -4),
        ("B1", "Y", "a", "line1_condition0", 2, -2),
    ):
        for i, seed in enumerate(cfg["seeds"]):
            jobs.append(
                {
                    "case": case,
                    "seed": seed,
                    "line": line,
                    "condition": cond,
                    "sample_key": key,
                }
            )
            folder = root / f"{case}_pop_{seed}" / key
            folder.mkdir(parents=True)
            model = np.zeros((4, 2, 4, 2))
            real = np.zeros((2, 4, 4, 2))
            for r in range(2):
                for scheme in range(4):
                    base = x + 2 * (i + r) + 100 * scheme
                    # A different source is best for each scheme.
                    for src in range(4):
                        v = base + (src - scheme) % 4
                        model[src, r, scheme] = [v, v + change]
                    real[r, :, scheme] = (
                        base - 2 + np.array([[0, 4], [2, 2], [3, 5], [9, 1]])
                    )
            np.savez(folder / "replay.npz", model=model, real=real[:, :, ::2])
            np.savez(folder / "ot.npz", real=real[:, :, 1::2])
    return cfg, jobs, root, dest


def test_scheme_order_and_weighting(sample):
    cfg, jobs, root, dest = sample
    rows = summarize(cfg, jobs[::-1], root, dest)
    assert len(rows) == 16
    for row in rows:
        i = "ABCD".index(row["scheme"])
        j = cfg["sources"].index(row["source"])
        shift = (j - i) % 4
        assert row["input"] == row["t_model"] == 6 + 100 * i + shift
        assert row["holdout"] == 5 + 100 * i + shift
        # The replicate maxima are 4, 2, 5, 9 plus the common offset.
        assert row["tau"] == 9 + 100 * i
        assert row["reference_rank"] == 3 and row["model_rank"] == shift + 1
        assert row["supported"]
        assert row["delta_input"] == row["delta_holdout"] == shift - (-i) % 4
        assert row["delta_t_model"] == shift - (-i) % 4
    for name, count in {
        "overall": 16,
        "cell_lines": 32,
        "conditions": 48,
        "draws": 192,
        "reference": 16,
    }.items():
        with (dest / f"{name}.csv").open() as f:
            saved = list(csv.DictReader(f))
        assert len(saved) == count
    cfg["evaluation"]["reference"]["quantile"] = 0.25
    second = summarize(cfg, jobs, root, dest)
    assert [r["supported"] for r in second[:4]] == [True, False, False, False]


@pytest.mark.parametrize(
    "issue", ["missing_seed", "missing_condition", "duplicate", "key", "control"]
)
def test_invalid_roster(sample, issue):
    cfg, jobs, root, dest = sample
    if issue == "missing_seed":
        jobs.pop()
    elif issue == "missing_condition":
        del jobs[-2:]
    elif issue == "duplicate":
        jobs.append(jobs[0])
    elif issue == "key":
        jobs[1]["sample_key"] = "different"
    elif issue == "control":
        jobs[0]["condition"] = "ctrl"
    with pytest.raises(ValueError):
        summarize(cfg, jobs, root, dest)
    assert not dest.exists()


@pytest.mark.parametrize(
    "file,field", [("ot", "real"), ("replay", "model"), ("replay", "real")]
)
@pytest.mark.parametrize("issue", ["short", "nan", "negative"])
def test_bad_scores(sample, file, field, issue):
    cfg, jobs, root, dest = sample
    path = root / "B1_pop_17" / "line0_condition0" / f"{file}.npz"
    with np.load(path) as f:
        payload = dict(f)
    if issue == "short":
        payload[field] = payload[field][:-1]
    else:
        payload[field].flat[0] = np.nan if issue == "nan" else -1
    np.savez(path, **payload)
    with pytest.raises(ValueError, match="Invalid"):
        summarize(cfg, jobs, root, dest)
    assert not dest.exists()
