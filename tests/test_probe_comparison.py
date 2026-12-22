"""Coverage for paired differences against the shared EXP_014 control."""

import csv

import pytest

from src.evaluation.probe_comparison import write_pairs

SOURCES = ("exp_002", "exp_012", "exp_013")


def matched(value=1.0, **draw):
    key = {"case": "B1", "line": "a", "condition": "g", "seed": 17, "repeat": 0}
    key.update(draw)
    return [
        {
            **key,
            "source": source,
            "valid_x": 10 if value is not None else 0,
            "valid_y": 6,
            "e_x": None if value is None else (value if i == 3 else 0.25 * i),
            "e_y": 0.25 * i if i != 3 else 0.125,
        }
        for i, source in enumerate((*SOURCES, "pseudobulk"))
    ]


def test_paired_aggregation_and_independent_masks(tmp_path):
    rows = [
        *matched(0),
        *matched(None, repeat=1),
        *matched(1, seed=43),
        *matched(1, seed=43, repeat=1),
        *matched(0.5, condition="h"),
        *matched(2, case="B2", condition="i"),
        *matched(0, line="b"),
    ]
    metrics = write_pairs(reversed(rows), SOURCES, tmp_path)
    # The first condition has mean X control error (0 + 1) / 2 over seeds.
    # Three conditions contribute equally in line a, giving (0.5+0.5+2)/3.
    assert metrics == [
        {"source": s, "delta_x": 0.5 - 0.25 * i, "delta_y": 0.125 - 0.25 * i}
        for i, s in enumerate(SOURCES)
    ]
    with (tmp_path / "paired_draws.csv").open() as f:
        draws = list(csv.DictReader(f))
    assert len(draws) == 7 * len(SOURCES)
    assert draws[1]["e_x_pop"] == draws[1]["e_x_pb"] == draws[1]["delta_x"] == ""
    assert float(draws[1]["delta_y"]) == 0.125
    assert float(draws[2]["e_x_pb"]) == 1.0
    assert float(draws[2]["e_x_pop"]) == 0.0
    with (tmp_path / "paired_metrics.csv").open() as f:
        assert [r["source"] for r in csv.DictReader(f)] == list(SOURCES)


@pytest.mark.parametrize(
    "field,value",
    [
        ("source", "other"),
        ("case", "B2"),
        ("line", "b"),
        ("condition", "h"),
        ("seed", 43),
        ("repeat", 1),
        ("valid_y", 3),
        ("e_x", None),
        ("e_y", float("nan")),
    ],
)
def test_inconsistent_draws(tmp_path, field, value):
    rows = matched()
    rows[0][field] = value
    with pytest.raises(ValueError):
        write_pairs(rows, SOURCES, tmp_path)
    assert not list(tmp_path.iterdir())


def test_missing_duplicate_and_empty_draws(tmp_path):
    rows = matched()
    for invalid in ([], rows[1:], rows[:-1], [*rows, rows[-1]]):
        with pytest.raises(ValueError):
            write_pairs(invalid, SOURCES, tmp_path)
