"""Evaluate frozen EXP_058 on the second member of each archived pair."""

import numpy as np

from src.evaluation.pop_fm.reconstruction.fixed_resampling import (
    fresh_stream,
    new_reference,
    report,
    score_selected,
)

__all__ = ["evaluate", "fresh_stream", "other_input", "report"]


def other_input(cfg, data, line):
    ids = data.inputs.input_ids
    c, r, n = ids.shape
    pair = np.stack([data.pairs[k][:, :r] for k in data.labels])
    if pair.shape != (c, 2, r, n) or not np.array_equal(pair[:, 0], ids):
        raise ValueError("Wrong input member or order")
    merged = pair.transpose(0, 2, 1, 3).reshape(c, r, 2 * n)
    if not np.all(np.diff(np.sort(merged, axis=2), axis=2) > 0):
        raise ValueError("Repeated or shared cells within a pair")
    return new_reference(cfg, pair[:, 1], line)


def evaluate(cfg, data, models, li, home, device):
    y = other_input(cfg, data, li)
    return score_selected(cfg, data, li, home, device, y, prior=data.inputs.input_ids)
