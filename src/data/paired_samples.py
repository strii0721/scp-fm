"""Disjoint expression samples for within-condition supervision.

Row 0 is reserved for padding. The remaining compact indices are assigned only
to train/validation cells and are identical for both members of a comparison.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch


class SupervisedBatch(NamedTuple):
    x: torch.Tensor
    target: torch.Tensor
    mask: torch.Tensor


@dataclass(frozen=True)
class DrawPlan:
    ids: np.ndarray
    digest: str
    minimum: int
    maximum: int
    cells: int


def sample_pairs(pools, seed, steps, size, limit):
    """Pick a line and condition uniformly and split a single draw of 2n cells."""
    rng = np.random.default_rng(seed)
    ids = np.zeros((steps, size, 2, limit), dtype=np.int64)
    for pair in ids.reshape(-1, 2, limit):
        line = pools[rng.integers(len(pools))]
        pool = line[rng.integers(len(line))]
        n = min(limit, len(pool) // 2)
        if not n:
            raise ValueError("Disjoint supervision needs at least two cells")
        pair[:, :n] = rng.choice(pool, 2 * n, replace=False).reshape(2, n)
    lengths = np.count_nonzero(ids[:, :, 0], axis=-1)
    return DrawPlan(
        ids,
        hashlib.sha256(ids).hexdigest(),
        int(lengths.min()),
        int(lengths.max()),
        int(lengths.sum()),
    )


class PairedSamples:
    """Keep the eligible rows on the training device and move only draw indices."""

    def __init__(self, data, spec, seed, device, chunk_size):
        if spec["supervision"] not in {"same", "independent"} or chunk_size < 1:
            raise ValueError("Invalid paired sampling configuration")
        self.same = spec["supervision"] == "same"
        self.size, self.limit = spec["batch_size"], data.cells
        self.seed, self.steps = seed, spec["steps_per_epoch"]
        self.train, valid = [], []
        indices = []
        offset = 1
        for line in data.lines:
            rows = np.sort(np.concatenate([*line.train, *line.validation]))
            if (
                not len(rows)
                or rows[0] < 0
                or rows[-1] >= len(line.x)
                or np.any(rows[1:] == rows[:-1])
            ):
                raise ValueError("Repeated or invalid training/validation cells")
            indices.append(rows)
            for dest, pools in ((self.train, line.train), (valid, line.validation)):
                dest.append([np.searchsorted(rows, p) + offset for p in pools])
            offset += len(rows)
        self.validation = sample_pairs(
            valid, [seed, 0, 74], spec["validation_batches"], self.size, self.limit
        )
        if self.validation.minimum != self.limit:
            raise ValueError("Validation must use two full populations")
        self.table = torch.empty(
            (offset, data.gene_dim), dtype=torch.float32, device=device
        )
        self.table[0].zero_()
        offset = 1
        for line, rows in zip(data.lines, indices, strict=True):
            for start in range(0, len(rows), chunk_size):
                part = rows[start : start + chunk_size]
                self.table[offset : offset + len(part)].copy_(
                    torch.from_numpy(line.x[part])
                )
                offset += len(part)

    def epoch(self, epoch):
        return sample_pairs(
            self.train, [self.seed, 0, epoch, 31], self.steps, self.size, self.limit
        )

    def batches(self, plan, *, validation=False):
        # Both arms always validate against a second, non-overlapping sample.
        for ids in torch.from_numpy(plan.ids).to(self.table.device).unbind():
            inputs, other = ids.unbind(dim=1)
            x = self.table.index_select(0, inputs.flatten()).view(*inputs.shape, -1)
            if self.same and not validation:
                target = x
            else:
                target = self.table.index_select(0, other.flatten()).view_as(x)
            yield SupervisedBatch(x, target, inputs != 0)
