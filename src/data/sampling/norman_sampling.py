"""Draw Norman populations without duplicating cells or changing target weights."""

from __future__ import annotations

import numpy as np
import torch

from src.data.benchmarks.norman import NormanSplit


def _draw(pool, limit, rng):
    if len(pool) == 0:
        raise ValueError("Empty Norman condition")
    if len(pool) <= limit:
        return pool
    return rng.choice(pool, limit, replace=False)


class NormanPopulations:
    def __init__(self, data: NormanSplit, cfg, split):
        self.data = data
        self.split = split
        self.cells = cfg["cells"]
        spec = cfg["preprocess"]
        if set(data.train) & set(data.test) or "control" not in data.train:
            raise ValueError("Invalid Norman training conditions")
        for label, rows in data.train.items():
            if min(self.cells, len(rows)) < 2:
                raise ValueError(f"MMD requires at least two cells for {label}")
        # Mirror the Additive task for early stopping. All singles stay in training.
        doubles = sorted(k for k in data.train if "control" not in k.split("+"))
        rng = np.random.default_rng([spec["split_seed"], split])
        rng.shuffle(doubles)
        n = int(len(doubles) * spec["validation_fraction"])
        if not 0 < n < len(doubles):
            raise ValueError("Invalid number of validation conditions")
        self.valid = sorted(doubles[:n])
        self.fit = sorted(set(data.train) - set(self.valid))
        self.pools = {
            key: [data.train[k] for k in names]
            for key, names in (("fit", self.fit), ("valid", self.valid))
        }
        evaluation = cfg["evaluation"]
        rounds = evaluation["rounds"]
        if type(rounds) is not int or rounds < 1:
            raise ValueError("Expected a positive number of Norman evaluation rounds")
        if not data.test:
            raise ValueError("No Norman test conditions")
        # The input stream never uses a model seed. Adding a round leaves earlier
        # draws unchanged, and every model sees the same rows in the same order.
        labels = sorted(data.test)
        self.inputs = [
            {
                label: _draw(
                    data.test[label],
                    self.cells,
                    np.random.default_rng([evaluation["seed"], 0, split, r, index]),
                )
                for index, label in enumerate(labels)
            }
            for r in range(rounds)
        ]

    def plan(self, role, steps, batch, seed):
        rng = np.random.default_rng(seed)
        pools = self.pools[role]
        if role == "valid" and batch != len(pools):
            raise ValueError(
                "Expected one group per validation condition in each batch"
            )
        rows = np.full((steps, batch, self.cells), -1, dtype=np.int64)
        for step in rows:
            for index, group in enumerate(step):
                # Validation covers every condition once. Training continues to
                # sample conditions uniformly and independently for every group.
                pool = (
                    pools[index] if role == "valid" else pools[rng.integers(len(pools))]
                )
                ids = _draw(pool, self.cells, rng)
                group[: len(ids)] = ids
        return rows

    def batches(self, plans, device):
        for step in plans:
            lengths = (step >= 0).sum(axis=1)
            # -1 is only a marker in the index array. No padding enters the network.
            blocks = []
            for size in np.unique(lengths):
                rows = step[lengths == size, :size]
                if not size or (rows < 0).any():
                    raise ValueError("Invalid population indices")
                blocks.append(torch.from_numpy(self.data.x[rows]).to(device))
            yield blocks, None


def population_loss(model, blocks, generator, counts):
    """One optimizer step for the whole batch, with equal weight per population."""
    if counts is not None:
        raise ValueError("Norman uses log-normalized expression")
    total = 0
    weighted = 0
    for block in blocks:
        loss, orth = model.losses(block, generator)
        weighted = weighted + len(block) * loss
        total += len(block)
    if not total:
        raise ValueError("Empty batch")
    # The center orthogonality penalty depends only on the encoder parameters.
    return weighted / total, orth
