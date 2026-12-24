"""Draw populations without duplicating cells or changing target weights."""

from __future__ import annotations

import numpy as np
import torch


def _draw(pool, limit, rng):
    if len(pool) == 0:
        raise ValueError("Empty condition")
    if len(pool) <= limit:
        return pool
    return rng.choice(pool, limit, replace=False)


class PopulationBatches:
    """Use explicit held-out conditions and one population per condition for validation."""

    def __init__(self, data, cfg, split, train, valid):
        self.data = data
        self.split = split
        self.cells = cfg["cells"]
        self.fit, self.valid = sorted(train), sorted(valid)
        if (
            not self.valid
            or not self.fit
            or ("control" not in train and cfg.get("benchmark") != "perturbdiff")
            or set(train) & set(valid)
            or (set(train) | set(valid)) & set(data.test)
        ):
            raise ValueError("Empty or overlapping population splits")
        for label, rows in (*train.items(), *valid.items()):
            if min(self.cells, len(rows)) < 2:
                raise ValueError(f"MMD requires at least two cells for {label}")
        self.pools = {
            "fit": [train[k] for k in self.fit],
            "valid": [valid[k] for k in self.valid],
        }
        self._device_x = None
        self._cache_matrix = cfg.get("cache_matrix_on_gpu", False)
        evaluation = cfg["evaluation"]
        rounds = evaluation["rounds"]
        if type(rounds) is not int or rounds < 1:
            raise ValueError("Expected a positive number of evaluation rounds")
        if not data.test:
            raise ValueError("No test conditions")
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
        if role == "valid" and batch == "all":
            batch = len(pools)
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
        if self._cache_matrix and torch.device(device).type == "cuda":
            # Move the expression matrix to the GPU once instead of copying
            # the same cell profiles over PCIe on every training step.
            if self._device_x is None:
                self._device_x = torch.tensor(self.data.x, device=device)
            index = torch.as_tensor(plans, device=device)
            if not np.any(plans < 0):
                for step in index:
                    yield [self._device_x[step]], None
                return
        for i, step in enumerate(plans):
            lengths = (step >= 0).sum(axis=1)
            # -1 is only a marker in the index array. No padding enters the network.
            blocks = []
            for size in np.unique(lengths):
                rows = step[lengths == size, :size]
                if not size or (rows < 0).any():
                    raise ValueError("Invalid population indices")
                if self._device_x is None:
                    blocks.append(torch.from_numpy(self.data.x[rows]).to(device))
                else:
                    # Gather each real population at its own size. No padding is fed to MMD.
                    selected = np.flatnonzero(lengths == size)
                    blocks.append(self._device_x[index[i, selected, :size]])
            yield blocks, None


def population_loss(model, blocks, generator, counts):
    """One optimizer step for the whole batch, with equal weight per population."""
    if counts is not None:
        raise ValueError("Expected log-normalized expression")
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
