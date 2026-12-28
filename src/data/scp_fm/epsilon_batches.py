"""Independent control and response population streams over the entire training fold."""

import numpy as np
import torch

from src.data.scp_fm.epsilon_cellflow import gene_features, target_ids
from src.nn.sc_fm.epsilon_flow import (
    batched_codes,
    cell_features,
    conditions,
    grouped_distances,
)


class PopulationBatches:
    def __init__(self, model, train, cfg, seed):
        self.n = model.capacity
        self.b = cfg["train"]["b_cond"]
        self.k = cfg["train"]["k_pop"]
        self.device = model.device
        self.rng = np.random.default_rng(seed)
        self.names = sorted(set(train.labels) - {"control"})
        if not 1 <= self.b <= len(self.names) or self.k < 2:
            raise ValueError("Check distinct conditions and replicate counts")
        self.ctrl = np.flatnonzero(train.labels == "control")
        self.rows = [np.flatnonzero(train.labels == name) for name in self.names]
        self.targets = target_ids(self.names, train.symbols, self.device)
        self.used = np.zeros(len(train.labels), dtype=bool)
        self.draws = np.zeros(len(self.names), dtype=np.int64)
        x = torch.as_tensor(train.expression, device=self.device)
        self.features, self.hvg = gene_features(
            x[self.ctrl], cfg["sc_fm"]["control_features"]
        )
        self.h, self.values = cell_features(model, x, cfg["encoding"]["fit_block"])
        self.anchor = self._codes(self.ctrl[None])[0]
        self.scale, self.bandwidth = self._statistics()
        self.queue = []

    def _codes(self, rows):
        return batched_codes(
            self.h, self.values, torch.as_tensor(rows, device=self.device)
        )

    def _many(self, pool, count):
        if len(pool) < self.n:
            return self.rng.choice(pool, size=(count, self.n), replace=True)
        return np.stack(
            [self.rng.choice(pool, size=self.n, replace=False) for _ in range(count)]
        )

    @torch.no_grad()
    def _statistics(self):
        # Fit a single global unit for velocity and a single kernel bandwidth,
        # using every training condition. The metric remains Frobenius up to scale.
        variances, distances = [], []
        a, b = torch.triu_indices(self.k, self.k, offset=1, device=self.device)
        for pool in self.rows:
            target = self._codes(self._many(pool, self.k))
            source = self._codes(self._many(self.ctrl, self.k))
            variances.append((target - source).square().mean())
            distances.append(grouped_distances(target[None])[0, a, b])
        scale = float(torch.stack(variances).mean().sqrt())
        median_sq = float(torch.cat(distances).median()) / scale**2
        if not np.isfinite([scale, median_sq]).all() or min(scale, median_sq) <= 0:
            raise ValueError("Degenerate training population statistics")
        return scale, median_sq

    def _conditions(self):
        # Shuffled passes through all perturbations. At a pass boundary, put
        # conditions already present in this step later in the new permutation.
        if len(self.queue) < self.b:
            perm = self.rng.permutation(len(self.rows)).tolist()
            self.queue.extend(sorted(perm, key=set(self.queue).__contains__))
        result, self.queue = self.queue[: self.b], self.queue[self.b :]
        return result

    def draw(self):
        indices = self._conditions()
        self.draws[indices] += 1
        a = self._many(self.ctrl, self.k * self.b)
        y = np.concatenate([self._many(self.rows[i], self.k) for i in indices])
        self.used[a] = True
        self.used[y] = True
        p0 = (self._codes(a) - self.anchor) / self.scale
        p1 = (self._codes(y) - self.anchor) / self.scale
        ids = self.targets[indices].repeat_interleave(self.k, 0)
        return p0, p1, *conditions(self.features, ids)

    def coverage(self):
        return {
            "cells": int(self.used.sum()),
            "available": len(self.used),
            "controls": int(self.used[self.ctrl].sum()),
            "conditions": {
                k: int(v) for k, v in zip(self.names, self.draws, strict=True)
            },
        }
