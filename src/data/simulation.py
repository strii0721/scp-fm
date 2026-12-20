"""The four nonnegative population families specified in Pop-FM §4.2."""

from __future__ import annotations

from itertools import product

import numpy as np

WIDTH = {"variance": 1, "correlation": 2, "shape": 1, "state": 3}


def draw(case, eta, n, rng, reference=(0, 1)):
    """Draw independent populations. eta is a vector with one value per population."""
    t = np.atleast_1d(np.asarray(eta, dtype=np.float64))[:, None]
    if np.any(np.abs(t) > 1):
        raise ValueError("eta must be in [-1,1]")
    size = (len(t), n)

    def sign(prob=0.5):
        return np.where(rng.random(size) < prob, 1, -1)

    if case == "variance":
        columns = [2 + (1 + t / 2) * sign()]
    elif case == "shape":
        p = (3 + t) / 4
        columns = [2 + (rng.random(size) < p) * sign() / np.sqrt(p)]
    elif case == "correlation":
        a = sign()
        b = a * sign((1 + t) / 2)
        columns = [2 + a, 2 + b]
    elif case == "state":
        z, a = sign(), sign()
        b = z * a * sign((1 + t) / 2)
        columns = [2 + z, 2 + a, 2 + b]
    else:
        raise ValueError(case)
    return np.stack(columns + [np.full(size, v) for v in reference], axis=-1).astype(np.float32)


def fixed_pair(n=128, reference=(0, 1)):
    """Construct Fig. 3 exactly. Do not use these deterministic counts for sampled distances."""
    rows = np.asarray(list(product((-1, 1), repeat=3)))
    populations = []
    for eta in (-0.75, 0.75):
        counts = n * (1 + eta * rows.prod(axis=1)) / 8
        if not np.all(counts == np.round(counts)):
            raise ValueError("Fixed example requires integer combination counts")
        x = np.repeat(2 + rows, counts.astype(int), axis=0)
        populations.append(np.column_stack([x, np.tile(reference, (n, 1))]))
    return np.asarray(populations, dtype=np.float32)


class Simulation:
    def __init__(self, cfg, case):
        self.case = case
        self.spec = cfg["simulation"]
        self.cells = cfg["cells"]
        self.gene_dim = WIDTH[case] + len(self.spec["reference"])

    def batch(self, split, batch_size, rng):
        eta = rng.choice(self.spec[split], size=batch_size)
        return draw(self.case, eta, self.cells, rng, self.spec["reference"])
