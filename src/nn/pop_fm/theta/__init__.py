"""Additive geometric coordinates for the eta decoder."""

import numpy as np
from src.nn.pop_fm.eta import Eta


def features(x, keys=None):
    """One mean per block, never using other cells to transform a cell."""
    out = {}

    def want(k):
        return keys is None or k in keys

    def add(k, y):
        out[k] = np.atleast_1d(y.mean(axis=0, dtype=np.float64)).astype("f")

    if want("mean"):
        add("mean", x)
    if want("square"):
        add("square", x * x)
    if want("sqrt"):
        add("sqrt", np.sqrt(np.maximum(0, x)))
    for w in [2, 6, 12, 24, 48]:
        key = "phase" + str(w)
        if want(key):
            add(key, np.cos(w * x))
    # Each row of h is a within-cell summary of expression across genes.
    for w in [0, 3, 9, 18, 36]:
        sub = ["rad" + str(w), "interaction" + str(w), "spread" + str(w)]
        if not any(want(k) for k in sub):
            continue
        if w == 0:
            h = np.sqrt(np.mean(x * x, axis=1))
        else:
            h = np.mean(np.cos(w * x), axis=1)
        if want(sub[0]):
            a = h[:, None] * np.geomspace(1, 256, 32)
            add(sub[0], np.concatenate((np.cos(a), np.sin(a)), axis=1))
        if want(sub[1]):
            add(sub[1], h[:, None] * x)
        if want(sub[2]):
            add(sub[2], np.stack([h, h * h, h * h * h], axis=1))
    return out


class Theta:
    def __init__(self, genes, weights, auxiliary=0.001):
        self.codec = Eta(genes)
        self.weights = weights
        self.auxiliary = auxiliary

    def encode(self, x):
        return self.codec.encode(x), features(x, self.weights)

    def flat(self, code):
        c, f = code
        return np.concatenate(
            [self.auxiliary * c.flat()]
            + [float(s) * f[k] for k, s in self.weights.items()]
        )

    def sample(self, code, n, rng):
        return self.codec.sample(code[0], n, rng)
