"""Condition-first inference with joint resampling of matched target IDs."""

import json

import numpy as np


def identify(lock, names, role):
    mapping = json.loads(lock.read_text())
    ids = []
    for name in names:
        hits = [k for k, v in mapping.items() if name in v["aliases"]]
        if len(hits) != 1 or mapping[hits[0]]["role"] != role:
            raise ValueError(f"Unknown or ambiguous target: {name}")
        ids.append(hits[0])
    if len(ids) != len(set(ids)):
        raise ValueError("A panel has duplicate intervention IDs")
    return np.array(ids)


class Paired:
    """Equal cell backgrounds. Within each, pool screens and average conditions.

    A target in distinct backgrounds gets the same multiplicity on every draw.
    Additional rows within a background are first averaged for identical IDs.
    """

    def __init__(self, backgrounds, targets, repeats=10000, seed=13700):
        b, l = np.unique(backgrounds, return_inverse=True)
        g, t = np.unique(targets, return_inverse=True)
        if len(l) != len(t) or len(g) < 2 or repeats < 2:
            raise ValueError("Need aligned, distinct targets and multiple replicates")
        self.groups = g
        self.backgrounds = b
        n = len(g)
        r = np.random.default_rng(seed)
        counts = r.multinomial(n, np.ones(n) / n, size=repeats)
        counts = np.vstack([np.ones(n), counts])
        weights = np.zeros((1 + repeats, len(t)))
        keep = np.ones(1 + repeats, bool)
        for i in range(len(b)):
            ix = np.flatnonzero(l == i)
            scale = np.bincount(t[ix], minlength=n)
            draws = counts[:, t[ix]] / scale[t[ix]]
            total = draws.sum(1)
            keep &= total > 0
            weights[:, ix] = draws / total.clip(1)[:, None] / len(b)
        if keep.sum() < 3:
            raise ValueError("Insufficient draws containing all backgrounds")
        self.weights = weights[keep]
        self.repeats = len(self.weights) - 1
        np.testing.assert_allclose(self.weights.sum(1), 1.0)

    def summarize(self, x):
        x = np.asarray(x, float)
        if x.shape[0] != self.weights.shape[1] or not np.all(np.isfinite(x)):
            raise ValueError("One finite measurement per condition required")
        a = self.weights @ x.reshape(len(x), -1)
        r = np.vstack([a[0], np.quantile(a[1:], [0.025, 0.975], axis=0)])
        return r.reshape(3, *x.shape[1:])

    def compare(self, x, arms, contrasts):
        lookup = list(arms)
        if x.ndim < 2 or len(lookup) != x.shape[1] or len(lookup) != len(set(lookup)):
            raise ValueError("Axis 1 must be unique named methods")
        delta = np.stack(
            [x[:, lookup.index(k)] - x[:, lookup.index(h)] for k, h in contrasts],
            axis=1,
        )
        return self.summarize(delta)
