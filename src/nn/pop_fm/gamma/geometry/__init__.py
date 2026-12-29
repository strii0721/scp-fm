"""Additive distance features for the multi-tag decoder."""

import numpy as np

from src.nn.pop_fm.gamma.multitag import MultiTagMoments, MultiTagCode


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


class GeometricMoments:
    """EXP_087 coordinates for log-CP10k populations. Flat arrays are flow coordinates.

    Compression refers only to the packed representation, not flat float32 vectors.
    The decoder discards appended geometric features. Predicted codes need separate
    validation: a general real vector need not encode a probability measure.
    """

    def __init__(self, genes=6836, weights=None, auxiliary=0.001):
        if weights is None:
            weights = {
                "mean": 3,
                "rad0": 0.5,
                "rad3": 1,
                "rad9": 0.25,
                "rad36": 1,
                "interaction36": 1,
            }
        self.codec = MultiTagMoments(genes)
        self.genes = genes
        self.weights = dict(weights)
        self.auxiliary = float(auxiliary)
        examples = features(np.zeros((1, genes)), self.weights)
        if (
            self.weights.keys() != examples.keys()
            or not self.weights
            or not all(
                np.isfinite(w) and w > 0
                for w in [*self.weights.values(), self.auxiliary]
            )
        ):
            raise ValueError("Expected known fields with finite positive weights")
        self.shapes = [
            (genes,),
            (self.codec.width - 1, genes),
            (self.codec.tags + 1, len(self.codec.tri[0])),
        ]
        self.shapes.extend(examples[k].shape for k in self.weights)
        self.offsets = np.cumsum([0] + [int(np.prod(s)) for s in self.shapes])
        self.size = int(self.offsets[-1])

    def encode(self, x):
        x = np.asarray(x)
        if (
            x.ndim != 2
            or x.shape[1] != self.genes
            or x.dtype not in (np.float32, np.float64)
        ):
            raise ValueError("Expected floating point cells by genes")
        return self.codec.encode(x), features(x, self.weights)

    def flat(self, code):
        c, f = code
        return np.concatenate(
            [self.auxiliary * c.flat()]
            + [float(s) * f[k] for k, s in self.weights.items()]
        )

    def unpack(self, flat):
        """Undo metric scaling; retain float32 for predicted cross moments."""
        a = np.asarray(flat)
        if a.shape != (self.size,) or not np.isfinite(a).all():
            raise ValueError("Invalid coordinates")
        parts = [
            a[i:j].reshape(s)
            for i, j, s in zip(
                self.offsets[:-1], self.offsets[1:], self.shapes, strict=True
            )
        ]
        c = MultiTagCode(*(v / self.auxiliary for v in parts[:3]))
        fields = {
            k: v / self.weights[k] for k, v in zip(self.weights, parts[3:], strict=True)
        }
        return c, fields

    @staticmethod
    def nbytes(code):
        c, f = code
        return c.nbytes + sum(a.nbytes for a in f.values())

    def recover(self, code):
        return self.codec.recover(code[0])

    def sample(self, code, n, rng):
        return self.codec.sample(code[0], n, rng)
