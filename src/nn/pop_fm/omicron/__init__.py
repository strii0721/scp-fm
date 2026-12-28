"""Conditional, exact count innovations, in addition to a continuous population code.

The byte string has variable length. It is not a Euclidean flow coordinate.
The decoder never receives the original coordinates or an original count matrix.
"""

import struct
import zlib
from dataclasses import dataclass

import numpy as np

from src.nn.pop_fm.kappa import Allocation, canonical


@dataclass(frozen=True)
class Innovation:
    n: int
    genes: int
    residual: bytes

    @property
    def nbytes(self):
        return 8 + len(self.residual)

    def serialize(self):
        return struct.pack("<II", self.n, self.genes) + self.residual

    @classmethod
    def parse(cls, s):
        return cls(*struct.unpack("<II", s[:8]), s[8:])


def estimate(full, n, columns, extra=False):
    """A deterministic integer predictor; all errors are recorded in the innovation."""
    genes = columns - int(extra)
    if full.ndim != 1 or len(full) < 3 * genes + 2 or not np.isfinite(full).all():
        raise ValueError("Expected full gene statistics and two depth moments")
    mean, p, v = np.split(np.array(full[: 3 * genes], dtype=float), 3)
    g = len(mean)
    ld, l2 = full[3 * g : 3 * g + 2].astype(float)
    depth = np.exp(np.clip(ld + 0.5 * np.clip(l2 - ld**2, 0, 2), 1, 15))
    m = np.clip(mean, 0, 9.211)
    variance = np.clip(v - m * m, 0, 10)
    rate = (np.expm1(m) + 0.5 * np.exp(m) * variance) * depth / 10000
    t = np.rint(n * rate.clip(0, 65535)).astype("i8")
    prob = np.minimum(np.clip(p, 0, 1), m / np.log1p(10000 / depth))
    k = np.minimum(np.rint(n * prob).astype("i8"), t)
    if extra:
        t = np.r_[t, max(0, round(n * depth) - t.sum())]
        k = np.r_[k, min(n, t[-1])]
    return t, k


def uniform(total, k):
    """Positive-cell baseline, concatenated in gene-major order."""
    idx = np.repeat(np.arange(len(k)), k)
    begins = k.cumsum() - k
    rank = np.arange(len(idx)) - begins[idx]
    divisor = k.clip(1)
    return (total // divisor)[idx] + (rank < (total % divisor)[idx]), idx, rank


def encode(counts, full, extra=False):
    if (
        counts.ndim != 2
        or not counts.size
        or counts.dtype.kind not in "ui"
        or counts.min() < 0
        or counts.max() > 65535
        or len(counts) > 128
    ):
        raise ValueError("Expected 1..128 cells in uint16 count range")
    n, g = counts.shape
    x = canonical(counts).T
    t, k = estimate(full, n, g, extra)
    if len(t) != g:
        raise ValueError("Gene panel does not match")
    total = x.sum(1, dtype=np.int64)
    mask = x > 0
    keep = mask.sum(1)
    baseline, j, rank = uniform(total, keep)
    dev = x[mask] - baseline
    dev = dev[rank < keep[j] - 1]
    # Zigzag and a variable-length escape reduce small integer costs.
    q = 2 * abs(dev) - (dev < 0)
    low = q.clip(max=255).astype("u1")
    high = q[q >= 255].astype("<u4")
    raw = b"".join(
        [
            np.packbits(mask.ravel()).tobytes(),
            (total - t).astype("<i4").tobytes(),
            (keep - k).astype("<i2").tobytes(),
            low.tobytes(),
            high.tobytes(),
        ]
    )
    return Innovation(n, g, zlib.compress(raw, 1))


def decode(code, full, extra=False, seed=17):
    n, g = code.n, code.genes
    raw = zlib.decompress(code.residual)
    t, k = estimate(full, n, g, extra)
    if len(t) != g:
        raise ValueError("Mismatched gene order or panel")
    m = (n * g + 7) // 8
    active = (
        np.unpackbits(np.frombuffer(raw, "u1", count=m), count=n * g)
        .reshape(g, n)
        .astype(bool)
    )
    total = (t + np.frombuffer(raw, "<i4", offset=m, count=g)).clip(0, n * 65535)
    occ = (k + np.frombuffer(raw, "<i2", offset=m + 4 * g, count=g)).clip(0, n)
    occ = np.minimum(total, np.maximum(occ, total > 0))
    keep = active.sum(1)
    base, j, rank = uniform(total, keep)
    inc = rank < keep[j] - 1
    last = ~inc
    size = int(inc.sum())
    off = m + 6 * g
    a = np.frombuffer(raw, "u1", offset=off, count=size).astype("i8")
    a[a == 255] = np.frombuffer(raw, "<u4", offset=off + size)
    v = (a // 2 + a % 2) * (1 - 2 * (a % 2))
    dev = np.zeros_like(base)
    dev[inc] = v
    dev[last] = -np.bincount(j[inc], weights=v, minlength=g)[j[last]].astype("i8")
    proto = np.zeros((g, n), dtype=np.int32)
    proto[active] = np.maximum(1, base + dev)
    y = proto.T.copy()
    if np.array_equal(keep, occ) and np.array_equal(total, y.sum(0)):
        return y
    return Allocation(y, seed).transfer(np.stack((total / n, occ / n)))
