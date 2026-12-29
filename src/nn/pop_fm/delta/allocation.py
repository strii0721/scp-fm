"""Lift count populations to continuous statistics and discrete conditional allocations."""

from dataclasses import dataclass
from zlib import compress, decompress

import numpy as np


def stats(counts):
    return np.stack([counts.mean(0), (counts > 0).mean(0)]).astype(np.float32)


def canonical(counts):
    # Depth is the primary key. Restrict expensive tie-breaking to tied libraries.
    depth = counts.sum(1, dtype=np.int64)
    order = np.argsort(depth, kind="stable")
    _, beg, n = np.unique(depth[order], return_index=True, return_counts=True)
    for i, k in zip(beg[n > 1], n[n > 1], strict=True):
        group = order[i : i + k]
        order[i : i + k] = sorted(
            group, key=lambda j: counts[j].astype("<u2").tobytes()
        )
    return counts[order]


@dataclass(frozen=True)
class Population:
    n: int
    z: np.ndarray
    allocation: bytes

    @property
    def nbytes(self):
        return 8 + self.z.nbytes + len(self.allocation)


def encode(counts):
    if (
        counts.ndim != 2
        or not counts.size
        or counts.dtype.kind not in "iu"
        or counts.min() < 0
        or counts.max() > 65535
        or len(counts) > 128
    ):
        raise ValueError("Expected 1..128 rows with uint16-range counts")
    a = canonical(counts).T
    z = stats(a.T)
    mask = a > 0
    last = len(counts) - 1 - mask[:, ::-1].argmax(1)
    include = mask.copy()
    include[np.arange(len(a)), last] = False
    pos = (a[include] - 1).astype("<u2")
    bits = np.packbits(mask[:, :-1].ravel())
    low = np.minimum(pos, 255).astype("u1")
    high = pos[pos >= 255]
    return Population(
        len(counts), z, compress(bits.tobytes() + low.tobytes() + high.tobytes(), 1)
    )


def recover(code):
    total, k = np.rint(code.z.astype(float) * code.n).astype(np.int64)
    g = len(k)
    n = code.n
    if (k < 0).any() or (k > n).any() or (total < k).any():
        raise ValueError("Infeasible count moments")
    length = (g * (n - 1) + 7) // 8
    raw = decompress(code.allocation)
    count = int(np.maximum(k - 1, 0).sum())
    mask = np.empty((g, n), bool)
    mask[:, :-1] = np.unpackbits(
        np.frombuffer(raw, np.uint8, count=length), count=g * (n - 1)
    ).reshape(g, n - 1)
    remain = k - mask[:, :-1].sum(1)
    if not np.isin(remain, [0, 1]).all():
        raise ValueError("Allocation incompatible with occupancy")
    mask[:, -1] = remain
    vals = np.frombuffer(raw, np.uint8, count=count, offset=length).astype(np.int32)
    vals[vals == 255] = np.frombuffer(raw, "<u2", offset=length + count)
    last = n - 1 - mask[:, ::-1].argmax(1)
    mask[np.arange(g), last] = False
    result = np.zeros((g, n), np.int32)
    result[mask] = vals + 1
    residual = total - result.sum(1)
    if (
        (residual > 65535).any()
        or not np.array_equal(residual > 0, k > 0)
        or (residual < 0).any()
    ):
        raise ValueError("Allocation incompatible with totals")
    result[np.arange(g), last] = residual
    return result.T.astype("uint16", order="C")


class Allocation:
    """Conditional integer coupling. At unchanged endpoints this is identity up to row order."""

    def __init__(self, source, seed=17):
        self.x = source
        n = len(source)
        self.n = n
        self.z = stats(source)
        rng = np.random.default_rng(seed)
        depth = source.sum(1, dtype=float)
        depth = depth.clip(1) / depth.mean().clip(1)
        r = rng.random(source.shape, dtype=np.float32)
        # Allocate new detections preferentially in cells with more transcripts.
        priority = np.where(source > 0, source + r, -(1 - r) / depth[:, None])
        self.order = np.argsort(-priority, axis=0)
        self.values = np.take_along_axis(source, self.order, axis=0).astype(float)
        self.jitter = rng.random(source.shape, dtype=np.float32) * 1e-7

    def transfer(self, z):
        if z.shape != self.z.shape or not np.isfinite(z).all():
            raise ValueError("Invalid endpoint")
        n = self.n
        total = np.rint(np.clip(z[0], 0, 1e6) * n).astype(np.int64)
        k = np.minimum(
            total, np.maximum(total > 0, np.rint(z[1] * n).clip(0, n))
        ).astype(np.int64)
        rows = np.arange(n)[:, None]
        active = rows < k
        excess = np.maximum(0, self.values - 1) * active
        denom = excess.sum(0)
        flat = denom == 0
        excess[:, flat] = active[:, flat]
        quota = excess * ((total - k) / excess.sum(0).clip(1))[None]
        val = np.floor(quota).astype(np.int64)
        left = total - k - val.sum(0)
        frac = np.where(active, quota - val + self.jitter, -1)
        # Only a selected fraction need a further molecule. No negative or fractional counts.
        ix = np.argsort(-frac, axis=0)
        a, b = np.nonzero(rows < left)
        val[ix[a, b], b] += 1
        val += active
        result = np.empty_like(val, dtype=np.int32)
        np.put_along_axis(result, self.order, val, axis=0)
        return result
