"""Projection onto an affine mean measurement with physical box constraints."""

from types import SimpleNamespace

import numpy as np

from src.nn.pop_fm.beta.compact.row_space import RowSpace

limit = 9.211


class MeanBox:
    """Use physical Euclidean distance, or a diagonal noise-weighted distance."""

    def __init__(self, b, weighted=False):
        s = b.noise.astype(float)
        scale = s / np.median(s) if weighted else np.ones_like(s)
        self.scale = scale
        self.exact = b.order[: b.exact]
        rows = SimpleNamespace(
            noise=s / scale,
            exact=b.exact,
            order=b.order,
            sections=b.sections,
            directions=b.directions * scale[:, None],
        )
        self.space = RowSpace(rows)
        if self.space.rank != b.depth_index:
            raise ArithmeticError("Rank changed by coordinate transform")

    def runs(self, raw, steps=(0, 1, 4, 16), dykstra=False):
        if not steps or min(steps) < 0 or not np.isfinite(raw).all():
            raise ValueError("Expected nonnegative steps and finite means")
        scale = self.scale
        p = raw / scale
        bound = limit / scale
        x = np.clip(p, 0, bound)
        correction = p - x if dykstra else 0.0
        if 0 in steps:
            yield 0, x * scale
        for i in range(1, max(steps) + 1):
            # The Dykstra correction from the affine projection lies entirely
            # in its normal space and is annihilated at each subsequent step.
            z = x - self.space.project(x - p) + correction
            x = np.clip(z, 0, bound)
            if dykstra:
                correction = z - x
            if i in steps:
                yield i, x * scale

    def lower_bound(self, raw, x):
        """Certificate of incompatible measurements, in physical units.

        Any vector normal to the observation affine space can separate it
        from the box. Take the row component of the latest box displacement.
        Also check all individually resolved coordinates. A zero bound is
        inconclusive as to feasibility.
        """
        d = self.space.project((x - raw) / self.scale) / self.scale
        lo = np.minimum(d, 0).sum(-1) * limit
        hi = np.maximum(d, 0).sum(-1) * limit
        value = (d * raw).sum(-1)
        gap = np.maximum(np.maximum(lo - value, value - hi), 0)
        gap /= np.linalg.norm(d, axis=-1).clip(1e-14)
        exact = raw[..., self.exact]
        remaining = np.linalg.norm(exact - exact.clip(0, limit), axis=-1)
        return np.maximum(remaining, gap)
