"""Invertible ordered coordinates for additive cell-composition histograms."""

from functools import lru_cache

import numpy as np

from src.nn.pop_fm.beta.compact.composition import grid
from src.nn.pop_fm.beta.coordinates import contrast, mass, probabilities, sphere

styles = ("sphere", "linear", "cdf", "weighted", "tangent", "arcsine")


@lru_cache(maxsize=1)
def primitive():
    a = np.cumsum(contrast(32).T, axis=-1)[:, :-1]
    return a, np.linalg.inv(a)


def simplex(x):
    s = np.sort(x, axis=-1)[..., ::-1]
    shift = (s.cumsum(-1) - 1) / np.arange(1, x.shape[-1] + 1)
    a = (s > shift).sum(-1, keepdims=True)
    return (x - np.take_along_axis(shift, a - 1, axis=-1)).clip(0)


def coordinates(z, style):
    if style == "sphere":
        return sphere(z)
    p = probabilities(z)
    if style == "linear":
        v = p @ contrast(32)
    elif style == "tangent":
        v = sphere(z).reshape(*p.shape[:-1], 32) @ primitive()[0]
    elif style in ("cdf", "weighted", "arcsine"):
        v = p[..., :-1].cumsum(-1)
        if style == "weighted":
            v *= np.sqrt(np.diff(np.sinh(grid)))
        if style == "arcsine":
            v = np.arcsin(np.sqrt(v.clip(0, 1)))
    else:
        raise ValueError("Unknown histogram geometry")
    return v.reshape(z.shape)


def inverse(y, style, *, project=True):
    if y.shape[-1] % 32 or not np.isfinite(y).all():
        raise ValueError("Need finite histogram coordinates")
    u = y.astype(float).reshape(*y.shape[:-1], -1, 32)
    if style == "sphere":
        return mass(y)
    if style == "tangent":
        return mass((u @ primitive()[1]).reshape(y.shape))
    if style == "linear":
        p = u @ contrast(32).T + 1 / 33
    elif style in ("cdf", "weighted", "arcsine"):
        if style == "weighted":
            u = u / np.sqrt(np.diff(np.sinh(grid)))
        if style == "arcsine":
            u = np.sin(u.clip(0, np.pi / 2)) ** 2
        p = np.diff(u, axis=-1, prepend=0.0, append=1.0)
    else:
        raise ValueError("Unknown histogram geometry")
    if project:
        p = simplex(p)
    return p[..., :-1].reshape(y.shape)
