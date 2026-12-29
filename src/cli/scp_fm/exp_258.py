"""Integer count readouts after training loss ablations, with matched solvers."""

import math
import os
import sys

import numpy as np
import torch

from src.cli.scp_fm.exp_237 import Experiment, combine, root, run
from src.cli.scp_fm.exp_237 import out as reference
from src.cli.scp_fm.exp_248 import out as original
from src.cli.scp_fm.exp_254 import (
    fetch,
    key,
    load,
    modes,
    screens,
    train_seeds,
)
from src.cli.scp_fm.exp_254 import out as fits
from src.cli.scp_fm.exp_257 import contrasts as losses
from src.nn.sc_fm.joint import tensor
from src.nn.sc_fm.structured import Structured

out = fits.parent / "exp_258"
extra = ["sec_mmd_tangent", "sec_mmd_one"]
baselines = ["control", "thin", "pooled", "translation", "affine"]
arms = [*baselines, *modes, *extra]
contrasts = [
    *losses,
    ("sec_mmd_one", "sec_mmd_tangent"),
    ("sec_mmd_one", "sec_mmd"),
    ("sec_mmd_tangent", "sec_mmd"),
    ("cfm", "control"),
    ("cfm", "thin"),
    ("cfm", "pooled"),
    ("centered_cfm", "pooled"),
    ("prior_sec_mmd", "pooled"),
    ("affine", "pooled"),
]


class Ensemble:
    """Each member is evaluated separately from the same control population."""

    def __init__(self, m, path, names, choices):
        self.m = m
        self.h, self.d = m.prepare(names)
        self.units = math.sqrt(m.width)
        self.networks = {}
        self.descriptor = {}
        for name in choices:
            k = "sec_mmd" if name in extra else name
            if k in self.networks or k in baselines[:4]:
                continue
            if k == "affine":
                model = Structured.of(m).eval()
                self.descriptor[k] = tensor(self.h @ m.field.basis)
            else:
                model, scale = fetch(path, k)
                self.descriptor[k] = tensor(self.h @ m.field.basis / scale)
            self.networks[k] = model

    @torch.no_grad()
    def endpoint(self, name, z, i, steps=32):
        if name in ("translation", "pooled"):
            return self.m.transport(z, (self.h[i], self.d[i]), name)
        method = "mid"
        if name in extra:
            method = name.rsplit("_", 1)[1]
            name = "sec_mmd"
        scale = self.units
        x = tensor(z[None] * scale)
        cond = self.descriptor[name][i : i + 1]
        val = self.networks[name].integrate(x, cond, method, steps)[0].numpy()
        y = (val / scale + (self.h[i] + self.d[i] + self.m.field.mean)).astype("f")
        if y.shape != z.shape or not np.isfinite(y).all():
            raise ArithmeticError("Invalid velocity endpoint")
        return y


class Forecast(Experiment):
    probabilistic = True

    def __init__(self, path, idx, genes, arms, seed):
        super().__init__(path, idx, genes, arms)
        m = load(key, seed, path.name)
        np.testing.assert_array_equal(m.genes, genes)
        assert not np.intersect1d(idx, m.field.codec.model.train["idx"]).size
        self.ensemble = Ensemble(m, fits / str(seed) / path.name, self.names, arms)

    def generate(self, i, source, draw):
        e = self.ensemble
        z = e.m.coordinates(e.m.encode(source))
        for k in self.arms:
            if k == "control":
                yield k, source
            elif k == "thin":
                t = source.copy()
                j = self.idx[i]
                t[:, j] = np.random.default_rng(draw).binomial(
                    t[:, j], self.rate[i].clip(0, 1)
                )
                yield k, t
            else:
                v = e.endpoint(k, z, i)
                yield k, e.m.decode(v, draw)


def factory(seed):
    return lambda path, idx, genes, arms: Forecast(path, idx, genes, arms, seed)


def check(seed, panel, d):
    a = np.load(d / "evaluation.npz")

    def replay(b, k, j):
        r, s = list(a["arms"]).index(k), list(b["arms"]).index(j)
        np.testing.assert_array_equal(a["hashes"][..., r], b["hashes"][..., s])
        np.testing.assert_allclose(a["scores"][:, r], b["scores"][:, s], atol=1e-7)

    if seed == 13700:
        replay(np.load(original / panel / "evaluation.npz"), "pooled", "arcsine")
    b = np.load(reference / str(seed) / panel / "evaluation.npz")
    for k in ("thin", "control"):
        replay(b, k, k)
    print("checked references", seed, panel, flush=True)


def assess(seed, panel, workers):
    d = out / str(seed) / panel
    if not (d / "proper.npz").exists():
        if not all((fits / str(seed) / panel / k / "fit.json").exists() for k in modes):
            print("missing weights", seed, panel, flush=True)
            return
        run(panel, root / panel, d, "validation", workers, arms, factory(seed))
    check(seed, panel, d)


if __name__ == "__main__":
    torch.set_num_threads(1)
    workers = int(os.getenv("WORKERS", 7))
    for seed in train_seeds:
        for panel in screens:
            if not sys.argv[1:] or str(seed) in sys.argv[1:]:
                assess(seed, panel, workers)
    if all(
        (out / str(s) / p / "proper.npz").exists() for s in train_seeds for p in screens
    ):
        combine(
            out,
            "validation",
            train_seeds,
            arms,
            contrasts,
            out / "combined.npz",
            read=False,
        )
