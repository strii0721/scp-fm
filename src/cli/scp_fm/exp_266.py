"""Effect of interval supervision on counts versus state width."""

import os
import sys

import numpy as np
import torch

from src.cli.scp_fm.exp_237 import (
    Compare,
    Experiment,
    combine,
    keys,
    readout,
    root,
    run,
)
from src.cli.scp_fm.exp_248 import out as reference
from src.cli.scp_fm.exp_258 import Ensemble
from src.cli.scp_fm.exp_258 import out as previous
from src.cli.scp_fm.exp_264 import (
    key,
    load,
    losses,
    screens,
    train_seeds,
    weights,
    widths,
)
from src.nn.sc_fm.joint import tensor

out = previous.parent / "exp_266"
solvers = ("tangent", "one")
integrated = ("translation", "pooled", *losses)
methods = (*integrated, *solvers)


def tag(w, k):
    return w + "_" + k.removeprefix("centered_")


arms = [tag(w, k) for w in widths for k in methods]
contrasts = [
    (tag(w, l), tag(w, r))
    for w in widths
    for l, r in [(losses[2], k) for k in ("translation", "pooled", *losses[:2])]
    + [
        (losses[1], losses[0]),
        ("one", "tangent"),
        ("one", losses[2]),
        ("tangent", losses[2]),
    ]
] + [
    (tag(l, k), tag(r, k))
    for l, r in [(widths[0], widths[1]), (widths[1], widths[2]), (widths[0], widths[2])]
    for k in (losses[0], losses[2], "one", "pooled")
]


@torch.no_grad()
def step(e, method, z, i, k=losses[-1]):
    x = tensor(z[None] * e.units)
    q = e.descriptor[k][i : i + 1]
    y = e.networks[k].integrate(x, q, method, 1)[0].numpy()
    return (y / e.units + (e.h[i] + e.d[i] + e.m.field.mean)).astype("f")


class Forecast(Experiment):
    probabilistic = True

    def __init__(self, path, idx, genes, arms, seed):
        super().__init__(path, idx, genes, arms)
        self.groups = {}
        for w in widths:
            m = load(w, seed, path.name)
            np.testing.assert_array_equal(genes, m.genes)
            assert not np.intersect1d(idx, m.field.codec.model.train["idx"]).size
            self.groups[w] = Ensemble(
                m, weights(w, seed, path.name), self.names, integrated
            )

    def generate(self, i, source, draw):
        for w, e in self.groups.items():
            z = e.m.coordinates(e.m.encode(source))
            for k in methods:
                y = step(e, k, z, i) if k in solvers else e.endpoint(k, z, i)
                yield tag(w, k), e.m.decode(y, draw)


def assess(seed, panel, workers):
    dest = out / str(seed)
    d = dest / panel

    class Read(Compare):
        config = keys
        origin = dest

        @staticmethod
        def load(k, d):
            return load(k, seed, d.name)

        @staticmethod
        def variants(k, swap=False):
            yield k, {}

    if not (d / "readout.npz").exists():
        readout(
            panel, workers, Read, reference, [(key, "arcsine")] if seed == 13700 else []
        )
    if not (d / "proper.npz").exists():
        run(
            panel,
            root / panel,
            d,
            "validation",
            workers,
            arms,
            lambda *a: Forecast(*a, seed),
        )
    ref = previous / str(seed) / panel / "evaluation.npz"
    if ref.is_file():
        a = np.load(d / "evaluation.npz")
        b = np.load(ref)
        for k in integrated:
            i = arms.index(tag(key, k))
            j = list(b["arms"]).index(k)
            np.testing.assert_array_equal(a["hashes"][..., i], b["hashes"][..., j])
            np.testing.assert_allclose(
                a["scores"][:, i], b["scores"][:, j], atol=1.0e-7
            )
        print("checked anchors", seed, panel, flush=True)
        return True
    return False


if __name__ == "__main__":
    torch.set_num_threads(1)
    checked = [
        assess(s, p, int(os.getenv("WORKERS", 7)))
        for s in train_seeds
        for p in screens
        if not sys.argv[1:] or str(s) in sys.argv[1:]
    ]
    if len(checked) == len(train_seeds) * len(screens):
        if not all(checked):
            print("pending middle reference", flush=True)
        else:
            combine(
                out, "validation", train_seeds, arms, contrasts, out / "combined.npz"
            )
