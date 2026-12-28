"""Matched count forecasts for fitted neural flows, analytic CFM and translations."""

import os
import sys

import numpy as np
import torch

from src.cli.scp_fm.exp_211 import compact, cov, load, panels, root
from src.cli.scp_fm.exp_212 import all_modes, keys, modes
from src.cli.scp_fm.exp_212 import out as fit
from src.cli.scp_fm.panel_eval import Experiment, run
from src.nn.sc_fm.block_velocity import PopulationTransport, load_velocity

out = fit.parent / "exp_213"


def label(k, mode):
    return k if mode == "affine" else k + "_" + mode


arms = [label(k, v) for k in keys for v in all_modes]


def endpoint(m, z, ctx, mode, nets):
    if mode == "affine":
        return m.transport(z, ctx)
    if mode == "translation":
        return (z + (m.field.mean + ctx[0] + ctx[1])).astype("f")
    return nets[mode].transport(z, ctx)


def trained(m, panel, k, variant):
    net, scale = load_velocity(variant, fit / panel / k / variant / "model.pt")
    return PopulationTransport(m, net, scale)


class Compare(Experiment):
    probabilistic = True

    def __init__(self, path, idx, genes, variants):
        super().__init__(path, idx, genes, variants)
        self.fields = {}
        for k in keys:
            m = load(k, path.name)
            np.testing.assert_array_equal(genes, m.genes)
            names = np.load(fit / path.name / k / "training.npz")["names"]
            assert not set(self.names) & set(names)
            nets = {v: trained(m, path.name, k, v) for v in modes}
            self.fields[k] = m, nets, *m.prepare(self.names)

    def generate(self, i, source, draw):
        for k, (m, nets, c, d) in self.fields.items():
            z = m.coordinates(m.encode(source))
            ctx = c[i], d[i]
            for mode in all_modes:
                v = endpoint(m, z, ctx, mode, nets)
                yield label(k, mode), m.decode(v, draw)


def verify(dest, panel):
    with np.load(dest / "evaluation.npz") as a:
        for k in keys:
            base = cov if k == "p164" else compact
            with np.load(base / panel / "evaluation.npz") as b:
                i = arms.index(k)
                j = list(b["arms"]).index(k)
                np.testing.assert_array_equal(a["names"], b["names"])
                np.testing.assert_array_equal(a["hashes"][..., i], b["hashes"][..., j])
                np.testing.assert_allclose(
                    a["scores"][:, i], b["scores"][:, j], atol=1e-7
                )
                np.testing.assert_allclose(
                    a["direct"][:, :, :, i, 0].mean((1, 2)),
                    a["means"][np.arange(len(a["idx"])), i, a["idx"]],
                    atol=1e-6,
                )
    with np.load(dest / "proper.npz") as a:
        assert np.isfinite(a["values"]).all()
    print(panel, "verified", len(keys))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for panel in sys.argv[1:] or ["H1", *panels]:
        d = out / panel
        if not (d / "proper.npz").exists():
            run(
                panel,
                root / panel,
                d,
                "validation",
                int(os.getenv("WORKERS", "7")),
                arms,
                Compare,
            )
        verify(d, panel)
