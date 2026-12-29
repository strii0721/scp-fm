"""Factorial evaluation of transported spectral features, readout and feedback."""

import json
import os
import sys

import numpy as np

from src.cli.pop_fm.exp_178 import keys, load, panels, root
from src.cli.pop_fm.exp_178 import out as trained
from src.cli.pop_fm.exp_179 import out as screen
from src.cli.scp_fm.exp_168 import out as reference
from src.cli.scp_fm.panel_eval import Experiment, run
from src.nn.pop_fm.beta.compact.switches import adjust

out = root.parent / "exp_180"
swap = ("wide5158", "wide5670")


def names(key):
    if key == keys[0]:
        return [key]
    arms = [key + "_" + s for s in ["off", "full", "locked"]]
    if key in swap:
        arms.append(key + "_source")
    return arms


arms = [a for key in keys for a in names(key)]


def versions(m, key, y, draw, z):
    if key == keys[0]:
        yield m.decode(y, draw, strength=0.1)
        return
    full, h = m.lift(y)
    reader = m.codec.reader(h, draw, 128)
    a = reader.marginal(full)

    def render(v, protected):
        def move(x, d):
            return m.chart.spectrum.solve(x, d, v, 1.0, preserve=protected)[0]

        b = reader.shape(a, full, projection=move if v is not None else None)
        return adjust(
            b, m.codec.basis.axes, m.chart.profile, m.profile_at(y), draw, 0.1
        )[0]

    yield render(None, 0)
    v = m.spectral_at(y)
    yield render(v, 0)
    yield render(v, 7)
    if key in swap:
        yield render(m.spectral_at(z), 7)


class Compare(Experiment):
    def __init__(self, path, idx, genes, arms):
        super().__init__(path, idx, genes, arms)
        self.fields = {}
        for key in keys:
            m = load(key, trained / path.name)
            self.fields[key] = (m, *m.prepare(self.names))

    def generate(self, i, source, draw):
        for key, (m, c, d) in self.fields.items():
            z = m.coordinates(m.encode(source))
            y = m.transport(z, (c[i], d[i]))
            for name, x in zip(names(key), versions(m, key, y, draw, z), strict=True):
                if i == 0 and key in swap and name.endswith(("_locked", "_source")):
                    u = y.copy()
                    if name.endswith("_source"):
                        k = m.chart.spectrum.width
                        u[-k:] = z[-k:]
                    np.testing.assert_array_equal(m.decode(u, draw, preserve=7), x)
                yield name, x


def trial(panel, workers):
    dest = out / panel
    run(panel, root / panel, dest, "validation", workers, arms, Compare)
    a, b = [np.load(d / panel / "evaluation.npz") for d in [out, reference]]
    np.testing.assert_array_equal(a["hashes"][..., 0], b["hashes"][..., 0])
    np.testing.assert_allclose(a["scores"][:, 0], b["scores"][:, 0], atol=1.0e-7)
    print("verified", panel)


if __name__ == "__main__":
    assert json.loads((screen / "decision.json").read_text())["choice"] == "wide_7_1.0"
    for panel in sys.argv[1:] or ["H1", *panels]:
        trial(panel, int(os.getenv("WORKERS", 8)))
