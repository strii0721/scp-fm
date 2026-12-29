"""Hold fixed the original H1 empirical acceptance limits for direct iid draws."""

import os

import numpy as np

from src.cli.pop_fm.exp_194 import load, main, run
from src.cli.pop_fm.exp_244 import out as src
from src.cli.scp_fm.exp_233 import load as compact
from src.cli.scp_fm.exp_233 import locations, partition
from src.nn.pop_fm.beta.compact.gaussian import Gaussian, IndependentReader

out = src.parent / "exp_255"


def build(m, seed, panel):
    d = out / str(seed) / panel
    d.mkdir(parents=True, exist_ok=True)
    file = d / "normal.npz"
    if not file.is_file():
        bg, _, idx, _, genes = partition(panel, "train", False)
        np.testing.assert_array_equal(idx, m.field.codec.model.train["idx"])
        with np.load(locations(seed, panel)["fit"] / "training.npz") as f:
            a = Gaussian.fit(m, bg, f["factor_rows"])
        if seed == 13700:
            b = Gaussian.load(src / panel / "examples.npz")
            np.testing.assert_array_equal(a.factors.center, b.factors.center)
            np.testing.assert_array_equal(a.factors.matrix, b.factors.matrix)
            np.testing.assert_array_equal(a.scale, b.scale)
        a.save(file)
    return Gaussian.load(file)


if __name__ == "__main__":
    m = compact("m2816", 13700, "H1")
    normal = build(m, 13700, "H1")
    models = {"comp_reference": load("comp5158", main / "H1"), "m2816": m}
    for k in [0, 1, 6]:
        models[f"iid{k}"] = IndependentReader(m, normal, k)
    run(models, out, int(os.getenv("WORKERS", 4)))
