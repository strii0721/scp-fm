"""Factorial comparison of profile geometry and independence in count prediction."""

import sys

import numpy as np

from src.cli.pop_fm.exp_244 import out as normal
from src.cli.scp_fm.exp_230 import compare
from src.cli.scp_fm.exp_233 import load as base
from src.cli.scp_fm.exp_248 import out as prior
from src.cli.scp_fm.exp_253 import load as ordered
from src.cli.scp_fm.exp_253 import screens
from src.nn.pop_fm.beta.compact.gaussian import Gaussian, IndependentReader

out = normal.parent / "exp_256"
arms = ("m2816", "iid", "arcsine", "ordered_iid")


def load(key, d):
    if key not in arms:
        raise ValueError("Unknown model")
    m = (base if key in arms[:2] else ordered)("m2816", 13700, d.name)
    if key.endswith("iid"):
        return IndependentReader(m, Gaussian.load(normal / d.name / "examples.npz"))
    return m


if __name__ == "__main__":
    compare(out, arms, load, ["m2816"], jobs=sys.argv[1:])
    for panel in screens:
        path = out / panel
        if (path / "evaluation.npz").exists():
            a = np.load(path / "evaluation.npz")
            b = np.load(prior / panel / "evaluation.npz")
            i, j = [list(x["arms"]).index("arcsine") for x in (a, b)]
            np.testing.assert_array_equal(a["hashes"][..., i], b["hashes"][..., j])
            np.testing.assert_allclose(a["scores"][:, i], b["scores"][:, j], atol=1e-7)
        if (path / "readout.npz").exists():
            r = np.load(path / "readout.npz")
            print(panel, r.files, flush=True)
    print("checked independent predictions")
