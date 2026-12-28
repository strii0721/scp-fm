"""Sampling bias in true additive codes and nonlinear flow coordinates."""

import json

import numpy as np

from src.cli.pop_fm.exp_235 import assets, out, reference
from src.cli.pop_fm.score_157 import main

if __name__ == "__main__":
    main(out, assets)
    files = list(out.glob("sampling_*_g8_l128.json"))
    assert len(files) == 6
    for f in files:
        old = json.loads((reference / f.name).read_text())
        a = json.loads(f.read_text())
        for x, y in zip(a["results"], old["results"], strict=True):
            for space in ("raw", "fm"):
                np.testing.assert_allclose(
                    x[space]["mse"], y[space]["mse"], atol=1e-8, rtol=1e-6
                )
    print("verified sampling anchors")
