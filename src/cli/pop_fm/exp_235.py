"""Three-line simulation, ordering and genuine unseen-group retrieval."""

import sys
from pathlib import Path

import numpy as np

from src.cli.pop_fm.exp_157 import cfg, main
from src.cli.pop_fm.exp_157 import out as reference
from src.cli.pop_fm.exp_234 import arms as compact
from src.cli.pop_fm.exp_234 import load, old
from src.cli.pop_fm.exp_234 import out as source
from src.nn.scp_fm.omega import OmegaFlow

out = source.parent / "exp_235"
keys = ["g8_l128", *compact]
arms = [k + s for k in keys for s in ["_raw", "_fm"]] + ["mean"]


def assets(line):
    c = np.load(
        Path(cfg["preprocess"]["output_root"]) / "counts" / (line.name + ".npy"),
        mmap_mode="r",
    )
    bank = {"g8_l128": OmegaFlow.load(old / line.name / "g8_l128")}
    for k in compact:
        m = load(line.name, k)
        bank[k] = m
        np.testing.assert_array_equal(
            bank["g8_l128"].codec.basis.axes, m.codec.basis.axes
        )
        for key in ("offset", "center", "scale", "indices"):
            np.testing.assert_array_equal(
                getattr(m.chart.profile, key),
                getattr(bank[compact[0]].chart.profile, key),
            )
    return bank, c


def verify():
    f = np.load(out / "results.npz")
    r = np.load(reference / "results.npz")
    for key in ("names", "lines", "keys"):
        np.testing.assert_array_equal(f[key], r[key])
    for k in ["g8_l128_raw", "g8_l128_fm", "mean"]:
        np.testing.assert_allclose(
            f["scores"][:, arms.index(k)],
            r["scores"][:, list(r["arms"]).index(k)],
            rtol=1e-6,
            atol=1e-7,
            equal_nan=True,
        )
    print("verified paired geometry")


if __name__ == "__main__":
    if "--check" in sys.argv:
        from src.cli.pop_fm.exp_157 import check, load_lines, test_plan

        line = load_lines(cfg)[0]
        _, sim, _ = test_plan(line, 0, cfg)
        check(*assets(line), sim[:3])
        print("verified direct count encoding on", line.name)
    else:
        main(out, arms, assets)
        verify()
