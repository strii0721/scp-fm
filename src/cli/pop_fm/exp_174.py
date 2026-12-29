"""Check the role of coherent low-rank drift during integer correction."""

import json
import os

import numpy as np

from src.cli.pop_fm.exp_167 import out as base
from src.cli.pop_fm.exp_167 import panels, settings, trial
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad

out = base.parent / "exp_174"
config = {
    "initial": None,
    "old": settings["joint_16x2"],
    **{
        f"{anchor}_{rho}": dict(passes=2, location=float(rho), anchor=anchor)
        for anchor in ("initial", "target")
        for rho in [8, 64, 512]
    },
}


def supplement(y, pred, ref, b, stats):
    z = expression(pad(y)).mean(0, dtype=float)
    delta = pred["mean"] - z
    projection = (pred["mean"] - ref["mean"]) @ stats["components"].T
    return np.r_[
        np.linalg.norm(projection),
        np.linalg.norm(delta @ b.axes) ** 2,
        np.linalg.norm(delta @ stats["components"].T) ** 2,
        np.linalg.norm(delta),
    ]


def check(panel, workers):
    a = trial(panel, workers, config=config, dest=out, supplement=supplement)
    new = np.load(out / panel / "train.npz")
    old = np.load(base / panel / "train.npz")
    np.testing.assert_array_equal(new["names"], old["names"])
    np.testing.assert_allclose(
        new["values"][:, :2, :23], old["values"][:, [0, -1], :23], atol=1e-7
    )
    a[:, 25:27] = np.sqrt(a[:, 25:27])
    return a


def choose(a):
    r = a / a[:, :1].clip(1e-10)
    shift = a[:, :, 25] / a[:, 1:2, 25].clip(1e-10)
    ratios = np.stack(
        [
            np.abs(r[:, :, 1] - 1) / 0.02,
            np.abs(r[:, :, 17] - 1) / 0.02,
            r[:, :, 2],
            r[:, :, 16],
            r[:, :, 13] / 1.10,
            shift / 0.50,
        ],
        axis=-1,
    )
    ok = np.all(ratios <= 1.0, axis=(0, 2))
    score = r[:, :, [2, 3, 16, 24]].mean((0, 2))
    best = int(np.argmin(np.where(ok, score, np.inf)))
    penalty = (ratios - 1.0).clip(0).max((0, 2))
    option = best if best else int(np.argmin(penalty[2:])) + 2
    return dict(
        chosen=list(config)[best],
        diagnostic=list(config)[option],
        config=config,
        score=score.tolist(),
        ok=ok.tolist(),
        excess=penalty.tolist(),
        shift=shift.tolist(),
    )


if __name__ == "__main__":
    a = np.stack([check(p, int(os.getenv("WORKERS", 6))) for p in ["H1", *panels]])
    info = choose(a)
    (out / "decision.json").write_text(json.dumps(info, indent=2))
    print(info)
