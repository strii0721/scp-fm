"""Evaluate iid score draws before any integer or group corrections."""

import sys
import time

import numpy as np
import torch

from src.cli.pop_fm.exp_245 import out, screens, src
from src.cli.scp_fm.exp_233 import load, train_seeds
from src.nn.pop_fm.beta.compact.cell_flow import MODES, CellFlow, tensor

arms = [
    "gaussian",
    "empirical",
    "rescaled",
    "unconditional",
    "conditional",
    "swapped",
    "physical",
    "physical_swapped",
]
keys = [
    "mean",
    "sd",
    "head_cov",
    "tail_cov",
    "head_rho",
    "tail_rho",
    "head_shape",
    "tail_shape",
    "skew",
    "fourth",
    "sw",
    "cen",
    "detected",
    "depth",
]


def summarize(z, axes):
    center = z.mean(1, keepdims=True)
    x = z - center
    s = x.std(1, keepdims=True)
    y = x / s.clip(1e-7)

    def cov(x):
        i, j = np.triu_indices(x.shape[-1], 1)
        return (x.swapaxes(1, 2) @ x / 128)[:, i, j]

    return [
        center,
        s,
        cov(x[:, :, :9]),
        cov(x[:, :, 9:]),
        cov(y[:, :, :9]),
        cov(y[:, :, 9:]),
        np.sort(y[:, :, :9], axis=1),
        np.sort(y[:, :, 9:], axis=1),
        (y**3).mean(1),
        (y**4).mean(1),
        np.sort(z @ axes, axis=1),
        np.sort(x @ axes, axis=1),
        np.sort(z[:, :, 1], axis=1),
        np.sort(z[:, :, 0], axis=1),
    ]


def run(panel):
    t = time.perf_counter()
    m = load("m2816", train_seeds[0], panel)
    f = np.load(src / panel / "examples.npz")
    labels = f["labels"]
    chosen = np.unique(labels[f["tune"] & (labels >= 0)])
    rows = np.array([np.flatnonzero(labels == i)[:4] for i in chosen])
    x = f["cells"][f["rows"][rows.ravel()]].astype(float)
    h, a, b = [tensor(f[k][rows.ravel()]) for k in ("h", "mean", "sd")]
    alt = h.roll(4, dims=0)
    assert not np.any(labels[rows.ravel()] == np.roll(labels[rows.ravel()], 4))
    rng = np.random.default_rng(24505)
    noise = tensor(rng.standard_normal(x.shape, dtype="f"))
    maps = {k: CellFlow.load(out / panel / k / "flow.pt") for k in MODES}
    op = maps["conditional"].factors
    bank = m.field.codec.readout.factors
    empirical = op.inverse(
        np.sqrt(0.96) * bank[rng.integers(len(bank), size=x.shape[:2])]
        + 0.2 * noise.numpy()
    )
    center = f["center"]
    scale = f["scale"]

    def adjust(z):
        return a[:, None].numpy() + z * b[:, None].numpy()

    draws = [adjust(noise.numpy()), empirical, adjust((empirical - center) / scale)]
    err = []
    for k in MODES:
        net = maps[k]
        for th in [h] if k == "unconditional" else [h, alt]:
            y = net.sample(noise, th, a, b)
            if th is h:
                y0 = net.sample(noise[:8], th[:8], a[:8], b[:8], 64).numpy()
                err.append(np.sqrt(np.mean(((y[:8].numpy() - y0) / scale) ** 2)))
                # Each draw is a function of only one independent input noise.
                y1 = net.sample(noise[:1, :3], h[:1], a[:1], b[:1])
                torch.testing.assert_close(y[:1, :3], y1, atol=2e-5, rtol=1e-5)
            draws.append(y.numpy())
    axes = rng.normal(size=(50, 160))
    axes /= np.linalg.norm(axes, axis=0)
    truth = summarize((x - center) / scale, axes)
    vals = []
    for k, y in zip(arms, draws, strict=True):
        result = summarize((y - center) / scale, axes)
        loss = np.stack(
            [
                np.sqrt(np.mean((u - v).reshape(len(x), -1) ** 2, axis=1))
                for u, v in zip(truth, result, strict=True)
            ],
            -1,
        )
        vals.append(loss)
        print(panel, k, loss.mean(0).round(4), flush=True)
    values = np.stack(vals, 1).reshape(len(rows), 4, len(arms), len(keys))
    assert np.isfinite(values).all()
    np.savez(
        out / panel / "iid.npz",
        values=values,
        rows=rows,
        chosen=chosen,
        keys=keys,
        arms=arms,
        errors=err,
        models=MODES,
        seconds=time.perf_counter() - t,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for panel in sys.argv[1:] or screens:
        run(panel)
    print("checked independent sampling")
