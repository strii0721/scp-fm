"""Inspect known compressed endpoints before fitting more complex generative models."""

import os
from dataclasses import replace
from multiprocessing import get_context

import numpy as np

from src.cli.scp_fm.exp_211 import load, panels
from src.cli.scp_fm.exp_211 import out as bank
from src.nn.pop_fm.beta.compact.transfer import contributions, groups, metrics

out = bank.parent / "exp_214"
keys = ["base", "m1280", "m2816", "m4320", "m5376"]
variants = ["pair", "linear", "free", "oracle", "mean_oracle", "reference"]


def run(panel):
    path = out / panel
    path.mkdir(exist_ok=True, parents=True)
    a = np.load(bank / panel / "validation.npz")
    table = a["target"]
    idx = a["idx"]
    rows = []
    for k in keys:
        m = load(k, panel)
        b = m.field.codec.model.codec
        n = len(m.genes)
        raw = table[..., :n]
        np.testing.assert_array_equal(m.genes[idx], a["names"])
        z = b.combine(raw, table[..., n : n + 1226])
        x = raw.astype(float)
        avg = m.field.codec.model.baseline
        g = groups(b)
        result = []
        for v in variants:
            if v == "oracle":
                y = x
            elif v == "mean_oracle":
                y = np.broadcast_to(x.mean(1, keepdims=True), x.shape)
            elif v == "reference":
                y = np.broadcast_to(avg, x.shape)
            else:
                model = replace(b, enforce=v != "free")
                y = np.empty_like(x)
                for j in range(0, len(z), 8):
                    r = slice(j, j + 8)
                    y[r] = model.restore_mean(z[r], correct=v != "linear")
                if v == "pair":
                    for j in [0, len(z) - 1]:
                        from src.nn.scp_fm.bootstrap_bank import coordinates

                        t = coordinates(m, table[j, 0][None])[0]
                        np.testing.assert_allclose(
                            m.targets(t)[0][:n], y[j, 0], atol=3e-5
                        )
            w = contributions(x, y, avg, idx, g)
            np.testing.assert_allclose(w[:, 0], w[:, 3:7].sum(1), atol=1e-9)
            np.testing.assert_allclose(w[:, 0], w[:, 7:].sum(1), atol=1e-9)
            if v == "oracle":
                assert abs(w[..., 1:4]).max() == 0
            if v == "reference":
                np.testing.assert_allclose(w[..., 2], w[..., 9], atol=1e-8)
            result.append(w)
        value = np.stack(result, 1)
        print(panel, k, value[:, 0, 0].mean(0)[1:7].round(4), flush=True)
        rows.append(value)
    np.savez(
        path / "error.npz",
        values=np.stack(rows, 1),
        keys=keys,
        variants=variants,
        groups=["all", "direct", "other", *g],
        names=a["names"],
        metrics=metrics,
    )


if __name__ == "__main__":
    with get_context("fork").Pool(int(os.getenv("WORKERS", 3))) as pool:
        pool.map(run, ["H1", *panels])
