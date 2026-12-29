"""Change state width without changing the training design or integration tolerance."""

import json
import math
import os
from multiprocessing import get_context

import numpy as np
import torch

from src.cli.scp_fm.exp_254 import fetch, folder, key, load, screens, train, train_seeds
from src.cli.scp_fm.exp_254 import out as middle
from src.cli.scp_fm.exp_257 import contexts, field, metrics, numerics, score, tensor
from src.cli.scp_fm.exp_257 import out as prior

out = prior.parent / "exp_264"
widths = ("m1280", key, "m4320")
losses = ("centered_cfm", "centered_sec", "centered_sec_mmd")
methods = ("translation", *losses)


def weights(width, seed, panel):
    return (middle if width == key else out / width) / str(seed) / panel


def performance(width, seed, panel):
    return (prior if width == key else out / width) / str(seed) / panel


def fit(task):
    torch.set_num_threads(1)
    w, seed, panel = task
    path = weights(w, seed, panel)
    dest = performance(w, seed, panel)
    if w != key:
        train((seed, panel), out / w, losses, w)
    spec = json.loads((path / "design.json").read_text())
    assert spec["width"] == int(w[1:]) + 758 and spec["encoded"] == w
    m = load(w, seed, panel)
    bw = tensor(spec["sigma"])
    _, scale = fetch(path, losses[0])
    with np.load(folder(seed, panel, w) / "validation.npz") as f:
        x = tensor(f["source"] * math.sqrt(m.width))
        y = tensor(f["target"] * math.sqrt(m.width))
        names = f["names"]
    assert x.shape == y.shape == (len(names), 12, m.width)
    assert not set(names) & set(m.genes[m.field.codec.model.train["idx"]])
    c, move, _ = contexts(m, names, scale)
    for name in methods:
        file = dest / (name + ".npz")
        if not file.is_file():
            if w == key:
                raise FileNotFoundError(file)
            values = score(m, x, y, c, move, bw, field(m, path, name, scale))
            np.savez(file, **values, names=names, metrics=metrics, numerics=numerics)
        with np.load(file) as a:
            np.testing.assert_array_equal(names, a["names"])
            assert a["values"].shape == (len(names), len(metrics))
            assert a["ref"].shape == (len(names), 2, len(numerics))
            print(
                w,
                seed,
                panel,
                name,
                round(a["values"][:, 1].mean(), 5),
                float(a["ref"][..., 1].max()),
                flush=True,
            )


if __name__ == "__main__":
    torch.set_num_threads(1)
    todo = [(w, s, p) for s in train_seeds for p in screens for w in widths]
    with get_context("fork").Pool(
        int(os.getenv("WORKERS", 4)), maxtasksperchild=1
    ) as pool:
        pool.map(fit, todo, chunksize=1)
    print("evaluated all state widths", flush=True)
