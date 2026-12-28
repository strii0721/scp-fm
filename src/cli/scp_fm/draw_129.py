"""New draws for the complete conditional velocity with no benchmark scoring data."""

import os
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.h1 import groups, load
from src.cli.pop_fm.h1 import out as prep
from src.nn.scp_fm.phi import Phi

out = prep.parent / "exp_129"
tmp = {}


def draw(item):
    name, i, t, size = item
    a = tmp[name]
    rng = np.random.default_rng(
        [12901, i, ("ntc", "train", "validation", "held").index(name)]
    )
    ids = rng.choice(a[t], (size, 128), replace=True)
    data = tmp["validation_counts" if name == "validation" else "train_counts"]
    m = tmp["model"]
    y = m.coordinates(np.stack([m.encode(data[j]) for j in ids]))
    return name, i, y, ids


def main():
    out.mkdir(exist_ok=True, parents=True)
    tmp["model"] = Phi.load(prep.parent / "exp_128/root_fixed")
    ntc = np.load(prep / "controls.npz")
    tasks = []
    for name, n in [("train", 48), ("validation", 8)]:
        tmp[name] = groups(name)
        tmp[name + "_counts"] = load(name)
        tasks.extend([(name, i, t, n) for i, t in enumerate(tmp[name])])
    a = tmp["ntc"] = {0: ntc["train"]}
    b = tmp["held"] = {0: ntc["validation"]}
    assert not set(a[0]) & set(b[0])
    tasks += [("ntc", i, 0, 64) for i in range(64)]
    tasks += [("held", i, 0, 8) for i in range(len(tmp["validation"]))]
    rows = {}
    with get_context("fork").Pool(int(os.getenv("WORKERS", "7"))) as pool:
        for cnt, (name, i, y, ids) in enumerate(pool.imap_unordered(draw, tasks), 1):
            rows.setdefault(name, {})[i] = (y, ids)
            if cnt % 25 == 0:
                print("completed", cnt, len(tasks))
    arrays = {}
    for k, g in rows.items():
        y, ids = [np.stack(a) for a in zip(*(g[j] for j in range(len(g))), strict=True)]
        arrays[k] = y
        arrays[k + "_ids"] = ids
        if k in ("train", "validation"):
            arrays[k + "_names"] = np.array(list(tmp[k]))
        print(k, y.shape, np.linalg.norm(y, axis=-1).mean())
    np.savez(out / "draws.npz", **arrays)
    print("draws complete")


if __name__ == "__main__":
    main()
