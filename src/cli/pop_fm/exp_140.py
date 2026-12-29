"""Fit empirical count measurement density; do not access validation populations."""

import json
import os
import time
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_138 import losses, memo, metrics, root, setup
from src.nn.pop_fm.beta.allocation.allocation import Allocated, allocation, loss_table

out = root.parent / "exp_140"
groups = {"4k": 2944, "5k": 3904, "mid": 4320, "6k": 4864}
orders = ["abundance", "blend", "noise"]
trades = [0.0, 0.05, 0.15, 0.35, 0.65, 0.9, 0.99]
tables = {}


def task(t):
    g, order, trade = t
    r = allocation(tables[order], groups[g], trade)
    b = Allocated.build(memo["b"], order, r)
    rows = losses(b, g, r.tolist(), order, ("posterior",))
    for row in rows:
        row.update(trade=trade)
    return rows


def rerank(b, controls, config):
    k = config["order"]
    t = loss_table(b, controls, k)
    return Allocated.build(
        b, k, allocation(t, groups[config["group"]], config["trade"]), config["enforce"]
    )


def build(panel="H1"):
    out.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    setup(panel)
    prev = json.loads((root.parent / "exp_138/selection.json").read_text())["best"][
        "chi"
    ]
    v = np.load(root / panel / "training.npz")["controls"]
    for order in orders:
        tables[order] = loss_table(memo["b"], v, order)
        print("loss table", order, round(time.perf_counter() - start, 1))
    np.savez(out / "costs.npz", **tables)
    tasks = [(g, k, t) for g in groups for k in orders for t in trades]
    rows = []
    with get_context("fork").Pool(int(os.getenv("WORKERS", "5"))) as pool:
        for i, result in enumerate(pool.imap(task, tasks), 1):
            rows.extend(result)
            if i % 12 == 0:
                print("progress", i, len(tasks), round(time.perf_counter() - start, 1))
    for x in rows:
        ratio = np.array(x["scores"][:6]) / np.array(prev["scores"][:6])
        x["objective"] = float(np.exp(np.log(ratio).mean()))
    best = {
        g: min((x for x in rows if x["group"] == g), key=lambda x: x["objective"])
        for g in groups
    }
    for name, u in best.items():
        r = np.asarray(u["layout"])
        print(
            name,
            u["width"],
            u["order"],
            u["trade"],
            u["enforce"],
            round(u["objective"], 4),
            np.array(u["scores"]).round(5),
            [round(z.mean(), 2) for z in np.array_split(r, 6)],
        )
    (out / "selection.json").write_text(
        json.dumps(dict(metrics=metrics, best=best, rows=rows), indent=2)
    )


if __name__ == "__main__":
    build()
