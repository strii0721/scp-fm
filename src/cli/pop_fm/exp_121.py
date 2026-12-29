"""Training-only width frontier for additive population codes."""

import json
from dataclasses import replace
from itertools import product
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.h1 import out as prep
from src.nn.pop_fm.beta.sparse import SparseCodec
from src.nn.scp_fm.tau import Tau

out = prep.parent / "exp_121"
spec = {}
budgets = [3072, 4096, 5120, 6144]


def quality(raw, means, idx, b, baseline):
    # Axes: draw, perturbation, gene.
    rich = b.order[:1024]
    rare = b.order[10240:]
    rare = rare[rare < len(b.avg)]
    e = means - raw
    j = np.arange(len(idx))
    direct = e[:, j, idx]
    maximum = abs(e).max(2)
    bulk = np.linalg.norm(e, axis=2)
    high = np.linalg.norm(e[:, :, rich], axis=2)
    tail = np.linalg.norm(e[:, :, rare], axis=2)
    e[:, j, idx] = 0
    r = raw - baseline
    r[:, j, idx] = 0
    u = r + e
    norm = lambda x: np.sqrt(np.sum(x * x, axis=-1))
    cos = (u * r).sum(-1) / (norm(u) * norm(r)).clip(1e-10)
    keep = (u * r).sum(-1) / np.sum(r * r, axis=-1).clip(1e-10)
    return np.stack([direct, bulk, maximum, high, tail, norm(e), cos, keep], -1)


def compress(b, raw):
    g = len(b.avg)
    return b.combine(raw[..., :g], raw[..., g:])


def evaluate(b, raw):
    a = compress(b, raw)
    q = quality(raw[..., : len(b.avg)], b.restore_mean(a), spec["idx"], b, spec["base"])
    return q


def row(arg):
    exact, rank, low = arg
    b = SparseCodec.make(spec["old"], spec["base"], exact, rank, low)
    raw = spec["raw"]
    x = compress(b, raw)
    records = []
    for strategy in ["linear", "peak", "posterior"]:
        w = replace(b, strategy=strategy)
        m = w.restore_mean(x)
        q = quality(raw[..., : len(b.avg)], m, spec["idx"], b, spec["base"])
        records.append((strategy, w.width + 256, q))
    return records


def summary(q):
    return np.r_[
        np.sqrt(np.mean(q[:, :, 0] ** 2)),
        np.mean(q[:, :, 1:6], axis=(0, 1)),
        np.mean(q[0, :, 6:], axis=0),
        np.quantile(abs(q[:, :, 0]), 0.95),
    ]


def risk(a, ref):
    # Equal aggregate influence for direct expression, global mean, high abundance
    # and the largest single error. Limit influence when a reference is nearly perfect.
    return float(
        np.mean(a[[0, 1, 2, 3]] / np.maximum(ref[[0, 1, 2, 3]], [0.03, 1, 0.08, 0.25]))
    )


def main():
    out.mkdir(exist_ok=True, parents=True)
    t = Tau.load(prep.parent / "exp_116/model")
    b = t.model.codec
    a = np.load(prep / "train.npz")
    g = len(b.avg)
    z = a["z"].transpose(1, 0, 2)
    raw = np.concatenate([z[..., :g], z[..., 3 * g :]], -1)
    spec.update(old=b, base=t.model.baseline, idx=a["idx"], raw=raw[:3])
    orig = evaluate(b, raw[:3])
    ref = summary(orig)
    print("tau", ref.round(5))
    results = {"tau": dict(width=t.width, summary=ref.tolist(), risk=risk(ref, ref))}
    data = {"tau": orig}
    grid = list(product([0, 256, 512, 1024, 2048], [8, 12, 16, 20, 24, 32], [0, 4]))
    with get_context("fork").Pool(6) as pool:
        for i, (arg, items) in enumerate(zip(grid, pool.imap(row, grid), strict=True)):
            for strategy, width, q in items:
                key = "_".join(map(str, (*arg, strategy)))
                s = summary(q)
                results[key] = dict(
                    width=width,
                    summary=s.tolist(),
                    risk=risk(s, ref),
                    arg=list(arg),
                    strategy=strategy,
                )
                data[key] = q
            if i % 10 == 9:
                print("screened", i + 1)
    np.savez(out / "trials.npz", names=a["names"], **data)
    selected = {}
    audit = {"tau": evaluate(b, raw)}
    for budget in budgets:
        key = min(
            (k for k, v in results.items() if v["width"] <= budget),
            key=lambda k: results[k]["risk"],
        )
        item = results[key]
        m = replace(
            SparseCodec.make(b, spec["base"], *item["arg"]), strategy=item["strategy"]
        )
        m.save(out / f"{key}.npz")
        q = evaluate(m, raw)
        audit[key] = q
        selected[budget] = dict(
            key=key, width=item["width"], risk=item["risk"], summary=summary(q).tolist()
        )
        print(budget, key, item["width"], summary(q).round(4))
    np.savez(out / "audit.npz", names=a["names"], **audit)
    (out / "screen.json").write_text(json.dumps(results, indent=2))
    (out / "choice.json").write_text(json.dumps(selected, indent=2))


if __name__ == "__main__":
    main()
