"""Learn convex weights between three inverses given exactly the same endpoint."""

import json
import os
from dataclasses import replace
from multiprocessing import get_context

import numpy as np
import torch
from torch import nn

from src.cli.pop_fm.exp_215 import keys, load, panels, root
from src.nn.pop_fm.beta.compact.gate import Gate, records
from src.nn.pop_fm.beta.sparse.adaptive import response_axes

out = root.parent / "exp_217"
weights = [0.0, 0.5, 0.9]


def active_samples(b, samples, idx, augmented, seed):
    n = len(b.avg)
    mask = np.zeros((*samples.shape[:2], n), bool)
    mask[np.arange(len(idx)), :, idx] = True
    if augmented:
        samples = samples.copy()
        rng = np.random.default_rng(seed)
        pool = b.order[b.exact : b.limit]
        good = pool[b.avg[pool] > 0.05]
        for i in range(len(idx)):
            for j, r in enumerate([1, 2, 3, 4]):
                add = rng.choice(good, r, replace=False)
                samples[i, j, add] *= rng.choice([0.1, 1.90], r)
                mask[i, j, add] = True
    return samples, mask


def rows(panel):
    path = out / panel
    path.mkdir(parents=True, exist_ok=True)
    tr = np.load(root / panel / "training.npz")["full"][:, :5]
    order = np.random.default_rng(21701).permutation(len(tr))
    hold = order[::5]
    train = np.setdiff1d(order, hold)
    folds = [*np.array_split(train, 3), hold]
    np.savez(path / "folds.npz", hold=hold, train=train)
    buckets = {k: [] for k in ("hold", "real", "augment")}
    for k in keys:
        m = load(k, panel)
        model = m.field.codec.model
        idx = model.train["idx"]
        n = len(m.genes)
        for j, subset in enumerate(folds):
            keep = np.setdiff1d(train, subset)
            assert not set(keep) & (set(hold) | set(subset))
            b = model.codec
            b = replace(
                b, extra=response_axes(b, b.avg, tr[keep, 0, :n], idx[keep], 16)
            )
            for key in ["hold"] if j == 3 else ["real", "augment"]:
                data = active_samples(
                    b, tr[subset, 1:], idx[subset], key == "augment", 21710 + j
                )
                bags = []
                for i in range(0, len(subset), 6):
                    cut = slice(i, i + 6)
                    bags.append(records(b, data[0][cut], data[1][cut]))
                buckets[key].extend(bags)
        print(panel, k, "ready", flush=True)
    for k, items in buckets.items():
        x, g, flag = (np.concatenate(v) for v in zip(*items, strict=True))
        if not np.isfinite(x).all() or not np.isfinite(g).all() or not flag.any():
            raise ArithmeticError("No direct signal or non-finite training table")
        np.savez(path / (k + ".npz"), features=x, grams=g, flag=flag)
        print(panel, k, len(x), int(flag.sum()), flush=True)


def read(key):
    data = []
    for panel in ["H1", *panels]:
        with np.load(out / panel / (key + ".npz")) as a:
            data.append((a["features"], a["grams"], a["flag"]))
    return tuple(torch.from_numpy(np.concatenate(z)) for z in zip(*data, strict=True))


def objective(g, w):
    return (g * w[:, None, :, None] * w[:, None, None, :]).sum((-1, -2))


def export(net, mu, sd):
    return Gate(
        mu.numpy(), sd.numpy(), *[v.detach().numpy().copy() for v in net.parameters()]
    )


@torch.no_grad()
def assess(net, x, g):
    w = torch.cat([net(u) for u in x.split(8192)])
    return (objective(g, w).mean(0) / g[:, :, 1, 1].mean(0)).tolist()


def fit(tag, train, hold, weight):
    torch.manual_seed(21700)
    rng = torch.Generator().manual_seed(21702)
    x, g, flag = train
    u, v, _ = hold
    mu = x.mean(0)
    sd = x.std(0).clamp_min(0.025)
    x = ((x - mu) / sd).clamp(-8, 8)
    h = ((u - mu) / sd).clamp(-8, 8)
    pos = flag.nonzero().flatten()
    scale = g[:, :, 1, 1].mean(0)
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 32),
        nn.SiLU(),
        nn.Linear(32, 24),
        nn.SiLU(),
        nn.Linear(24, 3),
        nn.Softmax(-1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1600, eta_min=0.0001)
    best = np.inf
    history = []
    for it in range(1, 1601):
        i = torch.randint(len(x), (512,), generator=rng)
        j = pos[torch.randint(len(pos), (128,), generator=rng)]
        ids = torch.cat([i, j])
        opt.zero_grad(set_to_none=True)
        scores = objective(g[ids], net(x[ids])) / scale
        # The second term samples blocks containing any supervised position.
        loss = scores[:512, 0].mean() * (1 - weight) + scores[512:, 1].mean() * (
            weight * len(pos) / len(x)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0, error_if_nonfinite=True)
        opt.step()
        lr.step()
        if it % 200 == 0:
            s = assess(net, h, v)
            history.append([it, *s])
            if np.mean(s) < best:
                chosen = it
                model = export(net, mu, sd)
                best = float(np.mean(s))
                with torch.no_grad():
                    np.testing.assert_allclose(
                        model(u[:2000].numpy()), net(h[:2000]).numpy(), atol=1e-6
                    )
    dest = out / f"{tag}_{weight}.npz"
    model.save(dest)
    check = Gate.load(dest)
    np.testing.assert_allclose(check(u[:8].numpy()), model(u[:8].numpy()), atol=1e-6)
    print(tag, weight, chosen, best, history[chosen // 200 - 1], flush=True)
    return dict(
        loss=best,
        history=history,
        step=chosen,
        parameters=sum(p.numel() for p in net.parameters()),
    )


def train():
    hold = read("hold")
    data = read("real")
    report = {}
    for tag in ("real", "mix"):
        if tag == "mix":
            data = tuple(
                torch.cat([a, b]) for a, b in zip(data, read("augment"), strict=True)
            )
        for w in weights:
            report[f"{tag}_{w}"] = fit(tag, data, hold, w)
    answer = min(report, key=lambda v: report[v]["loss"])
    (out / "decision.json").write_text(
        json.dumps(dict(chosen=answer, report=report), indent=2)
    )
    print("selected", answer, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with get_context("fork").Pool(int(os.getenv("WORKERS", 3))) as pool:
        remaining = [
            k for k in ["H1", *panels] if not (out / k / "augment.npz").exists()
        ]
        pool.map(rows, remaining)
    train()
