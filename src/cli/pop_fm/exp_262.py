"""Support coverage versus signal-to-noise at fixed, small residual widths."""

import os
import time
from multiprocessing import get_context

import numpy as np

from src.cli.scp_fm.exp_251 import bank
from src.cli.scp_fm.exp_260 import budgets, load, screens
from src.cli.scp_fm.exp_260 import out as base
from src.nn.pop_fm.beta.compact.mixed import Mixed
from src.nn.pop_fm.beta.compact.wide_basis import Coverage

out = base.parent / "exp_262"
levels = (*budgets, 1280)
styles = ["base", "local", "equal", "tilt", "wide"]
stats = "same_l2 other_l2 direct_1 direct_2 violation".split()
tests = "abs_1 abs_delta change bleed truth_power capture coverage".split()


def density(b):
    v = np.zeros(len(b.avg))
    v[b.order[: b.exact]] = 1
    for start, stop, w in b.sections:
        n = w.shape[1]
        v[b.order[start:stop]] = np.tile((w * w).sum(0), (stop - start) // n)
    np.testing.assert_allclose(v.sum(), b.n_mean - b.extra.shape[1], atol=1e-8)
    return v


def evaluate(b, q):
    g = len(b.avg)
    z = b.combine(q[:, :g], q[:, g : g + 1226])
    x = b.restore_mean(z, clip=False)
    d = b.combine(x, q[:, g : g + 1226])
    u = np.max(abs(z - d), axis=1)
    if u.max() > 0.001:
        raise ArithmeticError(
            "Observation is inconsistent with its unrestricted inverse"
        )
    return x.clip(0, 9.211), u


def train_score(b, ref, idx):
    first, second = ref[:, 0], ref[:, 1]
    g = len(b.avg)
    y, v = evaluate(b, first)
    a = y - first[:, :g]
    t = y - second[:, :g]
    j = (np.arange(len(y)), idx)
    return np.column_stack(
        [np.linalg.norm(a, axis=1), np.linalg.norm(t, axis=1), abs(a[j]), abs(t[j]), v]
    )


def stress(b, bg, sites):
    a, _ = evaluate(b, bg)
    j = (np.arange(len(bg)), sites)
    v = bg.copy()
    v[j] *= 0.1
    y, _ = evaluate(b, v)
    d = y - a
    z = v[j] - bg[j]
    picked = d[j]
    d[j] = 0
    return np.column_stack(
        [
            abs(y[j] - v[j]),
            abs(picked - z),
            picked,
            np.linalg.norm(d, axis=1),
            z**2,
            picked * z,
            density(b)[sites],
        ]
    )


def make(b, k, style):
    if style == "base":
        return b
    if style == "local":
        return Mixed.make(b, "local")
    return Coverage.make(b, k, style)


def run(panel):
    path = out / panel
    path.mkdir(exist_ok=True, parents=True)
    with np.load(bank(13700, panel)) as f:
        bg = f["source"][:512]
        y = f["target"][:, :4]
        idx = f["idx"]
    rng = np.random.default_rng(26202)
    g = bg.shape[1] - 1610
    groups = np.array_split(np.argsort(bg[:, :g].mean(0), kind="stable"), 4)
    sites = np.concatenate([rng.choice(a, 128, replace=False) for a in groups])
    for k in levels:
        file = path / ("m" + str(k) + ".npz")
        if file.exists():
            continue
        b = load("m" + str(k), base / panel).field.codec.model.codec
        assert len(b.avg) == g
        values = []
        sim = []
        rows = []
        for style in styles:
            c = make(b, k, style)
            assert c.n_mean == b.n_mean
            h = density(c)
            if style not in ("base", "local"):
                assert h.min() > 0
            t = time.perf_counter()
            # Two independent training pairs per condition.
            val = np.mean(
                [train_score(c, y[:, a : a + 2], idx) for a in (0, 2)], axis=0
            )
            scores = np.concatenate(
                [
                    stress(c, bg[i : i + 128], sites[i : i + 128])
                    for i in range(0, 512, 128)
                ]
            )
            values.append(val)
            sim.append(scores)
            rows.append(h)
            if style == "wide" and k == 64:
                np.testing.assert_array_equal(sim[-1], sim[2])
            print(
                panel,
                k,
                style,
                val.mean(0)[:3].round(5),
                round(time.perf_counter() - t, 2),
                flush=True,
            )
        np.savez(
            file,
            values=values,
            stress=sim,
            density=rows,
            sites=sites,
            idx=idx,
            tests=tests,
            stats=stats,
            styles=styles,
        )


if __name__ == "__main__":
    with get_context("fork").Pool(min(3, int(os.getenv("WORKERS", 3)))) as pool:
        pool.map(run, screens)
    print("evaluated coverage")
