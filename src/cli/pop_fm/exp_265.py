"""Budget-neutral replacement of some linear measurements by soft extreme features."""

import os
import time
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_262 import bank, base, load, screens
from src.cli.pop_fm.exp_262 import out as reference
from src.cli.scp_fm.exp_202 import original
from src.nn.pop_fm.beta.compact.excursions import Excursions, Reconcile, residual
from src.nn.scp_fm.fit_population import measurements

out = reference.parent / "exp_265"
widths = (256, 768, 1280, 2816)
design = {
    "base": (0, 0),
    "cut64": (64, 0),
    "s3": (64, 3),
    "cut128": (128, 0),
    "s6": (128, 6),
    "s12": (128, 12),
}
metrics = "same other direct paired peak base_error sketch_error".split()
stress = "change_error absolute_error spill signal dot".split()


def data(panel):
    with np.load(bank(13700, panel)) as f:
        bg = f["source"][:512]
        y = f["target"][:, :4]
        idx = f["idx"]
    sites = np.load(reference / panel / "m256.npz")["sites"]
    rng = np.random.default_rng(26501)
    g = bg.shape[1] - 1610
    multi = rng.choice(g, (64, 8), replace=False)
    plan = np.vstack([y.reshape(-1, y.shape[-1]), bg, bg, bg[:64]])
    n = 4 * len(y)
    plan[n + 512 + np.arange(512), sites] *= 0.1
    plan[n + 1024 + np.arange(64)[:, None], multi] *= 0.1
    return plan[:, :g], plan[:, g : g + 1226], idx, sites, multi


def cached_sketch(spec, r, n):
    z = spec.encode(r)
    parts = [spec.unpack(z[i : i + 256]) for i in range(0, len(z), 256)]
    result = tuple(np.concatenate(p) for p in zip(*parts, strict=True))
    ix, value, trust, err = result
    q = np.take_along_axis(r, ix, axis=1)
    target = np.argpartition(-abs(r), spec.count, axis=1)[:, : spec.count]
    hit = (ix[:, :, None] == target[:, None, :]).any(2).mean(1)
    a, b = z[:n:2], z[1:n:2]
    p = spec.encode(0.5 * (r[:n:2] + r[1:n:2]))
    stability = np.column_stack(
        [np.linalg.norm(a - b, axis=1), np.linalg.norm(0.5 * (a + b) - p, axis=1)]
    )
    diag = np.column_stack(
        [
            hit,
            err,
            np.sqrt(((q - value) ** 2 * trust).mean(1)),
            np.linalg.norm(z, axis=1),
        ]
    )
    return z, result, diag, stability


def perturb(a, x, sites, start):
    j = np.arange(len(sites))[:, None]
    p = a[start : start + len(sites)]
    v = x[start : start + len(sites)]
    gap = p - a[: len(sites)]
    pred = gap[j, sites]
    true = (v - x[: len(sites)])[j, sites]
    gap[j, sites] = 0
    return np.column_stack(
        [
            abs(pred - true).mean(1),
            abs((p - v)[j, sites]).mean(1),
            np.linalg.norm(gap, axis=1),
            (true**2).sum(1),
            (true * pred).sum(1),
        ]
    )


def evaluate(b, op, x, t, arr, idx, sites, multi, cache):
    z, start, y = arr
    n = len(idx) * 4
    if cache:
        u, est, _, _ = cache
        a = op.refine(y, start, est)
        q = Excursions(len(b.avg), u.shape[1], est[0].shape[1])
        err = np.linalg.norm(u[:n] - q.encode(residual(b, a[:n])), axis=1)
    else:
        a = y
        err = np.zeros(n)
    delta = abs(b.combine(a, t) - z).max(1)
    if delta.max() > 0.001:
        raise ValueError(str(delta.max()))
    a = a.clip(0, 9.211)
    ref = a[:n] - x[:n]
    ref2 = a[:n] - x[np.arange(n) ^ 1]
    k = (np.arange(n), idx.repeat(4))
    top = np.argpartition(-abs(x[:n] - b.avg), 16, axis=1)[:, :16]
    values = np.column_stack(
        [
            np.linalg.norm(ref, axis=1),
            np.linalg.norm(ref2, axis=1),
            abs(ref[k]),
            abs(ref2[k]),
            abs(np.take_along_axis(ref, top, axis=1)).mean(1),
            delta[:n],
            err,
        ]
    )
    return (
        # Keep the first population as input in each pair, as in 262.
        values.reshape(len(idx), 4, -1)[:, ::2].mean(1),
        perturb(a[n:], x[n:], sites[:, None], 512),
        perturb(a[n:], x[n:], multi, 1024),
    )


def run(panel):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    x, t, idx, sites, multi = data(panel)
    b = load("m1280", base / panel).field.codec.model.codec
    cost = np.load(original / panel / "cost_16.npy")
    innovations = residual(b, x)
    tic = time.perf_counter()
    cache = {}
    for key, (slots, nnz) in design.items():
        if nnz:
            cache[key] = cached_sketch(
                Excursions(len(b.avg), slots, nnz), innovations, 4 * len(idx)
            )
            _, _, diag, stab = cache[key]
            np.savez(d / (key + ".npz"), diag=diag, stability=stab, n=4 * len(idx))
            print(
                panel,
                key,
                diag.mean(0).round(4),
                round(time.perf_counter() - tic),
                flush=True,
            )
    del innovations
    for w in widths:
        file = d / f"m{w}.npz"
        if file.is_file():
            continue
        results = []
        last = None
        masks = []
        for key, (slots, count) in design.items():
            if slots != last:
                c = measurements(b, cost, w - slots)
                if not slots:
                    original_b = load(f"m{w}", base / panel).field.codec.model.codec
                    np.testing.assert_array_equal(original_b.order, c.order)
                    np.testing.assert_array_equal(original_b.ranks, c.ranks)
                op = Reconcile(c)
                z = c.combine(x, t)
                y = c.restore_mean(z, clip=False)
                arr = z, c.base_value(z), y
                last = slots
            masks.append(np.isin(idx, c.order[: c.limit]))
            a = evaluate(c, op, x, t, arr, idx, sites, multi, cache.get(key))
            results.append(a)
            print(
                panel,
                w,
                key,
                a[0].mean(0)[:5].round(4),
                round(time.perf_counter() - tic),
                flush=True,
            )
        values, single, joint = map(np.array, zip(*results, strict=True))
        if w != 2816:
            old = np.load(reference / panel / f"m{w}.npz")
            np.testing.assert_allclose(
                values[0, :, :4], old["values"][0, :, :4], atol=2.0e-5
            )
            np.testing.assert_allclose(
                single[0], old["stress"][0][:, [1, 0, 3, 4, 5]], atol=3.0e-5
            )
        assert np.isfinite(values).all() and np.isfinite(joint).all()
        np.savez(
            file,
            values=values,
            metrics=metrics,
            arms=list(design),
            single=single,
            joint=joint,
            stress=stress,
            sites=sites,
            multi=multi,
            idx=idx,
            mask=masks,
        )


if __name__ == "__main__":
    with get_context("fork").Pool(min(3, int(os.getenv("WORKERS", 3)))) as pool:
        pool.map(run, screens)
    print("checked all reconstructions", flush=True)
