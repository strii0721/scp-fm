"""Permutation controls, wider blocks and stress under matched alternative groupings."""

import json
import os
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_228 import adapt, density, keys, panels, root
from src.cli.pop_fm.exp_228 import load as short
from src.cli.scp_fm.exp_227 import (
    bank,
    change,
    check,
    measure,
    partition,
    profile,
    profiles,
)
from src.nn.scp_fm.mixed import MixedFlow

out = root.parent / "exp_229"


def options():
    s = json.loads((root.parent / "exp_228" / "decision.json").read_text())
    val = min(
        (loss, key)
        for key, loss in zip(s["arms"], s["loss"], strict=True)
        if key.startswith("w")
    )[1]
    return ["base", "shuffle", val, "w8_fit" if val != "w8_fit" else "w4_fit"]


def layout(arms):
    return {
        k + ("_" + op if op != "base" else ""): (k, op) for k in keys for op in arms
    }


def load(name, d):
    return short(name, d.name) if name in keys else MixedFlow.load(d / name)


def fit(panel, k, arms):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    top = short(k, panel)
    b = top.field.codec.model.codec
    tr = dict(np.load(root / panel / "training.npz"))
    prof = profile("comp5158", profiles / panel)
    p = dict(np.load(profiles / panel / "table_composition.npz"))
    scale_key = json.loads((root.parent / "exp_191" / "decision.json").read_text())[
        "chosen"
    ]
    bg, _, idx, _, genes = partition(panel, "train", False)
    x = bg[np.random.default_rng([13700, 3, 1]).integers(len(bg), size=128)]
    record = d / (k + "_audit.json")
    audit = json.loads(record.read_text()) if record.exists() else {}
    for key in arms[1:]:
        name = k + "_" + key
        if name in audit:
            continue
        c = adapt(b, key)
        np.testing.assert_allclose(density(b), density(c), atol=1e-9)
        parent = change(prof, c)
        m0 = MixedFlow.fit_from(parent, tr, p, top.chart.op.curve)
        v = bank(c, c.take(tr["controls"]), m0.field.scale)[scale_key]
        m = MixedFlow.fit_from(parent, tr, p, top.chart.op.curve, multiplier=v)
        desc = check(m, d / name, x, genes[idx[0]])
        a = m.encode(x)
        err = abs(a - m.from_coordinates(m.coordinates(a))).max()
        assert m.width == top.width and err < 5e-4
        desc.update(roundtrip=float(err), exact=c.exact)
        print(panel, name, desc, flush=True)
        audit[name] = desc
        record.write_text(json.dumps(audit, indent=2))
    path = d / (k + "_stress.npz")
    if not path.exists():
        stress(path, b, tr["controls"], arms)


def raw_groups(b):
    return [
        q[b.avg[q] > 0.05]
        for lo, hi, w in b.sections
        for q in b.order[lo:hi].reshape(-1, w.shape[1])
    ]


def plans(b, rows, j):
    rng = np.random.default_rng([22900, j])
    blocks = [q for q in raw_groups(b) if len(q) >= 8]
    if len(blocks) < 8:
        raise ValueError("Too few eligible groups")
    for joint in (1, 0):
        for size in (1, 2, 4, 8):
            ix = []
            for _ in range(rows):
                if joint:
                    block = blocks[rng.integers(len(blocks))]
                    sample = rng.choice(block, size, replace=False)
                else:
                    take = rng.choice(len(blocks), size, replace=False)
                    sample = np.array([rng.choice(blocks[i]) for i in take])
                ix.append(sample)
            for direction in (-1, 1):
                yield (j, joint, size, direction), np.stack(ix)


def stress(path, b, ctrl, arms, fourth=False):
    rows = 24
    g = len(b.avg)
    ref = ctrl[:rows]
    codecs = [b, *[adapt(b, k) for k in arms[1:]]]
    groupings = [adapt(b, "w4_fit")] if fourth else [b, codecs[1], adapt(b, "w8_fit")]
    previous = [a.restore_mean(a.take(ref)) for a in codecs]
    test = []
    patterns = []
    sites = []
    for j, origin in enumerate(groupings, start=3 if fourth else 0):
        samples = list(plans(origin, rows, j))
        baseline = np.stack([ref.copy() for _ in samples])
        for i, (setting, ix) in enumerate(samples):
            patterns.append(setting)
            sites.append(np.pad(ix, ((0, 0), (0, 8 - ix.shape[1])), constant_values=-1))
            baseline[i, np.arange(rows)[:, None], ix] *= 1 + 0.9 * setting[-1]
        results = []
        for a, before in zip(codecs, previous, strict=True):
            estimate = a.restore_mean(a.take(baseline))
            scores = []
            for i, (setting, ix) in enumerate(samples):
                ind = (np.arange(rows)[:, None], ix)
                t = baseline[i, :, :g]
                sq = (estimate[i] - t) ** 2
                reg = (estimate[i] - before) ** 2
                reg[ind] = 0.0
                v = (t - ref[:, :g]) ** 2
                scores.append(
                    np.stack([sq[ind].mean(1), reg.sum(1), v[ind].mean(1)], 1)
                )
            results.append(scores)
        test.append(np.stack(results, 1))
    a = np.concatenate(test)
    assert np.isfinite(a).all()
    np.savez(path, pattern=patterns, sites=sites, scores=a, arms=arms)
    print(path, np.sqrt(a[..., 0].mean((0, 2))), flush=True)


def single(task):
    return fit(*task)


def evaluation(panel):
    measure(panel, out, layout(options()), load)


if __name__ == "__main__":
    screens = ["H1", *panels]
    arms = options()
    print(arms)
    with get_context("fork").Pool(int(os.getenv("WORKERS", 4))) as pool:
        pool.map(single, [(panel, k, arms) for k in keys for panel in screens])
        pool.map(evaluation, screens)
