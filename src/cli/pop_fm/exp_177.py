"""Independent direction tests of higher-order score constraints, before integerization."""

import json
import os
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_161 import load, root
from src.cli.pop_fm.exp_161 import out as base
from src.cli.pop_fm.exp_176 import counts, kinds, source
from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.panel_eval import jobs
from src.cli.scp_fm.screens import partition
from src.evaluation.pop_fm.parity import values as contrast
from src.nn.pop_fm.beta.local.readout import complete
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.compact.spectral import Spectrum

out = root.parent / "exp_177"
options = {
    "raw": ("global", 256, False),
    "global": ("global", 256, True),
    "first": ("first", 256, True),
    "bands": ("bands", 256, True),
    "short": ("global", 128, True),
    "wide": ("global", 512, True),
}
settings = {
    "base": None,
    **{k + "_" + str(f): (k, f) for k in options for f in [0.5, 1.0]},
}
memo = {}


def projected(m, x, seed):
    b = m.field.codec.model.codec.basis
    u = m.coordinates(m.encode(x))
    full, h = m.lift(u)
    q, c = b.moments(full)
    reader = m.codec.reader(h, seed, len(x))
    y = reader.marginal(full)
    points = complete(reader.goal, b.projected(pad(y)), c) + q
    return points, reader.goal[:, 0]


def versions(m, x, points, draw):
    v, d = projected(m, x, draw)
    for key, s in settings.items():
        if s is None:
            y = v
            trace = np.ones(1)
        else:
            op = memo["bank"][s[0]]
            y, trace = op.solve(v, d, op.encode(points), s[1])
        diff = np.column_stack([d, y])
        ref = np.column_stack([d, v])
        error = np.max(abs(diff.T @ diff - ref.T @ ref)) / len(y)
        assert error < 1e-5 and abs(y.mean(0) - v.mean(0)).max() < 1.0e-5
        yield (
            y,
            np.array(
                [
                    error,
                    np.sqrt(np.mean((v - y) ** 2)),
                    trace.min() / max(trace[0], 1e-10),
                ]
            ),
        )


def measure(x):
    q = x - x.mean(0)
    u = q / memo["sd"]
    r = [
        np.sort(y @ w, axis=0)
        for y, w in zip([q, u, u[:, :7], u[:, 7:]], memo["directions"], strict=True)
    ]
    z = r[1] / r[1].std(0).clip(1e-6)
    return r + [(z**3).mean(0), (z**4).mean(0)]


def test(i):
    x = memo["x"]
    ids = np.random.default_rng([17751, i]).choice(
        memo["sizes"][i], (2, 128), replace=False
    )
    a, b = x[memo["edges"][i] + ids]
    basis = memo["basis"]
    raw = [basis.projected(pad(c)).astype(float) for c in [a, b]]
    real = list(map(measure, raw))
    v = []
    for y, info in versions(memo["m"], a, raw[0], 17791 + i):
        f = measure(y)
        v.append(
            [
                np.r_[
                    [np.sqrt(np.mean((g - h) ** 2)) for g, h in zip(f, r, strict=True)],
                    info,
                ]
                for r in real
            ]
        )
    return i, np.stack(v)


def parity(task):
    seed, key, n = task
    model = memo["m"]
    b = model.field.codec.model.codec
    a, w = source(b, memo["bg"], task)
    # The orthogonal contrast has no footprint in this 48-dimensional
    # diagnostic. Integer evidence for it is recorded separately.
    j = {"first": 0, "middle": 8, "late": 32}[key]
    t = np.stack([b.basis.projected(pad(v)).astype(float) for v in a])
    u = t[:, :, j : j + 3]
    center = u[0].mean(0)
    sd = u[0].std(0)
    true = contrast(u, center, sd)
    vals = []
    for h, v in zip(a, t, strict=True):
        score = []
        for y, _ in versions(model, h, v, 17705 + seed):
            score.append(contrast(y[:, j : j + 3], center, sd))
        vals.append(np.stack(score))
    return task, np.column_stack(
        [np.tile(true[0] - true[1], (len(settings), 1)), vals[0] - vals[1]]
    )


def run(panel, workers):
    d = out / panel
    d.mkdir(parents=True, exist_ok=True)
    model = load("comp5158", base / panel)
    bg, x, idx, sizes, genes = partition(panel, "train", True)
    basis = model.field.codec.model.codec.basis
    tr = np.load(root / panel / "training.npz")
    pts = basis.projected(pad(bg[tr["factor_rows"][:4096]])).astype(float)
    rng = np.random.default_rng(17703)
    directions = []
    for n in (48, 48, 7, 41):
        w = rng.normal(size=(n, 256))
        directions.append(w / np.linalg.norm(w, axis=0))
    bank = {
        k: Spectrum.fit(pts, width, mode, res)
        for k, (mode, width, res) in options.items()
    }
    for k, v in bank.items():
        v.save(d / f"{k}.npz")
    memo.update(
        m=model,
        basis=basis,
        bank=bank,
        bg=bg,
        x=x,
        sizes=sizes,
        edges=np.r_[0, np.cumsum(sizes)],
        sd=pts.std(0).clip(1e-6),
        directions=directions,
    )
    valid = np.flatnonzero(sizes >= 256)
    tasks = np.sort(
        np.random.default_rng(17720).choice(valid, min(len(valid), 24), replace=False)
    )
    with get_context("fork").Pool(workers) as pool:
        group = dict(jobs(pool, test, tasks))
        v = np.stack([group[i] for i in tasks])
        assert np.isfinite(v).all()
        np.savez(
            d / "train.npz", values=v, names=genes[idx[tasks]], arms=list(settings)
        )
        print(panel, v.mean(0)[:, :, :2].round(5))
        items = [(s, k, n) for s in range(8) for k in kinds[:3] for n in counts]
        tests = dict(jobs(pool, parity, items))
        values = np.stack([tests[i] for i in items]).reshape(
            8, 3, len(counts), len(settings), 4
        )
        np.savez(
            d / "stress.npz",
            values=values,
            kinds=kinds[:3],
            counts=counts,
            arms=list(settings),
        )
    memo.clear()
    return v.mean(0)


def choose(x):
    ratios = x / x[:, :1].clip(1e-12)
    ok = (ratios[:, :, 1, [0, 2, 3]] <= 1.02).all((0, 2))
    widths = np.array([0 if s is None else options[s[0]][1] for s in settings.values()])
    loss = ratios[:, :, 0, [0, 1, 3, 4, 5]].mean((0, 2)) + 0.0025 * widths / 128
    choice = np.argmin(np.where(ok, loss, np.inf))
    return dict(
        arms=list(settings),
        allowed=ok.tolist(),
        loss=loss.tolist(),
        choice=list(settings)[choice],
    )


if __name__ == "__main__":
    x = np.stack([run(p, int(os.getenv("WORKERS", 8))) for p in ["H1", *panels]])
    choice = choose(x)
    (out / "decision.json").write_text(json.dumps(choice, indent=2))
    print(choice)
