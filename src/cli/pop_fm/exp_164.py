"""Addition, blocked coordinates, raw feasibility and repairs at fixed width."""

import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_161 import load, root
from src.cli.pop_fm.exp_161 import out as previous
from src.cli.pop_fm.kolf import panels
from src.cli.pop_fm.score_096 import seeds
from src.cli.pop_fm.score_157 import decompose
from src.cli.scp_fm.panel_eval import jobs
from src.cli.scp_fm.score_139 import recall
from src.cli.scp_fm.screens import partition
from src.nn.scp_fm.additive import AdditiveFlow

out = root.parent / "exp_164"
modes = ["root", "raw", "affine"]
models = ["comp5158", "waves5158"]
arms = [key + "_" + u for key in models for u in modes]
memo = {}


def samples(panel, bg, banks):
    n = min(len(bg), 1024)
    ids = np.random.default_rng(16401).choice(len(bg), n, replace=False)
    x = bg[ids]
    sizes = [16, 32, 64, 128, 256, 512]
    results = {}
    for key in models:
        f = banks[key + "_root"]
        atoms = np.stack([f.encode(x[j : j + 1]) for j in range(n)])
        pool = atoms.mean(axis=0, dtype=float)
        joint = f.encode(x)
        assert abs(joint - pool).max() < 1.0e-4
        for t in modes:
            results[key + "_" + t] = []
        for size in sizes:
            index = np.random.default_rng([16402, size]).integers(n, size=(192, size))
            z = np.stack([atoms[j].mean(axis=0, dtype=float) for j in index])
            sampled = f.encode(x[index[0]])
            assert abs(sampled - z[0]).max() < 1.0e-4
            for t in modes:
                a = key + "_" + t
                m = banks[a]
                u = m.coordinates(z)
                d = decompose(u, m.coordinates(pool))
                gain = decompose(
                    u[:, : m.chart.j + 1], m.coordinates(pool)[: m.chart.j + 1]
                )
                h = decompose(
                    u[:, m.chart.j + 1 :], m.coordinates(pool)[m.chart.j + 1 :]
                )
                merged = m.coordinates(z.mean(0))
                error = float(abs(u.mean(0, dtype=float) - merged).max())
                if t != "root" and error > 1.0e-5:
                    raise ArithmeticError((a, error))
                results[a].append(
                    dict(
                        n=size,
                        mean=d,
                        location=gain,
                        shape=h,
                        merge=error,
                        observed=float(abs(m.coordinates(sampled) - u[0]).max()),
                    )
                )
        print("sampling", panel, key, flush=True)
    (out / panel / "sampling.json").write_text(
        json.dumps(dict(rows=ids.tolist(), results=results), indent=2)
    )


def job(task):
    i, seed, r = task
    source = np.random.default_rng([10013, i, seed, r]).choice(
        len(memo["bg"]), 128, replace=True
    )
    x = memo["bg"][source]
    eligible = memo["sizes"][i] >= 256
    if eligible:
        cells = np.random.default_rng([12601, i, 128, seed, r]).choice(
            memo["sizes"][i], (2, 128), replace=False
        )
        real = memo["cells"][memo["edges"][i] + cells]
    info = []
    codes = []
    for key in models:
        f = memo["models"][key + "_root"]
        z = f.encode(x)
        if eligible:
            features = np.stack([f.encode(t) for t in real])
        chart = memo["models"][key + "_affine"].chart
        for method in modes:
            name = key + "_" + method
            m = memo["models"][name]
            a = m.coordinates(z)
            ctx = tuple(v[i] for v in memo["ctx"][name])
            tic = time.perf_counter()
            path = m.path(a, ctx)
            elapsed = time.perf_counter() - tic
            end = m.transport(a, ctx)
            np.testing.assert_allclose(end, path[-1], atol=2.0e-6)
            raw = m.chart.restore(path / m.field.scale + m.field.center)
            r1 = chart.repair_costs(raw)
            # Segment between the same source and a genuine observed endpoint.
            if eligible:
                v = m.coordinates(features)
                codes.append(v)
                u = np.linspace(0, 1, 9)[:, None]
                mix = (1 - u) * a + u * v[0]
                s = m.chart.restore(mix / m.field.scale + m.field.center)
                r2 = chart.repair_costs(s).max(0)
                interior = np.linalg.norm(
                    s - ((1 - u) * z + u * features[0]), axis=1
                ).max()
            else:
                r2 = np.full(3, np.nan)
                interior = np.nan
            info.append(np.r_[r1[-1], r1.max(0), r2, interior, elapsed])
    return task, np.stack(info), np.stack(codes) if eligible else None


def trial(panel, workers):
    d = out / panel
    d.mkdir(parents=True, exist_ok=True)
    src = previous / panel
    bg, x, idx, sizes, genes = partition(panel, "validation", True)
    train = dict(np.load(root / panel / "training.npz"))
    banks = {}
    reports = {}
    cells = bg[:128]
    for key, op in zip(models, ["composition", "waves"], strict=True):
        parent = load(key, src)
        profiles = dict(np.load(src / f"table_{op}.npz"))
        z = parent.encode(cells)
        for method in modes:
            name = key + "_" + method
            if method == "root":
                m = parent
            else:
                m = AdditiveFlow.fit_from(parent, train, profiles, method)
                m.save(d / name)
                old = m
                m = AdditiveFlow.load(d / name)
                np.testing.assert_array_equal(old.coordinates(z), m.coordinates(z))
                np.testing.assert_array_equal(
                    old.decode(old.coordinates(z), 17), m.decode(m.coordinates(z), 17)
                )
            np.testing.assert_array_equal(m.encode(cells), z)
            t = m.coordinates(z)
            a = m.coordinates(m.encode(cells[:39]))
            b = m.coordinates(m.encode(cells[39:]))
            error = float(np.max(abs((39 * a + 89 * b) / 128 - t)))
            roundtrip = float(np.max(abs(m.from_coordinates(t) - z)))
            reorder = float(np.max(abs(m.coordinates(m.encode(cells[::-1])) - t)))
            repeat = float(
                np.max(abs(m.coordinates(m.encode(np.vstack([cells, cells]))) - t))
            )
            if max(roundtrip, repeat, reorder) > 2.0e-4 or (
                method != "root" and error > 5.0e-4
            ):
                raise ArithmeticError((name, error, roundtrip, repeat, reorder))
            report = dict(
                merge=error,
                roundtrip=roundtrip,
                repeat=repeat,
                reorder=reorder,
                width=m.width,
            )
            print(panel, name, report, flush=True)
            banks[name] = m
            reports[name] = report
    (d / "audit.json").write_text(json.dumps(reports, indent=2))
    del train
    memo.update(
        models=banks,
        ctx={k: m.prepare(genes[idx]) for k, m in banks.items()},
        bg=bg,
        cells=x,
        edges=np.r_[0, np.cumsum(sizes)],
        sizes=sizes,
    )
    tasks = [(i, seed, r) for seed in seeds for r in range(2) for i in range(len(idx))]
    with get_context("fork").Pool(workers) as pool:
        values = {t: (v, c) for t, v, c in jobs(pool, job, tasks)}
    eligible = [t for t in tasks if sizes[t[0]] >= 256]
    hits = np.stack(
        [
            recall(np.stack([values[t][1][j] for t in eligible]))
            for j in range(len(arms))
        ]
    )
    q = np.stack([values[t][0] for t in tasks]).reshape(6, len(idx), len(arms), -1)
    np.savez(
        d / "readout.npz",
        hits=hits,
        arms=arms,
        names=genes[idx],
        sizes=sizes,
        costs=q,
        valid=genes[idx][sizes >= 256],
    )
    print(
        panel,
        "hits",
        hits.mean((1, 2, 3)).round(4),
        "repair",
        q[..., :3].mean((0, 1)).round(6),
    )
    samples(panel, bg, banks)
    memo.clear()


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        trial(panel, int(os.getenv("WORKERS", 4)))
