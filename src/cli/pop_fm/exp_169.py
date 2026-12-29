"""Direct and twice-sampled empirical-distribution tests in the original spaces."""

import json
import os
import sys
from multiprocessing import get_context

import numpy as np
import torch

from src.cli.pop_fm.exp_094 import banks, measure, prepare
from src.cli.pop_fm.exp_107 import sample, spec
from src.cli.pop_fm.exp_125 import normalized
from src.cli.pop_fm.exp_125 import out as reference
from src.cli.pop_fm.exp_158 import fitted, models
from src.cli.pop_fm.exp_158 import out as legacy
from src.cli.pop_fm.exp_161 import load
from src.cli.pop_fm.exp_161 import out as main
from src.cli.pop_fm.exp_167 import settings
from src.cli.pop_fm.score_096 import seeds, setup, state
from src.cli.scp_fm.exp_168 import selection
from src.cli.scp_fm.panel_eval import jobs
from src.evaluation.pop_fm.refine_scores import METRICS, score_batch
from src.nn.pop_fm.beta.compact.marginal import refine
from src.nn.scp_fm.omega import OmegaFlow
from src.nn.scp_fm.psi import AllocatedFlow

out = main.parent / "exp_169"
main_models = ["psi", "base5030", "comp5158", "waves5158", "comp4902"]
memo = {}


def comparison(arrays, ref, stats):
    eligible = np.ptp(ref[:, :, stats["selected"]], axis=1) > 0
    return np.stack(list(score_batch(arrays, ref, stats, eligible).values()), axis=1)


def save(label, names, arrays, threshold):
    assert np.isfinite(arrays).all()
    print(label)
    for key, x in zip(names, arrays, strict=True):
        print(key, int((x <= threshold).sum()), x.round(6))
    (out / (label + ".json")).write_text(
        json.dumps(
            dict(
                metrics=list(METRICS),
                threshold=threshold.tolist(),
                arms=names,
                values=arrays.tolist(),
                passes=(arrays <= threshold).tolist(),
            ),
            indent=2,
        )
    )


def h1_job(task):
    i, t, seed, r = task
    raw, other, _, _ = sample(task)
    n = len(raw)
    a = normalized(raw)
    b = normalized(other)
    ix = np.random.default_rng([12502, i, seed, r]).integers(n, size=n)
    samples = {"empirical": a[ix], "independent": b}
    for k, m in memo["net"].items():
        z = m.coordinates(m.encode(raw))
        y = m.decode(
            z,
            seed=seed,
            n=n,
            **(dict(strength=0.1) if k.startswith(("comp", "waves")) else {}),
        )
        samples[k] = normalized(y)
        if k == "comp5158":
            u, _, _ = refine(
                y,
                m.field.codec.model.codec.basis.axes,
                m.lift(z)[0],
                seed,
                **memo["flags"],
            )
            samples[k + "_refined"] = normalized(u)
    samples.update({k + "_resample": x[ix] for k, x in list(samples.items())[2:]})
    v = {k: y[None] for k, y in samples.items()}
    return task, (list(samples), comparison(v, a[None], state["stats"])[0], n)


def h1(workers):
    setup("validation")
    names = sorted(state["targets"])
    ref = np.load(reference / "strict.npz")
    np.testing.assert_array_equal(names, ref["names"])
    np.testing.assert_array_equal(ref["metrics"], METRICS)
    state["stats"]["mmd_bandwidths"] = ref["widths"]
    spec.update(target=np.zeros(len(names), dtype=int))
    memo.update(
        net={k: load(k, main / "H1") for k in main_models}, flags=settings[selection()]
    )
    tasks = [(i, t, s, r) for s in seeds for r in range(2) for i, t in enumerate(names)]
    with get_context("fork").Pool(workers) as pool:
        table = dict(jobs(pool, h1_job, tasks))
    arms = table[tasks[0]][0]
    assert all(elem[0] == arms for elem in table.values())
    v = np.stack([table[k][1] for k in tasks]).reshape(6, len(names), len(arms), -1)
    n = np.array([table[k][2] for k in tasks]).reshape(6, -1)
    np.testing.assert_array_equal(n, ref["n"])
    np.testing.assert_allclose(
        v[:, :, :2], ref["values"][:, :, :2], rtol=1.0e-6, atol=2.0e-7
    )
    np.savez(
        out / "H1.npz",
        values=v,
        names=names,
        arms=arms,
        n=n,
        seeds=seeds,
        metrics=METRICS,
        threshold=ref["threshold"],
    )
    save("H1", arms, v.mean((0, 1)), ref["threshold"])


def old_job(task):
    li, r = task
    c, p, _, centers, limit = banks[li]
    old = np.load(legacy / f"scores_{li}_{r}.npz")
    np.testing.assert_array_equal(old["names"], sorted(p.test))
    stats = p.statistics
    all_values = []
    for ci, name in enumerate(sorted(p.test)):
        left, right = p.draws[name][:, r]
        assert not np.intersect1d(left, right).size
        x = c[left]
        a, b = [measure(c[u], stats, centers, limit)[0] for u in [left, right]]
        batch = np.stack([a] * len(seeds))
        idx = np.stack(
            [
                np.random.default_rng([9202, seed, li, ci, r]).integers(128, size=128)
                for seed in seeds
            ]
        )
        values = {"empirical": a[idx], "independent": np.stack([b] * len(seeds))}
        for k, m in memo[li].items():
            z = m.coordinates(m.encode(x))
            cells = [m.decode(z, seed=seed) for seed in seeds]
            values[k] = np.stack([measure(u, stats, centers, limit)[0] for u in cells])
        for k in models:
            values[k + "_resample"] = values[k][np.arange(len(seeds))[:, None], idx]
        result = comparison(values, batch, stats)
        np.testing.assert_allclose(
            result[:, [0]],
            old["scores"][ci, :, [-1], 0].reshape(len(seeds), 1, -1),
            rtol=1.0e-6,
            atol=2.0e-7,
        )
        np.testing.assert_allclose(
            result[:, -len(models) :],
            old["scores"][ci, :, : len(models), 0],
            rtol=1.0e-6,
            atol=2.0e-7,
        )
        all_values.append(result)
    tmp = out / f"tmp_{li}_{r}.npz"
    np.savez(
        tmp,
        values=np.stack(all_values),
        names=sorted(p.test),
        arms=list(values),
        seeds=seeds,
    )
    tmp.replace(out / f"direct_{li}_{r}.npz")
    return task


def lines(workers):
    prepare()
    for i in range(3):
        path = next(
            f.parent
            for f in fitted.glob("*/audit.json")
            if json.loads(f.read_text())["index"] == i
        )
        memo[i] = {
            k: (AllocatedFlow if k == "psi" else OmegaFlow).load(path / k)
            for k in models
        }
    tasks = [
        (i, r)
        for r in range(20)
        for i in range(3)
        if "--resume" not in sys.argv or not (out / f"direct_{i}_{r}.npz").exists()
    ]
    if tasks:
        with get_context("fork").Pool(workers) as pool:
            for k in jobs(pool, old_job, tasks):
                print("scored", k, flush=True)
    lines = []
    for i in range(3):
        data = [dict(np.load(out / f"direct_{i}_{r}.npz")) for r in range(20)]
        lines.append(np.stack([a["values"] for a in data]).mean((0, 1, 2)))
    ref = json.loads((legacy / "summary.json").read_text())
    np.testing.assert_array_equal(METRICS, ref["metrics"])
    save(
        "legacy", data[0]["arms"].tolist(), np.mean(lines, axis=0), np.array(ref["tau"])
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    workers = int(os.getenv("WORKERS", 6))
    out.mkdir(exist_ok=True, parents=True)
    if "legacy" not in sys.argv:
        h1(workers)
        memo.clear()
        state.clear()
    if "H1" not in sys.argv:
        lines(workers)
