"""Original full-expression nine-metric bootstrap criterion on the compact count flow."""

import json
import os
import sys
from multiprocessing import get_context

import numpy as np
import torch

from src.cli.pop_fm.exp_125 import normalized
from src.cli.pop_fm.kolf import panels
from src.cli.pop_fm.score_096 import seeds
from src.cli.scp_fm.exp_143 import out as previous
from src.cli.scp_fm.exp_143 import root
from src.cli.scp_fm.panel_eval import draw_seed, jobs
from src.cli.scp_fm.screens import partition
from src.evaluation.pop_fm.bootstrap.pop_bootstrap import METRICS, reference_limits
from src.evaluation.pop_fm.bootstrap.pop_bootstrap_cpu import bootstrap_cpu
from src.evaluation.pop_fm.bootstrap.pop_bootstrap_gpu import bootstrap_gpu
from src.evaluation.pop_fm.metrics.pop_mmd import fit_bandwidths
from src.evaluation.pop_fm.refine_scores import score_batch
from src.nn.scp_fm.comparisons import GlobalFlow
from src.nn.scp_fm.fit_local import pool_rows
from src.nn.scp_fm.psi import AllocatedFlow

out = root.parent / "exp_146"
memo = {}
arms = [
    "empirical",
    "independent",
    "psi",
    "resampled",
    "linear",
    "wave",
    "full",
    "marginal",
]


def bootstrap(a, s, i, seed, r):
    eligible = np.ptp(a[:, s["selected"]], axis=0) > 0
    draws = np.random.default_rng([14601, i, seed, r]).integers(
        len(a), size=(1000, len(a))
    )
    d = bootstrap_cpu(a, draws, s)
    d.update(bootstrap_gpu(a, draws, s, device="cpu", batch_size=24))
    ref = np.column_stack([d[k] for k in METRICS])
    if i == memo["valid"][0]:
        other = score_batch(
            {"check": a[draws[:2]]}, np.stack((a, a)), s, np.stack((eligible, eligible))
        )["check"]
        np.testing.assert_allclose(ref[:2], other, atol=2e-7, rtol=1e-6)
    return ref, eligible


def job(task):
    i, seed, r = task
    ids = np.random.default_rng([12601, i, 128, seed, r]).choice(
        memo["sizes"][i], (2, 128), replace=False
    )
    x, other = memo["x"][memo["edges"][i] + ids]
    a = normalized(x)
    s = memo["stats"]
    ref, eligible = bootstrap(a, s, i, seed, r)
    ix = np.random.default_rng([14602, i, seed, r]).integers(128, size=128)
    records = {"empirical": a[ix], "independent": normalized(other)}
    draw = draw_seed(i, seed, r)
    for name, m in memo["models"].items():
        u = m.coordinates(m.encode(x))
        z = normalized(m.decode(u, draw))
        records[name] = z
        if name == "psi":
            records["resampled"] = z[ix]
            full, h = m.lift(u)
            records["marginal"] = normalized(m.codec.reader(h, draw).marginal(full))
    scores = score_batch(
        {k: v[None] for k, v in records.items()}, a[None], s, eligible[None]
    )
    return task, ref, np.stack([scores[k][0] for k in arms])


def run(panel, role, dest, workers, model_path=None):
    torch.set_num_threads(1)
    dest.mkdir(exist_ok=True, parents=True)
    p = previous / panel if model_path is None else model_path
    m = AllocatedFlow.load(p / "psi")
    models = {"psi": m}
    for k in ["linear", "wave", "full"]:
        models[k] = GlobalFlow.load(p / k, m)
    stats = dict(np.load(root / panel / "statistics.npz"))
    bg, x, *_ = partition(panel, "train", True)
    e = np.load(root / panel / "training.npz")["encoder_rows"]
    a = normalized(pool_rows(bg, x, e))
    widths = fit_bandwidths(a, [np.arange(len(a))], seed=14600, scales=[0.5, 1.0, 2.0])
    del a, bg, x
    stats["mmd_bandwidths"] = widths
    _, x, idx, sizes, genes = partition(panel, role, True)
    valid = np.flatnonzero(sizes >= 256)
    memo.clear()
    memo.update(
        stats=stats,
        models=models,
        x=x,
        edges=np.r_[0, np.cumsum(sizes)],
        sizes=sizes,
        valid=valid,
    )
    tasks = [(i, seed, r) for seed in seeds for r in range(2) for i in valid]
    result = {}
    print(panel, "strict", role, len(valid), widths)
    with get_context("fork").Pool(workers) as pool:
        for task, u, w in jobs(pool, job, tasks):
            result[task] = u, w
    ref, v = [
        np.stack(a).reshape((6, len(valid)) + a[0].shape)
        for a in zip(*(result[t] for t in tasks), strict=True)
    ]
    _, limit = reference_limits([ref.mean((0, 1))], 0.95)
    assert np.isfinite(v).all() and np.isfinite(limit).all()
    np.savez(
        dest / "strict.npz",
        names=genes[idx[valid]],
        arms=arms,
        values=v,
        reference=ref,
        threshold=limit,
        widths=widths,
        metrics=METRICS,
    )
    summary = dict(threshold=limit.tolist(), metrics=list(METRICS))
    print("upper", limit.round(7))
    for name, y in zip(arms, v.mean((0, 1)), strict=True):
        summary[name] = dict(
            scores=y.tolist(),
            passed=(y <= limit).tolist(),
            total=int((y <= limit).sum()),
        )
        print(name, summary[name]["total"], y.round(7))
    (dest / "strict.json").write_text(json.dumps(summary, indent=2))
    memo.clear()


if __name__ == "__main__":
    for panel in sys.argv[1:] or [*panels, "H1"]:
        run(panel, "validation", out / panel, int(os.getenv("WORKERS", "8")))
