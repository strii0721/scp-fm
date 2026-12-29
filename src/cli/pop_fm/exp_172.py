"""Training-only allocation study with worst-intervention safeguards."""

import json
import os
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_171 import assess, fields, make, panels, root, stress
from src.cli.pop_fm.exp_171 import out as prev
from src.cli.scp_fm.panel_eval import jobs
from src.nn.pop_fm.beta.compact.risk import risk_codec, risk_table
from src.nn.scp_fm.chi import LocalFlow

out = root.parent / "exp_172"
budgets = [2560, 3264, 3712, 4096]
orders = ["blend", "snr"]
weights = [
    (0.85, 0.15, 0),
    (0.85, 0.10, 0.05),
    (0.70, 0.25, 0.05),
    (0.55, 0.4, 0.05),
    (0.35, 0.55, 0.10),
    (0.10, 0.8, 0.10),
    (0.05, 0.6, 0.35),
]
variants = {
    "walsh": None,
    **{f"{k}_{i}": (k, w) for k in orders for i, w in enumerate(weights)},
}
memo = {}


def build(b, costs, width, name):
    if name == "walsh":
        return make(b, costs["walsh"], None, width, "walsh")
    method, alpha = variants[name]
    return risk_codec(b, costs[method], width, method, alpha)


def job(task):
    width, name = task
    b = build(memo["b"], memo["cost"], width, name)
    assert b.n_mean == width + b.extra.shape[1]
    return task, assess(b, memo["x"], memo["y"], memo["idx"], memo["support"])


def study(panel, workers):
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    u = LocalFlow.load(root / panel / "model")
    b = u.field.codec.model.codec
    train = np.load(root / panel / "training.npz")
    costs = {k: risk_table(b, k) for k in orders}
    costs["walsh"] = np.load(root.parent / "exp_141" / panel / "table.npy")
    np.savez(d / "cost.npz", **costs)
    idx = u.field.codec.model.train["idx"]
    x, support = stress(b, train["controls"])
    t = train["full"][:, :3, : len(b.avg)]
    memo.update(
        b=b, cost=costs, x=np.vstack([t[:, 1], x]), y=t[:, 2], idx=idx, support=support
    )
    tasks = [(w, k) for w in budgets for k in variants]
    with get_context("fork").Pool(workers) as pool:
        result = dict(jobs(pool, job, tasks))
    v = np.stack([result[k][0] for k in tasks]).reshape(len(budgets), len(variants), -1)
    f = np.stack([result[k][1] for k in tasks]).reshape(
        len(budgets), len(variants), len(idx), -1
    )
    assert np.isfinite(v).all() and np.isfinite(f).all()
    old = np.load(prev / panel / "study.npz")
    np.testing.assert_allclose(old["values"][1:4, 1], v[:3, 0], rtol=1e-6, atol=1e-7)
    np.savez(
        d / "study.npz",
        values=v,
        failures=f,
        targets=idx,
        names=u.genes[idx],
        fields=fields,
        budgets=budgets,
        arms=list(variants),
    )
    print(panel, v[:, 0].round(4))
    memo.clear()
    return v


def select(y):
    r = y / y[:, :, :1].clip(1e-8)
    ok = (
        (r[..., 0] <= 1.03)
        & (r[..., 2] <= 1.15)
        & (r[..., 9] <= 1.15)
        & (y[..., 4] <= np.maximum(y[:, :, :1, 4] * 1.25, y[:, :, :1, 4] + 0.02))
    )
    score = (r[..., [0, 1, 2, 4, 9]] @ np.array([0.35, 0.15, 0.20, 0.10, 0.20])).mean(0)
    names = np.array(list(variants))
    chosen = names[np.argmin(np.where(ok.all(0), score, np.inf), axis=1)]
    return dict(
        arms=variants,
        budgets=budgets,
        allowed=ok.tolist(),
        score=score.tolist(),
        chosen=chosen.tolist(),
    )


if __name__ == "__main__":
    v = np.stack(
        [study(panel, int(os.getenv("WORKERS", 6))) for panel in ["H1", *panels]]
    )
    choice = select(v)
    (out / "decision.json").write_text(json.dumps(choice, indent=2))
    print("training choice", choice["chosen"])
