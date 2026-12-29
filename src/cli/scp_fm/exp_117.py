"""Select an indirect effect descriptor with held-out folds exclusively within training."""

import json

import numpy as np

from src.cli.scp_fm.exp_116 import out as prev
from src.nn.scp_fm.population import Chart
from src.nn.scp_fm.response import all_models, select
from src.nn.scp_fm.tau import Tau

out = prev.parent / "exp_117"


def train():
    out.mkdir(exist_ok=True)
    net = Tau.load(prev / "model")
    p = net.model
    f = np.load(out.parent / "exp_096/train.npz")
    idx = f["idx"]
    z = f["z"][:, 0].astype(float)
    b = p.codec
    u = Chart(b).convert(b.take(z))
    y = u[:, b.depth_index + 2 :]
    m = z[:, : len(p.baseline)].copy()
    actual = m[np.arange(len(m)), idx].copy()
    base = p.baseline[idx]
    m[np.arange(len(m)), idx] = base
    q = (m - b.basis.center) @ b.basis.axes
    choice, val, direct = select(p.train, q, m, y, base, actual)
    np.savez(out / "cv.npz", scores=val, direct=direct, q=q)
    (out / "grid.json").write_text(json.dumps([None] + all_models()))
    (out / "choice.json").write_text(json.dumps(choice, indent=2))
    print(choice)


if __name__ == "__main__":
    train()
