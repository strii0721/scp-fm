"""Choose kernels using training conditions, independently of all validation sampling."""

import json

import numpy as np

from src.cli.scp_fm.exp_128 import samples
from src.cli.scp_fm.references_135 import out, prep
from src.nn.sc_fm.contexts import blocks, crossfit, grid
from src.nn.scp_fm.chi import LocalFlow
from src.nn.scp_fm.phi import directions

prior = prep.parent / "exp_134"
original = grid.index(("profile", "linear", 3.0, 0.5))


def input_bank(m):
    b = m.field.codec.model.train
    h = np.load(out / "H1.npz")
    r = json.loads((out / "references.json").read_text())
    other = [np.load(out / (k + ".npz"))["features"] for k in r]
    v = h["abundance"].astype(float)
    v = (v - v[b["idx"]].mean(0)) / v[b["idx"]].std(0).clip(0.01)
    v = np.column_stack([v.clip(-6, 6), np.ones(len(v))])
    return dict(
        idx=b["idx"],
        profiles=b["profiles"],
        h1=h["features"],
        other=other,
        shape=h["shape"],
        abundance=v,
    )


def targets(m):
    _, draws, z, direct, w = samples(m.field.codec)
    s = np.load(prior / "local_stats.npz")
    z[:, -256:] = s["whole"]
    draws[..., -256:] = s["targets"]
    a = m.coordinates(z).astype(float)
    j = m.chart.j + 1
    a[:, j:] += (m.coordinates(draws).mean(1, dtype=float) - a).mean(0)[j:]
    b = m.field.codec.model
    idx = b.train["idx"]
    a += directions(m.field.codec, idx) * (
        (b.baseline[idx] - direct)[:, None] * m.field.scale
    )
    np.testing.assert_allclose(w @ a, m.field.mean, atol=1e-6)
    return a, w.astype(float)


def main():
    m = LocalFlow.load(prior / "residual")
    bank = input_bank(m)
    y, w = targets(m)
    parts = blocks(m)
    picked, specific, op, loss, rel = crossfit(bank, w, y, parts)
    np.savez(out / "cv.npz", endpoint=y, weights=w, coef=op, loss=loss, rel=rel)
    report = {
        "unified": picked,
        "specific": specific,
        "original": original,
        "grid": grid,
    }
    print("shared", picked, grid[picked], rel[picked], rel[picked].mean())
    print("original", grid[original], rel[original], rel[original].mean())
    print("specific", [(grid[k], rel[k, i]) for i, k in enumerate(specific)])
    print("non-null", np.sort(rel[1:].mean(1))[:8])
    (out / "frozen.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
