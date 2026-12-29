"""Re-fit independent chi systems without historical intermediate parameters."""

import json
import os
import sys
import time

import numpy as np

from src.cli.pop_fm import h1, kolf
from src.cli.scp_fm.screens import evaluation_axes, partition
from src.nn.scp_fm.chi import LocalFlow
from src.nn.scp_fm.fit_local import fit_local

out = h1.out.parent / "exp_137"


def audit(root, model, bg, names):
    m = LocalFlow.load(root)
    c, d = m.prepare(names)
    checks = []
    for i, t in enumerate(names):
        x = bg[np.random.default_rng([13709, i]).integers(len(bg), size=128)]
        ctx = (c[i], d[i])
        a = m.encode(x)
        z = m.coordinates(a)
        y = m.transport(z, ctx)
        p = m.path(z, ctx)
        np.testing.assert_allclose(p[-1], y, atol=2e-7)
        b = m.from_coordinates(p)
        eig = np.linalg.eigvalsh(m.chart.cross.matrix(b[:, : m.chart.main])).min()
        if i < 3:
            v, z0, y0 = model.predict(x, t, seed=43 + i)
            np.testing.assert_array_equal(z0, z)
            np.testing.assert_allclose(y0, y, rtol=1e-6, atol=1e-7)
            np.testing.assert_array_equal(v, m.decode(y, seed=43 + i))
            assert v.dtype.kind in "iu" and v.min() >= 0 and v.sum(1).min() > 0
        diffs = [
            np.max(abs(a - k))
            for k in [b[0], m.encode(x[::-1]), m.encode(np.vstack([x, x]))]
        ]
        full, h = m.lift(y)
        assert np.isclose(h[32::14].sum(), 1) and h[32::14].min() >= 0
        assert max(diffs) < 1e-4 and eig > 0
        checks.append([*diffs, eig])
    v = np.stack(checks)
    return dict(
        width=m.width,
        bytes=sum(x.stat().st_size for x in root.glob("*.npz")),
        max_diff=v[:, :3].max(0).tolist(),
        minimum_eigenvalue=v[:, 3].min(),
        rank=m.field.basis.shape[1],
    )


def build(panel, dest, seed, workers, keep_stats=True):
    start = time.perf_counter()

    def log(*args):
        print(panel, round(time.perf_counter() - start, 2), *args, flush=True)

    dest.mkdir(exist_ok=True, parents=True)
    bg, x, idx, sizes, genes = partition(panel, "train", True)
    log(bg.shape, x.shape, len(idx), seed)
    keep = {}
    m = fit_local(
        bg, x, idx, sizes, genes, seed=seed, workers=workers, keep=keep, progress=log
    )
    m.save(dest / "model")
    elapsed = time.perf_counter() - start
    if keep_stats:
        np.savez(dest / "training.npz", **keep)
        assert not set(keep["encoder_rows"]).intersection(keep["evaluator_rows"])
        stats = evaluation_axes(bg, x, keep["evaluator_rows"], seed)
        np.savez(dest / "statistics.npz", **stats)
    else:
        np.savez(
            dest / "rows.npz", **{k: v for k, v in keep.items() if k.endswith("rows")}
        )
    report = audit(dest / "model", m, bg, genes[idx[:12]])
    report.update(
        panel=panel,
        seed=seed,
        train=[len(x), len(bg), len(idx)],
        fitting_seconds=elapsed,
    )
    (dest / "audit.json").write_text(json.dumps(report, indent=2))
    log("ready", report)


if __name__ == "__main__":
    for panel in sys.argv[1:] or [*kolf.panels, "H1"]:
        build(panel, out / panel, 13700, int(os.getenv("WORKERS", "8")))
