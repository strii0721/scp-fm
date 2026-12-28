"""Refit velocities on the actual composition coordinates at matched widths."""

import json
import os
import sys
import time

import numpy as np

from src.cli.pop_fm.exp_152 import previous, root
from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.screens import partition
from src.nn.scp_fm.composition import ProfileFlow, profile_bank
from src.nn.scp_fm.fit_population import measurements
from src.nn.scp_fm.omega import OmegaFlow, training_moments
from src.nn.scp_fm.psi import AllocatedFlow

out = root.parent / "exp_161"
layouts = {
    "base5030": (128, 4320, None),
    "genes5158": (128, 4448, None),
    "comp5158": (128, 4320, "composition"),
    "waves5158": (128, 4320, "waves"),
    "genes5314": (128, 4604, None),
    "comp5314": (128, 4476, "composition"),
    "waves5314": (128, 4476, "waves"),
    "comp4902": (96, 4096, "composition"),
    "waves4902": (96, 4096, "waves"),
}
keys = ["psi", *layouts]


def load(name, path):
    if name == "psi":
        return AllocatedFlow.load(previous / path.name / name)
    cls = OmegaFlow if layouts[name][2] is None else ProfileFlow
    return cls.load(path / name)


def check(m, name, d, x, t):
    p = d / name
    m.save(p)
    saved = load(name, d)
    u = m.encode(x)
    z = m.coordinates(u)
    np.testing.assert_array_equal(saved.encode(x), u)
    np.testing.assert_array_equal(saved.coordinates(u), z)
    back = m.from_coordinates(z)
    errors = {
        "merge": float(
            abs((m.encode(x[:48]) * 3 + m.encode(x[48:]) * 5) / 8 - u).max()
        ),
        "perm": float(abs(m.encode(x[::-1]) - u).max()),
        "repeat": float(abs(m.encode(np.tile(x, (2, 1))) - u).max()),
        "chart": float(abs(back - u).max()),
    }
    if max(errors.values()) > 3.0e-4:
        raise ArithmeticError(errors)
    y, z0, z1 = saved.predict(x, t, 43)
    np.testing.assert_array_equal(z, z0)
    np.testing.assert_array_equal(y, m.decode(z1, 43))
    ctx = tuple(q[0] for q in m.prepare([t]))
    path = m.path(z, ctx)
    np.testing.assert_allclose(path[0], z, atol=1.0e-6)
    np.testing.assert_allclose(path[-1], z1, atol=1.0e-6)
    xhat = m.from_coordinates(path)
    eig = np.linalg.eigvalsh(m.chart.cross.matrix(xhat[:, : m.chart.main])).min()
    assert (
        eig >= -1.0e-6 and y.dtype.kind in "iu" and y.min() >= 0 and y.sum(1).min() > 0
    )
    errors.update(width=m.width, bytes=z.nbytes, smallest=float(eig))
    if isinstance(m, ProfileFlow):
        mass = m.profile_at(path)
        np.testing.assert_allclose(mass[0], u[-128:], atol=1.0e-5)
        assert mass.min() >= 0 and mass.reshape(-1, 32).sum(1).max() <= 1.000001
        pure = m.decode(z1, 43, strength=0.0)
        np.testing.assert_array_equal(np.sort(y, axis=0), np.sort(pure, axis=0))
        np.testing.assert_array_equal(y.sum(1), pure.sum(1))
        errors["changed"] = float(np.mean(pure != y))
        errors["moved"] = float(np.linalg.norm(z1[-128:] - z0[-128:]))
    return errors


def run(panel, workers):
    begin = time.perf_counter()
    d = out / panel
    d.mkdir(exist_ok=True, parents=True)
    bg, x, idx, sizes, genes = partition(panel, "train", True)
    train = dict(np.load(root / panel / "training.npz"))
    m = load("psi", d)
    np.testing.assert_array_equal(m.genes, genes)
    b = m.field.codec.model.codec
    cost = np.load(root.parent / "exp_141" / panel / "table.npy")
    cache = training_moments(m, train)
    bank = {}
    for mode in ("composition", "waves"):
        p, h, v = profile_bank(b.basis, bg, x, sizes, train, mode, workers=workers)
        bank[mode] = (p, h, v)
        np.savez(d / f"table_{mode}.npz", controls=h, full=v)
        print(panel, mode, len(v), time.perf_counter() - begin)
    res = {}
    models = {}
    for name, (r, w, mode) in layouts.items():
        if (r, w) not in models:
            c = measurements(b, cost, w)
            models[r, w] = OmegaFlow.fit_from(m, train, 8, r, c, cache)
        source = models[r, w]
        model = (
            source if mode is None else ProfileFlow.fit_from(source, train, bank[mode])
        )
        assert model.width == int(name[-4:]) - 96 + b.extra.shape[1]
        a = bg[np.random.default_rng([16101]).integers(len(bg), size=128)]
        res[name] = check(model, name, d, a, genes[idx[0]])
        print(panel, name, res[name], round(time.perf_counter() - begin, 2), flush=True)
    (d / "audit.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        run(panel, int(os.getenv("WORKERS", "4")))
