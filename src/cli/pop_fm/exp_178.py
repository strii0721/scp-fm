"""Refit transports including additive spectral fields at equal and unequal widths."""

import json
import os
import sys
import time

import numpy as np

from src.cli.pop_fm.exp_177 import out as screen
from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.exp_170 import check, locations, root
from src.cli.scp_fm.screens import partition
from src.nn.scp_fm.composition import ProfileFlow
from src.nn.scp_fm.fit_population import measurements
from src.nn.scp_fm.omega import OmegaFlow, training_moments
from src.nn.scp_fm.psi import AllocatedFlow
from src.nn.scp_fm.spectral import SpectralFlow, prefix, spectral_bank

out = root.parent / "exp_178"
configs = {
    "short5158": (4192, 128),
    "medium5158": (4064, 256),
    "wide5158": (3808, 512),
    "short5062": (4096, 128),
    "wide5062": (3712, 512),
    "wide5670": (4320, 512),
}
keys = ["comp5158", *configs]


def load(name, d, seed=13700):
    if name == "comp5158":
        return ProfileFlow.load(locations(seed, d.name)["profiles"] / name)
    return SpectralFlow.load(d / name)


def fit(panel, d, seed, workers, keys):
    src = locations(seed, panel)
    d.mkdir(exist_ok=True, parents=True)
    t = time.perf_counter()
    bg, x, idx, sizes, genes = partition(panel, "train", True)
    tr = dict(np.load(src["fit"] / "training.npz"))
    psi = AllocatedFlow.load(src["comparisons"] / "psi")
    cache = training_moments(psi, tr)
    b = psi.field.codec.model.codec
    cost = np.load(src["allocation"] / "table.npy")
    base = ProfileFlow.load(src["profiles"] / "comp5158")
    p = dict(np.load(src["profiles"] / "table_composition.npz"))
    bank = spectral_bank(b.basis, bg, x, sizes, tr, 512, workers=workers)
    print("features", panel, round(time.perf_counter() - t, 3))
    np.savez(d / "spectral.npz", controls=bank[1], full=bank[2])
    if seed == 13700:
        from src.nn.pop_fm.beta.compact.spectral import Spectrum

        chosen = Spectrum.load(screen / panel / "wide.npz")
        for key in ("axes", "center", "scale"):
            np.testing.assert_array_equal(getattr(chosen, key), getattr(bank[0], key))
    audit = {"comp5158": dict(width=base.width)}
    test = bg[np.random.default_rng([seed, 3, 1]).integers(len(bg), size=128)]
    for key in keys:
        width, q = configs[key]
        tic = time.perf_counter()
        if width == 4320:
            parent = base
        else:
            c = measurements(b, cost, width)
            u = OmegaFlow.fit_from(psi, tr, 8, 128, c, cache)
            parent = ProfileFlow.fit_from(
                u, tr, (base.chart.profile, p["controls"], p["full"])
            )
        extra = prefix(bank, q)
        m = SpectralFlow.fit_from(parent, tr, p, extra)
        elapsed = time.perf_counter() - tic
        assert m.width == base.width - 4320 + width + q
        np.testing.assert_allclose(m.encode(test)[-q:], extra[1][1], atol=1.0e-5)
        z = m.coordinates(m.encode(test))
        y = m.decode(z, seed=89, spectral=0.0)
        t0 = parent.decode(
            parent.coordinates(parent.encode(test)), seed=89, strength=0.1
        )
        np.testing.assert_array_equal(y, t0)
        report = check(m, d / key, test, genes[idx[0]])
        ctx = tuple(v[0] for v in m.prepare([genes[idx[0]]]))
        v = m.transport(z, ctx)
        report.update(
            seconds=elapsed,
            motion=float(np.linalg.norm(v[-q:] - z[-q:])),
            influence=float(np.mean(m.decode(z, seed=89) != y)),
        )
        audit[key] = report
        print(panel, key, report, flush=True)
    (d / "audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    assert json.loads((screen / "decision.json").read_text())["choice"] == "wide_1.0"
    for panel in sys.argv[1:] or ["H1", *panels]:
        fit(panel, out / panel, 13700, int(os.getenv("WORKERS", 8)), configs)
