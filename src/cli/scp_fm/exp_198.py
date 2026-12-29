"""An exact-width local versus global dictionary control with matched point fitting."""

import json
import os
import sys

import numpy as np

from src.cli.scp_fm.exp_184 import check, panels, partition, profile, profiles, root
from src.cli.scp_fm.exp_184 import out as initial
from src.nn.pop_fm.beta.compact.curve import Curve
from src.nn.pop_fm.beta.compact.matching import Dictionary
from src.nn.scp_fm.augmented import AugmentedFlow
from src.nn.scp_fm.matching import MatchedFlow, fit_alternate, training_tables

out = root.parent / "exp_198"
configs = {"base": None, "soft": 128, "wave": 128, "radial": 128, "omit": 0}


def load(key, d):
    if key == "base":
        return AugmentedFlow.load(initial / d.name / key)
    return MatchedFlow.load(d / key)


def fit(panel, workers):
    d = out / panel
    d.mkdir(parents=True, exist_ok=True)
    t = dict(np.load(root / panel / "training.npz"))
    m = profile("comp5158", profiles / panel)
    p = dict(np.load(profiles / panel / "table_composition.npz"))
    ref = load("base", d)
    curve = Curve.fit(t["controls"], len(m.genes))
    bg, x, idx, _, genes = partition(panel, "train", True)
    sample = bg[np.random.default_rng([13700, 3, 1]).integers(len(bg), size=128)]
    basis = m.codec.basis
    v = m.stats.project(bg[t["factor_rows"]], basis)
    family = {k: Dictionary.make(m.stats, k, v) for k in ("soft", "wave", "radial")}
    if all((d / f"{k}.npz").exists() for k in family):
        h = {k: dict(np.load(d / f"{k}.npz")) for k in family}
    else:
        h = training_tables(basis, list(family.values()), bg, x, t, workers)
        for k, row in h.items():
            np.savez(d / f"{k}.npz", **row)
    for key, z in h["soft"].items():
        print(panel, key, "error", abs(t[key] - z).max())
        np.testing.assert_allclose(t[key], z, atol=1.0e-4)
    info = {}
    for key, rank in configs.items():
        if rank is None:
            continue
        kind = "soft" if key == "omit" else key
        train = t if kind == "soft" else dict(t, **h[kind])
        model = fit_alternate(m, train, p, curve, family[kind], rank)
        a = model.encode(sample)
        raw = ref.encode(sample)
        g = ref.chart.main + 32
        np.testing.assert_array_equal(a[:g], raw[:g])
        np.testing.assert_array_equal(a[-128:], raw[-128:])
        if key == "soft":
            np.testing.assert_array_equal(a, raw)
            np.testing.assert_array_equal(model.coordinates(a), ref.coordinates(raw))
        b = model.coordinates(a)
        trip = float(abs(a - model.from_coordinates(b)).max())
        repeat = float(abs(a - model.encode(np.tile(sample, (2, 1)))).max())
        assert (
            model.width == ref.width + rank - 128 and trip < 5.0e-4 and repeat < 1.0e-4
        )
        report = check(model, d / key, sample, genes[idx[0]])
        report.update(roundtrip=trip, repeat=repeat, bandwidth2=model.stats.bandwidth2)
        info[key] = report
        print(panel, key, report)
        (d / "audit.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        fit(panel, int(os.getenv("WORKERS", 2)))
