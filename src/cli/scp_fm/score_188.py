"""Compare transported, carried and shared-drift spectral fields at fixed base endpoints."""

import os
import sys
from multiprocessing import get_context

import numpy as np

from src.cli.scp_fm.exp_180 import out as previous
from src.cli.scp_fm.exp_188 import (
    PhaseFlow,
    conditional,
    modes,
    out,
    pad,
    panels,
    partition,
    root,
)
from src.cli.scp_fm.panel_eval import Experiment, env, jobs, run, seeds, source_rows

versions = ("predicted", "source", "shared")
arms = [k + "_" + v for k in modes for v in versions]
memo = {}


def endpoints(models, i, x):
    h = models["fixed"][0].encode(x)
    for key, (m, c, d) in models.items():
        a = m.coordinates(h)
        b = m.transport(a, (c[i], d[i]))
        for v in versions:
            u = b.copy()
            if v == "source":
                u[-512:] = a[-512:]
            if v == "shared":
                u[-512:] = a[-512:] + m.field.mean[-512:]
            yield key + "_" + v, m, u


class Compare(Experiment):
    def __init__(self, path, idx, genes, arms):
        super().__init__(path, idx, genes, arms)
        self.models = load(path.name, self.names)

    def generate(self, i, source, draw):
        for name, m, u in endpoints(self.models, i, source):
            yield name, m.decode(u, draw, preserve=7)


def load(panel, names):
    data = {}
    for k in modes:
        m = PhaseFlow.load(out / panel / k)
        data[k] = (m, *m.prepare(names))
    return data


def score(i):
    models = memo["models"]
    m = models["fixed"][0]
    true = memo["cells"][memo["edges"][i] : memo["edges"][i + 1]]
    op = m.chart.spectrum
    raw = m.encode(true)
    scores = m.codec.basis.projected(pad(true)).astype(float)
    q = scores.mean(0)
    cov = np.cov(scores.T, ddof=0)
    approx = m.chart.cross.matrix(raw[: m.chart.main])[:48, :48]
    observed = conditional(op, q, cov, approx, raw[-512:])
    target = raw[-512:].astype(float)
    fitted = []
    for seed in seeds:
        for r in range(2):
            x = env["control"][source_rows(i, seed, r)]
            values = np.stack([a.spectral_at(u) for _, a, u in endpoints(models, i, x)])
            fitted.append(values)
    t = np.stack(fitted)
    u = memo["reference"]
    actual = observed[0] - u["control_exact"]
    estimated = observed[1] - u["control_chart"]
    rm = lambda x: np.sqrt((x * x).mean(-1))
    delta = t - target
    forecast = np.stack(
        [rm(delta.mean(0)), rm(delta).mean(0), rm(t.std(0, ddof=1))], axis=1
    )
    return i, (
        np.stack([rm(actual), rm(estimated), rm(actual - estimated)], axis=1),
        forecast,
        target,
        t.mean(0),
    )


def evaluate(panel, workers):
    d = out / panel
    bg, cells, idx, sizes, genes = partition(panel, "validation", True)
    models = load(panel, genes[idx])
    memo.update(
        models=models,
        cells=cells,
        edges=np.r_[0, np.cumsum(sizes)],
        reference=dict(np.load(d / "train.npz")),
    )
    env.update(control=bg)
    with get_context("fork").Pool(workers) as pool:
        data = dict(jobs(pool, score, list(range(len(idx)))))
    memo.clear()
    env.clear()
    direct, forecast, target, means = [
        np.stack(a) for a in zip(*[data[i] for i in range(len(idx))], strict=True)
    ]
    assert np.isfinite(forecast).all()
    np.savez(
        d / "spectral_error.npz",
        modes=modes,
        arms=arms,
        observed=direct,
        forecast=forecast,
        target=target,
        means=means,
        names=genes[idx],
    )
    print(
        panel, "drift", direct.mean(0).round(6), "forecast", forecast.mean(0).round(6)
    )


def predict(panel, workers):
    d = out / panel
    run(panel, root / panel, d, "validation", workers, arms, Compare)
    a, b = [np.load(v / panel / "evaluation.npz") for v in [out, previous]]
    for src, ref in [
        ("fixed_predicted", "wide5670_locked"),
        ("fixed_source", "wide5670_source"),
    ]:
        i, j = list(a["arms"]).index(src), list(b["arms"]).index(ref)
        np.testing.assert_array_equal(a["hashes"][..., i], b["hashes"][..., j])
        np.testing.assert_allclose(a["scores"][:, i], b["scores"][:, j], atol=1.0e-7)
    print(panel, "checked")


if __name__ == "__main__":
    workers = int(os.getenv("WORKERS", 6))
    for panel in [v for v in sys.argv[1:] if v != "forecast"] or ["H1", *panels]:
        if "forecast" in sys.argv:
            evaluate(panel, workers)
        else:
            predict(panel, workers)
