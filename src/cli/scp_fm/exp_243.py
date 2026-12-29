"""Test matched-width shared covariance frames at both ends of count transport."""

import json
import sys
import time

import numpy as np

from src.cli.pop_fm.exp_240 import out as ref
from src.cli.pop_fm.exp_242 import (
    heads,
    moments,
    screens,
    train_seeds,
)
from src.cli.pop_fm.exp_242 import load as earlier
from src.cli.pop_fm.exp_242 import out as cv
from src.cli.scp_fm.exp_195 import (
    change,
    check,
    measurements,
    partition,
    profile,
    profiles,
    root,
)
from src.cli.scp_fm.exp_195 import out as source
from src.cli.scp_fm.exp_230 import compare
from src.nn.pop_fm.beta.compact.diagonal import axes, fit_graph
from src.nn.pop_fm.beta.compact.metric import bank
from src.nn.scp_fm.augmented import AugmentedFlow
from src.nn.scp_fm.cross_projection import with_cross
from src.nn.scp_fm.dispersion import AlignedFlow
from src.nn.scp_fm.population_model import METRIC

out = cv.parent / "exp_243"
extra = {8: 0, 16: 292, 24: 520, 48: 820}


def layout(selection):
    configs = {"m2816": None, "aligned": None}
    for k in heads:
        if k == 8 and selection["8"] == "ordered":
            continue
        configs[f"h{k}"] = (k, 2816)
        if k > 8:
            configs[f"h{k}_fixed"] = (k, 2816 - extra[k])
    return configs


def load(name, d):
    if name == "m2816":
        return earlier(name, train_seeds[0], d.name)
    if name == "aligned":
        return AlignedFlow.load(ref / d.name / name)
    return AugmentedFlow.load(d / name)


def fit(panel, selection, configs):
    d = out / panel
    d.mkdir(parents=True, exist_ok=True)
    t = dict(np.load(root / panel / "training.npz"))
    p = dict(np.load(profiles / panel / "table_composition.npz"))
    prof = profile("comp5158", profiles / panel)
    cost = np.load(source / panel / "cost_16.npy")
    m = load("m2816", d)
    b = m.field.codec.model.codec
    _, v = moments(m, t["full"])
    bg, _, idx, _, genes = partition(panel, "train", False)
    x = bg[np.random.default_rng([13700, 3, 1]).integers(len(bg), size=128)]
    file = d / "fit.json"
    done = json.loads(file.read_text()) if file.exists() else {}
    for key, config in configs.items():
        if key in done:
            continue
        start = time.perf_counter()
        if config is not None:
            k, r = config
            graph = fit_graph(
                v[:, 1:], b.basis.log_depth, k, axes(v[:, 0], selection[str(k)])
            )
            c = b if r == 2816 else measurements(b, cost, r)
            base = with_cross(change(prof, c), graph)
            raw = AugmentedFlow.fit_from(base, t, p, m.chart.op.curve)
            w = bank(c, c.take(t["controls"]), raw.field.scale)[METRIC]
            model = AugmentedFlow.fit_from(base, t, p, m.chart.op.curve, multiplier=w)
            assert model.width == m.width + extra[k] + (r - 2816)
            info = check(model, d / key, x, genes[idx[0]])
        else:
            model = load(key, d)
            info = dict(width=model.width)
        z = model.encode(x)
        u = model.coordinates(z)
        error = abs(z - model.from_coordinates(u)).max()
        dup = abs(z - model.encode(np.tile(x, (2, 1)))).max()
        merge = abs(
            z - (31 * model.encode(x[:31]) + 97 * model.encode(x[31:])) / 128
        ).max()
        ctx = tuple(y[0] for y in model.prepare([genes[idx[0]]]))
        path = model.path(u, ctx)
        mat = model.chart.cross.matrix(
            model.from_coordinates(path)[:, : model.chart.main]
        )
        minimum = np.linalg.eigvalsh(mat).min()
        assert minimum >= -1e-6 and max(error, dup, merge) < 2e-4
        if config is not None and config[0] == 48:
            basis = b.basis
            from src.nn.pop_fm.beta.full_panel import pad

            target = basis.moments(basis.encode(pad(x)))[1]
            np.testing.assert_allclose(mat[0], target, atol=3e-5)
        info.update(
            seconds=time.perf_counter() - start,
            minimum=float(minimum),
            roundtrip=float(error),
            dup=float(dup),
            merge=float(merge),
        )
        print(panel, key, info, flush=True)
        done[key] = info
        file.write_text(json.dumps(done, indent=2))


if __name__ == "__main__":
    selection = json.loads((cv / "selected.json").read_text())
    configs = layout(selection)
    for panel in screens:
        fit(panel, selection, configs)
    if "fit" not in sys.argv[1:]:
        compare(out, configs, load, ["m2816"], jobs=sys.argv[1:])
