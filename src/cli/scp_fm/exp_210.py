"""Joint assessment of sensitivity to quantization and fidelity of count populations."""

import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_207 import Initial, Policy, settings
from src.cli.pop_fm.exp_207 import out as tuned
from src.cli.scp_fm.exp_195 import load as old
from src.cli.scp_fm.exp_195 import out as original
from src.cli.scp_fm.exp_195 import panels, partition, root
from src.cli.scp_fm.panel_eval import (
    describe,
    digest,
    draw_seed,
    env,
    jobs,
    score,
    source_rows,
)
from src.cli.scp_fm.score_184 import Compare, prediction, readout

out = root.parent / "exp_210"
policies = {
    "top16": settings["base"],
    "early": settings["early"],
    "s1": settings["s1"],
    "s2": settings["s2"],
    "s1_early": Policy(sweeps=1, composition="initial"),
    "s2_early": Policy(sweeps=2, composition="initial"),
}


def variants(m, z, seed):
    t = time.perf_counter()
    u = Initial.draw(m, z, seed)
    init = time.perf_counter() - t
    cache = {}
    for k, r in policies.items():
        if r.sweeps not in cache:
            t = time.perf_counter()
            v = u.shape(m, r)
            cache[r.sweeps] = v, time.perf_counter() - t
        w, q = cache[r.sweeps]
        t = time.perf_counter()
        h = u.finish(m, w, r)
        yield k, h, q + init + (time.perf_counter() - t)


class Assess(Compare):
    config = ["top16"]
    origin = out
    probabilistic = True

    @staticmethod
    def load(k, d):
        return old(k, original / d.name)

    @staticmethod
    def variants(k, swap=False):
        for label in policies:
            yield label, {}

    @staticmethod
    def read(m, key, y, draw):
        f = m.targets(y)[0]
        for k, v, _ in variants(m, y, draw):
            yield k, f, v

    def generate(self, i, source, draw):
        m, c, d = self.fields["top16"]
        z = m.coordinates(m.encode(source))
        y = m.transport(z, (c[i], d[i]))
        for k, v, _ in variants(m, y, draw):
            yield k, v


def one(i):
    m = env["model"]
    x = env["control"][source_rows(i, 17, 0)]
    z = m.coordinates(m.encode(x))
    context = tuple(q[i] for q in env["context"])
    y = m.transport(z, context)
    draw = draw_seed(i, 17, 0)
    rng = np.random.default_rng([204, i])
    e = rng.normal(size=len(y))
    tiny = np.nextafter(y, np.where(e > 0, np.inf, -np.inf).astype("f"))
    solver = m.path(z, context, steps=64)[-1].astype("f")
    rows = []
    for (k, a, time0), (key, b, _), (name, c, _) in zip(
        variants(m, y, draw),
        variants(m, tiny, draw),
        variants(m, solver, draw),
        strict=True,
    ):
        assert k == key == name
        if k == "top16":
            assert digest(a) == env["hash"][i]
        f = describe(a, env["stats"])
        values = [time0]
        for x1 in [b, c]:
            g = describe(x1, env["stats"])
            change = score(g, f)
            values.extend([(a != x1).mean(), *change[:6]])
        rows.append(values)
    return i, np.array(rows)


def audit(panel, workers):
    bg, _, idx, _, genes = partition(panel, "validation")
    d = out / panel
    d.mkdir(parents=True, exist_ok=True)
    m = old("top16", original / panel)
    f = np.load(original / panel / "evaluation.npz")
    env.update(
        control=bg,
        model=m,
        context=m.prepare(genes[idx]),
        stats=dict(np.load(root / panel / "statistics.npz")),
        hash=f["hashes"][:, 0, 0, list(f["arms"]).index("top16")],
    )
    with get_context("fork").Pool(workers) as pool:
        r = dict(jobs(pool, one, list(range(len(idx)))))
    env.clear()
    v = np.stack([r[j] for j in range(len(idx))])
    a = np.load(root.parent / "exp_204" / panel / "stability.npz")
    for k, j in [("ulp", 1), ("steps_64", 8)]:
        expected = a["values"][:, list(a["arms"]).index(k)]
        np.testing.assert_allclose(
            v[:, 0, j : j + 7], expected[:, [7, 9, 10, 11, 12, 13, 14]], atol=1e-7
        )
    np.savez(d / "sensitivity.npz", names=genes[idx], arms=list(policies), values=v)
    print(panel, "stability", v.mean(0)[:, [0, 1, 2, 8, 9]])


if __name__ == "__main__":
    workers = int(os.getenv("WORKERS", 4))
    assert json.loads((tuned / "decision.json").read_text())["chosen"] == "s1"
    for action in sys.argv[1:] or ["audit", "readout", "predict"]:
        for s in ["H1", *panels]:
            if action == "predict":
                prediction(s, workers, Assess, original, ["top16"])
            elif action == "readout":
                readout(s, workers, Assess, original, [("top16", "top16")])
            elif action == "audit":
                audit(s, workers)
            else:
                raise ValueError(action)
