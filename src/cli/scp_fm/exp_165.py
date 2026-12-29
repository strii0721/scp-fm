"""Count predictions and source-matched diagnostics for affine versus nonlinear coordinates."""

import os
import sys
from multiprocessing import get_context

import numpy as np

from src.cli.pop_fm.exp_164 import arms as codes
from src.cli.pop_fm.exp_164 import (
    load,
    models,
    modes,
    previous,
    root,
    seeds,
)
from src.cli.pop_fm.exp_164 import out as affine
from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.exp_162 import out as reference
from src.cli.scp_fm.panel_eval import Experiment, jobs, run
from src.cli.scp_fm.screens import partition
from src.nn.pop_fm.beta.compact.switches import adjust
from src.nn.scp_fm.additive import AdditiveFlow

out = root.parent / "exp_165"
arms = [name + "_" + k for name in codes for k in ["off", "light"]]
memo = {}


class Compare(Experiment):
    def __init__(self, path, idx, genes, arms):
        super().__init__(path, idx, genes, arms)
        self.models = {
            k: load(k.split("_")[0], previous / path.name)
            if k.endswith("_root")
            else AdditiveFlow.load(affine / path.name / k)
            for k in codes
        }
        self.context = {k: m.prepare(self.names) for k, m in self.models.items()}

    def generate(self, i, source, draw):
        for key, m in self.models.items():
            c, d = self.context[key]
            y = m.transport(m.coordinates(m.encode(source)), (c[i], d[i]))
            x = m.decode(y, draw, strength=0.0)
            yield key + "_off", x
            yield (
                key + "_light",
                adjust(
                    x,
                    m.field.codec.model.codec.basis.axes,
                    m.chart.profile,
                    m.profile_at(y),
                    draw,
                    0.1,
                )[0],
            )


def latent(task):
    i, seed, r = task
    exp = memo["exp"]
    bg = memo["bg"]
    rng = np.random.default_rng([10013, i, seed, r])
    x = bg[rng.choice(len(bg), 128, replace=True)]
    rng.choice(memo["train"], 128, replace=False)
    t = memo["cells"][
        memo["edges"][i] + rng.choice(memo["sizes"][i], 128, replace=True)
    ]
    values = []
    for name in models:
        ref = exp.models[name + "_root"]
        a, b = ref.encode(x), ref.coordinates(ref.encode(t))
        for mode in modes:
            k = name + "_" + mode
            m = exp.models[k]
            c, d = exp.context[k]
            u = m.transport(m.coordinates(a), (c[i], d[i]))
            raw = m.from_coordinates(u)
            if mode != "root":
                raw = m.chart.project(raw)
            z = ref.coordinates(raw)
            j = ref.chart.j + 1
            v = (z.astype(float) - b) ** 2
            values.append([v[:j].sum(), v[j:].sum(), v[-128:].sum(), v.sum()])
    return task, np.stack(values)


def run_latent(panel, path, workers):
    bg, x, idx, sizes, genes = partition(panel, "validation", True)
    exp = Compare(root / panel, idx, genes, arms)
    memo.update(
        bg=bg,
        cells=x,
        exp=exp,
        train=len(partition(panel, "train")[0]),
        edges=np.r_[0, np.cumsum(sizes)],
        sizes=sizes,
    )
    tasks = [(i, seed, r) for seed in seeds for r in range(2) for i in range(len(idx))]
    with get_context("fork").Pool(workers) as pool:
        data = {t: v for t, v in jobs(pool, latent, tasks)}
    v = np.stack([data[t] for t in tasks]).reshape(6, len(idx), len(codes), -1)
    np.savez(path / "latent.npz", arms=codes, names=genes[idx], values=v)
    print(panel, "latent", v.mean((0, 1)).round(6))
    memo.clear()


def verify(panel):
    a = np.load(out / panel / "evaluation.npz")
    b = np.load(reference / panel / "evaluation.npz")
    for key in models:
        for suffix in ("off", "light"):
            i = arms.index(key + "_root_" + suffix)
            j = list(b["arms"]).index(key + "_" + suffix)
            np.testing.assert_array_equal(a["hashes"][..., i], b["hashes"][..., j])
            np.testing.assert_allclose(
                a["scores"][:, i], b["scores"][:, j], atol=1.0e-7
            )
    print("verified", panel, flush=True)


if __name__ == "__main__":
    workers = int(os.getenv("WORKERS", 6))
    for panel in sys.argv[1:] or ["H1", *panels]:
        if panel == "verify":
            continue
        path = out / panel
        if "verify" not in sys.argv:
            path.mkdir(parents=True, exist_ok=True)
            run_latent(panel, path, workers)
            run(panel, root / panel, path, "validation", workers, arms, Compare)
        if (reference / panel / "evaluation.npz").exists():
            verify(panel)
        else:
            print("verification pending", panel)
