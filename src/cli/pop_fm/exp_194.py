"""Keep the empirical thresholds fixed for all compressed-state extensions."""

import os
from multiprocessing import get_context

import numpy as np
import torch

from src.cli.pop_fm.exp_169 import (
    METRICS,
    h1_job,
    jobs,
    load,
    main,
    memo,
    reference,
    seeds,
    setup,
    spec,
    state,
)
from src.cli.pop_fm.exp_169 import out as previous
from src.cli.scp_fm.exp_184 import load as augmented
from src.cli.scp_fm.exp_184 import out as large
from src.cli.scp_fm.exp_192 import load as projected
from src.cli.scp_fm.exp_192 import out as small

out = previous.parent / "exp_194"


def run(models, dest, workers):
    dest.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    setup("validation")
    names = sorted(state["targets"])
    ref = np.load(reference / "strict.npz")
    old = np.load(previous / "H1.npz")
    np.testing.assert_array_equal(names, ref["names"])
    np.testing.assert_array_equal(ref["metrics"], METRICS)
    np.testing.assert_array_equal(old["threshold"], ref["threshold"])
    state["stats"]["mmd_bandwidths"] = ref["widths"]
    spec.update(target=np.zeros(len(names), dtype=int))
    memo.update(net=models)
    tasks = [(i, t, s, r) for s in seeds for r in range(2) for i, t in enumerate(names)]
    with get_context("fork").Pool(workers) as pool:
        table = dict(jobs(pool, h1_job, tasks))
    memo.clear()
    arms = table[tasks[0]][0]
    assert all(elem[0] == arms for elem in table.values())
    v = np.stack([table[k][1] for k in tasks]).reshape(6, len(names), len(arms), -1)
    n = np.array([table[k][2] for k in tasks]).reshape(6, -1)
    np.testing.assert_array_equal(n, ref["n"])
    assert np.isfinite(v).all()
    for i, key in enumerate(arms):
        anchor = key.replace("comp_reference", "comp5158")
        if anchor in old["arms"]:
            j = list(old["arms"]).index(anchor)
            np.testing.assert_allclose(
                v[:, :, i], old["values"][:, :, j], rtol=1.0e-6, atol=2.0e-7
            )
        avg = v[:, :, i].mean((0, 1))
        print(key, int((avg <= ref["threshold"]).sum()), avg.round(6))
    np.savez(
        dest / "H1.npz",
        values=v,
        names=names,
        arms=arms,
        n=n,
        seeds=seeds,
        metrics=METRICS,
        threshold=ref["threshold"],
    )


if __name__ == "__main__":
    models = {"comp_reference": load("comp5158", main / "H1")}
    models.update(
        {
            k: augmented(k, large / "H1")
            for k in ["base", "s512", "m1024", "m2560", "m5120", "both5120"]
        }
    )
    models.update({k: projected(k, small / "H1") for k in ["r4", "r32", "r64"]})
    run(models, out, int(os.getenv("WORKERS", 5)))
