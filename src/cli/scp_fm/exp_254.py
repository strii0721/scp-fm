"""Fixed-budget calibration and interval ablation on ordered, real endpoints."""

import json
import math
import os
import resource
import sys
from multiprocessing import get_context

import numpy as np
import torch

from src.cli.scp_fm.exp_212 import contexts, error
from src.cli.scp_fm.exp_253 import folder, load, screens, train_seeds
from src.cli.scp_fm.exp_253 import out as parent
from src.nn.sc_fm.block_velocity import IntervalBlocks
from src.nn.sc_fm.fit_interval import MODES, fit
from src.nn.sc_fm.joint import tensor
from src.nn.sc_fm.structured import LocalCovariance, Structured

out = parent.parent / "exp_254"
architectures = {
    "estimated": IntervalBlocks,
    "centered": IntervalBlocks,
    "prior": Structured,
}
modes = list(MODES) + [
    f + "_" + m for f in ["centered", "prior"] for m in ("cfm", "sec", "sec_mmd")
]
key = "m2816"


def split(name):
    for f in ("centered", "prior"):
        if name.startswith(f + "_"):
            return f, name[len(f) + 1 :]
    if name not in MODES:
        raise ValueError("Unknown objective")
    return "estimated", name


def fetch(path, name):
    typ, _ = split(name)
    return architectures[typ].load(path / name / "field.pt")


def prepare(seed, panel, key):
    m = load(key, seed, panel)
    path = folder(seed, panel, key)
    with np.load(path / "train.npz") as f:
        names = f["names"]
        c, move, scale = contexts(m, names)
        units = math.sqrt(m.width)
        x = tensor(f["source"] * units)
        y = tensor(f["target"] * units)
    assert len(x) == 4096 and y.shape[:2] == (len(c), 64)
    half = x[:3584]
    means = y[:, :56].mean(1)
    rng = torch.Generator().manual_seed(25402)
    ii = torch.randint(512, (len(c), 8), generator=rng)
    v = y[:, :56]
    bw = (v[:, ::2] - v[:, 1::2]).square().mean(-1).sqrt().median()
    local = LocalCovariance(m)
    norm = (
        torch.cat([local(t / units) for t in half.split(64)])
        .square()
        .sum((-1, -2))
        .mean()
    )
    info = dict(
        width=m.width,
        sigma=(bw * tensor([0.5, 1.0, 2.0])).tolist(),
        local_norm=float(norm),
        n=int(len(names)),
        seed=seed,
        panel=panel,
        encoded=key,
    )
    data = dict(
        source=half,
        target=v,
        c=c,
        move=move,
        sigma=tensor(info["sigma"]),
        norm=norm,
        local=local,
    )
    held = dict(x=x[3584:][ii], y=y[:, 56:], c=c)
    return m, data, held, info, scale, means


def train(task, base=out, arms=modes, width=key):
    seed, panel = task
    torch.set_num_threads(1)
    dest = base / str(seed) / panel
    if all((dest / name / "fit.json").exists() for name in arms):
        return
    if not (folder(seed, panel, width) / "report.json").is_file():
        print(seed, panel, "pending inputs", flush=True)
        return
    m, data, held, info, scale, means = prepare(seed, panel, width)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "design.json").write_text(json.dumps(info, indent=2))
    for name in arms:
        d = dest / name
        d.mkdir(exist_ok=True)
        record = d / "fit.json"
        if record.exists():
            continue
        typ, mode = split(name)
        torch.manual_seed(seed + 25400)
        net = architectures[typ].of(m)
        dataset = dict(data)
        if typ == "centered":
            dataset["move"] = means
        report = fit(net, dataset, mode, seed + 25401)
        net.save(d / "field.pt", scale)
        alt, a = fetch(dest, name)
        np.testing.assert_allclose(a, scale, rtol=1e-6)
        with torch.no_grad():
            for method in ("mid", "one"):

                def check(v):
                    return v.integrate(
                        held["x"][:4, 0], held["c"][:4], mode=method, steps=4
                    )

                torch.testing.assert_close(check(net), check(alt), atol=2e-5, rtol=1e-6)
            loss = error(net, **held, move=dataset["move"]).numpy()
        np.save(d / "hold.npy", loss)
        report.update(
            hold=float(loss.mean()),
            initial=seed + 25400,
            typ=typ,
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        record.write_text(json.dumps(report, indent=2))
        print(
            seed,
            panel,
            name,
            round(float(loss.mean()), 5),
            round(report["seconds"], 2),
            flush=True,
        )
    print("fitted", seed, panel, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    tasks = [(s, p) for s in train_seeds for p in (sys.argv[1:] or screens)]
    with get_context("fork").Pool(
        int(os.getenv("WORKERS", 5)), maxtasksperchild=1
    ) as pool:
        pool.map(train, tasks, chunksize=1)
    n = sum(
        (out / str(s) / p / k / "fit.json").exists() for s, p in tasks for k in modes
    )
    print("completed", n, "of", len(modes) * len(tasks))
