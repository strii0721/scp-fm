"""Compare additive population codes and actual FM coordinates on frozen EXP_082 draws."""

import json
import os
import sys
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial.distance import cdist

from src.cli.pop_fm.exp_156 import models
from src.cli.pop_fm.exp_156 import out as fitted
from src.data.pop_fm.encoder_inputs import load_lines, test_plan
from src.data.pop_fm.encoder_simulation import coefficients, simulate
from src.evaluation.pop_fm.encoder.distances import identity
from src.evaluation.pop_fm.encoder.metrics import KEYS, bootstrap, line_scores
from src.nn.pop_fm.beta.template import expression
from src.nn.scp_fm.omega import OmegaFlow
from src.nn.scp_fm.psi import AllocatedFlow
from src.preprocess.pop_fm.pop_fm_preprocess import checksum

source = fitted.parent / "exp_082"
out = source.parent / "exp_157"
cfg = yaml.safe_load((source / "config.yaml").read_text())
spec = cfg["study"]
jobs = {}
coefs = {
    k: coefficients(spec[k], "cpu", torch.float64) for k in ["retrieval", "ordering"]
}
arms = [name + suffix for name in models for suffix in ["_raw", "_fm"]] + ["mean"]


def assets(line):
    path = fitted / line.name
    assert (path / "audit.json").exists()
    c = np.load(
        Path(cfg["preprocess"]["output_root"]) / "counts" / (line.name + ".npy"),
        mmap_mode="r",
    )
    bank = {
        k: (AllocatedFlow if k == "psi" else OmegaFlow).load(path / k) for k in models
    }
    return bank, c


def measured(bank, c, ids):
    ids = ids.reshape(-1, ids.shape[-1])
    keys = []
    for m in bank.values():
        z = np.stack([m.encode(c[ix]) for ix in ids])
        keys.extend([z, m.coordinates(z)])
    keys.append(np.stack([expression(c[ix]).mean(0, dtype=float) for ix in ids]))
    return keys


def continuous(bank, x, ld=None, extra=None, simulation=True):
    """Lift log-expression groups with known total depth, or freeze nuisance columns."""
    m = next(iter(bank.values()))
    b = m.field.codec.model.codec.basis
    l = len(x)
    if ld is None:
        ld = np.full(x.shape[:2], b.log_depth)
    if extra is None:
        extra = np.full(x.shape[:2], b.center[-1])
    a = np.concatenate([x, extra[..., None]], -1)
    pc = (a - b.center) @ b.axes
    mean = a.mean(1, dtype=float)
    v = np.concatenate([pc, (ld - b.log_depth)[..., None]], axis=-1)
    s = v.swapaxes(-1, -2) @ v / v.shape[1]
    i, j = np.triu_indices(s.shape[-1])
    tail = np.column_stack([ld.mean(-1), (ld * ld).mean(-1), s[:, i[:-1], j[:-1]]])
    if simulation:
        # All levels have the same analytic mean. Shape levels also have
        # identical second moments. Keep exact ties through float conversions.
        u = mean.reshape(3, 2, -1, mean.shape[-1])
        u[:] = u[:, :, :1].copy()
        u = tail.reshape(3, 2, -1, tail.shape[-1])
        u[2] = u[2, :, :1].copy()
    stats = m.stats
    points = (
        np.concatenate([ld[..., None], pc[:, :, :7]], -1) - stats.offset
    ) / stats.scale
    high = np.stack([stats.vector(h, "mixed") for h in points])
    keys = []
    composition = None
    for name, m in bank.items():
        b = m.field.codec.model.codec
        y = b.combine(mean, tail)
        main = m.chart.cross.take(y)
        if hasattr(m.chart, "profile"):
            profile = m.chart.profile
            if composition is None:
                composition = np.stack([profile.encode(a) for a in x])
            h = np.column_stack([m.chart.core.projection.take(high), composition])
        else:
            h = high if name == "psi" else m.chart.projection.take(high)
        z = np.concatenate([main, h], -1).astype("f")
        assert z.shape == (l, m.width)
        keys.extend([z, m.coordinates(z)])
    keys.append(mean[:, :-1])
    return keys


def check(bank, c, idx):
    a = c[idx].astype(np.int64)
    ld = np.log(a.sum(-1))
    m = np.log1p(a * (10000 / a.sum(-1)[..., None])).astype("f")
    y = continuous(bank, m[:, :, :-1], ld, m[:, :, -1], False)
    r = measured(bank, c, idx)
    for x, z in zip(y, r, strict=True):
        np.testing.assert_allclose(x, z, rtol=1e-4, atol=1e-4)


def run(pair, out=out):
    li, r = pair
    line, sim, masks, ref, bank, c = jobs[li]
    ids = line.real("test", cfg)[1][r].transpose(1, 0, 2)
    n = ids.shape[1]
    distances = {
        "real": np.stack([cdist(t[:n], t[n:]) for t in measured(bank, c, ids)])
    }
    for k, coeff in coefs.items():
        values = []
        for j in range(r * n, (r + 1) * n):
            x = torch.from_numpy(line.x[sim[j]]).double()[None]
            groups = simulate(x, torch.from_numpy(masks[j : j + 1]), coeff)[0].numpy()
            l = groups.shape[2]
            keys = continuous(bank, groups.reshape(-1, *groups.shape[-2:]))
            values.append(
                [[cdist(a, b) for a, b in z.reshape(3, 2, l, -1)] for z in keys]
            )
        distances[k] = np.stack(values, axis=1)
    np.savez(out / f"geo_{li}_{r}.npz", **distances)
    return pair


def summarize(out=out, arms=arms):
    scores, targets, lines = [], [], []
    for li, (_, _, _, ref, _, _) in jobs.items():
        records = [
            dict(np.load(out / f"geo_{li}_{r}.npz")) for r in range(spec["rounds"])
        ]
        methods = []
        for j in range(len(arms)):
            model = {k: np.stack([a[k][j] for a in records]) for k in records[0]}
            s, _ = line_scores(ref, model)
            methods.append(np.nanmean(s, 0))
        scores.extend(np.stack(methods, 1))
        targets.extend(ref["names"])
        lines.extend([li] * len(ref["names"]))
    scores, lines, targets = map(np.array, [scores, lines, targets])
    np.savez(
        out / "results.npz",
        scores=scores,
        arms=arms,
        names=targets,
        lines=lines,
        keys=KEYS,
    )
    result = {"keys": KEYS, "models": {}}
    for i, arm in enumerate(arms):
        bs = spec["bootstrap"]
        v = scores[:, i : i + 1]
        e, _, lo, th, rank = bootstrap(v, lines, targets, bs)
        joint = dict(bs, family_alpha=bs["family_alpha"] / (len(arms) - 1))
        _, _, l2, _, r2 = bootstrap(v, lines, targets, joint)
        item = dict(
            estimate=e[0].tolist(),
            lower=lo[0].tolist(),
            threshold=th[0].tolist(),
            rank=rank,
        )
        if arm != "mean":
            item.update(joint=l2[0].tolist(), joint_rank=r2)
        result["models"][arm] = item
        print(arm, e[0].round(4), lo[0].round(4), l2[0].round(4), flush=True)
    (out / "geometry.json").write_text(json.dumps(result, indent=2))


def main(out=out, arms=arms, assets=assets, worker=run):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    base = source / "reference"
    done = json.loads((base / "done.json").read_text())
    assert (
        done["reference_id"]
        == "5f55c8e3d4ce995d3bc934fc544145b741fdbb34188be8c1230c12c2805e8ab0"
    )
    for li, line in enumerate(load_lines(cfg)):
        names, sim, masks = test_plan(line, li, cfg)
        valid, vid = line.real("validation", cfg)
        f = base / (line.name + ".npz")
        assert checksum(f) == done["files"][f.name]
        ref = dict(np.load(f))
        assert ref["draws"].item() == identity(
            names, line.real("test", cfg)[1], masks, valid, vid
        )
        bank, c = assets(line)
        check(bank, c, sim[:3])
        jobs[li] = (line, sim, masks, ref, bank, c)
        print("verified", li, flush=True)
    with get_context("fork").Pool(int(os.environ.get("WORKERS", 5))) as p:
        todo = [
            (i, r)
            for r in range(spec["rounds"])
            for i in jobs
            if "--resume" not in sys.argv or not (out / f"geo_{i}_{r}.npz").exists()
        ]
        for pair in p.imap_unordered(partial(worker, out=out), todo):
            print("scored", pair, flush=True)
    summarize(out, arms)


if __name__ == "__main__":
    main()
