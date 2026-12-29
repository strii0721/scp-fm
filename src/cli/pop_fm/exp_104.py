"""Supplementary geometry checks with the registered EXP_082 populations and W2."""

import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial.distance import cdist

from src.data.pop_fm.encoder_inputs import load_lines, test_plan
from src.data.pop_fm.encoder_simulation import coefficients, simulate
from src.evaluation.pop_fm.encoder.distances import identity
from src.evaluation.pop_fm.encoder.metrics import KEYS, bootstrap, line_scores
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.cross_moments import Basis
from src.nn.pop_fm.beta.imputation import Readout
from src.nn.pop_fm.beta.signature import Signature
from src.preprocess.pop_fm.pop_fm_preprocess import checksum

source = Path("../scp-fm/outputs/exp_082")
out = source.parent / "exp_104"
models = {}


signature = Signature(6836)


def combine(x, z, readout):
    return np.r_[3 * z[:6836], readout.geometry(z)[6836:], signature.encode(x)]


def coords(x, li, ids=None):
    b, m, c = models[li]
    if ids is not None:
        return combine(expression(c[ids]), m.take(b.encode(c[ids])), m)
    # Simulations lie in log-expression space and have no library-size column.
    # Use the fixed mean-depth lift. Avoid any single-cell rounding.
    v = (x.astype(float) - b.center) @ b.axes
    a = np.column_stack((v, np.zeros(len(x))))
    cross = a.T @ a / len(a)
    z = np.r_[x.mean(0), b.log_depth, b.log_depth**2, cross[np.triu_indices(49)][:-1]]
    return combine(x, z, m)


cfg = yaml.safe_load((source / "config.yaml").read_text())
spec = cfg["study"]
jobs = {}
coefs = {
    k: coefficients(spec[k], "cpu", torch.float64) for k in ["retrieval", "ordering"]
}


def run(pair):
    li, r = pair
    line, sim, masks, ref = jobs[li]
    ids = line.real("test", cfg)[1][r]
    left, right = [
        np.stack([coords(line.x[idx], li, idx) for idx in side])
        for side in ids.transpose(1, 0, 2)
    ]
    distances = {"real": cdist(left, right)}

    n = len(ref["names"])
    for k, coeff in coefs.items():
        values = []
        for j in range(r * n, (r + 1) * n):
            x = torch.from_numpy(line.x[sim[j]]).double()[None]
            groups = simulate(x, torch.from_numpy(masks[j : j + 1]), coeff)[0].numpy()
            block = []
            for left, right in groups:
                a, b = [
                    np.stack([coords(s, li) for s in side]) for side in [left, right]
                ]
                dist = cdist(a, b)
                block.append(dist)
            values.append(block)
        distances[k] = np.stack(values)
    np.savez(out / f"geo_{li}_{r}.npz", **distances)
    return pair


def main():
    out.mkdir(parents=True, exist_ok=True)
    base = source / "reference"
    done = json.loads((base / "done.json").read_text())
    assert (
        done["reference_id"]
        == "5f55c8e3d4ce995d3bc934fc544145b741fdbb34188be8c1230c12c2805e8ab0"
    )
    for li, line in enumerate(load_lines(cfg)):
        a = np.load(source.parent / f"exp_094/basis_{li}.npz")
        b = Basis(a["center"], a["axes"], float(a["log_depth"]))
        z = np.load(source.parent / f"exp_095/fit_{li}.npz")["z"]
        m = Readout.fit(z.reshape(-1, z.shape[-1]), 6836, 1)
        m.save(out / f"readout_{li}.npz")
        c = np.load(
            Path(cfg["preprocess"]["output_root"]) / "counts" / (line.name + ".npy"),
            mmap_mode="r",
        )
        models[li] = (b, m, c)
        names, sim, masks = test_plan(line, li, cfg)
        valid, vid = line.real("validation", cfg)
        f = base / (line.name + ".npz")
        assert checksum(f) == done["files"][f.name]
        ref = dict(np.load(f))
        assert ref["draws"].item() == identity(
            names, line.real("test", cfg)[1], masks, valid, vid
        )
        jobs[li] = (line, sim, masks, ref)
    rounds = spec["rounds"]
    with get_context("fork").Pool(10) as p:
        for pair in p.imap_unordered(
            run, [(i, r) for i in jobs for r in range(rounds)]
        ):
            print("Scored", pair)
    if "--prepare" in sys.argv:
        return
    scores = []
    targets = []
    lines = []
    for li, (_, _, _, ref) in jobs.items():
        records = [dict(np.load(out / f"geo_{li}_{r}.npz")) for r in range(rounds)]
        model_dist = {k: np.stack([q[k] for q in records]) for k in records[0]}
        s, _ = line_scores(ref, model_dist)
        scores.extend(np.nanmean(s, axis=0))
        targets.extend(ref["names"])
        lines.extend([li] * len(ref["names"]))
    estimate, _point, lower, threshold, rank = bootstrap(
        np.asarray(scores)[:, None, :],
        np.array(lines),
        np.array(targets),
        spec["bootstrap"],
    )
    np.savez(out / "results.npz", scores=scores, names=targets, lines=lines)
    result = {
        "keys": KEYS,
        "estimate": estimate[0].tolist(),
        "lower": lower[0].tolist(),
        "threshold": threshold[0].tolist(),
        "rank": rank,
    }
    print(result)
    (out / "geometry.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
