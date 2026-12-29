"""End-to-end test of the gamma geometry interface with fixed training scales."""

import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from src.cli.pop_fm.exp_089 import FieldScaler, cfg, m, out, root
from src.data.pop_fm.pop_partitions import PopulationData
from src.evaluation.pop_fm.refine_scores import METRICS, aggregate, score_batch
from src.preprocess.pop_fm.cache import read_manifest
from src.preprocess.pop_fm.pop_fm_preprocess import checksum

lines = []
s = FieldScaler(**json.loads((out / "scales.json").read_text()))
assert tuple(s.offsets) == FieldScaler.boundaries(m)


def run(job):
    li, r = job
    x, part = lines[li]
    a = []
    b = []
    scores = []
    for ci, t in enumerate(sorted(part.test)):
        i, j = part.draws[t][:, r]
        assert not np.intersect1d(i, j).size
        z = m.flat(m.encode(x[i]))
        u = s.transform(z)
        a.append(u)
        b.append(s.transform(m.flat(m.encode(x[j]))))
        y, p, info = m.recover(m.unpack(s.transform(u, inverse=True)))
        assert info["rank"] == 128
        generated = np.stack(
            [
                y[np.random.default_rng([8502, seed, li, ci, r]).choice(128, 128, p=p)]
                for seed in (17, 43, 89)
            ]
        )
        ref = np.stack([x[i]] * 3)
        valid = np.ptp(ref[:, :, part.statistics["selected"]], axis=1) > 0
        scores.append(
            score_batch({"theta": generated}, ref, part.statistics, valid)["theta"]
        )
    a, b = np.stack(a), np.stack(b)
    d = cdist(s.transform(a, inverse=True), s.transform(b, inverse=True))
    ordinary = cdist(a, b)
    np.savez(
        out / f"rt_{li}_{r}.npz",
        scores=scores,
        dist=d,
        ordinary=ordinary,
        conditions=sorted(part.test),
    )
    return li, r


def main():
    meta = read_manifest(root / "data")
    assert meta["data_id"] == cfg["data_id"]
    for e in meta["datasets"]:
        f = Path(cfg["expression"]) / (e["name"] + ".npy")
        assert checksum(f) == e["sha256"]
        lines.append((np.load(f, mmap_mode="r"), PopulationData.load(root, e)))
    with get_context("fork").Pool(10) as pool:
        for job in pool.imap_unordered(
            run, [(i, r) for r in range(20) for i in range(3)]
        ):
            print("Decoded", job)

    def rate(d):
        idx = np.arange(d.shape[-1])
        return 0.5 * ((d.argmin(-1) == idx).mean() + (d.argmin(-2) == idx).mean())

    scores = []
    rates = []
    deltas = []
    for i in range(3):
        records = [dict(np.load(out / f"rt_{i}_{r}.npz")) for r in range(20)]
        scores.append(np.stack([a["scores"] for a in records], 2))
        rates.append(
            [rate(np.stack([a[k] for a in records])) for k in ["dist", "ordinary"]]
        )
        for r, a in enumerate(records):
            eta = np.load(out.parent / "exp_086" / f"geo_{i}_{r}.npz")["real"]
            theta = np.load(out.parent / "exp_087" / f"geo_{i}_{r}.npz")["real"]
            expected = np.hypot(m.auxiliary * eta, theta)
            deltas.append(np.max(np.abs(a["dist"] - expected) / expected))
    tau = np.loadtxt(root / "shared/references/tau.csv", delimiter=",", skiprows=1)
    values = aggregate(scores)
    summary = {
        "metrics": list(METRICS),
        "values": values.tolist(),
        "passed": (values <= tau).tolist(),
        "recall": np.mean(rates, axis=0).tolist(),
        "max_relative_difference": float(max(deltas)),
    }
    print(summary)
    (out / "roundtrip.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
