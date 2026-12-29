"""Evaluate a fixed diagonal field transformation on unused validation conditions."""

import json
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from src.data.pop_fm.pop_partitions import PopulationData
from src.nn.pop_fm.gamma.geometry import GeometricMoments
from src.nn.pop_fm.gamma.geometry.scaling import FieldScaler
from src.preprocess.pop_fm.cache import read_manifest
from src.preprocess.pop_fm.pop_fm_preprocess import checksum

cfg = yaml.safe_load(Path("configs/experiments/exp_089.yaml").read_text())
root = Path(cfg["dataset"])
out = Path("../scp-fm/outputs/exp_089")
m = GeometricMoments()
lines = []


def one(job):
    li, t, idx, scaler, seed = job
    x = lines[li][idx]
    z = m.flat(m.encode(x))
    u = scaler.transform(z)
    noise = np.random.default_rng([8902, seed]).normal(size=len(u))
    record = {"line": li, "target": t}
    for name, a in [("direct", z), ("scaled", u)]:
        rms = np.sqrt(np.mean(a.astype(float) ** 2))
        for eps in cfg["noise"]:
            q = a.copy() if eps == 0 else a + noise * rms * eps
            key = f"{name}_{eps}"
            if name == "scaled":
                q = scaler.transform(q, inverse=True)
            try:
                y, p, _ = m.recover(m.unpack(q))
                if len(y) != len(x) or not np.isfinite(y).all():
                    record[key] = None
                    continue
                cost = cdist(y, x, "sqeuclidean")
                rel = np.sqrt(
                    cost[linear_sum_assignment(cost)].sum()
                    / np.sum(x.astype(float) ** 2)
                )
                record[key] = [float(rel), float(abs(p - 1 / 128).sum() / 2)]
            except (ValueError, np.linalg.LinAlgError):
                record[key] = None
    return record


def main():
    out.mkdir(parents=True, exist_ok=True)
    data = read_manifest(root / "data")
    assert data["data_id"] == cfg["data_id"]
    train = []
    validation = []
    rng = np.random.default_rng(8901)
    for i, e in enumerate(data["datasets"]):
        x = Path(cfg["expression"]) / (e["name"] + ".npy")
        assert checksum(x) == e["sha256"]
        part = PopulationData.load(root, e)
        lines.append(np.load(x, mmap_mode="r"))
        fit = sorted(set(part.fit) - {"non-targeting"})
        for t in rng.choice(fit, 32, replace=False):
            train.append((i, t, rng.choice(part.fit[t], 128, replace=False)))
        for t in sorted(set(part.validation) - {"non-targeting"})[24:]:
            validation.append(
                (i, t, rng.choice(part.validation[t], 128, replace=False))
            )
        print("Verified", e["name"])
    assert len(train) == 96 and len(validation) == 115
    s = FieldScaler.fit(m, (lines[i][idx] for i, t, idx in train))
    (out / "scales.json").write_text(json.dumps(asdict(s), indent=2))
    jobs = [(*row, s, i) for i, row in enumerate(validation)]
    with get_context("fork").Pool(cfg["workers"]) as pool:
        records = pool.map(one, jobs)
    (out / "records.json").write_text(json.dumps(records, indent=2))
    for k in list(records[0])[2:]:
        valid = [v[k] for v in records if v[k] is not None]
        print(k, len(valid), np.median(valid, axis=0) if valid else None)


if __name__ == "__main__":
    main()
