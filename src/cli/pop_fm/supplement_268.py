"""Post hoc test of decoding versus geometric retrieval for EXP_268."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.cli.pop_fm.exp_268 import (
    CFG,
    OUT,
    GeometricMoments,
    PopulationData,
    contrast,
    expression,
    known,
    pairs,
    read_manifest,
)
from src.preprocess.pop_fm.pop_fm_preprocess import checksum


def outcome(c, idx, degree, sign, geo, rng):
    x = expression(c)
    z = geo.flat(geo.encode(x))
    try:
        y, p, info = geo.recover(geo.unpack(z))
        if not np.isfinite(y).all():
            raise ValueError("nonfinite")
        signed = y[:, idx[:degree, :, 0]].astype(float) - y[:, idx[:degree, :, 1]]
        exact = np.sign(signed.sum(2)).prod(1) @ p
        sample = known(y[rng.choice(len(y), 128, p=p)], idx, degree)[0]
        return {
            "rank": int(info["rank"]),
            "population": float(exact * sign),
            "draw": float(sample * sign),
        }
    except (ValueError, np.linalg.LinAlgError) as err:
        return {"error": str(err)}


def main():
    droot = Path(CFG["dataset"])
    counts = Path(CFG["counts"])
    meta = read_manifest(droot / "data")
    manifest = json.loads((counts / "counts.json").read_text())
    assert (
        manifest["counts_id"] == CFG["counts_id"] and meta["data_id"] == CFG["data_id"]
    )
    geo = GeometricMoments()
    rng = np.random.default_rng(26891)
    rows = []
    for i, entry in enumerate(meta["datasets"]):
        line = entry["name"]
        panel = PopulationData.load(droot, entry)
        source = counts / (line + ".npy")
        assert checksum(source) == manifest["datasets"][i]["sha256"]
        raw = np.load(source, mmap_mode="r")
        for j, target in enumerate(sorted(panel.test)):
            chosen = pairs(geo.genes, CFG["width"], [CFG["seed"], i, j])
            for side, base in enumerate(raw[panel.draws[target][:, 0, :]]):
                for k in (2, 3):
                    for s in (1, -1):
                        cp = contrast(base[:32], chosen, k, s)
                        assert known(cp, chosen, k)[0] * s > 0
                        rows.append(
                            dict(
                                line=line,
                                target=target,
                                side=side,
                                k=k,
                                s=s,
                                **outcome(cp, chosen, k, s, geo, rng),
                            )
                        )
        print(line, len(rows), flush=True)
    for k in (2, 3):
        arr = [r for r in rows if r["k"] == k]
        print(k, "rank", Counter(r.get("rank") for r in arr))
        for m in ("population", "draw"):
            print(k, m, Counter(int(np.sign(r.get(m, -1))) for r in arr))
    (OUT / "support.json").write_text(
        json.dumps(rows, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
