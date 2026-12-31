"""Lossless transport of only the train cells, original IDs and gene order. No fitting."""

from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import zlib
from concurrent.futures import ThreadPoolExecutor
import h5py
import numpy as np


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def metadata(source, out):
    split = source / "jiang24_split.csv"
    source_h5 = source / "jiang24_processed.h5ad"
    with h5py.File(source_h5, "r") as f:
        ptr = f["layers/counts/indptr"][:]
        shape = list(map(int, f["layers/counts"].attrs["shape"]))
        assert shape == [1628476, 15473]
        assert f["layers/counts"].attrs["encoding-type"] == "csr_matrix"
        obs = f["obs"]
        meta = {
            "ids": np.array(obs[obs.attrs["_index"]][:], dtype="S"),
            "genes": np.array(f["var"][f["var"].attrs["_index"]][:], dtype="S"),
        }
        for name in ["condition", "cell_type", "treatment", "Batch_info"]:
            meta[name] = obs[name]["codes"][:]
            meta[name + "_names"] = np.array(obs[name]["categories"][:], dtype="S")
        assert len(meta["genes"]) == shape[1]
        orig = f["obs/orig.ident"]
        if isinstance(orig, h5py.Group):
            meta["origin"] = orig["codes"][:]
            meta["origin_names"] = np.array(orig["categories"][:], dtype="S")
        labels = {}
        with split.open("rb") as inp:
            for line in inp:
                name, label = line.strip().split(b",")
                labels[name] = label
        assert len(labels) == shape[0]
        train = np.array([labels.pop(i) == b"train" for i in meta["ids"]])
        assert not labels and train.sum() == 1216453
        ids = np.flatnonzero(train)
        meta["row"] = ids
        meta["indptr"] = np.r_[0, np.diff(ptr)[ids].cumsum(dtype=np.int64)]
        np.savez_compressed(out / "index.npz", **meta)
        (out / "jiang24_split.csv").write_bytes(split.read_bytes())
    return (
        ids,
        ptr,
        dict(
            shape=shape,
            source=source_h5.name,
            source_bytes=source_h5.stat().st_size,
            nnz=int(ptr[-1]),
            train_nnz=int(meta["indptr"][-1]),
            train=len(ids),
            split_hash=sha(split),
            index_hash=sha(out / "index.npz"),
        ),
    )


def pack(source, out):
    out.mkdir(exist_ok=True, parents=True)
    ids, ptr, manifest = metadata(source, out)
    print("metadata", manifest, flush=True)

    def write(i, start, stop, d, ind):
        assert np.isfinite(d).all() and d.min() > 0 and d.max() <= 65535
        assert ind.min() >= 0 and ind.max() < manifest["shape"][1]
        counts = d.astype("<u2")
        assert np.array_equal(d, counts)
        gene = ind.astype("<u2")
        # Delta encoding is modulo 2^16; sorted column indices are not required.
        diff = np.diff(gene, prepend=np.array([0], "<u2"))
        raw = np.stack(
            [
                diff.view("u1")[::2],
                diff.view("u1")[1::2],
                counts.view("u1")[::2],
                counts.view("u1")[1::2],
            ]
        ).tobytes()
        digest = hashlib.sha256(gene.tobytes() + counts.tobytes()).hexdigest()
        name = f"csr-{i:04}.z"
        path = out / name
        if not path.exists():
            tmp = path.with_suffix(".part")
            tmp.write_bytes(zlib.compress(raw, 1))
            os.replace(tmp, path)
        return dict(
            file=name, start=start, end=stop, digest=digest, size=path.stat().st_size
        )

    jobs = []
    with (
        h5py.File(source / "jiang24_processed.h5ad", "r") as f,
        ThreadPoolExecutor(4) as pool,
    ):
        g = f["layers/counts"]
        for i, start in enumerate(range(0, len(ids), 6144)):
            stop = min(len(ids), start + 6144)
            rows = ids[start:stop]
            lo, hi = int(rows[0]), int(rows[-1] + 1)
            # Avoid large intervening ranges if an entire block was held out.
            keep = np.zeros(hi - lo, dtype=bool)
            keep[rows - lo] = True
            take = np.repeat(keep, np.diff(ptr[lo : hi + 1]))
            seq = slice(int(ptr[lo]), int(ptr[hi]))
            jobs.append(
                pool.submit(
                    write, i, start, stop, g["data"][seq][take], g["indices"][seq][take]
                )
            )
            if len(jobs) > 5:
                jobs[-6].result()
            if i % 10 == 0:
                print(i, stop, flush=True)
    manifest["chunks"] = [j.result() for j in jobs]
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("done", sum(j["size"] for j in manifest["chunks"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    pack(args.source, args.destination)
