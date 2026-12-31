"""Verify the transported train subset, preregistered pools and independent sampling."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import zlib

import numpy as np
from scipy.sparse import csr_matrix
from .pack import sha

P = 15473
N = 128
ROUNDS = 20
SEEDS = (17, 43, 89)
SPLITS = ("fit", "cal", "test")
REPS = ("Rep1", "Rep2")
CTRL = "control"
ROOT = Path(os.environ.get("ROOT", "."))
BASE = Path(os.environ.get("BASE", "."))
SHARED = BASE / "outputs" / "independent71"
TRANSPORT = BASE / "data" / "validation71" / "transport"


def keyed(*keys):
    h = hashlib.sha256("|".join(map(str, (12121, *keys))).encode()).digest()
    return int.from_bytes(h[:8], "little") % (2**63 - 1)


def rng(*keys):
    return np.random.default_rng(keyed(*keys))


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(
        json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    )
    os.replace(tmp, path)


def split_targets(names):
    ordered = sorted(
        names,
        key=lambda c: hashlib.sha256(("pop-fm-independent-v1|" + c).encode()).digest(),
    )
    assert len(ordered) == 218 and CTRL not in ordered
    return dict(zip(SPLITS, (ordered[:131], ordered[131:164], ordered[164:])))


def get_chunk(source, chunk, ptr):
    buf = np.frombuffer(
        zlib.decompress((source / chunk["file"]).read_bytes()), "u1"
    ).reshape(4, -1)
    g = np.cumsum(buf[0].astype("<u2") + (buf[1].astype("<u2") << 8), dtype="<u2")
    v = buf[2].astype("<u2") + (buf[3].astype("<u2") << 8)
    assert hashlib.sha256(g.tobytes() + v.tobytes()).hexdigest() == chunk["digest"]
    lo, hi = chunk["start"], chunk["end"]
    p = ptr[lo : hi + 1] - ptr[lo]
    assert p[-1] == len(v) and g.max() < P and v.min() > 0 and v.max() <= 32767
    x = csr_matrix((v.astype(np.int32), g.astype(np.int32), p), shape=(hi - lo, P))
    x.sum_duplicates()
    assert x.nnz == len(v)
    d = np.array(x.sum(axis=1)).ravel().astype("int64")
    assert d.min() > 0
    return x, d


def unpack(source, root):
    spec = json.loads((source / "manifest.json").read_text())
    assert (
        spec["shape"] == [1628476, P]
        and sha(source / "index.npz") == spec["index_hash"]
    )
    assert sha(source / "jiang24_split.csv") == spec["split_hash"]
    root.mkdir(parents=True, exist_ok=True)
    with np.load(source / "index.npz") as meta:
        ptr = meta["indptr"]
    assert ptr[-1] == spec["train_nnz"]
    path = root / "counts.npy"
    x = np.lib.format.open_memmap(
        root / "counts.tmp", mode="w+", shape=(spec["train"], P), dtype=np.int16
    )
    depth = np.zeros(len(x), dtype="int64")
    last = 0
    for i, chunk in enumerate(spec["chunks"]):
        a, b = chunk["start"], chunk["end"]
        assert a == last
        part, depth[a:b] = get_chunk(source, chunk, ptr)
        x[a:b] = part.astype(np.int16).toarray()
        last = b
        if i % 20 == 0:
            print("verified CSR chunks", i + 1, "through train row", b, flush=True)
    assert last == spec["train"]
    x.flush()
    del x
    (root / "counts.tmp").replace(path)
    np.save(root / "depth.npy", depth)
    write_json(
        root / "verified.json",
        dict(
            manifest=sha(source / "manifest.json"),
            verified=len(spec["chunks"]),
            train=last,
            positive=int(depth.min()),
            maximum=int(depth.max()),
            depth_sha=sha(root / "depth.npy"),
        ),
    )


def create_pools(source, root, out):
    out.mkdir(parents=True, exist_ok=True)
    proof = json.loads((root / "verified.json").read_text())
    assert proof["manifest"] == sha(source / "manifest.json")
    m = dict(np.load(source / "index.npz"))
    ids, genes, rows = m["ids"], m["genes"], m["row"]
    assert len(set(genes)) == len(genes) == P
    by_id = {}
    with (source / "jiang24_split.csv").open("rb") as stream:
        for line in stream:
            key, label = line.strip().split(b",")
            by_id[key] = label
    assert len(by_id) == len(ids) == 1628476
    assert (
        np.array_equal(rows, np.flatnonzero([by_id.pop(i) == b"train" for i in ids]))
        and not by_id
    )
    del by_id
    repinfo = {}
    depth = np.load(root / "depth.npy")
    for r, rep in enumerate(REPS):
        assert m["Batch_info_names"][r].decode() == rep
        idx = m["Batch_info"] == r
        # AnnData duplicate-name suffixes remain intact for alignment and sampling.
        matches = sum(
            i.removesuffix(b"-1").endswith(f"_{r + 1}".encode()) for i in ids[idx]
        )
        depths = depth[idx[rows]]
        repinfo[rep] = dict(
            n=int(idx.sum()),
            suffix_matches=matches,
            with_dedup_suffix=sum(i.endswith(b"-1") for i in ids[idx]),
            train_n=len(depths),
            train_depth_median=float(np.median(depths)),
        )
        assert matches == int(idx.sum())
    print("platform labels and depth", repinfo, flush=True)
    assert repinfo["Rep1"]["n"] == 804446 and repinfo["Rep2"]["n"] == 824030
    for key in ["cell_type", "treatment", "condition", "Batch_info"]:
        assert (m[key][rows] >= 0).all()
    c = m["condition"][rows].astype(int)
    r = m["Batch_info"][rows].astype(int)
    b = (
        m["cell_type"][rows].astype(int) * len(m["treatment_names"])
        + m["treatment"][rows]
    )
    ct = m["condition_names"].astype(str)
    targets = split_targets(set(ct[c]) - {CTRL})
    sorted_idx = np.lexsort((c, r, b))
    cuts = (
        np.where(
            (np.diff(b[sorted_idx]) != 0)
            | (np.diff(c[sorted_idx]) != 0)
            | (np.diff(r[sorted_idx]) != 0)
        )[0]
        + 1
    )
    raw = {}
    for batch in np.split(sorted_idx, cuts):
        i = batch[0]
        bg = (
            m["cell_type_names"][m["cell_type"][rows[i]]].decode()
            + "/"
            + m["treatment_names"][m["treatment"][rows[i]]].decode()
        )
        raw[(bg, str(ct[c[i]]), int(r[i]))] = batch.astype("i4")
    bgs = sorted(set(bg for bg, _, _ in raw))
    pools = {}

    def pool(bg, target, rr):
        return raw.get((bg, target, rr), ())

    keep = {s: {} for s in SPLITS}
    skipped = defaultdict(list)
    counts = {}
    for bg in bgs:
        if min(len(pool(bg, CTRL, r)) for r in range(2)) <= N:
            continue
        for s, names in targets.items():
            ok = sorted(
                t for t in names if min(len(pool(bg, t, r)) for r in range(2)) >= 2 * N
            )
            if len(ok) < 2:
                if len(ok) == 1:
                    skipped[s].append(bg)
                continue
            keep[s][bg] = ok
            for t in ok:
                for rr in range(2):
                    pools[tag(bg, t, rr)] = pool(bg, t, rr)
        if not any(bg in keep[s] for s in SPLITS):
            continue
        for rr in range(2):
            dev = rng("reserve", bg, rr).permutation(pool(bg, CTRL, rr))
            pools[tag(bg, "reserved", rr)] = dev[:N]
            pools[tag(bg, CTRL, rr)] = dev[N:]
            assert not np.intersect1d(dev[:N], dev[N:]).size
    for s in SPLITS:
        counts[s] = [
            len(targets[s]),
            len({t for v in keep[s].values() for t in v}),
            sum(map(len, keep[s].values())),
            len(keep[s]),
        ]
    print(
        "split targets, eligible targets, combinations, backgrounds",
        counts,
        "singletons",
        dict(skipped),
        flush=True,
    )
    assert [counts[s][:3] for s in SPLITS] == [
        [131, 109, 423],
        [33, 28, 94],
        [54, 43, 185],
    ]
    assert set(keep["cal"]) | set(keep["test"]) <= set(keep["fit"]) | {
        k.split("|")[0] for k in pools if "|control|" in k
    }
    all_rows = np.concatenate(list(pools.values()))
    assert len(np.unique(all_rows)) == len(all_rows)
    np.savez_compressed(out / "pools.npz", **pools)
    np.save(out / "genes.npy", genes)
    np.save(out / "train_row.npy", rows)
    reserved = np.concatenate([p for key, p in pools.items() if "|reserved|" in key])
    np.save(out / "reserved_ids.npy", ids[rows[reserved]])
    result = dict(
        assigned=targets,
        eligible=keep,
        counts=counts,
        singleton=dict(skipped),
        platforms=repinfo,
        verified=proof,
        gene_hash=sha(out / "genes.npy"),
        pools_hash=sha(out / "pools.npz"),
        reserved_hash=sha(out / "reserved_ids.npy"),
        pool_sizes={k: len(v) for k, v in pools.items()},
    )
    write_json(out / "design.json", result)
    return result


def tag(b, c, r):
    return f"{b}|{c}|{r}"


class Data:
    def __init__(self, root=ROOT, out=SHARED):
        self.meta = json.loads((out / "design.json").read_text())
        assert self.meta["pools_hash"] == sha(out / "pools.npz")
        assert self.meta["verified"]["depth_sha"] == sha(root / "depth.npy")
        self.groups = self.meta["eligible"]
        self.pools = dict(np.load(out / "pools.npz"))
        self.x = np.load(root / "counts.npy", mmap_mode="r")
        self.depth = np.load(root / "depth.npy")
        self.bgs = sorted(set().union(*(self.groups[s] for s in SPLITS)))
        self.fit_groups = []
        for b in self.bgs:
            for c in self.groups["fit"].get(b, []) + [CTRL]:
                self.fit_groups.extend([(b, c, r) for r in range(2)])

    def pool(self, b, c, r):
        return self.pools[tag(b, c, r)]

    def fit_rows(self, b):
        return np.concatenate(
            [self.pool(*key) for key in self.fit_groups if key[0] == b]
        )

    def schedule(self, b, targets, r):
        result = defaultdict(list)
        for c in targets:
            pool = self.pool(b, c, r)
            if c != "reserved":
                xy = np.array(
                    [
                        rng("XY", b, c, r, t).choice(pool, 2 * N, replace=False)
                        for t in range(ROUNDS)
                    ]
                )
                result["X"].append(xy[:, :N])
                result["Y"].append(xy[:, N:])
                for z in ["Z", "Zp"]:
                    result[z].append(
                        np.stack(
                            [
                                rng(z, b, c, r, t).choice(xy[t, :N], N)
                                for t in range(ROUNDS)
                            ]
                        )
                    )
            for n in [64, 128]:
                for j in range(2):
                    result[f"w{n}_{j}"].append(
                        rng("W", b, c, r, n, j).choice(pool, (ROUNDS, n))
                    )
        schedule = {k: np.stack(v, axis=1) for k, v in result.items()}
        dev = self.pool(b, CTRL, r)
        schedule["fix"] = rng("fix", b, r).choice(dev, N, replace=len(dev) < N)
        schedule["d"] = np.stack([self.exposure(b, r, t, N) for t in range(ROUNDS)])
        return schedule

    def exposure(self, b, r, t, n):
        return self.depth[
            rng("depth", b, r, t).choice(self.pool(b, CTRL, r), n, replace=True)
        ]


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--transport", type=Path, default=TRANSPORT)
    p.add_argument("--no-unpack", action="store_true")
    p.add_argument("--pools", action="store_true")
    opts = p.parse_args()
    if not opts.no_unpack:
        unpack(opts.transport, ROOT)
    if opts.pools:
        create_pools(opts.transport, ROOT, SHARED)
