"""Official H1 split. Training observations supply the only control library."""

import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix

dataset = Path("/archives/datasets/ai4bio_dataset/sc_perturbation/VCC_25/H1")
out = Path("../scp-fm/outputs/exp_096")
cache = Path(os.environ.get("SCP_FM_CACHE", f"/dev/shm/scp-fm-{os.getuid()}-exp096"))
control = "non-targeting"
g = 18080
roles = ("train", "validation", "test")


def path(role):
    (f,) = list((dataset / role).glob("*.h5ad"))
    return f


def column(a):
    if isinstance(a, h5py.Group):
        code = a["codes"][:]
        assert code.min() >= 0
        return a["categories"].asstr()[:][code].astype(str)
    return a.asstr()[:].astype(str)


def meta(role):
    with h5py.File(path(role)) as f:
        names = column(f["obs/_index"])
        labels = column(f["obs/target_gene"])
        batch = column(f["obs/batch"])
        genes = column(f["var/_index"])
        assert len(genes) == len(set(genes)) == g
        assert len(names) == len(set(names)) == len(labels)
        assert list(f["X"].attrs["shape"]) == [len(labels), g]
    return dict(ids=names, labels=labels, batch=batch, genes=genes)


def audit():
    out.mkdir(parents=True, exist_ok=True)
    ms = {r: meta(r) for r in roles}
    table = {}
    controls = []
    seen = set()
    targets = set()
    for r, nt in zip(roles, [150, 50, 100], strict=True):
        m = ms[r]
        assert np.array_equal(m["genes"], ms["train"]["genes"])
        y = m["labels"]
        mask = y == control
        ids = set(m["ids"][~mask])
        assert not seen & ids
        seen |= ids
        names, n = np.unique(y[~mask], return_counts=True)
        assert len(names) == nt and not targets & set(names)
        assert set(names) <= set(m["genes"])
        targets.update(names)
        controls.append(set(m["ids"][mask]))
        table[r] = dict(
            rows=len(y),
            targets=len(names),
            controls=int(mask.sum()),
            counts=n.tolist(),
            names=names.tolist(),
            batches=len(set(m["batch"])),
        )
    assert (
        len(controls[0]) == 38176
        and controls[0] == controls[1] == controls[2]
        and not controls[0] & seen
    )
    a = ms["train"]
    parts = [[], [], []]
    for i, b in enumerate(sorted(set(a["batch"]))):
        rng = np.random.default_rng([9600, i])
        ids = rng.permutation(
            np.flatnonzero((a["batch"] == b) & (a["labels"] == control))
        )
        n = len(ids) // 8
        for p, x in zip(parts, [ids[2 * n :], ids[:n], ids[n : 2 * n]], strict=True):
            p.extend(x)
    assignment = {r: np.asarray(p) for r, p in zip(roles, parts, strict=True)}
    table["ntc_used"] = {r: len(y) for r, y in assignment.items()}
    np.savez(out / "controls.npz", **assignment)
    (out / "split.json").write_text(json.dumps(table, indent=2))
    print("exclusive NTC pools", table["ntc_used"])


def load(role):
    return np.load(cache / f"{role}.npy", mmap_mode="r")


def materialize(role):
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert cache.stat().st_uid == os.getuid() and (cache.stat().st_mode & 0o077) == 0
    y = meta(role)["labels"]
    # Other splits' duplicated NTC rows are not included in the cache.
    keep = (y != control) if role != "train" else np.ones(len(y), dtype=bool)
    dst = cache / f"{role}.npy"
    tmp = cache / f"{role}.partial.npy"
    h = hashlib.sha256()
    a = np.lib.format.open_memmap(
        tmp, mode="w+", dtype=np.uint16, shape=(int(keep.sum()), g)
    )
    j = 0
    maximum = 0
    with h5py.File(path(role)) as f:
        x = f["X"]
        row = x["indptr"][:].astype(np.int64)
        for i in range(0, len(y), 512):
            cut = row[i : i + 513]
            sl = slice(cut[0], cut[-1])
            val = x["data"][sl]
            idx = x["indices"][sl]
            if (
                not np.all(np.isfinite(val))
                or np.any(val < 0)
                or val.max() > 65535
                or not np.all(val == val.astype(np.uint16))
            ):
                raise ValueError("Input not a uint16 count library")
            block = csr_matrix(
                (val, idx, cut - cut[0]), shape=(len(cut) - 1, g)
            ).toarray()
            block = block[keep[i : i + 512]]
            if len(block) == 0:
                continue
            if block.max() > 65535 or np.min(block.sum(1)) < 1:
                raise ValueError("Invalid row sums or repeated entries")
            q = block.astype("<u2", order="C")
            maximum = max(maximum, int(q.max()))
            h.update(q)
            a[j : j + len(q)] = q
            j += len(q)
            if i % 32768 == 0:
                print("read", role, i, len(y))
    assert j == len(a)
    a.flush()
    tmp.replace(dst)
    (out / f"{role}_audit.json").write_text(
        json.dumps(
            dict(
                shape=list(a.shape),
                sha256=h.hexdigest(),
                maximum=maximum,
                bytes=a.nbytes,
            ),
            indent=2,
        )
    )
    print("verified", role, a.shape, maximum, h.hexdigest())


def groups(role):
    labels = meta(role)["labels"]
    if role != "train":
        labels = labels[labels != control]
    return {t: np.flatnonzero(labels == t) for t in sorted(set(labels) - {control})}


if __name__ == "__main__":
    audit()
    for r in ["train", "validation"]:
        materialize(r)
