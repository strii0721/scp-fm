"""Use frozen, indexed PopPert matrices with strictly reserved control cells."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.data.pop_fm.pop_partitions import grouped_rows
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.utils.io import atomic_json_save


def partition(labels, roles, control, spec):
    # The PopPert cache prefixes non-target cell lines with e.g. k562::.
    # Only the unprefixed target background enters these comparisons.
    keep = np.char.find(labels, "::") < 0
    if labels.shape != roles.shape or not np.isin(roles[keep], [0, 1, 2]).all():
        raise ValueError("Invalid split")
    train, valid, test = [grouped_rows(labels, keep & (roles == r)) for r in range(3)]
    if (
        (set(train) & set(valid))
        or (set(valid) & set(test))
        or (set(train) & set(test))
    ):
        raise ValueError("A condition occurs in more than one split")
    if [len(train) - 1, len(valid), len(test)] != spec["targets"]:
        raise ValueError("Wrong number of conditions")
    c = train["control"]
    if len(c) != spec["controls"] or len(control) != spec["reference"]:
        raise ValueError("Unexpected control size")
    if len(set(control)) != len(control) or not np.isin(control, c).all():
        raise ValueError("Invalid evaluation controls")
    remaining = np.random.default_rng(spec["control_seed"]).permutation(
        np.setdiff1d(c, control)
    )
    n = max(map(len, test.values()))
    if len(remaining) <= n:
        raise ValueError("Insufficient independent controls")
    train["control"] = np.sort(remaining[n:])
    c1 = remaining[:n]
    all_ids = np.concatenate(
        [*train.values(), *valid.values(), *test.values(), c1, control]
    )
    np.testing.assert_array_equal(np.sort(all_ids), np.flatnonzero(keep))
    return train, valid, test, c1, control


def read(path):
    return json.loads(path.read_text())


def open_data(cfg, prepare):
    spec = cfg["study"]
    root = Path(spec["cache"])
    src = Path(spec["root"]) / "plan.json"
    out = Path(cfg["encoding"]["shared"])
    meta = read(root / "manifest.json")
    if (
        checksum(src) != spec["plan_hash"]
        or meta["sha256"] != spec["signature"]
        or meta["dataset"] != spec["dataset"]
        or meta["files"] != spec["checksums"]
    ):
        raise ValueError("Unrecognized dataset or plan")
    plan = read(src)
    if plan["data"] != meta["sha256"] or plan["split"] != spec["split"]:
        raise ValueError("Split/manifest mismatch")
    for fname, h in spec["checksums"].items():
        if (prepare or fname != "x.npy") and checksum(root / fname) != h:
            raise ValueError(f"Invalid data file {fname}")
    x = np.load(root / "x.npy", mmap_mode="r", allow_pickle=False)
    st = (root / "x.npy").stat()
    with np.load(root / "index.npz", allow_pickle=False) as f:
        genes, control, labels, roles = (
            f[k] for k in ("genes", "control", "labels", "roles")
        )
    if x.shape != (len(labels), len(genes)) or x.dtype != np.float32:
        raise ValueError("Wrong expression matrix")
    np.testing.assert_array_equal(genes, plan["genes"])
    np.testing.assert_array_equal(control, plan["control_rows"])
    train, valid, test, c1, c2 = partition(labels, roles, control, spec)
    if {k: len(v) for k, v in test.items()} != plan["test_sizes"] or set(test) != set(
        plan["test_order"]
    ):
        raise ValueError("Unexpected test populations")
    selection = {
        "study": spec,
        "c1": c1.tolist(),
        "c2": c2.tolist(),
        "train_controls": train["control"].tolist(),
        **{
            k: {t: len(a) for t, a in v.items()}
            for k, v in [("train", train), ("validation", valid), ("test", test)]
        },
    }
    path = out / "partition.json"
    if prepare:
        out.mkdir(parents=True, exist_ok=True)
        if path.exists() and read(path) != selection:
            raise ValueError("Split changed")
        atomic_json_save(selection, path)
        atomic_json_save([st.st_size, st.st_mtime_ns], out / "cache.json")
    if read(path) != selection or read(out / "cache.json") != [
        st.st_size,
        st.st_mtime_ns,
    ]:
        raise ValueError("Data or selection changed since preparation")
    return SimpleNamespace(
        x=x,
        train=train,
        valid=valid,
        test=test,
        c1=c1,
        c2=c2,
        genes=genes,
        plan=selection,
    )
