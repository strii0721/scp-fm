"""PRiMeFlow inputs from PerturBench c84038bc: fixed row assignments, original X."""

import csv
import os
import random
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split

from src.data.registered import record_split, text_column
from src.preprocess.pop_fm_preprocess import checksum


def norman_roles(labels, control, seed, fraction):
    """Specialize PerturBench.split_combinations to the single Norman19 background."""
    pairs = [label for label in dict.fromkeys(labels) if "+" in label]
    held = random.Random(seed).sample(pairs, int(fraction * len(pairs)))
    val, test = train_test_split(
        held, stratify=np.zeros(len(held)), test_size=0.5, random_state=seed
    )
    roles = np.zeros(len(labels), dtype=np.uint8)
    roles[np.isin(labels, val)] = 1
    roles[np.isin(labels, test)] = 2
    controls = np.flatnonzero(labels == control).tolist()
    n = len(controls)
    shuffle = random.Random(seed).sample(controls, n)
    roles[shuffle[n // 2 : int(0.75 * n)]] = 1
    roles[shuffle[int(0.75 * n) :]] = 2
    return roles


def jiang_roles(ids, file):
    role_codes = {"train": 0, "val": 1, "test": 2}
    with file.open(newline="") as f:
        records = {}
        for key, s in csv.reader(f):
            if key in records:
                raise ValueError("Repeated Jiang24 split identifier")
            records[key] = role_codes[s]
    if len(records) != len(ids) or records.keys() != set(ids):
        raise ValueError("Split does not cover exactly the Jiang24 cell IDs")
    return np.fromiter((records[k] for k in ids), dtype=np.uint8, count=len(ids))


def groups_for(labels, contexts, roles, control):
    _train, _valid, test, refs = parts = [defaultdict(list) for _ in range(4)]
    for i, (gene, cov, role) in enumerate(
        zip(labels, zip(*contexts, strict=True), roles, strict=True)
    ):
        key = "::".join(cov)
        if gene == control:
            if role == 2:
                refs[key].append(i)
        else:
            parts[role][key + "::" + gene].append(i)
    if {label.rsplit("::", 1)[0] for label in test} != set(refs):
        raise ValueError("Missing or mismatched test controls")
    return [{k: np.asarray(v, dtype=np.int64) for k, v in d.items()} for d in parts]


def assignments(f, directory, spec, control):
    obs = f["obs"]
    ids = text_column(obs, obs.attrs["_index"])
    if len(set(ids)) != len(ids):
        raise ValueError("Nonunique cell IDs")
    labels = text_column(obs, "condition")
    contexts = [text_column(obs, k) for k in spec["covariates"]]
    source = {"h5ad": spec["sha256"]}
    if spec["name"] == "jiang24":
        path = directory / spec["csv"]
        source["csv"] = checksum(path)
        if source["csv"] != spec["csv_sha256"]:
            raise ValueError("Wrong Jiang24 split")
        roles = jiang_roles(ids, path)
    elif spec["name"] == "norman19" and len(set(contexts[0])) == 1:
        roles = norman_roles(labels, control, spec["seed"], spec["holdout"])
    else:
        raise ValueError("Unexpected PRiMeFlow dataset")
    source["assignment"] = sha256(roles.tobytes()).hexdigest()
    if spec.get("assignment_sha256", source["assignment"]) != source["assignment"]:
        raise ValueError("Norman19 assignment disagrees with pinned PerturBench output")
    parts = groups_for(labels, contexts, roles, control)
    if (
        np.bincount(roles).tolist() != spec["cells"]
        or list(map(len, parts[:3])) != spec["conditions"]
    ):
        raise ValueError("Unexpected number of cells or conditions")
    source["controls_by_split"] = np.bincount(roles[labels == control]).tolist()
    return parts, source


def matrix_from_csr(group, target, shape, chunk):
    if (
        group.attrs["encoding-type"] != "csr_matrix"
        or tuple(group.attrs["shape"]) != shape
    ):
        raise ValueError("Unexpected expression matrix dimensions")
    tmp = target.with_suffix(".tmp")
    x = np.lib.format.open_memmap(tmp, mode="w+", shape=shape, dtype=np.float32)
    p = group["indptr"][:]
    data, indices = group["data"], group["indices"]
    for start in range(0, shape[0], chunk):
        stop = min(shape[0], start + chunk)
        segment = slice(p[start], p[stop])
        block = csr_matrix(
            (
                data[segment].astype(np.float32),
                indices[segment],
                p[start : stop + 1] - p[start],
            ),
            shape=(stop - start, shape[1]),
        )
        if not np.isfinite(block.data).all() or block.min() < 0:
            raise ValueError("Invalid processed expression")
        block.toarray(out=x[start:stop])
        if start % (chunk * 32) == 0:
            print(target.name, stop, shape[0], flush=True)
    x.flush()
    del x
    os.replace(tmp, target)


def prepare(cfg, out):
    directory = Path(cfg["data"]["directory"])
    cache = Path(cfg["runtime"]["dataset_root"])
    cache.mkdir(parents=True, exist_ok=True)
    plans = {}
    for split, spec in cfg["datasets"].items():
        name = spec["name"]
        path = directory / f"{name}_processed.h5ad"
        print("verifying", path, flush=True)
        if checksum(path) != spec["sha256"]:
            raise ValueError(f"Unexpected {path}")
        target = cache / f"{name}.npy"
        with h5py.File(path) as f:
            genes = text_column(f["var"], f["var"].attrs["_index"]).tolist()
            parts, source = assignments(f, directory, spec, cfg["data"]["control"])
            print(name, source, flush=True)
            matrix_from_csr(
                f["X"],
                target,
                (sum(spec["cells"]), spec["genes"]),
                cfg["data"]["io_chunk"],
            )
        source["matrix"] = checksum(target)
        plans[split] = record_split(cfg, out, split, target, genes, *parts, source)
    return plans
