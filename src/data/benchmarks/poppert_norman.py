"""Rebuild the fixed PopPert Norman matrix and reserve independent controls.

The list in resources is EXP_029's complete ordered Norman HVG list. Reusing
it avoids a new HVG fit. The .npy must match the original cache byte for byte.
"""

import hashlib
import json
import pickletools
import tempfile
import tomllib
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from src.data.pop_fm.pop_partitions import grouped_rows
from src.preprocess.pop_fm.cache import digest, exclusive
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.utils.io import atomic_json_save


def _legacy_fields(stream):
    """Read the two fixed NumPy archives statically, never executing pickle opcodes.

    Their protocol-2 ndarray payloads are latin1 strings. The only three per-cell
    fields needed by PopPert are genes, expressions and single_ctrl. We also
    check the base_idx control flags and reject other layouts.
    """
    fields = ("genes", "expressions", "base_idx", "single_ctrl", "cls_name")
    columns = {name: [] for name in fields}
    dt = {"genes": "<i8", "expressions": "<f4"}
    section = codec = previous = None
    seen = []
    globals_allowed = {
        "numpy.core.multiarray _reconstruct",
        "numpy._core.multiarray _reconstruct",
        "numpy ndarray",
        "numpy dtype",
        "_codecs encode",
    }
    for op, value, _ in pickletools.genops(stream):
        if op.name == "PROTO" and value != 2:
            raise ValueError("Unexpected PopPert pickle protocol")
        if op.name == "GLOBAL" and value not in globals_allowed:
            raise ValueError("Unexpected global in PopPert array archive")
        if previous == ("GLOBAL", "_codecs encode") and op.name == "BINPUT":
            codec = value
        if op.name == "BINUNICODE":
            if section in dt and previous == ("BINGET", codec):
                raw = value.encode("latin1")
                columns[section].append(np.frombuffer(raw, dtype=dt[section]))
            elif value in fields:
                section = value
                seen.append(value)
        if section in ("base_idx", "single_ctrl") and op.name in (
            "BININT",
            "BININT1",
            "BININT2",
        ):
            columns[section].append(value)
        previous = op.name, value
    if tuple(seen) != fields or codec is None:
        raise ValueError("Unexpected PopPert legacy array layout")
    return columns


def _legacy_matrix(source, n, vocab_size):
    with zipfile.ZipFile(source) as archive:
        keys = [k for k in archive.namelist() if k.endswith("/data.pkl")]
        if len(keys) != 1:
            raise ValueError("Invalid PopPert array archive")
        with archive.open(keys[0]) as stream:
            raw = _legacy_fields(stream)
    genes, expr = raw["genes"], raw["expressions"]
    labels = np.asarray(raw["single_ctrl"], dtype=np.int64)
    if (
        len(genes) != n
        or len(expr) != n
        or labels.shape != (n,)
        or np.any((labels < -1) | (labels >= vocab_size))
        or not np.array_equal(raw["base_idx"], (labels == -1).astype(int))
        or any(not len(g) or len(g) != len(x) for g, x in zip(genes, expr, strict=True))
    ):
        raise ValueError("Mismatched PopPert legacy rows, control flags or labels")
    indptr = np.cumsum([0, *map(len, genes)])
    values = np.concatenate(expr)
    cols = np.concatenate(genes)
    if (
        cols.min() < 0
        or cols.max() >= vocab_size
        or not np.isfinite(values).all()
        or values.min() < 0
    ):
        raise ValueError("Invalid PopPert expression or vocabulary index")
    matrix = csr_matrix((values, cols, indptr), shape=(n, vocab_size))
    matrix.sum_duplicates()
    return matrix, labels


def partition(labels, holdout, cfg):
    conditions = grouped_rows(labels, np.ones(len(labels), dtype=bool))
    pool = conditions.pop("control")
    valid = {name: conditions.pop(name) for name in holdout["val"]}
    test = {name: conditions.pop(name) for name in holdout["test"]}
    counts = [len(conditions), len(valid), len(test)]
    if counts != cfg["targets"]:
        raise ValueError("Unexpected Norman split")
    # Preserve EXP_029's exact comparison group, never seen by this fit.
    rng = np.random.RandomState(cfg["control_seed"])
    c2 = rng.choice(pool, cfg["reference"], replace=False)
    c1 = rng.choice(np.setdiff1d(pool, c2), max(map(len, test.values())), replace=False)
    train = np.setdiff1d(pool, np.r_[c1, c2])
    if len(train) != cfg["train_controls"]:
        raise ValueError("Unexpected control split")
    conditions["control"] = train
    return {"train": conditions, "valid": valid, "test": test, "c1": c1, "c2": c2}


def _build(path, cfg):
    archive = Path(cfg["archive"])
    for filename, signature in cfg["checksums"].items():
        if checksum(archive / filename) != signature:
            raise ValueError(f"Invalid PopPert input {filename}")
    genes = Path(cfg["genes"]).read_text().splitlines()
    if hashlib.sha256("\n".join(genes).encode()).hexdigest() != cfg["gene_sha256"]:
        raise ValueError("Changed EXP_029 gene order")
    vocab = json.loads((archive / "vocab.json").read_text())
    matrix, target = _legacy_matrix(
        archive / "norman_data.pt", cfg["cells"], len(vocab)
    )
    y = np.lib.format.open_memmap(
        path / "x.npy", mode="w+", dtype=np.float32, shape=(len(target), len(genes))
    )
    matrix[:, [vocab[g] for g in genes]].toarray(out=y)
    y.flush()
    if checksum(path / "x.npy") != cfg["x_sha256"]:
        raise ValueError("Different expression from EXP_029")
    labels = np.where(
        target == -1, "control", np.asarray(sorted(vocab, key=vocab.get))[target]
    )
    split = tomllib.loads((archive / "configs/norman.toml").read_text())["K562"]
    parts = partition(labels, split, cfg)
    plan = {
        name: {k: v.tolist() for k, v in parts[name].items()}
        for name in ("train", "valid", "test")
    }
    plan.update({k: parts[k].tolist() for k in ("c1", "c2")})
    plan.update(config=digest(cfg), genes=genes)
    atomic_json_save(plan, path / "plan.json")


def load(cfg, *, prepare=False):
    path = Path(cfg["cache"])
    if prepare:
        with exclusive(path.parent / (path.name + ".lock")):
            if not path.exists():
                with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                    _build(Path(tmp), cfg)
                    Path(tmp).rename(path)
    plan = json.loads((path / "plan.json").read_text())
    if plan["config"] != digest(cfg) or checksum(path / "x.npy") != cfg["x_sha256"]:
        raise ValueError("Wrong data configuration or damaged Norman matrix")
    parts = {
        name: {k: np.asarray(v) for k, v in plan[name].items()}
        for name in ("train", "valid", "test")
    }
    parts.update({k: np.asarray(plan[k]) for k in ("c1", "c2")})
    rows = np.concatenate(
        [
            parts["c1"],
            parts["c2"],
            *(v for name in ("train", "valid", "test") for v in parts[name].values()),
        ]
    )
    np.testing.assert_array_equal(np.sort(rows), np.arange(cfg["cells"]))
    return SimpleNamespace(
        x=np.load(path / "x.npy", mmap_mode="r"),
        plan=plan,
        genes=plan["genes"],
        **parts,
    )
