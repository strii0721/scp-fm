"""PopPert's three genetic benchmarks, with fixed TOML holdouts and ordered HVGs."""

from __future__ import annotations

import hashlib
import json
import pickletools
import tempfile
import tomllib
import zipfile
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix

from src.data.perturbseq import _digest, _index, _strings, _verify
from src.data.pop_partitions import grouped_rows
from src.preprocess.pop_fm_preprocess import checksum

_VERSION = "poppert-1"
_FILES = ("index.npz", "x.npy")


@dataclass(frozen=True)
class PopPertSplit:
    x: np.ndarray
    train: dict[str, np.ndarray]
    valid: dict[str, np.ndarray]
    test: dict[str, np.ndarray]
    eval_genes: np.ndarray
    fingerprint: str
    groups: dict[str, str]
    genes: np.ndarray
    control: np.ndarray


def _specs(cfg):
    specs = dict(zip(cfg["splits"], cfg["datasets"], strict=True))
    if (
        cfg["protocol"] != "poppert"
        or len(specs) != len(cfg["datasets"])
        or cfg["control_limit"] < 1
    ):
        raise ValueError("Invalid PopPert configuration")
    return specs


def _checked(path, expected):
    if checksum(path) != expected:
        raise ValueError(f"PopPert source checksum mismatch: {path}")
    return path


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


def _legacy(source, spec, vocab, out):
    # Match preprocess.py::_load_legacy_pt. Scanpy can return fewer than
    # n_top_genes if the vocabulary contains columns with no dispersion.
    import scanpy as sc

    matrix, target = _legacy_matrix(source, spec["n_source"], len(vocab))
    adata = sc.AnnData(matrix)
    sc.pp.highly_variable_genes(adata, n_top_genes=spec["n_hvg"], subset=False)
    hvgs = np.flatnonzero(adata.var["highly_variable"].to_numpy())
    names = np.asarray(sorted(vocab, key=vocab.get))
    genes = names[hvgs]
    labels = np.where(target == -1, "control", names[target])
    lines = np.repeat(spec["controlled_line"], len(target))
    if out.shape != (len(target), len(hvgs)):
        raise ValueError(f"Unexpected PopPert HVG count: {len(hvgs)}")
    matrix[:, hvgs].toarray(out=out)
    return lines, labels, genes, np.arange(len(target))


def _replogle(source, spec, vocab, out):
    with h5py.File(source, "r") as f:
        x, obs, var = f["X"], f["obs"], f["var"]
        if not isinstance(x, h5py.Dataset) or x.ndim != 2 or len(x) != spec["n_source"]:
            raise ValueError("Unexpected PopPert Replogle matrix")
        _index(obs, len(x))
        names = _index(var, x.shape[1])
        hvgs = var["highly_variable"][:]
        if hvgs.dtype != bool or int(hvgs.sum()) != spec["n_hvg"]:
            raise ValueError("Unexpected precomputed Replogle HVGs")
        cols = np.flatnonzero(hvgs & np.array([v in vocab for v in names]))
        genes = names[cols]
        labels = _strings(obs["gene"]).astype(str)
        lines = _strings(obs["cell_line"]).astype(str)
        keep = np.array([v in vocab or v == "non-targeting" for v in labels])
        if out.shape != (int(keep.sum()), len(cols)):
            raise ValueError("Unexpected Replogle vocabulary coverage")
        offset = 0
        for start in range(0, len(x), 1024):
            s = slice(start, start + 1024)
            block = x[s][:, cols][keep[s]]
            if not np.isfinite(block).all() or np.any(block < 0):
                raise ValueError("Invalid Replogle log expression")
            out[offset : offset + len(block)] = block
            offset += len(block)
    return (
        lines[keep],
        np.where(labels[keep] == "non-targeting", "control", labels[keep]),
        genes,
        np.flatnonzero(keep),
    )


def _partitions(lines, labels, split, spec, cfg):
    """Only hold out validation and test targets in the registered cell line."""
    held = spec["controlled_line"]
    val, test = split[held]["val"], split[held]["test"]
    if (
        len(set(val + test)) != len(val) + len(test)
        or "control" in val + test
        or set(lines) != set(spec["cells"])
        or np.any(labels == "")
        or any("::" in k for k in set(lines) | set(labels))
    ):
        raise ValueError("Invalid PopPert conditions or overlapping holdouts")
    for line in set(lines):
        sub = labels[lines == line]
        names, counts = np.unique(sub, return_counts=True)
        if (
            len(sub) != spec["cells"][line]
            or len(names) != spec["conditions"][line]
            or int(np.sum(sub == "control")) != spec["controls"][line]
            or counts.min() < 2
        ):
            raise ValueError(f"Unexpected PopPert conditions in {line}")
    role = np.zeros(len(lines), dtype=np.uint8)
    for i, (targets, key) in enumerate(
        ((val, "validation_cells"), (test, "test_cells")), 1
    ):
        mask = (lines == held) & np.isin(labels, targets)
        if set(labels[mask]) != set(targets) or int(mask.sum()) != spec[key]:
            raise ValueError(f"Missing PopPert targets or wrong {key}")
        role[mask] = i
    if [len(set(labels[(lines == held) & (role == i)])) for i in range(3)] != spec[
        "split_conditions"
    ]:
        raise ValueError("Unexpected PopPert partition sizes")
    # Keep all controls in training, but sample a single fixed, same-line
    # comparison group for all rounds, losses and seeds (inference.py:752).
    pool = np.flatnonzero((lines == held) & (labels == "control"))
    rng = np.random.RandomState(cfg["control_seed"])
    control = rng.choice(pool, min(len(pool), cfg["control_limit"]), replace=False)
    named = np.where(
        lines == held, labels, np.char.add(np.char.add(lines, "::"), labels)
    )
    return named, role, control


def _prepare_split(path, archive, spec, cfg, vocab):
    source = _checked(archive / spec["file"], spec["sha256"])
    split = _checked(archive / spec["split_file"], spec["split_sha256"])
    with split.open("rb") as fh:
        holdout = tomllib.load(fh)
    path.mkdir()
    shape = (sum(spec["cells"].values()), spec["n_genes"])
    x = np.lib.format.open_memmap(
        path / "x.npy", mode="w+", dtype=np.float32, shape=shape
    )
    reader = _replogle if spec["name"] == "replogle" else _legacy
    lines, labels, genes, rows = reader(source, spec, vocab, x)
    x.flush()
    if hashlib.sha256("\n".join(genes).encode()).hexdigest() != spec["gene_sha256"]:
        raise ValueError("PopPert gene list or order changed")
    named, role, control = _partitions(lines, labels, holdout, spec, cfg)
    np.savez(
        path / "index.npz",
        source_rows=rows,
        genes=genes,
        labels=named,
        roles=role,
        control=control,
    )
    manifest = {
        "version": _VERSION,
        "config": cfg,
        "dataset": spec["name"],
        "files": {k: checksum(path / k) for k in _FILES},
    }
    manifest["sha256"] = _digest(manifest)
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2))


def prepare(archive: Path, root: Path, cfg: dict) -> None:
    specs = _specs(cfg)
    root.mkdir(parents=True, exist_ok=True)
    dest = root / "poppert"
    if dest.exists():
        for split in specs:
            load_split(root, split, cfg)
        return
    vocab = json.loads(
        _checked(archive / cfg["vocab"], cfg["vocab_sha256"]).read_text()
    )
    if not vocab or set(vocab.values()) != set(range(len(vocab))):
        raise ValueError("Invalid PopPert gene vocabulary")
    with tempfile.TemporaryDirectory(prefix=".poppert-", dir=root) as tmp:
        path = Path(tmp)
        for split, spec in specs.items():
            _prepare_split(path / f"split_{split}", archive, spec, cfg, vocab)
        path.rename(dest)


def load_split(root: Path, split: int, cfg: dict) -> PopPertSplit:
    specs = _specs(cfg)
    if split not in specs:
        raise ValueError("Unknown PopPert split")
    spec = specs[split]
    path = root / "poppert" / f"split_{split}"
    manifest = json.loads((path / "manifest.json").read_text())
    digest = manifest.pop("sha256")
    if (
        digest != _digest(manifest)
        or manifest["version"] != _VERSION
        or manifest["dataset"] != spec["name"]
        or manifest["config"] != cfg
    ):
        raise ValueError("Incompatible PopPert cache or configuration")
    for name in _FILES:
        f = path / name
        stat = f.stat()
        _verify(f, stat.st_size, stat.st_ctime_ns, manifest["files"][name])
    x = np.load(path / "x.npy", mmap_mode="r", allow_pickle=False)
    with np.load(path / "index.npz", allow_pickle=False) as index:
        labels, roles = index["labels"], index["roles"]
        genes, control = index["genes"], index["control"]
    if (
        x.shape != (sum(spec["cells"].values()), spec["n_genes"])
        or x.shape != (len(labels), len(genes))
        or x.dtype != np.float32
        or not np.all((roles[control] == 0) & (labels[control] == "control"))
    ):
        raise ValueError("Invalid PopPert cache arrays")
    train, valid, test = (grouped_rows(labels, roles == i) for i in range(3))
    return PopPertSplit(
        x=x,
        train=train,
        valid=valid,
        test=test,
        eval_genes=np.arange(len(genes)),
        fingerprint=digest,
        groups={k: spec["name"] for k in test},
        genes=genes,
        control=control,
    )
