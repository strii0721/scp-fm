"""Norman Additive data and gene selection from scDFM 8de47e7, data.py:96–211."""

from __future__ import annotations

import hashlib
import json
import pickletools
import shutil
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from src.data.pop_fm.pop_partitions import grouped_rows
from src.preprocess.pop_fm.pop_fm_preprocess import checksum

_H5AD = "norman/norman.h5ad"
_SPLITS = "norman/split_results.pkl"
_VERSION = "norman-additive-8de47e7-2"


@dataclass(frozen=True)
class NormanSplit:
    x: np.ndarray
    train: dict[str, np.ndarray]
    test: dict[str, np.ndarray]
    eval_genes: np.ndarray
    fingerprint: str


def _read_splits(payload: bytes) -> list[dict]:
    """Decode the archive's list/dict/string subset without executing pickle."""
    stack, memo, marks = [], [], []
    for opcode, value, pos in pickletools.genops(payload):
        match opcode.name:
            case "PROTO" | "FRAME":
                continue
            case "EMPTY_LIST":
                stack.append([])
            case "EMPTY_DICT":
                stack.append({})
            case "SHORT_BINUNICODE" | "BINUNICODE":
                stack.append(value)
            case "MEMOIZE":
                memo.append(stack[-1])
            case "BINGET" | "LONG_BINGET":
                stack.append(memo[value])
            case "MARK":
                marks.append(len(stack))
            case "APPENDS" | "SETITEMS":
                start = marks.pop()
                items = stack[start:]
                del stack[start:]
                if opcode.name == "APPENDS":
                    stack[-1].extend(items)
                else:
                    stack[-1].update(zip(items[::2], items[1::2], strict=True))
            case "APPEND":
                item = stack.pop()
                stack[-1].append(item)
            case "STOP" if pos + 1 == len(payload) and len(stack) == 1 and not marks:
                return stack[0]
            case _:
                raise ValueError("Unsafe Norman split pickle")
    raise ValueError("Incomplete Norman split pickle")


def _extract(archive: Path, path: Path, cfg: dict) -> list[dict]:
    if checksum(archive) != cfg["archive_sha256"]:
        raise ValueError("Norman ZIP checksum mismatch")
    with ZipFile(archive) as data:
        if any(data.namelist().count(name) != 1 for name in (_H5AD, _SPLITS)):
            raise ValueError("Missing or duplicate Norman file")
        if data.getinfo(_SPLITS).file_size > 1024 * 1024:
            raise ValueError("Oversized Norman split file")
        payload = data.read(_SPLITS)
        if hashlib.sha256(payload).hexdigest() != cfg["splits_sha256"]:
            raise ValueError("Norman split checksum mismatch")
        folds = _read_splits(payload)
        with data.open(_H5AD) as src, path.open("xb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
    if checksum(path) != cfg["h5ad_sha256"]:
        raise ValueError("Norman H5AD checksum mismatch")
    return folds


def _validate(folds: list[dict], names: set[str], ids: list[int]) -> None:
    if not isinstance(folds, list) or not folds or ids != list(range(len(folds))):
        raise ValueError("Expected all official Additive splits in archive order")
    doubles = {name for name in names if "control" not in name.split("+")}
    if "control" not in names or any(
        len(p.split("+")) != 2 for p in names - {"control"}
    ):
        raise ValueError("Invalid Norman conditions")
    seen = set()
    for fold in folds:
        if (
            not isinstance(fold, dict)
            or set(fold) != {"train", "test"}
            or any(
                not isinstance(v, list) or not all(isinstance(t, str) for t in v)
                for v in fold.values()
            )
        ):
            raise ValueError("Invalid Norman split format")
        train, test = set(fold["train"]), frozenset(fold["test"])
        if (
            not test
            or not train
            or test in seen
            or train & test
            or train | test != doubles
            or len(train) != len(fold["train"])
            or len(test) != len(fold["test"])
        ):
            raise ValueError("Invalid Additive partition of double perturbations")
        seen.add(test)


def _write_matrix(path: Path, x) -> None:
    # Preserve .X in the supplied log-normalized space, including all original rows.
    dest = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=x.shape)
    for start in range(0, len(dest), 1024):
        rows = slice(start, start + 1024)
        block = x[rows]
        dest[rows] = block.toarray() if hasattr(block, "toarray") else block
        if not np.isfinite(dest[rows]).all():
            raise ValueError("Invalid Norman expression values")
    dest.flush()


def _verify_genes(cfg, columns, genes, initial_hvg, folds):
    """Check ordered feature identities, including all split-specific HVG masks."""
    spec = cfg["gene_reference"]
    path = Path(spec["path"])
    if checksum(path) != spec["sha256"]:
        raise ValueError("Norman gene reference checksum mismatch")
    rows = np.loadtxt(
        path, dtype=str, delimiter="\t", skiprows=1, ndmin=2, comments=None
    )
    if rows.shape != (len(genes), 3 + len(folds)):
        raise ValueError("Unexpected number of Norman genes or splits")
    if not np.array_equal(rows[:, 0].astype(int), columns) or not np.array_equal(
        rows[:, 1], genes
    ):
        raise ValueError("Norman model gene names or column order differ from scDFM")
    if not np.array_equal(rows[:, 2].astype(int), initial_hvg):
        raise ValueError("Initial Norman HVGs differ from scDFM")
    for i, fold in enumerate(folds):
        expected = np.flatnonzero(rows[:, 3 + i] == "1")
        if not np.array_equal(fold["eval_genes"], expected):
            raise ValueError(f"Norman evaluation HVGs differ from scDFM for split {i}")


def _build(path: Path, folds: list[dict], cfg: dict) -> None:
    import scanpy as sc

    adata = sc.read_h5ad(path / "norman.h5ad")
    raw = np.asarray(adata.obs["condition"], dtype=str)
    labels = np.array([name.replace("ctrl", "control") for name in raw])
    control = np.asarray(adata.obs["control"]) == 1
    if not np.array_equal(control, labels == "control"):
        raise ValueError("Inconsistent Norman controls")
    _validate(folds, set(np.unique(labels)), cfg["splits"])

    # scDFM computes the first HVG mask globally and adds measured target genes.
    sc.pp.highly_variable_genes(adata, n_top_genes=cfg["train_genes"], inplace=True)
    targets = {gene for name in np.unique(raw) for gene in name.split("+")}
    initial = np.asarray(adata.var["highly_variable"], bool)
    keep = initial | np.isin(adata.var_names, list(targets))
    columns = np.flatnonzero(keep)
    data = adata[:, keep].copy()
    del adata
    for fold in folds:
        # Select from the model's columns, on real test and control cells only.
        reference = data[control | np.isin(labels, fold["test"]), :].copy()
        sc.pp.highly_variable_genes(
            reference, n_top_genes=cfg["eval_genes"], inplace=True
        )
        indices = np.flatnonzero(reference.var["highly_variable"])
        if not len(indices):
            raise ValueError("No Norman evaluation genes")
        fold["eval_genes"] = indices.tolist()  # Keep Scanpy's cutoff ties.
        del reference

    genes = np.asarray(data.var_names, dtype=str)
    _verify_genes(cfg, columns, genes, initial[keep], folds)
    _write_matrix(path / "x.npy", data.X)
    np.savez(
        path / "index.npz",
        cells=np.asarray(data.obs_names, dtype=str),
        genes=genes,
        source_columns=columns,
        initial_hvg=initial[keep],
        conditions=raw,
        labels=labels,
    )


def _digest(record: dict) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def prepare(archive: Path, root: Path, cfg: dict) -> None:
    """Publish a complete cache at root/norman or verify the existing one."""
    root.mkdir(parents=True, exist_ok=True)
    dest = root / "norman"
    if dest.exists():
        load_split(root, 0, cfg)
        return
    with tempfile.TemporaryDirectory(prefix=".norman-", dir=root) as tmp:
        path = Path(tmp)
        raw = path / "norman.h5ad"
        folds = _extract(archive, raw, cfg)
        _build(path, folds, cfg)
        raw.unlink()
        manifest = {
            "version": _VERSION,
            "config": cfg,
            "folds": folds,
            "files": {name: checksum(path / name) for name in ("x.npy", "index.npz")},
        }
        manifest["sha256"] = _digest(manifest)
        (path / "manifest.json").write_text(json.dumps(manifest, indent=2))
        path.rename(dest)


@lru_cache(maxsize=8)
def _verified(path: Path, size: int, ctime_ns: int, expected: str) -> None:
    if checksum(path) != expected:
        raise ValueError(f"Norman cache checksum mismatch: {path}")


def load_split(root: Path, split: int, cfg: dict) -> NormanSplit:
    """Load row and column indices into the shared, read-only expression matrix."""
    path = root / "norman"
    manifest = json.loads((path / "manifest.json").read_text())
    digest = manifest.pop("sha256")
    if (
        digest != _digest(manifest)
        or manifest["version"] != _VERSION
        or manifest["config"] != cfg
    ):
        raise ValueError("Incompatible Norman cache or configuration")
    if split not in cfg["splits"]:
        raise ValueError(f"Unknown Norman split {split}")
    for name in ("x.npy", "index.npz"):
        stat = (path / name).stat()
        _verified(path / name, stat.st_size, stat.st_ctime_ns, manifest["files"][name])
    x = np.load(path / "x.npy", mmap_mode="r", allow_pickle=False)
    with np.load(path / "index.npz", allow_pickle=False) as index:
        labels = index["labels"]
        genes = index["genes"]
        _verify_genes(
            cfg, index["source_columns"], genes, index["initial_hvg"], manifest["folds"]
        )
        if x.dtype != np.float32 or x.shape != (len(labels), len(genes)):
            raise ValueError("Inconsistent Norman data shape")
    fold = manifest["folds"][split]
    held_out = np.isin(labels, fold["test"])
    return NormanSplit(
        x=x,
        train=grouped_rows(labels, ~held_out),
        test=grouped_rows(labels, held_out),
        eval_genes=np.asarray(fold["eval_genes"], dtype=np.int64),
        fingerprint=_digest({"dataset": digest, "split": split}),
    )
