"""Preprocess RPE1, Jurkat, and K562_essential raw .h5ad files onto their shared gene space."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from src.preprocess.transforms import cp10k_log1p


def _decode_str_array(arr: np.ndarray) -> list[str]:
    out: list[str] = []
    for item in arr:
        if isinstance(item, (bytes, np.bytes_)):
            out.append(item.decode("utf-8"))
        else:
            out.append(str(item))
    return out


def _read_categorical_or_str(group: h5py.Group, key: str) -> list[str]:
    """Read an AnnData categorical (int codes + __categories) or plain string dataset."""
    if "__categories" in group and key in group["__categories"]:
        cats = _decode_str_array(group["__categories"][key][:])
        codes = group[key][:]
        return [cats[int(c)] if int(c) >= 0 else "NA" for c in codes]
    node = group[key]
    if isinstance(node, h5py.Group) and "categories" in node and "codes" in node:
        cats = _decode_str_array(node["categories"][:])
        codes = node["codes"][:]
        return [cats[int(c)] if int(c) >= 0 else "NA" for c in codes]
    return _decode_str_array(node[:])


def read_var_gene_metadata(
    h5_path: Path, gene_id_col: str, gene_name_col: str
) -> tuple[list[str], list[str]]:
    """Read Ensembl gene IDs and symbols from an HDF5 ``.h5ad`` file."""
    with h5py.File(h5_path, "r") as f:
        var_grp = f["var"]
        gene_ids = _read_categorical_or_str(var_grp, gene_id_col)
        if gene_name_col in var_grp or (
            "__categories" in var_grp and gene_name_col in var_grp["__categories"]
        ):
            gene_names = _read_categorical_or_str(var_grp, gene_name_col)
        else:
            gene_names = list(gene_ids)
    return gene_ids, gene_names


def checksum(path: Path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def metadata(cfg):
    """Read labels only. Verify raw row identity and condition labels before any fit."""
    pp = cfg["preprocess"]
    lines = []
    by_symbol, by_id = defaultdict(set), defaultdict(set)
    missing = Counter()
    for item in pp["datasets"]:
        path = Path(item["raw_path"])
        genes, names = read_var_gene_metadata(path, pp["gene_id_col"], pp["gene_name_col"])
        if len(set(genes)) != len(genes):
            raise ValueError(f"Duplicate Ensembl IDs in {path}")
        with h5py.File(path) as f:
            obs = f["obs"]
            symbols = _read_categorical_or_str(obs, pp["condition_col"])
            batches = _read_categorical_or_str(obs, pp["batch_col"])
            barcodes = _read_categorical_or_str(obs, pp["barcode_col"])
            target_ids = _read_categorical_or_str(obs, pp["gene_id_col"])
            shape = f["X"].shape
        if not (shape == (len(symbols), len(genes)) and len(set(barcodes)) == len(symbols)):
            raise ValueError(f"Inconsistent cell or gene identifiers in {path}")
        for name, target in zip(symbols, target_ids):
            if name.lower() in ("", "na", "nan"):
                raise ValueError("Missing target symbol")
            if target.lower() in ("", "na", "nan"):
                missing[name] += 1
            else:
                by_symbol[name].add(target)
                by_id[target].add(name)
        lines.append(
            {
                "name": item["name"],
                "raw": path,
                "genes": genes,
                "names": names,
                "shape": shape,
                "labels": np.array(symbols),
                "counts": Counter(symbols),
                "batches": np.array(batches),
                "barcodes": np.array(barcodes),
            }
        )
    if any(len(v) > 1 for table in (by_symbol, by_id) for v in table.values()):
        raise ValueError("Inconsistent symbol/ID mapping in perturbation labels")
    shared = sorted(set.intersection(*(set(line["genes"]) for line in lines)))
    if len(shared) != pp["expected_genes"]:
        raise ValueError("Unexpected number of shared genes")
    return lines, shared, dict(missing)


def aligned_matrix(line, shared, spec, cache):
    """Write a single raw-row-ordered matrix. Normalize before intersecting genes."""
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (line["name"] + ".npy")
    source = line["raw"].stat()
    identity = {
        "name": line["name"],
        "size": source.st_size,
        "mtime": source.st_mtime_ns,
        "genes": hashlib.sha256("\n".join(shared).encode()).hexdigest(),
        "cp10k": spec["cp10k_target_sum"],
        "version": 1,
    }
    stamp = path.with_suffix(".json")
    if stamp.exists() and path.exists():
        meta = json.loads(stamp.read_text())
        if meta["identity"] == identity and checksum(path) == meta["sha256"]:
            print(f"Reusing verified matrix for {line['name']}")
            return np.load(path, mmap_mode="r"), meta
        raise ValueError(f"Mismatched cache {path}, choose another --cache")
    tmp = path.with_suffix(".partial")
    lookup = {gene: j for j, gene in enumerate(line["genes"])}
    columns = [lookup[gene] for gene in shared]
    n, _ = line["shape"]
    x = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(n, len(shared)))
    zero_count = 0
    step = spec["chunk_size"]
    with h5py.File(line["raw"], "r") as f:
        for i in range(0, n, step):
            raw = f["X"][i : i + step]
            if not np.isfinite(raw).all() or raw.min() < 0:
                raise ValueError(f"Invalid counts at row {i}")
            zero_count += int(np.count_nonzero(raw.sum(axis=1) == 0))
            x[i : i + step] = cp10k_log1p(raw, spec["cp10k_target_sum"])[:, columns]
            if i % (step * 12) == 0:
                print(f"{line['name']} {min(i + step, n)}/{n} rows normalized", flush=True)
    x.flush()
    del x
    tmp.replace(path)
    meta = {"identity": identity, "sha256": checksum(path), "empty_cells": zero_count}
    stamp.write_text(json.dumps(meta, indent=2))
    return np.load(path, mmap_mode="r"), meta


def train_statistics(x, train_idx, spec, evaluation, fold_seed, path):
    """Fit directions and feature ranking once per cell line and partition, using training rows only."""
    from sklearn.decomposition import PCA

    train = x[train_idx]
    variance = np.var(train, axis=0, dtype=np.float64, ddof=1)
    selected = np.argsort(-variance, kind="stable")[: evaluation["genes"]]
    pca = PCA(
        n_components=evaluation["components"],
        svd_solver="randomized",
        n_oversamples=spec["pca_oversamples"],
        iterated_power=spec["pca_iterations"],
        random_state=fold_seed,
        copy=False,
    )
    pca.fit(train)
    rng = np.random.default_rng([fold_seed, 211])
    dirs = rng.standard_normal((evaluation["components"], evaluation["directions"]))
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True)
    np.savez(
        path,
        selected=selected,
        mean=pca.mean_,
        components=pca.components_,
        explained=pca.explained_variance_ratio_,
        directions=dirs,
        variance=variance,
    )
    return float(pca.explained_variance_ratio_.sum())


def preprocess_pop_fm_datasets(cfg: dict[str, Any], output: Path):
    from src.preprocess.pop_splits import TRAIN, assign_folds, audit, partition
    from src.utils.io import atomic_json_save

    spec = cfg["preprocess"]
    output.mkdir(parents=True, exist_ok=True)
    cache = Path(spec["output_root"])
    cases = cfg["cases"]
    assert cases == [f"B{i + 1}" for i in range(spec["folds"])]
    lines, shared, missing = metadata(cfg)
    print(f"Aligned {len(shared)} genes. Missing target IDs, using checked symbols: {missing}")
    mapping, by_line = assign_folds([line["counts"] for line in lines], spec)
    if "expected_folds" in spec:
        sizes = np.bincount(list(mapping.values()), minlength=len(cases))
        if not np.array_equal(by_line, spec["expected_folds"]) or not np.all(
            sizes == spec["targets_per_fold"]
        ):
            raise ValueError(f"Unexpected eligible counts {by_line}, group sizes {sizes}")
    if not np.all(by_line):
        raise ValueError("Fold without an eligible target for at least one cell line")
    first = dict(zip(lines[0]["genes"], lines[0]["names"]))
    manifest = {
        "genes": shared,
        "symbols": [first[g] for g in shared],
        "cases": cases,
        "target_fold": {t: f"B{f + 1}" for t, f in mapping.items()},
        "eligible_per_fold": by_line.tolist(),
        "missing_target_ids": missing,
        "datasets": [],
    }
    for l, line in enumerate(lines):
        labels = line["labels"]
        assignments = partition(labels, line["batches"], mapping, spec, l)
        audits = audit(labels, assignments, mapping, spec, cfg["cells"])
        candidates = [len(a["candidates"]) - 1 for a in audits]
        if not np.array_equal(candidates, by_line[:, l]):
            raise ValueError(f"Unexpected number of candidates for {line['name']}")
        print(
            line["name"],
            [
                (
                    a["training_conditions"],
                    a["validation_conditions"],
                    len(a["candidates"]),
                )
                for a in audits
            ],
        )
        line_dir = output / line["name"]
        line_dir.mkdir(exist_ok=True)
        np.savez_compressed(
            line_dir / "rows.npz",
            labels=labels,
            splits=assignments,
            batches=line["batches"],
            barcodes=line["barcodes"],
        )
        row_hash = checksum(line_dir / "rows.npz")
        np.savez_compressed(
            line_dir / "batch_counts.npz",
            **batch_counts(labels, line["batches"], assignments, spec),
        )
        pdata = {
            "name": line["name"],
            "original_shape": list(line["shape"]),
            "batches": len(set(line["batches"])),
            "row_hash": row_hash,
            "reports": dict(zip(cases, audits)),
            "statistics": {},
        }
        x, meta = aligned_matrix(line, shared, spec, cache)
        pdata.update(meta)
        for case, split in zip(cases, assignments):
            path = line_dir / f"{case}.npz"
            seed = spec["split_seed"] + 10 * l + cases.index(case)
            fraction = train_statistics(
                x, np.flatnonzero(split == TRAIN), spec, cfg["evaluation"], seed, path
            )
            pdata["statistics"][case] = {"sha256": checksum(path), "explained": fraction}
            print(f"{line['name']} {case}: PCA explained variance {fraction:.4f}", flush=True)
        manifest["datasets"].append(pdata)
    if "expected_training" in spec:
        training = [
            sum(p["reports"][case]["training_conditions"] - 1 for p in manifest["datasets"])
            for case in cases
        ]
        tested = {
            label
            for p in manifest["datasets"]
            for a in p["reports"].values()
            for label in a["candidates"]
            if label != spec["control_label"]
        }
        if training != spec["expected_training"] or len(tested) != spec["expected_targets"]:
            raise ValueError(f"Unexpected training counts {training}, test targets {len(tested)}")
    manifest["data_id"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    atomic_json_save(manifest, output / "manifest.json")
    return manifest


def batch_counts(labels, batches, splits, spec):
    """Record empirical batch composition of every eligible condition in every pool."""
    eligible = sorted(t for t, n in Counter(labels).items() if n >= spec["target_min_cells"])
    names, batch_idx = np.unique(batches, return_inverse=True)
    counts = np.zeros((len(splits), len(eligible), 5, len(names)), dtype=int)
    for j, name in enumerate(eligible):
        idx = np.flatnonzero(labels == name)
        for i, split in enumerate(splits):
            np.add.at(counts[i, j], (split[idx], batch_idx[idx]), 1)
    return {"conditions": eligible, "batches": names, "counts": counts}
