"""Preprocess RPE1, Jurkat, and K562_essential raw .h5ad files onto their shared gene space."""

from __future__ import annotations

import json
import logging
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


def read_var_gene_metadata(h5_path: Path, gene_id_col: str, gene_name_col: str) -> tuple[list[str], list[str]]:
    """Read Ensembl gene IDs and symbols from an HDF5 ``.h5ad`` file."""
    with h5py.File(h5_path, "r") as f:
        var_grp = f["var"]
        gene_ids = _read_categorical_or_str(var_grp, gene_id_col)
        if gene_name_col in var_grp or ("__categories" in var_grp and gene_name_col in var_grp["__categories"]):
            gene_names = _read_categorical_or_str(var_grp, gene_name_col)
        else:
            gene_names = list(gene_ids)
    return gene_ids, gene_names


def _split_condition_indices(
    cond_indices: np.ndarray,
    is_target: bool,
    rng: np.random.Generator,
    target_ratios: tuple[float, float, float],
    other_train_ratio: float,
) -> dict[str, np.ndarray]:
    perm = cond_indices[rng.permutation(len(cond_indices))]
    n = len(perm)
    if is_target:
        r_train, r_pool, _ = target_ratios
        n_train = max(1, int(round(n * r_train)))
        n_pool = max(1, int(round(n * r_pool)))
        if n_train + n_pool >= n:
            n_pool = max(1, (n - n_train) // 2)
        return {
            "train": perm[:n_train],
            "pool": perm[n_train : n_train + n_pool],
            "eval": perm[n_train + n_pool :],
            "val": np.empty(0, dtype=np.int64),
        }
    n_train = max(1, int(round(n * other_train_ratio)))
    if n > 1 and n_train >= n:
        n_train = n - 1
    return {
        "train": perm[:n_train],
        "pool": np.empty(0, dtype=np.int64),
        "eval": np.empty(0, dtype=np.int64),
        "val": perm[n_train:],
    }


def _build_layout_and_target_positions(
    obs_conditions: list[str],
    control_label: str,
    target_min_cells: int,
    target_ratios: tuple[float, float, float],
    other_train_ratio: float,
    seed: int,
) -> tuple[np.ndarray, dict[str, dict[str, dict[str, int]]], list[str]]:
    """Group cells into contiguous ``(split, condition)`` blocks and return row map."""
    rng = np.random.default_rng(seed)
    cond_to_rows: dict[str, list[int]] = {}
    for row_idx, cond in enumerate(obs_conditions):
        cond_to_rows.setdefault(cond, []).append(row_idx)

    ordered_conds = sorted(cond_to_rows.keys())
    split_names = ("train", "pool", "eval", "val")
    split_blocks: dict[str, dict[str, np.ndarray]] = {s: {} for s in split_names}
    target_conditions: list[str] = []

    for cond in ordered_conds:
        rows = np.asarray(cond_to_rows[cond], dtype=np.int64)
        is_target = (cond == control_label) or (len(rows) >= target_min_cells)
        if is_target:
            target_conditions.append(cond)
        parts = _split_condition_indices(
            rows,
            is_target=is_target,
            rng=rng,
            target_ratios=target_ratios,
            other_train_ratio=other_train_ratio,
        )
        for s in split_names:
            if len(parts[s]) > 0:
                split_blocks[s][cond] = parts[s]

    n_obs = len(obs_conditions)
    # dest_pos[orig_row] = target row index inside X_log1p.npy
    dest_pos = np.empty(n_obs, dtype=np.int64)
    split_meta: dict[str, dict[str, dict[str, int]]] = {s: {} for s in split_names}
    cursor = 0
    for s in split_names:
        for cond in sorted(split_blocks[s].keys()):
            orig_rows = split_blocks[s][cond]
            count = int(len(orig_rows))
            dest_rows = np.arange(cursor, cursor + count, dtype=np.int64)
            dest_pos[orig_rows] = dest_rows
            split_meta[s][cond] = {"start": cursor, "end": cursor + count, "count": count}
            cursor += count

    if cursor != n_obs:
        raise RuntimeError(f"Layout mismatch: assigned {cursor} rows vs {n_obs} total")
    return dest_pos, split_meta, target_conditions


def _compute_condition_markers(
    mmap_x: np.ndarray,
    split_meta: dict[str, dict[str, dict[str, int]]],
    control_label: str,
    top_k_genes: int,
) -> dict[str, Any]:
    """Compute leak-free Top-K DEGs (or Top-K HVGs for control) from the ``train`` split."""
    train_meta = split_meta["train"]
    if control_label not in train_meta:
        raise KeyError(f"Control condition {control_label!r} missing from train split")

    ctrl_slice = train_meta[control_label]
    ctrl_mat = np.asarray(mmap_x[ctrl_slice["start"] : ctrl_slice["end"]], dtype=np.float32)
    ctrl_mean = ctrl_mat.mean(axis=0, dtype=np.float64)
    ctrl_var = ctrl_mat.var(axis=0, dtype=np.float64)
    hvg_idx = np.argsort(ctrl_var)[::-1][:top_k_genes].astype(int).tolist()

    top_degs: dict[str, list[int]] = {}
    for cond, sl in train_meta.items():
        if cond == control_label:
            top_degs[cond] = hvg_idx
            continue
        mat = np.asarray(mmap_x[sl["start"] : sl["end"]], dtype=np.float32)
        cond_mean = mat.mean(axis=0, dtype=np.float64)
        cond_var = mat.var(axis=0, dtype=np.float64)
        pooled_std = np.sqrt(0.5 * (cond_var + ctrl_var)) + 1e-6
        score = np.abs(cond_mean - ctrl_mean) / pooled_std
        top_degs[cond] = np.argsort(score)[::-1][:top_k_genes].astype(int).tolist()

    return {
        "control_hvg_top_k": hvg_idx,
        "train_ctrl_mean": ctrl_mean.astype(np.float32).tolist(),
        "train_ctrl_var": ctrl_var.astype(np.float32).tolist(),
        "condition_top_degs": top_degs,
    }


def preprocess_pop_fm_datasets(cfg: dict[str, Any], logger: logging.Logger) -> dict[str, Any]:
    """Stream raw HDF5 files, align to shared Ensembl genes, split, and save NVMe memmaps."""
    pp_cfg = cfg["preprocess"]
    output_root = Path(pp_cfg["output_root"])
    shared_dir = output_root / pp_cfg["shared_dir_name"]
    shared_dir.mkdir(parents=True, exist_ok=True)

    gene_id_col = pp_cfg.get("gene_id_col", "gene_id")
    gene_name_col = pp_cfg.get("gene_name_col", "gene_name")
    cond_col = pp_cfg.get("condition_col", "gene")
    control_label = pp_cfg.get("control_label", "non-targeting")
    target_min_cells = int(pp_cfg.get("target_min_cells", 700))
    target_ratios = tuple(float(x) for x in pp_cfg.get("target_split_ratios", [0.30, 0.35, 0.35]))
    other_train_ratio = float(pp_cfg.get("other_train_ratio", 0.90))
    chunk_size = int(pp_cfg.get("chunk_size", 16384))
    target_sum = float(pp_cfg.get("cp10k_target_sum", 1e4))
    top_k_genes = int(pp_cfg.get("top_k_degs", 200))
    seed = int(cfg.get("seed", 42))

    datasets_cfg: list[dict[str, Any]] = pp_cfg["datasets"]
    per_ds_genes: dict[str, tuple[list[str], list[str]]] = {}
    common_set: set[str] | None = None

    for ds in datasets_cfg:
        h5_path = Path(ds["raw_path"])
        g_ids, g_names = read_var_gene_metadata(h5_path, gene_id_col, gene_name_col)
        per_ds_genes[ds["name"]] = (g_ids, g_names)
        cur_set = set(g_ids)
        common_set = cur_set if common_set is None else (common_set & cur_set)
        logger.info("Scanned %s (%s): %d genes", ds["name"], h5_path.name, len(g_ids))

    if not common_set:
        raise RuntimeError("Empty common gene intersection across datasets")

    common_gene_ids = sorted(common_set)
    # Build canonical gene_name lookup using the first dataset that defines each Ensembl ID.
    id_to_name: dict[str, str] = {}
    for ds in datasets_cfg:
        g_ids, g_names = per_ds_genes[ds["name"]]
        for gid, gname in zip(g_ids, g_names):
            if gid not in id_to_name:
                id_to_name[gid] = gname
    common_gene_names = [id_to_name[gid] for gid in common_gene_ids]

    with (shared_dir / "gene_list.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "n_genes": len(common_gene_ids),
                "gene_ids": common_gene_ids,
                "gene_names": common_gene_names,
            },
            f,
            indent=2,
        )
    logger.info("Common aligned gene space size: %d -> %s", len(common_gene_ids), shared_dir / "gene_list.json")

    summary: dict[str, Any] = {
        "n_common_genes": len(common_gene_ids),
        "shared_dir": str(shared_dir),
        "datasets": {},
    }

    for idx, ds in enumerate(datasets_cfg):
        ds_name = ds["name"]
        h5_path = Path(ds["raw_path"])
        ds_out_dir = output_root / ds_name
        ds_out_dir.mkdir(parents=True, exist_ok=True)

        g_ids, _ = per_ds_genes[ds_name]
        # Build column index mapping from common_gene_ids to raw h5 column positions.
        id_to_col = {gid: col for col, gid in enumerate(g_ids)}
        common_col_idx = np.asarray([id_to_col[gid] for gid in common_gene_ids], dtype=np.int64)

        with h5py.File(h5_path, "r") as f:
            obs_conditions = _read_categorical_or_str(f["obs"], cond_col)
            x_dset = f["X"]
            n_obs, n_raw_genes = x_dset.shape
            if len(obs_conditions) != n_obs:
                raise RuntimeError(f"{ds_name}: obs length {len(obs_conditions)} != X rows {n_obs}")

            dest_pos, split_meta, target_conditions = _build_layout_and_target_positions(
                obs_conditions=obs_conditions,
                control_label=control_label,
                target_min_cells=target_min_cells,
                target_ratios=target_ratios,
                other_train_ratio=other_train_ratio,
                seed=seed + idx * 101,
            )

            x_out_path = ds_out_dir / "X_log1p.npy"
            mmap_x = np.lib.format.open_memmap(
                x_out_path,
                mode="w+",
                dtype=np.float32,
                shape=(n_obs, len(common_gene_ids)),
            )

            logger.info(
                "Streaming %s (%d cells x %d raw genes -> %d common genes) to %s",
                ds_name,
                n_obs,
                n_raw_genes,
                len(common_gene_ids),
                x_out_path,
            )
            for start in range(0, n_obs, chunk_size):
                end = min(n_obs, start + chunk_size)
                raw_chunk = x_dset[start:end]
                norm_chunk = cp10k_log1p(raw_chunk, target_sum=target_sum)
                aligned_chunk = norm_chunk[:, common_col_idx]
                mmap_x[dest_pos[start:end]] = aligned_chunk
            mmap_x.flush()

        # Re-open in read mode to compute leak-free DEGs/HVGs from train split.
        mmap_ro = np.load(x_out_path, mmap_mode="r")
        cond_stats = _compute_condition_markers(
            mmap_x=mmap_ro,
            split_meta=split_meta,
            control_label=control_label,
            top_k_genes=top_k_genes,
        )

        meta = {
            "dataset_name": ds_name,
            "raw_path": str(h5_path),
            "x_file": "X_log1p.npy",
            "dtype": "float32",
            "shape": [int(n_obs), int(len(common_gene_ids))],
            "n_raw_genes": int(n_raw_genes),
            "control_label": control_label,
            "target_min_cells": target_min_cells,
            "target_conditions": target_conditions,
            "n_conditions": len(set(obs_conditions)),
            "splits": split_meta,
        }
        with (ds_out_dir / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        with (ds_out_dir / "condition_stats.json").open("w", encoding="utf-8") as f:
            json.dump(cond_stats, f)

        split_counts = {
            sp: sum(info["count"] for info in split_meta[sp].values())
            for sp in ("train", "pool", "eval", "val")
        }
        summary["datasets"][ds_name] = {
            "n_obs": int(n_obs),
            "n_conditions": len(set(obs_conditions)),
            "n_target_conditions": len(target_conditions),
            "split_cell_counts": split_counts,
            "out_dir": str(ds_out_dir),
        }
        logger.info(
            "Finished %s: target_conds=%d, split_counts=%s",
            ds_name,
            len(target_conditions),
            split_counts,
        )

    with (shared_dir / "preprocess_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
