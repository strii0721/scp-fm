"""Unified streaming preprocessor aligning formal native Perturb-seq datasets to HGNC vocabulary."""

from __future__ import annotations

import csv
import gzip
import json
import logging
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy import io as scipy_io
from scipy import sparse

from src.nn.sc_fm.condition_encoder import DOSE_MODE_VOCAB
from src.preprocess.pop_fm.pop_fm_preprocess import (
    _decode_str_array,
    _read_categorical_or_str,
)
from src.preprocess.scp_fm.gene_vocab import (
    GeneVocabulary,
    align_csr_chunk_to_vocab,
    align_dense_chunk_to_vocab,
)
from src.preprocess.transforms import cp10k_log1p


class ContiguousConditionMemmapWriter:
    """Two-step streaming writer packing ``(split, condition)`` rows contiguously on disk."""

    def __init__(
        self,
        out_dir: Path,
        n_obs: int,
        n_genes: int,
        obs_splits: list[str],
        obs_conditions: list[str],
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.n_obs = int(n_obs)
        self.n_genes = int(n_genes)

        split_order = ("train", "val", "test")
        grouped: dict[str, dict[str, list[int]]] = {s: {} for s in split_order}
        for row_idx, (sp, cond) in enumerate(zip(obs_splits, obs_conditions)):
            if sp not in grouped:
                grouped[sp] = {}
            grouped[sp].setdefault(cond, []).append(row_idx)

        self.dest_pos = np.empty(self.n_obs, dtype=np.int64)
        self.split_meta: dict[str, dict[str, dict[str, int]]] = {s: {} for s in grouped.keys()}
        cursor = 0
        for sp in list(split_order) + [k for k in grouped.keys() if k not in split_order]:
            for cond in sorted(grouped[sp].keys()):
                rows = np.asarray(grouped[sp][cond], dtype=np.int64)
                cnt = int(len(rows))
                self.dest_pos[rows] = np.arange(cursor, cursor + cnt, dtype=np.int64)
                self.split_meta[sp][cond] = {"start": cursor, "end": cursor + cnt, "count": cnt}
                cursor += cnt

        self.x_path = self.out_dir / "X_log1p.npy"
        self.mmap = np.lib.format.open_memmap(
            self.x_path,
            mode="w+",
            dtype=np.float32,
            shape=(self.n_obs, self.n_genes),
        )
        self.cursor = 0

    def write_chunk(self, orig_rows: np.ndarray, aligned_log1p_chunk: np.ndarray) -> None:
        self.mmap[self.dest_pos[orig_rows]] = np.asarray(aligned_log1p_chunk, dtype=np.float32)

    def write_sequential_chunk(self, aligned_log1p_chunk: np.ndarray) -> None:
        n = aligned_log1p_chunk.shape[0]
        orig = np.arange(self.cursor, self.cursor + n, dtype=np.int64)
        self.write_chunk(orig, aligned_log1p_chunk)
        self.cursor += n

    def finalize(
        self,
        dataset_name: str,
        context_map: dict[str, str] | str,
        dose_mode: str,
        control_label: str,
        vocab_size: int,
        top_k_degs: int = 200,
    ) -> dict[str, Any]:
        self.mmap.flush()
        mmap_ro = np.load(self.x_path, mmap_mode="r")

        # Compute condition metadata triples (identity, dose_mode, dose_val, context) & train DEGs.
        cond_triples: dict[str, dict[str, Any]] = {}
        all_conds = sorted({c for sp in self.split_meta.values() for c in sp.keys()})
        for cond in all_conds:
            ctx = context_map[cond] if isinstance(context_map, dict) else str(context_map)
            is_ctrl = cond == control_label
            d_mode = "control" if is_ctrl else dose_mode
            cond_triples[cond] = {
                "identity": control_label if is_ctrl else cond,
                "dose_mode": d_mode,
                "dose_mode_idx": DOSE_MODE_VOCAB[d_mode],
                "dose_value": 0.0 if is_ctrl else 1.0,
                "context": ctx,
            }

        train_meta = self.split_meta.get("train", {})
        top_degs: dict[str, list[int]] = {}
        if control_label in train_meta and train_meta[control_label]["count"] > 0:
            c_sl = train_meta[control_label]
            ctrl_mat = np.asarray(mmap_ro[c_sl["start"] : c_sl["end"]], dtype=np.float32)
            c_mean = ctrl_mat.mean(axis=0, dtype=np.float64)
            c_var = ctrl_mat.var(axis=0, dtype=np.float64)
            hvg_idx = np.argsort(c_var)[::-1][:top_k_degs].astype(int).tolist()
            for cond, sl in train_meta.items():
                if cond == control_label:
                    top_degs[cond] = hvg_idx
                else:
                    mat = np.asarray(mmap_ro[sl["start"] : sl["end"]], dtype=np.float32)
                    m_mean = mat.mean(axis=0, dtype=np.float64)
                    m_var = mat.var(axis=0, dtype=np.float64)
                    score = np.abs(m_mean - c_mean) / (np.sqrt(0.5 * (m_var + c_var)) + 1e-6)
                    top_degs[cond] = np.argsort(score)[::-1][:top_k_degs].astype(int).tolist()

        meta = {
            "dataset_name": dataset_name,
            "x_file": "X_log1p.npy",
            "dtype": "float32",
            "shape": [int(self.n_obs), int(vocab_size)],
            "control_label": control_label,
            "dose_mode": dose_mode,
            "conditions": cond_triples,
            "splits": self.split_meta,
        }
        with (self.out_dir / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        with (self.out_dir / "condition_stats.json").open("w", encoding="utf-8") as f:
            json.dump({"condition_top_degs": top_degs}, f)
        return meta


def assign_unseen_perturbation_splits(
    obs_conditions: list[str],
    control_label: str,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> list[str]:
    """Assign strictly unseen target-gene ``train/val/test`` splits (controls split alongside)."""
    rng = np.random.default_rng(seed)
    perts = sorted({c for c in obs_conditions if c != control_label})
    perm_p = list(rng.permutation(perts))
    n_test = max(1, int(round(len(perm_p) * test_ratio))) if len(perm_p) >= 3 else 0
    n_val = max(1, int(round(len(perm_p) * val_ratio))) if len(perm_p) >= 3 else 0
    test_set = set(perm_p[:n_test])
    val_set = set(perm_p[n_test : n_test + n_val])

    # Split control cells cleanly across train / val / test in matching proportions.
    ctrl_indices = [i for i, c in enumerate(obs_conditions) if c == control_label]
    ctrl_perm = rng.permutation(ctrl_indices)
    n_c = len(ctrl_perm)
    c_test = int(round(n_c * max(0.05, test_ratio)))
    c_val = int(round(n_c * max(0.05, val_ratio)))
    ctrl_split: dict[int, str] = {}
    for pos, idx in enumerate(ctrl_perm):
        if pos < c_test:
            ctrl_split[int(idx)] = "test"
        elif pos < c_test + c_val:
            ctrl_split[int(idx)] = "val"
        else:
            ctrl_split[int(idx)] = "train"

    out: list[str] = []
    for idx, cond in enumerate(obs_conditions):
        if cond == control_label:
            out.append(ctrl_split[idx])
        elif cond in test_set:
            out.append("test")
        elif cond in val_set:
            out.append("val")
        else:
            out.append("train")
    return out


def preprocess_vcc_h1_csr(
    ds_cfg: dict[str, Any],
    vocab: GeneVocabulary,
    output_root: Path,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Preprocess sparse CSR ``VCC_25/H1/{train,validation,test}`` onto HGNC vocabulary."""
    raw_dir = Path(ds_cfg["raw_path"])
    ds_name = str(ds_cfg["name"])
    control_label = str(ds_cfg.get("control_label", "non-targeting"))
    chunk_size = int(ds_cfg.get("chunk_size", 16384))
    target_sum = float(ds_cfg.get("cp10k_target_sum", 1e4))

    split_files = [
        ("train", sorted((raw_dir / "train").glob("*.h5ad"))),
        ("val", sorted((raw_dir / "validation").glob("*.h5ad"))),
        ("test", sorted((raw_dir / "test").glob("*.h5ad"))),
    ]

    # Collect cell metadata across official split files first.
    obs_splits: list[str] = []
    obs_conds: list[str] = []
    file_spans: list[tuple[str, Path, int]] = []
    for sp_name, paths in split_files:
        for p in paths:
            with h5py.File(p, "r") as f:
                conds = _read_categorical_or_str(f["obs"], ds_cfg.get("condition_col", "target_gene"))
                n_obs = len(conds)
                obs_splits.extend([sp_name] * n_obs)
                obs_conds.extend(conds)
                file_spans.append((sp_name, p, n_obs))

    writer = ContiguousConditionMemmapWriter(
        out_dir=output_root / ds_name,
        n_obs=len(obs_conds),
        n_genes=vocab.size,
        obs_splits=obs_splits,
        obs_conditions=obs_conds,
    )

    for sp_name, h5_path, n_obs in file_spans:
        with h5py.File(h5_path, "r") as f:
            gene_syms = _decode_str_array(f["var"]["_index"][:])
            src_cols, dst_cols = vocab.build_column_mapping(gene_syms)
            x_grp = f["X"]
            indptr = x_grp["indptr"][:]
            n_vars = len(gene_syms)
            logger.info("%s (%s): streaming %d CSR cells (%d/%d mapped genes)", ds_name, sp_name, n_obs, len(dst_cols), vocab.size)
            for start in range(0, n_obs, chunk_size):
                end = min(n_obs, start + chunk_size)
                p0, p1 = int(indptr[start]), int(indptr[end])
                data = x_grp["data"][p0:p1]
                indices = x_grp["indices"][p0:p1]
                local_indptr = indptr[start : end + 1] - p0
                csr_chunk = sparse.csr_matrix((data, indices, local_indptr), shape=(end - start, n_vars), dtype=np.float32)
                # Library-size normalization over all measured features before vocabulary alignment.
                row_sums = np.asarray(csr_chunk.sum(axis=1)).ravel()
                inv_scale = np.float32(target_sum) / np.maximum(row_sums.astype(np.float32), np.float32(1.0))
                scaled = csr_chunk.multiply(inv_scale[:, None]).tocsr()
                scaled.data = np.log1p(scaled.data)
                aligned = align_csr_chunk_to_vocab(scaled, src_cols, dst_cols, vocab.size)
                writer.write_sequential_chunk(aligned)

    return writer.finalize(
        dataset_name=ds_name,
        context_map=str(ds_cfg.get("context", "H1")),
        dose_mode=str(ds_cfg.get("dose_mode", "knockdown")),
        control_label=control_label,
        vocab_size=vocab.size,
    )


def preprocess_kolf_dense_h5ad(
    ds_cfg: dict[str, Any],
    vocab: GeneVocabulary,
    output_root: Path,
    logger: logging.Logger,
    seed: int = 42,
) -> dict[str, Any]:
    """Preprocess dense ``Kolf_26`` ``.h5ad`` onto HGNC vocabulary with unseen-gene split."""
    h5_path = Path(ds_cfg["raw_path"])
    ds_name = str(ds_cfg["name"])
    control_label = str(ds_cfg.get("control_label", "non-targeting"))
    chunk_size = int(ds_cfg.get("chunk_size", 8192))
    target_sum = float(ds_cfg.get("cp10k_target_sum", 1e4))

    with h5py.File(h5_path, "r") as f:
        gene_syms = _decode_str_array(f["var"]["_index"][:])
        obs_conds = _read_categorical_or_str(f["obs"], ds_cfg.get("condition_col", "gene_target"))
        x_dset = f["X"]
        n_obs, _ = x_dset.shape
        src_cols, dst_cols = vocab.build_column_mapping(gene_syms)
        obs_splits = assign_unseen_perturbation_splits(obs_conds, control_label=control_label, seed=seed)

        writer = ContiguousConditionMemmapWriter(
            out_dir=output_root / ds_name,
            n_obs=n_obs,
            n_genes=vocab.size,
            obs_splits=obs_splits,
            obs_conditions=obs_conds,
        )
        logger.info("%s: streaming %d dense cells (%d/%d mapped genes)", ds_name, n_obs, len(dst_cols), vocab.size)
        for start in range(0, n_obs, chunk_size):
            end = min(n_obs, start + chunk_size)
            raw_chunk = x_dset[start:end]
            norm_chunk = cp10k_log1p(raw_chunk, target_sum=target_sum)
            aligned = align_dense_chunk_to_vocab(norm_chunk, src_cols, dst_cols, vocab.size)
            writer.write_sequential_chunk(aligned)

    return writer.finalize(
        dataset_name=ds_name,
        context_map=str(ds_cfg.get("context", "KOLF2.1J")),
        dose_mode=str(ds_cfg.get("dose_mode", "knockdown")),
        control_label=control_label,
        vocab_size=vocab.size,
    )


def preprocess_norman19_mtx(
    ds_cfg: dict[str, Any],
    vocab: GeneVocabulary,
    output_root: Path,
    logger: logging.Logger,
    seed: int = 42,
) -> dict[str, Any]:
    """Preprocess ``Norman_19`` 10x MTX, filtering single-gene CRISPRa & NegCtrl."""
    raw_dir = Path(ds_cfg["raw_path"])
    ds_name = str(ds_cfg["name"])
    control_label = str(ds_cfg.get("control_label", "NegCtrl"))
    chunk_size = int(ds_cfg.get("chunk_size", 8192))
    target_sum = float(ds_cfg.get("cp10k_target_sum", 1e4))

    genes_path = raw_dir / "GSE133344_filtered_genes.tsv.gz"
    barcodes_path = raw_dir / "GSE133344_filtered_barcodes.tsv.gz"
    ident_path = raw_dir / "GSE133344_filtered_cell_identities.csv.gz"
    mtx_path = raw_dir / "GSE133344_filtered_matrix.mtx.gz"

    with gzip.open(genes_path, "rt", encoding="utf-8") as f:
        gene_syms = [line.strip().split("\t")[1] if "\t" in line else line.strip() for line in f if line.strip()]
    with gzip.open(barcodes_path, "rt", encoding="utf-8") as f:
        barcodes = [line.strip() for line in f if line.strip()]

    bc_to_cond: dict[str, str] = {}
    with gzip.open(ident_path, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            bc = row["cell_barcode"].strip()
            guide = row["guide_identity"].strip()
            if "__" in guide:
                p1, p2 = guide.split("__", 1)
                g1 = p1.split("_")[0]
                g2 = p2.split("_")[0]
                if "NegCtrl" in p1 and "NegCtrl" in p2:
                    bc_to_cond[bc] = control_label
                elif "NegCtrl" in p1:
                    bc_to_cond[bc] = g2
                elif "NegCtrl" in p2 or g1 == g2:
                    bc_to_cond[bc] = g1
                # Skip combinatorial two-gene perturbations per Section 5.1 single-gene scope.

    keep_indices: list[int] = []
    keep_conds: list[str] = []
    for idx, bc in enumerate(barcodes):
        if bc in bc_to_cond:
            keep_indices.append(idx)
            keep_conds.append(bc_to_cond[bc])

    with gzip.open(mtx_path, "rb") as f:
        mat_coo = scipy_io.mmread(f).tocsc()
    cell_csr = mat_coo.T.tocsr()[np.asarray(keep_indices, dtype=np.int64)]

    src_cols, dst_cols = vocab.build_column_mapping(gene_syms)
    obs_splits = assign_unseen_perturbation_splits(keep_conds, control_label=control_label, seed=seed)

    writer = ContiguousConditionMemmapWriter(
        out_dir=output_root / ds_name,
        n_obs=len(keep_conds),
        n_genes=vocab.size,
        obs_splits=obs_splits,
        obs_conditions=keep_conds,
    )
    logger.info("%s: streaming %d single-gene CRISPRa cells (%d/%d mapped genes)", ds_name, len(keep_conds), len(dst_cols), vocab.size)
    n_obs = cell_csr.shape[0]
    for start in range(0, n_obs, chunk_size):
        end = min(n_obs, start + chunk_size)
        sub = cell_csr[start:end].toarray().astype(np.float32)
        norm_chunk = cp10k_log1p(sub, target_sum=target_sum)
        aligned = align_dense_chunk_to_vocab(norm_chunk, src_cols, dst_cols, vocab.size)
        writer.write_sequential_chunk(aligned)

    return writer.finalize(
        dataset_name=ds_name,
        context_map=str(ds_cfg.get("context", "K562")),
        dose_mode=str(ds_cfg.get("dose_mode", "overexpression")),
        control_label=control_label,
        vocab_size=vocab.size,
    )


def preprocess_frangieh_citeseq(
    ds_cfg: dict[str, Any],
    vocab: GeneVocabulary,
    output_root: Path,
    logger: logging.Logger,
    seed: int = 42,
) -> dict[str, Any]:
    """Preprocess ``Frangieh_21`` Perturb-CITE-seq (MOI==1, invert log-CPM -> CP10K+log1p)."""
    raw_dir = Path(ds_cfg["raw_path"])
    ds_name = str(ds_cfg["name"])
    control_label = str(ds_cfg.get("control_label", "Control_KO"))
    target_sum = float(ds_cfg.get("cp10k_target_sum", 1e4))

    cell_meta: dict[str, tuple[str, str, float]] = {}
    with (raw_dir / "metadata/RNA_metadata.csv").open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("MOI") != "1":
                continue
            cid = row["NAME"].strip()
            sgrna = row.get("sgRNA", "").strip()
            cond_ctx = row.get("condition", "Control").strip()
            umi = float(row.get("UMI_count", "0") or "0")
            if umi <= 0:
                continue
            if sgrna in ("NO_SITE", "ONE_NON-GENE_SITE") or "NON-GENE" in sgrna:
                target_gene = control_label
            else:
                target_gene = sgrna.split("_")[0]
            cell_meta[cid] = (target_gene, cond_ctx, umi)

    expr_files = sorted((raw_dir / "expression").glob("RNA_expression_subset*.csv.gz"))
    rows_buf: list[np.ndarray] = []
    obs_conds: list[str] = []
    obs_ctx: dict[str, str] = {}

    for csv_gz in expr_files:
        with gzip.open(csv_gz, "rt", encoding="utf-8") as f:
            header = next(f).strip().split(",")
            col_cells = header[1:]
            keep_col_pos = [i for i, cid in enumerate(col_cells) if cid in cell_meta]
            if not keep_col_pos:
                continue
            keep_cids = [col_cells[i] for i in keep_col_pos]
            gene_names: list[str] = []
            mat_cols: list[np.ndarray] = []
            keep_arr = np.asarray(keep_col_pos, dtype=np.int64)
            for line in f:
                parts = line.rstrip("\n").split(",")
                gene_names.append(parts[0])
                vals = np.asarray([float(parts[i + 1]) for i in keep_arr], dtype=np.float32)
                mat_cols.append(vals)

        # Shape: (n_genes, n_cells_kept) -> (n_cells_kept, n_genes)
        mat = np.stack(mat_cols, axis=1)
        umis = np.asarray([cell_meta[cid][2] for cid in keep_cids], dtype=np.float32)[:, None]
        # Invert ln(CPM + 1) back to raw UMI counts, then run canonical CP10K + log1p.
        raw_counts = np.expm1(mat) * (umis / np.float32(1e6))
        norm_mat = cp10k_log1p(raw_counts, target_sum=target_sum)
        src_cols, dst_cols = vocab.build_column_mapping(gene_names)
        aligned = align_dense_chunk_to_vocab(norm_mat, src_cols, dst_cols, vocab.size)
        rows_buf.append(aligned)
        for cid in keep_cids:
            tg, ctx, _ = cell_meta[cid]
            # Encode compound condition name when multiple contexts exist so splits separate contexts cleanly.
            full_cond = tg if tg == control_label else f"{tg}@{ctx}"
            obs_conds.append(full_cond)
            obs_ctx[full_cond] = f"Melanoma_{ctx}"

    full_aligned = np.concatenate(rows_buf, axis=0)
    obs_splits = assign_unseen_perturbation_splits(obs_conds, control_label=control_label, seed=seed)
    writer = ContiguousConditionMemmapWriter(
        out_dir=output_root / ds_name,
        n_obs=len(obs_conds),
        n_genes=vocab.size,
        obs_splits=obs_splits,
        obs_conditions=obs_conds,
    )
    writer.write_sequential_chunk(full_aligned)
    logger.info("%s: processed %d MOI==1 cells across melanoma contexts", ds_name, len(obs_conds))
    meta = writer.finalize(
        dataset_name=ds_name,
        context_map=obs_ctx,
        dose_mode=str(ds_cfg.get("dose_mode", "knockout")),
        control_label=control_label,
        vocab_size=vocab.size,
    )
    # Restore clean identity names (strip @context suffix from condition_triples["identity"]).
    for cond_key, info in meta["conditions"].items():
        if "@" in cond_key and cond_key != control_label:
            info["identity"] = cond_key.split("@", 1)[0]
    with (output_root / ds_name / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def preprocess_xatlas_parquet(
    ds_cfg: dict[str, Any],
    vocab: GeneVocabulary,
    output_root: Path,
    logger: logging.Logger,
    seed: int = 42,
) -> dict[str, Any]:
    """Stream ``XAtlas_25`` ``.parquet`` batches onto HGNC vocabulary."""
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError as exc:
        raise ImportError("pyarrow is required to preprocess XAtlas_25 .parquet files") from exc

    raw_dir = Path(ds_cfg["raw_path"])
    ds_name = str(ds_cfg["name"])
    control_label = str(ds_cfg.get("control_label", "Non-Targeting"))
    pattern = str(ds_cfg.get("file_glob", "*.parquet"))
    target_sum = float(ds_cfg.get("cp10k_target_sum", 1e4))
    max_files = ds_cfg.get("max_files")

    files = sorted((raw_dir / "data").glob(pattern))
    if max_files is not None:
        files = files[: int(max_files)]
    if not files:
        raise FileNotFoundError(f"No parquet files matched {pattern!r} under {raw_dir / 'data'}")

    # First pass over parquet metadata/gene_target column to size output memmap.
    target_col = str(ds_cfg.get("condition_col", "gene_target"))
    obs_conds: list[str] = []
    file_counts: list[int] = []
    gene_cols: list[str] | None = None
    for pf in files:
        table = pq.read_table(pf, columns=[target_col])
        col_vals = [str(v) for v in table[target_col].to_pylist()]
        obs_conds.extend(col_vals)
        file_counts.append(len(col_vals))
        if gene_cols is None:
            schema_names = pq.read_schema(pf).names
            meta_skip = {target_col, "cell_barcode", "sample", "batch", "cell_line", "pass_filter"}
            gene_cols = [c for c in schema_names if c not in meta_skip]

    assert gene_cols is not None
    src_cols, dst_cols = vocab.build_column_mapping(gene_cols)
    obs_splits = assign_unseen_perturbation_splits(obs_conds, control_label=control_label, seed=seed)
    writer = ContiguousConditionMemmapWriter(
        out_dir=output_root / ds_name,
        n_obs=len(obs_conds),
        n_genes=vocab.size,
        obs_splits=obs_splits,
        obs_conditions=obs_conds,
    )
    logger.info("%s: streaming %d parquet files (%d cells, %d/%d genes)", ds_name, len(files), len(obs_conds), len(dst_cols), vocab.size)
    for pf in files:
        tbl = pq.read_table(pf, columns=gene_cols)
        mat = np.column_stack([tbl[c].to_numpy(zero_copy_only=False) for c in gene_cols]).astype(np.float32)
        norm_mat = cp10k_log1p(mat, target_sum=target_sum)
        aligned = align_dense_chunk_to_vocab(norm_mat, src_cols, dst_cols, vocab.size)
        writer.write_sequential_chunk(aligned)

    return writer.finalize(
        dataset_name=ds_name,
        context_map=str(ds_cfg.get("context", "HCT116")),
        dose_mode=str(ds_cfg.get("dose_mode", "knockdown")),
        control_label=control_label,
        vocab_size=vocab.size,
    )


def preprocess_scp_fm_datasets(cfg: dict[str, Any], logger: logging.Logger) -> dict[str, Any]:
    """Run standardized 19,881-gene SCP-FM preprocessing across configured native datasets."""
    pp_cfg = cfg["preprocess"]
    vocab = GeneVocabulary.load(pp_cfg["vocab_path"])
    output_root = Path(pp_cfg["output_root"])
    seed = int(cfg.get("seed", 42))

    dispatch = {
        "vcc_h1_h5ad_csr": lambda d: preprocess_vcc_h1_csr(d, vocab, output_root, logger),
        "kolf_h5ad_dense": lambda d: preprocess_kolf_dense_h5ad(d, vocab, output_root, logger, seed=seed),
        "norman_10x_mtx": lambda d: preprocess_norman19_mtx(d, vocab, output_root, logger, seed=seed),
        "frangieh_citeseq_csv": lambda d: preprocess_frangieh_citeseq(d, vocab, output_root, logger, seed=seed),
        "xatlas_parquet": lambda d: preprocess_xatlas_parquet(d, vocab, output_root, logger, seed=seed),
    }

    summary: dict[str, Any] = {"vocab_size": vocab.size, "datasets": {}}
    for ds_cfg in pp_cfg["datasets"]:
        fmt = str(ds_cfg["format"])
        if fmt not in dispatch:
            raise ValueError(f"Unsupported SCP-FM dataset format: {fmt!r}")
        meta = dispatch[fmt](ds_cfg)
        summary["datasets"][ds_cfg["name"]] = {
            "shape": meta["shape"],
            "n_conditions": len(meta["conditions"]),
            "split_counts": {
                sp: sum(info["count"] for info in conds.values())
                for sp, conds in meta["splits"].items()
            },
        }
    return summary
