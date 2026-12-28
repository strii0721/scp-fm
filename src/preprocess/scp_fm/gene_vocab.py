"""Standardized human protein-coding HGNC vocabulary & gene expression alignment utilities."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy import sparse


@dataclass
class GeneVocabulary:
    """Ordered human protein-coding gene vocabulary with HGNC alias normalization."""

    symbols: list[str]
    alias_to_symbol: dict[str, str]
    source: str = "hgnc_protein_coding"

    def __post_init__(self) -> None:
        self.symbol_to_idx: dict[str, int] = {sym: idx for idx, sym in enumerate(self.symbols)}

    @property
    def size(self) -> int:
        return len(self.symbols)

    def resolve(self, raw_symbol: str) -> str | None:
        """Map a raw symbol (or HGNC alias/previous symbol) to its canonical vocabulary symbol."""
        clean = str(raw_symbol).strip()
        if not clean:
            return None
        if clean in self.symbol_to_idx:
            return clean
        mapped = self.alias_to_symbol.get(clean)
        if mapped is not None and mapped in self.symbol_to_idx:
            return mapped
        upper = clean.upper()
        if upper in self.symbol_to_idx:
            return upper
        mapped_up = self.alias_to_symbol.get(upper)
        if mapped_up is not None and mapped_up in self.symbol_to_idx:
            return mapped_up
        return None

    def resolve_index(self, raw_symbol: str) -> int:
        """Resolve symbol to vocabulary index, or ``-1`` if absent."""
        canon = self.resolve(raw_symbol)
        return -1 if canon is None else self.symbol_to_idx[canon]

    def build_column_mapping(self, source_symbols: Iterable[str]) -> tuple[np.ndarray, np.ndarray]:
        """Compute ``(src_cols, dst_cols)`` matching source gene columns into ``self.symbols``.

        When multiple source aliases map to the same canonical symbol, the first occurrence
        is kept to ensure deterministic 1-to-1 projection.
        """
        src_cols: list[int] = []
        dst_cols: list[int] = []
        used_dst: set[int] = set()
        for src_idx, sym in enumerate(source_symbols):
            dst_idx = self.resolve_index(sym)
            if dst_idx >= 0 and dst_idx not in used_dst:
                used_dst.add(dst_idx)
                src_cols.append(src_idx)
                dst_cols.append(dst_idx)
        return np.asarray(src_cols, dtype=np.int64), np.asarray(dst_cols, dtype=np.int64)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source": self.source,
            "n_genes": len(self.symbols),
            "symbols": self.symbols,
            "alias_to_symbol": self.alias_to_symbol,
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "GeneVocabulary":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            symbols=list(payload["symbols"]),
            alias_to_symbol=dict(payload.get("alias_to_symbol", {})),
            source=str(payload.get("source", "hgnc_protein_coding")),
        )


def _split_pipe_field(raw: str) -> list[str]:
    if not raw:
        return []
    return [tok.strip().strip('"') for tok in raw.split("|") if tok.strip().strip('"')]


def build_vocab_from_hgnc_tsv(
    hgnc_tsv_path: str | Path,
    extra_symbols: Iterable[str] = (),
    target_size: int | None = None,
) -> GeneVocabulary:
    """Build canonical protein-coding ``GeneVocabulary`` from official HGNC TSV dump.

    Extracts ``symbol``, ``alias_symbol``, and ``prev_symbol`` without allowing alias keys to
    overwrite canonical approved symbols.
    """
    approved: list[str] = []
    approved_set: set[str] = set()
    candidates: dict[str, str] = {}

    with Path(hgnc_tsv_path).open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            sym = (row.get("symbol") or "").strip()
            if not sym or sym in approved_set:
                continue
            approved.append(sym)
            approved_set.add(sym)
            for col in ("alias_symbol", "prev_symbol"):
                for alias in _split_pipe_field(row.get(col) or ""):
                    if alias not in candidates:
                        candidates[alias] = sym

    for extra in extra_symbols:
        clean = str(extra).strip()
        if clean and clean not in approved_set and clean not in candidates:
            approved.append(clean)
            approved_set.add(clean)

    if target_size is not None and len(approved) > target_size:
        approved = approved[:target_size]
        approved_set = set(approved)

    alias_to_symbol = {
        k: v for k, v in candidates.items() if k not in approved_set and v in approved_set
    }
    return GeneVocabulary(symbols=approved, alias_to_symbol=alias_to_symbol, source="hgnc_protein_coding")


def align_dense_chunk_to_vocab(
    chunk: np.ndarray,
    src_cols: np.ndarray,
    dst_cols: np.ndarray,
    vocab_size: int,
) -> np.ndarray:
    """Project a dense ``(B, G_src)`` chunk into canonical ``(B, vocab_size)`` float32 matrix."""
    out = np.zeros((chunk.shape[0], vocab_size), dtype=np.float32)
    out[:, dst_cols] = np.asarray(chunk[:, src_cols], dtype=np.float32)
    return out


def align_csr_chunk_to_vocab(
    csr_mat: sparse.csr_matrix,
    src_cols: np.ndarray,
    dst_cols: np.ndarray,
    vocab_size: int,
) -> np.ndarray:
    """Project a sparse CSR ``(B, G_src)`` slice into dense ``(B, vocab_size)`` float32 matrix."""
    out = np.zeros((csr_mat.shape[0], vocab_size), dtype=np.float32)
    sub = csr_mat[:, src_cols].toarray()
    out[:, dst_cols] = np.asarray(sub, dtype=np.float32)
    return out
