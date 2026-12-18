"""Numerical normalization transforms for single-cell UMI count matrices."""

from __future__ import annotations

import numpy as np


def cp10k_log1p(counts: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    """Normalize raw UMI counts to counts-per-10k across all genes followed by log1p.

    Cells with zero total counts are clamped with a denominator of 1.0 to avoid NaN/Inf.
    """
    counts_f32 = np.asarray(counts, dtype=np.float32)
    row_sum = counts_f32.sum(axis=1, keepdims=True)
    scale = np.float32(target_sum) / np.maximum(row_sum, np.float32(1.0))
    return np.log1p(counts_f32 * scale, dtype=np.float32)
