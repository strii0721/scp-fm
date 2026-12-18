"""Memory-mapped datasets for multi-dataset Pop-FM population training and baselines."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class DatasetHandle:
    """Opened memory-mapped dataset handle and split slice index."""

    name: str
    root: Path
    mmap_x: np.ndarray
    meta: dict[str, Any]
    stats: dict[str, Any]


def load_dataset_handles(processed_root: str | Path, dataset_names: list[str]) -> list[DatasetHandle]:
    """Open processed memmap arrays and metadata for all configured datasets."""
    root_path = Path(processed_root)
    handles: list[DatasetHandle] = []
    for name in dataset_names:
        ds_dir = root_path / name
        with (ds_dir / "metadata.json").open("r", encoding="utf-8") as f:
            meta = json.load(f)
        with (ds_dir / "condition_stats.json").open("r", encoding="utf-8") as f:
            stats = json.load(f)
        mmap_x = np.load(ds_dir / meta["x_file"], mmap_mode="r")
        handles.append(DatasetHandle(name=name, root=ds_dir, mmap_x=mmap_x, meta=meta, stats=stats))
    return handles


class PopulationSetSampler:
    """Yield batches of disjoint population pairs ``(X_a, X_b)`` from random conditions.

    Each yielded mini-batch shares a single cell count ``N_batch`` drawn cleanly from
    ``[n_min, n_max]``, filtering to conditions whose split slice contains at least
    ``2 * N_batch`` cells so every pair ``(X_a, X_b)`` is strictly disjoint and sampled
    without replacement.
    """

    def __init__(
        self,
        handles: list[DatasetHandle],
        split: str = "train",
        n_min: int = 32,
        n_max: int = 256,
        batch_size: int = 16,
        steps_per_epoch: int = 250,
        seed: int = 42,
    ) -> None:
        self.handles = handles
        self.split = split
        self.n_min = int(n_min)
        self.n_max = int(n_max)
        self.batch_size = int(batch_size)
        self.steps_per_epoch = int(steps_per_epoch)
        self.rng = np.random.default_rng(seed)

        self.entries: list[tuple[int, str, int, int, int]] = []
        for ds_idx, h in enumerate(handles):
            split_dict = h.meta["splits"].get(split, {})
            for cond, sl in split_dict.items():
                count = int(sl["count"])
                if count >= 2 * self.n_min:
                    self.entries.append((ds_idx, cond, int(sl["start"]), int(sl["end"]), count))
        if not self.entries:
            raise RuntimeError(
                f"No conditions in split={split!r} have >= {2 * self.n_min} cells for disjoint pairing"
            )
        self.max_possible_n = max(c // 2 for _, _, _, _, c in self.entries)

    def __len__(self) -> int:
        return self.steps_per_epoch

    def sample_batch(self, n_cells: int | None = None) -> tuple[torch.Tensor, torch.Tensor, list[tuple[str, str]]]:
        """Draw one batch of disjoint population pairs of shape ``(B, N, G)``."""
        upper = min(self.n_max, self.max_possible_n)
        if n_cells is None:
            if upper <= self.n_min:
                n_cur = self.n_min
            else:
                n_cur = int(self.rng.integers(self.n_min, upper + 1))
        else:
            n_cur = int(n_cells)

        eligible = [e for e in self.entries if e[4] >= 2 * n_cur]
        if not eligible:
            # Fall back to largest feasible N when a fixed n_cells exceeds every condition's 2N budget.
            n_cur = max(1, min(n_cur, self.max_possible_n))
            eligible = [e for e in self.entries if e[4] >= 2 * n_cur]

        n_genes = self.handles[0].mmap_x.shape[1]
        x_a = np.empty((self.batch_size, n_cur, n_genes), dtype=np.float32)
        x_b = np.empty((self.batch_size, n_cur, n_genes), dtype=np.float32)
        meta_tags: list[tuple[str, str]] = []

        chosen = self.rng.integers(0, len(eligible), size=self.batch_size)
        for b, entry_idx in enumerate(chosen):
            ds_idx, cond, start, _, count = eligible[int(entry_idx)]
            local_idx = self.rng.choice(count, size=2 * n_cur, replace=False) + start
            x_a[b] = self.handles[ds_idx].mmap_x[local_idx[:n_cur]]
            x_b[b] = self.handles[ds_idx].mmap_x[local_idx[n_cur:]]
            meta_tags.append((self.handles[ds_idx].name, cond))

        return torch.from_numpy(x_a), torch.from_numpy(x_b), meta_tags


class SingleCellDataset(Dataset):
    """Single-cell view across all datasets for Baseline 2 (1-to-1 single-cell AE)."""

    def __init__(self, handles: list[DatasetHandle], split: str = "train") -> None:
        self.handles = handles
        self.spans: list[tuple[int, int, int, int]] = []
        total = 0
        for ds_idx, h in enumerate(handles):
            for sl in h.meta["splits"].get(split, {}).values():
                cnt = int(sl["count"])
                if cnt > 0:
                    self.spans.append((total, total + cnt, ds_idx, int(sl["start"])))
                    total += cnt
        if total == 0:
            raise RuntimeError(f"Empty SingleCellDataset for split={split!r}")
        self.total = total
        self._ends = np.asarray([sp[1] for sp in self.spans], dtype=np.int64)

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, index: int) -> torch.Tensor:
        span_idx = int(np.searchsorted(self._ends, index, side="right"))
        g_start, _, ds_idx, local_start = self.spans[span_idx]
        row = local_start + (index - g_start)
        arr = np.array(self.handles[ds_idx].mmap_x[row], dtype=np.float32, copy=True)
        return torch.from_numpy(arr)
