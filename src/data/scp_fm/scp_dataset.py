"""Condition-grouped population pair sampler for Stage-2 SC-FM training & evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.preprocess.scp_fm.gene_vocab import GeneVocabulary


@dataclass
class FormalDatasetHandle:
    """Opened Stage-2 formal dataset handle with perturbation condition triples."""

    name: str
    root: Path
    mmap_x: np.ndarray
    meta: dict[str, Any]
    stats: dict[str, Any]


def load_formal_dataset_handles(processed_root: str | Path, dataset_names: list[str]) -> list[FormalDatasetHandle]:
    root = Path(processed_root)
    handles: list[FormalDatasetHandle] = []
    for name in dataset_names:
        ds_dir = root / name
        meta = json.loads((ds_dir / "metadata.json").read_text(encoding="utf-8"))
        stats = json.loads((ds_dir / "condition_stats.json").read_text(encoding="utf-8"))
        mmap_x = np.load(ds_dir / meta["x_file"], mmap_mode="r")
        handles.append(FormalDatasetHandle(name=name, root=ds_dir, mmap_x=mmap_x, meta=meta, stats=stats))
    return handles


class ConditionGroupedPopulationSampler:
    """Yield condition-grouped control/perturbed population pairs ``(X_0, X_1)`` for SC-FM.

    Each mini-batch picks ``b_cond`` perturbation conditions and draws ``k_pop`` independent
    population subsets of size ``n_cells`` from both the same dataset's control pool and the
    target perturbed condition, returning flat ``(B_cond * K_pop, N, G)`` tensors alongside
    ``(target_gene_idx, dose_mode_idx, dose_value, context_idx)`` condition triples.
    """

    def __init__(
        self,
        handles: list[FormalDatasetHandle],
        vocab: GeneVocabulary,
        context_to_idx: dict[str, int] | None = None,
        split: str = "train",
        n_min: int = 32,
        n_max: int = 128,
        b_cond: int = 4,
        k_pop: int = 4,
        steps_per_epoch: int = 250,
        seed: int = 42,
    ) -> None:
        self.handles = handles
        self.vocab = vocab
        self.split = split
        self.n_min = int(n_min)
        self.n_max = int(n_max)
        self.b_cond = int(b_cond)
        self.k_pop = int(k_pop)
        self.steps_per_epoch = int(steps_per_epoch)
        self.rng = np.random.default_rng(seed)

        if context_to_idx is None:
            ctxs = sorted({info["context"] for h in handles for info in h.meta["conditions"].values()})
            self.context_to_idx = {ctx: i for i, ctx in enumerate(ctxs)}
        else:
            self.context_to_idx = dict(context_to_idx)
        self.unk_context_idx = len(self.context_to_idx)

        self.entries: list[dict[str, Any]] = []
        for ds_idx, h in enumerate(handles):
            ctrl_label = h.meta["control_label"]
            ctrl_slices = h.meta["splits"].get(split, {})
            if ctrl_label not in ctrl_slices:
                continue
            ctrl_sl = ctrl_slices[ctrl_label]
            for cond, p_sl in ctrl_slices.items():
                if cond == ctrl_label or int(p_sl["count"]) < max(4, self.n_min // 2):
                    continue
                triple = h.meta["conditions"][cond]
                gene_idx = vocab.resolve_index(triple["identity"])
                if gene_idx < 0:
                    continue
                ctx_name = triple["context"]
                ctx_idx = self.context_to_idx.get(ctx_name, self.unk_context_idx)
                self.entries.append(
                    {
                        "ds_idx": ds_idx,
                        "cond": cond,
                        "ctrl_start": int(ctrl_sl["start"]),
                        "ctrl_count": int(ctrl_sl["count"]),
                        "pert_start": int(p_sl["start"]),
                        "pert_count": int(p_sl["count"]),
                        "gene_idx": gene_idx,
                        "dose_mode_idx": int(triple["dose_mode_idx"]),
                        "dose_value": float(triple.get("dose_value", 1.0)),
                        "context_idx": int(ctx_idx),
                    }
                )
        if not self.entries:
            raise RuntimeError(f"No valid perturbation conditions found for split={split!r}")

    def __len__(self) -> int:
        return self.steps_per_epoch

    def sample_batch(self, n_cells: int | None = None) -> dict[str, torch.Tensor]:
        n_cur = int(self.rng.integers(self.n_min, self.n_max + 1)) if n_cells is None else int(n_cells)
        g_dim = self.handles[0].mmap_x.shape[1]
        total_b = self.b_cond * self.k_pop

        x_ctrl = np.empty((total_b, n_cur, g_dim), dtype=np.float32)
        x_pert = np.empty((total_b, n_cur, g_dim), dtype=np.float32)
        gene_idx_arr = np.empty((total_b,), dtype=np.int64)
        dose_mode_arr = np.empty((total_b,), dtype=np.int64)
        dose_val_arr = np.empty((total_b,), dtype=np.float32)
        ctx_idx_arr = np.empty((total_b,), dtype=np.int64)

        chosen = self.rng.integers(0, len(self.entries), size=self.b_cond)
        row = 0
        for e_i in chosen:
            entry = self.entries[int(e_i)]
            h = self.handles[entry["ds_idx"]]
            c_n = entry["ctrl_count"]
            p_n = entry["pert_count"]
            for _ in range(self.k_pop):
                c_idx = self.rng.choice(c_n, size=n_cur, replace=c_n < n_cur) + entry["ctrl_start"]
                p_idx = self.rng.choice(p_n, size=n_cur, replace=p_n < n_cur) + entry["pert_start"]
                x_ctrl[row] = h.mmap_x[c_idx]
                x_pert[row] = h.mmap_x[p_idx]
                gene_idx_arr[row] = entry["gene_idx"]
                dose_mode_arr[row] = entry["dose_mode_idx"]
                dose_val_arr[row] = entry["dose_value"]
                ctx_idx_arr[row] = entry["context_idx"]
                row += 1

        return {
            "x_ctrl": torch.from_numpy(x_ctrl),
            "x_pert": torch.from_numpy(x_pert),
            "target_gene_idx": torch.from_numpy(gene_idx_arr),
            "dose_mode_idx": torch.from_numpy(dose_mode_arr),
            "dose_value": torch.from_numpy(dose_val_arr),
            "context_idx": torch.from_numpy(ctx_idx_arr),
        }
