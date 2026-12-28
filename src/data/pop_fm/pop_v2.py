"""Disjoint training pairs and fold-specific statistics for the second Pop-FM series."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.preprocess.pop_fm.cache import code_id, digest, exclusive, shared_root
from src.utils.io import atomic_torch_save


def training_pair(pool, limit, rng):
    count = min(limit, len(pool) // 2)
    if count < 2:
        raise ValueError("Both training populations require at least two cells")
    return rng.choice(pool, size=2 * count, replace=False).reshape(2, count)


def paired_batch(data, size, rng):
    """Zero-pad variable lengths. The lengths also mask input pooling and target ranks."""
    out = np.zeros((size, 2, data.cells, data.gene_dim), dtype=np.float32)
    lines = np.empty(size, dtype=np.int64)
    lengths = np.empty(size, dtype=np.int64)
    for i in range(size):
        lines[i] = rng.integers(len(data.lines))
        line = data.lines[lines[i]]
        pair = training_pair(line.train[rng.integers(len(line.train))], data.cells, rng)
        lengths[i] = pair.shape[1]
        out[i, :, : pair.shape[1]] = line.x[pair]
    return out, lengths, lines


def _positive_knots(x, segments):
    """Positive quantiles initialized from training rows. The same prior serves all arms."""
    # Select quantiles by sorting each gene separately. Avoid numpy nanquantile's
    # per-column Python loop and do not use zero as a positive observation.
    knots = []
    for start in range(0, x.shape[1], 256):
        vals = x[:, start : start + 256].T.copy()
        vals[vals <= 0] = np.inf
        vals.sort(axis=1)
        counts = np.isfinite(vals).sum(1)
        p = np.arange(1, segments + 1, dtype=float) / segments
        p[-1] = 1 - 0.2 / segments
        idx = np.maximum(0, np.rint((counts[:, None] - 1) * p)).astype(np.int64)
        q = np.take_along_axis(vals, idx, axis=1)
        q[counts == 0] = 1
        knots.append(q)
    return np.concatenate(knots)


@torch.no_grad()
def fold_features(data, cfg, device):
    """Average within-condition sample covariances, giving each line equal weight."""
    g, lines = data.gene_dim, len(data.lines)
    k, n_top = cfg["projection_dim"], cfg["selected_genes"]
    if not 1 <= k <= g or not 1 <= n_top <= g:
        raise ValueError("Invalid training feature dimensions")
    covariance = torch.zeros((g, g), device=device)
    means, fractions, knots, variances, pcs = [], [], [], [], []
    for j, line in enumerate(data.lines):
        with np.load(line.stats_path) as arrays:
            means.append(arrays["mean"])
            variances.append(arrays["variance"])
            pcs.append(arrays["components"])
        counts = torch.zeros(g, device=device)
        train_ids = np.concatenate(line.train)
        # Pool small groups into matrix multiplications without crossing their boundaries.
        chunks, rows = [], 0
        for i, pool in enumerate(line.train):
            if len(pool) < 2:
                raise ValueError("No within-condition covariance for one cell")
            chunks.append(pool)
            rows += len(pool)
            if rows < 4096 and i + 1 < len(line.train):
                continue
            lengths = torch.tensor([len(p) for p in chunks], device=device)
            groups = torch.repeat_interleave(
                torch.arange(len(chunks), device=device), lengths, output_size=rows
            )
            x = torch.from_numpy(line.x[np.concatenate(chunks)]).to(device)
            counts.add_((x > 0).sum(0))
            centre = x.new_zeros((len(chunks), g)).index_add_(0, groups, x) / lengths[:, None]
            scale = ((lengths - 1) * (lines * len(line.train))).float().rsqrt()
            x = (x - centre[groups]) * scale[groups, None]
            covariance.addmm_(x.T, x)
            rows, chunks = 0, []
        fractions.append((counts / len(train_ids)).cpu().numpy())
        rng = np.random.default_rng([data.case_index, j, 817])
        subset = rng.choice(train_ids, size=min(len(train_ids), cfg["prior_cells"]), replace=False)
        knots.append(_positive_knots(line.x[subset], cfg["quantile_segments"]))
    # Every arm uses the same directions, selected genes and marginal priors.
    # Cache the signs too, so different workers never choose different orientations.
    values, vectors = torch.linalg.eigh(covariance)
    basis = vectors[:, -k:].flip(1).contiguous()
    signs = basis[basis.abs().argmax(0), torch.arange(k, device=device)].sign()
    basis = basis * signs / values[-k:].flip(0).clamp_min(1e-6).sqrt()
    order = np.argsort(-np.stack(variances), kind="stable")
    ranks = np.argsort(order, axis=1)
    selected = np.argsort(ranks.min(0), kind="stable")[:n_top]
    result = {
        name: torch.from_numpy(np.stack(items).astype(np.float32))
        for name, items in (
            ("means", means),
            ("variances", variances),
            ("positive", fractions),
            ("knots", knots),
            ("components", pcs),
        )
    }
    result.update(basis=basis.cpu(), selected=torch.from_numpy(selected.copy()))
    if any(not torch.isfinite(t).all() for t in result.values()):
        raise ValueError("Non-finite training feature")
    return result


def training_features(data, cfg, device):
    """Use only the same fold in the same data manifest. Save features inside each checkpoint too."""
    key = digest([data.data_id, data.case_index, cfg["model"], code_id("data/pop_fm/pop_v2.py")])
    root = shared_root(cfg) / "features" / key
    target = Path(root, "train.pt")
    with exclusive(root / ".lock"):
        if not target.exists():
            print(f"Fitting within-condition projections for {data.case}", flush=True)
            atomic_torch_save(fold_features(data, cfg["model"], device), target)
        return torch.load(target, weights_only=True, map_location="cpu")
