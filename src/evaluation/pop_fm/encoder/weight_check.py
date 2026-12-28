"""Diagnostic of differential weighting. No thresholds are fit from these data."""

import math

import numpy as np
import torch

from src.nn.pop_fm.alpha.encoder_study import build_encoder
from src.review.epsilon.shared import read, rows, save, sha, tag

from .archive import ARCHIVED_METHOD, checked_source
from .distances import identity, save_arrays
from .reference import plans


def relative_weight_sd(weights):
    """For each population, compare the centers' relative weights across cells."""
    w = weights.double()
    relative = w / w.mean(dim=-1, keepdim=True)
    return relative.std(dim=-2, correction=0).mean(dim=-1)


def gaussian_ratio_bound(model):
    """Upper bound on max_s w_s / min_s w_s at one cell, before roundoff."""
    q = model.centers.detach().cpu().double()
    tau = model.log_tau.detach().cpu().double().clamp(-4.0, 6.0).exp()
    # LayerNorm's pre-affine output has squared norm at most d.
    norm = model.key_norm
    limit = (
        math.sqrt(q.shape[1]) * norm.weight.detach().cpu().double().abs().max()
        + norm.bias.detach().cpu().double().norm()
    )
    # log(w_s) = a_s ||k||^2 + b_s^T k + c_s. Bound the linear part
    # by Cauchy-Schwarz and the remaining affine part at both endpoints.
    a = -0.5 / tau.square()
    b = q / tau.square().unsqueeze(1)
    c = q.square().sum(dim=1) * a
    high = a * limit.square() + c
    linear = limit * torch.cdist(b, b, compute_mode="donot_use_mm_for_euclid_dist")
    offset = torch.maximum((high[:, None] - high).abs(), (c[:, None] - c).abs())
    return float((linear + offset).max().exp())


def load_weights(root, signature, method, seed):
    loc = root / "runs" / method / f"seed_{seed}"
    fit = read(loc / "trained.json")
    model_id = tag([signature, method, seed])
    pt = loc / "best.pt"
    if fit["run_id"] != model_id or sha(pt) != fit["sha256"]:
        raise ValueError(f"Study or weights changed: {pt}")
    weights = torch.load(pt, map_location="cpu", weights_only=True)
    if weights["run_id"] != model_id or weights["epoch"] != fit["best_epoch"]:
        raise ValueError("Unexpected checkpoint selection")
    return weights["model"], fit["sha256"]


def weight_arrays(model, x, ids, device, batch):
    groups = ids.reshape(-1, ids.shape[-1])
    result = []
    for start in range(0, len(groups), batch):
        rows_ = groups[start : start + batch]
        raw = torch.as_tensor(x[rows_], device=device)
        keys, _ = model.compute_keys_and_values(raw)
        w = model.compute_kernel_weights(keys)
        result.append(
            torch.stack(
                (
                    relative_weight_sd(w),
                    w.double().amax(-1).div(w.double().amin(-1)).amax(-1),
                ),
                dim=-1,
            )
        )
    data = torch.cat(result).cpu().numpy().reshape(*ids.shape[:-1], 2)
    if not np.isfinite(data).all():
        raise FloatingPointError("Non-finite normalized weight diagnostic")
    return data[..., 0], data[..., 1]


@torch.inference_mode()
def audit_weights(cfg, root, signature, revision, lines, device):
    """Same real samples and equal weights over conditions and cell lines as R_real."""
    old, prior_ref, prior = checked_source(cfg, root)
    dest = root / "weights"
    dest.mkdir(parents=True, exist_ok=True)
    per_line = []
    for li, line in enumerate(lines):
        names, ids, masks, valid_names, vid, _ = plans(line, li, cfg)
        draws = identity(names, ids, masks, valid_names, vid)
        path = root / "reference" / (line.name + ".npz")
        if sha(path) != prior_ref["files"][path.name]:
            raise ValueError("Diagnostic and score references do not agree")
        with np.load(path, allow_pickle=False) as ref:
            if ref["draws"].item() != draws:
                raise ValueError("Inconsistent sample IDs")
        per_line.append((line, names, ids, draws))
    records = []
    summary = {}
    files = {}
    for method in ["full", "gaussian", ARCHIVED_METHOD]:
        averages = []
        for seed in cfg["study"]["seeds"]:
            archived = method == ARCHIVED_METHOD
            source = old if archived else root
            state, checkpoint_sha = load_weights(
                source,
                prior["signature"] if archived else signature,
                "full" if archived else method,
                seed,
            )
            model = build_encoder(cfg, "gaussian" if archived else method, seed)
            model.load_state_dict(state, strict=True)
            limit = gaussian_ratio_bound(model) if method != "full" else None
            model.eval().requires_grad_(False).to(device)
            line_means = []
            for line, names, ids, draws in per_line:
                sd, ratios = weight_arrays(
                    model,
                    line.x,
                    ids,
                    device,
                    cfg["runtime"]["score_batch"]
                    * 3
                    * 2
                    * len(cfg["study"]["retrieval"]["levels"]),
                )
                if limit is not None and ratios.max() > limit + 1e-5:
                    raise ArithmeticError(
                        "Observed Gaussian weight ratio exceeds analytical bound"
                    )
                value = float(sd.mean(axis=(0, 2)).mean())
                line_means.append(value)
                filename = f"{method}_{seed}_{line.name}.npz"
                save_arrays(
                    dest / filename,
                    relative_sd=sd,
                    ratio_max=ratios,
                    names=names,
                    draws=draws,
                )
                files[filename] = sha(dest / filename)
                records.append(
                    {
                        "method": method,
                        "seed": seed,
                        "line": line.name,
                        "relative_sd": value,
                        "observed_max_ratio": float(ratios.max()),
                        "bound": limit,
                        "checkpoint": checkpoint_sha,
                    }
                )
            averages.append(float(np.mean(line_means)))
            print(method, seed, averages[-1], flush=True)
        summary[method] = {"relative_sd": float(np.mean(averages)), "seeds": averages}
    rows(dest / "by_line.csv", records)
    files["by_line.csv"] = sha(dest / "by_line.csv")
    save(
        dest / "results.json",
        {
            "signature": signature,
            "revision": revision,
            "summary": summary,
            "files": files,
        },
    )
    print(summary, flush=True)
