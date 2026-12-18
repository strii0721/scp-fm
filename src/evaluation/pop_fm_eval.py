"""Runners for Experiment 1 (subsampling invariance) and Experiment 2 (distribution recovery)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.data.pop_dataset import DatasetHandle
from src.evaluation.metrics import (
    compute_center_redundancy,
    compute_subsampling_invariance,
    evaluate_population_pair,
)
from src.nn.baselines import SingleCellAutoencoder
from src.nn.pop_autoencoder import PopAutoencoder


@torch.no_grad()
def _encode_population(
    model: PopAutoencoder,
    x_np: np.ndarray,
    device: torch.device,
    return_weights: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    x_t = torch.from_numpy(np.array(x_np, dtype=np.float32, copy=True)).unsqueeze(0).to(device)
    if return_weights:
        pop_emb, kappa = model.encode(x_t, return_weights=True)
        return pop_emb.squeeze(0).cpu().numpy(), kappa.squeeze(0).cpu().numpy()
    pop_emb = model.encode(x_t, return_weights=False)
    return pop_emb.squeeze(0).cpu().numpy(), None


@torch.no_grad()
def run_experiment_1(
    model: PopAutoencoder,
    handles_by_name: dict[str, DatasetHandle],
    exp1_cfg: dict[str, Any],
    device: torch.device,
    logger: logging.Logger,
    seed: int = 42,
) -> dict[str, Any]:
    """Experiment 1: validate subsample invariance (Metric 1) and center redundancy (Metric 6)."""
    model.eval()
    n_grid = [int(n) for n in exp1_cfg["sample_sizes"]]
    num_draws = int(exp1_cfg.get("num_draws", 200))
    batch_size_enc = int(exp1_cfg.get("encode_batch_size", 32))
    targets = exp1_cfg["targets"]

    rng = np.random.default_rng(seed)
    results: dict[str, Any] = {"sample_sizes": n_grid, "num_draws": num_draws, "conditions": {}}

    for spec in targets:
        ds_name = spec["dataset"]
        cond = spec["condition"]
        handle = handles_by_name[ds_name]
        pool_slice = handle.meta["splits"]["pool"].get(cond)
        if pool_slice is None:
            raise KeyError(f"Condition {cond!r} missing from pool split of {ds_name}")

        x_pool = np.asarray(
            handle.mmap_x[pool_slice["start"] : pool_slice["end"]],
            dtype=np.float32,
        )
        pool_n = x_pool.shape[0]
        p_ref, kappa_pool = _encode_population(model, x_pool, device=device, return_weights=True)
        redundancy = compute_center_redundancy(kappa_pool)

        per_n: dict[str, dict[str, float]] = {}
        for n_sub in n_grid:
            if n_sub > pool_n:
                logger.warning(
                    "Exp1 %s/%s: requested N=%d > pool_n=%d; skipping N",
                    ds_name,
                    cond,
                    n_sub,
                    pool_n,
                )
                continue

            encoded_batches: list[np.ndarray] = []
            for start_b in range(0, num_draws, batch_size_enc):
                cur_b = min(batch_size_enc, num_draws - start_b)
                batch_arr = np.empty((cur_b, n_sub, x_pool.shape[1]), dtype=np.float32)
                for j in range(cur_b):
                    idx = rng.choice(pool_n, size=n_sub, replace=False)
                    batch_arr[j] = x_pool[idx]
                p_batch = model.encode(torch.from_numpy(batch_arr).to(device))
                encoded_batches.append(p_batch.cpu().numpy())

            p_samples = np.concatenate(encoded_batches, axis=0)
            metrics_n = compute_subsampling_invariance(p_samples, p_ref)
            per_n[str(n_sub)] = metrics_n

        key = f"{ds_name}::{cond}"
        results["conditions"][key] = {
            "dataset": ds_name,
            "condition": cond,
            "pool_size": int(pool_n),
            "metric6": redundancy,
            "by_sample_size": per_n,
        }
        logger.info(
            "Exp1 [%s] pool=%d | rho_kappa=%.4f | N=%s",
            key,
            pool_n,
            redundancy["rho_kappa"],
            {k: round(v["var_rel"], 5) for k, v in per_n.items()},
        )

    return results


def _aggregate_method_metrics(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    if not rows:
        return {}
    keys = sorted(rows[0].keys())
    summary: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.asarray([r[k] for r in rows], dtype=np.float64)
        summary[k] = {"mean": float(vals.mean()), "std": float(vals.std())}
    return summary


@torch.no_grad()
def run_experiment_2(
    model: PopAutoencoder,
    sc_baseline: SingleCellAutoencoder | None,
    handles_by_name: dict[str, DatasetHandle],
    exp2_cfg: dict[str, Any],
    device: torch.device,
    logger: logging.Logger,
    seed: int = 42,
) -> dict[str, Any]:
    """Experiment 2: multi-baseline distribution recovery on held-out eval splits."""
    model.eval()
    if sc_baseline is not None:
        sc_baseline.eval()

    ode_steps = int(exp2_cfg.get("ode_steps", 30))
    ode_method = str(exp2_cfg.get("ode_method", "heun"))
    clamp_nonneg = bool(exp2_cfg.get("clamp_nonneg", True))
    eval_max_cells = int(exp2_cfg.get("eval_max_cells", 2000))
    sample_chunk = int(exp2_cfg.get("decode_cell_chunk", 512))
    rng = np.random.default_rng(seed)

    per_condition_rows: list[dict[str, Any]] = []
    method_buckets: dict[str, list[dict[str, float]]] = {
        "pop_fm": [],
        "split_half_ceiling": [],
        "diagonal_gaussian": [],
        "unperturbed_control": [],
    }
    if sc_baseline is not None:
        method_buckets["single_cell_ae"] = []

    for ds_name, handle in handles_by_name.items():
        ctrl_label = handle.meta.get("control_label", "non-targeting")
        ctrl_pool_sl = handle.meta["splits"]["pool"][ctrl_label]
        x_ctrl_pool = np.asarray(
            handle.mmap_x[ctrl_pool_sl["start"] : ctrl_pool_sl["end"]],
            dtype=np.float32,
        )
        target_conds = handle.meta["target_conditions"]

        for cond in target_conds:
            pool_sl = handle.meta["splits"]["pool"][cond]
            eval_sl = handle.meta["splits"]["eval"][cond]
            x_pool = np.asarray(handle.mmap_x[pool_sl["start"] : pool_sl["end"]], dtype=np.float32)
            x_eval_full = np.asarray(handle.mmap_x[eval_sl["start"] : eval_sl["end"]], dtype=np.float32)

            if x_eval_full.shape[0] > eval_max_cells:
                ev_idx = rng.choice(x_eval_full.shape[0], size=eval_max_cells, replace=False)
                x_eval = x_eval_full[ev_idx]
            else:
                x_eval = x_eval_full

            m_eval = x_eval.shape[0]
            marker_idx = handle.stats["condition_top_degs"][cond]

            # 1) Pop-FM encode full X_pool -> sample M cells via ConditionalFlowDecoder.
            pop_emb, _ = _encode_population(model, x_pool, device=device, return_weights=False)
            pop_t = torch.from_numpy(pop_emb).unsqueeze(0).to(device)
            gen_parts: list[np.ndarray] = []
            for start_m in range(0, m_eval, sample_chunk):
                cur_m = min(sample_chunk, m_eval - start_m)
                x_gen = model.decoder.sample(
                    pop_emb=pop_t,
                    num_cells=cur_m,
                    num_steps=ode_steps,
                    method=ode_method,
                    clamp_nonneg=clamp_nonneg,
                )
                gen_parts.append(x_gen.squeeze(0).cpu().numpy())
            x_pop_pred = np.concatenate(gen_parts, axis=0)

            # 2) Split-half empirical ceiling (draw M cells from X_pool directly).
            pool_draw_idx = rng.choice(x_pool.shape[0], size=m_eval, replace=x_pool.shape[0] < m_eval)
            x_ceiling = x_pool[pool_draw_idx]

            # 3) Diagonal Gaussian baseline fit on X_pool.
            mu_pool = x_pool.mean(axis=0)
            std_pool = x_pool.std(axis=0)
            x_gauss = rng.normal(loc=mu_pool, scale=std_pool, size=(m_eval, x_pool.shape[1])).astype(np.float32)
            if clamp_nonneg:
                x_gauss = np.maximum(x_gauss, 0.0)

            # 4) Unperturbed control baseline.
            ctrl_idx = rng.choice(x_ctrl_pool.shape[0], size=m_eval, replace=x_ctrl_pool.shape[0] < m_eval)
            x_ctrl_base = x_ctrl_pool[ctrl_idx]

            cond_metrics: dict[str, dict[str, float]] = {
                "pop_fm": evaluate_population_pair(x_pop_pred, x_eval, marker_idx, seed=seed),
                "split_half_ceiling": evaluate_population_pair(x_ceiling, x_eval, marker_idx, seed=seed),
                "diagonal_gaussian": evaluate_population_pair(x_gauss, x_eval, marker_idx, seed=seed),
                "unperturbed_control": evaluate_population_pair(x_ctrl_base, x_eval, marker_idx, seed=seed),
            }

            if sc_baseline is not None:
                sc_in = torch.from_numpy(np.array(x_ceiling, dtype=np.float32, copy=True)).to(device)
                sc_out = sc_baseline.reconstruct(sc_in, clamp_nonneg=clamp_nonneg).cpu().numpy()
                cond_metrics["single_cell_ae"] = evaluate_population_pair(sc_out, x_eval, marker_idx, seed=seed)

            for m_name, m_vals in cond_metrics.items():
                if cond != ctrl_label or m_name != "unperturbed_control":
                    method_buckets[m_name].append(m_vals)

            per_condition_rows.append(
                {
                    "dataset": ds_name,
                    "condition": cond,
                    "is_control": cond == ctrl_label,
                    "pool_size": int(x_pool.shape[0]),
                    "eval_size": int(m_eval),
                    "metrics": cond_metrics,
                }
            )
            logger.info(
                "Exp2 [%s/%s] (M=%d) | PopFM r_mean=%.4f E_corr=%.4f MMD2=%.4f W2=%.3f D_tail=%.3f",
                ds_name,
                cond,
                m_eval,
                cond_metrics["pop_fm"]["r_mean_deg"],
                cond_metrics["pop_fm"]["e_corr_rmse"],
                cond_metrics["pop_fm"]["mmd2_pca"],
                cond_metrics["pop_fm"]["w2_pca"],
                cond_metrics["pop_fm"]["d_tail"],
            )

    summary_all = {m: _aggregate_method_metrics(rows) for m, rows in method_buckets.items()}
    return {
        "n_conditions_evaluated": len(per_condition_rows),
        "summary": summary_all,
        "per_condition": per_condition_rows,
    }


def save_eval_results(
    output_dir: Path,
    exp1_results: dict[str, Any] | None,
    exp2_results: dict[str, Any] | None,
) -> Path:
    """Persist structured Experiment 1 and Experiment 2 reports to JSON."""
    eval_dir = output_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    if exp1_results is not None:
        with (eval_dir / "exp1_subsampling.json").open("w", encoding="utf-8") as f:
            json.dump(exp1_results, f, indent=2)
    if exp2_results is not None:
        with (eval_dir / "exp2_per_condition.json").open("w", encoding="utf-8") as f:
            json.dump(exp2_results["per_condition"], f, indent=2)
        with (eval_dir / "exp2_summary.json").open("w", encoding="utf-8") as f:
            json.dump(exp2_results["summary"], f, indent=2)
    return eval_dir
