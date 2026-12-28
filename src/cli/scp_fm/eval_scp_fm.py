"""Evaluation CLI for unseen-perturbation and cross-context SCP-FM inference."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.cli.pop_fm.train_pop_ae import load_pop_autoencoder_checkpoint, resolve_device
from src.data.scp_fm.scp_dataset import FormalDatasetHandle, load_formal_dataset_handles
from src.evaluation.scp_fm.perturbation_metrics import compute_perturbation_metrics
from src.nn.scp_fm.model import SCPFMModel
from src.preprocess.scp_fm.gene_vocab import GeneVocabulary
from src.utils.config import load_config, resolve_exp_dirs
from src.utils.io import atomic_json_save
from src.utils.logging import setup_logger
from src.utils.seed import set_seed


@torch.no_grad()
def evaluate_scp_fm_unseen(
    cfg: dict[str, Any],
    scp_model: SCPFMModel,
    handles: list[FormalDatasetHandle],
    vocab: GeneVocabulary,
    context_to_idx: dict[str, int],
    output_dir: Path,
    device: torch.device,
    logger: Any,
    eval_split: str = "test",
) -> Path:
    """Evaluate 1-step (or multi-step) secant SCP-FM on held-out perturbation splits."""
    scp_model.eval()
    eval_cfg = cfg.get("eval", {})
    secant_steps = int(eval_cfg.get("secant_steps", 1))
    decode_steps = int(eval_cfg.get("decode_ode_steps", 30))
    decode_method = str(eval_cfg.get("decode_method", "heun"))
    clamp_nonneg = bool(eval_cfg.get("clamp_nonneg", True))
    max_cells = int(eval_cfg.get("eval_max_cells", 500))
    max_conds = eval_cfg.get("max_conditions_per_dataset")
    seed = int(cfg.get("seed", 42))
    rng = np.random.default_rng(seed)

    unk_ctx = len(context_to_idx)
    per_cond: list[dict[str, Any]] = []
    metric_rows: list[dict[str, float]] = []

    for h in handles:
        ctrl_label = h.meta["control_label"]
        split_dict = h.meta["splits"].get(eval_split, {})
        if ctrl_label not in split_dict:
            continue
        c_sl = split_dict[ctrl_label]
        x_ctrl_full = np.array(h.mmap_x[c_sl["start"] : c_sl["end"]], dtype=np.float32, copy=True)

        cond_list = [c for c in sorted(split_dict.keys()) if c != ctrl_label]
        if max_conds is not None:
            cond_list = cond_list[: int(max_conds)]

        for cond in cond_list:
            p_sl = split_dict[cond]
            x_true_full = np.array(h.mmap_x[p_sl["start"] : p_sl["end"]], dtype=np.float32, copy=True)
            triple = h.meta["conditions"][cond]
            g_idx = vocab.resolve_index(triple["identity"])
            if g_idx < 0 or x_true_full.shape[0] < 4:
                continue

            if x_true_full.shape[0] > max_cells:
                idx_t = rng.choice(x_true_full.shape[0], size=max_cells, replace=False)
                x_true = x_true_full[idx_t]
            else:
                x_true = x_true_full

            m_cells = x_true.shape[0]
            c_idx_draw = rng.choice(x_ctrl_full.shape[0], size=min(len(x_ctrl_full), max(256, m_cells)), replace=False)
            x_ctrl_in = x_ctrl_full[c_idx_draw]
            x_ctrl_ref = x_ctrl_full[rng.choice(x_ctrl_full.shape[0], size=m_cells, replace=len(x_ctrl_full) < m_cells)]

            ctx_idx = context_to_idx.get(triple["context"], unk_ctx)
            x_pred_t, _ = scp_model.predict_perturbation(
                x_ctrl=torch.from_numpy(x_ctrl_in).unsqueeze(0).to(device),
                target_gene_idx=torch.tensor([g_idx], dtype=torch.long, device=device),
                dose_mode_idx=torch.tensor([int(triple["dose_mode_idx"])], dtype=torch.long, device=device),
                dose_value=torch.tensor([float(triple.get("dose_value", 1.0))], dtype=torch.float32, device=device),
                context_idx=torch.tensor([ctx_idx], dtype=torch.long, device=device),
                num_cells=m_cells,
                secant_steps=secant_steps,
                decode_ode_steps=decode_steps,
                decode_method=decode_method,
                clamp_nonneg=clamp_nonneg,
            )
            x_pred = x_pred_t.squeeze(0).cpu().numpy()

            # Compute DEGs directly from true vs control pool if not cached in train stats.
            deg_idx = h.stats.get("condition_top_degs", {}).get(cond)
            if deg_idx is None:
                diff = np.abs(x_true.mean(axis=0) - x_ctrl_ref.mean(axis=0))
                deg_idx = np.argsort(diff)[::-1][:200].astype(int).tolist()

            m_vals = compute_perturbation_metrics(
                x_pred=x_pred,
                x_true=x_true,
                x_ctrl=x_ctrl_ref,
                deg_idx=deg_idx,
                seed=seed,
            )
            metric_rows.append(m_vals)
            per_cond.append({"dataset": h.name, "condition": cond, "triple": triple, "metrics": m_vals})
            logger.info(
                "Eval [%s/%s] (secant=%d) | pearson_d=%.4f DEG_R2@100=%.4f DEG_MMD2@20=%.4f W1@20=%.3f",
                h.name,
                cond,
                secant_steps,
                m_vals["pearson_delta_all"],
                m_vals["deg_r2_at_100"],
                m_vals["deg_mmd2_at_20"],
                m_vals["deg_w1_at_20"],
            )

    summary: dict[str, dict[str, float]] = {}
    if metric_rows:
        for k in sorted(metric_rows[0].keys()):
            arr = np.asarray([r[k] for r in metric_rows], dtype=np.float64)
            summary[k] = {"mean": float(arr.mean()), "std": float(arr.std())}

    eval_dir = output_dir / "eval"
    atomic_json_save(summary, eval_dir / f"scp_fm_{eval_split}_summary.json")
    atomic_json_save(per_cond, eval_dir / f"scp_fm_{eval_split}_per_condition.json")
    return eval_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained Stage-2 SCP-FM model.")
    parser.add_argument("--config", required=True, help="Path to Stage-2 SCP-FM YAML config.")
    args, unknown = parser.parse_known_args(argv)

    cfg = load_config(args.config, overrides=unknown)
    set_seed(int(cfg.get("seed", 42)))
    _, out_dir, log_dir = resolve_exp_dirs(cfg)
    logger = setup_logger("scp_fm.stage2_eval", log_file=log_dir / "eval.log")

    try:
        vocab = GeneVocabulary.load(cfg["data"]["vocab_path"])
        handles = load_formal_dataset_handles(cfg["data"]["processed_root"], cfg["data"]["datasets"])
        device = resolve_device(cfg)
        pop_ae = load_pop_autoencoder_checkpoint(
            cfg["sc_fm"]["stage1_pop_ae_checkpoint"],
            gene_dim=vocab.size,
            model_cfg=cfg["model"],
            device=device,
        )
        ckpt_path = out_dir / "checkpoints" / "sc_fm_best.pt"
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        ctx_map = dict(payload.get("context_to_idx", {}))
        scp_model = SCPFMModel(pop_ae=pop_ae, sc_cfg=cfg["sc_fm"], num_contexts=max(16, len(ctx_map) + 2)).to(device)
        scp_model.cond_encoder.load_state_dict(payload["cond_encoder"])
        scp_model.secant_net.load_state_dict(payload["secant_net"])
        scp_model.ema_tracker.load_state_dict(payload["ema_net"])
        evaluate_scp_fm_unseen(
            cfg=cfg,
            scp_model=scp_model,
            handles=handles,
            vocab=vocab,
            context_to_idx=ctx_map,
            output_dir=out_dir,
            device=device,
            logger=logger,
        )
    except Exception:
        logger.exception("Fatal error during Stage-2 SCP-FM evaluation")
        raise


if __name__ == "__main__":
    main()
