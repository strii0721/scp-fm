"""Stage-2 SC-FM training CLI with frozen Pop-FM, EMA secant network, and atomic resume."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from src.cli.pop_fm.train_pop_ae import load_pop_autoencoder_checkpoint, resolve_device
from src.data.scp_fm.scp_dataset import (
    ConditionGroupedPopulationSampler,
    FormalDatasetHandle,
    load_formal_dataset_handles,
)
from src.nn.scp_fm.model import SCPFMModel
from src.preprocess.scp_fm.gene_vocab import GeneVocabulary
from src.utils.config import load_config, resolve_exp_dirs, save_effective_config
from src.utils.io import atomic_json_save, atomic_torch_save
from src.utils.logging import append_jsonl, setup_logger
from src.utils.seed import set_seed


def train_stage2_sc_fm(
    cfg: dict[str, Any],
    handles: list[FormalDatasetHandle],
    vocab: GeneVocabulary,
    output_dir: Path,
    device: torch.device,
    logger: Any,
    log_dir: Path | None = None,
) -> SCPFMModel:
    """Train Stage-2 SC-FM secant velocity network + condition encoder with frozen Stage-1 Pop-FM."""
    rt_cfg = cfg.get("runtime", {})
    dry_run = bool(rt_cfg.get("dry_run", False))
    resume_enabled = bool(rt_cfg.get("resume", True))
    save_every_epochs = int(rt_cfg.get("save_every_epochs", 5))
    log_dir = output_dir if log_dir is None else Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    metrics_jsonl = log_dir / "metrics.jsonl"

    sc_cfg = cfg["sc_fm"]
    train_cfg = cfg["train"]
    model_cfg = cfg["model"]
    seed = int(cfg.get("seed", 42))
    gene_dim = int(handles[0].mmap_x.shape[1])

    epochs = 1 if dry_run else int(train_cfg.get("epochs", 40))
    steps_per_epoch = 2 if dry_run else int(train_cfg.get("steps_per_epoch", 250))
    b_cond = 2 if dry_run else int(train_cfg.get("b_cond", 4))
    k_pop = 2 if dry_run else int(train_cfg.get("k_pop", 4))
    n_min = int(train_cfg.get("sample_n_min", 32))
    n_max = 64 if dry_run else int(train_cfg.get("sample_n_max", 128))
    lr = float(train_cfg.get("lr", 2e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    lambda_sec = float(train_cfg.get("lambda_sec", 1.0))
    gamma_max = float(train_cfg.get("gamma_cal", 0.5))
    warmup_steps = 1 if dry_run else int(train_cfg.get("cal_warmup_steps", 1000))
    use_bf16 = bool(train_cfg.get("use_bf16", True)) and device.type == "cuda"

    sampler = ConditionGroupedPopulationSampler(
        handles=handles,
        vocab=vocab,
        split="train",
        n_min=n_min,
        n_max=n_max,
        b_cond=b_cond,
        k_pop=k_pop,
        steps_per_epoch=steps_per_epoch,
        seed=seed,
    )

    pop_ckpt = sc_cfg["stage1_pop_ae_checkpoint"]
    pop_ae = load_pop_autoencoder_checkpoint(pop_ckpt, gene_dim=gene_dim, model_cfg=model_cfg, device=device)
    scp_model = SCPFMModel(
        pop_ae=pop_ae,
        sc_cfg=sc_cfg,
        num_contexts=max(16, len(sampler.context_to_idx) + 2),
    ).to(device)

    optimizer = torch.optim.AdamW(scp_model.trainable_parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * steps_per_epoch)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.05)

    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    atomic_json_save(sampler.context_to_idx, output_dir / "context_vocab.json")

    history: list[dict[str, float]] = []
    best_loss = float("inf")
    start_epoch = 1
    global_step = 0

    state_path = ckpt_dir / "sc_fm_trainer_state.pt"
    if resume_enabled and state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        scp_model.cond_encoder.load_state_dict(st["cond_encoder"])
        scp_model.secant_net.load_state_dict(st["secant_net"])
        scp_model.ema_tracker.load_state_dict(st["ema_net"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        best_loss = float(st.get("best_loss", float("inf")))
        history = list(st.get("history", []))
        start_epoch = int(st["epoch"]) + 1
        global_step = int(st.get("global_step", 0))
        if "rng_state" in st:
            sampler.rng.bit_generator.state = st["rng_state"]
        logger.info("Resumed Stage-2 SC-FM from epoch %d/%d (best_loss=%.5f)", start_epoch - 1, epochs, best_loss)

    scp_model.train()
    scp_model.pop_ae.eval()
    for ep in range(start_epoch, epochs + 1):
        ep_loss = ep_cfm = ep_sec = ep_cal = 0.0
        for _ in range(steps_per_epoch):
            batch = sampler.sample_batch()
            x_ctrl = batch["x_ctrl"].to(device, non_blocking=True)
            x_pert = batch["x_pert"].to(device, non_blocking=True)
            tg_idx = batch["target_gene_idx"].to(device, non_blocking=True)
            dm_idx = batch["dose_mode_idx"].to(device, non_blocking=True)
            d_val = batch["dose_value"].to(device, non_blocking=True)
            ctx_idx = batch["context_idx"].to(device, non_blocking=True)

            global_step += 1
            gamma_cur = gamma_max * min(1.0, float(global_step) / float(max(1, warmup_steps)))

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                losses = scp_model.compute_stage2_losses(
                    x_ctrl=x_ctrl,
                    x_pert=x_pert,
                    target_gene_idx=tg_idx,
                    dose_mode_idx=dm_idx,
                    dose_value=d_val,
                    context_idx=ctx_idx,
                    b_cond=b_cond,
                    k_pop=k_pop,
                    lambda_sec=lambda_sec,
                    gamma_cal=gamma_cur,
                )
            losses["loss"].backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(scp_model.trainable_parameters(), grad_clip)
            optimizer.step()
            scheduler.step()
            scp_model.update_ema()

            ep_loss += float(losses["loss"].item())
            ep_cfm += float(losses["loss_cfm"].item())
            ep_sec += float(losses["loss_sec"].item())
            ep_cal += float(losses["loss_cal"].item())

        row = {
            "epoch": float(ep),
            "loss": ep_loss / steps_per_epoch,
            "loss_cfm": ep_cfm / steps_per_epoch,
            "loss_sec": ep_sec / steps_per_epoch,
            "loss_cal": ep_cal / steps_per_epoch,
            "lr": float(scheduler.get_last_lr()[0]),
        }
        history.append(row)
        logger.info(
            "SC-FM Epoch %d/%d | loss=%.5f (cfm=%.5f sec=%.5f cal=%.5f)",
            ep,
            epochs,
            row["loss"],
            row["loss_cfm"],
            row["loss_sec"],
            row["loss_cal"],
        )

        payload_last = {
            "cond_encoder": scp_model.cond_encoder.state_dict(),
            "secant_net": scp_model.secant_net.state_dict(),
            "ema_net": scp_model.ema_tracker.state_dict(),
            "context_to_idx": sampler.context_to_idx,
        }
        atomic_torch_save(payload_last, ckpt_dir / "sc_fm_last.pt")
        if row["loss"] < best_loss:
            best_loss = row["loss"]
            atomic_torch_save(payload_last, ckpt_dir / "sc_fm_best.pt")
        if save_every_epochs > 0 and (ep % save_every_epochs == 0):
            atomic_torch_save(payload_last, ckpt_dir / f"sc_fm_ep{ep:03d}.pt")

        atomic_torch_save(
            {
                **payload_last,
                "epoch": ep,
                "global_step": global_step,
                "best_loss": best_loss,
                "history": history,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng_state": sampler.rng.bit_generator.state,
            },
            state_path,
        )
        atomic_json_save(history, output_dir / "train_history.json")
        append_jsonl(metrics_jsonl, {"stage": "sc_fm", **row})

    return scp_model


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train Stage-2 SC-FM secant flow model.")
    parser.add_argument("--config", required=True, help="Path to Stage-2 SC-FM YAML config.")
    args, unknown = parser.parse_known_args(argv)

    cfg = load_config(args.config, overrides=unknown)
    set_seed(int(cfg.get("seed", 42)))
    _, out_dir, log_dir = resolve_exp_dirs(cfg)
    logger = setup_logger("scp_fm.stage2_train", log_file=log_dir / "train.log")
    save_effective_config(cfg, out_dir / "effective_config.yaml")

    try:
        vocab = GeneVocabulary.load(cfg["data"]["vocab_path"])
        handles = load_formal_dataset_handles(cfg["data"]["processed_root"], cfg["data"]["datasets"])
        device = resolve_device(cfg)
        train_stage2_sc_fm(cfg=cfg, handles=handles, vocab=vocab, output_dir=out_dir, device=device, logger=logger, log_dir=log_dir)
    except Exception:
        logger.exception("Fatal error during Stage-2 SC-FM training")
        raise


if __name__ == "__main__":
    main()
