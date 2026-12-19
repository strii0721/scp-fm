"""Train PopAutoencoder (Encoder + ConditionalFlowDecoder) and Baseline SingleCellAutoencoder."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.data.pop_dataset import DatasetHandle, PopulationSetSampler, SingleCellDataset, load_dataset_handles
from src.nn.baselines import SingleCellAutoencoder
from src.nn.pop_autoencoder import PopAutoencoder
from src.utils.config import load_config, resolve_exp_dirs, save_effective_config
from src.utils.io import atomic_json_save, atomic_torch_save
from src.utils.logging import append_jsonl, setup_logger
from src.utils.seed import set_seed


def resolve_device(cfg: dict[str, Any]) -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return torch.device("cuda:0")
    gpus = cfg.get("gpus")
    if gpus is not None:
        first_gpu = int(str(gpus).split(",")[0])
        return torch.device(f"cuda:{first_gpu}")
    return torch.device("cuda:0")


def load_pop_autoencoder_checkpoint(
    ckpt_path: str | Path,
    gene_dim: int,
    model_cfg: dict[str, Any],
    device: torch.device,
) -> PopAutoencoder:
    """Load a trained PopAutoencoder checkpoint onto ``device``."""
    target = Path(ckpt_path)
    if not target.exists():
        raise FileNotFoundError(
            f"Required PopAutoencoder checkpoint not found: {target}. Run EXP_001 first to produce it."
        )
    model = PopAutoencoder(gene_dim=gene_dim, model_cfg=model_cfg).to(device)
    model.load_state_dict(torch.load(target, map_location=device, weights_only=True))
    return model


def train_single_cell_baseline(
    cfg: dict[str, Any],
    handles: list[DatasetHandle],
    output_dir: Path,
    device: torch.device,
    logger: Any,
    log_dir: Path | None = None,
) -> SingleCellAutoencoder:
    """Train Baseline 2 (1-to-1 SingleCellAutoencoder) with atomic checkpoints and auto-resume."""
    rt_cfg = cfg.get("runtime", {})
    dry_run = bool(rt_cfg.get("dry_run", False))
    resume_enabled = bool(rt_cfg.get("resume", True))
    log_dir = output_dir if log_dir is None else Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    metrics_jsonl = log_dir / "metrics.jsonl"

    model_cfg = cfg["model"]
    sc_cfg = cfg.get("single_cell_baseline", {})
    gene_dim = int(handles[0].mmap_x.shape[1])
    weight_decay = float(sc_cfg.get("weight_decay", cfg.get("train", {}).get("weight_decay", 1e-4)))
    use_bf16 = bool(sc_cfg.get("use_bf16", cfg.get("train", {}).get("use_bf16", True))) and device.type == "cuda"

    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sc_done_ckpt = ckpt_dir / "single_cell_ae.pt"
    sc_state_path = ckpt_dir / "sc_trainer_state.pt"

    sc_model = SingleCellAutoencoder(
        gene_dim=gene_dim,
        latent_dim=int(model_cfg.get("latent_dim", 512)),
        hidden_dim=int(model_cfg.get("enc_hidden_dim", 768)),
    ).to(device)

    if resume_enabled and sc_done_ckpt.exists():
        sc_model.load_state_dict(torch.load(sc_done_ckpt, map_location=device, weights_only=True))
        logger.info("Loaded completed SingleCellAutoencoder checkpoint from %s", sc_done_ckpt)
        return sc_model

    sc_ds = SingleCellDataset(handles=handles, split="train")
    sc_bs = int(sc_cfg.get("batch_size", 512))
    sc_max_steps = 2 if dry_run else int(sc_cfg.get("max_steps", 5000))
    sc_log_every = 1 if dry_run else int(sc_cfg.get("log_every", 500))
    sc_lr = float(sc_cfg.get("lr", 3e-4))
    sc_opt = torch.optim.AdamW(sc_model.parameters(), lr=sc_lr, weight_decay=weight_decay)

    step = 0
    sc_loss_accum = 0.0
    if resume_enabled and sc_state_path.exists():
        sc_state = torch.load(sc_state_path, map_location=device, weights_only=False)
        sc_model.load_state_dict(sc_state["model"])
        sc_opt.load_state_dict(sc_state["optimizer"])
        step = int(sc_state["step"])
        sc_loss_accum = float(sc_state.get("sc_loss_accum", 0.0))
        logger.info("Resumed SingleCellAutoencoder at step %d/%d", step, sc_max_steps)

    sc_loader = DataLoader(
        sc_ds,
        batch_size=sc_bs,
        shuffle=True,
        num_workers=0 if dry_run else int(sc_cfg.get("num_workers", 2)),
        drop_last=True,
    )
    sc_model.train()
    while step < sc_max_steps:
        for xb in sc_loader:
            xb = xb.to(device, non_blocking=True)
            sc_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss_sc = sc_model.compute_loss(xb)
            loss_sc.backward()
            sc_opt.step()
            sc_loss_accum += float(loss_sc.item())
            step += 1

            if sc_log_every > 0 and (step % sc_log_every == 0 or step >= sc_max_steps):
                avg_mse = sc_loss_accum / max(1, step)
                logger.info("SingleCellAutoencoder step %d/%d | avg_mse=%.5f", step, sc_max_steps, avg_mse)
                append_jsonl(
                    metrics_jsonl,
                    {"stage": "single_cell_ae", "step": step, "avg_mse": avg_mse},
                )
                atomic_torch_save(
                    {
                        "step": step,
                        "sc_loss_accum": sc_loss_accum,
                        "model": sc_model.state_dict(),
                        "optimizer": sc_opt.state_dict(),
                    },
                    sc_state_path,
                )
            if step >= sc_max_steps:
                break
    atomic_torch_save(sc_model.state_dict(), sc_done_ckpt)
    logger.info("Saved completed SingleCellAutoencoder to %s", sc_done_ckpt)
    return sc_model


def train_models(
    cfg: dict[str, Any],
    handles: list[DatasetHandle],
    output_dir: Path,
    device: torch.device,
    logger: Any,
    log_dir: Path | None = None,
    run_sc_baseline: bool = False,
) -> tuple[PopAutoencoder, SingleCellAutoencoder | None]:
    """Train PopAutoencoder (and optionally SingleCellAutoencoder) with atomic resume."""
    rt_cfg = cfg.get("runtime", {})
    dry_run = bool(rt_cfg.get("dry_run", False))
    resume_enabled = bool(rt_cfg.get("resume", True))
    save_every_epochs = int(rt_cfg.get("save_every_epochs", 5))
    log_dir = output_dir if log_dir is None else Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    metrics_jsonl = log_dir / "metrics.jsonl"

    train_cfg = cfg["train"]
    model_cfg = cfg["model"]
    seed = int(cfg.get("seed", 42))
    gene_dim = int(handles[0].mmap_x.shape[1])

    epochs = 1 if dry_run else int(train_cfg.get("epochs", 40))
    steps_per_epoch = 2 if dry_run else int(train_cfg.get("steps_per_epoch", 250))
    batch_size = min(4, int(train_cfg.get("batch_size", 16))) if dry_run else int(train_cfg.get("batch_size", 16))
    n_min = int(train_cfg.get("sample_n_min", 32))
    n_max = 64 if dry_run else int(train_cfg.get("sample_n_max", 256))
    lr = float(train_cfg.get("lr", 3e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    lambda_orth = float(train_cfg.get("lambda_orth", 0.05))
    lambda_cons = float(train_cfg.get("lambda_cons", 0.5))
    lambda_anchor = float(train_cfg.get("lambda_anchor", 0.0))
    cons_mode = str(train_cfg.get("cons_mode", "mse"))
    symmetric_cross = bool(train_cfg.get("symmetric_cross_decode", True))
    use_bf16 = bool(train_cfg.get("use_bf16", True)) and device.type == "cuda"

    sampler = PopulationSetSampler(
        handles=handles,
        split="train",
        n_min=n_min,
        n_max=n_max,
        batch_size=batch_size,
        steps_per_epoch=steps_per_epoch,
        seed=seed,
    )

    model = PopAutoencoder(gene_dim=gene_dim, model_cfg=model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * steps_per_epoch)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.05)

    history: list[dict[str, float]] = []
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    start_epoch = 1

    state_path = ckpt_dir / "pop_trainer_state.pt"
    if resume_enabled and state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best_loss = float(state.get("best_loss", float("inf")))
        history = list(state.get("history", []))
        start_epoch = int(state["epoch"]) + 1
        if "rng_state" in state:
            sampler.rng.bit_generator.state = state["rng_state"]
        logger.info(
            "Resumed PopAutoencoder from epoch %d/%d (best_loss=%.5f)",
            start_epoch - 1,
            epochs,
            best_loss,
        )

    logger.info(
        "Training PopAutoencoder on %s | gene_dim=%d | epochs=%d..%d steps/ep=%d B=%d N=[%d,%d] bf16=%s",
        device,
        gene_dim,
        start_epoch,
        epochs,
        steps_per_epoch,
        batch_size,
        n_min,
        n_max,
        use_bf16,
    )

    model.train()
    for ep in range(start_epoch, epochs + 1):
        ep_loss = 0.0
        ep_dec = 0.0
        ep_orth = 0.0
        ep_cons = 0.0
        ep_anchor = 0.0
        for _ in range(steps_per_epoch):
            x_a, x_b, _ = sampler.sample_batch()
            x_a = x_a.to(device, non_blocking=True)
            x_b = x_b.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                losses = model.compute_training_losses(
                    x_a,
                    x_b,
                    lambda_orth=lambda_orth,
                    lambda_cons=lambda_cons,
                    lambda_anchor=lambda_anchor,
                    cons_mode=cons_mode,
                    symmetric_cross_decode=symmetric_cross,
                )
            losses["loss"].backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()

            ep_loss += float(losses["loss"].item())
            ep_dec += float(losses["loss_dec"].item())
            ep_orth += float(losses["loss_orth"].item())
            ep_cons += float(losses["loss_cons"].item())
            ep_anchor += float(losses["loss_anchor"].item())

        row = {
            "epoch": float(ep),
            "loss": ep_loss / steps_per_epoch,
            "loss_dec": ep_dec / steps_per_epoch,
            "loss_orth": ep_orth / steps_per_epoch,
            "loss_cons": ep_cons / steps_per_epoch,
            "loss_anchor": ep_anchor / steps_per_epoch,
            "lr": float(scheduler.get_last_lr()[0]),
        }
        history.append(row)
        logger.info(
            "Epoch %d/%d | loss=%.5f (dec=%.5f orth=%.5f cons=%.5f anchor=%.5f) lr=%.2e",
            ep,
            epochs,
            row["loss"],
            row["loss_dec"],
            row["loss_orth"],
            row["loss_cons"],
            row["loss_anchor"],
            row["lr"],
        )

        # Persist latest, best, periodic, and full resumable trainer state atomically every epoch.
        atomic_torch_save(model.encoder.state_dict(), ckpt_dir / "pop_encoder_last.pt")
        atomic_torch_save(model.decoder.state_dict(), ckpt_dir / "flow_decoder_last.pt")
        atomic_torch_save(model.state_dict(), ckpt_dir / "pop_autoencoder_last.pt")

        if row["loss"] < best_loss:
            best_loss = row["loss"]
            atomic_torch_save(model.encoder.state_dict(), ckpt_dir / "pop_encoder_best.pt")
            atomic_torch_save(model.decoder.state_dict(), ckpt_dir / "flow_decoder_best.pt")
            atomic_torch_save(model.state_dict(), ckpt_dir / "pop_autoencoder_best.pt")

        if save_every_epochs > 0 and (ep % save_every_epochs == 0):
            atomic_torch_save(model.state_dict(), ckpt_dir / f"pop_autoencoder_ep{ep:03d}.pt")

        atomic_torch_save(
            {
                "epoch": ep,
                "best_loss": best_loss,
                "history": history,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng_state": sampler.rng.bit_generator.state,
            },
            state_path,
        )
        atomic_json_save(history, output_dir / "train_history.json")
        append_jsonl(metrics_jsonl, {"stage": "pop_ae", **row})

    best_ckpt = ckpt_dir / "pop_autoencoder_best.pt"
    if best_ckpt.exists():
        model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
        logger.info("Loaded best PopAutoencoder checkpoint from %s (best_loss=%.5f)", best_ckpt, best_loss)

    sc_model: SingleCellAutoencoder | None = None
    if run_sc_baseline and bool(cfg.get("single_cell_baseline", {}).get("enabled", True)):
        sc_model = train_single_cell_baseline(
            cfg=cfg,
            handles=handles,
            output_dir=output_dir,
            device=device,
            logger=logger,
            log_dir=log_dir,
        )

    return model, sc_model


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Train Pop-FM encoder/decoder models.")
    parser.add_argument("--config", required=True, help="Path to experiment YAML config.")
    args, unknown = parser.parse_known_args(argv)

    cfg = load_config(args.config, overrides=unknown)
    set_seed(int(cfg.get("seed", 42)))

    _, out_dir, log_dir = resolve_exp_dirs(cfg)
    logger = setup_logger("scp_fm.train", log_file=log_dir / "train.log")
    save_effective_config(cfg, out_dir / "effective_config.yaml")

    try:
        handles = load_dataset_handles(cfg["data"]["processed_root"], cfg["data"]["datasets"])
        device = resolve_device(cfg)
        train_models(cfg=cfg, handles=handles, output_dir=out_dir, device=device, logger=logger, log_dir=log_dir)
    except Exception:
        logger.exception("Fatal error during training")
        raise


if __name__ == "__main__":
    main()
