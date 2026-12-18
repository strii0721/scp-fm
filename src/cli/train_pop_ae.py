"""Train PopAutoencoder (Encoder + ConditionalFlowDecoder) and Baseline SingleCellAutoencoder."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.data.pop_dataset import DatasetHandle, PopulationSetSampler, SingleCellDataset, load_dataset_handles
from src.nn.baselines import SingleCellAutoencoder
from src.nn.pop_autoencoder import PopAutoencoder
from src.utils.config import load_config, save_effective_config
from src.utils.logging import setup_logger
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


def train_models(
    cfg: dict[str, Any],
    handles: list[DatasetHandle],
    output_dir: Path,
    device: torch.device,
    logger: Any,
) -> tuple[PopAutoencoder, SingleCellAutoencoder | None]:
    """Train PopAutoencoder (and optional SingleCellAutoencoder baseline) and save checkpoints."""
    dry_run = bool(cfg.get("runtime", {}).get("dry_run", False))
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

    logger.info(
        "Training PopAutoencoder on %s | gene_dim=%d | epochs=%d steps/ep=%d B=%d N=[%d,%d] bf16=%s",
        device,
        gene_dim,
        epochs,
        steps_per_epoch,
        batch_size,
        n_min,
        n_max,
        use_bf16,
    )

    model.train()
    for ep in range(1, epochs + 1):
        ep_loss = 0.0
        ep_dec = 0.0
        ep_orth = 0.0
        ep_cons = 0.0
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

        row = {
            "epoch": float(ep),
            "loss": ep_loss / steps_per_epoch,
            "loss_dec": ep_dec / steps_per_epoch,
            "loss_orth": ep_orth / steps_per_epoch,
            "loss_cons": ep_cons / steps_per_epoch,
            "lr": float(scheduler.get_last_lr()[0]),
        }
        history.append(row)
        logger.info(
            "Epoch %d/%d | loss=%.5f (dec=%.5f orth=%.5f cons=%.5f) lr=%.2e",
            ep,
            epochs,
            row["loss"],
            row["loss_dec"],
            row["loss_orth"],
            row["loss_cons"],
            row["lr"],
        )
        if row["loss"] < best_loss:
            best_loss = row["loss"]
            torch.save(model.encoder.state_dict(), ckpt_dir / "pop_encoder_best.pt")
            torch.save(model.decoder.state_dict(), ckpt_dir / "flow_decoder_best.pt")
            torch.save(model.state_dict(), ckpt_dir / "pop_autoencoder_best.pt")

    torch.save(model.encoder.state_dict(), ckpt_dir / "pop_encoder_last.pt")
    torch.save(model.decoder.state_dict(), ckpt_dir / "flow_decoder_last.pt")
    torch.save(model.state_dict(), ckpt_dir / "pop_autoencoder_last.pt")

    with (output_dir / "train_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # Optional matched Baseline 2: SingleCellAutoencoder
    sc_cfg = cfg.get("single_cell_baseline", {})
    sc_model: SingleCellAutoencoder | None = None
    if bool(sc_cfg.get("enabled", True)):
        sc_ds = SingleCellDataset(handles=handles, split="train")
        sc_bs = int(sc_cfg.get("batch_size", 512))
        sc_max_steps = 2 if dry_run else int(sc_cfg.get("max_steps", 5000))
        sc_lr = float(sc_cfg.get("lr", 3e-4))
        sc_model = SingleCellAutoencoder(
            gene_dim=gene_dim,
            latent_dim=int(model_cfg.get("latent_dim", 512)),
            hidden_dim=int(model_cfg.get("enc_hidden_dim", 768)),
        ).to(device)
        sc_opt = torch.optim.AdamW(sc_model.parameters(), lr=sc_lr, weight_decay=weight_decay)
        sc_loader = DataLoader(
            sc_ds,
            batch_size=sc_bs,
            shuffle=True,
            num_workers=0 if dry_run else int(sc_cfg.get("num_workers", 2)),
            drop_last=True,
        )
        sc_model.train()
        step = 0
        sc_loss_accum = 0.0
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
                if step >= sc_max_steps:
                    break
        torch.save(sc_model.state_dict(), ckpt_dir / "single_cell_ae.pt")
        logger.info("Trained SingleCellAutoencoder for %d steps | avg_mse=%.5f", step, sc_loss_accum / max(1, step))

    return model, sc_model


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Train Pop-FM encoder/decoder models.")
    parser.add_argument("--config", required=True, help="Path to experiment YAML config.")
    args, unknown = parser.parse_known_args(argv)

    cfg = load_config(args.config, overrides=unknown)
    set_seed(int(cfg.get("seed", 42)))

    out_dir = Path(cfg["runtime"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("scp_fm.train", log_file=out_dir / "train.log")
    save_effective_config(cfg, out_dir / "effective_config.yaml")

    handles = load_dataset_handles(cfg["data"]["processed_root"], cfg["data"]["datasets"])
    device = resolve_device(cfg)
    train_models(cfg=cfg, handles=handles, output_dir=out_dir, device=device, logger=logger)


if __name__ == "__main__":
    main()
