"""Train a single Pop-FM model. All stochastic inputs use independent, reproducible streams."""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.nn.pop_autoencoder import PopAutoencoder
from src.utils.io import atomic_json_save, atomic_torch_save


def resolve_device(cfg: dict[str, Any]) -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return torch.device("cuda:0")
    return torch.device(f"cuda:{str(cfg.get('gpus', 0)).split(',')[0]}")


def load_pop_autoencoder_checkpoint(ckpt_path, gene_dim, model_cfg, device):
    model = PopAutoencoder(gene_dim, model_cfg).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    return model


def learning_rate(step, steps, spec):
    warmup = max(1, int(steps * spec["warmup_fraction"]))
    if step < warmup:
        return spec["lr"] * (step + 1) / warmup
    t = (step - warmup) / max(1, steps - 1 - warmup)
    floor = spec["min_lr_ratio"]
    return spec["lr"] * (floor + (1.0 - floor) * (0.5 + 0.5 * math.cos(math.pi * t)))


def batches(data, split, count, size, seed, device):
    """Overlap CPU sampling of one batch with GPU work. No concurrent use of the RNG."""
    rng = np.random.default_rng(seed)
    with ThreadPoolExecutor(max_workers=1) as pool:

        def fetch():
            a = torch.from_numpy(data.batch(split, size, rng))
            return a.pin_memory() if device.type == "cuda" and a.numel() > 100000 else a

        future = pool.submit(fetch)
        for i in range(count):
            x = future.result()
            if i + 1 < count:
                future = pool.submit(fetch)
            yield x.to(device, non_blocking=True)


def fit(model, data, cfg, seed, dest: Path, device, fingerprint):
    spec = cfg["train"]
    if spec["lambda_cons"] != 0:
        raise ValueError("Independent validation requires lambda_cons=0")
    steps, epochs = spec["steps_per_epoch"], spec["epochs"]
    opt = torch.optim.AdamW(
        model.parameters(), lr=spec["lr"], weight_decay=spec["weight_decay"], fused=device.type == "cuda"
    )
    amp = spec["bf16"] and device.type == "cuda" and torch.cuda.is_bf16_supported()
    history = []
    latest = dest / "resume.pt"
    best = dest / "best.pt"
    best_val = float("inf")
    if cfg["runtime"]["resume"] and latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["fingerprint"] != fingerprint:
            raise ValueError("Cannot resume a different run")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history = state["history"]
        best_val = state["best_val"]
        del state
    elif best.exists():
        # No optimizer state from which to resume; start afresh from the same seed.
        print("No matching optimization state, restarting from epoch one.", flush=True)

    seed_offset = int(cfg["smoke"]) * 1000000
    print(f"epochs={epochs} steps={steps} batch={spec['batch_size']} bf16={amp} start={len(history) + 1}")
    for epoch in range(len(history), epochs):
        start = time.monotonic()
        model.train()
        noise = torch.Generator(device=device).manual_seed(seed + seed_offset + 1000 * (epoch + 1))
        total = torch.zeros(3, device=device)
        train = batches(data, "train", steps, spec["batch_size"], [seed, seed_offset, epoch, 31], device)
        for i, x in enumerate(train):
            lr = learning_rate(epoch * steps + i, epochs * steps, spec)
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                dec, orth = model.losses(x, noise)
                loss = dec + spec["lambda_orth"] * orth
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), spec["grad_clip"])
            opt.step()
            total += torch.stack((dec.detach(), orth.detach(), grad))
            if i == 0 and epoch == 0:
                print(f"First step loss={loss.item():.6f}, grad={grad.item():.4f}", flush=True)

        # Fixed validation batches, times and noise across epochs and methods.
        model.eval()
        val = torch.zeros((), device=device)
        val_n = spec["validation_batches"]
        noise = torch.Generator(device=device).manual_seed(seed + seed_offset + 701)
        with torch.inference_mode():
            for x in batches(
                data, "validation", val_n, spec["batch_size"], [seed, seed_offset, 74], device
            ):
                val += model.losses(x, noise)[0]
        train_dec, orth_mean, grad_norm = (total / steps).tolist()
        val = float(val / val_n)
        if not np.isfinite([train_dec, orth_mean, grad_norm, val]).all():
            raise FloatingPointError(f"Invalid training statistics at epoch {epoch + 1}")
        row = {
            "epoch": epoch + 1,
            "train": train_dec,
            "validation": val,
            "orthogonal": orth_mean,
            "grad_norm": grad_norm,
            "lr": lr,
            "seconds": time.monotonic() - start,
        }
        history.append(row)
        if val < best_val:
            best_val = val
            atomic_torch_save(model.state_dict(), best)
        atomic_json_save(history, dest / "history.json")
        print(
            f"epoch={epoch + 1} train={train_dec:.7f} val={val:.7f} best={best_val:.7f} "
            f"seconds={row['seconds']:.2f}",
            flush=True,
        )
        if (epoch + 1) % spec["checkpoint_every"] == 0 or epoch + 1 == epochs:
            atomic_torch_save(
                {
                    "fingerprint": fingerprint,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "history": history,
                    "best_val": best_val,
                },
                latest,
            )
    model.load_state_dict(torch.load(best, map_location=device, weights_only=True))
    return min(history, key=lambda x: x["validation"])
