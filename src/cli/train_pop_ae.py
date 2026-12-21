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

from src.evaluation.pop_monitor import check_monitor_pools, monitor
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


def check_schedule(spec):
    if not 1 <= spec["min_epochs"] <= spec["epochs"]:
        raise ValueError("Invalid training epoch limits")
    if not 0 <= spec["warmup_steps"] < spec["min_epochs"] * spec["steps_per_epoch"]:
        raise ValueError("Warmup must end before the first possible stop")
    if not 0 < spec["lr_patience"] < spec["early_stop_patience"]:
        raise ValueError("Reduce the learning rate before early stopping")
    if not 0 <= spec["min_relative_improvement"] < 1:
        raise ValueError("Invalid relative improvement threshold")
    if not 0 < spec["min_lr_ratio"] <= 1 or not 0 < spec["lr_factor"] < 1:
        raise ValueError("Invalid learning rate settings")
    if type(spec["checkpoint_every"]) is not int or spec["checkpoint_every"] < 1:
        raise ValueError("checkpoint_every must be a positive integer")
    settings = spec["monitor"]
    for field in ("cells", "every", "repeats", "ode_steps"):
        minimum = 2 if field == "cells" else 1
        if type(settings[field]) is not int or settings[field] < minimum:
            raise ValueError(f"monitor.{field} must be an integer >= {minimum}")
    if settings["ode_method"] not in ("heun", "euler"):
        raise ValueError("monitor.ode_method must be heun or euler")


def stop_reason(history, spec):
    """Recompute from the configured validation objective alone, including when resuming or verifying a fit."""
    reference = float("inf")
    wait = 0
    for epoch, row in enumerate(history, 1):
        val = row["validation"]
        if row["epoch"] != epoch or not math.isfinite(val) or val < 0:
            raise ValueError("Invalid validation history")
        if epoch * spec["steps_per_epoch"] >= spec["warmup_steps"]:
            if val < reference * (1 - spec["min_relative_improvement"]):
                reference, wait = val, 0
            else:
                wait += 1
        if epoch >= spec["min_epochs"] and wait >= spec["early_stop_patience"]:
            reason = "early_stopping"
        elif epoch == spec["epochs"]:
            reason = "max_epochs"
        else:
            continue
        if epoch != len(history):
            raise ValueError("Training history continues past its stopping point")
        return reason
    return None


def batches(data, split, count, size, seed, device, paired=False):
    """Overlap CPU sampling of one batch with GPU work. No concurrent use of the RNG."""
    rng = np.random.default_rng(seed)
    with ThreadPoolExecutor(max_workers=1) as pool:

        def fetch():
            if paired:
                from src.data.pop_v2 import paired_batch

                arrays = paired_batch(data, size, rng)
            else:
                arrays = (data.batch(split, size, rng),)
            return tuple(
                a.pin_memory() if device.type == "cuda" and a.numel() > 100000 else a
                for a in map(torch.from_numpy, arrays)
            )

        future = pool.submit(fetch)
        for i in range(count):
            x = future.result()
            if i + 1 < count:
                future = pool.submit(fetch)
            values = tuple(v.to(device, non_blocking=True) for v in x)
            yield values if paired else values[0]


def fit(model, data, cfg, seed, dest: Path, device, fingerprint):
    spec = cfg["train"]
    check_schedule(spec)
    check_monitor_pools(data, spec["monitor"])
    if spec["lambda_cons"] != 0:
        raise ValueError("Independent validation requires lambda_cons=0")
    steps, epochs = spec["steps_per_epoch"], spec["epochs"]
    selection = None
    if spec.get("selection") == "reconstruction":
        from src.evaluation.pop_v2_monitor import Validation

        if spec["monitor"]["every"] != 1 or spec["monitor"]["cells"] != cfg["cells"]:
            raise ValueError("Each epoch requires a full-size validation score")
        selection = Validation(data, cfg, device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=spec["lr"],
        weight_decay=spec["weight_decay"],
        fused=device.type == "cuda",
    )
    # PyTorch reduces after more than patience bad epochs. YAML counts the
    # entire run of bad epochs, including the one that triggers the change.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        mode="min",
        factor=spec["lr_factor"],
        patience=spec["lr_patience"] - 1,
        threshold=spec["min_relative_improvement"],
        threshold_mode="rel",
        min_lr=spec["lr"] * spec["min_lr_ratio"],
    )
    amp = spec["bf16"] and device.type == "cuda" and torch.cuda.is_bf16_supported()
    history = []
    latest = dest / "resume.pt"
    best = dest / "best.pt"
    best_val = float("inf")
    best_state = None
    if cfg["runtime"]["resume"] and latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["fingerprint"] != fingerprint:
            raise ValueError("Cannot resume a different run")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best_state = state["best_state"]
        history = state["history"]
        best_val = state["best_val"]
        del state
    elif best.exists():
        # No optimizer state from which to resume; start afresh from the same seed.
        print("No matching optimization state, restarting from epoch one.", flush=True)

    print(
        f"epochs={epochs} steps={steps} batch={spec['batch_size']} bf16={amp} start={len(history) + 1}"
    )
    reason = stop_reason(history, spec)
    for epoch in range(len(history), epochs):
        if reason is not None:
            break
        start = time.monotonic()
        model.train()
        noise = torch.Generator(device=device).manual_seed(seed + 1000 * (epoch + 1))
        total = torch.zeros(3, device=device)
        if selection is not None:
            component_sums = torch.zeros(len(model.loss_names), device=device)
            mmd_steps = 0
        train = batches(
            data,
            "train",
            steps,
            spec["batch_size"],
            [seed, 0, epoch, 31],
            device,
            paired=selection is not None,
        )
        for i, x in enumerate(train):
            step = epoch * steps + i + 1
            if step <= spec["warmup_steps"]:
                for group in opt.param_groups:
                    group["lr"] = spec["lr"] * step / spec["warmup_steps"]
            lr = opt.param_groups[0]["lr"]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                if selection is not None:
                    model.encoder.dense = step <= spec["warmup_steps"]
                    loss_spec = spec["loss"]
                    joint = (
                        epoch + 1 >= loss_spec["mmd_start_epoch"]
                        and step % loss_spec["mmd_every"] == 0
                    )
                    loss, components = model.paired_losses(x, noise, loss_spec, joint)
                    component_sums.add_(components)
                    mmd_steps += int(joint)
                    dec, orth = loss, loss.new_zeros(())
                else:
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
        train_dec, orth_mean, grad_norm = (total / steps).tolist()
        if selection is not None:
            measurements = selection(model)
            val = max(measurements["generated_input_sw2"], measurements["generated_holdout_sw2"])
        else:
            val = torch.zeros((), device=device)
            val_n = spec["validation_batches"]
            noise = torch.Generator(device=device).manual_seed(seed + 701)
            with torch.inference_mode():
                for x in batches(
                    data, "validation", val_n, spec["batch_size"], [seed, 0, 74], device
                ):
                    val += model.losses(x, noise)[0]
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
        }
        history.append(row)
        if (epoch + 1) * steps >= spec["warmup_steps"]:
            scheduler.step(val)
        next_step = (epoch + 1) * steps + 1
        row["next_lr"] = (
            spec["lr"] * next_step / spec["warmup_steps"]
            if next_step <= spec["warmup_steps"]
            else opt.param_groups[0]["lr"]
        )
        reason = stop_reason(history, spec)
        row["stop_reason"] = reason
        if selection is not None:
            row.pop("orthogonal")
            raw = component_sums.tolist()
            row["components"] = {
                k: v / (max(mmd_steps, 1) if k == "mmd" else steps)
                for k, v in zip(model.loss_names, raw, strict=True)
            }
            row["mmd_steps"] = mmd_steps
            row["monitor"] = measurements
            if not np.isfinite(raw).all():
                raise FloatingPointError("Invalid training loss")
            print(f"epoch={epoch + 1} validation monitor={measurements}", flush=True)
        elif (epoch + 1) % spec["monitor"]["every"] == 0 or reason:
            row["monitor"] = monitor(model, data, spec["monitor"], device)
            print(f"epoch={epoch + 1} validation monitor={row['monitor']}", flush=True)
        if val < best_val:
            best_val = val
            # Keep the best weights and optimizer in the same recovery snapshot.
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        row["seconds"] = time.monotonic() - start
        atomic_json_save(history, dest / "history.json")
        print(
            f"epoch={epoch + 1} train={train_dec:.7f} val={val:.7f} best={best_val:.7f} "
            f"lr={lr:.6g} next_lr={row['next_lr']:.6g} seconds={row['seconds']:.2f}",
            flush=True,
        )
        if (epoch + 1) % spec["checkpoint_every"] == 0 or reason:
            atomic_torch_save(
                {
                    "fingerprint": fingerprint,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_state": best_state,
                    "history": history,
                    "best_val": best_val,
                },
                latest,
            )
    if not reason or best_state is None:
        raise RuntimeError("No completed fit")
    print(f"Stopped after {len(history)} epochs: {reason}", flush=True)
    # A completed resume snapshot may outlive a later, interrupted fresh attempt.
    # Its history must replace any partial history even when the loop was skipped.
    atomic_json_save(history, dest / "history.json")
    atomic_torch_save(best_state, best)
    model.load_state_dict(best_state)
    best_row = min(history, key=lambda row: row["validation"])
    best_monitor = (
        selection(model, calibrate=False)
        if selection is not None
        else monitor(model, data, spec["monitor"], device)
    )
    if selection is not None and not math.isclose(
        max(best_monitor["generated_input_sw2"], best_monitor["generated_holdout_sw2"]),
        best_row["validation"],
        rel_tol=1e-4,
        abs_tol=1e-6,
    ):
        raise ValueError("Restored checkpoint does not reproduce its validation distance")
    print(f"best_epoch={best_row['epoch']} validation monitor={best_monitor}", flush=True)
    return best_row, best_monitor
