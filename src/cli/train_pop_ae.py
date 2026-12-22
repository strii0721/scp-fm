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

from src.data.paired_samples import PairedSamples, SupervisedBatch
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
    elbo = spec.get("objective") == "elbo"
    fields = ("cells", "every", "repeats")
    for field in fields if elbo else (*fields, "ode_steps"):
        minimum = 2 if field == "cells" else 1
        if type(settings[field]) is not int or settings[field] < minimum:
            raise ValueError(f"monitor.{field} must be an integer >= {minimum}")
    if elbo:
        if settings["ode_method"] is not None or settings["ode_steps"] is not None:
            raise ValueError("CVAE monitoring does not use an ODE solver")
        seed = settings.get("generation_seed")
        if type(seed) is not int or seed < 0:
            raise ValueError("monitor.generation_seed must be a non-negative integer")
    elif settings["ode_method"] not in ("heun", "euler"):
        raise ValueError("monitor.ode_method must be heun or euler")


def _elbo_margin(reference, spec):
    # Densities may exceed one. A negative validation objective still has to decrease.
    if math.isinf(reference):
        return 0.0
    return abs(reference) * spec["min_relative_improvement"]


def stop_reason(history, spec):
    """Use the registered validation objective alone, including for resumed runs."""
    elbo = spec.get("objective") == "elbo"
    reference = float("inf")
    wait = 0
    for epoch, row in enumerate(history, 1):
        val = row["validation"]
        if row["epoch"] != epoch or not math.isfinite(val) or (val < 0 and not elbo):
            raise ValueError("Invalid validation history")
        if epoch * spec["steps_per_epoch"] >= spec["warmup_steps"]:
            cutoff = (
                reference - _elbo_margin(reference, spec)
                if elbo else reference * (1 - spec["min_relative_improvement"])
            )
            if val < cutoff:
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


def _loss_components(model, x, noise, elbo):
    if isinstance(x, SupervisedBatch):
        return model.loss_components(x.x, noise, target=x.target, cell_mask=x.mask)
    if elbo:
        return model.loss_components(x, noise)
    loss, orth = model.losses(x, noise)
    return loss, loss.new_zeros(()), orth


def fit(model, data, cfg, seed, dest: Path, device, fingerprint):
    spec = cfg["train"]
    check_schedule(spec)
    elbo = spec.get("objective") == "elbo"
    if elbo != (cfg["model"].get("decoder") == "cvae"):
        raise ValueError("The CVAE decoder requires the ELBO objective")
    check_monitor_pools(data, spec["monitor"])
    pairs = None
    if "supervision" in spec:
        pairs = PairedSamples(data, spec, seed, device, cfg["preprocess"]["chunk_size"])
    if spec["lambda_cons"] != 0:
        raise ValueError("Independent validation requires lambda_cons=0")
    steps, epochs = spec["steps_per_epoch"], spec["epochs"]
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
        threshold_mode="abs" if elbo else "rel",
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
        total = torch.zeros(4, device=device)
        if pairs is None:
            train = batches(data, "train", steps, spec["batch_size"], [seed, 0, epoch, 31], device)
        else:
            plan = pairs.epoch(epoch)
            train = pairs.batches(plan)
        for i, x in enumerate(train):
            step = epoch * steps + i + 1
            if step <= spec["warmup_steps"]:
                for group in opt.param_groups:
                    group["lr"] = spec["lr"] * step / spec["warmup_steps"]
            lr = opt.param_groups[0]["lr"]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                reconstruction, kl, orth = _loss_components(model, x, noise, elbo)
                loss = reconstruction + kl + spec["lambda_orth"] * orth
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), spec["grad_clip"])
            opt.step()
            total += torch.stack((reconstruction.detach(), kl.detach(), orth.detach(), grad))
            if i == 0 and epoch == 0:
                print(f"First step loss={loss.item():.6f}, grad={grad.item():.4f}", flush=True)

        # Reset both streams each epoch for a fixed validation batch and noise sequence.
        model.eval()
        validation = torch.zeros(2, device=device)
        val_n = spec["validation_batches"]
        noise = torch.Generator(device=device).manual_seed(seed + 701)
        with torch.inference_mode():
            valid = (
                pairs.batches(pairs.validation, validation=True) if pairs is not None
                else batches(data, "validation", val_n, spec["batch_size"], [seed, 0, 74], device)
            )
            for x in valid:
                reconstruction, kl, _ = _loss_components(model, x, noise, elbo)
                validation += torch.stack((reconstruction, kl))
        train_rec, train_kl, orth_mean, grad_norm = (total / steps).tolist()
        val_rec, val_kl = (validation / val_n).tolist()
        train_dec = train_rec + train_kl
        val = val_rec + val_kl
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
        if elbo:
            row.update(
                train_nll=train_rec,
                train_kl=train_kl,
                validation_nll=val_rec,
                validation_kl=val_kl,
                train_total=train_dec + spec["lambda_orth"] * orth_mean,
            )
        if pairs is not None:
            row.update(
                train_pair_sha256=plan.digest,
                validation_pair_sha256=pairs.validation.digest,
                min_cells=plan.minimum,
                max_cells=plan.maximum,
                total_cells=plan.cells,
            )
        history.append(row)
        if (epoch + 1) * steps >= spec["warmup_steps"]:
            if elbo:
                scheduler.threshold = _elbo_margin(scheduler.best, spec)
            scheduler.step(val)
        next_step = (epoch + 1) * steps + 1
        row["next_lr"] = (
            spec["lr"] * next_step / spec["warmup_steps"]
            if next_step <= spec["warmup_steps"]
            else opt.param_groups[0]["lr"]
        )
        reason = stop_reason(history, spec)
        row["stop_reason"] = reason
        if (epoch + 1) % spec["monitor"]["every"] == 0 or reason:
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
    best_monitor = monitor(model, data, spec["monitor"], device)
    print(f"best_epoch={best_row['epoch']} validation monitor={best_monitor}", flush=True)
    return best_row, best_monitor
