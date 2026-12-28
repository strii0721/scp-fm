"""Train one independent Pop-FM + SC-FM model. No test responses or scoring axes."""

import os
import socket
import subprocess
import time

import numpy as np
import torch

from src.data.scp_fm.epsilon_batches import PopulationBatches
from src.data.scp_fm.epsilon_cellflow import train_validation
from src.nn.pop_fm.epsilon.restore_blocks import PopFMBlocks
from src.nn.sc_fm.epsilon_flow import EndpointMMD, EpsilonVelocity
from src.nn.sc_fm.secant_flow import EMAVelocityModel, compute_sc_fm_losses
from src.nn.scp_fm.epsilon_inference import control_state, validation_r2
from src.review.epsilon.shared import read, save, sha, tag
from src.utils.io import atomic_torch_save


def train_velocity(codec, data, validation, reference, cfg, seed, dest, run_id):
    """Choose checkpoints by validation R² after the entire frozen epsilon decoder."""
    tr, sc = cfg["train"], cfg["sc_fm"]
    device = codec.device
    if tr["steps"] <= tr["cal_warmup_steps"] or tr["steps"] % tr["validate_every"]:
        raise ValueError("Insufficient calibrated updates or missing final validation")
    rng = np.random.SeedSequence(seed)
    torch.manual_seed(seed)
    sampler = PopulationBatches(codec, data, cfg, rng)
    velocity = EpsilonVelocity(codec.capacity, len(codec.genes), sc).to(device)
    ema = EMAVelocityModel(velocity, sc["ema_decay"])
    optimizer = torch.optim.AdamW(
        velocity.parameters(),
        lr=tr["lr"],
        weight_decay=tr["weight_decay"],
        fused=device.type == "cuda",
    )
    calibration = EndpointMMD(sampler.bandwidth, sc["cal_mmd_scales"]).to(device)
    state = {
        "features": sampler.features,
        "hvg": sampler.hvg,
        "anchor": sampler.anchor,
        "scale": sampler.scale,
        "bandwidth": sampler.bandwidth,
        "run_id": run_id,
        "codec_sha256": sha(dest / "epsilon.npz"),
    }
    source = control_state(codec, validation)
    interval = torch.zeros(5, device=device)
    amp = device.type == "cuda" and tr["bf16"]
    if amp and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires bf16 hardware")
    print(
        f"SC-FM start. Scale={sampler.scale:.7f}  kernel median={sampler.bandwidth:.5g}",
        flush=True,
    )
    logs, checks = [], []
    best, best_step, stale = -np.inf, 0, 0
    t0 = time.monotonic()
    last_log = 0
    for step in range(1, tr["steps"] + 1):
        batch = sampler.draw()
        optimizer.zero_grad(set_to_none=True)
        weight = tr["gamma_cal"] * min(1.0, step / max(1, tr["cal_warmup_steps"]))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            loss = compute_sc_fm_losses(
                velocity,
                ema.ema,
                calibration,
                *batch,
                b_cond=tr["b_cond"],
                k_pop=tr["k_pop"],
                max_dyadic_m=sc["max_dyadic_m"],
                lambda_sec=tr["lambda_sec"],
                gamma_cal=weight,
                anchor_start=True,
            )
        loss["loss"].backward()
        norm = torch.nn.utils.clip_grad_norm_(velocity.parameters(), tr["grad_clip"])
        optimizer.step()
        ema.update(velocity)
        interval += torch.stack([v.detach() for v in loss.values()] + [norm.detach()])
        if step % tr["log_every"] == 0 or step in (1, tr["steps"]):
            stats = (interval / (step - last_log)).tolist()
            if not np.isfinite(stats).all():
                raise FloatingPointError(
                    f"Nonfinite losses or gradient at {step}: {stats}"
                )
            log = {
                "step": step,
                **dict(zip([*loss, "norm"], stats, strict=True)),
                "weight": weight,
                "seconds": time.monotonic() - t0,
                "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20
                if device.type == "cuda"
                else 0,
            }
            print("update", log, flush=True)
            last_log = step
            interval.zero_()
            logs.append(log)
            save(dest / "training.json", logs)
        if step % tr["validate_every"] or step <= tr["cal_warmup_steps"]:
            continue
        score = validation_r2(
            codec, ema.ema, state, source, validation, data.symbols, reference
        )
        checks.append(
            {"step": step, "median_r2": score, "conditions": len(validation.targets)}
        )
        save(dest / "validation.json", checks)
        print("validation", checks[-1], flush=True)
        if score > best:
            best, best_step, stale = score, step, 0
            atomic_torch_save(
                dict(state, velocity=ema.state_dict(), step=step, validation_r2=score),
                dest / "velocity.pt",
            )
            save(dest / "coverage_best.json", sampler.coverage())
        else:
            stale += 1
        if stale >= tr["patience"]:
            break
    coverage = sampler.coverage()
    save(dest / "coverage.json", coverage)
    selected = read(dest / "coverage_best.json")
    if (
        selected["cells"] != selected["available"]
        or min(selected["conditions"].values()) <= 0
    ):
        raise ValueError("Training did not cover every available cell and condition")
    return {
        "best_step": best_step,
        "best_median_r2": best,
        "steps": step,
        "control_features": sampler.hvg.tolist(),
        "training_cells": selected["cells"],
        "bandwidth_sq": sampler.bandwidth,
        "code_scale": sampler.scale,
        "seconds": time.monotonic() - t0,
        "peak_gpu_mib": logs[-1]["peak_gpu_mib"],
    }


def fit(cfg, project, fold, seed, dest, device):
    run_id = tag([cfg, fold, seed])
    done = dest / "trained.json"
    if done.exists():
        stamp = read(done)
        if stamp["run_id"] != run_id or any(
            sha(dest / name) != value for name, value in stamp["sha"].items()
        ):
            raise ValueError("Incompatible training result")
        print("Validated existing training", run_id)
        return
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    stamp = {
        "run_id": run_id,
        "split": fold,
        "seed": seed,
        "revision": revision,
        "host": socket.gethostname(),
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
    }
    print("Starting", stamp, flush=True)
    train, valid, ref = train_validation(cfg, project, fold)
    codec_path = dest / "epsilon.npz"
    identity = dest / "epsilon.json"
    if codec_path.exists():
        meta = read(identity)
        if meta["run_id"] != run_id or meta["sha"] != sha(codec_path):
            raise ValueError("Stale or damaged first stage")
    else:
        stage = PopFMBlocks.fit(
            train.expression,
            genes=train.genes,
            conditions=train.labels,
            config=dict(cfg["encoding"], seed=[cfg["evaluation"]["seed"], fold, seed]),
            device=device,
        )
        stage.save(codec_path)
        save(
            identity,
            {
                "run_id": run_id,
                "sha": sha(codec_path),
                "code_bytes": stage.code_bytes,
                "training_cells": len(train.labels),
                "conditions": len(np.unique(train.labels)),
            },
        )
    # Use the same frozen bundle in training, validation and subsequent inference.
    codec = PopFMBlocks.load(codec_path, device=device)
    print("Fitted epsilon", read(identity), flush=True)
    result = train_velocity(codec, train, valid, ref, cfg, seed, dest, run_id)
    stamp.update(result)
    stamp["sha"] = {name: sha(dest / name) for name in ("velocity.pt", "epsilon.npz")}
    save(done, stamp)
    print(
        "Completed training",
        {k: v for k, v in stamp.items() if k != "control_features"},
        flush=True,
    )
