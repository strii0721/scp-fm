"""Fit one SC-FM velocity model using training means and held-out validation only."""

import time

import numpy as np
import torch

from src.evaluation.sc_fm.means import r2_scores
from src.nn.sc_fm.mean_flow import mean_batches, predict
from src.nn.sc_fm.secant_flow import EMAVelocityModel, compute_sc_fm_losses
from src.nn.sc_fm.target_flow import EndpointMMD, TargetVelocity
from src.review.epsilon.shared import save
from src.utils.io import atomic_torch_save


def train_mean(cfg, train, validation, truth, seed, dest, device):
    tr, sc = cfg["train"], cfg["sc_fm"]
    if tr["steps"] <= tr["cal_warmup_steps"] or tr["steps"] % tr["validate_every"]:
        raise ValueError("Invalid validation schedule")
    torch.manual_seed(seed)
    sampler = mean_batches(train, cfg, np.random.SeedSequence(seed), device)
    net = TargetVelocity(1, len(train.genes), sc).to(device)
    ema = EMAVelocityModel(net, sc["ema_decay"])
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"], fused=device.type == "cuda"
    )
    loss_fn = EndpointMMD(sampler.bandwidth, sc["cal_mmd_scales"]).to(device)
    state = dict(
        features=sampler.features,
        hvg=sampler.hvg,
        anchor=sampler.anchor,
        scale=sampler.scale,
        bandwidth=sampler.bandwidth,
        seed=seed,
        genes=train.genes,
    )
    amp = tr["bf16"] and device.type == "cuda"
    if amp and not torch.cuda.is_bf16_supported():
        raise ValueError("Requested bfloat16 is unavailable")
    best, best_step, stale = -np.inf, 0, 0
    checks, history = [], []
    start = time.monotonic()
    sums = torch.zeros(5, device=device)
    last = 0
    for step in range(1, tr["steps"] + 1):
        batch = sampler.draw()
        optimizer.zero_grad(set_to_none=True)
        weight = tr["gamma_cal"] * min(1.0, step / max(1, tr["cal_warmup_steps"]))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            losses = compute_sc_fm_losses(
                net,
                ema.ema,
                loss_fn,
                *batch,
                b_cond=tr["b_cond"],
                k_pop=tr["k_pop"],
                max_dyadic_m=sc["max_dyadic_m"],
                lambda_sec=tr["lambda_sec"],
                gamma_cal=weight,
                anchor_start=True,
            )
        losses["loss"].backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), tr["grad_clip"])
        optimizer.step()
        ema.update(net)
        sums += torch.stack([v.detach() for v in losses.values()] + [norm.detach()])
        if step in (1, tr["steps"]) or step % tr["log_every"] == 0:
            stats = (sums / (step - last)).tolist()
            if not np.isfinite(stats).all():
                raise FloatingPointError("Divergent training loss")
            record = dict(
                step=step,
                seconds=time.monotonic() - start,
                **dict(zip([*losses, "norm"], stats, strict=True)),
            )
            print("train", record, flush=True)
            sums.zero_()
            last = step
            history.append(record)
            save(dest / "history.json", history)
        if step % tr["validate_every"] or step <= tr["cal_warmup_steps"]:
            continue
        output = predict(ema.ema, validation, train.symbols, state)
        score = float(np.median(r2_scores(truth, output)))
        checks.append(dict(step=step, r2=score, conditions=len(validation.targets)))
        print("validation", checks[-1], flush=True)
        save(dest / "validation.json", checks)
        if score > best:
            best, best_step, stale = score, step, 0
            atomic_torch_save(
                dict(**state, velocity=ema.state_dict(), step=step, validation_r2=best),
                dest / "velocity.pt",
            )
            save(dest / "coverage_best.json", sampler.coverage())
        else:
            stale += 1
        if stale >= tr["patience"]:
            break
    coverage = sampler.coverage()
    save(dest / "coverage.json", coverage)
    return dict(
        steps=step,
        best_step=best_step,
        validation_r2=best,
        scale=sampler.scale,
        bandwidth=sampler.bandwidth,
        seconds=time.monotonic() - start,
    )
