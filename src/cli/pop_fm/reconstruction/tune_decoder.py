"""Matched decoder updates with independent random streams and exact resumption."""

import time
from pathlib import Path

import numpy as np
import torch

from src.data.sampling.training_batches import TrainingBatches
from src.nn.pop_fm.alpha.mlp.decoder_adjustment import calibrate, prepare_schedule, terms
from src.utils.io import atomic_json_save, atomic_torch_save


def tune(model, data, cfg, seed, folder, device, identity, aux=None):
    spec = cfg["train"]
    start_seed = cfg["tuning"]["seed"]
    steps = spec["steps_per_epoch"]
    model.train()
    model.encoder.eval()
    train = TrainingBatches(data, cfg, 1, data.train, data.valid)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        params,
        lr=spec["lr"],
        weight_decay=spec["weight_decay"],
        fused=device.type == "cuda",
    )
    folder = Path(folder)
    latest = folder / "resume.pt"
    if latest.exists():
        ck = torch.load(latest, map_location=device, weights_only=True)
        if ck["identity"] != identity:
            raise RuntimeError("Resume inputs differ")
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["optimizer"])
        history = ck["history"]
        balance = ck["balance"]
        del ck
    else:
        history = []
        balance = calibrate(model, train, cfg, aux, seed, device)
    atomic_json_save(balance, folder / "balance.json")
    lam = balance["weight"]
    val = train.plan(
        "valid", spec["validation_batches"], "all", spec["validation_seed"]
    )
    gen = torch.Generator(device=device)
    for epoch in range(len(history) + 1, spec["epochs"] + 1):
        start = time.monotonic()
        gen.manual_seed(start_seed + epoch * 1000 + seed)
        plan = train.plan(
            "fit", steps, spec["batch_size"], [seed, 2, epoch, start_seed]
        )
        acc = torch.zeros(3, device=device, dtype=torch.float64)
        for j, (blocks, _) in enumerate(train.batches(plan, device), 1):
            lr = prepare_schedule(spec, (epoch - 1) * steps + j)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            m, d = terms(model, blocks, gen, aux, spec["bf16"])
            objective = m + lam * d
            objective.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, spec["grad_clip"])
            opt.step()
            acc += torch.stack(
                (m.detach(), torch.as_tensor(d, device=device).detach(), norm)
            )
        m, d, norm = (acc / steps).tolist()
        model.eval()
        with torch.no_grad():
            gen.manual_seed(spec["validation_noise_seed"])
            vals = [terms(model, b, gen, aux) for b, _ in train.batches(val, device)]
            v = torch.stack([a for a, _ in vals]).double().mean().item()
            va = (
                torch.stack([b for _, b in vals]).double().mean().item() if aux else 0.0
            )
        model.train()
        model.encoder.eval()
        if not np.isfinite([m, d, norm, v, va]).all():
            raise FloatingPointError(f"Invalid losses at {epoch}")
        history.append(
            {
                "epoch": epoch,
                "lr": lr,
                "mmd": m,
                "extra": d,
                "validation_mmd": v,
                "validation_extra": va,
                "grad_norm": norm,
                "seconds": time.monotonic() - start,
            }
        )
        print(epoch, history[-1], flush=True)
        atomic_json_save(history, folder / "history.json")
        if epoch < spec["epochs"] and epoch % spec["checkpoint_every"] == 0:
            atomic_torch_save(
                {
                    "identity": identity,
                    "history": history,
                    "balance": balance,
                    "state": model.state_dict(),
                    "optimizer": opt.state_dict(),
                },
                latest,
            )
    atomic_torch_save(model.state_dict(), folder / "final.pt")
    latest.unlink(missing_ok=True)
