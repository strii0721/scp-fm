"""One fit per training seed with fixed validation and signed loss support."""

import math
import time

import numpy as np
import torch

from src.cli.pop_fm.train_pop_ae import check_schedule
from src.evaluation.pop_fm.refine_monitor import diagnostics
from src.utils.io import atomic_json_save, atomic_torch_save


def update_schedule(state, epoch, value, spec):
    """Count consecutive misses separately for learning rate and stopping."""
    if not math.isfinite(value):
        raise FloatingPointError("Non-finite validation loss")
    if epoch * spec["steps_per_epoch"] >= spec["warmup_steps"]:
        reference = state["reference"]
        if reference is None or reference - value > spec[
            "min_relative_improvement"
        ] * abs(reference):
            state.update(reference=value, wait=0)
        else:
            state["wait"] += 1
            if state["wait"] % spec["lr_patience"] == 0:
                state["lr"] = max(
                    spec["lr"] * spec["min_lr_ratio"], state["lr"] * spec["lr_factor"]
                )
    if epoch >= spec["min_epochs"] and state["wait"] >= spec["early_stop_patience"]:
        return "early_stopping"
    if epoch == spec["epochs"]:
        return "max_epochs"
    return None


def _loss(model, x, generator, counts):
    return model.losses(x, generator, counts=counts)


def fit(
    model,
    data,
    cfg,
    seed,
    dest,
    device,
    fingerprint,
    *,
    loss_fn=_loss,
    monitor=diagnostics,
):
    spec = cfg["train"]
    check_schedule(spec, check_monitor=monitor is not None)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        params,
        lr=spec["lr"],
        weight_decay=spec["weight_decay"],
        fused=device.type == "cuda",
    )
    steps, batch = spec["steps_per_epoch"], spec["batch_size"]
    amp = spec["bf16"] and device.type == "cuda" and torch.cuda.is_bf16_supported()
    state = {"reference": None, "wait": 0, "lr": spec["lr"]}
    best_val = float("inf")
    best = None
    history = []
    latest = dest / "resume.pt"
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved["fingerprint"] != fingerprint:
            raise ValueError("Refusing to resume a different experiment")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        history, state, best = saved["history"], saved["schedule"], saved["best"]
        best_val = min(row["validation"] for row in history)
        del saved
    validation = data.plan(
        "valid",
        spec["validation_batches"],
        spec.get("validation_batch_size", batch),
        spec["validation_seed"],
    )
    saved_plan = np.load(dest.parent.parent / "validation.npy")
    np.testing.assert_array_equal(validation, saved_plan)
    fixed = list(data.batches(validation, device))
    print(
        f"seed={seed} start={len(history) + 1} bf16={amp} device={device}", flush=True
    )
    for epoch in range(len(history) + 1, spec["epochs"] + 1):
        if history and history[-1]["stop_reason"]:
            break
        start = time.monotonic()
        model.train()
        totals = torch.zeros(3, device=device)
        plans = data.plan("fit", steps, batch, [seed, epoch, 31])
        generator = torch.Generator(device=device).manual_seed(seed + 1000 * epoch)
        for i, (x, counts) in enumerate(data.batches(plans, device)):
            step = (epoch - 1) * steps + i + 1
            lr = (
                spec["lr"] * step / spec["warmup_steps"]
                if step <= spec["warmup_steps"]
                else state["lr"]
            )
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                dec, orth = loss_fn(model, x, generator, counts)
                loss = dec + spec["lambda_orth"] * orth
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, spec["grad_clip"])
            opt.step()
            totals += torch.stack((dec.detach(), orth.detach(), norm))
            if step == 1:
                print(
                    f"first loss={loss.item():.7g} grad={norm.item():.7g}", flush=True
                )
        model.eval()
        gen = torch.Generator(device=device).manual_seed(spec["validation_noise_seed"])
        with torch.inference_mode():
            val = float(
                torch.stack([loss_fn(model, x, gen, counts)[0] for x, counts in fixed])
                .double()
                .mean()
            )
        train, orth, grad = (totals / steps).tolist()
        if not np.isfinite([train, orth, grad]).all():
            raise FloatingPointError(f"Nonfinite training statistics in epoch {epoch}")
        stop = update_schedule(state, epoch, val, spec)
        if val < best_val:
            best_val = val
            best = {
                k: v.detach().to("cpu", copy=True)
                for k, v in model.state_dict().items()
            }
        row = {
            "epoch": epoch,
            "validation": val,
            "train": train,
            "orthogonal": orth,
            "grad_norm": grad,
            "lr": lr,
            "wait": state["wait"],
            "stop_reason": stop,
        }
        if monitor is not None and (epoch % spec["monitor"]["every"] == 0 or stop):
            row["monitor"] = monitor(model, data, cfg, device)
        row["seconds"] = time.monotonic() - start
        history.append(row)
        atomic_json_save(history, dest / "history.json")
        print(
            f"epoch={epoch} train={train:.7g} val={val:.8g} best={best_val:.8g} lr={lr:.6g} wait={state['wait']} seconds={row['seconds']:.2f}",
            flush=True,
        )
        if not stop and epoch % spec["checkpoint_every"] == 0:
            atomic_torch_save(
                {
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "best": best,
                    "history": history,
                    "schedule": state,
                    "fingerprint": fingerprint,
                },
                latest,
            )
        if stop:
            break
    if best is None or not history[-1]["stop_reason"]:
        raise RuntimeError("Training did not finish")
    model.load_state_dict(best)
    selected = min(history, key=lambda row: row["validation"])
    report = {
        "fingerprint": fingerprint,
        "best_epoch": selected["epoch"],
        "best_val": best_val,
        "epochs": len(history),
        "reason": history[-1]["stop_reason"],
        "bf16": amp,
    }
    if monitor is not None:
        report["monitor"] = monitor(model, data, cfg, device)
    atomic_torch_save(best, dest / "best.pt")
    atomic_json_save(report, dest / "fit.json")
    latest.unlink(missing_ok=True)
    print(f"Selected epoch {selected['epoch']}, validation {best_val:.8g}", flush=True)
