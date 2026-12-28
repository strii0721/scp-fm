"""Train only the encoder, using one condition and eighteen queries per step."""

import math
import socket
import time

import numpy as np
import torch

from src.cli.pop_fm.reconstruction.refine_train import update_schedule
from src.data.pop_fm.encoder_inputs import train_plan, validation_plan
from src.data.pop_fm.encoder_simulation import coefficients, shuffled, simulate
from src.nn.pop_fm.alpha.encoder_study import build_encoder, encode, retrieval_loss
from src.review.epsilon.shared import hash_array, read, save, sha, tag
from src.utils.io import atomic_torch_save


class Validation:
    def __init__(self, lines, cfg, device):
        bank, ids, masks = validation_plan(lines, cfg)
        self.plan = tag([hash_array(ids), hash_array(masks)])
        self.bank, self.ids, self.masks = [
            torch.from_numpy(x).to(device) for x in (bank, ids, masks)
        ]
        self.batch = cfg["runtime"]["validation_batch"]
        self.coefs = coefficients(cfg["study"]["retrieval"], device, torch.float32)

    @torch.inference_mode()
    def evaluate(self, model, amp):
        model.eval()
        total = torch.zeros(3, dtype=torch.float64, device=self.bank.device)
        for j in range(0, len(self.ids), self.batch):
            s = slice(j, j + self.batch)
            x = self.bank.index_select(0, self.ids[s].reshape(-1)).view(
                len(self.ids[s]), self.ids.shape[1], -1
            )
            pop = simulate(x, self.masks[s], self.coefs)
            codes = encode(model, pop, mixed=amp)
            total += retrieval_loss(codes).mean((-1, -2)).double().sum(0)
            del pop, codes
        return (total / len(self.ids)).cpu().tolist()


def training_examples(lines, cfg, seed, epoch, device, coefs):
    plan, masks = train_plan(lines, cfg, seed, epoch)
    masks = torch.from_numpy(masks).to(device)
    chunk = cfg["runtime"]["host_chunk"]
    random = torch.Generator(device=device).manual_seed(seed + 1000 * epoch)
    for j in range(0, len(plan), chunk):
        items = plan[j : j + chunk]
        host = np.stack([lines[li].x[rows] for li, rows in items])
        raw = torch.from_numpy(host).to(device)
        for k in range(len(items)):
            pop = simulate(raw[k : k + 1], masks[j + k : j + k + 1], coefs)
            yield shuffled(pop, random)


def fit(lines, cfg, method, seed, dest, signature, revision, device):
    run_id = tag([signature, method, seed])
    stamp = dest / "trained.json"
    checkpoint = dest / "best.pt"
    latest = dest / "resume.pt"
    if stamp.exists():
        record = read(stamp)
        if record["run_id"] != run_id or record["sha256"] != sha(checkpoint):
            raise ValueError(f"Inconsistent existing run {dest}")
        print("Already complete:", dest)
        return
    dest.mkdir(parents=True, exist_ok=True)
    spec = cfg["train"]
    if spec["batch_size"] != 1 or spec["lambda_orth"] != 0:
        raise ValueError("The encoder study uses retrieval loss only")
    model = build_encoder(cfg, method, seed).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params,
        lr=spec["lr"],
        weight_decay=spec["weight_decay"],
        fused=device.type == "cuda",
    )
    mixed = spec["bf16"] and device.type == "cuda"
    if mixed and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use a GPU supporting native BF16")
    schedule = {"reference": None, "wait": 0, "lr": spec["lr"]}
    history = []
    best_loss = math.inf
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["run_id"] != run_id:
            raise ValueError("Configuration differs from resume checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, schedule = state["history"], state["schedule"]
        best_loss = min(r["validation"] for r in history)
        del state
    held = Validation(lines, cfg, device)
    metadata = {
        "method": method,
        "seed": seed,
        "revision": revision,
        "run_id": run_id,
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "parameters": sum(p.numel() for p in params),
        "validation_plan": held.plan,
        "validation_examples": len(held.ids),
        "bf16": mixed,
    }
    print(metadata, flush=True)
    for epoch in range(len(history) + 1, spec["epochs"] + 1):
        if history and history[-1]["stop_reason"]:
            break
        start = time.monotonic()
        model.train()
        total = torch.zeros(4, device=device)
        steps = spec["steps_per_epoch"]
        for i, (pop, order) in enumerate(
            training_examples(lines, cfg, seed, epoch, device, held.coefs)
        ):
            step = (epoch - 1) * steps + i + 1
            lr = (
                spec["lr"] * step / spec["warmup_steps"]
                if step <= spec["warmup_steps"]
                else schedule["lr"]
            )
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            codes = encode(model, pop, mixed=mixed)
            task_loss = retrieval_loss(codes, order).mean((0, 2, 3))
            task_loss.mean().backward()
            norm = torch.nn.utils.clip_grad_norm_(params, spec["grad_clip"])
            optimizer.step()
            total[:3] += task_loss.detach()
            total[3] += norm.detach()
            if step == 1:
                print(
                    f"First step: loss={task_loss.detach().tolist()}, grad={float(norm):g}",
                    flush=True,
                )
            del codes, task_loss, pop
        losses = (total / steps).cpu().tolist()
        if not all(map(math.isfinite, losses)):
            raise FloatingPointError("Non-finite loss or gradient")
        val_tasks = held.evaluate(model, mixed)
        value = sum(val_tasks) / len(val_tasks)
        stop = update_schedule(schedule, epoch, value, spec)
        if value < best_loss:
            best_loss = value
            atomic_torch_save(
                {"run_id": run_id, "epoch": epoch, "model": model.state_dict()},
                checkpoint,
            )
        row = {
            "epoch": epoch,
            "train": losses[:3],
            "gradient_norm": losses[-1],
            "validation": value,
            "validation_tasks": val_tasks,
            "lr": lr,
            "wait": schedule["wait"],
            "stop_reason": stop,
            "seconds": time.monotonic() - start,
        }
        history.append(row)
        save(dest / "history.json", history)
        print(
            f"{method}:{seed} epoch={epoch} validation={value:.8f} best={best_loss:.8f} "
            f"wait={schedule['wait']} seconds={row['seconds']:.2f} stop={stop}",
            flush=True,
        )
        if stop or epoch % spec["checkpoint_every"] == 0:
            atomic_torch_save(
                {
                    "run_id": run_id,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "history": history,
                    "schedule": schedule,
                },
                latest,
            )
        if stop:
            break
    best = min(history, key=lambda r: r["validation"])
    stored = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if best["epoch"] != stored["epoch"] or stored["run_id"] != run_id:
        raise RuntimeError("Wrong selected checkpoint")
    save(
        stamp,
        dict(
            **metadata,
            epochs=len(history),
            best_epoch=best["epoch"],
            best_loss=best["validation"],
            stop_reason=history[-1]["stop_reason"],
            sha256=sha(checkpoint),
        ),
    )
    latest.unlink(missing_ok=True)
