"""Fit matched MLPs to within-sample Pearson correlations without updating encoders."""

from __future__ import annotations

import copy
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.cli.train_pop_ae import check_schedule, stop_reason
from src.data.pop_dataset import sample_rows
from src.utils.io import atomic_json_save, atomic_torch_save


def _replace_input_with_means(probe, cfg):
    # Construct the entire Pop-FM probe first. Changing the first layer's width
    # up front would shift the random stream used for the output weights and bias.
    probe[1] = nn.Linear(cfg["preprocess"]["expected_genes"], probe[1].out_features)


def make_probe(cfg, *, pseudobulk=False):
    model = cfg["model"]
    width = (model["num_centers"] + 1) * model["latent_dim"]
    hidden = cfg["probe"]["hidden_dim"]
    genes = cfg["evaluation"]["genes"]
    probe = nn.Sequential(
        nn.Flatten(1),
        nn.Linear(width, hidden),
        nn.SiLU(),
        nn.Linear(hidden, genes * (genes - 1) // 2),
        nn.Tanh(),
    )
    if pseudobulk:
        _replace_input_with_means(probe, cfg)
    return probe


def batch_indices(pools, stream, batches, size, cells):
    """Each group is one uniform draw of a condition, then distinct cells within it."""
    rng = np.random.default_rng(stream)
    result = np.empty((batches, size, cells), dtype=np.int64)
    for rows in result.reshape(-1, cells):
        rows[:] = sample_rows(pools[rng.integers(len(pools))], cells, rng)
    return result


def mse_by_population(pred, target, valid):
    """All valid populations have equal weight, even with different eligible pairs."""
    count = valid.sum(-1)
    errors = (pred.float() - target).square().masked_fill(~valid, 0).sum(-1)
    return errors / count.clamp_min(1), count > 0


def initial_digest(probe):
    h = hashlib.sha256()
    for v in probe.state_dict().values():
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Fit:
    """One independently selected probe sharing its data stream with the other sources."""

    def __init__(self, initial, spec, device):
        self.model = copy.deepcopy(initial).to(device)
        self.opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=spec["lr"],
            weight_decay=spec["weight_decay"],
            fused=device.type == "cuda",
        )
        self.schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.opt,
            mode="min",
            patience=spec["lr_patience"] - 1,
            factor=spec["lr_factor"],
            threshold=spec["min_relative_improvement"],
            threshold_mode="rel",
            min_lr=spec["lr"] * spec["min_lr_ratio"],
        )
        self.best_loss = math.inf
        self.history = []
        self.steps = 0
        self.best = None

    def update(self, population, target, valid, n, amp, spec):
        self.steps += 1
        if self.steps <= spec["warmup_steps"]:
            self.opt.param_groups[0]["lr"] = (
                spec["lr"] * self.steps / spec["warmup_steps"]
            )
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast(population.device.type, dtype=torch.bfloat16, enabled=amp):
            pred = self.model(population)
        errors, _ = mse_by_population(pred, target, valid)
        loss = errors.sum() / n
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), spec["grad_clip"])
        self.opt.step()
        return errors.detach().sum()

    def finish_epoch(self, spec, train, val, count, draw_hash, started):
        if not math.isfinite(train) or not math.isfinite(val):
            raise FloatingPointError("Invalid prediction loss")
        record = {
            "epoch": len(self.history) + 1,
            "train": train,
            "validation": val,
            "updates": self.steps,
            "groups": count,
            "draw_sha256": draw_hash,
            "lr": self.opt.param_groups[0]["lr"],
            "seconds": time.monotonic() - started,
        }
        self.history.append(record)
        if val < self.best_loss:
            self.best_loss = val
            self.best_epoch = record["epoch"]
            self.best = {
                k: v.detach().to("cpu", copy=True)
                for k, v in self.model.state_dict().items()
            }
        if self.steps >= spec["warmup_steps"]:
            self.schedule.step(val)
        record["stop_reason"] = stop_reason(self.history, spec)
        return record["stop_reason"]


def validation_data(features, ids):
    """All validation inputs, targets and frozen representations are fixed."""
    values = {name: [] for name in features}
    targets = []
    masks = []
    first = next(iter(features))
    for batch in ids:
        pop, target, valid = features[first].batch(batch)
        targets.append(target)
        masks.append(valid)
        for name, cache in features.items():
            values[name].append(pop if name == first else cache.population(batch))
    return (
        {k: torch.cat(v) for k, v in values.items()},
        torch.cat(targets),
        torch.cat(masks),
    )


@torch.no_grad()
def validate(model, populations, target, valid, size):
    # The final validation batch has the same population count as every other one.
    pred = torch.cat([model(p) for p in populations.split(size)])
    errors, keep = mse_by_population(pred, target, valid)
    return float(errors[keep].mean())


def fit_probes(cfg, line, features, seed, fold_index, line_index, dest: Path, device):
    spec = cfg["train"]
    check_schedule(spec)
    amp = spec["bf16"] and device.type == "cuda" and torch.cuda.is_bf16_supported()
    if "pseudobulk" in features and len(features) != 1:
        raise ValueError("Train the pseudobulk control separately from frozen encoders")
    torch.manual_seed(seed)
    initial = make_probe(cfg)
    hashes = {}
    if "pseudobulk" in features:
        hashes["reference_initial_sha256"] = initial_digest(initial)
        _replace_input_with_means(initial, cfg)
        hashes["output_initial_sha256"] = initial_digest(initial[3])
    hashes["initial_sha256"] = initial_digest(initial)
    active = {name: Fit(initial, spec, device) for name in features}
    del initial
    size = spec["batch_size"]
    cells = cfg["cells"]
    vs = [seed, fold_index, line_index, 74]
    ids = batch_indices(line.validation, vs, spec["validation_batches"], size, cells)
    np.save(dest / "validation.npy", ids)
    val_pop, val_target, val_mask = validation_data(
        features, torch.from_numpy(ids).to(device)
    )
    if not val_mask.any():
        raise ValueError("No valid gene pairs in validation data")
    validation_hash = hashlib.sha256(ids).hexdigest()
    fits = {}
    cache_id = next(iter(features))
    for epoch in range(spec["epochs"]):
        started = time.monotonic()
        rows = batch_indices(
            line.train,
            [seed, fold_index, line_index, epoch, 31],
            spec["steps_per_epoch"],
            size,
            cells,
        )
        draw_hash = hashlib.sha256(rows).hexdigest()
        totals = {
            key: torch.zeros((), device=device, dtype=torch.float64) for key in active
        }
        n_total = torch.zeros((), device=device, dtype=torch.long)
        for batch in torch.from_numpy(rows).to(device).unbind():
            pop, target, valid = features[cache_id].batch(batch)
            n = valid.any(-1).sum()
            if not n:
                continue
            n_total += n
            for name, fit in active.items():
                values = pop if name == cache_id else features[name].population(batch)
                totals[name] += fit.update(values, target, valid, n, amp, spec)
        count = int(n_total)
        if count == 0:
            raise ValueError("No valid training populations in this epoch")
        results = []
        for name in tuple(active):
            fit = active[name]
            val = validate(fit.model, val_pop[name], val_target, val_mask, size)
            reason = fit.finish_epoch(
                spec, float(totals[name]) / count, val, count, draw_hash, started
            )
            results.append(f"{name}={val:.9g}" + (f" ({reason})" if reason else ""))
            if reason:
                folder = dest / name
                atomic_torch_save(fit.best, folder / "best.pt")
                atomic_json_save(fit.history, folder / "history.json")
                fits[name] = {
                    "best_epoch": fit.best_epoch,
                    "validation": fit.best_loss,
                    "epochs": epoch + 1,
                    "stop_reason": reason,
                    "updates": fit.steps,
                    **hashes,
                    "validation_sha256": validation_hash,
                }
                del active[name]
        print(
            f"epoch={epoch + 1} groups={count} seconds={time.monotonic() - started:.2f} "
            + " ".join(results),
            flush=True,
        )
        if not active:
            break
        cache_id = next(iter(active))
    if active:
        raise RuntimeError("Unfinished probe fit")
    return fits
