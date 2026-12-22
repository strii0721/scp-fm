"""Reconstruct once for all four metrics and compare against both original samples."""

from __future__ import annotations

import gzip
import hashlib
import json
import time
from functools import lru_cache

import numpy as np
import torch

from src.evaluation.replay_inputs import (
    Inputs,
    atomic_npz,
    output,
    run_name,
    source,
    unit,
)
from src.evaluation.replay_models import load_model
from src.evaluation.replay_ot import assignment_cost
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.config import load_config


def directions(cfg, job):
    i = cfg["cases"].index(job["case"])
    spec, ev = cfg["preprocess"], cfg["evaluation"]
    lines = [d["name"] for d in spec["datasets"]]
    seed = spec["split_seed"] + 10 * lines.index(job["line"]) + i
    rng = np.random.default_rng([seed, cfg["replay"]["projection_stream"]])
    d = rng.standard_normal((spec["expected_genes"], ev["directions"]))
    return d / np.linalg.norm(d, axis=0, keepdims=True)


def scores(pred, observed, projections, projected_observed):
    """Return sliced and exact W2, [round, method, side]. Use FP64 transport costs."""
    ref = observed.double()
    gen = pred.double()
    dist = gen.square().sum(-1)[None, :, :, None] + ref.square().sum(-1)[:, :, None, :]
    cost = (dist - 2 * (gen[None] @ ref.transpose(-2, -1))).clamp_min_(0).cpu().numpy()
    w2 = np.array([[np.sqrt(assignment_cost(mat)[0]) for mat in side] for side in cost])
    diff = projections.sort(dim=1).values[None] - projected_observed.sort(dim=2).values
    sw2 = diff.square().mean(dim=(-2, -1)).sqrt().cpu().numpy()
    return np.stack([sw2.T, w2.T], axis=1)


def reference_sw2(projected, fixed, positions, chunk):
    """Each assignment of reference indices gives a single 128-cell sample, not a mean."""
    target = projected[fixed].transpose(-1, -2).contiguous().sort(dim=-1).values
    out = projected.new_empty((*positions.shape[:2], 2))
    for r, indices in enumerate(positions):
        for i in range(0, len(indices), chunk):
            part = slice(i, i + chunk)
            points = (
                projected[indices[part]]
                .transpose(1, 2)
                .contiguous()
                .sort(dim=-1)
                .values
            )
            for side in range(2):
                out[r, part, side] = (
                    (points - target[side, r]).square().mean(dim=(1, 2)).sqrt()
                )
    return out.cpu().numpy()


def save_generated(path, x):
    # Retain full gene vectors for subsequent rescoring without another forward pass.
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wb", compresslevel=1) as f:
        np.save(f, x, allow_pickle=False)
    tmp.replace(path)
    return checksum(path)


def reconstruct(cfg, job, x, model, folder, device):
    """Replay the saved job's noise stream and generation parameters, in original batches."""
    opt = load_config(folder / "config.yaml")
    ev = opt["evaluation"]
    rows = {
        row["repeat"]: row
        for row in json.loads((folder / "scores.json").read_text())
        if row["sample_key"] == job["sample_key"]
    }
    rng = np.random.default_rng(
        [ev["seed"], job["seed"], cfg["cases"].index(job["case"]), job["index"], 20]
    )
    pred = []
    for offset in range(0, len(x), ev["batch_size"]):
        cells = x[offset : offset + ev["batch_size"]]
        noise = rng.standard_normal(cells.shape, dtype=np.float32)
        for j, z in enumerate(noise):
            if hashlib.sha256(z).hexdigest() != rows[offset + j]["noise_hash"]:
                raise ValueError(f"Noise mismatch at {folder} {job}")
        pred.append(
            model.reconstruct_from_population(
                cells,
                cfg["cells"],
                ev["ode_steps"],
                ev["ode_method"],
                noise=torch.from_numpy(noise).to(device),
            )
        )
    archived = np.array(
        [
            [rows[r]["generated_input_sw2"], rows[r]["generated_holdout_sw2"]]
            for r in range(len(x))
        ]
    )
    return torch.cat(pred), archived


@torch.inference_mode()
def evaluate(cfg, jobs, device):
    if torch.get_float32_matmul_precision() != "highest":
        raise RuntimeError("Expected full FP32 matrix products")
    data = Inputs(cfg)
    dest = output(cfg) / "runs"

    def tensor(x):
        return torch.from_numpy(x).to(device)

    @lru_cache(maxsize=1)
    def models(name):
        paths = [source(cfg, m) / "runs" / name for m in cfg["sources"]]
        return [(p, load_model(p, device)) for p in paths]

    @lru_cache(maxsize=3)
    def axes(case, line):
        d = directions(cfg, {"case": case, "line": line})
        return tensor(d)

    for job in jobs:
        path = unit(dest, job)
        path.mkdir(parents=True, exist_ok=True)
        target = path / "replay.npz"
        if target.exists():
            continue
        t = time.monotonic()
        cells, basis, fixed, positions, original = data.get(job)
        raw = tensor(cells)
        mu = tensor(basis["mean"])
        pc = tensor(basis["components"]).T
        dirs = tensor(basis["directions"])
        full_dirs = axes(job["case"], job["line"])
        ids = tensor(fixed)
        pos = tensor(positions)
        lower = (raw - mu) @ pc
        coords = [lower, raw]
        projections = [lower.double() @ dirs, raw.double() @ full_dirs]
        real = np.stack(
            [
                reference_sw2(
                    pr, ids, pos, cfg["evaluation"]["reference"]["batch_size"]
                )
                for pr in projections
            ],
            axis=2,
        )
        err = float(abs(real[:, :, 0] - original).max())
        if err > cfg["replay"]["reference_atol"] or not np.isfinite(real).all():
            raise ValueError(f"Archived reference mismatch: {job} {err}")
        observed = [c[ids] for c in coords]
        projected = [p[ids] for p in projections]
        values, files, gaps = [], [], []
        for folder, model in models(run_name(job)):
            pred, archived = reconstruct(
                cfg, job, observed[1][0], model, folder, device
            )
            low = (pred - mu) @ pc
            a = scores(low, observed[0], low.double() @ dirs, projected[0])
            c = scores(pred, observed[1], pred.double() @ full_dirs, projected[1])
            if not np.isfinite(a).all() or not np.isfinite(c).all():
                raise ValueError(f"Invalid scores: {job}")
            gaps.append(np.abs(a[:, 0] - archived))
            values.append(np.concatenate((a, c), axis=1))
            files.append(
                save_generated(
                    path / (folder.parent.parent.name + ".npy.gz"), pred.cpu().numpy()
                )
            )
        atomic_npz(
            target,
            model=np.stack(values),
            real=real,
            reference_gap=err,
            draw_gap=np.stack(gaps),
            generated_sha256=np.array(files),
        )
        print(
            f"Scored {run_name(job)} {job['sample_key']} A-gap={np.max(gaps):.3g} ref-gap={err:.3g} elapsed={time.monotonic() - t:.1f}s",
            flush=True,
        )
