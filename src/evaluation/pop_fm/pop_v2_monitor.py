"""Fixed validation-only draws for v2 checkpoint selection and descriptive diagnostics."""

from __future__ import annotations

import numpy as np
import torch

from src.data.pop_fm.pop_v2 import paired_batch
from src.evaluation.pop_fm.pop_latent import distance_matrix, nearest_weights
from src.evaluation.pop_fm.pop_monitor import validation_pairs


def _correlation(x):
    x = x - x.mean(1, keepdim=True)
    x = torch.nn.functional.normalize(x, dim=1)
    return x.transpose(1, 2) @ x


def validation_scores(pred, x, y, stats):
    def project(t):
        return (
            ((t - stats["mean"]) @ stats["components"].T @ stats["directions"]).sort(dim=1).values
        )

    def rms(t):
        return t.square().mean((1, 2)).sqrt()

    pg, px, py = (project(t) for t in (pred, x, y))
    diff = pg - py
    shift = diff.mean(1, keepdim=True)
    g, h = (t.index_select(2, stats["selected"]) for t in (pred, y))
    valid = h.amax(1) > h.amin(1)
    pairs = torch.triu(valid[:, None, :] & valid[:, :, None], diagonal=1)
    distance = (_correlation(g) - _correlation(h)).square()
    return {
        "generated_input_sw2": rms(pg - px),
        "generated_holdout_sw2": rms(diff),
        "observed_sw2": rms(px - py),
        "projected_mean": rms(shift),
        "centered_sw2": rms(diff - shift),
        "variance_mae": (g.var(1) - h.var(1)).abs().mean(1),
        "zero_mae": ((g == 0).float().mean(1) - (h == 0).float().mean(1)).abs().mean(1),
        "corr_rmse": ((distance * pairs).sum((1, 2)) / pairs.sum((1, 2)).clamp_min(1)).sqrt(),
    }


class Validation:
    """Stage fixed tensor batches once. No validation statistic is fitted to the test set."""

    def __init__(self, data, cfg, device):
        spec = self.spec = cfg["train"]["monitor"]
        n = spec["cells"]
        self.groups = []
        for li, line in enumerate(data.lines):
            stream = [spec["seed"], data.case_index, li]
            labels = sorted(set(line.valid) - {line.control})
            draws, noise = [], []
            for j, label in enumerate([*labels, line.control]):
                draws.append(validation_pairs(line.valid[label], spec, [*stream, j]))
                noise.append(
                    np.random.default_rng([*stream, j, 2]).standard_normal(
                        (spec["repeats"], n, data.gene_dim), dtype=np.float32
                    )
                )
            with np.load(line.stats_path) as f:
                stats = {
                    k: torch.as_tensor(
                        f[k], device=device, dtype=torch.float32 if k != "selected" else torch.long
                    )
                    for k in ("components", "directions", "mean", "selected")
                }
            x, y = (
                torch.as_tensor(line.x[idx], device=device) for idx in np.concatenate(draws, axis=1)
            )
            self.groups.append(
                (len(labels), stats, x, y, torch.as_tensor(np.concatenate(noise), device=device))
            )
        rng = np.random.default_rng([spec["seed"], data.case_index, 230])
        self.scale_samples = []
        for _ in range(cfg["model"]["scale_batches"]):
            x, lengths, _ = paired_batch(data, cfg["train"]["batch_size"], rng)
            self.scale_samples.append(
                (
                    torch.as_tensor(x[:, 0].copy(), device=device),
                    torch.as_tensor(lengths, device=device),
                )
            )

    @torch.inference_mode()
    def __call__(self, model, calibrate=True):
        model.eval()
        if calibrate:
            model.encoder.scale.fill_(1)
            features = torch.cat([model.encoder(x, n) for x, n in self.scale_samples])
            model.encoder.set_scale(features)
            model.decoder.scale.copy_(model.encoder.scale)
        totals, controls, usage, effective = [], [], [], []
        step = self.spec["batch_size"]
        reps = self.spec["repeats"]
        for count, stats, x, y, z in self.groups:
            cut = count * reps
            if model.encoder.method == "pop":
                w = model.encoder.assignments(model.encoder.input_norm(x[:cut]))
                usage.append(w.mean((0, 1)))
                effective.append(w.square().sum(2).reciprocal().mean())
            a, b = [], []
            scores = {}
            for start in range(0, len(x), step):
                sl = slice(start, start + step)
                p = model.encoder(x[sl])
                a.append(p.flatten(1))
                b.append(model.encoder(y[sl]).flatten(1))
                pred = model.decoder.sample(
                    p,
                    self.spec["cells"],
                    self.spec["ode_steps"],
                    self.spec["ode_method"],
                    noise=z[sl],
                )
                for k, val in validation_scores(pred, x[sl], y[sl], stats).items():
                    scores.setdefault(k, []).append(val)
            u, v = (
                torch.cat(chunks)[:cut].view(count, reps, -1).transpose(0, 1) for chunks in (a, b)
            )
            weights = nearest_weights(distance_matrix(u, v).cpu().numpy())
            line = {"recall_at_1": float(weights.diagonal(axis1=1, axis2=2).mean())}
            ctrl = {}
            for k, rows in scores.items():
                s = torch.cat(rows)
                line[k] = float(s[:cut].mean())
                ctrl[k] = float(s[cut:].mean())
            totals.append(line)
            controls.append(ctrl)
        result = {k: float(np.mean([entry[k] for entry in totals])) for k in totals[0]}
        result["control"] = {
            k: float(np.mean([entry[k] for entry in controls])) for k in controls[0]
        }
        if usage:
            result["center_weights"] = torch.stack(usage).mean(0).tolist()
            result["effective_centers"] = float(torch.stack(effective).mean())
        return result
