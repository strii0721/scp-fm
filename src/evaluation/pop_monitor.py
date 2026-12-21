"""Fixed validation diagnostics for training. No test draws or model selection."""

from __future__ import annotations

import numpy as np
import torch

from src.data.pop_dataset import sample_pair
from src.evaluation.pop_fm_eval import DISTANCES, projections, rms
from src.evaluation.pop_latent import distances, encode_pairs


def _check_pool(pool, spec, name):
    n = 0 if pool is None else len(pool)
    required = 2 * spec["cells"]
    if n < required:
        raise ValueError(f"Too few validation cells for {name}: need {required}, got {n}")


def _perturbations(line):
    labels = sorted(set(line.valid) - {line.control})
    if not labels:
        raise ValueError(f"No validation perturbations for {line.name}")
    return labels


def check_monitor_pools(data, spec):
    """Check the same controls and perturbations used by monitor before optimization."""
    for line in data.lines:
        _check_pool(line.validation_control, spec, f"{line.name}/{line.control}")
        for label in _perturbations(line):
            _check_pool(line.valid[label], spec, f"{line.name}/{label}")


def validation_pairs(pool, spec, stream):
    """Partition once per condition, then sample repeatedly from disjoint halves."""
    _check_pool(pool, spec, "two disjoint monitoring samples")
    shuffled = np.random.default_rng([*stream, 0]).permutation(pool)
    halves = np.array_split(shuffled, 2)
    return sample_pair(halves, spec["cells"], spec["repeats"], [*stream, 1])


def _mean(rows, field):
    values = [row[field] for row in rows if row[field] is not None]
    return float(np.mean(values)) if values else None


@torch.inference_mode()
def monitor(model, data, spec, device):
    """Average over fixed pairs, then perturbations within each line, then lines."""
    model.eval()
    n = spec["cells"]
    lines = []
    undefined = []
    for li, line in enumerate(data.lines):
        stream = [spec["seed"], data.case_index, li]
        control_ids = validation_pairs(line.validation_control, spec, [*stream, 0])
        control = encode_pairs(model.encoder, line, control_ids, [n], device)[n]
        with np.load(line.stats_path) as stored:
            axes = {key: stored[key] for key in ("mean", "components", "directions")}
        rows = []
        for j, label in enumerate(_perturbations(line), 1):
            ids = validation_pairs(line.valid[label], spec, [*stream, j])
            pairs = encode_pairs(model.encoder, line, ids, [n], device)[n]
            d = distances(*pairs, control)
            w, cross = (float(d[key].mean()) for key in ("W", "D"))
            if not np.isfinite([w, cross]).all():
                raise FloatingPointError(f"Invalid validation distances for {line.name}/{label}")
            if w == 0:
                undefined.append([line.name, label])
            x, y = line.x[ids[0]], line.x[ids[1]]
            noise = np.random.default_rng([*stream, j, 2]).standard_normal(
                x.shape, dtype=np.float32
            )
            generated = model.reconstruct_from_population(
                torch.from_numpy(x).to(device),
                n,
                spec["ode_steps"],
                spec["ode_method"],
                noise=torch.from_numpy(noise).to(device),
            )
            px, py = projections(x, axes), projections(y, axes)
            pred = projections(generated.cpu().numpy(), axes)
            rows.append(
                {
                    "R": (cross - w) / w if w else None,
                    "generated_input_sw2": float(rms(pred - px).mean()),
                    "generated_holdout_sw2": float(rms(pred - py).mean()),
                    "observed_sw2": float(rms(px - py).mean()),
                }
            )
        lines.append({key: _mean(rows, key) for key in ("R", *DISTANCES)})

    result = {key: _mean(lines, key) for key in DISTANCES}
    # Do not silently drop a whole line when its latent distances are undefined.
    result["R"] = None if any(row["R"] is None for row in lines) else _mean(lines, "R")
    result["undefined_R"] = undefined
    return result
