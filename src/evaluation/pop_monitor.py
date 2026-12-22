"""Fixed validation diagnostics for training. No test draws or model selection."""

from __future__ import annotations

import numpy as np
import torch

from src.data.pop_dataset import sample_pair
from src.evaluation.pop_fm_eval import DISTANCES, projections, rms
from src.evaluation.pop_latent import LatentEvaluator, encode_pairs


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
        _check_pool(line.valid[line.control], spec, f"{line.name}/{line.control}")
        for label in _perturbations(line):
            _check_pool(line.valid[label], spec, f"{line.name}/{label}")


def validation_pairs(pool, spec, stream):
    """Partition once per condition, then sample repeatedly from disjoint halves."""
    _check_pool(pool, spec, "two disjoint monitoring samples")
    shuffled = np.random.default_rng([*stream, 0]).permutation(pool)
    halves = np.array_split(shuffled, 2)
    return sample_pair(halves, spec["cells"], spec["repeats"], [*stream, 1])


@torch.inference_mode()
def monitor(model, data, spec, device):
    """Monitor retrieval on knockdowns. Report control distances separately."""
    model.eval()
    n = spec["cells"]
    lines, controls = [], []
    for li, line in enumerate(data.lines):
        stream = [spec["seed"], data.case_index, li]
        with np.load(line.stats_path) as stored:
            axes = {key: stored[key] for key in ("mean", "components", "directions")}
        labels = _perturbations(line)
        ids, noises, pairs = [], [], []
        cvae = "generation_seed" in spec
        for j, label in enumerate([*labels, line.control]):
            plan = validation_pairs(line.valid[label], spec, [*stream, j])
            ids.append(plan)
            if label != line.control:
                pairs.append(encode_pairs(model.encoder, line, plan, [n], device)[n])
            if not cvae:
                noises.append(
                    np.random.default_rng([*stream, j, 2]).standard_normal(
                        (spec["repeats"], n, line.x.shape[-1]), dtype=np.float32
                    )
                )
        a, b = (torch.stack([p[side] for p in pairs], dim=1) for side in range(2))
        recall = float(LatentEvaluator.score(a, b).mean())
        x, y = line.x[np.concatenate(ids, axis=1)]
        inputs = torch.from_numpy(x).to(device)
        if cvae:
            # Keep generation independent of the fixed cell pairs and posterior noise.
            base = [spec["generation_seed"], data.case_index, li]
            prior, detection, gamma = (np.random.default_rng([*base, k]) for k in range(3))
            z = prior.standard_normal((*x.shape[:2], model.decoder.model_dim), dtype=np.float32)
            pred = model.reconstruct_from_population(
                inputs, n, noise=torch.from_numpy(z).to(device),
                detection_rng=detection, gamma_rng=gamma,
            )
        else:
            pred = model.reconstruct_from_population(
                inputs, n, spec["ode_steps"], spec["ode_method"],
                noise=torch.from_numpy(np.concatenate(noises)).to(device),
            )
        px, py, pg = (projections(batch, axes) for batch in (x, y, pred.cpu().numpy()))
        scores = {
            "generated_input_sw2": rms(pg - px),
            "generated_holdout_sw2": rms(pg - py),
            "observed_sw2": rms(px - py),
        }
        cut = len(labels) * spec["repeats"]
        lines.append({"recall_at_1": recall, **{k: v[:cut].mean() for k, v in scores.items()}})
        controls.append({k: v[cut:].mean() for k, v in scores.items()})
    result = {k: float(np.mean([row[k] for row in lines])) for k in ("recall_at_1", *DISTANCES)}
    result["control"] = {k: float(np.mean([row[k] for row in controls])) for k in DISTANCES}
    return result
