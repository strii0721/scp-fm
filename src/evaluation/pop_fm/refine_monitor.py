"""Fixed internal validation only. These metrics never select a checkpoint."""

import numpy as np
import torch

from src.evaluation.pop_fm.pop_fm_eval import DISTANCES, projections, rms
from src.evaluation.pop_fm.pop_latent import nearest_weights
from src.evaluation.pop_fm.pop_monitor import validation_pairs


@torch.inference_mode()
def diagnostics(model, data, cfg, device):
    model.eval()
    spec = cfg["train"]["monitor"]
    batch = cfg["train"]["monitor_batch"]
    n, repeats = spec["cells"], spec["repeats"]
    perturbations, controls = [], []
    for li, line in enumerate(data.lines):
        labels = sorted(set(line.valid) - {line.control})
        plans = [
            validation_pairs(line.valid[key], spec, [spec["seed"], li, j])
            for j, key in enumerate([*labels, line.control])
        ]
        ids = np.concatenate(plans, axis=1)
        encodings, errors = [], []
        for start in range(0, ids.shape[1], batch):
            x, y = line.x[ids[:, start : start + batch]]
            a, b = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
            encodings.append(model.encoder(torch.cat([a, b])).flatten(1).chunk(2))
            noise = None
            if data.shared_noise:
                rng = np.random.default_rng([spec["seed"], li, start, 2])
                noise = torch.from_numpy(
                    rng.standard_normal((len(x), n, data.genes), dtype=np.float32)
                ).to(device)
            z = model.generate(a, noise, [0, li, start])["pop"].cpu().numpy()
            px, py, pz = [projections(values, line.stats) for values in (x, y, z)]
            errors.append(np.stack([rms(pz - px), rms(pz - py), rms(px - py)], axis=1))
        cut = len(labels) * repeats
        q, k = [
            torch.cat([pair[side] for pair in encodings])[:cut]
            .reshape(len(labels), repeats, -1)
            .transpose(0, 1)
            .double()
            for side in (0, 1)
        ]
        distances = torch.cdist(q, k).cpu().numpy()
        hit = nearest_weights(distances).diagonal(axis1=1, axis2=2).mean()
        scores = np.concatenate(errors)
        perturbations.append([hit, *scores[:cut].mean(0)])
        controls.append(scores[cut:].mean(0))
    result = dict(
        zip(
            ["recall_at_1", *DISTANCES],
            np.mean(perturbations, axis=0).tolist(),
            strict=True,
        )
    )
    result["control"] = dict(
        zip(DISTANCES, np.mean(controls, axis=0).tolist(), strict=True)
    )
    return result
