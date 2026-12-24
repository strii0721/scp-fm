"""One decoder call per test condition using the same noises as pooled scoring."""

import numpy as np
import torch

from src.data.pooled_sampling import Draw


def paired_noise(draw, size, width, rng_seed, split, seed, r, index):
    """Match the noise of each scored virtual cell without decoding unused cells."""
    out = np.empty((len(draw.keep), width), dtype=np.float32)
    for b in range(len(draw.batches)):
        key = [rng_seed, 1, split, seed, r, index]
        if b:
            key.append(b)
        noise = np.random.default_rng(key).standard_normal(
            (size, width), dtype=np.float32
        )
        positions = np.flatnonzero(draw.keep // size == b)
        out[positions] = noise[draw.keep[positions] % size]
    return out


@torch.inference_mode()
def reconstruct_full(model, pop, pooled_plan, seed, rng_seed, r, device):
    model.eval()
    inputs = getattr(pop.data, "full_test", None) or pop.data.test
    if inputs.keys() != pooled_plan.keys():
        raise ValueError("Inconsistent full-input conditions")
    result, plan = {}, {}
    for i, (label, draw) in enumerate(pooled_plan.items()):
        rows = inputs[label]
        if len(rows) < len(pop.data.test[label]) or len(set(rows)) != len(rows):
            raise ValueError("Invalid full test indices")
        x = torch.from_numpy(pop.data.x[rows]).unsqueeze(0).to(device)
        noise = paired_noise(
            draw, pop.cells, x.shape[-1], rng_seed, pop.split, seed, r, i
        )
        pred = model(x, torch.from_numpy(noise).unsqueeze(0).to(device))
        if pred.shape != (1, *noise.shape):
            raise ValueError("Wrong number of full-input predictions")
        result[label] = pred[0].cpu().numpy()
        plan[label] = Draw((rows,), np.arange(len(noise)))
    return result, plan
