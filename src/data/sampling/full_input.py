"""One decoder call per test condition, optionally paired with pooled scoring."""

import numpy as np
import torch

from src.data.sampling.pooled_sampling import Draw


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
def reconstruct_full(
    model,
    pop,
    pooled_plan,
    seed,
    rng_seed,
    r,
    device,
    *,
    output_cells=None,
    condition=None,
):
    """Encode all real cells once. A paired plan or an explicit count sets output size.

    Direct inference draws exactly M noise vectors, including when M differs
    from both the training size and the measured count. Keep the original
    condition index so selecting a single label preserves its random stream.
    """
    inputs = getattr(pop.data, "full_test", None) or pop.data.test
    if not inputs or inputs.keys() != pop.data.test.keys():
        raise ValueError("Missing full-input conditions")
    if condition is not None and condition not in inputs:
        raise ValueError(f"Unknown test condition: {condition}")
    if pooled_plan is None:
        if output_cells != "observed" and (
            type(output_cells) is not int or output_cells < 1
        ):
            raise ValueError("Expected a positive output count or 'observed'")
        labels = sorted(inputs)
    else:
        if output_cells is not None:
            raise ValueError("A paired plan already specifies the output count")
        if inputs.keys() != pooled_plan.keys():
            raise ValueError("Inconsistent full-input conditions")
        labels = list(pooled_plan)
    model.eval()
    result, plan = {}, {}
    for i, label in enumerate(labels):
        if condition is not None and label != condition:
            continue
        rows = inputs[label]
        if (
            not len(rows)
            or len(set(rows)) != len(rows)
            or not set(pop.data.test[label]).issubset(rows)
        ):
            raise ValueError("Invalid full test indices")
        x = torch.from_numpy(pop.data.x[rows]).unsqueeze(0).to(device)
        if pooled_plan is None:
            count = len(rows) if output_cells == "observed" else output_cells
            rng = np.random.default_rng([rng_seed, 1, pop.split, seed, r, i])
            noise = rng.standard_normal((count, x.shape[-1]), dtype=np.float32)
        else:
            noise = paired_noise(
                pooled_plan[label],
                pop.cells,
                x.shape[-1],
                rng_seed,
                pop.split,
                seed,
                r,
                i,
            )
        pred = model(x, torch.from_numpy(noise).unsqueeze(0).to(device))
        if pred.shape != (1, *noise.shape):
            raise ValueError("Wrong number of full-input predictions")
        values = pred[0].cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite reconstruction for {label}")
        result[label] = values
        plan[label] = Draw((rows,), np.arange(len(noise)))
    return result, plan
