"""EXP_001. Contrast perturbation and control codes using a frozen Pop-FM encoder."""

from __future__ import annotations

import numpy as np
import torch

from src.data.pop_dataset import sampling_plan
from src.utils.io import atomic_json_save


def distances(x, y, control):
    """Compare opposite pools. Each row represents one flattened population matrix."""
    x0, y0 = control

    def squared(a, b):
        return (a - b).double().square().sum(dim=-1)

    wc, w0 = squared(x, y), squared(x0, y0)
    d = (squared(x, y0) + squared(y, x0)) / 2
    return {"Wc": wc, "W0": w0, "W": (wc + w0) / 2, "D": d}


def encode_pairs(encoder, line, ids, sizes, device):
    """Use nested prefixes of the same input and evaluation draws at every size."""
    samples = line.x[ids.reshape(2 * ids.shape[1], -1)]
    x = torch.from_numpy(samples).to(device)
    return {n: encoder(x[:, :n]).flatten(1).chunk(2) for n in sizes}


@torch.inference_mode()
def evaluate(encoder, data, cfg, dest, device):
    """Save ordered cell IDs and the four distances needed for each condition's R."""
    encoder.eval()
    ev = cfg["evaluation"]
    plans = {(line.name, label): (key, ids) for line, label, key, ids in sampling_plan(data, cfg)}
    rows = []
    for line in data.lines:
        labels = sorted(set(line.test) - {line.control})
        _, control_ids = plans[line.name, line.control]
        for start in range(0, ev["repeats"], ev["batch_size"]):
            section = slice(start, start + ev["batch_size"])
            # Each perturbation of this cell line uses exactly the same two control draws.
            control = encode_pairs(encoder, line, control_ids[:, section], ev["sizes"], device)
            for label in labels:
                key, ids = plans[line.name, label]
                pairs = encode_pairs(encoder, line, ids[:, section], ev["sizes"], device)
                for n, (x, y) in pairs.items():
                    fields = distances(x, y, control[n])
                    values = torch.stack(list(fields.values()), dim=1).cpu().numpy()
                    if not np.isfinite(values).all():
                        raise FloatingPointError(f"Non-finite distance: {line.name}, {label}, {n}")
                    for r, row in enumerate(values.tolist(), start):
                        rows.append(
                            dict(
                                line=line.name,
                                condition=label,
                                repeat=r,
                                cells=n,
                                sample_key=key,
                                **dict(zip(fields, row)),
                            )
                        )
        print(f"{data.case} {line.name}: {len(labels)} perturbations scored", flush=True)
    np.savez_compressed(dest / "draws.npz", **dict(plans.values()))
    atomic_json_save(rows, dest / "scores.json")
