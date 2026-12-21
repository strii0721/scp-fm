"""EXP_003. Compare paired population matrices using a frozen encoder."""

from __future__ import annotations

import numpy as np
import torch

from src.utils.io import atomic_json_save


def sample_pair(pools, n, repeats, stream):
    """One ordered draw per pool and round. Smaller samples use its prefixes."""
    left, right = pools
    if any(len(np.unique(p)) != len(p) or len(p) < n for p in pools):
        raise ValueError("Need enough unique cells in each held-out pool")
    if np.intersect1d(left, right).size:
        raise ValueError("Input and evaluation pools overlap")
    rng = np.random.default_rng([*stream, 1])
    ids = np.array([[rng.choice(pool, n, replace=False) for _ in range(repeats)] for pool in pools])
    # A separate reproducible stream for each pool and round, independent of batch size.
    rng = np.random.default_rng([*stream, 2])
    shuffle = rng.integers(2**63, size=(2, repeats), dtype=np.uint64)
    return ids, shuffle


def sampling_plan(data, cfg):
    """No method or training seed in this stream. A fold has one shared control per line."""
    ev = cfg["evaluation"]
    for li, line in enumerate(data.lines):
        for j, label in enumerate(sorted(line.test)):
            key = f"line{li}_condition{j}"
            stream = [ev["seed"], data.case_index, li, j]
            ids, shuffle = sample_pair(line.test[label], cfg["cells"], ev["repeats"], stream)
            yield line, label, key, ids, shuffle


def permute_genes(batch, seeds):
    """Independently permute cells in each gene column without altering any values."""
    if batch.ndim != 3 or len(batch) != len(seeds):
        raise ValueError("Expected a seed per population")
    result = np.empty_like(batch)
    for out, x, seed in zip(result, batch, seeds, strict=True):
        # Keep the axis to be shuffled contiguous for the 6,836 gene columns.
        out.T[:] = np.random.default_rng(seed).permuted(np.ascontiguousarray(x.T), axis=1)
    return result


def squared(x):
    return x.double().square().sum(dim=-1)


def distances(x, y, control=None):
    """Arguments are flattened matrices, one row per repeat. No cross-model distances."""
    within = squared(x - y)
    result = {"within": within}
    if control is not None:
        a, b = control
        w0 = squared(a - b)
        w = (within + w0) / 2
        d = (squared(x - b) + squared(y - a)) / 2
        result.update(control_within=w0, W=w, D=d, difference=d - w, D_gt_W=(d > w).double())
    return result


def changes(dx, dy):
    """Disentangle change magnitude from agreement across the two held-out pools."""
    return {
        "H": (squared(dx) + squared(dy)) / 2,
        "inner": (dx.double() * dy.double()).sum(dim=-1),
    }


def score_batch(encoder, line, ids, seeds, ev, device, control, raw):
    count = ids.shape[1]
    samples = line.x[ids.reshape(2 * count, -1)]
    sizes = ev["sizes"]
    full = sizes[-1]
    x = torch.from_numpy(samples).to(device)
    codes = {n: encoder(x[:, :n]).flatten(1) for n in sizes}
    original = codes[full]
    reverse = encoder(x.flip(1)).flatten(1)
    err = (original - reverse).abs().amax(dim=1).reshape(2, count).amax(0)
    if not torch.isfinite(err).all() or err.max() > ev["order_atol"]:
        raise ValueError(f"Row permutation changed the population code: {err.max().item()}")
    shuffled = permute_genes(samples, seeds.reshape(-1))
    shift = original - encoder(torch.from_numpy(shuffled).to(device)).flatten(1)
    if raw and shift.abs().max() > ev["mean_atol"]:
        raise ValueError("Column permutation changed the raw expression mean")
    metrics = {}
    for n, code in codes.items():
        reference = None if control is None else control[n].chunk(2)
        fields = distances(*code.chunk(2), reference)
        if n == full:
            fields.update(**changes(*shift.chunk(2)), order_max_abs=err)
        values = torch.stack(list(fields.values()), dim=1).cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("Non-finite latent score")
        metrics[n] = [dict(zip(fields, row)) for row in values.tolist()]
    return metrics, codes


@torch.inference_mode()
def evaluate(encoder, data, cfg, method, dest, device):
    """Input and evaluation pools are both encoded here. The decoder is never called."""
    encoder.eval()
    ev = cfg["evaluation"]
    plans = {
        (line.name, label): (key, ids, seeds)
        for line, label, key, ids, seeds in sampling_plan(data, cfg)
    }
    rows, draws = [], {}
    for line in data.lines:
        references = {}
        labels = [line.control, *sorted(set(line.test) - {line.control})]
        for label in labels:
            key, ids, seeds = plans[line.name, label]
            draws[key], draws[key + "_shuffle"] = ids, seeds
            is_control = label == line.control
            for start in range(0, ev["repeats"], ev["batch_size"]):
                section = slice(start, start + ev["batch_size"])
                batch, codes = score_batch(
                    encoder,
                    line,
                    ids[:, section],
                    seeds[:, section],
                    ev,
                    device,
                    None if is_control else references[start],
                    method == "raw",
                )
                if is_control:
                    references[start] = codes
                for n, records in batch.items():
                    for r, scores in enumerate(records, start):
                        rows.append(
                            dict(
                                line=line.name,
                                condition=label,
                                control=is_control,
                                repeat=r,
                                cells=n,
                                sample_key=key,
                                **scores,
                            )
                        )
        print(f"{data.case} {line.name}: {len(labels)} conditions scored", flush=True)
    np.savez_compressed(dest / "draws.npz", **draws)
    atomic_json_save(rows, dest / "scores.json")
