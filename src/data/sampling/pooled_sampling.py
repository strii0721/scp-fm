"""Independent repeated input batches and a uniform subset of the pooled outputs."""

import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class Draw:
    batches: tuple[np.ndarray, ...]
    keep: np.ndarray


def evaluation_draw(rows, target, size, *, split, round_id, index, random_seed):
    pool = np.asarray(rows, dtype=np.int64)
    if (
        pool.ndim != 1
        or not len(pool)
        or type(target) is not int
        or target < 1
        or size < 1
    ):
        raise ValueError("Invalid cell counts")
    # Strict inequality even when target is an exact multiple of the batch size.
    repeats = target // size + 1
    batches = []
    for b in range(repeats):
        if len(pool) <= size:
            batches.append(pool)
            continue
        key = [random_seed, 0, split, round_id, index]
        if b:
            key.append(b)
        rng = np.random.default_rng(key)
        batches.append(rng.choice(pool, size, replace=False))
    rng = np.random.default_rng([random_seed, 2, split, round_id, index])
    take = rng.choice(repeats * size, target, replace=False)
    return Draw(tuple(batches), take)


def make_plan(pop, spec, rng_seed, r):
    plan = {}
    for i, label in enumerate(sorted(pop.data.test)):
        rows = pop.data.test[label]
        count = spec["target_cells"]
        target = len(rows) if count == "observed" else count
        draw = evaluation_draw(
            rows,
            target,
            pop.cells,
            split=pop.split,
            round_id=r,
            index=i,
            random_seed=rng_seed,
        )
        np.testing.assert_array_equal(draw.batches[0], pop.inputs[r][label])
        plan[label] = draw
    return plan


@torch.inference_mode()
def reconstruct(model, pop, plan, seed, rng_seed, r, device, batch_size):
    """Run equal-length inputs together. Each batch has independent decoder noise."""
    if batch_size < 1:
        raise ValueError("Invalid generation batch size")
    model.eval()
    x = pop.data.x
    jobs = defaultdict(list)
    result = {}
    for i, (label, draw) in enumerate(plan.items()):
        result[label] = np.empty((len(draw.keep), x.shape[-1]), dtype=np.float32)
        for b, rows in enumerate(draw.batches):
            jobs[len(rows)].append((i, label, b, rows))
    for group in jobs.values():
        for offset in range(0, len(group), batch_size):
            work = group[offset : offset + batch_size]
            inputs = np.stack([x[rows] for _, _, _, rows in work])
            noise = np.empty((len(work), pop.cells, x.shape[-1]), dtype=np.float32)
            for j, (i, _, b, _) in enumerate(work):
                key = [rng_seed, 1, pop.split, seed, r, i]
                if b:
                    key.append(b)
                np.random.default_rng(key).standard_normal(
                    noise[j].shape, dtype=np.float32, out=noise[j]
                )
            values = model(
                torch.from_numpy(inputs).to(device), torch.from_numpy(noise).to(device)
            )
            if values.shape != noise.shape:
                raise ValueError("Wrong decoder output size")
            # Sample by position in the concatenation without materializing a second copy.
            for block, (_, label, b, _) in zip(values.cpu().numpy(), work, strict=True):
                keep = plan[label].keep
                dest = np.flatnonzero(keep // pop.cells == b)
                result[label][dest] = block[keep[dest] % pop.cells]
    return result


def _offsets(arrays):
    return np.cumsum([0, *map(len, arrays)], dtype=np.int64)


def save_output(path: Path, predictions, plan):
    """Store exact scored values, source indices and selected virtual positions."""
    labels = list(plan)
    batches = [b for d in plan.values() for b in d.batches]
    arrays = {
        "labels": np.asarray(labels),
        "offsets": _offsets(predictions.values()),
        "batch_offsets": _offsets([d.batches for d in plan.values()]),
        "row_offsets": _offsets(batches),
        "rows": np.concatenate(batches),
        "keep": np.concatenate([d.keep for d in plan.values()]),
    }
    temp = path.with_suffix(".tmp")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, a in arrays.items():
            with archive.open(name + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, a, allow_pickle=False)
        with archive.open("expression.npy", "w", force_zip64=True) as stream:
            np.lib.format.write_array_header_2_0(
                stream,
                {
                    "shape": (
                        int(arrays["offsets"][-1]),
                        predictions[labels[0]].shape[1],
                    ),
                    "fortran_order": False,
                    "descr": np.dtype(np.float32).str,
                },
            )
            for label in labels:
                block = predictions[label]
                if block.dtype != np.float32 or len(block) != len(plan[label].keep):
                    raise ValueError("Invalid scored matrix")
                stream.write(memoryview(np.ascontiguousarray(block)).cast("B"))
    temp.replace(path)
