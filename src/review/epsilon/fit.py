"""Fit epsilon on each historical training split and encode complete populations."""

import os
import shutil
from pathlib import Path

import numpy as np
import torch

from src.nn.pop_fm.epsilon.block_io import DICTIONARY, PROJECTION, fingerprint
from src.nn.pop_fm.epsilon.block_population import fit_dictionary
from src.nn.pop_fm.epsilon.restore_blocks import PopFMBlocks
from src.nn.pop_fm.shared.projection import training_components
from src.review.epsilon.shared import guard, hash_array, read, rows, save, sha, tag


class FitRows:
    """Read only training rows, bounded by the covariance block size."""

    def __init__(self, x, ids):
        self.x = x
        self.ids = ids
        self.shape = (len(ids), x.shape[1])

    def __getitem__(self, s):
        block = self.x[self.ids[s]]
        if not np.isfinite(block).all() or (block < 0).any():
            raise ValueError("Invalid training matrix")
        return block


def basis(x, ids, pools, capacity, config, device):
    data = FitRows(x, ids)
    width = min(capacity, x.shape[1], len(ids) - len(pools))
    if width < 1:
        raise ValueError("No independent within-condition observations")
    pc, _ = training_components(
        data, pools, (width + 1) * (width + 2) // 2, device, config["fit_block"]
    )
    var = pc["variance"]
    rank = int((var > np.finfo(np.float64).eps * max(data.shape) * var[0]).sum())
    if not rank:
        raise ValueError("No positive projection variances")
    return {
        "location": pc["location"],
        "variance": var[:rank].copy(),
        "loadings": pc["loadings"][:, :rank].copy(),
    }


def fit_model(x, pools, projection, seed, depth, device):
    rng = np.random.default_rng(seed)
    chosen = np.array([rng.choice(a) for a in pools])
    pairs = np.pad(x[chosen], ((0, 0), (0, x.shape[1] % 2))).reshape(-1, 2)
    params = {**projection, **fit_dictionary(pairs, depth)}
    identity = (fingerprint(params, PROJECTION), fingerprint(params, DICTIONARY))
    return PopFMBlocks._from_parameters(params, identity, device)


@torch.inference_mode()
def restore(models, expression):
    """Factor identical symmetric moments once. Cross moments remain seed-specific."""
    anchor = None
    outputs = {}
    for seed, model in models.items():
        net = model._net
        block = torch.as_tensor(expression, device=net.device)
        if not torch.isfinite(block).all() or (block < 0).any():
            raise ValueError("Invalid test values")
        # No input truncation for N > width. The existing decoder accepts
        # rank-deficient moments and uses their positive spectrum.
        code = net.encode(block)
        if anchor is None:
            anchor = code
            factors = net.factor(anchor)
        elif not (
            torch.equal(code.gram, anchor.gram)
            and torch.equal(code.weighted, anchor.weighted)
        ):
            raise ValueError("Projection moments changed between dictionaries")
        components = net.recover_factored(code, factors)
        leaves = net.support_leaves(components, len(block))
        outputs[seed] = leaves.cpu().numpy().astype(np.uint16)
    return (
        outputs,
        len(components.probabilities),
        components.smallest_eigenvalue,
        components.key_separation,
    )


def fit_split(env, split, out, scratch):
    plan = read(out / "plan.json")
    if plan["protocol"] != env["revision"]:
        raise ValueError("A different scoring protocol was prepared")
    seeds = env["seeds"]
    identity = tag([tag(plan), env["encoding"], seeds])
    with np.load(out / "rows.npz") as f:
        fit, test = f["fit"], f["test"]
    if hash_array(fit) != plan["train_rows"] or hash_array(test) != plan["test_rows"]:
        raise ValueError("Changed split indices")
    scratch.mkdir(exist_ok=True, parents=True)
    paths = {k: scratch / f"support_{k}.npy" for k in seeds}
    if (out / "fit.json").exists():
        done = read(out / "fit.json")
        if done["identity"] != identity:
            raise ValueError("Incompatible existing fit")
        if all(
            f.exists() and sha(f) == done["supports"][str(k)] for k, f in paths.items()
        ):
            print("Already fitted", env["name"], split, flush=True)
            return
    device = torch.device(env["device"])
    x = np.load(plan["matrix"], mmap_mode="r")
    config = env["encoding"]
    if sha(plan["matrix"]) != plan["sha256"]:
        raise ValueError("Changed data file")
    genes = np.asarray(plan["genes"])
    sizes = plan["train_sizes"]
    pools = np.split(fit, np.cumsum(sizes)[:-1])
    targets = plan["targets"]
    capacity = max(t["input"] for t in targets.values())
    shape = (len(test), (len(genes) + 1) // 2)
    if shutil.disk_usage(scratch).free < 2 * len(seeds) * np.prod(shape) + 2**30:
        raise OSError("Insufficient disk space for decoded indices")
    print(
        "Start fit",
        env["name"],
        split,
        x.shape,
        "train",
        len(fit),
        "max cells",
        capacity,
        device,
        flush=True,
    )
    folder = out / "models"
    models = {}
    sums = {}
    projection = None
    for seed in seeds:
        path = folder / f"seed_{seed}.npz"
        if not path.exists():
            if projection is None:
                projection = {
                    "genes": genes,
                    **basis(x, fit, pools, capacity, config, device),
                }
                print("Projection width", len(projection["variance"]), flush=True)
            model = fit_model(x, pools, projection, seed, config["depth"], device)
            model.save(path)
            save(
                path.with_suffix(".json"),
                {"identity": identity, "seed": seed, "sha256": sha(path)},
            )
            del model
        sums[str(seed)] = sha(path)
        if read(path.with_suffix(".json")) != {
            "identity": identity,
            "seed": seed,
            "sha256": sums[str(seed)],
        }:
            raise ValueError("Unrecognized model file")
        models[seed] = PopFMBlocks.load(path, device=device)
        if tuple(genes) != models[seed].genes:
            raise ValueError("Wrong gene names or order")
    del projection
    width = models[seeds[0]].capacity
    dest = {
        k: np.lib.format.open_memmap(
            path.with_suffix(".tmp"), mode="w+", dtype="uint16", shape=shape
        )
        for k, path in paths.items()
    }
    pos = 0
    stats = []
    for i, (label, counts) in enumerate(targets.items()):
        end = pos + counts["input"]
        leaves, rank, mineig, separation = restore(models, x[test[pos:end]])
        for k in seeds:
            dest[k][pos:end] = leaves[k]
        stats.append(
            {
                "label": label,
                **counts,
                "width": width,
                "components": rank,
                "min_eigenvalue": mineig,
                "key_gap": separation,
            }
        )
        if i == 0 or (i + 1) % 50 == 0:
            print("Encoded", i + 1, "of", len(targets), label, rank, flush=True)
        pos = end
    if pos != len(test):
        raise ValueError("Incomplete test rows")
    hashes = {}
    for k, file in paths.items():
        dest[k].flush()
        del dest[k]
        os.replace(file.with_suffix(".tmp"), file)
        hashes[str(k)] = sha(file)
    rows(out / "coverage.csv", stats)
    record = {
        "identity": identity,
        "plan": tag(plan),
        "supports": hashes,
        "models": sums,
        "width": width,
        "max_input": capacity,
        "rank_deficient": sum(r["components"] < r["input"] for r in stats),
        "code_bytes": models[seeds[0]].code_bytes,
        "split": split,
        "revision": env["code"],
        "test_conditions": len(targets),
        "test_cells": len(test),
        "scored_per_round": sum(t["output"] for t in targets.values()),
        "training_conditions": len(pools),
        "training_cells": len(fit),
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
    }
    save(out / "fit.json", record)
    print("Fitted", record, flush=True)


def run(env):
    for split in env["selected"]:
        path = f"split_{split}"
        folder = Path(env["dest"]) / path
        with guard(folder / ".fit.lock"):
            fit_split(env, split, folder, Path(env["scratch"]) / path)
