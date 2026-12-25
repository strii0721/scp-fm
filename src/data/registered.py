"""Fixed per-condition inputs for registered population reconstruction experiments."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import numpy as np
import torch

from src.cli.preprocess import digest
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.io import atomic_json_save


def read(path):
    return json.loads(Path(path).read_text())


def text_column(obs, key):
    col = obs[key]
    if hasattr(col, "shape"):
        return col.asstr()[:]
    codes = col["codes"][:]
    if np.any(codes < 0):
        raise ValueError(f"Incomplete {key}")
    return col["categories"].asstr()[:][codes]


def select(rows, cells, seed):
    if len(rows) <= cells:
        return rows
    return np.random.default_rng(seed).choice(rows, cells, replace=False)


def validation_plan(groups, cells, spec):
    rng = np.random.default_rng(spec["validation_seed"])
    result = np.full(
        (spec["validation_batches"], len(groups), cells), -1, dtype=np.int64
    )
    for batch in result:
        for k, group in enumerate(groups):
            rows = (
                group
                if len(group) <= cells
                else rng.choice(group, cells, replace=False)
            )
            batch[k, : len(rows)] = rows
    return result


def record_split(
    cfg, out, split, matrix, genes, train, valid, test, controls, manifest
):
    """Store all row indices, including every fixed draw and its validation population."""
    parts = dict(train=train, valid=valid, test=test, controls=controls)
    if not all(parts.values()) or len(set(train) | set(valid) | set(test)) != sum(
        map(len, (train, valid, test))
    ):
        raise ValueError("Empty split or overlapping perturbations")
    if any(len(v) < 2 for k in (train, valid) for v in k.values()):
        raise ValueError("Cannot train unbiased MMD on a singleton")
    if any(not len(v) for part in parts.values() for v in part.values()):
        raise ValueError("Empty group")
    shape = np.load(matrix, mmap_mode="r").shape
    rows = np.concatenate([v for part in parts.values() for v in part.values()])
    if len(np.unique(rows)) != len(rows) or rows.min() < 0 or rows.max() >= shape[0]:
        raise ValueError("Repeated or invalid cell")
    if len(set(genes)) != shape[1] or len(genes) != shape[1]:
        raise ValueError("Bad gene identities")
    folder = out / f"split_{split}"
    folder.mkdir(exist_ok=True, parents=True)
    val = validation_plan([valid[k] for k in sorted(valid)], cfg["cells"], cfg["train"])
    ev = cfg["evaluation"]
    inputs = [
        [
            select(test[k], cfg["cells"], [ev["seed"], 0, split, r, i]).tolist()
            for i, k in enumerate(sorted(test))
        ]
        for r in range(ev["rounds"])
    ]
    if (folder / "validation.npy").exists():
        np.testing.assert_array_equal(np.load(folder / "validation.npy"), val)
    else:
        np.save(folder / "validation.npy", val)
    plan = dict(
        split=split,
        matrix=matrix.name,
        shape=list(shape),
        genes=list(genes),
        source=manifest,
        validation=checksum(folder / "validation.npy"),
        roles={
            p: {k: v.tolist() for k, v in sorted(groups.items())}
            for p, groups in parts.items()
        },
        labels=sorted(test),
        inputs=inputs,
        counts={p: [len(z), sum(map(len, z.values()))] for p, z in parts.items()},
    )
    path = folder / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError("Conflicting existing plan")
    atomic_json_save(plan, path)
    print("prepared", split, shape, plan["counts"], flush=True)
    return digest(plan)


class Population:
    def __init__(self, cfg, out, split):
        self.cfg, self.split, self.cells = cfg, split, cfg["cells"]
        folder = out / f"split_{split}"
        stamp = read(out / "prepared.json")
        plan = read(folder / "plan.json")
        self.identity = digest(plan)
        if stamp["plans"][str(split)] != self.identity or stamp["config"] != digest(
            cfg
        ):
            raise ValueError("Different data or configuration")
        self.x = np.load(
            Path(cfg["runtime"]["dataset_root"]) / plan["matrix"], mmap_mode="c"
        )
        if list(self.x.shape) != plan["shape"] or self.x.dtype != np.float32:
            raise ValueError("Incompatible expression matrix")
        self.genes = plan["genes"]
        self.roles = {
            name: {k: np.asarray(a, dtype=np.int64) for k, a in groups.items()}
            for name, groups in plan["roles"].items()
        }
        self.test = self.roles["test"]
        self.inputs = [
            dict(
                zip(
                    plan["labels"],
                    [np.asarray(x, dtype=np.int64) for x in r],
                    strict=True,
                )
            )
            for r in plan["inputs"]
        ]
        self._device_x = None
        if checksum(folder / "validation.npy") != plan["validation"]:
            raise ValueError("Validation indices changed")
        self.validation = np.load(folder / "validation.npy")

    def plan(self, role, steps, batch, seed):
        if role == "valid":
            groups = list(self.roles["valid"].values())
            val = validation_plan(groups, self.cells, self.cfg["train"])
            np.testing.assert_array_equal(val, self.validation)
            return val
        if role != "fit":
            raise ValueError(role)
        rng = np.random.default_rng(seed)
        pools = list(self.roles["train"].values())
        plan = np.full((steps, batch, self.cells), -1, dtype=np.int64)
        for step in plan:
            for group in step:
                pool = pools[rng.integers(len(pools))]
                rows = (
                    pool
                    if len(pool) <= self.cells
                    else rng.choice(pool, self.cells, replace=False)
                )
                group[: len(rows)] = rows
        return plan

    def batches(self, plans, device):
        spec = self.cfg["datasets"][self.split]
        if spec.get("cache_validation") and np.array_equal(plans, self.validation):
            # The Jiang24 matrix exceeds one GPU. Store only distinct validation
            # cells and remap fixed inputs; the training pools remain on disk.
            subset = copy.copy(self)
            ids, inverse = np.unique(plans, return_inverse=True)
            subset._device_x = torch.empty(
                (len(ids), self.x.shape[1]), device=device, dtype=torch.float32
            )
            for start in range(0, len(ids), 1024):
                sel = slice(start, start + 1024)
                block = self.x[ids[sel].clip(min=0)]
                subset._device_x[sel].copy_(torch.from_numpy(block))
            remapped = np.where(plans < 0, -1, inverse.reshape(plans.shape))
            for step in torch.as_tensor(remapped, device=device):
                yield (subset, step, device), None
            return
        if spec["cache_on_gpu"] and self._device_x is None:
            self._device_x = torch.as_tensor(self.x, device=device)
        # Keep the ragged population length. Padding never contributes to the
        # encoding, bandwidth, or loss. Retain indices instead of validation tensors.
        for step in plans:
            if self._device_x is None:
                index = step
            else:
                index = torch.as_tensor(step, device=device)
            yield (self, index, device), None
