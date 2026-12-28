"""Matched inputs for a single fixed-split reconstruction experiment."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.cli.pop_fm.data.pop_dataset import settings
from src.cli.pop_fm.data.pop_limits import line_inputs, reference_settings
from src.cli.pop_fm.data.pop_shared import validate
from src.data.pop_fm.pop_partitions import PopulationData
from src.data.pop_fm.pop_shared import draw_settings
from src.preprocess.pop_fm.cache import read_manifest
from src.preprocess.pop_fm.pop_fm_preprocess import checksum


@dataclass
class Line:
    name: str
    control: str
    fit: dict
    valid: dict
    x: np.ndarray
    counts: np.ndarray | None
    stats: dict
    draws: object
    eligible: np.ndarray


class RefineData:
    def __init__(self, cfg, *, verify=False):
        root = self.root = Path(cfg["runtime"]["dataset_root"])
        cache = Path(cfg["preprocess"]["output_root"])
        self.cells = cfg["cells"]
        self.control = cfg["preprocess"]["control_label"]
        self.genes = cfg["preprocess"]["expected_genes"]
        dataset = read_manifest(root / "data")
        self.data_id = dataset["data_id"]
        if any(dataset.get(k) != v for k, v in settings(cfg).items()):
            raise ValueError("Wrong dataset settings")
        draws = read_manifest(root / "shared/draws")
        refs = read_manifest(root / "shared/references")
        ds = draw_settings(cfg, self.data_id)
        rs = reference_settings(cfg, draws)
        if verify:
            validate(root / "shared/draws", ds)
            validate(root / "shared/references", rs)
        for record, spec in [(draws, ds), (refs, rs)]:
            if not all(record[k] == v for k, v in spec.items()):
                raise ValueError("Mismatched references or sampling rules")
        name = cfg["runtime"]["exp_name"].removesuffix("_refine")
        if name not in draws["reference_experiments"]:
            raise ValueError("Unregistered experiment")
        self.shared_noise = name in draws["noise_experiments"]
        self.draws_id = draws["data_id"]
        self.references_id = refs["data_id"]
        self.lines = []
        self.tau = np.loadtxt(
            root / "shared/references/tau.csv", delimiter=",", skiprows=1
        )
        for entry in dataset["datasets"]:
            name = entry["name"]
            part = PopulationData.load(root, entry)
            inputs, stats = line_inputs(root, entry, draws)
            source = cache / f"{name}.npy"
            if verify and checksum(source) != entry["sha256"]:
                raise ValueError(f"Changed expression data for {name}")
            x = np.load(source, mmap_mode="r")
            counts = None
            if cfg["variant"]["counts"]:
                from src.data.refine_counts import load_counts, verify_counts

                if verify:
                    verify_counts(cfg, entry)
                counts = load_counts(cfg, entry)
            if self.control not in part.fit or self.control not in part.validation:
                raise ValueError("Missing non-targeting control")
            for pools in (part.fit, part.validation):
                if min(map(len, pools.values())) < self.cells:
                    raise ValueError(
                        "Not enough cells for sampling without replacement"
                    )
            eligible = np.load(root / "shared/references" / name / "valid_genes.npy")
            self.lines.append(
                Line(
                    name,
                    self.control,
                    part.fit,
                    part.validation,
                    x,
                    counts,
                    stats,
                    inputs,
                    eligible,
                )
            )
        self.groups = {
            role: [list(getattr(line, role).values()) for line in self.lines]
            for role in ("fit", "valid")
        }

    def plan(self, role, steps, batch, seed):
        rng = np.random.default_rng(seed)
        pools = self.groups[role]
        index = np.empty((steps, batch, self.cells + 1), np.int64)
        for row in index.reshape(-1, self.cells + 1):
            li = rng.integers(len(pools))
            groups = pools[li]
            pool = groups[rng.integers(len(groups))]
            row[0] = li
            row[1:] = rng.choice(pool, self.cells, replace=False)
        return index

    def tensors(self, plan, pinned):
        # A single plan indexes both the expression and raw count matrices.
        x = torch.empty(
            (len(plan), self.cells, self.genes), dtype=torch.float32, pin_memory=pinned
        )
        counts = None
        if self.lines[0].counts is not None:
            counts = torch.empty(
                (len(plan), self.cells, self.genes + 1),
                dtype=torch.int32,
                pin_memory=pinned,
            )
        a = x.numpy()
        b = counts.numpy() if counts is not None else None
        for i, row in enumerate(plan):
            line = self.lines[row[0]]
            np.take(line.x, row[1:], axis=0, out=a[i], mode="clip")
            if b is not None:
                b[i] = line.counts[row[1:]]
        return x, counts

    def batches(self, plans, device):
        def fetch(i):
            return self.tensors(plans[i], device.type == "cuda")

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(fetch, 0)
            for i in range(len(plans)):
                x, counts = future.result()
                if i + 1 < len(plans):
                    future = pool.submit(fetch, i + 1)
                yield (
                    x.to(device, non_blocking=True),
                    (
                        counts.to(device, non_blocking=True)
                        if counts is not None
                        else None
                    ),
                )
