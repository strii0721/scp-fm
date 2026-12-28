"""Read the EXP_002 fixed split and reproduce the exact samples for all methods."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.data.pop_fm.pop_partitions import PopulationData
from src.preprocess.pop_fm.cache import read_manifest
from src.preprocess.pop_fm.pop_fm_preprocess import checksum

from .encoder_simulation import balanced_masks


@dataclass
class Line:
    name: str
    part: PopulationData
    x: np.ndarray

    def real(self, role, cfg):
        """Return row IDs [round, condition, pool, 128]; exclude controls."""
        rounds = cfg["study"]["rounds"]
        if role == "test":
            names = sorted(self.part.draws)
            draws = np.stack([self.part.draws[t][:, :rounds, :] for t in names], axis=2)
            return names, draws.transpose(1, 2, 0, 3).copy()
        if role != "validation":
            raise ValueError(role)
        names = sorted(set(self.part.validation) - {cfg["preprocess"]["control_label"]})
        li = [v["name"] for v in cfg["preprocess"]["datasets"]].index(self.name)
        rng = np.random.default_rng([cfg["train"]["validation_seed"], li, 1])
        ids = np.array(
            [
                [
                    rng.choice(self.part.validation[t], cfg["cells"], replace=False)
                    for t in names
                ]
                for _ in range(rounds)
            ]
        )
        return names, ids[:, :, None, :]


def load_lines(cfg, *, audit=False):
    root = Path(cfg["runtime"]["dataset_root"])
    pp = cfg["preprocess"]
    if audit:
        from src.cli.pop_fm.data.pop_dataset import verify

        meta = verify(root, cfg)
    else:
        meta = read_manifest(root / "data")
    if meta["data_id"] != cfg["study"]["data_id"]:
        raise ValueError("Expected the registered EXP_002 fixed split")
    lines = []
    for entry in meta["datasets"]:
        name = entry["name"]
        path = Path(pp["output_root"]) / (name + ".npy")
        if audit and checksum(path) != entry["sha256"]:
            raise ValueError(f"Expression cache mismatch: {path}")
        x = np.load(path, mmap_mode="r")
        if x.shape[1] != pp["expected_genes"] or x.dtype != np.float32:
            raise ValueError(f"Unexpected expression matrix {path}")
        part = PopulationData.load(root, entry)
        if (
            pp["control_label"] in part.test
            or min(map(len, part.test.values())) < pp["target_min_cells"]
        ):
            raise ValueError("Wrong held-out population")
        lines.append(Line(name, part, x))
    targets = [
        {k for line in lines for k in getattr(line.part, role)} - {pp["control_label"]}
        for role in ("fit", "validation", "test")
    ]
    if [len(x) for x in targets] != [
        pp["expected_targets"][r] for r in ("fit", "validation", "test")
    ] or any(x & y for i, x in enumerate(targets) for y in targets[:i]):
        raise ValueError("Target overlap or incorrect split")
    return lines


def train_plan(lines, cfg, seed, epoch):
    """A model-independent sequence of conditions, paired cells and gene masks."""
    rng = np.random.default_rng([seed, epoch, 31])
    pools = [
        (li, index) for li, line in enumerate(lines) for index in line.part.fit.values()
    ]
    n = cfg["train"]["steps_per_epoch"]
    samples = []
    for k in rng.integers(len(pools), size=n):
        li, index = pools[k]
        samples.append((li, rng.choice(index, cfg["cells"], replace=False)))
    return samples, balanced_masks(rng, n, cfg["preprocess"]["expected_genes"])


def validation_plan(lines, cfg):
    """Index the small bank of validation cells, avoiding duplicated transfer."""
    rng = np.random.default_rng(cfg["train"]["validation_seed"])
    bank = []
    samples = []
    offset = 0
    for line in lines:
        for index in line.part.validation.values():
            bank.append(line.x[index])
            for _ in range(cfg["study"]["rounds"]):
                samples.append(
                    offset + rng.choice(len(index), cfg["cells"], replace=False)
                )
            offset += len(index)
    return (
        np.concatenate(bank),
        np.stack(samples),
        balanced_masks(rng, len(samples), cfg["preprocess"]["expected_genes"]),
    )


def test_plan(line, li, cfg):
    """Each first real sample is split into disjoint 64-cell simulation pools."""
    names, draws = line.real("test", cfg)
    rounds, n_targets, _, size = draws.shape
    rng = np.random.default_rng([cfg["evaluation"]["seed"], li, 79])
    masks = balanced_masks(rng, rounds * n_targets, line.x.shape[1])
    return names, draws[:, :, 0, :].reshape(-1, size), masks
