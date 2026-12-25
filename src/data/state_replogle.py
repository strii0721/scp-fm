"""Verify all 2,000 columns against the STATE H5AD and apply the official few-shot files."""

from pathlib import Path
import os
import tomllib
import numpy as np
import h5py

from src.data.registered import record_split, text_column
from src.preprocess.pop_fm_preprocess import checksum


def condition_split(cells, targets, target_line, holdout, control, fraction, seed):
    pools = {}
    controls = {}
    for line in sorted(set(cells)):
        indices = np.flatnonzero(cells == line)
        genes = targets[indices]
        controls[line] = indices[genes == control]
        pools[line] = {
            gene: indices[genes == gene] for gene in sorted(set(genes) - {control})
        }
    if holdout - set(pools[target_line]):
        raise ValueError("Absent STATE test condition")
    validation = {}
    for line, groups in pools.items():
        if line != target_line:
            count = int(np.ceil(len(groups) * fraction))
            validation[line] = set(
                np.random.default_rng(seed).choice(sorted(groups), count, replace=False)
            )
    train, valid, test = {}, {}, {}
    for line, groups in pools.items():
        for gene, ids in groups.items():
            key = f"{line}::{gene}"
            if line == target_line and gene in holdout:
                test[key] = ids
            elif gene in validation.get(line, set()):
                valid[key] = ids
            else:
                train[key] = ids
    return train, valid, test, {target_line: controls[target_line]}


def prepare(cfg, out):
    data = cfg["data"]
    directory = Path(data["directory"])
    path = directory / data["archive"]
    if checksum(path) != data["sha256"]:
        raise ValueError("Incorrect STATE data")
    cache = Path(cfg["runtime"]["dataset_root"])
    cache.mkdir(parents=True, exist_ok=True)
    matrix = cache / "state.npy"
    with h5py.File(path) as f:
        lines = text_column(f["obs"], "cell_line")
        targets = text_column(f["obs"], "gene")
        mask = f["var/highly_variable"][:].astype(bool)
        genes = f["var/gene_name_index"].asstr()[:][mask].tolist()
        values = f["obsm/X_hvg"]
        if (
            values.shape != (data["cells"], data["genes"])
            or mask.sum() != data["genes"]
        ):
            raise ValueError("Unexpected dimensions")
        if len(set(f["obs/cell_barcode"].asstr()[:])) != len(lines):
            raise ValueError("Duplicate cell IDs")
        tmp = matrix.with_suffix(".tmp")
        x = np.lib.format.open_memmap(
            tmp, mode="w+", dtype=np.float32, shape=values.shape
        )
        for start in range(0, len(lines), data["io_chunk"]):
            ids = slice(start, start + data["io_chunk"])
            block = values[ids]
            if (
                not np.isfinite(block).all()
                or block.min() < 0
                or not np.array_equal(block, f["X"][ids][:, mask])
            ):
                raise ValueError(f"X_hvg column mismatch at {start}")
            x[ids] = block
        x.flush()
        del x
        os.replace(tmp, matrix)
    manifest = {"h5ad": data["sha256"], "matrix": checksum(matrix)}
    plans = {}
    if set(lines) != {spec["line"] for spec in cfg["datasets"].values()}:
        raise ValueError("Unexpected cell lines")
    for split, spec in cfg["datasets"].items():
        line = spec["line"]
        toml = directory / f"{line}.toml"
        if checksum(toml) != spec["sha256"]:
            raise ValueError(f"Incorrect split: {line}")
        config = tomllib.loads(toml.read_text())
        if config["zeroshot"] or set(config["fewshot"]) != {f"replogle.{line}"}:
            raise ValueError("Expected one few-shot context")
        requested = config["fewshot"][f"replogle.{line}"]["test"]
        if len(requested) != len(set(requested)):
            raise ValueError("Repeated target")
        test = set(requested) - {data["control"]}
        if len(test) != spec["conditions"]:
            raise ValueError("Wrong number of held-out genes")
        groups = condition_split(
            lines,
            targets,
            line,
            test,
            data["control"],
            data["validation_fraction"],
            data["seed"],
        )
        plans[split] = record_split(
            cfg,
            out,
            split,
            matrix,
            genes,
            *groups,
            dict(manifest, split=spec["sha256"]),
        )
    return plans
