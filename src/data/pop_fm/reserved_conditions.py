"""Use the archived internal validation targets without changing the train/test split."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.data.pop_fm.fixed_population import original
from src.data.pop_fm.pop_partitions import PopulationData
from src.evaluation.pop_fm.reconstruction.pop_diagnosis import rng


def held_out(cfg, line, data):
    part, _, _, _ = original(cfg)
    entry = part["datasets"][line]
    if entry["name"] != data.name:
        raise ValueError("Line identity mismatch")
    pop = PopulationData.load(Path(cfg["dataset"]["root"]), entry)
    groups = {
        key: ids
        for key, ids in pop.validation.items()
        if key != part["preprocess"]["control_label"]
    }
    if set(groups) & (set(pop.fit) | set(pop.test)):
        raise ValueError("Validation conditions reused in fit or test")
    taken = np.concatenate([*pop.fit.values(), *pop.test.values()])
    proposed = np.concatenate(list(groups.values()))
    if np.unique(proposed).size != proposed.size or np.isin(proposed, taken).any():
        raise ValueError("Invalid reserved rows")
    if (
        len(groups) != cfg["reserved"]["conditions"][line]
        or min(map(len, groups.values())) < cfg["dataset"]["cells"]
    ):
        raise ValueError("Wrong validation pool sizes")
    return groups


def reserved_draws(cfg, line, groups, *, pairs):
    """Draw without replacement within each round. Complete overlap between rounds is allowed."""
    n = cfg["dataset"]["cells"]
    r = cfg["audit"]["rounds"] if pairs else cfg["evaluation"]["reconstruction_rounds"]
    member = 2 if pairs else 1
    keys = sorted(k for k in groups if len(groups[k]) >= n * member)
    expected = cfg["reserved"]["paired"] if pairs else cfg["reserved"]["conditions"]
    if len(keys) != expected[line] or not keys:
        raise ValueError("Incorrect number of eligible validation targets")
    ids = np.empty((len(keys), member, r, n), dtype=np.int64)
    for i, k in enumerate(keys):
        source = groups[k]
        if len(source) != len(np.unique(source)):
            raise ValueError("Duplicate cells in condition")
        # A final nonzero key keeps the first single draw independent of model seeding.
        gen = (
            rng(cfg, cfg["reserved"]["stream"], line, i)
            if pairs
            else rng(cfg, cfg["reserved"]["stream"], line, i, 1)
        )
        for j in range(r):
            ids[i, :, j] = gen.choice(source, size=(member, n), replace=False)
    return keys, ids


def samples(cfg, line, data, home, *, pairs):
    groups = held_out(cfg, line, data)
    labels, ids = reserved_draws(cfg, line, groups, pairs=pairs)
    dest = home / "population_ids.npz"
    np.savez_compressed(
        dest, targets=labels, counts=[len(groups[k]) for k in labels], ids=ids
    )
    return SimpleNamespace(
        **{
            **vars(data),
            "labels": labels,
            "pairs": dict(zip(labels, ids, strict=True)),
            "inputs": SimpleNamespace(input_ids=ids[:, 0]),
        }
    ), dest


def report_config(cfg, *, pairs):
    """The reporting shape changes. The dataset identity used to verify fitted weights does not."""
    counts = cfg["reserved"]["paired" if pairs else "conditions"]
    return {**cfg, "dataset": {**cfg["dataset"], "conditions": counts}}
