"""Attach archived C vs Y measurements only to the matching reconstruction draws."""

import json
import shutil
from pathlib import Path

import numpy as np

from src.preprocess.pop_fm_preprocess import checksum
from src.utils.config import load_config


def reference_archive(cfg, data_id):
    ev = cfg["evaluation"]
    paired = ev["paired"]
    root = Path(cfg["runtime"]["output_root"]) / paired["directory"]
    path = root / "audit.json"
    if checksum(path) != paired["audit_sha256"]:
        raise ValueError("The registered reference archive has changed")
    audit = json.loads(path.read_text())
    previous = load_config(root / "config.yaml")

    # The sampler and the ODE solver do not affect X, Y or C.
    def protocol(settings):
        return {
            k: v
            for k, v in settings.items()
            if k not in {"paired", "generation_seed", "ode_method", "ode_steps"}
        }

    if (
        any(previous[k] != cfg[k] for k in ("cases", "seeds", "cells", "methods"))
        or protocol(previous["evaluation"]) != protocol(ev)
        or audit["data_id"] != data_id
        or audit["mmd_scales"] != ev["mmd_scales"]
    ):
        raise ValueError("Mismatched evaluation dataset, protocol or MMD bandwidths")
    return root, audit


def attach_reference(cfg, data, seed, dest):
    """Reuse training statistics and real samples. Never import baseline predictions."""
    from src.cli.run_pop_fm_val import job_id

    root, audit = reference_archive(cfg, data.data_id)
    name = job_id((data.case, seed, "pop"))
    baseline = root / "runs" / name
    hashes = audit["runs"][name]
    scope = audit["genes_per_metric"]
    if scope != {
        "variance_mae": data.gene_dim,
        "zero_mae": data.gene_dim,
        "corr_rmse": cfg["evaluation"]["genes"],
    }:
        raise ValueError("Different gene coverage for the real reference")
    widths = "mmd_bandwidths.json"
    shutil.copyfile(root / "validation" / data.case / widths, dest / widths)
    if checksum(dest / widths) != audit["bandwidths"][data.case]:
        raise ValueError("Invalid reference kernel bandwidths")
    stats = json.loads((dest / widths).read_text())
    for line in data.lines:
        line.mmd_bandwidths = np.asarray(stats[line.name]["bandwidths"])
    shutil.copyfile(baseline / "references.npz", dest / "references.npz")
    for filename in ("references.npz", "draws.npz", "scores.json"):
        folder = dest if filename == "references.npz" else baseline
        if checksum(folder / filename) != hashes[filename]:
            raise ValueError(f"Invalid matched reference: {name}/{filename}")
    return baseline


def verify_pair(baseline, draws, rows):
    """Check X and Y only. Latents have different dimensions from flow noise."""
    with np.load(baseline / "draws.npz") as stored:
        if set(stored.files) != draws.keys() or any(
            not np.array_equal(stored[k], ids) for k, ids in draws.items()
        ):
            raise ValueError("Different X or Y indices")
    reference = json.loads((baseline / "scores.json").read_text())
    for source, current in zip(reference, rows, strict=True):
        for field in (
            "sample_key",
            "line",
            "condition",
            "repeat",
            "draw_hash",
        ):
            if source[field] != current[field]:
                raise ValueError(f"Unpaired {field} in {baseline.name}")
