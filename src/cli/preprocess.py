"""Independent Pop-FM inputs backed by a private cache outside the experiment trees."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

from src.preprocess.pop_fm_preprocess import (
    aligned_matrix,
    checksum,
    metadata,
    preprocess_pop_fm_datasets,
)
from src.utils.config import load_config, save_effective_config


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def code_id(*files):
    src = Path(__file__).resolve().parents[1]
    return digest({name: checksum(src / name) for name in files})


def shared_root(cfg):
    return Path(cfg["runtime"]["output_root"]) / ".pop_fm"


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


def data_settings(cfg):
    return {
        "preprocess": {
            k: v for k, v in cfg["preprocess"].items() if k != "output_root"
        },
        "cells": cfg["cells"],
        "cases": cfg["cases"],
        "statistics": {
            k: cfg["evaluation"][k] for k in ("genes", "directions", "components")
        },
        "code": code_id(
            "preprocess/pop_fm_preprocess.py",
            "preprocess/pop_splits.py",
            "preprocess/transforms.py",
        ),
    }


def read_manifest(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    if (
        digest({k: v for k, v in manifest.items() if k != "data_id"})
        != manifest["data_id"]
    ):
        raise ValueError(f"Invalid manifest in {folder}")
    return manifest


def prepare(cfg):
    """Create this task's own metadata, even if no other task has ever run."""
    os.umask(0o077)
    runtime, spec = cfg["runtime"], cfg["preprocess"]
    output = Path(runtime["output_root"]) / runtime["exp_name"] / "data"
    cache = Path(spec["output_root"])
    settings = data_settings(cfg)
    # Both entry points can prepare the same on-node matrices concurrently.
    with exclusive(shared_root(cfg) / "data.lock"):
        if output.exists():
            if (output / "settings.sha256").read_text() != digest(settings):
                raise ValueError(f"Data configuration changed for {output}")
            manifest = read_manifest(output)
        else:
            paired_data = cfg["evaluation"].get("paired", {}).get("data")
            if paired_data:
                # Bind to the registered partition, including its training-only PCA and gene order.
                # The audit pins the manifest even if the current preprocessing code has changed.
                base = Path(runtime["output_root"]) / paired_data
                if data_settings(load_config(base / "config.yaml")) != settings:
                    raise ValueError("Incompatible reference data settings")
                manifest = read_manifest(base)
                from src.evaluation.paired_reconstruction import reference_archive

                reference_archive(cfg, manifest["data_id"])
            else:
                sources = [Path(item["raw_path"]).stat() for item in spec["datasets"]]
                key = digest([settings, [(s.st_size, s.st_mtime_ns) for s in sources]])
                base = shared_root(cfg) / "data" / key
                if not (base / "manifest.json").exists():
                    preprocess_pop_fm_datasets(cfg, base)
                manifest = read_manifest(base)
            output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
                staged = Path(tmp) / "data"
                shutil.copytree(base, staged)
                if paired_data:
                    (staged / "settings.sha256").rename(
                        staged / "source_settings.sha256"
                    )
                save_effective_config(cfg, staged / "config.yaml")
                (staged / "settings.sha256").write_text(digest(settings))
                staged.rename(output)
        # A different node may share the manifest, but not the expression cache.
        if any(
            not (cache / (row["name"] + ".npy")).is_file()
            for row in manifest["datasets"]
        ):
            lines, genes, _ = metadata(cfg)
            if genes != manifest["genes"]:
                raise ValueError("Raw gene set changed")
            for line, row in zip(lines, manifest["datasets"], strict=True):
                if not (cache / (row["name"] + ".npy")).is_file():
                    _, meta = aligned_matrix(line, genes, spec, cache)
                    if meta["sha256"] != row["sha256"]:
                        raise ValueError("Raw data changed since partitioning")
    print("Data ready:", manifest["data_id"], flush=True)
    return manifest
