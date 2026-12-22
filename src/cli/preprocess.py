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
from src.utils.config import save_effective_config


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
    settings = {
        "preprocess": {k: v for k, v in cfg["preprocess"].items() if k != "output_root"},
        "cells": cfg["cells"],
        "cases": cfg["cases"],
        "statistics": {k: cfg["evaluation"][k] for k in ("genes", "directions", "components")},
        "code": code_id(
            "preprocess/pop_fm_preprocess.py",
            "preprocess/pop_splits.py",
            "preprocess/transforms.py",
        ),
    }
    archive = cfg.get("runtime", {}).get("cached_preprocessing")
    if archive:
        settings["archived"] = archive
    return settings


def read_manifest(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    if digest({k: v for k, v in manifest.items() if k != "data_id"}) != manifest["data_id"]:
        raise ValueError(f"Invalid manifest in {folder}")
    return manifest


def _prepared_base(cfg, settings):
    """Prefer an explicitly pinned historical input cache, never a training run."""
    sources = [Path(item["raw_path"]).stat() for item in cfg["preprocess"]["datasets"]]
    info = [(s.st_size, s.st_mtime_ns) for s in sources]
    folder = shared_root(cfg) / "data"
    archive = settings.get("archived")
    if archive:
        # Recompute the original key from the current protocol and source files.
        # The old control pool labels are ignored by the knockdown-only scorer.
        previous = {**settings, "code": archive["code"]}
        previous.pop("archived", None)
        candidate = folder / digest([previous, info])
        if (candidate / "manifest.json").exists():
            if read_manifest(candidate)["data_id"] != archive["data_id"]:
                raise ValueError("Unexpected archived data manifest")
            print("Verified archived input cache:", archive["data_id"], flush=True)
            return candidate
    # Standalone runs can still prepare inputs from the raw datasets.
    return folder / digest([settings, info])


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
            base = _prepared_base(cfg, settings)
            if not (base / "manifest.json").exists():
                preprocess_pop_fm_datasets(cfg, base)
            manifest = read_manifest(base)
            output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
                staged = Path(tmp) / "data"
                shutil.copytree(base, staged)
                save_effective_config(cfg, staged / "config.yaml")
                (staged / "settings.sha256").write_text(digest(settings))
                staged.rename(output)
        # A different node may share the manifest, but not the expression cache.
        if any(not (cache / (row["name"] + ".npy")).is_file() for row in manifest["datasets"]):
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
