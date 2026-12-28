"""Atomic checkpoint and JSON persistence helpers resilient to abrupt disconnects."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch


def read_json(path: str | Path) -> Any:
    """Read a JSON file written by a training or evaluation task."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_torch_save(obj: Any, path: str | Path) -> Path:
    """Write PyTorch payload to a temporary sibling file and atomically swap into place."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(target.name + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, target)
    return target


def atomic_json_save(obj: Any, path: str | Path, indent: int = 2) -> Path:
    """Write JSON payload with flush + fsync to a temporary file and atomically replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(target.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, target)
    return target
