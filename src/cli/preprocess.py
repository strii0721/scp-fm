"""Build the row-aligned Pop-FM expression cache and immutable split metadata."""

from __future__ import annotations

import fcntl
import os
from pathlib import Path

from src.preprocess.pop_fm_preprocess import preprocess_pop_fm_datasets
from src.utils.config import save_effective_config


def prepare(cfg):
    r = cfg["runtime"]
    if r["exp_name"] != "exp_002" or cfg["smoke"]:
        raise ValueError("Use EXP_002 --prepare before both smoke and official runs")
    os.umask(0o077)
    output = Path(r["output_root"]) / r["exp_name"] / "data"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "manifest.json").exists():
            raise FileExistsError("Preparation already completed; use the verified cache")
        save_effective_config(cfg, output / "config.yaml")
        manifest = preprocess_pop_fm_datasets(cfg, output)
        print("Data ready:", manifest["data_id"])
