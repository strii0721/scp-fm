"""Rebuild an experiment's reports from its own saved artifacts and compare them."""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cli.eval_pop_fm import summarize
from src.utils.config import load_config


def verify(experiment):
    cfg = load_config(f"configs/experiments/{experiment}.yaml")
    output = Path(cfg["runtime"]["output_root"]) / experiment
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory)
        summarize(cfg, output / "runs", target)
        for path in target.iterdir():
            actual = output / "summary" / path.name
            if path.suffix == ".npz":
                with np.load(path) as a, np.load(actual) as b:
                    if set(a.files) != set(b.files) or any(
                        not np.array_equal(a[k], b[k]) for k in a.files
                    ):
                        raise ValueError(f"Different bootstrap samples: {actual}")
            elif path.read_bytes() != actual.read_bytes():
                raise ValueError(f"Different report: {actual}")
    print(f"Verified {experiment}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["exp_001", "exp_002", "exp_003", "exp_004"])
    verify(parser.parse_args().experiment)
