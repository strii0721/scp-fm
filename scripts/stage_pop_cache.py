"""Losslessly transfer a verified expression cache via the shared home file system.

Only run on compute nodes. The project working tree and research outputs stay
separate from both the private staging area and the node-local expression data.
"""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def verified(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == digest


def stage_one(row, archive, local, pack):
    filename = row["name"] + ".npy"
    if Path(filename).name != filename:
        raise ValueError("Invalid matrix filename")
    matrix = local / filename
    compressed = archive / (filename + ".gz")
    target = compressed if pack else matrix
    if pack and not verified(matrix, row["sha256"]):
        raise ValueError(f"Invalid source {matrix}")
    if target.exists():
        if pack or verified(matrix, row["sha256"]):
            print("Already staged", target)
            return
        raise FileExistsError(f"A different cache exists at {target}")
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        if pack:
            with matrix.open("rb") as source, gzip.open(tmp, "wb", compresslevel=1) as output:
                shutil.copyfileobj(source, output, length=2**22)
        else:
            with gzip.open(compressed, "rb") as source, tmp.open("wb") as output:
                shutil.copyfileobj(source, output, length=2**22)
            if not verified(tmp, row["sha256"]):
                raise ValueError(f"Corrupt transfer {matrix}")
        tmp.replace(target)
        print("Completed", target, target.stat().st_size, flush=True)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direction", choices=["pack", "unpack"])
    parser.add_argument(
        "--experiment", required=True, choices=("exp_001", "exp_002", "exp_003", "exp_004", "exp_010")
    )
    parser.add_argument("--cache", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    root = Path("outputs") / args.experiment / "data"
    datasets = json.loads((root / "manifest.json").read_text())["datasets"]
    rows = [{"name": d["name"], "sha256": d["sha256"]} for d in datasets]
    key = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    archive = Path.home() / ".cache" / "scp-fm" / "pop_fm" / key
    for path in (archive, args.cache):
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not path.is_dir() or path.stat().st_uid != os.getuid():
            raise ValueError(f"Expected user-owned cache: {path}")
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [
            pool.submit(stage_one, row, archive, args.cache, args.direction == "pack")
            for row in rows
        ]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
