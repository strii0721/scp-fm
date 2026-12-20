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

import yaml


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
    parser.add_argument("--cache", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    root = Path("outputs/exp_002/data")
    index = root / "cache_index.json"
    # Once every matrix has its own checksum, staging and per-fold PCA can overlap.
    # Training still requires the complete split manifest and rechecks every hash.
    if args.direction == "pack":
        spec = yaml.safe_load((root / "config.yaml").read_text())["preprocess"]
        rows = []
        for item in spec["datasets"]:
            stamp = json.loads((args.cache / (item["name"] + ".json")).read_text())
            if stamp["identity"]["name"] != item["name"]:
                raise ValueError("Mismatched expression metadata")
            rows.append({"name": item["name"], "sha256": stamp["sha256"]})
    else:
        rows = json.loads(index.read_text())
    if (root / "manifest.json").exists():
        datasets = json.loads((root / "manifest.json").read_text())["datasets"]
        if rows != [{"name": d["name"], "sha256": d["sha256"]} for d in datasets]:
            raise ValueError("Matrix index disagrees with the training manifest")
    key = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    archive = Path.home() / ".cache" / "scp-fm" / "exp_002" / key
    for path in (archive, args.cache):
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not path.is_dir() or path.stat().st_uid != os.getuid():
            raise ValueError(f"Expected user-owned cache: {path}")
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [
            pool.submit(stage_one, row, archive, args.cache, args.direction == "pack") for row in rows
        ]
        for job in jobs:
            job.result()
    if args.direction == "pack":
        temp = index.with_suffix(".tmp")
        temp.write_text(json.dumps(rows, indent=2))
        temp.replace(index)


if __name__ == "__main__":
    main()
