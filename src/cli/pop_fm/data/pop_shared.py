"""Prepare shared evaluation data for fixed Pop-FM test inputs, without a model."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

from src.cli.pop_fm.data.pop_dataset import settings
from src.data.pop_fm.pop_partitions import PopulationData
from src.data.pop_fm.pop_shared import draw_settings, write_line
from src.preprocess.pop_fm.cache import digest, exclusive, read_manifest
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.utils.config import load_config
from src.utils.io import atomic_json_save


def validate(folder, expected, *, skip_noise=False):
    record = read_manifest(folder)
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Incompatible settings in {folder}")
    for relative, expected_hash in record["files"].items():
        if skip_noise and relative.endswith("/noise.npy"):
            continue
        if checksum(folder / relative) != expected_hash:
            raise ValueError(f"Changed shared file: {folder / relative}")
    return record


def publish(path, destination, record):
    record["files"] = {
        str(p.relative_to(path)): checksum(p)
        for p in sorted(path.rglob("*"))
        if p.is_file()
    }
    record["data_id"] = digest(record)
    atomic_json_save(record, path / "manifest.json")
    path.rename(destination)
    return record


def prepare_draws(root, dataset, spec):
    folder = root / "shared" / "draws"
    with exclusive(folder.parent / ".draws.lock"):
        if folder.exists():
            return validate(folder, spec)
        with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".draws-") as tmp:
            path = Path(tmp)
            conditions = {}
            for li, entry in enumerate(dataset["datasets"]):
                line = entry["name"]
                part = PopulationData.load(root, entry)
                conditions[line] = write_line(path / line, part.draws, spec, li)
                print(f"{line}: {len(conditions[line])} conditions saved", flush=True)
            return publish(path, folder, {**spec, "conditions": conditions})


def references(root, dataset, draws, cfg, device, *, verify):
    from src.cli.pop_fm.data.pop_limits import audit, reference_settings, write_limits

    folder = root / "shared" / "references"
    spec = reference_settings(cfg, draws)
    with exclusive(folder.parent / ".references.lock"):
        if not verify and not folder.exists():
            with tempfile.TemporaryDirectory(
                dir=folder.parent, prefix=".references-"
            ) as tmp:
                path = Path(tmp)
                write_limits(path, root, dataset, draws, cfg, device)
                audit(path, root, dataset, draws, spec)
                return publish(path, folder, spec)
        record = validate(folder, spec)
        audit(folder, root, dataset, draws, spec)
        return record


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/preprocess/pop_fm_shared.yaml")
    parser.add_argument("stage", choices=["draws", "references", "verify"])
    parser.add_argument(
        "--device", default="cuda:0", help="PyTorch device for batched statistics"
    )
    parser.add_argument("--workers", type=int, help="Number of CPU assignment workers")
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = Path(cfg["runtime"]["output_root"])
    dataset = read_manifest(root / "data")
    if any(dataset.get(k) != v for k, v in settings(cfg).items()):
        raise ValueError("Incompatible Pop-FM dataset configuration")
    spec = draw_settings(cfg, dataset["data_id"])
    if args.stage == "draws":
        draws = prepare_draws(root, dataset, spec)
        print(f"Draws {draws['data_id']}")
        return
    if args.workers is not None:
        cfg["shared"]["workers"] = args.workers
    verify = args.stage == "verify"
    draws = validate(root / "shared" / "draws", spec, skip_noise=not verify)
    print(f"Draws {draws['data_id']}", flush=True)
    bounds = references(root, dataset, draws, cfg, args.device, verify=verify)
    print(f"References {bounds['data_id']}")


if __name__ == "__main__":
    main()
