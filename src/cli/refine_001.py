"""Re-evaluate frozen EXP_001 encoders or verify their new reports offline."""

import argparse
import json
import logging
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from scripts.verify_pop_results import verify_checkpoints
from src.cli.eval_pop_fm import expected_draws, verify_samples
from src.cli.preprocess import code_id, read_manifest
from src.cli.run_pop_fm_val import job_id
from src.data.pop_dataset import RealData
from src.evaluation import LatentEvaluator
from src.nn.pop_restore import load_population
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.config import load_config, save_effective_config
from src.utils.io import atomic_json_save

logger = logging.getLogger(__name__)


def protocol(cfg):
    """Only filesystem locations and runtime options may differ from the source."""
    pp = {k: v for k, v in cfg["preprocess"].items() if k != "output_root"}
    return {k: v for k, v in cfg.items() if k not in ("runtime", "refine")} | {
        "preprocess": pp,
        "experiment": cfg["runtime"]["exp_name"],
    }


def check_report(rebuilt, saved):
    for path in rebuilt.iterdir():
        target = saved / path.name
        if path.suffix == ".npz":
            with np.load(path) as a, np.load(target) as b:
                if set(a.files) != set(b.files) or any(
                    not np.array_equal(a[k], b[k]) for k in a.files
                ):
                    raise ValueError(f"Resampling mismatch: {target}")
        elif path.read_bytes() != target.read_bytes():
            raise ValueError(f"Report mismatch: {target}")


def evaluate(cfg, device=None):
    """With device=None, rebuild the saved report without reading expression matrices."""
    source = Path(cfg["runtime"]["output_root"]) / "exp_001"
    dest = source / "refine"
    metadata = source / "data"
    manifest = read_manifest(metadata)
    if manifest["data_id"] != cfg["refine"]["data_id"] or (
        protocol(load_config(metadata / "config.yaml")) != protocol(cfg)
    ):
        raise ValueError("Unexpected EXP_001 dataset or evaluation protocol")
    verify_checkpoints(source)
    evaluator = LatentEvaluator(cfg)
    audit = {
        "data_id": manifest["data_id"],
        "code": code_id(
            "cli/refine_001.py",
            "evaluation/pop_latent.py",
            "evaluation/latent_report.py",
            "evaluation/pop_stats.py",
            "data/pop_dataset.py",
            "nn/pop_encoder.py",
        ),
        "runs": {},
    }
    for case in cfg["cases"]:
        expected = expected_draws(cfg, metadata, manifest, case)
        data = RealData(cfg, case) if device is not None else None
        for seed in cfg["seeds"]:
            name = job_id((case, seed, "pop"))
            src, out = source / "runs" / name, dest / "runs" / name
            done = json.loads((src / "done.json").read_text())
            if protocol(load_config(src / "config.yaml")) != protocol(cfg) or any(
                checksum(src / k) != done["files"][k]
                for k in ("draws.npz", "scores.json")
            ):
                raise ValueError(f"Source run changed: {src}")
            verify_samples(cfg, src, expected)
            if device is not None:
                out.mkdir(parents=True, exist_ok=True)
                model = load_population(src, device)
                evaluator.evaluate(model, data, seed, out, device)
            verify_samples(cfg, out, expected)
            audit["runs"][name] = {
                "source_sha256": checksum(src / "done.json"),
                "weights_sha256": done["fit"]["weights_sha256"],
                "draws_sha256": checksum(out / "draws.npz"),
                "scores_sha256": checksum(out / "scores.json"),
            }
            logger.info("Verified %s", name)
    summary = dest / "summary"
    if device is not None:
        summary.mkdir(parents=True, exist_ok=True)
        save_effective_config(cfg, dest / "config.yaml")
        report = evaluator.report(dest / "runs", summary, manifest)
        atomic_json_save(audit, dest / "audit.json")
    else:
        if protocol(load_config(dest / "config.yaml")) != protocol(cfg) or (
            json.loads((dest / "audit.json").read_text()) != audit
        ):
            raise ValueError("Reevaluation configuration, code or run hashes changed")
        with tempfile.TemporaryDirectory() as folder:
            report = evaluator.report(dest / "runs", Path(folder), manifest)
            check_report(Path(folder), summary)
    # Compare only after independent scoring. This checks every hit and all
    # resampled statistics without requiring bit-identical GPU distances.
    check_report(summary, source / "summary")
    logger.info(
        "Reproduced all %d EXP_001 queries and resampling results", report["records"]
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="repository with EXP_001 outputs"
    )
    parser.add_argument(
        "--cache", type=Path, help="node-local directory of expression matrices"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gpus", type=int, help="one physical GPU index")
    mode.add_argument(
        "--verify", action="store_true", help="rebuild from saved scores on CPU"
    )
    args = parser.parse_args()
    cfg = load_config("configs/experiments/exp_001_refine.yaml")
    root = args.root.resolve(strict=True)
    cfg["runtime"].update(
        output_root=str(root / "outputs"), log_root=str(root / "logs")
    )
    if args.cache:
        cfg["preprocess"]["output_root"] = str(args.cache.resolve())
    handlers = [logging.StreamHandler()]
    device = None
    if not args.verify:
        if args.gpus < 0:
            parser.error("Expected a nonnegative GPU index")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpus)
        device = torch.device("cuda:0")
        logs = root / "logs/exp_001/refine"
        logs.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(logs / "evaluation.log"))
    logging.basicConfig(
        level=logging.INFO, handlers=handlers, format="%(asctime)s %(message)s"
    )
    if device is not None:
        logger.info("GPU %d: %s", args.gpus, torch.cuda.get_device_name(device))
    try:
        logger.info("EXP_001 results: %s", evaluate(cfg, device))
    except Exception:
        logger.exception("EXP_001 verification failed")
        raise


if __name__ == "__main__":
    main()
