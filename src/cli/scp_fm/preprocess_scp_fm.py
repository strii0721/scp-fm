"""CLI entrypoint for formal SCP-FM 19,881-gene HGNC vocabulary and dataset preprocessing."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.preprocess.scp_fm.scp_fm_preprocess import preprocess_scp_fm_datasets
from src.utils.config import load_config, save_effective_config
from src.utils.logging import setup_logger
from src.utils.seed import set_seed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Preprocess formal Perturb-seq datasets for SCP-FM.")
    parser.add_argument("--config", required=True, help="Path to SCP-FM preprocess YAML config.")
    args, unknown = parser.parse_known_args(argv)

    cfg = load_config(args.config, overrides=unknown)
    set_seed(int(cfg.get("seed", 42)))

    out_root = Path(cfg["preprocess"]["output_root"])
    log_root = Path(cfg.get("runtime", {}).get("log_root", "logs"))
    logger = setup_logger("scp_fm.formal_preprocess", log_file=log_root / "preprocess_scp_fm" / "preprocess.log")
    save_effective_config(cfg, out_root / "effective_scp_fm_preprocess_config.yaml")

    try:
        summary = preprocess_scp_fm_datasets(cfg, logger=logger)
        logger.info("Formal SCP-FM preprocessing complete: vocab=%d datasets=%s", summary["vocab_size"], list(summary["datasets"].keys()))
    except Exception:
        logger.exception("Fatal error during formal SCP-FM preprocessing")
        raise


if __name__ == "__main__":
    main()
