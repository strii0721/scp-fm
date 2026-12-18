"""CLI entrypoint for dataset preprocessing."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.preprocess.pop_fm_preprocess import preprocess_pop_fm_datasets
from src.utils.config import load_config, save_effective_config
from src.utils.logging import setup_logger
from src.utils.seed import set_seed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Preprocess sc-perturbation datasets for Pop-FM.")
    parser.add_argument("--config", required=True, help="Path to preprocess YAML config.")
    args, unknown = parser.parse_known_args(argv)

    cfg = load_config(args.config, overrides=unknown)
    set_seed(int(cfg.get("seed", 42)))

    out_root = Path(cfg["preprocess"]["output_root"])
    shared_dir = out_root / cfg["preprocess"]["shared_dir_name"]
    log_root = Path(cfg.get("runtime", {}).get("log_root", "logs"))
    logger = setup_logger("scp_fm.preprocess", log_file=log_root / "preprocess" / "preprocess.log")
    save_effective_config(cfg, shared_dir / "effective_preprocess_config.yaml")

    try:
        summary = preprocess_pop_fm_datasets(cfg, logger=logger)
        logger.info("Preprocessing complete. Common genes=%d", summary["n_common_genes"])
    except Exception:
        logger.exception("Fatal error during preprocessing")
        raise


if __name__ == "__main__":
    main()
