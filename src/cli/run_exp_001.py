"""End-to-end EXP_001 runner: train PopAutoencoder + SingleCellAE, then run Exp 1 & Exp 2."""

from __future__ import annotations

import argparse

from src.cli.eval_pop_fm import evaluate_saved_models
from src.cli.train_pop_ae import resolve_device, train_models
from src.data.pop_dataset import load_dataset_handles
from src.utils.config import load_config, resolve_exp_dirs, save_effective_config
from src.utils.logging import setup_logger
from src.utils.seed import set_seed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run EXP_001 Pop-FM joint validation pipeline.")
    parser.add_argument("--config", required=True, help="Path to experiment YAML config.")
    args, unknown = parser.parse_known_args(argv)

    cfg = load_config(args.config, overrides=unknown)
    set_seed(int(cfg.get("seed", 42)))

    exp_name, out_dir, log_dir = resolve_exp_dirs(cfg)
    logger = setup_logger("scp_fm.exp001", log_file=log_dir / "run.log")
    save_effective_config(cfg, out_dir / "effective_config.yaml")
    logger.info("Starting experiment %s | output_dir=%s | log_dir=%s", exp_name, out_dir, log_dir)

    try:
        handles = load_dataset_handles(cfg["data"]["processed_root"], cfg["data"]["datasets"])
        device = resolve_device(cfg)
        pop_model, sc_model = train_models(
            cfg=cfg,
            handles=handles,
            output_dir=out_dir,
            device=device,
            logger=logger,
            log_dir=log_dir,
        )
        eval_dir = evaluate_saved_models(
            cfg=cfg,
            handles=handles,
            output_dir=out_dir,
            device=device,
            logger=logger,
            pop_model=pop_model,
            sc_model=sc_model,
        )
        logger.info("Experiment %s complete. Results saved in %s", exp_name, eval_dir)
    except Exception:
        logger.exception("Fatal error during experiment %s", exp_name)
        raise


if __name__ == "__main__":
    main()
