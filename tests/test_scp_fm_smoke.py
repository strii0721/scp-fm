"""End-to-end smoke tests for formal SCP-FM Stage-2 components, vocabulary, and metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.cli.scp_fm.eval_scp_fm import evaluate_scp_fm_unseen
from src.cli.scp_fm.train_sc_fm import train_stage2_sc_fm
from src.data.scp_fm.scp_dataset import (
    ConditionGroupedPopulationSampler,
    load_formal_dataset_handles,
)
from src.evaluation.scp_fm.perturbation_metrics import (
    compute_perturbation_metrics,
    normalized_recovery,
)
from src.nn.pop_fm.alpha.pop_autoencoder import PopAutoencoder
from src.nn.sc_fm.condition_encoder import DOSE_MODE_VOCAB
from src.preprocess.scp_fm.gene_vocab import GeneVocabulary, build_vocab_from_hgnc_tsv
from src.utils.io import atomic_torch_save


def test_gene_vocab_and_alias_normalization(tmp_path: Path) -> None:
    tsv = tmp_path / "hgnc.tsv"
    tsv.write_text(
        "hgnc_id\tsymbol\talias_symbol\tprev_symbol\n"
        "HGNC:1\tTP53\tP53|LFS1\t\n"
        "HGNC:2\tKAT2B\tPCAF\t\n"
        "HGNC:3\tTFAM\tTCF6\tMTDPS15\n",
        encoding="utf-8",
    )
    vocab = build_vocab_from_hgnc_tsv(tsv)
    assert vocab.resolve("P53") == "TP53"
    assert vocab.resolve("MTDPS15") == "TFAM"
    assert vocab.resolve("NON_CODING_RNA") is None
    src_cols, dst_cols = vocab.build_column_mapping(["NON_CODING_RNA", "PCAF", "TP53", "P53"])
    assert src_cols.tolist() == [1, 2]
    assert dst_cols.tolist() == [1, 0]


def test_scp_fm_stage2_losses_unseen_gene_and_resume(tmp_path: Path) -> None:
    torch.manual_seed(42)
    vocab = GeneVocabulary(
        symbols=[f"G{i}" for i in range(24)],
        alias_to_symbol={"OLD_G2": "G2"},
    )
    vocab_path = vocab.save(tmp_path / "vocab.json")

    # Build synthetic formal dataset directory with train + test (unseen G3 perturbation).
    ds_root = tmp_path / "formal_data"
    ds_dir = ds_root / "syn_formal"
    ds_dir.mkdir(parents=True)
    rng = np.random.default_rng(11)
    # Rows: 40 train ctrl, 30 train G0, 30 train G1, 30 test ctrl, 30 test G3 (unseen in train!)
    x = rng.uniform(0.0, 2.5, size=(160, 24)).astype(np.float32)
    np.save(ds_dir / "X_log1p.npy", x)
    meta = {
        "dataset_name": "syn_formal",
        "x_file": "X_log1p.npy",
        "dtype": "float32",
        "shape": [160, 24],
        "control_label": "non-targeting",
        "dose_mode": "knockdown",
        "conditions": {
            "non-targeting": {"identity": "non-targeting", "dose_mode": "control", "dose_mode_idx": 0, "dose_value": 0.0, "context": "H1"},
            "G0": {"identity": "G0", "dose_mode": "knockdown", "dose_mode_idx": DOSE_MODE_VOCAB["knockdown"], "dose_value": 1.0, "context": "H1"},
            "G1": {"identity": "G1", "dose_mode": "knockdown", "dose_mode_idx": DOSE_MODE_VOCAB["knockdown"], "dose_value": 1.0, "context": "H1"},
            "G3": {"identity": "G3", "dose_mode": "knockdown", "dose_mode_idx": DOSE_MODE_VOCAB["knockdown"], "dose_value": 1.0, "context": "H1"},
        },
        "splits": {
            "train": {
                "non-targeting": {"start": 0, "end": 40, "count": 40},
                "G0": {"start": 40, "end": 70, "count": 30},
                "G1": {"start": 70, "end": 100, "count": 30},
            },
            "val": {},
            "test": {
                "non-targeting": {"start": 100, "end": 130, "count": 30},
                "G3": {"start": 130, "end": 160, "count": 30},
            },
        },
    }
    stats = {"condition_top_degs": {"G0": list(range(20)), "G1": list(range(20)), "G3": list(range(20))}}
    (ds_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    (ds_dir / "condition_stats.json").write_text(json.dumps(stats), encoding="utf-8")

    model_cfg = {
        "num_centers": 4,
        "latent_dim": 16,
        "enc_hidden_dim": 32,
        "normalize_keys": True,
        "dec_model_dim": 16,
        "dec_layers": 1,
        "dec_heads": 4,
        "dec_param_mode": "x1",
    }
    pop_ae = PopAutoencoder(gene_dim=24, model_cfg=model_cfg)
    pop_ckpt = tmp_path / "pop_ae.pt"
    atomic_torch_save(pop_ae.state_dict(), pop_ckpt)

    cfg = {
        "seed": 42,
        "runtime": {
            "exp_name": "scp_test",
            "dry_run": False,
            "resume": True,
            "save_every_epochs": 1,
            "output_root": str(tmp_path / "outputs"),
            "log_root": str(tmp_path / "logs"),
        },
        "model": model_cfg,
        "sc_fm": {
            "stage1_pop_ae_checkpoint": str(pop_ckpt),
            "model_dim": 16,
            "num_layers": 2,
            "num_heads": 4,
            "mlp_ratio": 2.0,
            "ema_decay": 0.99,
            "max_dyadic_m": 3,
        },
        "data": {
            "vocab_path": str(vocab_path),
            "processed_root": str(ds_root),
            "datasets": ["syn_formal"],
        },
        "train": {
            "epochs": 1,
            "steps_per_epoch": 2,
            "b_cond": 2,
            "k_pop": 2,
            "sample_n_min": 6,
            "sample_n_max": 8,
            "lr": 1e-3,
            "lambda_sec": 1.0,
            "gamma_cal": 0.5,
            "cal_warmup_steps": 2,
            "use_bf16": False,
        },
        "eval": {"secant_steps": 1, "decode_ode_steps": 4, "eval_max_cells": 24},
    }

    handles = load_formal_dataset_handles(ds_root, ["syn_formal"])
    sampler = ConditionGroupedPopulationSampler(handles, vocab, split="train", n_min=6, n_max=8, b_cond=2, k_pop=2, steps_per_epoch=2)
    batch = sampler.sample_batch()
    assert batch["x_ctrl"].shape[0] == 4  # B_cond * K_pop

    out_dir = tmp_path / "outputs" / "scp_test"
    log_dir = tmp_path / "logs" / "scp_test"
    from src.utils.logging import setup_logger

    logger = setup_logger("scp_fm.test_stage2", log_file=log_dir / "train.log")
    scp_model = train_stage2_sc_fm(cfg, handles, vocab, out_dir, torch.device("cpu"), logger, log_dir=log_dir)

    # Confirm Stage-1 weights stay frozen while Stage-2 weights update.
    assert all(not p.requires_grad for p in scp_model.pop_ae.parameters())
    assert (out_dir / "checkpoints" / "sc_fm_trainer_state.pt").exists()

    # Resume epoch 1 -> 2
    cfg["train"]["epochs"] = 2
    scp_model = train_stage2_sc_fm(cfg, handles, vocab, out_dir, torch.device("cpu"), logger, log_dir=log_dir)
    hist = json.loads((out_dir / "train_history.json").read_text(encoding="utf-8"))
    assert [int(r["epoch"]) for r in hist] == [1, 2]

    # Zero-shot unseen gene G3 prediction & evaluation metrics.
    eval_dir = evaluate_scp_fm_unseen(
        cfg=cfg,
        scp_model=scp_model,
        handles=handles,
        vocab=vocab,
        context_to_idx=sampler.context_to_idx,
        output_dir=out_dir,
        device=torch.device("cpu"),
        logger=logger,
        eval_split="test",
    )
    assert (eval_dir / "scp_fm_test_summary.json").exists()
    summary = json.loads((eval_dir / "scp_fm_test_summary.json").read_text(encoding="utf-8"))
    assert "pearson_delta_all" in summary and "deg_mmd2_at_20" in summary

    m_single = compute_perturbation_metrics(x[130:155], x[130:155], x[100:125], deg_idx=list(range(20)))
    assert abs(m_single["deg_r2_at_20"] - 1.0) < 1e-5
    assert abs(normalized_recovery(0.8, 0.2, 1.0, higher_is_better=True) - 0.75) < 1e-6
