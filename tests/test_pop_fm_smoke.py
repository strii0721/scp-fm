"""Smoke tests covering config loading, preprocessing transforms, Pop-FM modules, and metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.cli.train_pop_ae import train_models, train_single_cell_baseline
from src.data.pop_dataset import PopulationSetSampler, SingleCellDataset, load_dataset_handles
from src.evaluation.metrics import (
    PreparedEvalTarget,
    compute_center_redundancy,
    compute_distribution_and_tail_metrics,
    compute_subsampling_invariance,
    evaluate_population_pair,
)
from src.evaluation.pop_fm_eval import run_experiment_1, run_experiment_2
from src.nn.baselines import SingleCellAutoencoder
from src.nn.pop_autoencoder import PopAutoencoder
from src.preprocess.transforms import cp10k_log1p
from src.utils.config import load_config, resolve_exp_dirs
from src.utils.logging import setup_logger


def test_config_inheritance_and_overrides(tmp_path: Path) -> None:
    base_cfg = tmp_path / "base.yaml"
    child_cfg = tmp_path / "child.yaml"
    base_cfg.write_text("seed: 1\nmodel:\n  num_centers: 32\n  latent_dim: 512\n", encoding="utf-8")
    child_cfg.write_text("_base_: base.yaml\nseed: 7\n", encoding="utf-8")

    cfg = load_config(child_cfg, overrides=["--model.num_centers=16", "--dry-run"])
    assert cfg["seed"] == 7
    assert cfg["model"]["num_centers"] == 16
    assert cfg["model"]["latent_dim"] == 512
    assert cfg["runtime"]["dry_run"] is True


def test_cp10k_log1p_handles_zero_rows() -> None:
    raw = np.array([[0.0, 0.0, 0.0], [100.0, 300.0, 600.0]], dtype=np.float32)
    out = cp10k_log1p(raw)
    assert out.dtype == np.float32
    assert np.all(out[0] == 0.0)
    expected_row1 = np.log1p(np.array([1000.0, 3000.0, 6000.0], dtype=np.float32))
    np.testing.assert_allclose(out[1], expected_row1, rtol=1e-5)


def test_population_encoder_permutation_invariance_and_decoder_cell_independence() -> None:
    torch.manual_seed(0)
    model = PopAutoencoder(
        gene_dim=32,
        model_cfg={
            "num_centers": 6,
            "latent_dim": 16,
            "enc_hidden_dim": 32,
            "dec_model_dim": 16,
            "dec_layers": 2,
            "dec_heads": 4,
        },
    )
    model.eval()

    x = torch.randn(2, 10, 32)
    perm = torch.randperm(10)
    p1 = model.encode(x)
    p2 = model.encode(x[:, perm, :])
    assert p1.shape == (2, 7, 16)
    torch.testing.assert_close(p1, p2, rtol=1e-5, atol=1e-5)

    # Modifying cells 1..3 must have zero effect on cell 0's predicted velocity.
    x_u_a = torch.randn(2, 4, 32)
    x_u_b = x_u_a.clone()
    x_u_b[:, 1:, :] = torch.randn(2, 3, 32)
    u = torch.full((2,), 0.4)
    v_a = model.decoder(x_u_a, u, p1)
    v_b = model.decoder(x_u_b, u, p1)
    torch.testing.assert_close(v_a[:, 0, :], v_b[:, 0, :], rtol=1e-5, atol=1e-5)


def test_training_losses_and_backward_pass() -> None:
    torch.manual_seed(1)
    model = PopAutoencoder(
        gene_dim=24,
        model_cfg={
            "num_centers": 4,
            "latent_dim": 16,
            "enc_hidden_dim": 32,
            "dec_model_dim": 16,
            "dec_layers": 1,
            "dec_heads": 4,
        },
    )
    x_a = torch.rand(3, 8, 24)
    x_b = torch.rand(3, 8, 24)
    losses = model.compute_training_losses(x_a, x_b)
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])
    assert model.encoder.centers.grad is not None

    sc_ae = SingleCellAutoencoder(gene_dim=24, latent_dim=16, hidden_dim=32)
    sc_loss = sc_ae.compute_loss(x_a[0])
    sc_loss.backward()
    assert torch.isfinite(sc_loss)


def test_synthetic_memmap_sampler_and_metrics(tmp_path: Path) -> None:
    ds_dir = tmp_path / "syn_ds"
    ds_dir.mkdir()
    x = np.random.default_rng(0).uniform(0.0, 3.0, size=(80, 20)).astype(np.float32)
    np.save(ds_dir / "X_log1p.npy", x)
    meta = {
        "dataset_name": "syn_ds",
        "x_file": "X_log1p.npy",
        "control_label": "non-targeting",
        "target_conditions": ["non-targeting"],
        "splits": {
            "train": {"non-targeting": {"start": 0, "end": 40, "count": 40}},
            "pool": {"non-targeting": {"start": 40, "end": 60, "count": 20}},
            "eval": {"non-targeting": {"start": 60, "end": 80, "count": 20}},
            "val": {},
        },
    }
    stats = {"condition_top_degs": {"non-targeting": list(range(10))}}
    (ds_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    (ds_dir / "condition_stats.json").write_text(json.dumps(stats), encoding="utf-8")

    handles = load_dataset_handles(tmp_path, ["syn_ds"])
    sampler = PopulationSetSampler(handles, split="train", n_min=4, n_max=8, batch_size=2, steps_per_epoch=2)
    x_a, x_b, tags = sampler.sample_batch(n_cells=6)
    assert x_a.shape == (2, 6, 20)
    assert x_b.shape == (2, 6, 20)
    assert len(tags) == 2

    sc_ds = SingleCellDataset(handles, split="train")
    assert len(sc_ds) == 40
    assert sc_ds[0].shape == (20,)

    metrics = evaluate_population_pair(x[40:60], x[60:80], marker_idx=list(range(10)))
    assert all(k in metrics for k in ("r_mean_all", "e_corr", "e_corr_rmse", "mmd2_pca", "w2_pca", "r_q05_deg", "d_tail"))

    ref_dist = compute_distribution_and_tail_metrics(x[40:60], x[60:80], marker_idx=list(range(10)), seed=42)
    prepared = PreparedEvalTarget(x[60:80], marker_idx=list(range(10)), device=torch.device("cpu"), seed=42)
    batch_dist = prepared.evaluate_batch(torch.from_numpy(x[40:60]).unsqueeze(0))[0]
    for k in ("mmd2_pca", "w2_pca", "r_q05_deg", "r_q95_deg", "d_tail"):
        assert abs(batch_dist[k] - ref_dist[k]) < 1e-4, f"Mismatch for {k}: {batch_dist[k]} vs {ref_dist[k]}"

    p_ref = np.ones((5, 8), dtype=np.float32)
    p_draws = np.ones((4, 5, 8), dtype=np.float32) + 0.01
    sub_m = compute_subsampling_invariance(p_draws, p_ref)
    assert sub_m["bias_frob"] > 0
    assert abs(sub_m["bias_pct"] - 100.0 * sub_m["bias_rel"]) < 1e-8

    w = np.random.default_rng(2).uniform(0.0, 1.0, size=(30, 6))
    red_m = compute_center_redundancy(w)
    assert 0.0 <= red_m["rho_kappa"] <= 1.0
    assert red_m["sigma_kappa_mean"] > 0.0
    assert "active_center_frac" not in red_m
    assert len(red_m["center_weight_stds"]) == 6

    # Verify Experiment 1 includes Metric 1 + decoded Metrics 4 & 5 and excludes Metric 6.
    tiny_model = PopAutoencoder(
        gene_dim=20,
        model_cfg={"num_centers": 4, "latent_dim": 8, "enc_hidden_dim": 16, "dec_model_dim": 16, "dec_layers": 1, "dec_heads": 4},
    )
    test_logger = setup_logger("scp_fm.test_eval_contract")
    res1 = run_experiment_1(
        model=tiny_model,
        handles_by_name={"syn_ds": handles[0]},
        exp1_cfg={
            "sample_sizes": [4, 8],
            "num_draws": 3,
            "decode_draws": 2,
            "pool_decode_draws": 2,
            "encode_batch_size": 2,
            "decode_batch_size": 2,
            "ode_steps": 2,
            "ode_method": "euler",
            "clamp_nonneg": True,
            "targets": [{"dataset": "syn_ds", "condition": "non-targeting"}],
        },
        device=torch.device("cpu"),
        logger=test_logger,
        seed=42,
    )
    cond1 = res1["conditions"]["syn_ds::non-targeting"]
    assert "metric6" not in cond1
    assert "active_center_frac" not in json.dumps(cond1)
    assert all(k in cond1["full_pool"] for k in ("mmd2_pca", "w2_pca", "r_q05_deg", "r_q95_deg", "d_tail"))
    for n_key in ("4", "8"):
        entry = cond1["by_sample_size"][n_key]
        assert all(k in entry for k in ("var_frob", "var_rel", "bias_frob", "bias_rel", "bias_pct", "decoded"))
        assert all(k in entry["decoded"] for k in ("mmd2_pca", "w2_pca", "r_q05_deg", "r_q95_deg", "d_tail"))

    # Verify Experiment 2 includes Metric 6 (rho_kappa + cell-wise std) and excludes active_center_frac.
    res2 = run_experiment_2(
        model=tiny_model,
        sc_baseline=None,
        handles_by_name={"syn_ds": handles[0]},
        exp2_cfg={"ode_steps": 2, "ode_method": "euler", "clamp_nonneg": True, "eval_max_cells": 20, "decode_cell_chunk": 10},
        device=torch.device("cpu"),
        logger=test_logger,
        seed=42,
    )
    assert "active_center_frac" not in json.dumps(res2)
    m6_row = res2["per_condition"][0]["metric6"]
    assert "rho_kappa" in m6_row and "sigma_kappa_mean" in m6_row and len(m6_row["center_weight_stds"]) == 4
    assert "e_corr" in res2["per_condition"][0]["metrics"]["pop_fm"]


def test_exp_dirs_and_checkpoint_resume(tmp_path: Path) -> None:
    ds_dir = tmp_path / "data" / "syn_ds"
    ds_dir.mkdir(parents=True)
    x = np.random.default_rng(3).uniform(0.0, 2.0, size=(60, 16)).astype(np.float32)
    np.save(ds_dir / "X_log1p.npy", x)
    meta = {
        "dataset_name": "syn_ds",
        "x_file": "X_log1p.npy",
        "control_label": "non-targeting",
        "target_conditions": ["non-targeting"],
        "splits": {"train": {"non-targeting": {"start": 0, "end": 60, "count": 60}}, "pool": {}, "eval": {}, "val": {}},
    }
    stats = {"condition_top_degs": {"non-targeting": list(range(8))}}
    (ds_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    (ds_dir / "condition_stats.json").write_text(json.dumps(stats), encoding="utf-8")

    cfg = {
        "seed": 42,
        "runtime": {
            "exp_name": "EXP_Test",
            "dry_run": False,
            "resume": True,
            "save_every_epochs": 1,
            "output_root": str(tmp_path / "outputs"),
            "log_root": str(tmp_path / "logs"),
        },
        "model": {
            "num_centers": 4,
            "latent_dim": 16,
            "enc_hidden_dim": 32,
            "dec_model_dim": 16,
            "dec_layers": 1,
            "dec_heads": 4,
        },
        "train": {
            "epochs": 1,
            "steps_per_epoch": 2,
            "batch_size": 2,
            "sample_n_min": 4,
            "sample_n_max": 8,
            "lr": 1e-3,
            "use_bf16": False,
        },
        "single_cell_baseline": {"enabled": True, "batch_size": 8, "max_steps": 2, "log_every": 1},
    }

    exp_name, out_dir, log_dir = resolve_exp_dirs(cfg)
    assert exp_name == "exp_test"
    assert out_dir == tmp_path / "outputs" / "exp_test"
    assert log_dir == tmp_path / "logs" / "exp_test"

    handles = load_dataset_handles(tmp_path / "data", ["syn_ds"])
    logger = setup_logger("scp_fm.test_resume", log_file=log_dir / "run.log")
    train_models(
        cfg,
        handles,
        output_dir=out_dir,
        device=torch.device("cpu"),
        logger=logger,
        log_dir=log_dir,
        run_sc_baseline=False,
    )

    ckpt_dir = out_dir / "checkpoints"
    assert (ckpt_dir / "pop_trainer_state.pt").exists()
    assert (ckpt_dir / "pop_encoder_best.pt").exists()
    assert (ckpt_dir / "flow_decoder_best.pt").exists()
    assert (ckpt_dir / "pop_autoencoder_ep001.pt").exists()
    assert not (ckpt_dir / "single_cell_ae.pt").exists()

    # Resume PopAutoencoder with epochs=2 and ensure epoch 1 is preserved and epoch 2 appends.
    cfg["train"]["epochs"] = 2
    train_models(
        cfg,
        handles,
        output_dir=out_dir,
        device=torch.device("cpu"),
        logger=logger,
        log_dir=log_dir,
        run_sc_baseline=False,
    )
    history = json.loads((out_dir / "train_history.json").read_text(encoding="utf-8"))
    assert [int(r["epoch"]) for r in history] == [1, 2]
    assert (ckpt_dir / "pop_autoencoder_ep002.pt").exists()

    # Separately train SingleCellAutoencoder baseline (decoupled EXP_002 stage).
    train_single_cell_baseline(
        cfg,
        handles,
        output_dir=out_dir,
        device=torch.device("cpu"),
        logger=logger,
        log_dir=log_dir,
    )
    assert (ckpt_dir / "single_cell_ae.pt").exists()
    lines = (log_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 3


def test_spherical_manifold_encoder_and_x1_fullrank_decoder() -> None:
    torch.manual_seed(7)
    model = PopAutoencoder(
        gene_dim=32,
        model_cfg={
            "num_centers": 6,
            "latent_dim": 16,
            "enc_hidden_dim": 32,
            "normalize_keys": True,
            "dec_model_dim": 16,
            "dec_layers": 2,
            "dec_heads": 4,
            "dec_param_mode": "x1",
        },
    )
    model.eval()
    x = torch.rand(2, 12, 32)
    perm = torch.randperm(12)
    p1 = model.encode(x)
    p2 = model.encode(x[:, perm, :])
    torch.testing.assert_close(p1, p2, rtol=1e-5, atol=1e-5)

    # Cell 0 prediction must remain invariant when cells 1..3 change in x1 mode.
    x_u_a = torch.randn(2, 4, 32)
    x_u_b = x_u_a.clone()
    x_u_b[:, 1:, :] = torch.randn(2, 3, 32)
    u = torch.full((2,), 0.5)
    torch.testing.assert_close(model.decoder(x_u_a, u, p1)[:, 0, :], model.decoder(x_u_b, u, p1)[:, 0, :], rtol=1e-5, atol=1e-5)

    samples = model.decoder.sample(p1, num_cells=5, num_steps=4, method="heun", clamp_nonneg=True)
    assert samples.shape == (2, 5, 32)
    assert torch.all(samples >= 0.0)

    model.train()
    losses = model.compute_training_losses(x, torch.rand(2, 12, 32), lambda_orth=0.1, lambda_cons=0.05, lambda_anchor=0.1, cons_mode="cosine")
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])
    assert losses["loss_anchor"] >= 0.0
    assert model.encoder.centers.grad is not None

