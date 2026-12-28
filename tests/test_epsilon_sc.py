import numpy as np
import pytest
import torch

from src.cli.epsilon_sc_train import train_velocity
from src.cli.scp_fm.exp_001 import partition
from src.data.epsilon_batches import PopulationBatches
from src.data.epsilon_cellflow import Query, TrainingData, target_ids
from src.nn.epsilon_flow import (
    EndpointMMD,
    EpsilonVelocity,
    as_code,
    batched_codes,
    cell_features,
    conditions,
    dense_code,
    predict_endpoint,
)
from src.nn.epsilon_inference import control_state, predicted_leaves
from src.nn.restore_blocks import PopFMBlocks
from src.utils.config import load_config


@pytest.fixture
def case():
    torch.manual_seed(153)
    rng = np.random.default_rng(88)
    cfg = load_config("configs/experiments/scp_fm/exp_001.yaml")
    cfg["encoding"].update(capacity=6, fit_block=20, depth=7)
    cfg["sc_fm"].update(
        model_dim=16, num_heads=2, num_layers=1, control_features=5, ema_decay=0.9
    )
    cfg["train"].update(
        steps=12, cal_warmup_steps=4, validate_every=6, b_cond=2, k_pop=3, log_every=4
    )
    x = rng.random((42, 23), dtype=np.float32)
    x[x < 0.4] = 0
    symbols = tuple(f"g{i}" for i in range(23))
    y = np.repeat(
        ["control", "g1+g2", "ctrl+g3", "g4+ctrl", "g4+g6"], [12, 6, 8, 4, 12]
    )
    codec = PopFMBlocks.fit(
        x, genes=symbols, conditions=y, config=dict(cfg["encoding"], seed=23)
    )
    return codec, TrainingData(x, y, symbols, symbols), cfg


def test_frozen_code_roundtrip(case):
    codec, data, _ = case
    h, values = cell_features(codec, torch.tensor(data.expression), 10)
    ids = torch.tensor([[1, 4, 5, 6, 7, 8], [24, 24, 29, 30, 31, 31]])
    for rows, packed in zip(ids, batched_codes(h, values, ids), strict=True):
        code = codec.encode(data.expression[rows], genes=data.genes)
        full = dense_code(codec, code)
        torch.testing.assert_close(packed, full.float(), atol=2e-6, rtol=1e-5)
        restored = codec.reconstruct(as_code(codec, full, len(rows)))
        assert torch.equal(restored, codec.reconstruct(code))


def test_signed_mmd_and_gradient():
    x = torch.tensor([[[[0.0, 1.0]], [[1.0, 0.0]]]], requires_grad=True)
    y = x.detach().clone()
    loss = EndpointMMD(1.0, [1.0])(x, y)
    assert loss.item() == pytest.approx(np.exp(-1) - 1, abs=1e-6)
    loss.backward()
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        EndpointMMD(1.0, [1.0])(x[:, :1], y[:, :1])


def test_targets_and_endpoint_constraints(case):
    codec, data, cfg = case
    pool = PopulationBatches(codec, data, cfg, 78)
    labels = ["g2+g5", "g5+g2", "g1+ctrl"]
    ids = target_ids(labels, data.symbols, "cpu")
    assert torch.equal(ids[0], ids[1])
    with pytest.raises(KeyError):
        target_ids(["missing+ctrl"], data.symbols, "cpu")
    net = EpsilonVelocity(codec.capacity, len(data.genes), cfg["sc_fm"])
    query = Query(data.expression[:6], tuple(labels))
    p = control_state(codec, query)
    predicted = predict_endpoint(net, p, pool.anchor, pool.scale, pool.features, ids)
    assert torch.equal(predicted[0], p)
    torch.nn.init.normal_(net.field.out_proj.weight)
    pred = predict_endpoint(net, p, pool.anchor, pool.scale, pool.features, ids)
    torch.testing.assert_close(pred[0], pred[1])
    r, t, _ = pred.split([7, 7, 12], dim=2)
    torch.testing.assert_close(r, r.mT)
    torch.testing.assert_close(t, t.mT)
    torch.testing.assert_close(r[:, 1], t[:, 0])
    assert torch.all(r[:, 0, 0] == 1)
    m, ft = conditions(pool.features, ids)
    net(
        p.float()[None].expand(3, -1, -1), torch.zeros(3), torch.ones(3), m, ft
    ).square().sum().backward()
    assert net.gene[1].weight.grad.abs().sum() > 0


def test_complete_fit_validation_inference(case, tmp_path):
    codec, data, cfg = case
    codec.save(tmp_path / "epsilon.npz")
    query = Query(data.expression[:6], ("g6+g5", "g7+ctrl"))
    ref = np.stack([data.expression[12:18].mean(0), data.expression[20:25].mean(0)])
    summary = train_velocity(codec, data, query, ref, cfg, 17, tmp_path, "test")
    assert summary["training_cells"] == 42 and summary["best_step"] > 4
    state = torch.load(tmp_path / "velocity.pt", weights_only=True)
    net = EpsilonVelocity(codec.capacity, len(data.genes), cfg["sc_fm"])
    net.load_state_dict(state["velocity"])
    source = control_state(codec, query)
    result = list(
        predicted_leaves(
            codec, net, state, source, query.targets, data.symbols, diagnostics=True
        )
    )
    assert len(result) == 2 and not torch.equal(result[0][1], result[1][1])
    for i, (_, leaves, diag) in enumerate(result):
        idx = target_ids(query.targets[i : i + 1], data.symbols, "cpu")
        pred = predict_endpoint(
            net, source, state["anchor"], state["scale"], state["features"], idx
        )
        y = codec.reconstruct(as_code(codec, pred[0], 6))
        assert torch.equal(y, codec._net.tree.centers[leaves].reshape(6, -1)[:, :23])
        assert diag["positive_components"] > 0
    assert net.field.out_proj.weight.abs().sum() > 0


def test_all_models_covered():
    cfg = load_config("configs/experiments/scp_fm/exp_001.yaml")
    ids = [z for i in range(4) for z in partition(cfg, "all", i, 4)]
    assert len(set(ids)) == len(ids) == 15


def test_locked_predictions_full_scoring_and_integrity(tmp_path, case, monkeypatch):
    """Run the inference and scoring stages separately on held-out synthetic rows."""
    from types import SimpleNamespace

    from src.evaluation import epsilon_cellflow as ev
    from src.evaluation.cellflow import GROUPS
    from src.review.shared import read, save, sha, tag

    codec, train, cfg = case
    cfg["cellflow"].update(splits=[1], test_conditions=[4])
    cfg.update(seeds=[17])
    cfg["evaluation"].update(cells=6, rounds=2)
    dest = tmp_path / "split_1/seed_17"
    dest.mkdir(parents=True)
    codec.save(dest / "epsilon.npz")
    rng = np.random.default_rng(712)
    x = rng.random((40, 23), dtype="f4")
    x[x < 0.4] = 0
    val = Query(x[:6], ("g9+g12", "g10+ctrl"))
    query = Query(x[:6], ("g11+g12", "g12+g13", "g15+g9", "g17+ctrl"))
    truth = x[6:12].reshape(2, 3, -1).mean(1)
    run = tag([cfg, 1, 17])
    stats = train_velocity(codec, train, val, truth, cfg, 17, dest, run)
    save(
        dest / "trained.json",
        dict(
            stats,
            run_id=run,
            split=1,
            seed=17,
            host="toy",
            gpu=-1,
            sha={n: sha(dest / n) for n in ["epsilon.npz", "velocity.pt"]},
        ),
    )
    # No test response or test PCA is available to the generator.
    monkeypatch.setattr(
        ev, "test_query", lambda *a: (query, train.genes, train.symbols)
    )
    ev.generate(cfg, tmp_path, 1, 17, dest, torch.device("cpu"))
    support = np.load(dest / "predictions.npy")
    predictions = ev.predict_round(
        support,
        codec._net.tree.centers.numpy(),
        query.targets,
        23,
        cfg["evaluation"],
        1,
        17,
        0,
    )
    assert all(v.shape == (6, 23) for v in predictions.values())
    group_labels = dict(zip(query.targets, GROUPS, strict=True))
    test_rows = {
        k: np.arange(12 + i * 7, 19 + i * 7) for i, k in enumerate(query.targets)
    }
    benchmark = SimpleNamespace(
        x=x,
        groups=group_labels,
        test=test_rows,
        heldout_controls=np.arange(6),
        pca=np.eye(23)[:, :10],
        train=dict.fromkeys(train.labels),
    )
    monkeypatch.setattr(
        ev,
        "verified_split",
        lambda *a: (benchmark, train.labels, train.genes, None, None),
    )
    ev.score(cfg, tmp_path, 1, 17, dest)
    ev.summary(cfg, tmp_path, tmp_path)
    results = read(tmp_path / "summary/results.json")
    assert results["condition_scores"] == 8 and results["models"] == 1
    assert results["group_counts"] == dict.fromkeys(GROUPS, 1)
    assert results["sources_with_negative_modes"] == 0
    assert results["endpoints"] == 4
    for j, name in enumerate(query.targets):
        r = x[test_rows[name]].astype("f8").mean(0)
        controls = x[:6].astype("f8").mean(0)
        expected_r2 = 1 - np.sum((controls - r) ** 2) / np.sum((r - r.mean()) ** 2)
        assert results["methods"]["control"]["r2_" + GROUPS[j]] == pytest.approx(
            expected_r2
        )
        assert results["methods"]["control"]["e_" + GROUPS[j]] == pytest.approx(
            2 * ((controls - r)[:10] ** 2).sum()
        )
    (dest / "round_01/results.csv").write_text("invalid")
    with pytest.raises(ValueError, match="Modified result"):
        ev.summary(cfg, tmp_path, tmp_path)


def test_original_test_inputs_not_needed_before_15_checkpoints(tmp_path):
    from src.cli.scp_fm.exp_001 import check_training

    cfg = load_config("configs/experiments/scp_fm/exp_001.yaml")
    with pytest.raises(ValueError, match="Incomplete training"):
        check_training(cfg, tmp_path)
