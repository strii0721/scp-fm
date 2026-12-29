import csv
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.cli.benchmarks import exp_019 as task
from src.data.benchmarks.norman import NormanSplit
from src.data.sampling.norman_sampling import NormanPopulations, population_loss
from src.nn.pop_fm.alpha.pop_autoencoder import PopAutoencoder
from src.nn.pop_fm.alpha.mlp.variant_009 import MLPDecoder, gaussian_mmd2
from src.nn.pop_fm.alpha.mlp.variant_019 import build
from src.utils.config import load_config


@pytest.fixture
def cfg():
    return load_config("configs/experiments/exp_019.yaml")


@pytest.fixture
def toy():
    x = np.random.default_rng(34).random((900, 6), dtype=np.float32)
    train = {f"A+B{i}": np.arange(i * 5, i * 5 + 5) for i in range(88)}
    train.update({"control": np.arange(440, 480), "A+control": np.arange(480, 630)})
    test = {"A+C": np.arange(630, 678), "A+D": np.arange(678, 900)}
    return NormanSplit(x, train, test, np.array([2, 1, 4]), "fake")


def test_registered_plan(cfg, toy):
    original = load_config("configs/experiments/exp_009_refine.yaml")
    assert cfg["variant"]["mlp"] == original["variant"]["mlp"]
    assert "encoder_checkpoint" not in cfg["variant"]
    assert "gate_seeds" not in cfg["variant"]
    assert "generation" not in cfg and "monitor" not in cfg["train"]
    assert cfg["model"] == {
        k: v for k, v in original["model"].items() if not k.startswith("dec_")
    }
    assert cfg["train"]["lambda_orth"] == 0.1
    assert "shared" not in cfg
    assert cfg["norman"]["splits"] == list(range(5))
    assert cfg["seeds"] == [17, 43, 89]
    pop = NormanPopulations(toy, cfg, 1)
    assert len(pop.valid) == 8
    assert {"control", "A+control"} <= set(pop.fit)
    assert not (set(pop.valid) & set(pop.fit))
    assert set(pop.valid + pop.fit) == set(toy.train)
    assert len(pop.inputs) == 10
    for r, draw in enumerate(NormanPopulations(toy, cfg, 1).inputs):
        np.testing.assert_array_equal(draw["A+C"], toy.test["A+C"])
        assert len(set(draw["A+D"])) == 128
        for name, rows in draw.items():
            np.testing.assert_array_equal(rows, pop.inputs[r][name])
    for role, labels in (("fit", pop.fit), ("valid", pop.valid)):
        allowed = np.concatenate([toy.train[k] for k in labels])
        plan = pop.plan(role, 3, 8, 12123)
        np.testing.assert_array_equal(pop.plan(role, 3, 8, 12123), plan)
        for group in plan.reshape(-1, 128):
            rows = group[group >= 0]
            assert len(set(rows)) == len(rows)
            assert np.isin(rows, allowed).all()


def test_minimum_population_size_only_applies_to_mmd(cfg, toy):
    toy.test["A+C"] = toy.test["A+C"][:1]
    assert len(NormanPopulations(toy, cfg, 1).inputs[0]["A+C"]) == 1
    toy.train["A+B1"] = toy.train["A+B1"][:1]
    with pytest.raises(ValueError, match=r"MMD requires at least two cells for A\+B1"):
        NormanPopulations(toy, cfg, 1)


def test_ragged_loss_equal_weight(cfg, toy):
    pop = NormanPopulations(toy, cfg, 1)
    plan = np.array([[[1, 2, -1], [4, 5, 8], [7, 9, -1]]])
    ((blocks, counts),) = pop.batches(plan, torch.device("cpu"))
    assert [list(b.shape) for b in blocks] == [[2, 2, 6], [1, 3, 6]]
    weight = torch.tensor(1.0, requires_grad=True)
    model = SimpleNamespace(losses=lambda x, gen: (weight * x.mean(), weight**2))
    loss, orth = population_loss(model, blocks, None, counts)
    expected = np.mean([toy.x[rows[rows >= 0]].mean() for rows in plan[0]])
    assert loss.item() == pytest.approx(expected)
    assert orth.item() == 1
    (loss + orth).backward()
    assert weight.grad.item() == pytest.approx(expected + 2)


@pytest.fixture
def model(cfg, toy):
    torch.manual_seed(17)
    cfg["model"].update(num_centers=2, latent_dim=8, enc_hidden_dim=8)
    cfg["variant"]["mlp"].update(width=8, hidden=16)
    return build(cfg, toy.x.shape[1], "cpu")


def test_joint_mmd_updates_encoder_and_decoder(model, cfg, toy):
    reference = PopAutoencoder(
        6, {**cfg["model"], "dec_model_dim": 8, "dec_heads": 2, "dec_layers": 1}
    )
    reference.encoder.load_state_dict(model.encoder.state_dict(), strict=True)
    assert isinstance(model.decoder, MLPDecoder)
    assert len(model.decoder.blocks) == 2
    assert all(p.requires_grad for p in model.parameters())
    x = torch.from_numpy(toy.x[:24].reshape(3, 8, 6))
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(43))
    with torch.no_grad():
        expected = gaussian_mmd2(model.decoder(reference.encoder(x), noise), x)
    loss, orth = model.losses(x, torch.Generator().manual_seed(43))
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(orth, model.encoder.orthogonality_loss())
    # Check the MMD gradient alone, without relying on the center penalty.
    loss.backward()
    for module in (
        model.encoder.key_mlp,
        model.encoder.value_mlp,
        model.decoder.input,
        model.decoder.output,
    ):
        grads = [p.grad for p in module.parameters()]
        assert all(g is not None and g.isfinite().all() for g in grads)
        assert sum(g.abs().sum() for g in grads) > 0


def test_variable_input_and_fixed_output(cfg, toy, model, monkeypatch, tmp_path):
    pop = NormanPopulations(toy, cfg, 3)
    pred = task.reconstruct(model, pop, cfg, 17, torch.device("cpu"), 0)
    assert pred.shape == (2, 128, 6)
    assert np.isfinite(pred).all() and (pred >= 0).all()
    np.testing.assert_array_equal(pred, task.reconstruct(model, pop, cfg, 17, "cpu", 0))
    assert not np.array_equal(
        pred[0], task.reconstruct(model, pop, cfg, 17, "cpu", 1)[0]
    )
    with pytest.raises(ValueError, match="Noise"):
        model(torch.ones(1, 48, 6), torch.ones(2, 128, 6))

    def check(generated, real, control, output, threads):
        assert output == tmp_path and threads == cfg["evaluation"]["threads"]
        assert len(real["A+D"]) == 222
        for i, label in enumerate(pop.inputs[0]):
            np.testing.assert_array_equal(generated[label], pred[i][:, toy.eval_genes])
            np.testing.assert_array_equal(
                real[label], toy.x[toy.test[label]][:, toy.eval_genes]
            )
        np.testing.assert_array_equal(
            control, toy.x[toy.train["control"]][:, toy.eval_genes]
        )
        return {"score": 3}

    monkeypatch.setattr(task, "evaluate", check)
    assert task.score(pop, pred, tmp_path, cfg["evaluation"]["threads"], 0) == {
        "score": 3
    }


def test_summary_requires_all_models_and_valid_identities(cfg, tmp_path):
    stamp = {"plans": {}}
    for split in cfg["norman"]["splits"]:
        folder = tmp_path / f"split_{split}"
        folder.mkdir()
        plan = {"split": split}
        stamp["plans"][str(split)] = key = task.digest(plan)
        task.atomic_json_save(plan, folder / "plan.json")
        for i, seed in enumerate([None, *cfg["seeds"]]):
            d = folder / "sampled" if seed is None else folder / "runs" / f"seed_{seed}"
            dest = d / "done.json"
            identity = task.digest([key, seed])
            rounds = [
                {
                    "round": r,
                    "identity": task.digest([identity, r]),
                    "valid_de": 37,
                    "scores": dict.fromkeys(
                        reversed(task.METRICS), (split + i + r) / 100
                    ),
                }
                for r in range(10)
            ]
            row = {
                "split": split,
                "seed": seed,
                "identity": identity,
                "rounds": rounds,
                "scores": task._average([record["scores"] for record in rounds]),
            }
            task.atomic_json_save(row, dest)
    result = task.summarize(cfg, tmp_path, stamp)
    assert result["sampled"] == pytest.approx(dict.fromkeys(task.METRICS, 0.065))
    assert result["pop"] == pytest.approx(dict.fromkeys(task.METRICS, 0.085))
    with (tmp_path / "summary/scores.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 20 * 11 + 10 + 2
    task.atomic_json_save({**row, "rounds": rounds[:-1]}, dest)
    with pytest.raises(ValueError, match="Incomplete evaluation"):
        task.summarize(cfg, tmp_path, stamp)
    task.atomic_json_save({**row, "seed": 13}, dest)
    with pytest.raises(ValueError, match="Wrong split"):
        task.summarize(cfg, tmp_path, stamp)
    dest.unlink()
    with pytest.raises(FileNotFoundError):
        task.summarize(cfg, tmp_path, stamp)


def test_average_does_not_turn_undefined_ranks_into_zero():
    row = dict.fromkeys(task.METRICS, 0.5)
    other = {**row, "de_spearman_lfc_sig": None}
    assert task._average([row, other]) == other


def test_one_job_per_gpu(cfg, monkeypatch, tmp_path):
    calls = []

    def capture(cmd, **args):
        card = args["env"]["CUDA_VISIBLE_DEVICES"]
        assert cmd[cmd.index("--gpus") + 1] == card
        calls.append(
            (
                card,
                int(cmd[cmd.index("--split") + 1]),
                int(cmd[cmd.index("--seed") + 1]),
            )
        )

    monkeypatch.setattr(task.subprocess, "run", capture)
    task.launch("test.yaml", cfg, tmp_path, ["2", "5"])
    assert len(calls) == len({(k, s) for _, k, s in calls}) == 15
    assert [sum(c == card for c, _, _ in calls) for card in ("2", "5")] == [8, 7]


def test_resume_revalidates_inputs_and_outputs(cfg, toy, tmp_path, monkeypatch):
    # No training, scoring or study data is needed to check the persistence contract.
    monkeypatch.setattr(task, "prepare", lambda *args: None)
    monkeypatch.setattr(task, "load_split", lambda *args: toy)
    task.prepare_all(cfg, tmp_path, "unit-test")
    task.prepare_all(cfg, tmp_path, "unit-test")
    with pytest.raises(ValueError, match="revision"):
        task.prepare_all(cfg, tmp_path, "different")
    stamp = task._read(tmp_path / "prepared.json")
    plan = task._read(tmp_path / "split_0" / "plan.json")
    assert len(plan["inputs"]) == 10
    assert len(plan["inputs"][0]["A+C"]) == 48
    task.atomic_json_save(
        {**plan, "inputs": plan["inputs"][:1]}, tmp_path / "split_0/plan.json"
    )
    with pytest.raises(ValueError, match="Modified sampling"):
        task.run_seed(cfg, tmp_path, stamp, 0, 17, torch.device("cpu"))


def test_paired_rounds_resume_and_coverage(cfg, toy, tmp_path, model, monkeypatch):
    pop = NormanPopulations(toy, cfg, 2)
    calls = []

    def metric(candidate, real, control, output, threads):
        r = int(output.name.split("_")[1])
        calls.append((output.parent.name, r))
        for label, ids in pop.inputs[r].items():
            np.testing.assert_array_equal(
                real[label], toy.x[toy.test[label]][:, toy.eval_genes]
            )
            if output.parent.name == "sampled":
                np.testing.assert_array_equal(
                    candidate[label], toy.x[ids][:, toy.eval_genes]
                )
            else:
                assert candidate[label].shape == (128, len(toy.eval_genes))
        task.atomic_json_save({"valid": len(real)}, output / "coverage.json")
        for name in ["results.csv", "agg_results.csv"]:
            (output / name).write_text("synthetic")
        return dict.fromkeys(task.METRICS, r / 10)

    monkeypatch.setattr(task, "evaluate", metric)
    base = tmp_path / "sampled"
    ref = task.evaluate_rounds(pop, cfg, base, "ref")
    pred = task.evaluate_rounds(pop, cfg, tmp_path / "model", "model", 17, model, "cpu")
    assert len(calls) == 20
    assert (
        ref["scores"]
        == pred["scores"]
        == pytest.approx(dict.fromkeys(task.METRICS, 0.45))
    )
    assert task.evaluate_rounds(pop, cfg, base, "ref") == ref and len(calls) == 20
    (base / "round_04" / "results.csv").write_text("corrupted")
    with pytest.raises(ValueError, match="modified evaluation"):
        task.evaluate_rounds(pop, cfg, base, "ref")


def test_bad_device_or_unregistered_run_cannot_start(cfg, monkeypatch):
    for flags in (
        ["--gpus", "0,0"],
        ["--stage", "run", "--split", "5", "--seed", "17"],
        ["--stage", "run", "--split", "1", "--seed", "21"],
    ):
        monkeypatch.setattr(
            "sys.argv",
            ["exp_019", "--config", "configs/experiments/exp_019.yaml", *flags],
        )
        with pytest.raises(SystemExit) as exc:
            task.main()
        assert exc.value.code == 2
