"""A paired, variable-size training comparison must change only the targets."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_pop_tasks import fixture_input, load, mini_config

from src.cli.eval_pop_fm import summarize
from src.cli.preprocess import prepare
from src.cli.run_pop_fm_val import identity, job_id, paths, train_one
from src.cli.supervision import arm_configs, check_histories, output, report
from src.data.paired_samples import PairedSamples, sample_pairs
from src.nn.pop_autoencoder import PopAutoencoder
from src.preprocess.pop_fm_preprocess import checksum

EXPERIMENT = "exp_015"
PREVIOUS = "exp_012"


@pytest.mark.parametrize("n", [128, 129, 159, 254, 255, 256, 257, 1000])
def test_pair_draw_is_disjoint_and_uses_the_whole_eligible_size(n):
    ids = np.arange(1, n + 1)
    plan = sample_pairs([[ids]], [17, 0], 2, 3, 128)
    k = min(128, n // 2)
    assert (plan.minimum, plan.maximum, plan.cells) == (k, k, 6 * k)
    for pair in plan.ids.reshape(-1, 2, 128):
        assert not pair[:, k:].any()
        assert len(np.unique(pair[:, :k])) == 2 * k
        assert set(pair[:, :k].ravel()).issubset(ids)
    assert not np.array_equal(plan.ids[0], plan.ids[1])


def test_both_arms_share_inputs_and_validation_targets():
    line = SimpleNamespace(
        train=[np.arange(7), np.arange(7, 17)],
        validation=[np.arange(17, 27)],
        x=np.arange(30, dtype="float32")[:, None],
    )
    data = SimpleNamespace(cells=4, gene_dim=1, lines=[line])
    spec = {"batch_size": 8, "steps_per_epoch": 3, "validation_batches": 2}
    a, b = [
        PairedSamples(data, dict(spec, supervision=k), 17, "cpu", 5)
        for k in ("same", "independent")
    ]
    assert len(a.table) == 28  # padding plus 27 eligible cells only
    assert a.epoch(0).digest == b.epoch(0).digest != a.epoch(1).digest
    for x, y in zip(a.batches(a.epoch(0)), b.batches(b.epoch(0)), strict=True):
        assert torch.equal(x.x, x.target) and torch.equal(x.x, y.x)
        assert torch.equal(x.mask, y.mask)
        for i, mask in enumerate(x.mask):
            left, right = (
                set(x.x[i, mask, 0].tolist()),
                set(y.target[i, mask, 0].tolist()),
            )
            assert left.isdisjoint(right)
            assert any((left | right).issubset(pool) for pool in line.train)
    for x, y in zip(
        a.batches(a.validation, validation=True),
        b.batches(b.validation, validation=True),
        strict=True,
    ):
        assert torch.equal(x.x, y.x) and torch.equal(x.target, y.target)
        assert x.mask.all() and (x.x != x.target).all() and (x.target >= 17).all()
    line.validation = [np.arange(17, 24)]
    with pytest.raises(ValueError, match="Validation"):
        PairedSamples(data, dict(spec, supervision="same"), 17, "cpu", 5)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_padding_and_loss_are_equivalent_to_separate_unpadded_groups(
    tmp_path, monkeypatch, device
):
    cfg = mini_config(EXPERIMENT, tmp_path)
    model = PopAutoencoder(7, cfg["model"]).to(device)
    x = torch.rand((2, 5, 7), device=device, requires_grad=True)
    y = torch.rand_like(x)
    y[y < 0.5] = 0
    mask = torch.arange(5, device=device)[None, :] < torch.tensor(
        [[2], [5]], device=device
    )

    # Use the same noise/time at each valid position in padded and unpadded calls.
    def constant(shape, **kw):
        return torch.full(shape, 0.35, device=kw["device"], dtype=kw["dtype"])

    monkeypatch.setattr(torch, "randn", constant)
    monkeypatch.setattr(torch, "rand", constant)
    noise = torch.Generator(device=device)
    actual = model.loss_components(x, noise, target=y, cell_mask=mask)
    pop = model.encoder(x, cell_mask=mask)
    pieces = []
    for i, n in enumerate([2, 5]):
        one = model.encoder(x[i : i + 1, :n])
        torch.testing.assert_close(pop[i], one[0], atol=1e-5, rtol=1e-5)
        pieces.append(
            torch.stack(model.decoder.loss_components(y[i : i + 1, :n], one, noise))
        )
    torch.testing.assert_close(
        torch.stack(actual[:2]), torch.stack(pieces).mean(0), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(actual[2], model.encoder.orthogonality_loss())
    sum(actual).backward()
    assert x.grad[mask].abs().sum() > 0 and not x.grad[~mask].any()
    changed = model.loss_components(
        x.masked_fill(~mask[..., None], 10),
        noise,
        target=y.masked_fill(~mask[..., None], 20),
        cell_mask=mask,
    )
    torch.testing.assert_close(torch.stack(actual), torch.stack(changed))


def test_joint_report_and_pair_checks(tmp_path):
    cfg, jobs = load(EXPERIMENT)
    old, original_jobs = load(PREVIOUS)
    assert jobs == original_jobs and len(jobs) == 15
    for key in (
        "cells",
        "cases",
        "seeds",
        "model",
        "train",
        "evaluation",
        "preprocess",
    ):
        assert cfg[key] == old[key]
    fixture_input(tmp_path / "toy.h5")
    cfg = mini_config(EXPERIMENT, tmp_path)
    cfg["evaluation"].pop("paired")
    cfg["evaluation"]["reference"].update(repeats=10, batch_size=3)
    if cfg["model"].get("decoder") == "cvae":
        cfg["evaluation"]["ode_steps"] = None
        cfg["train"]["monitor"]["ode_steps"] = None
    old = {k: v for k, v in cfg.items() if k != "supervision"}
    old["runtime"] = dict(old["runtime"], exp_name=PREVIOUS)

    def run(spec):
        prepare(spec)
        for case in spec["cases"]:
            job = (case, 11, "pop")
            dest = paths(spec)[0] / job_id(job)
            dest.mkdir(parents=True)
            train_one(spec, job, dest, "test", identity(spec, job), None, device="cpu")

    run(old)
    summarize(old, paths(old)[0])
    cfg["supervision"]["training_sha256"] = checksum(
        output(old) / "summary/training.json"
    )
    for spec in arm_configs(cfg).values():
        run(spec)
    report(cfg)
    report(cfg, verify=True)
    dest = output(cfg)
    with (dest / "summary/metrics.csv").open() as f:
        metrics = list(csv.DictReader(f))
    assert len(metrics) == 9
    histories = [
        json.loads((dest / a / "runs/B1_pop_11/history.json").read_text())
        for a in arm_configs(cfg)
    ]
    histories[0][0]["train_pair_sha256"] = "changed"
    with pytest.raises(ValueError, match="training draws"):
        check_histories(*histories)
    (dest / "summary/metrics.csv").write_text("changed")
    with pytest.raises(ValueError, match="Changed report"):
        report(cfg, verify=True)
