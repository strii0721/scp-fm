"""EXP_018 control fit, paired count model and analytic distribution checks."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from scipy.stats import nbinom

from src.nn.count_utils import log_cp10k
from src.nn.normal_scores import intervals, normal_scores, pit_noise
from src.nn.pop_copula import dependence_gaussians
from src.nn.variant_018 import build, prepare
from src.nn.zinb_marginal import fit_zinb, marginal_nll, sample_target
from src.nn.zinb_quantile import quantile
from src.preprocess.copula_basis import load_basis


@pytest.fixture
def example(tmp_path):
    cfg = yaml.safe_load(Path("configs/experiments/exp_018_refine.yaml").read_text())
    cfg["runtime"]["output_root"] = str(tmp_path)
    cfg["preprocess"] = {"expected_genes": 7}
    cfg["model"] = {
        "num_centers": 2,
        "latent_dim": 8,
        "enc_hidden_dim": 12,
        "enc_layers": 2,
    }
    cfg["variant"]["copula"].update(rank=2, hidden_dim=12)
    rng = np.random.default_rng(27)
    lines = []
    for name in ("a", "b", "c"):
        counts = rng.poisson(1.8, (80, 8)).astype(np.int32)
        counts[:, -1] = rng.poisson(11000, len(counts))
        lines.append(
            SimpleNamespace(
                name=name,
                control="ctrl",
                counts=counts,
                fit={"ctrl": np.arange(40), "other": np.arange(40, 60)},
                valid={"ctrl": np.arange(60, 80)},
            )
        )
    return cfg, SimpleNamespace(lines=lines, data_id="tiny")


def test_basis_fits_only_pooled_training_controls(example):
    cfg, data = example
    prepare(cfg, data, "cpu")
    basis = load_basis(cfg, data)
    spec = cfg["variant"]["copula"]
    x = torch.from_numpy(np.concatenate([line.counts[:40] for line in data.lines]))[
        None
    ]
    z = normal_scores(x, fit_zinb(x, spec), pit_noise(120, 8, spec["pit_seed"], "cpu"))[
        0
    ].numpy()
    np.testing.assert_allclose(z.mean(0), basis["center"], atol=1e-6)
    np.testing.assert_allclose(z.std(0, ddof=1), basis["scale"], atol=1e-6)
    a = basis["rotation"]
    np.testing.assert_allclose(a.T @ a, np.eye(2), atol=1e-6)
    np.testing.assert_allclose(
        np.linalg.eigvalsh(np.corrcoef(z.T))[-2:], basis["eigenvalues"], atol=1e-6
    )
    standardized = (z - basis["center"]) / basis["scale"]
    residuals = standardized - standardized @ a @ a.T
    np.testing.assert_allclose(residuals.var(0), basis["psi"], atol=2e-6)
    np.testing.assert_allclose((a**2).T @ basis["psi"], basis["residual"], atol=1e-6)
    # Unused counts cannot alter the fit. A changed selection of controls invalidates it.
    data.lines[0].counts[40:] = 100000
    prepare(cfg, data, "cpu")
    np.testing.assert_array_equal(load_basis(cfg, data)["rotation"], a)
    data.lines[1].fit["ctrl"] = np.arange(1, 41)
    with pytest.raises(ValueError, match="control basis"):
        prepare(cfg, data, "cpu")


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="needs CUDA"
            ),
        ),
    ],
)
def test_learning_and_paired_generation(example, device):
    cfg, data = example
    prepare(cfg, data, device)
    model = build(cfg, 17, device, data)
    counts = torch.as_tensor(data.lines[0].counts[:64], device=device).reshape(2, 32, 8)
    x = log_cp10k(counts)

    def loss():
        with torch.autocast(
            device,
            dtype=torch.bfloat16,
            enabled=device == "cuda" and torch.cuda.is_bf16_supported(),
        ):
            return model.losses(x, torch.Generator(device).manual_seed(189), counts)

    parts = loss()
    torch.testing.assert_close(parts, loss())
    sum(parts).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    assert model.decoder.rotation.grad is None
    with pytest.raises(ValueError, match="matching raw counts"):
        model.losses(x, None, counts[..., :-1])
    model.eval()
    monitored = model.generate(x, None, [0, 1])
    output = model.generate(x, None, [1, 17, 1, 0, 0])
    torch.testing.assert_close(
        output, model.generate(x, None, [1, 17, 1, 0, 0]), rtol=0, atol=0
    )
    assert set(output) == set(cfg["variant"]["groups"]) == {"pop", "independent"}
    for name, value in output.items():
        assert value.shape == x.shape
        assert torch.isfinite(value).all() and (value >= 0).all()
        assert not torch.equal(monitored[name], value)
    assert not torch.equal(output["pop"], output["independent"])
    second = build(cfg, 43, device, data)
    second.load_state_dict(model.state_dict())
    torch.testing.assert_close(second.generate(x, None, [0, 1]), monitored)
    assert not torch.equal(
        second.generate(x, None, [1, 43, 1, 0, 0])["pop"], output["pop"]
    )


def test_transformed_normals_share_marginals_only():
    gen = torch.Generator().manual_seed(313)
    a = torch.tensor([[1.0], [1.0], [-1.0]]) / np.sqrt(3)
    psi = torch.full((3,), 0.25)
    s = torch.tensor([[2.25]])
    h, x, y = [torch.randn((1, 80000, d), generator=gen) for d in (1, 3, 3)]
    joint, independent = dependence_gaussians(a, psi, s, h, x, y)
    for draw in (joint, independent):
        torch.testing.assert_close(draw.mean(1), torch.zeros(1, 3), rtol=0, atol=0.02)
        torch.testing.assert_close(draw.var(1), torch.ones(1, 3), rtol=0, atol=0.02)
    assert torch.corrcoef(joint[0].T)[0, 2].item() == pytest.approx(-0.75, abs=0.015)
    assert abs(torch.corrcoef(independent[0].T)[0, 2]) < 0.015


def test_zinb_cdf_quantile_and_tail():
    counts = torch.tensor([[[0, 1, 31, 50000], [1, 2, 32, 50817]]], dtype=torch.int32)
    params = [
        torch.tensor([v], dtype=torch.float64)
        for v in [[0.4, 0.1, 0, 0], [1, 2, 30, 50000], [1, 1.7, 11, 200]]
    ]
    lo, hi = intervals(counts, params)
    pi, mu, k = [v.numpy()[:, None] for v in params]

    def direct(r):
        return np.where(r < 0, 0, pi + (1 - pi) * nbinom.cdf(r, k, k / (mu + k)))

    np.testing.assert_allclose(lo, direct(counts.numpy() - 1), rtol=1e-9)
    np.testing.assert_allclose(hi, direct(counts.numpy()), rtol=1e-9)
    torch.testing.assert_close(quantile((lo + hi) / 2, *params), counts.double())
    z = normal_scores(counts, params, torch.full((2, 4), 0.5, dtype=torch.float64))
    torch.testing.assert_close(
        torch.special.ndtr(z.double()), (lo + hi) / 2, atol=1e-7, rtol=0
    )
    # At each exact geometric CDF step, choose the smallest admissible integer.
    r = np.array([0, 1, 30, 31, 32, 33, 45])
    thresholds = 1.0 - np.exp2(-r - 2.0)
    u = torch.tensor(np.column_stack((thresholds, np.nextafter(thresholds, 1.0))))[None]
    ones = torch.ones(1, 2)
    result = quantile(u, ones / 2, ones, ones)
    np.testing.assert_array_equal(result.numpy()[0], np.column_stack((r, r + 1)))


def test_marginal_likelihood_matches_explicit_mass(example):
    cfg, _ = example
    spec = cfg["variant"]["copula"]
    pred = tuple(
        torch.tensor([v], requires_grad=True)
        for v in ([0.3, 0.8, 0.01], [1.8, 2.7, 60000.0], [2.1, 4.0, 3000.0])
    )
    expected = tuple(
        torch.tensor([v])
        for v in ([0.9, 0.3, 0.0], [4.2, 2.1, 62100.0], [1.2, 0.3, 500.0])
    )
    sampled = sample_target(expected, torch.Generator().manual_seed(17), spec)
    assert sampled.shape == (1, 3, 256)
    pi, mu, k = [v.unsqueeze(-1).double() for v in pred]
    log_nb = torch.distributions.NegativeBinomial(
        k, logits=mu.log() - k.log()
    ).log_prob(sampled.double())
    log_mass = torch.where(
        sampled == 0,
        torch.logaddexp(pi.log(), (-pi).log1p() + log_nb),
        (-pi).log1p() + log_nb,
    )
    actual = marginal_nll(pred, expected, torch.Generator().manual_seed(17), spec)
    torch.testing.assert_close(actual, -log_mass.mean().float(), rtol=1e-5, atol=1e-6)
