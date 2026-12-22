"""Tests for the zero-expression gate in EXP_012."""

import math

import pytest
import torch
import torch.nn.functional as F

from src.nn.pop_autoencoder import PopAutoencoder


def model(gated=True):
    torch.manual_seed(17)
    return PopAutoencoder(
        3,
        {
            "num_centers": 2,
            "latent_dim": 8,
            "enc_hidden_dim": 8,
            "dec_model_dim": 8,
            "dec_layers": 1,
            "dec_heads": 2,
            "dec_param_mode": "v_skip",
            "zero_gate": gated,
        },
    )


def test_matched_initialization_flow_and_random_streams():
    baseline, gated = model(False), model()
    initial, state = baseline.state_dict(), gated.state_dict()
    assert state.keys() - initial.keys() == {
        f"decoder.{layer}_head.{p}"
        for layer in ("expression", "detection")
        for p in ("weight", "bias")
    }
    for key, value in initial.items():
        assert torch.equal(state[key], value)
    cells = torch.rand(2, 6, 3)
    a, b = (torch.Generator().manual_seed(43) for _ in range(2))
    before = torch.get_rng_state()
    base_flow, zero, base_orth = baseline.loss_components(cells, a)
    flow, gate, orth = gated.loss_components(cells, b)
    assert torch.equal(a.get_state(), b.get_state())
    assert torch.equal(before, torch.get_rng_state())
    assert torch.equal(base_flow, flow) and torch.equal(base_orth, orth)
    assert zero.ndim == 0 and zero == 0 and gate > 0
    total, constraint = gated.losses(cells, torch.Generator().manual_seed(43))
    torch.testing.assert_close(total, flow + gate)
    torch.testing.assert_close(constraint, orth)


def test_shared_interpolant_and_gate_loss():
    m = model()
    dec = m.decoder
    x = torch.tensor([[[0.0, 0.0, 0.1], [0.0, 2.0, 1.5]]])
    heads = [dec.out_proj, dec.detection_head, dec.expression_head]
    hidden = []
    for head in heads:
        head.register_forward_pre_hook(lambda _, args: hidden.append(args[0]))
    flow, gate, _ = m.loss_components(x, torch.Generator().manual_seed(11))
    assert len(hidden) == 3 and all(h is hidden[0] for h in hidden)
    h = hidden[0]
    p = F.linear(h, dec.detection_head.weight, dec.detection_head.bias).sigmoid()
    a = F.softplus(F.linear(h, dec.expression_head.weight, dec.expression_head.bias))
    d = (x > 0).float()
    expected = -d * p.log() - (1 - d) * (1 - p).log() + d * (a - x).square()
    torch.testing.assert_close(gate, expected.mean())
    gate.backward(retain_graph=True)
    assert dec.detection_head.bias.grad[0] > 0
    assert dec.expression_head.bias.grad[0] == 0
    assert dec.expression_head.weight.grad[1:].abs().sum() > 0
    assert dec.out_proj.weight.grad is None
    assert any(
        t.grad is not None and t.grad.abs().sum() > 0 for t in m.encoder.parameters()
    )
    flow.backward()
    assert dec.velocity_gate.weight.grad.abs().sum() > 0


def test_all_zero_targets_keep_detection_loss_finite():
    m = model()
    with torch.no_grad():
        m.decoder.detection_head.bias.fill_(1000)
    _, gate, _ = m.loss_components(torch.zeros(1, 3, 3), torch.Generator())
    assert torch.isfinite(gate) and gate > 0
    gate.backward()
    assert m.decoder.detection_head.bias.grad.abs().sum() > 0
    assert m.decoder.expression_head.bias.grad.abs().sum() == 0


def test_29_heun_steps_then_one_bernoulli_draw_per_gene(monkeypatch):
    m = model()
    dec = m.decoder
    evaluations = []
    terminal = []

    # Integrate dx/du = u. Heun's rule is exact for this field.
    def velocity(x, u, pop):
        evaluations.append(u[0, 0].item())
        return u.unsqueeze(-1).expand_as(x)

    def hidden(x, u, pop):
        terminal.append((x, u))
        return x.new_zeros(*x.shape[:2], dec.model_dim), None

    monkeypatch.setattr(dec, "forward", velocity)
    monkeypatch.setattr(dec, "_hidden", hidden)
    with torch.no_grad():
        dec.detection_head.bias.zero_()
        dec.expression_head.bias.zero_()
    x = torch.rand(1, 4, 3)
    z = torch.randn(1, 2, 3)
    draws = torch.tensor([[[0.0, 0.5, 0.7], [0.99, 0.22, 0.49]]])
    before = torch.get_rng_state()
    y = m.reconstruct_from_population(x, 2, 30, noise=z, gate_uniform=draws)
    assert torch.equal(before, torch.get_rng_state())
    assert evaluations == pytest.approx([u / 30 for i in range(29) for u in (i, i + 1)])
    assert len(terminal) == 1
    final, time = terminal[0]
    torch.testing.assert_close(time, torch.full_like(time, 29 / 30))
    torch.testing.assert_close(final, z + 0.5 * (29 / 30) ** 2)
    torch.testing.assert_close(y, (draws < 0.5).float() * math.log(2))


@pytest.mark.parametrize(
    "draws",
    [
        None,
        torch.zeros(1, 2, 1),
        torch.ones(1, 2, 3),
        torch.full((1, 2, 3), -0.1),
        torch.full((1, 2, 3), torch.nan),
        torch.zeros(1, 2, 3, dtype=torch.long),
    ],
)
def test_gate_requires_explicit_independent_draws(draws):
    with pytest.raises(ValueError, match="gate_uniform"):
        model().reconstruct_from_population(torch.ones(1, 2, 3), 2, gate_uniform=draws)
