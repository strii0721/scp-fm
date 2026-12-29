"""Replay numerical checks without changing the registered model or original scores."""

import json
import math

import numpy as np
import torch

from src.cli.pop_fm.exp_270 import OUT, PANELS, cohort
from src.cli.pop_fm.score_269 import load_model
from src.data.pop_fm.observed import CONFIG as C
from src.data.pop_fm.observed import save_json
from src.evaluation.pop_fm.checks_270 import Encoder, change, direction, rel
from src.nn.pop_fm.alpha.neural_population import MAX_EXPRESSION


def log_expected(logits, mu, logsd):
    """E[min(exp(X),B)] for the gated normal, evaluated before exponentiating."""
    gate = logits.double().sigmoid()
    mu = mu.double()
    sd = logsd.double().exp()
    cap = math.log(MAX_EXPRESSION)
    t = (cap - mu) / sd
    partial = mu + 0.5 * sd.square() + torch.special.log_ndtr(t - sd)
    capped = torch.exp(partial.clamp(max=cap)) + MAX_EXPRESSION * torch.special.ndtr(-t)
    result = gate * capped.clamp(max=MAX_EXPRESSION)
    if not torch.isfinite(result).all():
        raise ValueError("unresolved numerical problem")
    return result


@torch.no_grad()
def stable_support(enc, z):
    model = enc.net
    p, h = model.unpack(enc.as_matrix(z))
    active = p > 0
    v = h[active]
    old = model.net.expected(v)
    logits, mu, ls = model.net.params(v)
    y = log_expected(logits, mu, ls)
    bad = ~torch.isfinite(old)
    if bad.any():
        assert torch.all(
            (mu + 0.5 * (2 * ls).exp())[bad]
            > math.log(torch.finfo(mu.dtype).max) - 0.001
        )
    good = ~bad
    maxdiff = float((y[good] - old[good].double()).abs().max()) if good.any() else 0.0
    return (y.numpy(), p[active]), int(bad.sum()), maxdiff


def replay(enc, x, index, j, original):
    z = enc.encode(x)
    target, bad, delta0 = stable_support(enc, z)
    assert not bad
    dz = direction(z, [27002, index, j, 1])
    out = []
    for scale in (1, 10):
        z1 = (z + scale * 0.001 * dz).astype(z.dtype)
        support, bad, delta = stable_support(enc, z1)
        value = change(support, target)
        observed = original["decode_" + str(scale)]
        assert (observed is None) == (bad > 0)
        out.append(
            [
                value,
                bad,
                max(delta, delta0),
                abs(value - observed) if observed is not None else None,
            ]
        )
    return out


def identical_centers(model, x):
    _, idx, ct = np.unique(
        model.anchors, axis=0, return_inverse=True, return_counts=True
    )
    overlap = ct[idx.reshape(-1)] > 1
    if overlap.sum() != 2:
        raise ValueError(
            "expected exactly one pair of equal centers in this checkpoint"
        )
    a = model.encode(x, "balanced")
    b = model.encode(np.tile(x, (2, 1)), "balanced")

    def collapsed(z):
        return np.vstack((z[~overlap], z[overlap].sum(0)))

    return [rel(b, a), rel(b[~overlap], a[~overlap]), rel(collapsed(b), collapsed(a))]


def check(panel):
    data, genes, meta = cohort(panel)
    dest = OUT / panel
    prior = json.loads((dest / "stress.json").read_text())
    assert all(meta[k] == prior[k] for k in ("conditions", "input_hash", "counts"))
    index = list(PANELS).index(panel)
    result = {}
    for seed in C["seeds"]:
        net, _ = load_model(panel, 128, False, seed, genes)
        for how in ("soft", "nearest"):
            name = f"learned_128_{how}_{seed}"
            enc = Encoder(name, how, net)
            rows = prior["results"][name]["rows"]
            result[name] = [
                replay(enc, x, index, j, rows[j]) for j, x in enumerate(data)
            ]
            print(panel, name, "verified", flush=True)
    copy = None
    if panel == "norman":
        net, _ = load_model(panel, 512, False, 17, genes)
        copy = np.array([identical_centers(net, x) for x in data])
        ref = [r["copy"] for r in prior["results"]["learned_512_balanced_17"]["rows"]]
        np.testing.assert_allclose(copy[:, 0], ref, rtol=0, atol=1e-12)
        print(panel, "duplicate maximum", copy.max(0), flush=True)
        copy = copy.tolist()
    save_json(dest / "precision.json", {"replayed": result, "duplicate": copy, **meta})


if __name__ == "__main__":
    import sys

    check(sys.argv[1])
