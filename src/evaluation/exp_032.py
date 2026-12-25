"""Decode four gene statistics from P and from the decoder's pre-noise context."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.evaluation.pop_diagnosis import (
    condition_samples,
    decode,
    destination,
    encode,
    interval,
    rank_effect,
    rng,
    save_rows,
)
from src.utils.io import atomic_json_save, atomic_torch_save

STATS = ("mu", "variance", "zero", "u")
PROBES = ("P_ridge", "h_ridge", "P_mlp", "h_mlp")
SOURCES = (*PROBES, "decoder", "bootstrap", "train_mean")


def features(model, p):
    # Extract W_P from the same [P,z] layer as MLPDecoder.forward.
    flat = p.flatten(1)
    decoder = model.decoder
    layer = decoder.input
    w = layer.weight[:, : decoder.population_dim]
    h = F.linear(flat, w, layer.bias)
    return flat, h


def statistics(x, comparison):
    """All targets use the same independent-of-test reference for U."""
    if len(x) < 2 or x.shape[1] != comparison.shape[0]:
        raise ValueError("Wrong population dimensions")
    u = rank_effect(x.T.contiguous(), comparison)
    return torch.stack(
        [x.mean(0), x.var(0, correction=1), (x == 0).float().mean(0), u.float()]
    )


@dataclass
class Group:
    P: torch.Tensor
    h: torch.Tensor
    Y: torch.Tensor


def groups(model, data, role, ref, cfg, device):
    """Draw auxiliary groups for probe fitting only. Validation/test are full inputs."""
    items = getattr(data, role)
    populations = []
    ys = []
    for i, label in enumerate(sorted(set(items) - {"control"})):
        pool = items[label]
        subsets = [pool]
        if role == "train":
            generator = rng(cfg, cfg["probe"]["seed"], i)
            for _ in range(cfg["probe"]["draws"]):
                subsets.append(
                    generator.choice(pool, min(len(pool), cfg["cells"]), replace=False)
                )
        for ids in subsets:
            x = torch.as_tensor(data.x[ids], device=device)
            populations.append(model.encoder(x[None]))
            ys.append(statistics(x, ref))
    P, h = features(model, torch.cat(populations))
    return Group(P, h, torch.stack(ys))


def standardize(x, valid, test):
    # A single scalar preserves the native relative scale of features. Center
    # and scale estimates never include either held-out partition.
    center = x.mean(0)
    scale = (x - center).square().mean().sqrt()
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError("Constant features")
    return tuple((u - center) / scale for u in (x, valid, test))


def ridge(inputs, targets, penalties):
    """Dual ridge. Each statistic has a validation-selected regularizer."""
    x, v, t = (a.double() for a in inputs)
    y, vy = targets
    eigen, U = torch.linalg.eigh((x @ x.T) / x.shape[1])
    eigen = eigen.clamp_min(0)
    valid_cross = ((v @ x.T) / x.shape[1]) @ U
    y64 = y.flatten(1).double()

    def predict(cross, lam):
        weights = (cross / (eigen + lam)) @ U.T
        return (weights @ y64).float().reshape(len(cross), *y.shape[1:])

    errors = []
    for lam in penalties:
        if lam <= 0:
            raise ValueError("Positive ridge parameter required")
        errors.append((predict(valid_cross, lam) - vy).square().mean((0, 2)))
    losses = torch.stack(errors)
    choices = losses.argmin(0).tolist()
    test_cross = ((t @ x.T) / x.shape[1]) @ U
    selected = {b: predict(test_cross, penalties[b]) for b in sorted(set(choices))}
    result = torch.stack([selected[b][:, j] for j, b in enumerate(choices)], 1)
    return result, {
        "lambda": [penalties[b] for b in choices],
        "validation_mse": losses.cpu().tolist(),
    }


def mlp(inputs, targets, spec, seed, path):
    train, v, t = inputs
    y, vy = targets
    torch.manual_seed(seed)
    network = nn.Sequential(
        nn.Linear(train.shape[1], spec["hidden"]),
        nn.SiLU(),
        nn.Linear(spec["hidden"], y.shape[1] * y.shape[2]),
    ).to(train.device)
    opt = torch.optim.AdamW(
        network.parameters(),
        lr=spec["lr"],
        weight_decay=spec["weight_decay"],
        fused=train.is_cuda,
    )
    rand = torch.Generator(device=train.device).manual_seed(seed)
    best = None
    trace = []
    minimum = float("inf")
    for epoch in range(1, spec["epochs"] + 1):
        network.train()
        for ix in torch.randperm(len(train), device=train.device, generator=rand).split(
            spec["batch"]
        ):
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(network(train[ix]), y[ix].flatten(1))
            loss.backward()
            opt.step()
        network.eval()
        with torch.no_grad():
            score = F.mse_loss(network(v), vy.flatten(1)).item()
        if not np.isfinite(score):
            raise FloatingPointError("Nonfinite readout validation score")
        trace.append(score)
        if score < minimum:
            minimum = score
            selected = epoch
            best = {
                key: value.detach().clone()
                for key, value in network.state_dict().items()
            }
        elif epoch - selected >= spec["patience"]:
            break
    network.load_state_dict(best)
    atomic_torch_save({k: x.cpu() for k, x in best.items()}, path)
    with torch.no_grad():
        return network(t).reshape(len(t), *y.shape[1:]), {
            "validation_mse": trace,
            "epoch": selected,
        }


def squared_error(estimate, target):
    # Preserve the condition axis until the paired bootstrap. Draws do not
    # represent new conditions.
    return (estimate.double() - target).square().mean(-1)


@torch.no_grad()
def sampled_errors(cfg, data, model, seed, device, ref, test):
    results = {"decoder": [], "bootstrap": []}
    for j, name in enumerate(sorted(data.test)):
        x = data.x[data.test[name]]
        p = encode(model, x, device)
        estimates = {"decoder": [], "bootstrap": []}
        for r in range(cfg["evaluation"]["rounds"]):
            generated = decode(model, p, cfg, seed, r, j, len(x))
            actual = x[rng(cfg, 4, r, j).integers(len(x), size=len(x))]
            for source, values in zip(estimates, (generated, actual), strict=True):
                estimates[source].append(
                    statistics(torch.as_tensor(values, device=device), ref)
                )
        for name, values in estimates.items():
            results[name].append(torch.stack(values))
    result = {}
    for k, blocks in results.items():
        stacked = torch.stack(blocks, 1)
        result[k] = (squared_error(stacked, test.Y).mean(0), stacked.mean(0))
    return result


def evaluate(cfg, data, model, seed, device, out):
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("Freeze autoencoder before fitting readouts")
    spec = cfg["probe"]
    ref_ids = rng(cfg, spec["seed"], 1000).choice(
        data.train["control"], len(data.c2), replace=False
    )
    ref = (
        torch.as_tensor(data.x[ref_ids], device=device)
        .T.contiguous()
        .sort(dim=1)
        .values
    )
    with torch.no_grad():
        train, valid, test = [
            groups(model, data, role, ref, cfg, device)
            for role in ("train", "valid", "test")
        ]
    baseline = train.Y[:: spec["draws"] + 1].mean(0)
    mu = train.Y.mean(0)
    scale = (train.Y - mu).square().mean((0, 2), keepdim=True).sqrt()
    if not torch.isfinite(scale).all() or (scale == 0).any():
        raise ValueError("Constant target statistic")
    y = ((train.Y - mu) / scale, (valid.Y - mu) / scale)
    info = {}
    errors = {}
    predictions = {}
    normalization = {"y_mean": mu.cpu().numpy(), "y_scale": scale.cpu().numpy()}
    for source in ("P", "h"):
        a, b, c = [getattr(g, source) for g in (train, valid, test)]
        inputs = standardize(a, b, c)
        normalization[source + "_mean"] = a.mean(0).cpu().numpy()
        normalization[source + "_scale"] = float((a - a.mean(0)).square().mean().sqrt())
        for method in ("ridge", "mlp"):
            name = source + "_" + method
            if method == "ridge":
                v, meta = ridge(inputs, y, spec["ridge"])
            else:
                v, meta = mlp(
                    inputs, y, spec["mlp"], seed + spec["seed"], out / (name + ".pt")
                )
            info[name] = meta
            predictions[name] = v * scale + mu
            errors[name] = squared_error(predictions[name], test.Y)
            print(
                name,
                "validation choice",
                meta.get("epoch", meta.get("lambda")),
                flush=True,
            )
    for name, (err, values) in sampled_errors(
        cfg, data, model, seed, device, ref, test
    ).items():
        errors[name] = err
        predictions[name] = values
    predictions["train_mean"] = baseline.expand_as(test.Y)
    errors["train_mean"] = squared_error(baseline, test.Y)
    output = {k: v.cpu().numpy() for k, v in predictions.items()}
    np.savez_compressed(
        out / "predictions.npz",
        genes=data.genes,
        targets=sorted(data.test),
        ref_rows=ref_ids,
        truth=test.Y.cpu().numpy(),
        **output,
    )
    np.savez_compressed(out / "normalization.npz", **normalization)
    atomic_json_save(info, out / "selection.json")
    em = torch.stack([errors[k] for k in SOURCES])
    am = torch.stack([squared_error(predictions[k], test.Y) for k in SOURCES])
    if not torch.isfinite(em).all() or not torch.isfinite(am).all():
        raise FloatingPointError("Nonfinite test error")
    np.savez(
        out / "errors.npz",
        names=SOURCES,
        targets=sorted(data.test),
        metrics=STATS,
        mse=em.cpu().numpy(),
        mean_prediction_mse=am.cpu().numpy(),
    )


def relative(mse):
    """Divide by squared errors of the training mean after pooling conditions."""
    if not np.isfinite(mse).all() or (mse[..., -1:, :] <= 0).any():
        raise ValueError("Undefined normalized error")
    return np.sqrt(mse / mse[..., -1:, :])


def summarize(cfg, root, arms):
    values = {}
    averaged = {}
    seeds = []
    checks = {}
    detail = []
    common = None
    for loss, seed in arms:
        path = destination(root, loss, seed)
        with np.load(path / "errors.npz") as z:
            np.testing.assert_array_equal(z["names"], SOURCES)
            np.testing.assert_array_equal(z["metrics"], STATS)
            targets = z["targets"]
            mse = z["mse"]
            avg = z["mean_prediction_mse"]
        with np.load(path / "predictions.npz") as z:
            np.testing.assert_array_equal(targets, z["targets"])
            for k in (
                "genes",
                "targets",
                "ref_rows",
                "truth",
                "train_mean",
                "bootstrap",
            ):
                value = z[k]
                first = checks.setdefault(k, value)
                if value.dtype.kind == "f":
                    np.testing.assert_allclose(first, value, rtol=1e-5, atol=2e-6)
                else:
                    np.testing.assert_array_equal(first, value)
            for j, label in enumerate(SOURCES):
                delta = z[label].astype(np.float64) - z["truth"]
                np.testing.assert_allclose(
                    avg[j], np.mean(delta**2, axis=2), atol=1e-9, rtol=2e-5
                )
        if common is None:
            common = mse[-2:]
        np.testing.assert_allclose(mse[-2:], common, atol=1e-9, rtol=1e-5)
        if np.any(avg > mse + 2e-7):
            raise ValueError("Inconsistent averaging of repeated predictions")
        values.setdefault(loss, []).append(mse)
        averaged.setdefault(loss, []).append(avg)
        for name, score, block in zip(SOURCES, relative(mse.mean(1)), mse, strict=True):
            seeds.append(
                {
                    "loss": loss,
                    "seed": seed,
                    "source": name,
                    **dict(zip(STATS, score, strict=True)),
                }
            )
            for label, row in zip(targets, block, strict=True):
                detail.append(
                    {
                        "loss": loss,
                        "seed": seed,
                        "target": label,
                        "source": name,
                        **dict(zip(STATS, row, strict=True)),
                    }
                )
    table = []
    paired = []
    repeated = []
    indices = condition_samples(cfg, len(targets))
    weights = np.stack([np.bincount(k, minlength=len(targets)) for k in indices]) / len(
        targets
    )
    for loss, err in values.items():
        arr = np.stack(err)
        r = relative(arr.mean(2)).mean(0)
        rb = relative(np.einsum("bc,slct->bslt", weights, arr, optimize=True)).mean(1)
        rm = relative(np.stack(averaged[loss]).mean(2)).mean(0)
        for i, name in enumerate(SOURCES):
            table.append(
                {"loss": loss, "source": name, **dict(zip(STATS, r[i], strict=True))}
            )
            repeated.append(
                {"loss": loss, "source": name, **dict(zip(STATS, rm[i], strict=True))}
            )
        for a, b in [
            ("h_ridge", "P_ridge"),
            ("h_mlp", "P_mlp"),
            ("decoder", "h_ridge"),
            ("decoder", "h_mlp"),
            ("decoder", "bootstrap"),
        ]:
            ia, ib = SOURCES.index(a), SOURCES.index(b)
            for j, stat in enumerate(STATS):
                bounds = interval(rb[:, ia, j] - rb[:, ib, j])
                paired.append(
                    {
                        "loss": loss,
                        "a": a,
                        "b": b,
                        "stat": stat,
                        "a_minus_b": r[ia, j] - r[ib, j],
                        "low": bounds[0],
                        "high": bounds[1],
                    }
                )
    save_rows(root / "scores.csv", table)
    save_rows(root / "seeds.csv", seeds)
    save_rows(root / "paired.csv", paired)
    save_rows(root / "mean_predictions.csv", repeated)
    save_rows(root / "condition_mse.csv", detail)
    print(table)
