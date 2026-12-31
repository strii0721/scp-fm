"""Estimate a single global compact codec across all fitting backgrounds and both platforms."""

import argparse
import time
import subprocess
import numpy as np
import torch
import torch.nn.functional as F

from .data import Data, P, CTRL, SEEDS, BASE, keyed, rng, write_json, sha
from .panel import first_pcs


@torch.no_grad()
def fit(seed):
    from src.nn.pop_fm.beta.population_counts import CompactCounts

    start = time.time()
    out = BASE / "outputs" / "exp_272" / f"seed{seed}"
    out.mkdir(exist_ok=True, parents=True)
    if (out / "fit.json").exists():
        raise FileExistsError("A completed fit must not be replaced")
    db = Data()
    device = "cuda"
    torch.manual_seed(seed)
    ntc = [db.pool(*key) for key in db.fit_groups if key[1] == CTRL]
    ids = np.concatenate(ntc)
    depth = db.depth[ids]

    def rates(indices):
        x = torch.from_numpy(db.x[indices]).to(device).float()
        return x * (1e4 / x.sum(-1, keepdim=True))

    x = torch.empty(len(ids), P, device=device)
    for j in range(0, len(ids), 4096):
        x[j : j + 4096] = rates(ids[j : j + 4096])
    avg = x.mean(0)
    var = x.var(0, correction=0)
    std = var.sqrt().clamp_min(0.15)
    x -= avg
    x /= std
    pc = first_pcs(x, 48, keyed(seed, "pc"))
    print("controls and PCs", len(x), time.time() - start, flush=True)
    marker = torch.zeros((P, 8), device=device)
    for i in range(8):
        marker[pc[:, i].topk(32).indices, i] = 1 / 32
    comp_cuts = torch.quantile(
        x @ marker, torch.arange(1, 16, device=device) / 16, dim=0
    ).T
    scores = x @ pc
    norm = F.normalize(scores, dim=-1)
    centers = norm[torch.randperm(len(norm), device=device)[:16]]
    for _ in range(12):
        membership = F.one_hot((norm @ centers.T).argmax(1), 16).float()
        raw = membership.T @ norm
        centers = torch.where(
            raw.norm(dim=1, keepdim=True) > 1e-9, F.normalize(raw, dim=1), centers
        )
    del x
    # Mean response is computed on train targets minus matched development controls.
    response = []
    ctrl_means = {k: rates(db.pool(*k)).mean(0) for k in db.fit_groups if k[1] == CTRL}
    for b, c, r in db.fit_groups:
        if c != CTRL:
            cell_mean = rates(db.pool(b, c, r)).mean(0)
            response.append((cell_mean - ctrl_means[(b, CTRL, r)]) / std)
    response = torch.stack(response)
    rest = response - (response @ pc) @ pc.T
    resp = first_pcs(rest - rest.mean(0), 48, keyed(seed, "response"))
    axes = torch.linalg.qr(torch.cat([pc, resp], 1).double()).Q
    rest = response.double() - (response.double() @ axes) @ axes.T
    risk = rest.square().mean(0)
    order = torch.cat(
        [
            risk.argsort(descending=True, stable=True),
            torch.arange(P, ((P + 63) // 64) * 64, device=device),
        ]
    )
    w = torch.linalg.qr(torch.randn(64, 12, device=device, dtype=torch.double)).Q.T
    hv = var.argsort(descending=True, stable=True)[:192]
    # Fixed linear bins in log depth based only on control quantiles.
    d = np.log1p(depth)
    edges = np.linspace(*np.quantile(d, [0.0005, 0.9995]), 33)
    centers_d = (edges[1:] + edges[:-1]) / 2

    def fp(z):
        return torch.as_tensor(z, device=device, dtype=torch.float64)

    state = dict(
        avg=fp(avg),
        scale=fp(std),
        axes=axes,
        marker=fp(marker),
        centers=fp(centers),
        order=order,
        w=w,
        hv=hv,
        ntc_depth=fp(np.mean(depth)),
        depth_cuts=fp(edges[1:-1]),
        depth_levels=fp(centers_d),
        comp_cuts=fp(comp_cuts),
        location=fp(0.0),
        spread=fp(1.0),
        noise=fp(1.0),
    )
    coarse = CompactCounts(state)
    print(
        "response axes",
        len(response),
        sum(coarse.sizes),
        time.time() - start,
        flush=True,
    )
    # Within-NTC sampling s.d.; do not conflate between-background variation with noise.
    blocks = []
    for j, pool in enumerate(ntc):
        idx = rng("standard", seed, j).choice(pool, (12, 128))
        x = torch.from_numpy(db.x[idx]).to(device)
        blocks.append(coarse.raw(x))
    raw = torch.stack(blocks)
    location = raw.mean((0, 1))
    spread = raw.var(1, correction=1).mean(0).sqrt()
    spread = spread.clamp_min(1e-5)
    noise = (
        spread[96 : 96 + coarse.blocks * 12]
        .view(1, coarse.blocks, 12)
        .square()
        .mean(2, keepdim=True)
        .sqrt()
        .clamp_min(1e-4)
    )
    state.update(location=location, spread=spread, noise=noise)
    assert all(torch.isfinite(v).all() for v in state.values())
    tmp = out / "fit.tmp"
    torch.save(state, tmp)
    tmp.replace(out / "model.pt")
    write_json(
        out / "fit.json",
        dict(
            seed=seed,
            commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            n_fit=sum(len(db.pool(*k)) for k in db.fit_groups),
            n_ntc=len(ids),
            n_responses=len(response),
            dimension=sum(coarse.sizes),
            blocks=coarse.sizes,
            weight_hash=sha(out / "model.pt"),
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            fit_s=time.time() - start,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int, choices=SEEDS)
    fit(p.parse_args().seed)
