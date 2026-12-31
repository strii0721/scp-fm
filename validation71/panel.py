"""Frozen per-background scoring coordinates, fitted only on training controls/targets."""

import time
import numpy as np
import torch
import torch.nn.functional as F
from .data import Data, SHARED, P, keyed, write_json, sha


def normalize(x):
    x = x.float()
    return torch.log1p(x * (1e4 / x.sum(-1, keepdim=True)))


def first_pcs(x, k, seed):
    """Top PCs of a centered matrix by randomized range finding, oversampling 32."""
    width = min(k + 32, min(x.shape))
    gen = torch.Generator(device=x.device).manual_seed(seed)
    u = torch.randn(x.shape[1], width, device=x.device, generator=gen)
    for i in range(7):
        q = torch.linalg.qr(x @ u, mode="reduced").Q
        u = torch.linalg.qr(x.T @ q, mode="reduced").Q
    proj = x @ u
    lam, v = torch.linalg.eigh(proj.T.double() @ proj.double())
    return u @ v.flip(1)[:, :k].float()


def to_gpu(x, rows, device="cuda"):
    out = torch.empty((len(rows), P), dtype=torch.float32, device=device)
    for a in range(0, len(rows), 2048):
        part = rows[a : a + 2048]
        out[a : a + len(part)] = normalize(torch.from_numpy(x[part]).to(device))
    return out


@torch.no_grad()
def build():
    db = Data()
    base = SHARED / "panel"
    base.mkdir(exist_ok=True)
    start = time.time()
    summary = {}
    gen = torch.Generator().manual_seed(12121)
    theta = F.normalize(torch.randn(256, 50, generator=gen), dim=1)
    np.save(base / "directions.npy", theta.numpy())
    for i, b in enumerate(db.bgs):
        rows = db.fit_rows(b)
        x = to_gpu(db.x, rows)
        n = len(rows)
        seen = (x > 0).sum(0, dtype=torch.int32)
        x -= x.mean(0)
        var = x.square().mean(0, dtype=torch.float64)
        var[seen * 5 < n] = -1.0
        assert (var >= 0).sum() >= 200, (b, n, (var >= 0).sum())
        panel = torch.argsort(var, descending=True, stable=True)[:200]
        v = first_pcs(x, 50, keyed("score-PCA", b))
        del x
        fp = base / f"{i:02}.npz"
        np.savez(fp, genes=panel.cpu().numpy(), v=v.cpu().numpy(), bg=b)
        summary[b] = dict(
            n=n, eligible=int((seen * 5 >= n).sum()), file=fp.name, sha=sha(fp)
        )
        print(i, b, n, summary[b]["eligible"], time.time() - start, flush=True)
    write_json(base / "summary.json", summary)


if __name__ == "__main__":
    build()
