"""One prespecified training path, no checkpoint selection on held-out data."""

import argparse
import subprocess
import time

import numpy as np
import torch
from .data import Data, SEEDS, P, N, BASE, keyed, write_json, sha


def fit(seed, batch=8, steps=6400):
    from src.nn.pop_fm.alpha.conditional_nb import ConditionalNB

    out = BASE / "outputs" / "exp_271" / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "fit.json").exists():
        raise FileExistsError("A completed fit must not be replaced")
    db = Data()
    torch.manual_seed(seed)
    model = ConditionalNB(P).cuda()
    # Compact the GPU pool to exclude all calibration/test rows.
    groups = [db.pool(*key) for key in db.fit_groups]
    ind = np.concatenate(groups)
    lengths = np.array(list(map(len, groups)))
    starts = lengths.cumsum() - lengths
    data = torch.empty((len(ind), P), dtype=torch.int16, device="cuda")
    gene_counts = torch.zeros(P, device="cuda", dtype=torch.float64)
    for a in range(0, len(ind), 4096):
        part = torch.from_numpy(db.x[ind[a : a + 4096]]).cuda()
        data[a : a + len(part)] = part
        gene_counts += part.sum(0, dtype=torch.float64)
    with torch.no_grad():
        init = (gene_counts + 1.0).log()
        model.readout.bias.copy_(init - init.mean())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=3e-4,
        total_steps=steps,
        pct_start=0.06,
        cycle_momentum=False,
        div_factor=10,
        final_div_factor=3,
    )
    gen = np.random.default_rng(keyed("train", seed))
    history = []
    start = time.time()
    print(
        "start", seed, len(groups), len(ind), torch.cuda.get_device_name(), flush=True
    )
    metrics = torch.zeros(4, device="cuda")
    for i in range(1, steps + 1):
        g = gen.integers(0, len(groups), size=(batch, 1))
        idx = starts[g] + gen.integers(0, lengths[g], size=(batch, N))
        x = data[torch.as_tensor(idx, device="cuda")]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, nll, kl = model.objective(x, kl_weight=min(i / 1000.0, 1.0))
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
        opt.step()
        sched.step()
        metrics += torch.stack([loss.detach(), nll, kl, grad])
        if i % 100 == 0:
            row = [i, *((metrics / 100).tolist()), time.time() - start]
            assert np.isfinite(row).all(), row
            metrics.zero_()
            history.append(row)
            print("step,loss,nll,kl,norm,elapsed", row, flush=True)
    tmp = out / "weights.tmp"
    torch.save(model.state_dict(), tmp)
    tmp.replace(out / "model.pt")
    write_json(
        out / "fit.json",
        dict(
            seed=seed,
            commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            batch=batch,
            steps=steps,
            n_fit=len(ind),
            pools=len(groups),
            history=history,
            weight_hash=sha(out / "model.pt"),
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            train_s=time.time() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int, choices=SEEDS)
    fit(p.parse_args().seed)
