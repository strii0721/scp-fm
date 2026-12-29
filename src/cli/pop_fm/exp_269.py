"""EXP_269: train learned cell features once, swap only the pooling operator."""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import subprocess
import time

import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans

from src.data.pop_fm.observed import CONFIG as C
from src.data.pop_fm.observed import OUT, audit, read, save_json
from src.nn.pop_fm.alpha.neural_population import CellNetwork, NeuralPopulation


def design(width, frozen):
    return ("random" if frozen else "learned") + f"_{width}"


def jobs():
    return [(d, False) for d in C["widths"]] + [(C["random_width"], True)]


def file_for(panel, width, frozen, seed):
    return OUT / panel / f"{design(width, frozen)}_{seed}.pt"


def init_stat(x, seed):
    return np.random.default_rng([seed, 4]).choice(
        len(x), min(len(x), 8192), replace=False
    )


def train_once(x, y, genes, seed, width, frozen, name, device, source):
    start = time.monotonic()
    torch.manual_seed(seed)
    net = CellNetwork(len(genes), C["hidden"], width, frozen)
    stats = init_stat(x, seed)
    net.fit_location(x[stats])
    net.to(device)
    opt = torch.optim.AdamW(
        (p for p in net.parameters() if p.requires_grad),
        lr=C["lr"],
        weight_decay=0.001,
        fused=device.startswith("cuda"),
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=C["epochs"], eta_min=0.1 * C["lr"]
    )
    best = np.inf
    history = []
    rng = torch.Generator().manual_seed(seed + 2690)
    for epoch in range(C["epochs"]):
        net.train()
        total = torch.zeros((), device=device)
        for ids in torch.randperm(len(x), generator=rng).split(C["batch"]):
            batch = x.index_select(0, ids).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")
            ):
                loss = net.loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            total += loss.detach() * len(ids)
        schedule.step()
        net.eval()
        with torch.inference_mode():
            val = sum(
                net.loss(q.to(device)) * len(q) for q in y.split(C["batch"])
            ) / len(y)
        a, b = total.item() / len(x), val.item()
        if not np.isfinite(a + b):
            raise ArithmeticError("Nonfinite loss")
        if b < best:
            best = b
            best_epoch = epoch + 1
            state = copy.deepcopy(net.state_dict())
        history.append([epoch + 1, a, b, round(time.monotonic() - start, 3)])
        print(name.stem, *history[-1], flush=True)
    net.load_state_dict(state)
    net.cpu()
    with torch.no_grad():
        features = torch.cat([net.features(q) for q in x[stats].split(512)]).numpy()
    centers = (
        MiniBatchKMeans(
            C["landmarks"], batch_size=1024, random_state=seed, n_init=3, max_iter=40
        )
        .fit(features)
        .cluster_centers_.astype(np.float64)
    )
    closest = np.partition(cdist(features, centers, "sqeuclidean") / width, 1, axis=1)
    temperature = max(1e-5, float(np.median(closest[:, 1] - closest[:, 0])))
    model = NeuralPopulation(net, centers, temperature, genes)
    meta = {
        "history": history,
        "best_epoch": best_epoch,
        "best_loss": best,
        "seed": seed,
        "parameters": sum(p.numel() for p in net.parameters()),
        "trainable": sum(p.numel() for p in net.parameters() if p.requires_grad),
        "seconds": time.monotonic() - start,
        "source": source,
        "temperature": temperature,
    }
    model.save(name, best_epoch=best_epoch, best_loss=best, seed=seed)
    restored = NeuralPopulation.load(name)
    x0 = y[:128].numpy()
    for how in ("soft", "nearest", "balanced"):
        m = model.encode(x0, how)
        np.testing.assert_array_equal(m, restored.encode(x0, how))
        np.testing.assert_array_equal(
            model.generate(m, 8, 1), restored.generate(m, 8, 1)
        )
    meta["sha256"] = hashlib.sha256(name.read_bytes()).hexdigest()
    save_json(name.with_suffix(".json"), meta)


def train(panels, seeds, device):
    torch.set_num_threads(2)
    if device.startswith("cuda"):
        assert torch.cuda.is_bf16_supported()
        print(torch.cuda.get_device_name(), torch.__version__)
    for panel in panels:
        dest = OUT / panel
        dest.mkdir(exist_ok=True, parents=True)
        report = audit(panel)
        x, _, genes, train_hash = read(panel, "train")
        y, _, genes2, val_hash = read(panel, "val")
        np.testing.assert_array_equal(genes, genes2)
        report["train"]["sha256"] = train_hash
        report["val"]["sha256"] = val_hash
        if (dest / "audit.json").exists():
            assert report == json.loads((dest / "audit.json").read_text())
        save_json(dest / "audit.json", report)
        source = {
            "revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "train": train_hash,
            "val": val_hash,
            "pytorch": str(torch.__version__),
            "device": device,
        }
        inputs = torch.from_numpy(x)
        valid = torch.from_numpy(y)
        for seed in seeds:
            for width, frozen in jobs():
                name = file_for(panel, width, frozen, seed)
                if name.with_suffix(".json").exists():
                    record = json.loads(name.with_suffix(".json").read_text())
                    if (
                        record["source"] != source
                        or hashlib.sha256(name.read_bytes()).hexdigest()
                        != record["sha256"]
                    ):
                        raise RuntimeError(f"Inconsistent saved run {name}")
                    continue
                print(panel, name.stem, len(inputs), len(valid), flush=True)
                train_once(
                    inputs, valid, genes, seed, width, frozen, name, device, source
                )
                gc.collect()
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
        del x, y, inputs, valid


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--panel", choices=list(C["datasets"]))
    p.add_argument("--seeds", nargs="+", type=int, choices=C["seeds"], default=[17])
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    train([args.panel] if args.panel else list(C["datasets"]), args.seeds, args.device)
