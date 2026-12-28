"""Measure distances from frozen encoders; score all tasks with identical weights."""

import socket

import numpy as np
import torch

from src.data.pop_fm.encoder_simulation import coefficients, simulate
from src.nn.pop_fm.alpha.encoder_study import build_encoder, encode
from src.review.epsilon.shared import read, save, sha, tag

from .distances import identity, save_arrays
from .reference import plans


def pairwise(a, b):
    # Avoid subtracting squared norms of nearly coincident embeddings.
    return (
        torch.cdist(a.double(), b.double(), compute_mode="donot_use_mm_for_euclid_dist")
        .cpu()
        .numpy()
    )


def simulated_distances(model, x, ids, masks, spec, device, batch):
    coefs = coefficients(spec, device, torch.float64)
    records = []
    for start in range(0, len(ids), batch):
        sl = slice(start, start + batch)
        raw = torch.as_tensor(x[ids[sl]], device=device, dtype=torch.float64)
        mask = torch.as_tensor(masks[sl], device=device)
        populations = simulate(raw, mask, coefs)
        codes = encode(model, populations.float())
        records.append(pairwise(codes[:, :, 0], codes[:, :, 1]))
        del codes, populations
    return np.concatenate(records)


def measured_distances(model, x, ids, device, batch):
    rounds, conditions, pools, cells = ids.shape
    groups = ids.reshape(-1, cells)
    chunks = []
    for start in range(0, len(groups), batch):
        raw = torch.as_tensor(x[groups[start : start + batch]], device=device)
        chunks.append(model(raw).flatten(1))
    codes = torch.cat(chunks).reshape(rounds, conditions, pools, -1)
    return pairwise(codes[:, :, 0], codes[:, :, -1])


def score_line(cfg, line, li, model, device):
    names, ids, masks, valid_names, vid, sim_ids = plans(line, li, cfg)
    batch = cfg["runtime"]["score_batch"]
    draws = identity(names, ids, masks, valid_names, vid)
    arrays = {}
    for key in ("retrieval", "ordering"):
        d = simulated_distances(
            model, line.x, sim_ids, masks, cfg["study"][key], device, batch
        )
        arrays[key] = d.reshape(*ids.shape[:2], *d.shape[1:])
    many = batch * 3 * 2 * len(cfg["study"]["retrieval"]["levels"])
    arrays["real"] = measured_distances(model, line.x, ids, device, many)
    arrays["validation"] = measured_distances(model, line.x, vid, device, many)
    if not all(np.isfinite(d).all() for d in arrays.values()):
        raise FloatingPointError("Invalid encoded distance")
    return dict(**arrays, draws=draws, names=names, valid_names=valid_names)


@torch.inference_mode()
def score(lines, cfg, method, seed, dest, signature, revision, device):
    stamp = read(dest / "trained.json")
    checkpoint = dest / "best.pt"
    if (
        stamp["run_id"] != tag([signature, method, seed])
        or sha(checkpoint) != stamp["sha256"]
    ):
        raise ValueError("Missing or modified checkpoint")
    score_id = tag([stamp["run_id"], stamp["sha256"], sha(__file__)])
    directory = dest / "distances"
    if (directory / "done.json").exists():
        previous = read(directory / "done.json")
        if previous["score_id"] != score_id or any(
            sha(directory / n) != v for n, v in previous["files"].items()
        ):
            raise ValueError("Stored distances do not match this encoder")
        print("Already scored", method, seed)
        return
    model = build_encoder(cfg, method, seed)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["epoch"] != stamp["best_epoch"] or state["run_id"] != stamp["run_id"]:
        raise ValueError("Wrong selected epoch")
    model.load_state_dict(state["model"])
    model.eval().requires_grad_(False).to(device)
    files = {}
    for li, line in enumerate(lines):
        arrays = score_line(cfg, line, li, model, device)
        name = line.name + ".npz"
        save_arrays(directory / name, **arrays)
        files[name] = sha(directory / name)
        print(
            f"Evaluated {method}:{seed} {line.name} epoch={stamp['best_epoch']}",
            flush=True,
        )
    save(
        directory / "done.json",
        {
            "score_id": score_id,
            "run_id": stamp["run_id"],
            "files": files,
            "host": socket.gethostname(),
            "revision": revision,
        },
    )
