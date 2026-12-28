"""Compute model-independent all-gene W2 distances once on CPUs, in float64."""

import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from scipy.spatial.distance import cdist

from src.data.pop_fm.encoder_inputs import load_lines, test_plan
from src.data.pop_fm.encoder_simulation import coefficients, simulate
from src.review.epsilon.shared import read, save, sha, tag

from .distances import audit_simulation, identity, save_arrays, wasserstein_matrix


def compute_round(line, inputs, cfg, round_id):
    names, ids, masks, _validation_names, valid, sim_ids = inputs
    trials = len(names)
    block = cfg["runtime"]["w2_block"]
    spec = cfg["study"]
    left, right = [np.asarray(line.x[ids[round_id, :, i]], dtype="f8") for i in (0, 1)]
    validation = np.asarray(line.x[valid[round_id, :, 0]], dtype="f8")
    result = {
        "real_w2": wasserstein_matrix(left, right, block),
        "valid_w2": wasserstein_matrix(validation, validation, block, symmetric=True),
        "bulk_real": cdist(left.mean(1), right.mean(1)),
        "bulk_valid": cdist(validation.mean(1), validation.mean(1)),
    }
    del validation, left, right
    sim_w2, stats, checks = [], [], []
    coefs = {
        k: coefficients(spec[k], "cpu", torch.float64)
        for k in ("retrieval", "ordering")
    }
    for j in range(trials):
        pos = round_id * trials + j
        mask = masks[pos]
        x = torch.from_numpy(line.x[sim_ids[pos]]).double().unsqueeze(0)
        for stage in ("retrieval", "ordering"):
            p = simulate(x, torch.from_numpy(mask[None, :]), coefs[stage])[0].numpy()
            dist, check = audit_simulation(p, mask, spec[stage]["levels"])
            checks.append(check)
            if stage == "retrieval":
                stats.append(dist)
            else:
                sim_w2.append(np.stack([wasserstein_matrix(a, b, block) for a, b in p]))
            del p
    result.update(
        sim_w2=np.stack(sim_w2), statistics=np.stack(stats), checks=np.stack(checks)
    )
    return result


def plans(line, li, cfg):
    names, ids = line.real("test", cfg)
    valid_names, vid = line.real("validation", cfg)
    labels, sim_ids, masks = test_plan(line, li, cfg)
    if labels != names or not np.array_equal(
        sim_ids.reshape(*ids.shape[:2], -1), ids[:, :, 0]
    ):
        raise ValueError("Simulation queries must use the agreed source cells")
    return names, ids, masks, valid_names, vid, sim_ids


def _worker(item):
    li, round_id = item
    cfg, lines, plans_by_line, root, ref_id = _context
    dest = root / "parts" / f"{li}_{round_id:02d}.npz"
    if dest.is_file():
        with np.load(dest) as saved:
            if str(saved["reference_id"]) != ref_id:
                raise ValueError("Incompatible partial score")
    else:
        begin = time.monotonic()
        result = compute_round(lines[li], plans_by_line[li], cfg, round_id)
        save_arrays(dest, reference_id=ref_id, **result)
        print(
            f"{lines[li].name} round={round_id + 1} seconds={time.monotonic() - begin:.1f}",
            flush=True,
        )
    return li, round_id


def reference(cfg, root, signature, revision, workers):
    global _context
    root = root / "reference"
    root.mkdir(exist_ok=True)
    ref_id = tag(
        [
            signature,
            sha(__file__),
            sha(__file__.replace("reference.py", "distances.py")),
        ]
    )
    if (root / "done.json").is_file():
        done = read(root / "done.json")
        if done["reference_id"] != ref_id or any(
            sha(root / n) != v for n, v in done["files"].items()
        ):
            raise ValueError("Incompatible existing W2 reference")
        print("Verified existing W2 reference")
        return
    torch.set_num_threads(1)
    lines = load_lines(cfg)
    data = [plans(line, li, cfg) for li, line in enumerate(lines)]
    _context = (cfg, lines, data, root, ref_id)
    rounds = cfg["study"]["rounds"]
    # Read-only maps and plans are shared by the CPU workers, never sent over the network.
    tasks = [(li, r) for r in range(rounds) for li in reversed(range(len(lines)))]
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("fork")
    ) as pool:
        list(pool.map(_worker, tasks))
    files = {}
    diagnostics = {}
    for li, line in enumerate(lines):
        names, ids, masks, valid_names, vid, _ = data[li]
        draws = identity(names, ids, masks, valid_names, vid)
        parts = []
        for r in range(rounds):
            with np.load(root / "parts" / f"{li}_{r:02d}.npz") as f:
                parts.append({k: f[k] for k in f.files if k != "reference_id"})
        arrays = {key: np.stack([block[key] for block in parts]) for key in parts[0]}
        if not all(np.isfinite(x).all() for x in arrays.values()):
            raise ValueError("Non-finite reference")
        save_arrays(
            root / (line.name + ".npz"),
            names=names,
            valid_names=valid_names,
            draws=draws,
            **arrays,
        )
        files[line.name + ".npz"] = sha(root / (line.name + ".npz"))
        check = arrays["checks"].reshape(-1, 6)
        diagnostics[line.name] = {
            "constraints_max_abs_mean_marginal_relative_cov": check[:, :3]
            .max(0)
            .tolist(),
            "min_changes_var_cov_fourth": check[:, 3:].min(0).tolist(),
            "simulation_sets": len(check),
        }
    save(
        root / "done.json",
        {
            "revision": revision,
            "signature": signature,
            "reference_id": ref_id,
            "files": files,
            "diagnostics": diagnostics,
        },
    )
    print("W2 completed", diagnostics, flush=True)
