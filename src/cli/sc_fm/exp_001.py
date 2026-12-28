"""Read the population mean from R and compare with decoding the identical endpoint."""

from pathlib import Path

import numpy as np
import torch

from src.cli.sc_fm.runner import dispatch, job_dir, test_data, test_means
from src.data.scp_fm.epsilon_cellflow import target_ids, test_query
from src.evaluation.sc_fm.means import score_population, summarize
from src.nn.pop_fm.epsilon import PopFMBlocks
from src.nn.sc_fm.epsilon_flow import EpsilonVelocity, as_code, predict_endpoint
from src.nn.scp_fm.epsilon_inference import control_state
from src.review.epsilon.shared import hash_array, read, save, sha, tag
from src.utils.config import load_config
from src.utils.scp_archive import relocated


def mean_projection(state, scale):
    """R[0, 1:] is mean((x - location) @ U / scale). Return unscaled coordinates."""
    if state.ndim != 2 or state.shape[0] != len(scale) + 1 or state.shape[1] < len(scale) + 1:
        raise ValueError("Wrong moment matrix width")
    if state[0, 0] != 1 or not torch.all(scale > 0):
        raise ValueError("Invalid intercept or scaling")
    return state[0, 1 : 1 + len(scale)].double() * scale


def project_mean(mu, location, axes):
    return (np.asarray(mu, dtype="f8") - location) @ axes


def original(cfg, project, split, seed):
    src = cfg["source"]
    path = project / src["root"]
    spec = read(path / "config.json")
    if relocated(spec) != load_config(src["config"]) or any(
        cfg[key] != spec[key] for key in ("sc_fm", "seeds", "cellflow")
    ):
        raise ValueError("Original split or model specification changed")
    dest = job_dir(path, split, seed)
    fit = read(dest / "trained.json")
    gen = read(dest / "generated.json")
    if (
        fit["run_id"] != tag([spec, split, seed])
        or fit["seed"] != seed
        or fit["split"] != split
        or gen["trained"] != tag(fit)
        or set(fit["sha"]) != {"epsilon.npz", "velocity.pt"}
    ):
        raise ValueError("Incorrect source run")
    files = {**fit["sha"], "predictions.npy": gen["sha256"]}
    if any(sha(dest / key) != value for key, value in files.items()):
        raise ValueError("Source checkpoint or saved prediction changed")
    return dest, fit, gen


@torch.no_grad()
def replay(cfg, project, split, seed, dest, device):
    root, fit, gen = original(cfg, project, split, seed)
    query, genes, symbols = test_query(cfg, project, split)
    codec = PopFMBlocks.load(root / "epsilon.npz", device=device)
    state = torch.load(root / "velocity.pt", map_location=device, weights_only=True)
    if not (
        state["codec_sha256"] == fit["sha"]["epsilon.npz"]
        and state["run_id"] == fit["run_id"]
        and state["step"] == fit["best_step"]
        and codec.genes == genes
        and query.targets == tuple(gen["conditions"])
        and gen["control_sha"] == hash_array(query.controls)
        and len(query.controls) == codec.capacity == gen["inputs"] == gen["cells"]
    ):
        raise ValueError("Mismatch with archived genes, controls, targets or weights")
    net = EpsilonVelocity(codec.capacity, len(genes), cfg["sc_fm"]).to(device)
    net.load_state_dict(state["velocity"], strict=True)
    net.eval()
    base = codec._net
    source = control_state(codec, query)
    loc = base.loc.cpu().numpy().astype("f8")
    axes = base.v.cpu().numpy().astype("f8")
    scale = base.scale
    direct = project_mean(query.controls.mean(0, dtype="f8"), loc, axes)
    recovered = mean_projection(source, scale).cpu().numpy()
    # The encoder projects float32 cells before taking a float64 mean.
    np.testing.assert_allclose(recovered, direct, atol=1e-5, rtol=1e-5)
    labels = target_ids(query.targets, symbols, device)
    reference = np.load(root / "predictions.npy", mmap_mode="r")
    if reference.shape != (len(query.targets), codec.capacity, (len(genes) + 1) // 2):
        raise ValueError("Archived predictions have the wrong shape")
    prior_means = []
    before = []
    after_means = []
    changes = []
    centers = base.tree.centers

    def decode_mean(ids):
        return (
            centers[ids].reshape(codec.capacity, -1)[:, : len(genes)].mean(0, dtype=torch.float64)
        )

    for j in range(len(query.targets)):
        pred = predict_endpoint(
            net, source, state["anchor"], state["scale"], state["features"], labels[j : j + 1]
        )[0]
        before.append(mean_projection(pred, scale))
        code = as_code(codec, pred, codec.capacity)
        ids = base.support_leaves(base.recover(code.moments), codec.capacity)
        old = torch.as_tensor(reference[j].astype(np.int64), device=device)
        changes.append((ids != old).sum())
        after_means.append(decode_mean(ids))
        prior_means.append(decode_mean(old))
    before = torch.stack(before).cpu().numpy()
    decoded = project_mean(torch.stack(after_means).cpu().numpy(), loc, axes)
    archived = project_mean(torch.stack(prior_means).cpu().numpy(), loc, axes)
    changes = torch.stack(changes).cpu().numpy()
    if not all(np.isfinite(v).all() for v in (before, decoded, archived)):
        raise FloatingPointError("Non-finite projected endpoint")
    np.savez_compressed(
        dest / "means.npz",
        names=np.asarray(query.targets),
        before=before,
        after=decoded,
        archived=archived,
        control=direct,
    )
    details = dict(
        source=fit["run_id"],
        original_hash=gen["sha256"],
        models=fit["sha"],
        heldout=gen["control_sha"],
        control_max_abs=float(np.max(np.abs(recovered - direct))),
        conditions=len(before),
        different_codes=int(changes.sum()),
        codes=int(reference.size),
        changed_conditions=int((changes > 0).sum()),
        mean_max_abs=float(np.abs(decoded - archived).max()),
    )
    save(dest / "replay.json", details)
    return ["means.npz", "replay.json"], details


def report(cfg, project, out):
    records, expected = [], {}
    for split in cfg["cellflow"]["splits"]:
        data, names, _, _ = test_data(cfg, project, split)
        truth = test_means(data, names)
        expected.update({(split, k): data.groups[k] for k in names})
        for seed in cfg["seeds"]:
            dest = job_dir(out, split, seed)
            src = job_dir(project / Path(cfg["source"]["root"]), split, seed) / "epsilon.npz"
            if sha(src) != read(dest / "replay.json")["models"]["epsilon.npz"]:
                raise ValueError("Fitted axes changed")
            with np.load(src) as model:
                y = project_mean(truth, model["location"].astype("f8"), model["loadings"].astype("f8"))
            with np.load(dest / "means.npz") as x:
                if x["names"].tolist() != names:
                    raise ValueError("Condition order changed")
                control = x["control"]
                estimates = {k: x[k] for k in ("before", "after", "archived")}
                estimates["control"] = np.broadcast_to(control, y.shape)
                records.extend(
                    score_population(split, seed, names, data.groups, control, y, estimates)
                )
    summarize(
        records,
        expected,
        cfg["seeds"],
        ("before", "after", "control", "archived"),
        (),
        out / "summary",
    )


if __name__ == "__main__":
    dispatch("exp_001", replay, report)
