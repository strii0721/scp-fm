"""SC-FM in mean-expression coordinates, with matched descriptor baselines."""

import numpy as np
import torch

from src.cli.sc_fm.mean_training import train_mean
from src.cli.sc_fm.runner import dispatch, job_dir, test_data, test_means
from src.data.scp_fm.epsilon_cellflow import test_query, train_validation
from src.evaluation.sc_fm.means import score_population, summarize
from src.nn.sc_fm.mean_baselines import fit_baselines, predict_baselines
from src.nn.sc_fm.mean_flow import predict
from src.nn.sc_fm.target_flow import TargetVelocity
from src.review.epsilon.shared import hash_array, read, save

MODELS = ("secant", "heun")
FIXED = ("ridge", "ols", "average", "control")


def run(cfg, project, split, seed, dest, device):
    train, valid, truth = train_validation(cfg, project, split)
    stats = train_mean(cfg, train, valid, truth, seed, dest, device)
    best = read(dest / "coverage_best.json")
    if (
        best["cells"] != best["available"]
        or min(best["conditions"].values()) < 1
        or best["controls"] != np.count_nonzero(train.labels == "control")
    ):
        raise ValueError("Training stopped before all cells and conditions were seen")
    state = torch.load(dest / "velocity.pt", map_location=device, weights_only=True)
    if (
        state["genes"] != train.genes
        or state["seed"] != seed
        or state["step"] != stats["best_step"]
    ):
        raise ValueError("Wrong selected model")
    net = TargetVelocity(1, len(train.genes), cfg["sc_fm"]).to(device)
    net.load_state_dict(state["velocity"], strict=True)
    net.eval()
    refit = predict(net, valid, train.symbols, state)
    features = state["features"].cpu().numpy()
    files = [
        "velocity.pt",
        "history.json",
        "validation.json",
        "coverage.json",
        "coverage_best.json",
        "predicted.npz",
        "validation_means.npz",
    ]
    if seed == cfg["seeds"][0]:
        # Select penalties before obtaining any test targets. The design contains
        # no test expression, no test-fitted axes and no learned gene ID lookup.
        fits, selection = fit_baselines(train, valid, truth, features)
        np.savez_compressed(dest / "regression.npz", **fits, features=features)
        save(dest / "linear_validation.json", selection)
        files += ["regression.npz", "linear_validation.json"]
    np.savez_compressed(
        dest / "validation_means.npz", names=valid.targets, actual=truth, estimate=refit
    )
    query, genes, symbols = test_query(cfg, project, split)
    if genes != train.genes or not np.array_equal(valid.controls, query.controls):
        raise ValueError("Input mismatch")
    output = dict(
        secant=predict(net, query, symbols, state),
        heun=predict(net, query, symbols, state, steps=2 ** cfg["sc_fm"]["max_dyadic_m"]),
    )
    if seed == cfg["seeds"][0]:
        output.update(predict_baselines(fits, query, symbols, features))
    np.savez_compressed(dest / "predicted.npz", names=query.targets, **output)
    stats.update(
        input_count=len(query.controls),
        test_count=len(query.targets),
        heldout=hash_array(query.controls),
        training_cells=best["cells"],
        training_conditions=len(best["conditions"]),
    )
    return files, stats


def report(cfg, project, out):
    expected, records = {}, []
    for split in cfg["cellflow"]["splits"]:
        data, names, _, _ = test_data(cfg, project, split)
        expected.update({(split, k): data.groups[k] for k in names})
        truth = test_means(data, names)
        controls = data.x[data.heldout_controls]
        baseline = controls.mean(0, dtype="f8")
        for seed in cfg["seeds"]:
            dest = job_dir(out, split, seed)
            info = read(dest / "done.json")["details"]
            if info["heldout"] != hash_array(controls):
                raise ValueError("Not all held-out controls were used")
            with np.load(dest / "predicted.npz") as p:
                if p["names"].tolist() != names:
                    raise ValueError("Wrong prediction order")
                for key, methods in [(seed, MODELS), (0, FIXED)]:
                    if not key and seed != cfg["seeds"][0]:
                        continue
                    predictions = {method: p[method] for method in methods}
                    records.extend(
                        score_population(
                            split,
                            key,
                            names,
                            data.groups,
                            baseline,
                            truth,
                            predictions,
                            axes=data.pca,
                        )
                    )
    summarize(records, expected, cfg["seeds"], MODELS, FIXED, out / "summary")


if __name__ == "__main__":
    dispatch("exp_002", run, report)
