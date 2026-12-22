"""Check a new pseudobulk fit against the original matched Pop-FM probes."""

import json

import torch

from src.cli.train_probe import initial_digest, make_probe


def initial_hashes(cfg, seed):
    """Replay the original CPU initialization, including the output bias."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        pop = make_probe(cfg)
        torch.random.default_generator.manual_seed(seed)
        pb = make_probe(cfg, pseudobulk=True)
    output = initial_digest(pop[3])
    if initial_digest(pb[3]) != output:
        raise ValueError("Different output initializations")
    return {
        "reference_initial_sha256": initial_digest(pop),
        "output_initial_sha256": output,
        "initial_sha256": initial_digest(pb),
    }


def verify_control(pop_dir, population, pb_dir, control, expected):
    """A different stopping epoch is allowed. All draws until then must match."""
    pb_fit = control["fits"]["pseudobulk"]
    if any(pb_fit[k] != value for k, value in expected.items()):
        raise ValueError(f"Wrong control initialization at {pb_dir}")
    for key in ("validation.npy", "test.npz"):
        if population["files"][key] != control["files"][key]:
            raise ValueError(f"Unpaired {key} at {pb_dir}")
    draws = {}
    for source, fit in population["fits"].items():
        if fit["initial_sha256"] != expected["reference_initial_sha256"]:
            raise ValueError(f"Unexpected Pop-FM initialization at {pop_dir}")
        history = json.loads((pop_dir / source / "history.json").read_text())
        draws.update({h["epoch"]: h["draw_sha256"] for h in history})
    history = json.loads((pb_dir / "pseudobulk/history.json").read_text())
    for record in history:
        epoch = record["epoch"]
        if epoch in draws and draws[epoch] != record["draw_sha256"]:
            raise ValueError(f"Unpaired training data at {pb_dir}, epoch {epoch}")
