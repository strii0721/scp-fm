"""Read-only use of EXP_082 reference distances and the original full encoder."""

import os
import shutil
from pathlib import Path

import numpy as np

from src.review.epsilon.shared import read, save, sha, tag
from src.utils.config import load_config

from . import distances, reference
from .distances import identity

ARCHIVED_METHOD = "gaussian_082"


def checked_source(cfg, root):
    """Allow changes only to the run name, model roster and source identity."""
    spec = cfg["study"]["comparison"]
    old = root.parent / spec["experiment"]
    if (
        old.name != "exp_082"
        or root.name != "exp_083"
        or old.resolve() == root.resolve()
    ):
        raise ValueError("Expected distinct EXP_082 and EXP_083 trees")
    for rel, key in [
        ("reference/done.json", "reference_sha256"),
        ("summary/results.json", "results_sha256"),
        ("summary/full_scores.npz", "scores_sha256"),
        ("config.yaml", "config_sha256"),
    ]:
        if sha(old / rel) != spec[key]:
            raise ValueError(f"EXP_082 source changed: {rel}")
    source = load_config(old / "config.yaml")
    expected = {**cfg, "runtime": {**cfg["runtime"], "exp_name": old.name}}
    expected["study"] = {k: v for k, v in cfg["study"].items() if k != "comparison"}
    expected["study"]["models"] = [m for m in cfg["study"]["models"] if m != "gaussian"]
    if source != expected:
        raise ValueError(
            "EXP_082 and EXP_083 must use identical data and training settings"
        )
    ref = read(old / "reference/done.json")
    report = read(old / "summary/results.json")
    if (
        ref["signature"] != report["signature"]
        or ref["reference_id"] != report["reference_id"]
    ):
        raise ValueError("EXP_082 results and reference disagree")
    if ref["reference_id"] != reference_id(ref["signature"]):
        raise ValueError("Reference implementation changed")
    return old, ref, report


def reference_id(signature):
    return tag([signature, sha(reference.__file__), sha(distances.__file__)])


def import_reference(cfg, root, signature, revision, lines):
    """Verify the actual test and validation draws against the old W2 arrays."""
    old, ref, _ = checked_source(cfg, root)
    dest = root / "reference"
    dest.mkdir(exist_ok=True)
    names = [line.name + ".npz" for line in lines]
    if set(names) != set(ref["files"]):
        raise ValueError("Unexpected reference panel")
    for i, line in enumerate(lines):
        name = names[i]
        path = old / "reference" / name
        expected = ref["files"][name]
        if sha(path) != expected:
            raise ValueError(f"Modified W2 reference: {name}")
        labels, ids, masks, val_labels, val_ids, _ = reference.plans(line, i, cfg)
        with np.load(path, allow_pickle=False) as raw:
            if (
                raw["draws"].item() != identity(labels, ids, masks, val_labels, val_ids)
                or not np.array_equal(raw["names"], labels)
                or not np.array_equal(raw["valid_names"], val_labels)
            ):
                raise ValueError(f"Different draws for {name}")
        target = dest / name
        if target.exists():
            if sha(target) != expected:
                raise ValueError(f"Different local reference: {name}")
            continue
        tmp = target.with_suffix(".tmp")
        shutil.copyfile(path, tmp)
        if sha(tmp) != expected:
            raise OSError(f"Reference copy failed: {name}")
        os.replace(tmp, target)
    previous = dest / "done.json"
    if previous.is_file() and read(previous)["signature"] != signature:
        raise ValueError("Existing reference belongs to another study")
    save(
        previous,
        {
            **ref,
            "signature": signature,
            "revision": revision,
            "reference_id": reference_id(signature),
            "source": {
                "experiment": old.name,
                "reference_id": ref["reference_id"],
                "revision": ref["revision"],
            },
        },
    )
    print("Verified EXP_082 W2, labels, gene masks and cell samples", names, flush=True)


def verify_previous_scores(old: Path, reference_results, local: Path, summary):
    """Match all seed × round × condition entries, not just rounded means."""
    with (
        np.load(old / "summary/full_scores.npz", allow_pickle=False) as a,
        np.load(local / (ARCHIVED_METHOD + "_scores.npz"), allow_pickle=False) as b,
    ):
        for key in ("lines", "targets", "metrics", "scores"):
            np.testing.assert_array_equal(a[key], b[key])
    for key, value in reference_results["results"]["full"].items():
        np.testing.assert_allclose(
            summary[ARCHIVED_METHOD][key], value, rtol=1e-12, atol=1e-14
        )
