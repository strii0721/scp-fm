"""Stream decoded cells back through their recorded seeds; never change a score."""

import csv
import os

import numpy as np

from src.cli.preprocess import digest, exclusive
from src.cli.score_populations import (
    arm_name,
    cell_digest,
    check_record,
    folder_for,
    generate,
)
from src.data.registered import read
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.io import atomic_json_save


def describe(block, ceiling):
    """Report extreme values on the original transformed scale, without clipping."""
    high = block.max(axis=1) > ceiling
    totals = block.sum(axis=1, dtype=np.float64)
    return {
        "cells": len(block),
        "max_value": float(block.max()),
        "cells_above": int(high.sum()),
        "expression_sum": float(totals.sum()),
        "sum_in_cells_above": float(totals[high].sum()),
    }


def reference(pop, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with exclusive(path.with_suffix(".lock")):
        if not path.exists():
            maxima = {}
            for k, v in pop.test.items():
                maxima[k] = float(pop.x[v].max())
            atomic_json_save(
                {
                    "plan": pop.identity,
                    "maxima": maxima,
                    "maximum": max(maxima.values()),
                },
                path,
            )
        record = read(path)
        if record["plan"] != pop.identity or set(record["maxima"]) != set(pop.test):
            raise ValueError("Wrong verification reference")
        return record["maximum"]


def verify(pop, model, record, args, root, device):
    """Check the entire replay against SHA-256 of each originally scored matrix."""
    arm = arm_name(args)
    folder = folder_for(root, pop.split, arm, args.seed)
    expected = {"plan": pop.identity, "arm": arm, "model": record}
    saved = read(folder / "done.json")
    saved.pop("revision")
    if saved != expected:
        raise ValueError("Mismatched checkpoint or trial")
    dest = root / "verification" / f"split_{pop.split}"
    limit = reference(pop, dest / "test_reference.json")
    run = dest / arm / f"seed_{args.seed}"
    with exclusive(run / ".verify.lock"):
        verified = 0
        matched = 0
        tmp = run / "cells.tmp"
        target = run / "cells.csv"
        with tmp.open("w", newline="") as f:
            writer = None
            for r in range(pop.cfg["evaluation"]["rounds"]):
                folder_r = folder / f"round_{r:02d}"
                check_record(folder_r, digest([expected, r]))
                manifest = read(folder_r / "cells.json")
                if set(manifest) != set(pop.test):
                    raise ValueError("Incomplete cell manifest")
                count = 0
                for key, x in generate(
                    pop, model, args.seed, r, args.full_input, device
                ):
                    if [len(x), cell_digest(x)] != manifest[key]:
                        raise ValueError(f"Replay mismatch in {folder_r}: {key}")
                    row = {"round": r, "condition": key, **describe(x, limit)}
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    verified += len(x)
                    matched += 1
                    count += 1
                if count != len(manifest):
                    raise ValueError("Incomplete replay")
                print("verified", pop.split, arm, args.seed, r, count, flush=True)
        os.replace(tmp, target)
        atomic_json_save(
            {
                **expected,
                "test_max": limit,
                "verified_groups": matched,
                "verified_cells": verified,
                "sha256": checksum(target),
            },
            run / "verified.json",
        )
