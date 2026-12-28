"""Fit, encode, transport or decode one compact population from local arrays."""

import argparse
import json
from pathlib import Path

import numpy as np

from src.nn.scp_fm import population_model as api


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    a = p.add_subparsers(dest="command", required=True)
    for key in ("fit", "encode", "transport", "decode", "predict"):
        q = a.add_parser(key)
        q.add_argument("--input", type=Path, required=True)
        q.add_argument("--model", type=Path, required=True)
        if key != "fit":
            q.add_argument("--output", type=Path, required=True)
        if key == "fit":
            q.add_argument("--workers", type=int, default=1)
            q.add_argument("--budget", type=int, default=api.DEFAULT)
            q.add_argument("--seed", type=int, default=13700)
            q.add_argument("--draws", type=int, default=8)
            q.add_argument(
                "--controls", type=int, default=384, help="Number of control resamples"
            )
        if key in ("predict", "transport"):
            q.add_argument("--target", required=True)
        if key in ("predict", "decode"):
            q.add_argument("--seed", type=int, default=17)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    task = args.command
    dest = args.model if task == "fit" else args.output
    if dest.exists():
        raise FileExistsError(dest)
    with np.load(args.input, allow_pickle=False) as f:
        if task == "fit":
            m = api.fit(
                f["control"],
                f["perturbed"],
                f["targets"],
                f["sizes"],
                f["genes"],
                budget=args.budget,
                seed=args.seed,
                workers=args.workers,
                draws=args.draws,
                ncontrol=args.controls,
            )
            print(json.dumps(api.save_bundle(m, args.model)))
            return
        m, model_id = api.load_bundle(args.model)
        if task in ("encode", "predict"):
            counts = f["counts"]
            if counts.ndim != 2 or len(counts) != 128:
                raise ValueError("Flow operations require 128 cells")
            z = api.encode(m, counts, f["genes"])
        else:
            if f["model_id"].item() != model_id:
                raise ValueError("Population and fitted model do not match")
            z = api.checked(m, f["z"])
        if task in ("transport", "predict"):
            z = api.transport(m, z, args.target)
        if task in ("decode", "predict"):
            result = dict(counts=api.decode(m, z, args.seed), genes=m.genes)
        else:
            result = dict(z=z, model_id=model_id)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as stream:
        np.savez(stream, **result)


if __name__ == "__main__":
    main()
