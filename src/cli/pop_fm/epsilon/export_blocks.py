"""Create a standalone paired-gene model from a completed experiment."""

import argparse
from pathlib import Path

import torch

from src.nn.pop_fm.epsilon.restore_blocks import PopFMBlocks


def export(model, destination):
    model.save(destination)
    other = PopFMBlocks.load(destination)
    if (
        model.genes != other.genes
        or model.code_bytes != other.code_bytes
        or model._id != other._id
    ):
        raise ValueError("Exported metadata changed")

    def arrays(obj):
        net = obj._net
        return (
            net.v,
            net.loc,
            net.scale,
            net.tree.axis,
            net.tree.centers,
            net.tree.threshold,
        )

    for original, loaded in zip(arrays(model), arrays(other), strict=True):
        if not torch.equal(original.cpu(), loaded):
            raise ValueError("Exported weights changed")
    print(
        f"{destination}  genes={len(other.genes)}  capacity={other.capacity}  code_bytes={other.code_bytes}"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--line", help="Cell line in the fixed archived split")
    src.add_argument(
        "--condition", type=Path, help="Complete-condition experiment directory"
    )
    p.add_argument("--root", type=Path, default=Path("outputs"))
    p.add_argument("--dictionary", choices=["exp_052", "exp_058"], default="exp_058")
    p.add_argument("--dest", type=Path, required=True)
    args = p.parse_args()
    if args.line:
        model = PopFMBlocks.from_outputs(
            args.root, args.line, dictionary=args.dictionary
        )
    else:
        model = PopFMBlocks.from_condition(args.condition)
    export(model, args.dest)


if __name__ == "__main__":
    main()
