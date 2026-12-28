"""Quantify how rounding the cross moment changes the reconstructed support."""

import numpy as np

from src.cli.pop_fm.epsilon.aligned_reconstruction import mean_contrast


def summarize(table, draws):
    contrast = mean_contrast(table, "d64", "d32", draws)
    rows = []
    for b in ("32", "64"):
        wrong = sum(r["wrong_" + b] for r in table)
        total = sum(r["entries_" + b] for r in table)
        storage = {r["bytes_" + b] for r in table}
        if len(storage) != 1 or total <= 0:
            raise ValueError("Wrong representation size")
        rows.append(
            dict(
                bits=int(b),
                wrong=wrong,
                entries=total,
                err=wrong / total,
                absent=sum(r["absent_" + b] for r in table),
                overlap=np.mean([r["d" + b] for r in table]),
                bytes=storage.pop(),
                **(contrast if b == "64" else {"delta": None, "lo": None, "hi": None}),
            )
        )
    return rows
