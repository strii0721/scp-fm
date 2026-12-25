"""Post-hoc audit of saved EXP_031 rankings without rescoring or retraining.

Run from the EXP_031 branch with uv run --no-sync python -m scripts.audit_exp_031_ranks.
No ranking, threshold, or candidate set is changed.
"""

import argparse
from pathlib import Path

import numpy as np

from src.data.poppert_norman import load
from src.evaluation.pop_diagnosis import destination, read_rows, save_rows
from src.utils.config import load_config


def inspect_top(top, lfc, m, both_absent):
    if not (0 < m < len(top)):
        raise ValueError("Need a nonempty prefix and at least one additional rank")
    ids = top[:m]
    valid = ids >= 0
    picked = ids[valid]
    was_zero = both_absent[picked]
    vals = lfc[:m][valid]
    # Keep m as denominator, even when the candidate has <m significant genes.
    return {
        "used": len(picked),
        "both_zero": int(was_zero.sum()),
        "both_zero_fraction": float(was_zero.sum() / m),
        "infinite_fraction": float(np.isinf(vals).sum() / m),
        "positive_inf_fraction": float(np.isposinf(vals).sum() / m),
        "boundary_infinite_tie": int(top[m] >= 0 and np.isinf(lfc[m])),
    }


def run(cfg):
    data = load(cfg["study"])
    root = Path("outputs") / cfg["runtime"]["exp_name"]
    control_zero = ~data.x[data.c2].any(0)
    targets = sorted(data.test)
    truth = np.stack([data.x[data.test[k]].mean(0) for k in targets])
    absent = (truth == 0) & control_zero
    rows = []
    for loss in cfg["study"]["losses"]:
        for seed in cfg["seeds"]:
            path = destination(root, loss, seed)
            if not (path / "done.json").exists():
                raise ValueError(f"Unfinished {path}")
            results = read_rows(path / "results.csv")
            with np.load(path / "rankings.npz") as saved:
                np.testing.assert_array_equal(saved["targets"], targets)
                np.testing.assert_array_equal(saved["genes"], data.genes)
                top, fc, shift = saved["top200"], saved["log_fc"], saved["bias_x"]
                calls = np.unpackbits(
                    saved["significant"], axis=1, count=len(data.genes)
                )
            for row, rank, lfc, mask in zip(results, top, fc, calls, strict=True):
                arm = row["arm"]
                m = min(int(row["truth_K"]), 100)
                if not m:
                    continue
                j = targets.index(row["target"])
                r = int(row["round"])
                zeros = absent[j]
                audit = inspect_top(rank, lfc, m, zeros)
                ids = rank[rank >= 0]
                if arm == "A" and mask[zeros].any():
                    raise ValueError("Measured double zero marked as significant")
                if arm == "B":
                    generated_shift = shift[r * len(targets) + j]
                    if not (generated_shift[zeros & (mask > 0)] > 0).all():
                        raise ValueError("Expected positive reconstructed expression")
                    if not np.isposinf(lfc[: len(ids)][zeros[ids]]).all():
                        raise ValueError(
                            "Unexpected finite fold change vs an undetected control"
                        )
                rows.append(
                    {
                        "loss": loss,
                        "seed": seed,
                        "target": row["target"],
                        "round": r,
                        "arm": arm,
                        "m": m,
                        "eligible_genes": int(zeros.sum()),
                        "both_zero_sig": int(mask[zeros].sum()),
                        **audit,
                    }
                )
    save_rows(root / "rank_audit.csv", rows)
    out = []
    for loss in cfg["study"]["losses"]:
        for arm in ("B", "C", "D", "B512", "A"):
            group = [row for row in rows if row["arm"] == arm and row["loss"] == loss]
            if not group:
                raise ValueError("No valid comparison")
            values = {
                k: float(np.mean([r[k] for r in group]))
                for k in (
                    "eligible_genes",
                    "both_zero_sig",
                    "both_zero_fraction",
                    "infinite_fraction",
                    "positive_inf_fraction",
                    "boundary_infinite_tie",
                )
            }
            out.append({"loss": loss, "arm": arm, "cases": len(group), **values})
    save_rows(root / "rank_audit_summary.csv", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/experiments/exp_031.yaml")
    run(load_config(p.parse_args().config))
