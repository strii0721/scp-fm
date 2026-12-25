"""Measure differences introduced between two subsets of held-out controls."""

import numpy as np
import torch

from src.evaluation.pop_diagnosis import (
    Sample,
    de,
    decode,
    destination,
    encode,
    read_rows,
    rng,
    save_rows,
)
from src.utils.io import atomic_json_save


def control_rows(cfg, data, round_id):
    a, b = data.c1, data.c2
    if round_id:
        # Stratification is fixed by the cell line. Never use a training cell.
        idx = rng(cfg, 2, round_id).permutation(np.r_[a, b])
        a, b = idx[: len(a)], idx[len(a) :]
    resample = rng(cfg, 3, round_id).choice(a, len(a), replace=True)
    return a, b, resample


@torch.inference_mode()
def evaluate(cfg, data, model, seed, device, out):
    rows = []
    arrays = {key: [] for key in ("q", "lfc", "u", "errors")}
    plan = []
    for r in range(cfg["evaluation"]["rounds"]):
        a, b, resample = control_rows(cfg, data, r)
        plan.append([a, b, resample])
        x = data.x[a]
        ref = Sample.from_cells(data.x[b], device)
        generated = decode(
            model, encode(model, x, device), cfg, seed, r, len(data.test) + 1, len(a)
        )
        real = Sample.from_cells(x, device)
        groups = {
            "model": Sample.from_cells(generated, device),
            "bootstrap": Sample.from_cells(data.x[resample], device),
            "measured": real,
        }
        for name, group in groups.items():
            d = de(group, ref, cfg["evaluation"]["fdr"])
            err = group.stats - real.stats
            mu, v, z = np.abs(err).mean(axis=1, dtype=np.float64)
            rows.append(
                {
                    "source": name,
                    "round": r,
                    "n": len(a),
                    "ref": len(b),
                    "K": d.count,
                    "E_mu": mu,
                    "E_v": v,
                    "E_0": z,
                }
            )
            for key, value in zip(arrays, (d.q, d.log_fc, d.u, err), strict=True):
                arrays[key].append(value)
        print(r, rows[-3], flush=True)
    save_rows(out / "rounds.csv", rows)
    np.savez_compressed(
        out / "genes.npz",
        **arrays,
        genes=data.genes,
        source=[row["source"] for row in rows],
        c1=[a for a, _, _ in plan],
        c2=[b for _, b, _ in plan],
        resample=[s for _, _, s in plan],
    )


def summarize(cfg, root, arms):
    metrics = ("K", "E_mu", "E_v", "E_0")
    grouped = {}
    common = {}
    seeds = []
    for loss, seed in arms:
        path = destination(root, loss, seed)
        rows = read_rows(path / "rounds.csv")
        with np.load(path / "genes.npz") as z:
            genes = z["genes"]
            for key in ("genes", "c1", "c2", "resample"):
                np.testing.assert_array_equal(common.setdefault(key, z[key]), z[key])
            q, fc, source = z["q"], z["lfc"], z["source"]
            assert len(rows) == len(source) == 3 * cfg["evaluation"]["rounds"]
            for tag in ("model", "bootstrap", "measured"):
                mask = source == tag
                values = np.array(
                    [
                        [float(row[k]) for k in metrics]
                        for row in rows
                        if row["source"] == tag
                    ]
                )
                effect = fc[mask]
                hits = q[mask] < cfg["evaluation"]["fdr"]
                np.testing.assert_array_equal(values[:, 0], hits.sum(1))
                direction = np.sign(effect) * hits
                key = loss if tag == "model" else tag
                if tag != "model" and key in grouped:
                    expected, signs = grouped[key][0]
                    np.testing.assert_array_equal(values, expected)
                    np.testing.assert_array_equal(direction, signs)
                    continue
                grouped.setdefault(key, []).append((values, direction))
                seeds.append(
                    {
                        "source": key,
                        "seed": seed if tag == "model" else "",
                        **dict(zip(metrics, values.mean(0), strict=True)),
                    }
                )
    table = []
    per_gene = []
    details = {}
    for name, items in grouped.items():
        scores = np.stack([x for x, _ in items])
        directions = np.concatenate([d for _, d in items])
        up = (directions > 0).mean(0)
        down = (directions < 0).mean(0)
        table.append(
            {"source": name, **dict(zip(metrics, scores.mean((0, 1)), strict=True))}
        )
        for g, a, b in zip(genes, up, down, strict=True):
            per_gene.append(
                {"source": name, "gene": g, "fraction_up": a, "fraction_down": b}
            )
        details[name] = {
            "rounds_x_seeds": len(directions),
            "always_up": int((up == 1).sum()),
            "always_down": int((down == 1).sum()),
            "unique_genes": int(((up + down) > 0).sum()),
            "excess_vs_resampling_by_seed": (
                scores[:, :, 0] - grouped["bootstrap"][0][0][:, 0]
            )
            .mean(1)
            .tolist(),
            "K_min": int(scores[:, :, 0].min()),
            "K_max": int(scores[:, :, 0].max()),
        }
    save_rows(root / "scores.csv", table)
    save_rows(root / "seeds.csv", seeds)
    save_rows(root / "frequencies.csv", per_gene)
    atomic_json_save(details, root / "diagnostics.json")
    print(table, details)
