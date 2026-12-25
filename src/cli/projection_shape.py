"""Separate scale and shape in centered sliced transport on validation only."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from src.cli.fit_interval import arrays
from src.cli.interval_population import dataset
from src.cli.pop_diagnosis import revision
from src.cli.preprocess import exclusive
from src.evaluation.interval_population import draw_pair, projection
from src.evaluation.pop_diagnosis import save_rows
from src.nn.adjusted_population import create
from src.utils.config import load_config, save_effective_config
from src.utils.io import atomic_json_save


def project(x, v):
    u = torch.as_tensor(x, device=v.device) @ v
    u = u.sort(0).values.double()
    return u - u.mean(0)


def gaussian(x):
    if len(x) < 2:
        raise ValueError("Insufficient cells")
    p = torch.linspace(0, 1, len(x) + 1, dtype=x.dtype, device=x.device)
    phi = torch.exp(-torch.special.ndtri(p).square() / 2) / math.sqrt(2 * math.pi)
    means = -phi.diff() * len(x)
    return means[:, None] / means.std(correction=0) * x.std(0, correction=0)


def decomposition(x, y):
    shift = y.std(0, correction=0) - x.std(0, correction=0)
    total = (x - y).square().mean(0)
    scale = shift.square()
    return (
        torch.stack([scale, (total - scale).clamp_min(0), total, shift])
        .mean(1)
        .cpu()
        .numpy()
    )


@torch.inference_mode()
def run(cfg):
    root = Path("outputs") / cfg["runtime"]["exp_name"]
    root.mkdir(parents=True, exist_ok=True)
    with exclusive(root / "job.lock"):
        if (root / "summary.json").exists():
            raise ValueError("Previous result exists")
        data = dataset(cfg, False)
        basis, mark = arrays(cfg, data)
        device = "cuda:0"
        v = projection(cfg, basis, device)
        models = {name: create(cfg, basis, name, None, device) for name in cfg["arms"]}
        rows = []
        assert len(data.valid) == cfg["study"]["targets"][1]
        for j, key in enumerate(sorted(data.valid)):
            x = data.x[data.valid[key]]
            target = project(x, v)
            normal = gaussian(target)
            code = models["adaptive"].encode(torch.as_tensor(x, device=device))
            for seed in cfg["seeds"]:
                for r in range(cfg["evaluation"]["rounds"]):
                    a, b = draw_pair(cfg, x, r, j, seed)
                    boot = project(a, v)
                    candidates = {
                        name: (target, project(m.decode(code, len(x), seed, r, j), v))
                        for name, m in models.items()
                    }
                    candidates.update(
                        normal=(target, normal),
                        resample=(target, boot),
                        pair=(project(b, v), boot),
                    )
                    for label, args in candidates.items():
                        sc, sh, t, ds = decomposition(*args)
                        rows.append(
                            {
                                "arm": label,
                                "target": key,
                                "n": len(x),
                                "seed": seed,
                                "round": r,
                                "scale": sc,
                                "shape": sh,
                                "total": t,
                                "signed": ds,
                            }
                        )
            print(j + 1, key, len(x), flush=True)
        summary = []
        for arm in candidates:
            items = [d for d in rows if d["arm"] == arm]
            scores = {
                m: float(np.mean([d[m] for d in items]))
                for m in ["scale", "shape", "total", "signed"]
            }
            np.testing.assert_allclose(
                scores["scale"] + scores["shape"], scores["total"], atol=1e-10
            )
            summary.append(dict(arm=arm, **scores, distance=math.sqrt(scores["total"])))
        save_rows(root / "conditions.csv", rows)
        save_rows(root / "scores.csv", summary)
        save_effective_config(cfg, root / "config.yaml")
        atomic_json_save(
            {
                "revision": revision(),
                "basis": mark["hash"],
                "validation": sorted(data.valid),
                "results": summary,
            },
            root / "summary.json",
        )
        print(summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--gpus")
    ap.add_argument("--stage", choices=["all"])
    run(load_config(ap.parse_args().config))
