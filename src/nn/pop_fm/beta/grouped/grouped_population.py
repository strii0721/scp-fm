"""Population groups defined by fixed training intervals on projected length."""

from pathlib import Path

import numpy as np
import torch

from src.evaluation.pop_fm.reconstruction.interval_population import (
    projection,
    sw_centered,
)
from src.evaluation.pop_fm.reconstruction.pop_diagnosis import rng
from src.nn.pop_fm.beta.grouped.adjusted_population import AdjustedPopulation
from src.nn.pop_fm.shared.interval_code import _dictionary
from src.preprocess.pop_fm.cache import code_id, digest, exclusive
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.utils.io import atomic_json_save
from src.utils.io import read_json as read
from src.utils.modules import load_component


def boundaries(values, k):
    if k == 1:
        return []
    x = np.sort(np.asarray(values, dtype=float))
    # A translation preserves gaps and all assignments while accommodating zero.
    result = _dictionary(x + 1, k, 1)
    if result is None:
        raise ValueError("Insufficient distinct training projections")
    c = result[0] - 1
    return ((c[:-1] + c[1:]) / 2).tolist()


def select_paired(curves):
    """Smallest candidate within one paired standard error of the best."""
    best = min(curves, key=lambda k: np.mean(curves[k]))
    for k in sorted(curves):
        diff = np.subtract(curves[k], curves[best])
        if diff.ndim != 1 or len(diff) < 2 or not np.isfinite(diff).all():
            raise ValueError("Missing validation conditions")
        if diff.mean() <= diff.std(ddof=1) / np.sqrt(len(diff)):
            return k
    raise ValueError("No eligible candidate")


class GroupedPopulation(AdjustedPopulation):
    def __init__(self, cfg, basis, cuts, device):
        super().__init__(cfg, basis, "adjusted", device)
        self.cuts = torch.as_tensor(cuts, dtype=torch.float32, device=device)
        if self.cuts.ndim != 1 or not torch.all(self.cuts.diff() > 0):
            raise ValueError("Bad group cuts")
        self.k = len(cuts) + 1
        self.info["groups"] = self.k

    def encode(self, x):
        f = (x - self.location) @ self.v
        group = torch.bucketize(torch.linalg.vector_norm(f, dim=1), self.cuts)
        return self.aggregate(x, f, group)

    def draw_group(self, weights, n, seed, r, j):
        if n < 1:
            raise ValueError("No cells to generate")
        p = weights.double().cpu().numpy()
        p = p.clip(min=0)
        if not p.sum() > 0:
            raise ValueError("No valid group mass")
        z = rng(self.cfg, 40, seed, r, j).choice(self.k, size=n, p=p / p.sum())
        return torch.as_tensor(z, device=self.device)


def record(cfg):
    return Path("outputs") / cfg["runtime"]["exp_name"] / "selection.json"


def checkpoint(cfg, arm, seed):
    return checksum(record(cfg))


def create(cfg, basis, arm, seed, device):
    mod = load_component(cfg["method"]["module"])
    if arm == "adjusted":
        return AdjustedPopulation(cfg, basis, arm, device)
    meta = read(record(cfg))
    return build(mod, cfg, basis, meta["cuts"], device)


def build(mod, cfg, basis, cuts, device):
    return (
        mod.Model(cfg, basis, cuts, device)
        if cuts
        else AdjustedPopulation(cfg, basis, "adjusted", device)
    )


@torch.inference_mode()
def prepare(cfg, data, basis, marker, device):
    path = record(cfg)
    mod = load_component(cfg["method"]["module"])
    signature = digest(
        [
            marker["hash"],
            cfg,
            checksum(Path(mod.__file__)),
            code_id(
                "nn/pop_fm/beta/grouped/grouped_population.py",
                "nn/pop_fm/beta/grouped/adjusted_population.py",
                "nn/pop_fm/beta/grouped/gaussian_population.py",
                "nn/pop_fm/beta/grouped/interval_moments.py",
            ),
        ]
    )
    with exclusive(path.with_suffix(".lock")):
        if path.exists():
            if read(path)["signature"] != signature:
                raise ValueError("Changed grouping configuration")
            return
        template = AdjustedPopulation(cfg, basis, "adjusted", device)
        lengths = []
        for lab in sorted(data.train):
            x = torch.tensor(data.x[data.train[lab]], device=device)
            lengths.append(
                torch.linalg.vector_norm((x - template.location) @ template.v, dim=1)
                .cpu()
                .numpy()
            )
        training = np.concatenate(lengths)
        v = projection(cfg, basis, device)
        curves = {}
        thresholds = {}
        for k in cfg["method"]["groups"]:
            cuts = boundaries(training, k)
            model = build(mod, cfg, basis, cuts, device)
            errors = []
            for j, key in enumerate(sorted(data.valid)):
                x = torch.tensor(data.x[data.valid[key]], device=device)
                code = model.encode(x)
                val = [
                    sw_centered(x, model.decode(code, len(x), s, 0, j), v)
                    for s in cfg["seeds"]
                ]
                errors.append(float(np.mean(val)))
            curves[k] = errors
            thresholds[k] = cuts
            print("validation", k, np.mean(errors), flush=True)
        selected = select_paired(curves)
        print("selected", selected, flush=True)
        atomic_json_save(
            {
                "signature": signature,
                "groups": selected,
                "cuts": thresholds[selected],
                "thresholds": thresholds,
                "curves": curves,
                "labels": sorted(data.valid),
                "basis": marker["hash"],
            },
            path,
        )
