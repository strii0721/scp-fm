"""Whole-population inference with the fitted spectral model."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.nn.pop_fm.gamma.spectral_population import Moments, SpectralPopulation
from src.nn.pop_fm.shared.interval_code import Marginal
from src.preprocess.pop_fm.pop_fm_preprocess import checksum


@dataclass(frozen=True)
class ProjectionCode:
    moments: Moments
    model_id: tuple[str, str, int]

    @property
    def bytes_used(self):
        return self.moments.bytes_used()


def _checked(folder, info, name, key):
    path = Path(folder) / name
    meta = json.loads((Path(folder) / info).read_text())
    if checksum(path) != meta[key]:
        raise ValueError("Parameters differ from the fitted model")
    return path, meta


class ProjectionModel:
    """Reconstruct a representative batch from learned population moments.

    The tested model uses 128 input cells and half the gene dimension.
    A larger empirical population may exceed the representable rank.
    """

    def __init__(self, marginal_dir, projection_dir, *, device="cpu", width=128):
        src, a = _checked(marginal_dir, "mixture.json", "basis.npz", "basis")
        proj, b = _checked(
            projection_dir, "projection.json", "projection.npz", "checksum"
        )
        self.device = torch.device(device)
        with np.load(src, allow_pickle=False) as f:
            self.genes = tuple(f["genes"].tolist())
            marginal = Marginal.load(f, self.device)
        with np.load(proj, allow_pickle=False) as f:
            if (
                tuple(f["genes"].tolist()) != self.genes
                or a["fit_cells"] != b["training_rows"]
            ):
                raise ValueError("Training populations or gene lists differ")
            pc = {k: f[k] for k in ("location", "variance", "loadings")}
        g = len(self.genes)
        if (
            len(set(self.genes)) != g
            or marginal.centers.shape != (g, 4)
            or b["rank"] != g // 2
        ):
            raise ValueError("Invalid profile")
        if not all(np.isfinite(v).all() for v in pc.values()):
            raise ValueError("Invalid projection")
        self._net = SpectralPopulation(marginal, pc, width, b["rank"], self.device)
        self._id = (a["basis"], b["checksum"], width)

    @classmethod
    def from_outputs(cls, folder, line, *, device="cpu"):
        root = Path(folder)
        return cls(
            root / "exp_046" / "shared" / line,
            root / "exp_048" / "shared" / line,
            device=device,
        )

    @torch.inference_mode()
    def encode(self, expression, *, genes):
        if tuple(genes) != self.genes:
            raise ValueError("Unexpected genes or order")
        x = torch.as_tensor(expression, device=self.device, dtype=torch.float32)
        if x.ndim != 2 or not len(x) or x.shape[1] != len(self.genes):
            raise ValueError("Expected cells by genes")
        if not torch.isfinite(x).all() or (x < 0).any():
            raise ValueError("Invalid input expression")
        if len(x) > self._net.width:
            warnings.warn(
                "Larger than the validated input size. Recovery of each cell projection is not guaranteed.",
                RuntimeWarning,
                stacklevel=2,
            )
        return ProjectionCode(self._net.encode(x), self._id)

    @torch.inference_mode()
    def decode(self, code, *, cells, seed):
        if code.model_id != self._id:
            raise ValueError("Incompatible population code")
        if not isinstance(cells, int) or cells < 1:
            raise ValueError("Invalid requested count")
        if any(
            a.device != self._net.v.device or not torch.isfinite(a).all()
            for a in code.moments
        ):
            raise ValueError("Invalid population moments or device")
        if tuple(a.dtype for a in code.moments) != (
            torch.float32,
            torch.float64,
            torch.float64,
            torch.float32,
        ):
            raise ValueError("Do not downcast the symmetric matrices")
        y = self._net.decode(code.moments, cells, seed)
        if (
            y.shape != (cells, len(self.genes))
            or not torch.isfinite(y).all()
            or (y < 0).any()
        ):
            raise ValueError("Invalid reconstruction")
        return y
