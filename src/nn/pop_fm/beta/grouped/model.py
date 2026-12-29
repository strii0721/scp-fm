"""Public, whole-population inference for a fitted four-group Pop-FM model."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from src.nn.pop_fm.beta.grouped.population_sampler import GroupSampler, full_experts
from src.preprocess.pop_fm.pop_fm_preprocess import checksum


@dataclass(frozen=True)
class PopulationCode:
    """One row per group. No input cell IDs or expression rows are retained."""

    matrix: torch.Tensor
    model_id: str


class GroupedModel:
    """Use the original nonnegative expression scale and exact training gene order."""

    def __init__(self, directory, *, basis_path=None, device="cpu"):
        folder = Path(directory)
        meta = json.loads((folder / "mixture.json").read_text())
        if meta.get("extra"):
            raise ValueError("Group-specific marginal tables require a different model")
        cuts = meta["cuts"]
        if len(cuts) != 3 or not np.isfinite(cuts).all():
            raise ValueError("Expected the fixed four-group layout")
        if basis_path is None:
            options = [folder / "basis.npz", folder / "shared" / "basis.npz"]
            basis_path = next((p for p in options if p.is_file()), None)
            if basis_path is None:
                raise FileNotFoundError(
                    "Pass the matching training dictionary as basis_path"
                )
        src = Path(basis_path)
        if checksum(src) != meta["basis"]:
            raise ValueError("The dictionary and group parameters do not match")
        self.model_id = hashlib.sha256(
            json.dumps([meta["basis"], cuts]).encode()
        ).hexdigest()
        with np.load(src, allow_pickle=False) as f:
            self.genes = tuple(f["genes"].tolist())
            basis = {
                k: f[k]
                for k in (
                    "centers",
                    "templates",
                    "residual",
                    "variance",
                    "location",
                    "loadings",
                )
            }
        g = len(self.genes)
        if (
            g != len(set(self.genes))
            or basis["centers"].shape != (g, 4)
            or basis["loadings"].shape[0] != g
        ):
            raise ValueError("Invalid gene list or parameter shapes")
        if not all(np.isfinite(v).all() for v in basis.values()):
            raise ValueError("Invalid model parameters")
        self.device = torch.device(device)
        # A public call uses only its explicit random seed. The fixed zero
        # stream here does not reproduce a particular evaluation round.
        cfg = {"evaluation": {"seed": 0}}
        k = len(cuts) + 1
        experts = full_experts(cfg, basis, k, self.device)
        self._samplers = {
            name: GroupSampler(
                cfg, basis, cuts, experts, self.device, name == "stratified"
            )
            for name in ("independent", "stratified")
        }
        self._marginal_shape = (k, g, 4, 2)
        self._marginal_width = g * 4 * 2
        self.shape = (k, self._marginal_width + experts[0].info["context"])

    @torch.inference_mode()
    def encode(self, expression, *, genes):
        """Encode the entire condition, keeping each gene in training order."""
        if tuple(genes) != self.genes:
            raise ValueError(
                "Input gene names or ordering differ from the fitted model"
            )
        x = torch.as_tensor(expression, device=self.device, dtype=torch.float32)
        if x.ndim != 2 or not len(x) or x.shape[1] != len(self.genes):
            raise ValueError("Expected a nonempty [cells, genes] matrix")
        if not torch.isfinite(x).all() or (x < 0).any():
            raise ValueError("Expression must be finite and nonnegative")
        m, j = self._samplers["independent"].encode(x)
        return PopulationCode(torch.cat((m.flatten(1), j), 1), self.model_id)

    @torch.inference_mode()
    def decode(
        self,
        code: PopulationCode,
        *,
        cells: int,
        sampling: Literal["independent", "stratified"],
        seed: int,
    ):
        """Generate one batch. Stratified cells have dependent ranks and counts."""
        if sampling not in self._samplers:
            raise ValueError("Choose independent or stratified sampling")
        if not isinstance(cells, int) or isinstance(cells, bool) or cells < 1:
            raise ValueError("cells must be a positive integer")
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError("Use a nonnegative integer seed")
        if code.model_id != self.model_id or tuple(code.matrix.shape) != self.shape:
            raise ValueError("The code belongs to a different fitted model")
        a = code.matrix.to(device=self.device, dtype=torch.float32)
        if not torch.isfinite(a).all():
            raise ValueError("Non-finite population code")
        m = a[:, : self._marginal_width].reshape(self._marginal_shape)
        joint = a[:, self._marginal_width :]
        out = self._samplers[sampling].decode((m, joint), cells, seed)
        if not torch.isfinite(out).all() or (out < 0).any():
            raise ValueError("Invalid generated values")
        return out
