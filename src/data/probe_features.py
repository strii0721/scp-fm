"""Cell-level caches and shared Pearson correlation targets for EXP_014."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch

from src.data.pop_dataset import CellLine
from src.nn.pop_encoder import PopulationEncoder


class _CellFeatures(ABC):
    """Cache only training and validation cells, addressed by original row number."""

    @torch.no_grad()
    def __init__(
        self,
        line: CellLine,
        selected: np.ndarray,
        device: torch.device,
        chunk_size: int,
    ):
        if chunk_size < 1:
            raise ValueError("Expected a positive cache chunk size")
        selected = np.asarray(selected)
        if (
            selected.ndim != 1
            or selected.dtype.kind not in "iu"
            or len(selected) < 2
            or len(np.unique(selected)) != len(selected)
            or selected.min() < 0
            or selected.max() >= line.x.shape[1]
        ):
            raise ValueError("Expected distinct indices of the selected genes")
        rows = np.sort(np.concatenate([*line.train, *line.validation]))
        n = len(rows)
        if (
            not n
            or rows[0] < 0
            or rows[-1] >= len(line.x)
            or np.any(rows[1:] == rows[:-1])
        ):
            raise ValueError("Expected disjoint training and validation indices")
        # index_select rejects out-of-range indices. Uncached rows must never
        # silently resolve to an actual training cell, including the last one.
        mapping = np.full(len(line.x), n, dtype=np.int64)
        mapping[rows] = np.arange(n)
        self._index = torch.from_numpy(mapping).to(device)
        self._genes = torch.empty(
            (n, len(selected)), device=device, dtype=torch.float32
        )
        self._pairs = torch.triu_indices(
            len(selected), len(selected), offset=1, device=device
        )
        self._cells = rows
        self._selected = torch.as_tensor(selected, dtype=torch.long, device=device)

    def _chunks(self, line: CellLine, chunk_size: int):
        # The regression target always comes from individual cells, before pooling.
        for start in range(0, len(self._cells), chunk_size):
            part = slice(start, start + chunk_size)
            x = torch.as_tensor(
                line.x[self._cells[part]],
                device=self._index.device,
                dtype=torch.float32,
            )
            self._genes[part] = x.index_select(1, self._selected)
            yield part, x

    def _rows(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.ndim != 2 or not ids.shape[1] or ids.dtype != torch.long:
            raise ValueError("Expected [batch, cells] integer row indices")
        return self._index.index_select(0, ids.reshape(-1))

    @abstractmethod
    def _pool(self, rows: torch.Tensor, size: torch.Size) -> torch.Tensor:
        """Return the predictor input for a batch of cached cell indices."""

    @torch.no_grad()
    def population(self, ids: torch.Tensor) -> torch.Tensor:
        """Pool the cells in a new draw, without computing its targets."""
        with torch.autocast(ids.device.type, enabled=False):
            return self._pool(self._rows(ids), ids.shape)

    @torch.no_grad()
    def batch(
        self, ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return predictors, strict upper-triangle Pearson coefficients and their mask."""
        with torch.autocast(ids.device.type, enabled=False):
            rows = self._rows(ids)
            population = self._pool(rows, ids.shape)
            x = self._genes.index_select(0, rows).view(*ids.shape, -1)
            # Exact equality avoids treating rounding of a constant mean as variation.
            low, high = torch.aminmax(x, dim=1)
            valid = high > low
            shifted = x - low.unsqueeze(1)
            centered = shifted - shifted.mean(dim=1, keepdim=True)
            norms = torch.linalg.vector_norm(centered, dim=1)
            unit = centered / norms.masked_fill(~valid, 1).unsqueeze(1)
            corr = torch.bmm(unit.transpose(1, 2), unit)
            i, j = self._pairs
            mask = valid.index_select(1, i) & valid.index_select(1, j)
            return population, corr[:, i, j].clamp_(-1, 1), mask


class ProbeFeatures(_CellFeatures):
    """Store cell weights and values for a frozen population encoder."""

    @torch.no_grad()
    def __init__(
        self,
        line: CellLine,
        encoder: PopulationEncoder,
        selected: np.ndarray,
        device: torch.device,
        chunk_size: int,
    ):
        super().__init__(line, selected, device, chunk_size)
        n = len(self._cells)
        self._weights = torch.ones(
            (n, encoder.num_centers + 1), device=device, dtype=torch.float32
        )
        self._values = torch.empty(
            (n, encoder.latent_dim - 1), device=device, dtype=torch.float32
        )
        encoder.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
        with torch.autocast(device.type, enabled=False):
            for part, x in self._chunks(line, chunk_size):
                keys, values = encoder.compute_keys_and_values(x.unsqueeze(0))
                self._weights[part, 1:] = encoder.compute_kernel_weights(keys)[0]
                self._values[part] = values[0]

    def _pool(self, rows: torch.Tensor, size: torch.Size) -> torch.Tensor:
        # Preserve PopulationEncoder.forward's leading mean weights and
        # cell-count denominator, including the constant weight column.
        w = self._weights.index_select(0, rows).view(*size, -1)
        v = self._values.index_select(0, rows).view(*size, -1)
        moments = torch.bmm(w.transpose(1, 2), v) / size[1]
        return torch.cat([w.mean(dim=1).unsqueeze(-1), moments], dim=2)


class PseudobulkFeatures(_CellFeatures):
    """Cache all log-normalized genes and average cells in each sampled group."""

    @torch.no_grad()
    def __init__(
        self,
        line: CellLine,
        selected: np.ndarray,
        device: torch.device,
        chunk_size: int,
    ):
        super().__init__(line, selected, device, chunk_size)
        self._expression = torch.empty(
            (len(self._cells), line.x.shape[1]), device=device, dtype=torch.float32
        )
        for part, x in self._chunks(line, chunk_size):
            self._expression[part] = x

    def _pool(self, rows: torch.Tensor, size: torch.Size) -> torch.Tensor:
        cells = self._expression.index_select(0, rows).view(*size, -1)
        return cells.mean(dim=1)
