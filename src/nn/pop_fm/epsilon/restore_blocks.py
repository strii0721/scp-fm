"""Load a fitted expression dictionary and its exact training projection."""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from src.nn.pop_fm.epsilon.block_population import BlockPopulation, BlockTree
from src.nn.pop_fm.epsilon.spectral_population import Moments
from src.preprocess.pop_fm.pop_fm_preprocess import checksum


def load_model(directory, pc, metadata, device):
    root = Path(directory)
    done = json.loads((root / "done.json").read_text())
    for name in ("dictionary.json", "diagnostic.json", "dictionary.npz"):
        if checksum(root / name) != done["scores"][name]:
            raise ValueError("Changed dictionary")
    info = json.loads((root / "dictionary.json").read_text())
    state = json.loads((root / "diagnostic.json").read_text())
    if state["fit"] != metadata:
        raise ValueError("The spectral fit differs from the one used in training")
    with np.load(root / "dictionary.npz", allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored["genes"], pc["genes"])
        selected = stored["selected"].copy()
        tree = BlockTree.load(stored, device)
    if tree.width != info["block"] or len(tree.centers) != 2 ** info["depth"]:
        raise ValueError("Invalid dictionary assignment")
    model = BlockPopulation(pc, info["width"], tree, device)
    if model.size != state["code_f32"]:
        raise ValueError("Invalid representation size")
    return model, selected, done["scores"]["dictionary.npz"]


def frozen_model(cfg, data, device):
    from src.nn.pop_fm.epsilon.fit_spectrum import spectrum

    pc, meta = spectrum(cfg, data, device)
    g, ids, sig = load_model(
        Path(cfg["audit"]["dictionary"]) / data.name, pc, meta, device
    )
    if not np.isin(ids, np.concatenate(list(data.pools.values()))).all():
        raise ValueError("Unrecognized training cells")
    print(data.name, meta["checksum"], sig, flush=True)
    return g


class BlockCode(NamedTuple):
    moments: Moments
    model_id: tuple[str, str]
    cells: int | None = None


class PopFMBlocks:
    """Measured inputs with the exact preprocessing and gene order of a fitted model."""

    def __init__(self, dictionary_dir, projection_dir, *, device="cpu"):
        self.device = torch.device(device)
        folder = Path(projection_dir)
        metadata = json.loads((folder / "projection.json").read_text())
        source = folder / "projection.npz"
        if metadata["checksum"] != checksum(source):
            raise ValueError("Changed model parameters")
        with np.load(source, allow_pickle=False) as f:
            pc = {k: f[k] for k in ("genes", "loadings", "location", "variance")}
        self.genes = tuple(pc["genes"].tolist())
        self._net, _, sig = load_model(dictionary_dir, pc, metadata, self.device)
        self._id = (metadata["checksum"], sig)
        self.capacity = self._net.width

    @classmethod
    def _from_parameters(cls, params, identity, device):
        from src.nn.pop_fm.epsilon.block_io import build

        obj = cls.__new__(cls)
        obj.device = torch.device(device)
        obj._net = build(params, obj.device)
        obj.genes = tuple(params["genes"].tolist())
        obj.capacity = obj._net.width
        obj._id = identity
        return obj

    @classmethod
    def fit(cls, expression, *, genes, conditions, config, device="cpu"):
        """Fit a model on a single cell line. Only pass its training partition."""
        from src.nn.pop_fm.epsilon.block_io import fit_parameters

        params, identity = fit_parameters(expression, conditions, genes, config, device)
        return cls._from_parameters(params, identity, device)

    @classmethod
    def load(cls, path, *, device="cpu"):
        """Open a self-contained model without experiment directories."""
        from src.nn.pop_fm.epsilon.block_io import read_bundle

        params, identity = read_bundle(path)
        return cls._from_parameters(params, identity, device)

    def save(self, path):
        """Export a fitted dictionary and its training projection. Refuse to overwrite."""
        from src.nn.pop_fm.epsilon.block_io import write_bundle

        return write_bundle(self, path)

    @property
    def code_bytes(self):
        """Tensor payload for one population, independent of its cell count."""
        return self._net.size * 4

    @classmethod
    def from_outputs(cls, root, line, *, dictionary="exp_052", device="cpu"):
        """Select an archived model explicitly. The original 12-level fit remains the default."""
        if dictionary not in ("exp_052", "exp_058"):
            raise ValueError("Expected the exp_052 or exp_058 fitted dictionary")
        root = Path(root)
        return cls(
            root / dictionary / line, root / "exp_048" / "shared" / line, device=device
        )

    @classmethod
    def from_condition(cls, folder, *, device="cpu"):
        """Load a calibrated full-condition model together with its gene order."""
        from src.nn.pop_fm.epsilon.whole_blocks import load_parameters

        root = Path(folder) / "shared"
        obj = cls.__new__(cls)
        obj.device = torch.device(device)
        with np.load(root / "basis.npz", allow_pickle=False) as f:
            basis = {k: f[k] for k in ("genes", "loadings", "location", "variance")}
        obj.genes = tuple(basis["genes"].tolist())
        obj.capacity = basis["loadings"].shape[1]
        obj._net, info = load_parameters(
            root / "blocks.npz", basis, obj.capacity, obj.device
        )
        if obj.capacity != info["width"]:
            raise ValueError("Incorrect projection count")
        obj._id = (info["basis"], info["hash"])
        return obj

    def _with_precision(self, bits):
        if bits not in (32, 64):
            raise ValueError("Invalid precision")
        base = self._net
        if bits == 32:
            return base
        basis = {
            "location": base.loc,
            "loadings": base.v,
            "variance": base.scale.square().float(),
        }
        model = BlockPopulation(
            basis,
            base.width,
            base.tree,
            self.device,
            cross_dtype={32: torch.float32, 64: torch.float64}[bits],
        )
        torch.testing.assert_close(model.scale, base.scale, rtol=0, atol=0)
        return model

    @torch.inference_mode()
    def encode(self, expression, *, genes, cross_bits=32):
        """Encode once. Optional double precision affects only the cross moment."""
        if tuple(genes) != self.genes:
            raise ValueError("Unexpected genes or order")
        x = torch.as_tensor(expression, dtype=torch.float32, device=self.device)
        if (
            x.ndim != 2
            or x.shape[1] != len(self.genes)
            or not 0 < len(x) <= self.capacity
        ):
            raise ValueError("Population exceeds fit capacity or has an invalid shape")
        if not torch.isfinite(x).all() or (x < 0).any():
            raise ValueError("Invalid input expression")
        return BlockCode(self._with_precision(cross_bits).encode(x), self._id, len(x))

    @torch.inference_mode()
    def reconstruct(self, code, *, support_size=None):
        if support_size is None:
            support_size = code.cells
        if code.cells is not None and code.cells != support_size:
            raise ValueError("Expected the original input count")
        if code.model_id != self._id:
            raise ValueError("Code and model mismatch")
        if not isinstance(support_size, int) or not 0 < support_size <= self.capacity:
            raise ValueError("Invalid original population size")
        if any(
            not torch.isfinite(x).all() or x.device != self._net.v.device
            for x in code.moments
        ):
            raise ValueError("Non-finite moments or device mismatch")
        if code.moments.cross.dtype not in (torch.float32, torch.float64):
            raise ValueError("Invalid cross moment precision")
        if tuple(x.dtype for x in code.moments) != (
            torch.float32,
            torch.float64,
            torch.float64,
            code.moments.cross.dtype,
        ):
            raise ValueError("Keep both symmetric moments in float64")
        net = self._with_precision(code.moments.cross.element_size() * 8)
        w = self.capacity + 1
        expected = (
            (0,),
            (w * (w + 1) // 2,),
            (w * (w + 1) // 2,),
            (w, (len(self.genes) + net.padding) // net.tree.width),
        )
        if tuple(tuple(x.shape) for x in code.moments) != expected:
            raise ValueError("Wrong moment dimensions")
        return net.support(net.recover(code.moments), support_size)

    @torch.inference_mode()
    def decode(self, code, *, support_size=None, cells, seed):
        if not isinstance(cells, int) or cells < 1:
            raise ValueError("Invalid output count")
        y = self.reconstruct(code, support_size=support_size)
        ids = np.random.default_rng(seed).integers(len(y), size=cells)
        return y[torch.as_tensor(ids, device=self.device)]
