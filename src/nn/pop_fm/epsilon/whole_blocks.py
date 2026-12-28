"""Full-condition block reconstruction with a fixed capacity per dataset."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from src.evaluation.pop_fm.reconstruction.pop_diagnosis import rng
from src.nn.pop_fm.epsilon.block_population import (
    BlockPopulation,
    BlockTree,
    fit_dictionary,
)
from src.preprocess.pop_fm.cache import code_id, exclusive
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.utils.io import atomic_json_save
from src.utils.io import read_json as read


def training_file(cfg):
    return Path(cfg["encoding"]["shared"]) / "blocks.npz"


def prepare(cfg, data, basis, marker, device):
    path = training_file(cfg)
    opt = cfg["method"]
    w = opt["width"]
    q = opt["block"]
    if (
        basis["loadings"].shape[1] != w
        or len(data.c1) != w
        or max(map(len, data.test.values())) > w
    ):
        raise ValueError("Unexpected population capacity or projection shape")
    with exclusive(path.with_suffix(".lock")):
        if not path.with_suffix(".json").exists():
            split = cfg["study"].get("split", opt.get("split"))
            if not isinstance(split, int) or split < 1:
                raise ValueError("Missing training split identity")
            gen = rng(cfg, 52, split)
            ids = np.asarray([gen.choice(data.train[k]) for k in sorted(data.train)])
            if (
                len(np.unique(ids)) != len(ids)
                or np.isin(
                    ids,
                    np.concatenate(
                        [*data.test.values(), *data.valid.values(), data.c1, data.c2]
                    ),
                ).any()
            ):
                raise ValueError("Dictionary fit overlaps evaluation")
            x = data.x[ids]
            x = np.pad(x, ((0, 0), (0, (-x.shape[1]) % q)))
            table = fit_dictionary(x.reshape(-1, q), opt["depth"])
            np.savez_compressed(path, **table, selected=ids, genes=data.genes)
            atomic_json_save(
                {
                    "basis": marker["hash"],
                    "width": w,
                    "block": q,
                    "depth": opt["depth"],
                    "fit_rows": len(ids),
                    "hash": checksum(path),
                },
                path.with_suffix(".json"),
            )
        state = read(path.with_suffix(".json"))
        if (
            state["hash"] != checksum(path)
            or state["basis"] != marker["hash"]
            or (state["width"], state["block"], state["depth"]) != (w, q, opt["depth"])
        ):
            raise ValueError("Incompatible dictionary")


def checkpoint(cfg, arm, seed):
    return [
        checksum(training_file(cfg)),
        code_id(
            "nn/pop_fm/epsilon/block_population.py",
            "nn/pop_fm/epsilon/spectral_population.py",
            "nn/pop_fm/shared/sampling.py",
        ),
    ]


def load_parameters(path, basis, width, device):
    path = Path(path)
    info = read(path.with_suffix(".json"))
    if (
        checksum(path) != info["hash"]
        or checksum(path.parent / "basis.npz") != info["basis"]
    ):
        raise ValueError("Unmatched training files")
    with np.load(path, allow_pickle=False) as table:
        np.testing.assert_array_equal(basis["genes"], table["genes"])
        tree = BlockTree.load(table, device)
    if width > info["width"] or tree.width != info["block"]:
        raise ValueError("Unexpected dimensions")
    return BlockPopulation(basis, width, tree, device), info


class ConditionModel:
    def __init__(self, cfg, model, arm):
        self.cfg = cfg
        self.net = model
        self.fixed = arm == "full_fixed"
        self.info = {
            "arm": arm,
            "width": model.width,
            "code_f32": model.size,
            "genes": len(model.loc),
        }
        self.cache = {}

    def encode(self, x):
        return self.net.encode(x)

    def decode(self, code, n, seed, r, j):
        # A repeated input has the same deterministic support. All changing
        # control inputs and all actual resampling draws remain separate.
        token = hashlib.sha256()
        for part in code:
            token.update(part.detach().contiguous().cpu().numpy().tobytes())
        key = (token.digest(), n)
        if j not in self.cache or self.cache[j][0] != key:
            self.cache[j] = (key, self.net.support(self.net.recover(code), n))
        y = self.cache[j][1]
        if self.fixed:
            return y
        ids = rng(self.cfg, 56, seed, r, j).integers(n, size=n)
        return y[torch.as_tensor(ids, device=y.device)]


def create(cfg, basis, arm, seed, device):
    if arm not in ("full_iid", "full_fixed", "limited_iid"):
        raise ValueError("Unknown sampling protocol")
    opt = cfg["method"]
    w = opt["original"] if arm == "limited_iid" else opt["width"]
    model, _ = load_parameters(training_file(cfg), basis, w, device)
    return ConditionModel(cfg, model, arm)
