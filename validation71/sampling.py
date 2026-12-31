"""Common cached schedules and small, replayable scoring records."""

from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import json

from .data import SHARED, ROUNDS, P, CTRL, sha
from .metrics import Features


class Block:
    def __init__(self, db, split, b, control=False):
        self.b = b
        self.index = db.bgs.index(b)
        self.targets = ["reserved"] if control else db.groups[split][b]
        self.k = len(self.targets)
        self.schedule = [db.schedule(b, self.targets, r) for r in (0, 1)]
        folder = SHARED / "sampling" / ("reserved" if control else split)
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / f"{self.index:02}.npz"
        arrays = {k: np.stack([s[k] for s in self.schedule]) for k in self.schedule[0]}
        if path.exists():
            with np.load(path) as stored:
                assert all(np.array_equal(v, stored[k]) for k, v in arrays.items())
        else:
            # Use a per-process temporary path to avoid partial reads by another seed.
            import os, socket

            tmp = path.with_suffix(f".{socket.gethostname()}.{os.getpid()}.npz")
            np.savez_compressed(tmp, **arrays)
            tmp.replace(path)
        self.schedule_hash = sha(path)
        pools = [db.pool(b, c, r) for c in self.targets + [CTRL] for r in range(2)]
        ids = np.concatenate(pools)
        index = np.full(len(db.x), -1, dtype=np.int32)
        index[ids] = np.arange(len(ids))
        self.x = torch.empty((len(ids), P), dtype=torch.int16, device="cuda")
        for k in range(0, len(ids), 2048):
            rows = ids[k : k + 2048]
            self.x[k : k + len(rows)] = torch.from_numpy(db.x[rows]).cuda()
        self.ix = []
        for s in self.schedule:
            loc = {}
            for k, v in s.items():
                if k != "d":
                    assert index[v].min() >= 0
                loc[k] = torch.as_tensor(
                    index[v] if k != "d" else v, device="cuda", dtype=torch.long
                )
            self.ix.append(loc)
        if not control:
            panel = SHARED / "panel"
            item = json.loads((panel / "summary.json").read_text())[b]
            file = panel / item["file"]
            assert item["sha"] == sha(file)
            with np.load(file) as data:
                assert data["bg"] == b
                self.f = Features(
                    torch.as_tensor(data["genes"], device="cuda"),
                    torch.as_tensor(data["v"], device="cuda"),
                    torch.as_tensor(np.load(panel / "directions.npy"), device="cuda"),
                )

    def get(self, r, t, name, sl=slice(None)):
        idx = self.ix[r][name][t, sl]
        return torch.index_select(self.x, 0, idx.flatten()).reshape(*idx.shape, P)

    def fixed(self, r):
        return torch.index_select(self.x, 0, self.ix[r]["fix"])[None]

    def exposure(self, r, t):
        return self.ix[r]["d"][t]


class Records:
    def __init__(self):
        self.single = defaultdict(list)
        self.pairs = defaultdict(list)

    def add(self, s, p):
        for data, store in ((s, self.single), (p, self.pairs)):
            for k, v in data.items():
                store[k].append(v.detach().double())

    def save(self, directory, block, seed):
        folder = Path(directory)
        folder.mkdir(parents=True, exist_ok=True)
        arrays = {}
        # Prefixes specify whether the array is indexed by c or by ordered (c,j).
        for kind, data in [("one", self.single), ("pair", self.pairs)]:
            if not data:
                continue
            names = list(data)
            stacked = (
                torch.stack([torch.stack(data[k]) for k in names], -1).cpu().numpy()
            )
            assert np.isfinite(stacked).all() and stacked.shape[0] == ROUNDS * 2
            arrays[kind] = stacked.reshape((ROUNDS, 2) + stacked.shape[1:])
            arrays[kind + "_names"] = np.array(names)
        np.savez_compressed(
            folder / f"{block.index:02}.npz",
            **arrays,
            b=block.b,
            seed=seed,
            schedule=block.schedule_hash,
            targets=block.targets,
        )
