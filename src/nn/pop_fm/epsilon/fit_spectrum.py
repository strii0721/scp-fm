"""Learn a shared set of loadings using only training rows."""

from pathlib import Path

import numpy as np

from src.nn.pop_fm.beta.grouped.fit_fixed_population import fit_id
from src.nn.pop_fm.shared.projection import training_components
from src.preprocess.pop_fm.cache import code_id, digest, exclusive
from src.preprocess.pop_fm.pop_fm_preprocess import checksum
from src.utils.io import atomic_json_save
from src.utils.io import read_json as read


def cache_id(cfg, name):
    return digest([fit_id(cfg, name), cfg["spectrum"], code_id("nn/pop_fm/epsilon/fit_spectrum.py")])


def spectrum(cfg, data, device):
    spec = cfg["spectrum"]
    rank = cfg["dataset"]["genes"] // spec["divisor"]
    home = Path(spec["shared"]) / data.name
    path = home / "projection.npz"
    meta = home / "projection.json"
    with exclusive(home / "projection.lock"):
        identity = cache_id(cfg, data.name)
        if not meta.exists():
            pools = [data.pools[k] for k in sorted(data.pools)]
            ids = np.concatenate(pools)
            if len(np.unique(ids)) != len(ids):
                raise ValueError("Overlapping training cells")
            if np.isin(data.inputs.input_ids, ids).any():
                raise ValueError("Test cells in fit")
            print("Spectral fit", data.name, len(ids), rank, flush=True)
            pc, _ = training_components(
                data.x[ids],
                pools,
                (rank + 1) * (rank + 2) // 2,
                device,
                cfg["encoding"]["fit_block"],
            )
            if pc["loadings"].shape != (len(data.genes), rank):
                raise ValueError("Missing projections")
            np.savez(path, **pc, genes=data.genes)
            atomic_json_save(
                {
                    "identity": identity,
                    "checksum": checksum(path),
                    "training_rows": len(ids),
                    "rank": rank,
                },
                meta,
            )
        info = read(meta)
        if info["identity"] != identity or info["checksum"] != checksum(path):
            raise ValueError("Changed spectral fit")
        with np.load(path, allow_pickle=False) as a:
            pc = dict(a)
    np.testing.assert_array_equal(pc["genes"], data.genes)
    return pc, info
