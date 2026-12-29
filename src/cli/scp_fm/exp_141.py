"""Control-only estimation of per-screen measurement ranks at three sizes."""

import json
import sys
import time
from dataclasses import replace

import numpy as np

from src.cli.pop_fm.exp_140 import groups, root
from src.cli.pop_fm.kolf import panels
from src.cli.scp_fm.screens import partition
from src.nn.pop_fm.beta.allocation.allocation import Allocated, allocation, loss_table
from src.nn.scp_fm.chi import LocalFlow
from src.nn.scp_fm.psi import AllocatedFlow

out = root.parent / "exp_141"
keys = ["chi", "5k", "5k_ortho", "mid", "mid_ortho", "6k"]


def build(panel):
    tic = time.perf_counter()
    p = out / panel
    p.mkdir(exist_ok=True, parents=True)
    u = LocalFlow.load(root / panel / "model")
    b = u.field.codec.model.codec
    train = dict(np.load(root / panel / "training.npz"))
    if panel == "H1":
        t = np.load(root.parent / "exp_140/costs.npz")["blend"]
    else:
        t = loss_table(b, train["controls"], "blend")
    np.save(p / "table.npy", t)
    bg, _, idx, _, genes = partition(panel, "train")
    x = bg[:128]
    results = {}
    for key in ["5k", "mid", "6k"]:
        ranks = allocation(t, groups[key], 0.9)
        code = Allocated.build(b, "blend", ranks, False)
        m = AllocatedFlow.with_codec(u, train, code)
        m.save(p / key)
        check = AllocatedFlow.load(p / key)
        y, z0, z1 = m.predict(x, genes[idx[0]], seed=89)
        np.testing.assert_array_equal(check.coordinates(check.encode(x)), z0)
        np.testing.assert_array_equal(check.decode(z1, 89), y)
        if key != "6k":
            alt = orthogonal(check)
            np.testing.assert_array_equal(alt.coordinates(alt.encode(x)), z0)
            np.testing.assert_array_equal(
                alt.transport(z0, tuple(v[0] for v in alt.prepare(genes[idx[:1]]))), z1
            )
        result = dict(
            width=m.width,
            bytes=sum(f.stat().st_size for f in (p / key).glob("*.npz")),
            exact=code.exact,
            covered=code.limit,
            ranks=ranks.tolist(),
        )
        results[key] = result
        print(
            panel,
            key,
            m.width,
            code.exact,
            code.limit,
            result["bytes"],
            round(time.perf_counter() - tic, 1),
        )
    (p / "audit.json").write_text(json.dumps(results, indent=2))


def orthogonal(m):
    u = m.field.codec
    s = u.model
    c = replace(s.codec, enforce=True)
    return replace(
        m, field=replace(m.field, codec=replace(u, model=replace(s, codec=c)))
    )


if __name__ == "__main__":
    for panel in sys.argv[1:] or ["H1", *panels]:
        build(panel)
