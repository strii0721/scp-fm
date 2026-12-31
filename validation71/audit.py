"""Implementation audit on fitting and calibration populations, before test access."""

import argparse
import subprocess
import time
import numpy as np
import torch

from .data import Data, N, SEEDS, rng, keyed, write_json, SHARED, sha
from .codec import Codec


def scale(codec, db):
    total = 0
    total2 = 0
    count = 0
    for b in db.bgs:
        # One 128-row draw from each training pool, including development controls.
        groups = [k for k in db.fit_groups if k[0] == b]
        ids = np.stack([rng("fit-scale", *k).choice(db.pool(*k), N) for k in groups])
        for i in range(0, len(ids), 6):
            pop = torch.from_numpy(db.x[ids[i : i + 6]]).cuda()
            p = codec.encode(pop).double()
            total = total + p.sum(0)
            total2 = total2 + p.square().sum()
            count += len(p)
    avg = total / count
    s = (total2 / count - avg.square().sum()).sqrt()
    if not torch.isfinite(s) or not s > 0:
        raise ValueError("Can't verify constant/undefined reference scale")
    return avg, s, count


@torch.no_grad()
def audit_one(db, exp, seed):
    start = time.time()
    torch.manual_seed(seed)
    model = Codec(exp, seed)
    center, s, n = scale(model, db)
    checks = {}
    depth_supplied = exp == 271

    def check(label, p, other):
        assert (
            p.shape == other.shape
            and torch.isfinite(p).all()
            and torch.isfinite(other).all()
        )
        z = (p - center) / s
        zp = (other - center) / s
        coord = float(((p - other).abs() / (1 + p.abs())).amax())
        norm = float((zp - z).norm() / z.norm().clamp_min(1.0))
        checks[label + "_coord"] = max(checks.get(label + "_coord", 0.0), coord)
        checks[label + "_norm"] = max(checks.get(label + "_norm", 0.0), norm)

    examples = 0
    for bg, targets in db.groups["cal"].items():
        for r in (0, 1):
            ids = db.schedule(bg, [targets[0]], r)["X"][0, 0]
            x = torch.from_numpy(db.x[ids]).cuda()[None]
            p = model.encode(x)
            perm = rng("permutation", bg, r).permutation(N)
            check("permutation", p, model.encode(x[:, perm]))
            for mult in [2, 3]:
                check("copy" + str(mult), p, model.encode(x.repeat(1, mult, 1)))
            for m in [64, 128, 256]:
                e = keyed("audit", seed, bg, r, m)
                d = (
                    torch.as_tensor(db.exposure(bg, r, 0, m), device="cuda")
                    if depth_supplied
                    else None
                )
                model.decode(p, m, e, d, x if exp == 274 else None)
                if depth_supplied:
                    alt = torch.as_tensor(db.exposure(bg, r, 1, m), device="cuda")
                    assert (alt != d).any()
                    model.decode(p, m, e, alt)
            examples += 1
    result = dict(
        seed=seed,
        exp=exp,
        examples=examples,
        checks=checks,
        dimension=center.numel(),
        s=float(s),
        fit_populations=n,
        passed=max(checks.values()) <= 1e-5 and exp != 274,
        trace=model.trace(),
        seconds=time.time() - start,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        gpu=torch.cuda.get_device_name(),
        panels=sha(SHARED / "panel" / "summary.json"),
        calibration=sha(SHARED / "calibration" / "status.json"),
    )
    write_json(model.out / "audit.json", result)
    print(exp, seed, checks, model.trace(), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exp", type=int, choices=range(271, 275))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args()
    db = Data()
    for seed in args.seeds:
        audit_one(db, args.exp, seed)
