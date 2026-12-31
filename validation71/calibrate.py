"""Validation-only calibration. No model scores are inspected here."""

import time
import torch
import numpy as np

from .data import SHARED, Data, ROUNDS, keyed, write_json
from .sampling import Block, Records
from .metrics import score, m1_dispersion, m1_pairs

CASES = ("identity", "resample", "fixed", "shuffle")


def phi(x):
    d = x.sum(-1)
    return torch.stack([d.double().log1p(), (x > 0).double().mean(-1)], -1)


def shuffled(block, x, b, r, t, offset):
    # Each column is independently permuted in normalized space.
    y, _ = block.f.normalize(x)
    gen = torch.Generator(device=y.device).manual_seed(
        keyed("shuffle", b, r, t, offset)
    )
    idx = torch.rand(
        y.shape, device=y.device, dtype=torch.float64, generator=gen
    ).argsort(dim=1)
    return block.f(None, normalized=y.gather(1, idx), project=False)


def concat(groups):
    return {k: torch.cat([v[k] for v in groups]) for k in groups[0]}


def part_features(block, r, t, key):
    return concat(
        [block.f(block.get(r, t, key, slice(i, i + 6))) for i in range(0, block.k, 6)]
    )


@torch.no_grad()
def calibrate():
    start = time.time()
    db = Data()
    dest = SHARED / "calibration"
    dest.mkdir(exist_ok=True, parents=True)
    sanity = {"identity": 0.0, "fixed": 0.0, "shuffle": 0.0, "constant": 0.0}
    w = {}
    for b, targets in db.groups["cal"].items():
        k = len(targets)
        block = Block(db, "cal", b)
        rec = {key: Records() for key in CASES}
        fixed = [block.f(block.fixed(r)) for r in [0, 1]]
        for r in [0, 1]:
            pop = []
            for c in targets:
                features = phi(torch.from_numpy(db.x[db.pool(b, c, r)]).cuda())
                pop.append(features.var(0, correction=0).sum())
            trace = torch.stack(pop)
            w[b + "_" + str(r)] = {"trace": trace.tolist(), "observed": {}}
            for n in [64, 128]:
                dist = []
                for t in range(ROUNDS):
                    u, v = (phi(block.get(r, t, f"w{n}_{i}")).mean(1) for i in [0, 1])
                    dist.append((u - v).square().sum(-1))
                w[b + "_" + str(r)]["observed"][str(n)] = torch.stack(dist).tolist()
        const = torch.ones(k, 3, device="cuda")
        cc = m1_dispersion({s: const for s in ["w64_0", "w64_1", "w128_0", "w128_1"]})
        sanity["constant"] = max(
            sanity["constant"],
            float(m1_pairs(const, const)["J"].abs().max()),
            *[float(a.abs().max()) for a in cc.values()],
        )
        for t in range(ROUNDS):
            references = [part_features(block, r, t, "Y") for r in [0, 1]]
            for r in [0, 1]:
                x = part_features(block, r, t, "X")
                z = part_features(block, r, t, "Z")
                cases = {
                    "identity": x,
                    "resample": part_features(block, r, t, "Zp"),
                    "fixed": {
                        key: arr.expand(k, *arr.shape[1:])
                        for key, arr in fixed[r].items()
                    },
                    "shuffle": concat(
                        [
                            shuffled(
                                block, block.get(r, t, "X", slice(i, i + 4)), b, r, t, i
                            )
                            for i in range(0, k, 4)
                        ]
                    ),
                }
                for case, g in cases.items():
                    s, p = score(x, references[r], z, g, references[1 - r])
                    rec[case].add(s, p)
                    if case == "identity":
                        checks = [
                            s["eX_" + a] + s["v_" + a]
                            for a in ("mu", "zero", "plus", "cov")
                        ]
                        checks += [p["S_" + a] - p["ref_" + a] for a in ("mu", "cov")]
                    elif case == "fixed":
                        checks = [p["S_" + a] for a in ("mu", "cov")]
                    elif case == "shuffle":
                        checks = [s["dGX_" + a] for a in ("mu", "zero", "plus")]
                    else:
                        continue
                    sanity[case] = max(
                        sanity[case],
                        float(torch.stack([v.abs().max() for v in checks]).max()),
                    )
        for name, record in rec.items():
            record.save(dest / name, block, 12121)
        print("calibration", b, k, round(time.time() - start, 2), sanity, flush=True)
        del block
    summary = {}
    for n in [64, 128]:
        tr = np.concatenate([e["trace"] for e in w.values()])
        observed = np.concatenate(
            [np.array(e["observed"][str(n)]) for e in w.values()], axis=1
        )
        exact = 2 * tr / n
        summary[str(n)] = {
            "expected": float(exact.mean()),
            "observed": float(observed.mean()),
            "round_se": float(observed.mean(1).std(ddof=1) / np.sqrt(ROUNDS)),
        }
    write_json(dest / "sanity.json", dict(checks=sanity, moments=summary, details=w))
    assert max(sanity.values()) < 1e-9, sanity
    print(summary, flush=True)


if __name__ == "__main__":
    calibrate()
