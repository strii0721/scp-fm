"""Blind count prediction and matched inference across panels of different widths.

Before unsealing a test split only the prediction step is allowed. The staged
files contain measured statistics and count hashes for every sample and arm.
Independently sampled held-out responses are read only by the scoring step.
"""

import hashlib
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from src.cli.pop_fm.score_096 import measure, metrics, score, seeds
from src.cli.scp_fm.screens import partition
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.scp_fm.chi import LocalFlow
from src.nn.scp_fm.response import retention

extra = [
    "within",
    "real_within",
    "energy",
    "centered_energy",
    "projected_within",
    "projected_real",
    "target_abs",
    "other_l2",
    "other_cos",
    "other_centered_cos",
    "other_sse",
    "other_signal",
    "local_gram",
    "complexity_w2",
    "norm_sw2",
    "normalized_tail",
]
labels = [
    "control",
    "thin",
    "chi",
    "translation",
    "common",
    "shuffle",
    "no_high",
    "no_shape",
    "mean",
    "control_shape",
]
env = {}


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def file_hash(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rms(a):
    return np.sqrt(np.mean(a * a))


def norm(a):
    return (a - a.mean(0)) / a.std(0).clip(1e-8)


def describe(y, s):
    v = measure(y, s)
    x = expression(pad(y))
    p = (x - s["mean"]) @ s["components"][:10].T
    u = (p - s["loc_mu"]) / s["loc_sd"]
    c = cdist(u, s["loc_centers"]).argmin(1)
    local = np.einsum("nk,ni,nj->kij", np.eye(11)[c], u, u, optimize=True) / len(u)
    return dict(v, local=local, detected=np.sort((y > 0).mean(1)), sha=digest(y))


def aux(a, b):
    u = norm(a["proj"])
    v = norm(b["proj"])
    return np.array(
        [
            np.linalg.norm(a["local"] - b["local"]),
            rms(a["detected"] - b["detected"]),
            rms(u - v),
            abs((abs(u) > 2.5).mean() - (abs(v) > 2.5).mean()),
        ]
    )


def shuffled(n):
    if n < 2:
        raise ValueError("Need two or more conditions for the label control")
    p = np.random.default_rng(13791).permutation(n)
    v = p.copy()
    v[p] = np.roll(p, 1)
    return v


class Experiment:
    def __init__(self, root, idx, genes, arms=labels):
        self.model = LocalFlow.load(root / "model")
        m = self.model
        np.testing.assert_array_equal(m.genes, genes)
        self.idx = idx
        self.names = genes[idx]
        self.ctx = m.prepare(self.names)
        self.order = shuffled(len(idx))
        self.arms = arms
        self.base = m.field.codec.model.baseline
        self.common = m.lift(m.field.mean)[0][: len(self.base)]
        self.rate = np.expm1(
            retention(self.base[idx], "slope", m.field.codec.model.beta)
        ) / np.expm1(self.base[idx]).clip(1e-8)
        self.stats = dict(np.load(root / "statistics.npz"))

    def generate(self, i, source, draw):
        m = self.model
        c, d = self.ctx
        z = m.coordinates(m.encode(source))
        j = m.chart.j + 1
        for k in self.arms:
            if k == "control":
                yield k, source
            elif k == "thin":
                y = source.copy()
                v = self.idx[i]
                y[:, v] = np.random.default_rng(draw).binomial(
                    y[:, v], self.rate[i].clip(0, 1)
                )
                yield k, y
            else:
                h = c[i].copy()
                if k == "shuffle":
                    h = c[self.order[i]]
                elif k == "common":
                    h *= 0
                method = k if k in ("translation", "mean", "flow", "ot") else "pooled"
                y = m.transport(z, (h, d[i]), method)
                if k in ("no_high", "no_shape"):
                    a = m.chart.main if k == "no_high" else j
                    y[a:] = (m.field.mean + h + d[i])[a:]
                elif k == "control_shape":
                    y[j:] = z[j:]
                elif k not in (
                    "chi",
                    "shuffle",
                    "common",
                    "translation",
                    "mean",
                    "flow",
                    "ot",
                ):
                    raise ValueError(k)
                yield k, m.decode(y, draw)


def draw_seed(i, seed, r):
    return int(np.random.SeedSequence([11220, i, seed, r]).generate_state(1)[0])


def source_rows(i, seed, r):
    rng = np.random.default_rng([10013, i, seed, r])
    return rng.choice(len(env["control"]), 128, replace=True)


def target_rows(i, seed, r):
    # Preserve the paired target indexing of EXP_100 without reading training controls.
    rng = np.random.default_rng([10013, i, seed, r])
    rng.choice(len(env["control"]), 128, replace=True)
    rng.choice(env["ntrain"], 128, replace=False)
    return env["edges"][i] + rng.choice(env["sizes"][i], 128, replace=True)


def stage_path(i, seed, r):
    return env["stage"] / f"{i:03}_{seed}_{r}.npz"


def generate(i, seed, r):
    exp = env["exp"]
    ids = source_rows(i, seed, r)
    x = env["control"][ids]
    start = time.perf_counter()
    records = {}
    times = []
    draw = draw_seed(i, seed, r)
    for name, y in exp.generate(i, x, draw):
        elapsed = time.perf_counter() - start
        if name in records or y.shape != x.shape:
            raise ValueError("Incorrect count shape or duplicate prediction")
        records[name] = describe(y, exp.stats)
        times.append(elapsed)
        start = time.perf_counter()
    assert list(records) == list(exp.arms)
    return records, np.asarray(times), ids


def stage_job(job):
    i, seed, r = job
    path = stage_path(*job)
    rec, t, ids = generate(*job)
    exp = env["exp"]
    v = {k: np.stack([a[k] for a in rec.values()]) for k in rec[exp.arms[0]]}
    with path.open("xb") as f:
        np.savez(f, **v, times=t, ids=ids, arms=exp.arms, target=exp.names[i], job=job)
    return path.name, file_hash(path), v["sha"]


def read_stage(i, seed, r):
    path = stage_path(i, seed, r)
    if file_hash(path) != env["manifest"][path.name]:
        raise ValueError("Changed prediction file")
    with np.load(path, allow_pickle=False) as f:
        a = dict(f)
    exp = env["exp"]
    np.testing.assert_array_equal(a.pop("job"), [i, seed, r])
    np.testing.assert_array_equal(a.pop("arms"), exp.arms)
    np.testing.assert_array_equal(a.pop("target"), exp.names[i])
    np.testing.assert_array_equal(a.pop("ids"), source_rows(i, seed, r))
    times = a.pop("times")
    records = {name: {k: v[b] for k, v in a.items()} for b, name in enumerate(exp.arms)}
    return records, times


def response(t, truth, i, exp):
    j = exp.idx[i]
    mask = np.arange(len(truth)) != j

    def cos(a, b):
        return a @ b / (np.linalg.norm(a) * np.linalg.norm(b)).clip(1.0e-10)

    def adj(b):
        return cos((t - b)[mask], (truth - b)[mask])

    e = (t - truth)[mask]
    return np.array(
        [
            abs(t[j] - truth[j]),
            np.linalg.norm(e),
            adj(exp.base),
            adj(exp.common),
            e @ e,
            np.linalg.norm((t - exp.common)[mask]),
        ]
    )


def pair(a, b, ref0, ref1):
    def widths(u, v):
        d = u["proj"] - v["proj"]
        return np.array([rms(d), rms(d - d.mean(0))])

    p = widths(a, b)
    q = widths(ref0, ref1)
    v = (score(a, ref0) + score(b, ref1)) / 2
    en = 2 * v[:2] - p - q
    return np.r_[v, p[0], q[0], en, p[1], q[1], (aux(a, ref0) + aux(b, ref1)) / 2]


variability = ["projected", "centered", "depth", "proportions", "local_gram", "mean"]


def scatter(a, b):
    d = a["proj"] - b["proj"]
    return np.array(
        [
            np.sum(v**2) / 2.0
            for v in [
                d,
                d - d.mean(0),
                np.sort(a["depth"]) - np.sort(b["depth"]),
                a["props"] - b["props"],
                a["local"] - b["local"],
                a["mean"] - b["mean"],
            ]
        ]
    )


def pair_job(job):
    i, seed = job
    exp = env["exp"]
    if env["stage"] is None:
        rows = [generate(i, seed, r)[:2] for r in range(2)]
    else:
        rows = [read_stage(i, seed, r) for r in range(2)]
    (a, t), (b, u) = rows
    p, q = [
        describe(env["cells"][target_rows(i, seed, r)], exp.stats) for r in range(2)
    ]
    result = np.stack([pair(a[k], b[k], p, q) for k in exp.arms])
    means = np.stack([(a[k]["mean"] + b[k]["mean"]) / 2 for k in exp.arms])
    hashes = np.array([[d[k]["sha"] for k in exp.arms] for d in (a, b)])
    dispersion = np.stack([scatter(a[k], b[k]) for k in exp.arms] + [scatter(p, q)])

    # Keep predicted and paired observed marginal statistics at the specified
    # intervention position, including across-seed variation. No new inputs.
    def direct(d):
        return [d[k][exp.idx[i]] for k in ("mean", "var", "zero")]

    margins = np.array(
        [
            [direct(row[k]) for k in exp.arms] + [direct(ref)]
            for row, ref in ((a, p), (b, q))
        ]
    )
    ret = i, seed, result, means, (t + u) / 2, hashes, dispersion, margins
    if getattr(exp, "probabilistic", False):
        from src.evaluation.pop_fm.ensemble import paired_statistic

        groups = np.array_split(np.argsort(exp.base, kind="stable"), 4)
        scores = np.stack(
            [paired_statistic(a[k], b[k], p, q, groups) for k in exp.arms]
        )
        return (*ret, scores)
    return ret


def truth_job(i):
    e = env["edges"]
    x = env["cells"][e[i] : e[i + 1]]
    v = np.zeros(x.shape[1])
    for s in range(0, len(x), 512):
        v += expression(pad(x[s : s + 512])).sum(0, dtype=float)
    return v / len(x)


def jobs(pool, func, items):
    tic = time.perf_counter()
    for b, x in enumerate(pool.imap_unordered(func, items), 1):
        if b % 24 == 0 or b == len(items):
            print(b, "/", len(items), round(time.perf_counter() - tic, 2), flush=True)
        yield x


def run(
    panel,
    root,
    dest,
    role,
    workers,
    arms=labels,
    factory=Experiment,
    mode="validation",
    stage=None,
):
    if role == "test" and mode not in ("stage", "unseal"):
        raise ValueError("Require staggered test prediction")
    if mode not in ("stage", "unseal", "validation") or (stage is None) != (
        mode == "validation"
    ):
        raise ValueError("Inconsistent staging parameters")
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    env.clear()
    control, _, idx, sizes, genes = partition(panel, role)
    exp = factory(root, idx, genes, arms)
    print(panel, role, mode, len(idx), len(arms), flush=True)
    env.update(
        control=control,
        exp=exp,
        sizes=sizes,
        edges=np.r_[0, np.cumsum(sizes, dtype=np.int64)],
        ntrain=len(partition(panel, "train")[0]),
        stage=stage,
    )
    n = len(idx)
    tasks = [(i, seed) for seed in seeds for i in range(n)]
    contract = dict(
        panel=panel, role=role, names=exp.names.tolist(), arms=list(arms), seeds=seeds
    )
    if mode == "stage":
        stage.mkdir(exist_ok=False, parents=True, mode=0o700)
        files = {}
        hashes = {}
        with get_context("fork").Pool(workers) as pool:
            for k, h, counts in jobs(
                pool, stage_job, [(*a, r) for a in tasks for r in range(2)]
            ):
                files[k] = h
                hashes[k] = counts.tolist()
        with (dest / "sealed.json").open("x") as f:
            json.dump(
                dict(contract=contract, files=files, hashes=hashes), f, sort_keys=True
            )
        print("sealed", file_hash(dest / "sealed.json"))
        return
    if mode == "unseal":
        seal = json.loads((dest / "sealed.json").read_text())
        assert contract == seal["contract"] and len(seal["files"]) == 2 * len(tasks)
        env["manifest"] = seal["files"]
    env["cells"] = partition(panel, role, True)[1]
    shape = (n, len(seeds), len(arms))
    values = np.zeros((*shape, 22))
    means = np.zeros((n, len(arms), len(genes)))
    timing = np.zeros(shape)
    dispersion = np.zeros((n, len(seeds), len(arms) + 1, len(variability)))
    digests = np.empty((n, len(seeds), 2, len(arms)), dtype="U64")
    direct = np.empty((n, len(seeds), 2, len(arms) + 1, 3))
    proper = None
    if getattr(exp, "probabilistic", False):
        from src.evaluation.pop_fm.ensemble import paired_labels

        proper = np.empty((*shape, len(paired_labels)))
    with get_context("fork").Pool(workers) as pool:
        for i, seed, v, x, t, h, scatter_value, margins, *added in jobs(
            pool, pair_job, tasks
        ):
            j = seeds.index(seed)
            values[i, j] = v
            means[i] += x / len(seeds)
            timing[i, j] = t
            dispersion[i, j] = scatter_value
            direct[i, j] = margins
            digests[i, j] = h
            if proper is not None:
                proper[i, j] = added[0]
        truth = np.stack(pool.map(truth_job, range(n)))
    d = np.stack(
        [[response(t, truth[i], i, exp) for t in x] for i, x in enumerate(means)]
    )
    a = values.mean(1)
    scores = np.concatenate((a[:, :, :18], d, a[:, :, 18:]), axis=-1)
    assert np.isfinite(scores).all()
    np.savez(
        dest / "evaluation.npz",
        arms=arms,
        names=exp.names,
        idx=idx,
        sizes=sizes,
        scores=scores,
        means=means.astype("f"),
        truth=truth,
        metrics=metrics + extra,
        values=values,
        timing=timing,
        hashes=digests,
        dispersion=dispersion,
        dispersion_arms=[*arms, "truth"],
        dispersion_metrics=variability,
        direct=direct,
        direct_metrics=["mean", "variance", "zero"],
    )
    if proper is not None:
        np.savez(
            dest / "proper.npz",
            values=proper,
            metrics=paired_labels,
            arms=arms,
            seeds=seeds,
            names=exp.names,
        )
    for k, row in zip(arms, scores.mean(0), strict=True):
        print(k, row[[0, 1, 8, 12, 13, 14, 18, 20, 21, 24]].round(6))
    return scores
