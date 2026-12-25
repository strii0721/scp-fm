"""Reproduce the five PerturBench c84038b scores and their within-context ranks.

Both "MMD" metrics are GeomLoss SamplesLoss(loss="energy", p=2), including
the self-distance terms. The training kernels are not used for evaluation.
"""

import csv
import os
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

from src.cli.preprocess import exclusive
from src.data.registered import read
from src.preprocess.pop_fm_preprocess import checksum
from src.utils.io import atomic_json_save

COMBINE_SPLITS = False
METRICS = ("mmd_gex", "mmd_pca", "recall_deg", "cos_logfc", "rmse")
SIMILARITY = {"recall_deg", "cos_logfc"}


def pca_fit(x, rows, hvg, device, n_components=100):
    """Leading PCs of the centered HVG test matrix, including its controls.

    Accumulate X'X in double precision without copying the full reference to
    the GPU. The covariance eigensystem gives the same subspace as centered SVD.
    """
    rows = np.sort(rows)
    w = len(hvg)
    total = torch.zeros(w, device=device, dtype=torch.float64)
    gram = torch.zeros((w, w), device=device, dtype=torch.float64)
    for start in range(0, len(rows), 2048):
        indices = rows[start : start + 2048]
        block = torch.from_numpy(x[np.ix_(indices, hvg)]).to(
            device=device, dtype=torch.float64
        )
        total.add_(block.sum(0))
        gram.addmm_(block.T, block)
    center = total / len(rows)
    gram.addr_(total, center, alpha=-1)
    vals, pcs = eigh(
        gram.cpu().numpy() / (len(rows) - 1), subset_by_index=[w - n_components, w - 1]
    )
    if vals[0] <= 0:
        raise ValueError("Insufficient PCA rank")
    return {
        "hvg": hvg,
        "mean": center.cpu().numpy().astype(np.float32),
        "basis": pcs[:, ::-1].copy().astype(np.float32),
        "variance": vals[::-1],
    }


def projection(pop, root, device):
    path = root / f"split_{pop.split}" / "test_pca.npz"
    meta = path.with_suffix(".json")
    with exclusive(path.with_suffix(".lock")):
        if not meta.exists():
            spec = pop.cfg["datasets"][pop.split]
            source = Path(pop.cfg["data"]["directory"]) / (
                spec["name"] + "_processed.h5ad"
            )
            with h5py.File(source) as f:
                var = f["var"]
                if list(var[var.attrs["_index"]].asstr()[:]) != pop.genes:
                    raise ValueError("Incorrect HVG order")
                hvg = np.flatnonzero(var["highly_variable"][:])
            if len(hvg) != 4000:
                raise ValueError("Expected the 4,000 published high-variance genes")
            ids = np.concatenate([*pop.test.values(), *pop.roles["controls"].values()])
            pc = pca_fit(pop.x, ids, hvg, device)
            with path.with_suffix(".tmp").open("wb") as f:
                np.savez(f, **pc)
            os.replace(path.with_suffix(".tmp"), path)
            atomic_json_save(
                {"plan": pop.identity, "rows": len(ids), "sha256": checksum(path)}, meta
            )
        if read(meta)["plan"] != pop.identity or checksum(path) != read(meta)["sha256"]:
            raise ValueError("Wrong test projection")
        with np.load(path) as pc:
            return [
                torch.from_numpy(pc[k]).to(device) for k in ("hvg", "mean", "basis")
            ]


def _mean_distance(left, right):
    # Match GeomLoss' tensorized kernel, including the singleton batch axis
    # and order of the two weighted sums. Each pair uses its own matrix size.
    x, nx, a = left
    y, ny, b = right
    d = torch.bmm(x, y.transpose(1, 2))
    d.mul_(-2).add_(nx.unsqueeze(2)).add_(ny.unsqueeze(1)).clamp_min_(1e-8).sqrt_()
    return (a * torch.bmm(d, b.unsqueeze(2)).squeeze(2)).sum()


@dataclass
class Distribution:
    blocks: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    within: torch.Tensor

    @classmethod
    def build(cls, values, sizes):
        blocks = []
        for x in values.split(sizes):
            z = x.unsqueeze(0)
            blocks.append((z, (z * z).sum(2), z.new_ones((1, len(x))) / len(x)))
        within = torch.stack([_mean_distance(b, b) for b in blocks])
        return cls(blocks, within)


def energy_matrix(pred, ref):
    """Rows are candidate populations, columns are measured perturbations."""
    cross = torch.stack(
        [torch.stack([_mean_distance(a, b) for b in ref.blocks]) for a in pred.blocks]
    )
    values = cross - (0.5 * pred.within[:, None] + 0.5 * ref.within[None, :])
    return values.cpu().numpy()


def describe(x):
    if len(x) < 2:
        raise ValueError("Gene ranking needs at least two observations")
    return torch.var_mean(x.double(), dim=0, correction=1)


def aggregated(x, sizes, control, gene_order):
    """Scanpy t-test_overestim_var uses the perturbed n for both variances."""
    var_c, mean_c = control
    variance, mean = map(
        torch.stack, zip(*(describe(block) for block in x.split(sizes)), strict=True)
    )
    n = torch.tensor(sizes, device=x.device)[:, None]
    t = (mean - mean_c) / ((variance + var_c) / n).sqrt()
    t = t.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).float().cpu().numpy()
    # PerturBench pivots Scanpy's top-gene table on sorted gene names.
    order = np.argsort(np.abs(t[:, gene_order]), axis=1)[:, ::-1][:, :50]
    top = np.zeros(t.shape, dtype=np.float64)
    np.put_along_axis(top, order, 1, axis=1)
    fc = (mean + 0.1).log2() - (mean_c + 0.1).log2()
    return mean.cpu().numpy(), fc.cpu().numpy(), top


def similarities(pred, ref):
    p, fp, tp = pred
    y, fy, ty = ref
    rmse = np.stack([np.sqrt(np.square(y - a).mean(1)) for a in p])
    cos = (fp @ fy.T) / (
        np.linalg.norm(fp, axis=1)[:, None] * np.linalg.norm(fy, axis=1)[None, :]
    )
    return {"rmse": rmse, "cos_logfc": cos, "recall_deg": tp @ ty.T / 50}


def relative_rank(matrix, similarity, rng):
    """As in rank_helper, shuffle ties, then rank predictions for each reference.

    Keep permutations paired by context, metric, and round across model arms.
    """
    size = len(matrix)
    if matrix.shape != (size, size) or not np.isfinite(matrix).all():
        raise ValueError("Incomplete pairwise scores")
    ranks = np.zeros(size)
    for i in range(size):
        index = rng.choice(size, size=size, replace=False)
        if similarity:
            index = index[::-1]
        ordered = index[matrix[index, i].argsort(kind="quicksort")]
        if similarity:
            ordered = ordered[::-1]
        ranks[i] = np.flatnonzero(ordered == i)[0]
    return ranks / max(1, size - 1)


def make_context(blocks, control, pc, gene_order):
    hvg, mean, basis = pc
    sizes = list(map(len, blocks))
    x = torch.cat(blocks, dim=0)
    pca = torch.cat([(b.index_select(1, hvg) - mean) @ basis for b in blocks])
    return (
        Distribution.build(x, sizes),
        Distribution.build(pca, sizes),
        aggregated(x, sizes, control, gene_order),
    )


def compare(pred, ref):
    return {
        "mmd_gex": energy_matrix(pred[0], ref[0]),
        "mmd_pca": energy_matrix(pred[1], ref[1]),
        **similarities(pred[2], ref[2]),
    }


class Evaluator:
    def __init__(self, pop, device):
        self.pop = pop
        self.device = device
        self.gene_order = np.argsort(pop.genes)
        rt = pop.cfg["runtime"]
        root = Path(rt["output_root"]) / rt["exp_name"]
        self.pc = projection(pop, root, device)
        self.projection_hash = read(root / f"split_{pop.split}" / "test_pca.json")[
            "sha256"
        ]
        self.keys = {}
        self.controls = {}
        self.reference = {}
        for label in sorted(pop.test):
            self.keys.setdefault(label.rsplit("::", 1)[0], []).append(label)
        for cov, ids in pop.roles["controls"].items():
            self.controls[cov] = describe(torch.from_numpy(pop.x[ids]).to(device))
        # Use the same calculation with or without device-resident references.
        size = sum(map(len, pop.test.values())) * len(pop.genes) * 4
        self.cache = (
            device.type == "cpu"
            or torch.cuda.mem_get_info(device)[0] > size + 13 * 2**30
        )

    def ref(self, cov, keys):
        if cov in self.reference:
            return self.reference[cov]
        context = make_context(
            [
                torch.from_numpy(self.pop.x[self.pop.test[k]]).to(self.device)
                for k in keys
            ],
            self.controls[cov],
            self.pc,
            self.gene_order,
        )
        if self.cache:
            self.reference[cov] = context
        return context

    def score(self, groups, folder, r):
        rows = []
        if set(groups) != set(self.pop.test):
            raise ValueError("Missing conditions")
        ev = self.pop.cfg["evaluation"]
        with (folder / "pairs.csv").open("w", newline="") as f:
            pairs = csv.writer(f)
            pairs.writerow(["candidate", "reference", *METRICS])
            for c, (cov, keys) in enumerate(self.keys.items()):
                ref = self.ref(cov, keys)
                pred = make_context(
                    [torch.from_numpy(groups[k]).to(self.device) for k in keys],
                    self.controls[cov],
                    self.pc,
                    self.gene_order,
                )
                values = compare(pred, ref)
                del ref, pred
                for j, k in enumerate(keys):
                    if len(self.pop.test[k]) <= self.pop.cells and np.array_equal(
                        groups[k], self.pop.x[self.pop.test[k]]
                    ):
                        for metric in ("mmd_gex", "mmd_pca"):
                            if values[metric][j, j] != 0:
                                raise ValueError(f"Nonzero self-distance: {k} {metric}")
                for i, a in enumerate(keys):
                    for j, b in enumerate(keys):
                        pairs.writerow([a, b, *[values[k][i, j] for k in METRICS]])
                ranks = {}
                for m, k in enumerate(METRICS):
                    key = np.random.SeedSequence(
                        [ev["perturbench_seed"], self.pop.split, r, c, m]
                    ).generate_state(1)[0]
                    ranks[k] = relative_rank(
                        values[k], k in SIMILARITY, np.random.RandomState(key)
                    )
                for i, label in enumerate(keys):
                    row = {
                        "condition": label,
                        "n_eval": len(groups[label]),
                        "n_ref": len(self.pop.test[label]),
                    }
                    for k in METRICS:
                        row[k] = values[k][i, i]
                        row["rank_" + k] = ranks[k][i]
                    rows.append(row)
        with (folder / "results.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        scores = {
            k: float(np.mean([row[k] for row in rows])) for k in list(rows[0])[3:]
        }
        return {"scores": scores, "projection": self.projection_hash}


@torch.inference_mode()
def evaluate(pop, groups, folder, r, arm):
    torch.set_float32_matmul_precision("highest")
    with threadpool_limits(limits=pop.cfg["evaluation"]["threads"]):
        if not hasattr(pop, "_prime_eval"):
            pop._prime_eval = Evaluator(pop, torch.device("cuda:0"))
        return pop._prime_eval.score(groups, folder, r)
