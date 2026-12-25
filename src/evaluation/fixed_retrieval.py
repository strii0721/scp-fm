"""Retrieval on matched query/candidate prefixes from the archived split."""

import numpy as np
import torch

from src.evaluation.latent_report import permutation_test
from src.evaluation.pop_diagnosis import save_rows
from src.evaluation.pop_latent import nearest_weights
from src.utils.io import atomic_json_save


def prefix_codes(model, x, sizes):
    """Vectorize identical per-cell interval features before prefix averaging."""
    expert = model.experts[0]
    if any(m is not expert for m in model.experts):
        raise ValueError("Expected shared group tables")
    b, n, g = x.shape
    if min(sizes) < 1 or max(sizes) > n:
        raise ValueError("Unavailable retrieval size")
    f = (x - model.loc) @ model.v
    group = torch.bucketize(torch.linalg.vector_norm(f, dim=2), model.cuts)
    extended = torch.cat((torch.ones_like(f[:, :, :1]), f), 2).double()
    c = expert.marginal.centers
    k = c.shape[1]
    num = len(model.experts)
    val = x.permute(2, 0, 1).reshape(g, b * n).contiguous()
    local = torch.searchsorted((c[:, 1:] + c[:, :-1]) / 2, val)
    weight = (val > 0).to(x)
    offset = weight * (val / c.gather(1, local) - 1)
    idx = local.reshape(g, b, n) + k * group
    result = {}
    for count in sizes:
        pieces = []
        for z in [weight, offset]:
            a = x.new_zeros((g, b, num * k))
            a.scatter_add_(2, idx[:, :, :count], z.reshape(g, b, n)[:, :, :count])
            pieces.append(a.reshape(g, b, num, k).permute(1, 2, 0, 3))
        m = torch.stack(pieces, dim=-1) / count
        y = extended[:, :count]
        joints = []
        for i in range(num):
            active = (group[:, :count] == i).unsqueeze(2)
            gram = (y.transpose(1, 2) @ (y * active)) / count
            joints.append(gram[:, expert.a, expert.b].float())
        joint = torch.stack(joints, 1)
        result[count] = torch.cat([m.flatten(1), joint.flatten(1)], 1)
    return result


def distances(codes):
    x, y = codes.double().chunk(2)
    return (
        torch.cdist(x, y, compute_mode="donot_use_mm_for_euclid_dist")
        .square()
        .cpu()
        .numpy()
    )


def evaluate(cfg, data, models, li, home, device):
    spec = cfg["audit"]
    sizes = spec["sizes"]
    ids = np.stack([data.pairs[t] for t in data.labels], axis=1)
    model = models["iid"]
    if ids.shape != (2, len(data.labels), spec["rounds"], max(sizes)):
        raise ValueError("Expected paired draws")
    d = []
    for r in range(spec["rounds"]):
        input_ids = ids[:, :, r].reshape(-1, max(sizes))
        parts = []
        for at in range(0, len(input_ids), spec["batch"]):
            x = torch.as_tensor(
                data.x[input_ids[at : at + spec["batch"]]], device=device
            )
            block = prefix_codes(model, x, sizes)
            if r == 0 and at == 0:
                for k in sizes:
                    a, b = model.encode(x[0, :k])
                    expected = torch.cat((a.flatten(), b.flatten()))
                    torch.testing.assert_close(
                        block[k][0], expected, atol=2.0e-5, rtol=1.0e-4
                    )
            parts.append(block)
        d.append([distances(torch.cat([a[k] for a in parts])) for k in sizes])
        if (r + 1) % 10 == 0:
            print(data.name, r + 1, flush=True)
    file = home / "distances.npz"
    np.savez_compressed(file, targets=data.labels, sizes=sizes, distances=np.stack(d))
    return [file]


def summarize(blocks, repeats, seed):
    rng = np.random.default_rng([seed, 47])
    matched = []
    bootstrap = []
    random = []
    for weights in blocks.values():
        k = len(weights)
        if weights.shape != (k, k) or not np.allclose(weights.sum(1), 1):
            raise ValueError("Invalid retrieval")
        gen = weights.diagonal()
        matched.append(gen.mean())
        random.append(1.0 / k)
        bootstrap.append(gen[rng.integers(k, size=(repeats, k))].mean(1) - 1.0 / k)
    lo, hi = np.quantile(np.mean(bootstrap, 0), [0.025, 0.975])
    return {
        "recall": float(np.mean(matched)),
        "random": float(np.mean(random)),
        "lo": float(lo),
        "hi": float(hi),
    }


def report(cfg, names, home, tau):
    spec = cfg["audit"]
    seed = cfg["evaluation"]["seed"]
    groups = {k: {} for k in spec["sizes"]}
    for i, line in enumerate(names):
        with np.load(home / line / "distances.npz", allow_pickle=False) as f:
            np.testing.assert_array_equal(f["sizes"], spec["sizes"])
            n = cfg["dataset"]["conditions"][i]
            if len(set(f["targets"])) != n or f["distances"].shape != (
                spec["rounds"],
                len(groups),
                n,
                n,
            ):
                raise ValueError("Wrong distances")
            weights = nearest_weights(f["distances"]).mean(0)
        for k, w in zip(groups, weights, strict=True):
            groups[k][(0, line)] = w
    rows = []
    tested = cfg["dataset"]["cells"]
    test, null = permutation_test(groups[tested], spec["permutations"], [seed, 31])
    for size, blocks in groups.items():
        summary = summarize(blocks, spec["bootstrap"], seed)
        if size == tested:
            np.testing.assert_allclose(summary["recall"], test["observed"])
        rows.append(
            dict(cells=size, **summary, p=test["p"] if size == tested else None)
        )
    save_rows(home / "scores.csv", rows)
    np.savez_compressed(home / "permutations.npz", recall=null)
    atomic_json_save({"scores": rows, "test": test}, home / "results.json")
    print(rows)
