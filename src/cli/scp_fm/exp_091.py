"""Matched low-dimensional conditional population flows. Test responses are not loaded here."""

import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from src.nn.pop_fm.beta.template import project

G = 6836
cfg = yaml.safe_load(Path("configs/experiments/exp_091.yaml").read_text())
home = Path("../scp-fm/outputs")
out = home / "exp_091"


def source(k, i):
    return home / "exp_090" / f"{k}_{i}.npz"


def build():
    ctrl = [dict(np.load(source("control", i))) for i in range(3)]
    assert all(
        np.array_equal(c["targets"], ctrl[0]["targets"])
        and np.array_equal(c["genes"], ctrl[0]["genes"])
        for c in ctrl
    )
    base = np.stack([c["base"] for c in ctrl])
    controls = np.stack([c["control_samples"] for c in ctrl])
    all_features = np.hstack([c["features"] for c in ctrl])
    data = {}
    for role in ("fit", "validation", "test"):
        rows = []
        lines = []
        names = []
        indices = []
        ids = []
        for i in range(3):
            with np.load(source(role, i)) as f:
                t = f["target_idx"]
                assert np.array_equal(ctrl[i]["targets"][t], f["names"])
                names.extend(f["names"])
                indices.extend(ctrl[i]["index"][t])
                ids.extend(t)
                lines.extend([i] * len(t))
                if role != "test":
                    rows.append(f["z"])
        data[role] = dict(
            line=np.array(lines),
            names=np.array(names),
            idx=np.array(indices),
            id=np.array(ids),
        )
        if rows:
            data[role]["z"] = np.concatenate(rows)
    a, v, t = data.values()
    assert [len(u["line"]) for u in [a, v, t]] == [1739, 187, 71]
    assert not (
        set(a["id"]) & set(t["id"])
        or set(v["id"]) & set(t["id"])
        or set(v["id"]) & set(a["id"])
    )
    train = all_features[np.unique(a["id"])]
    features = ((all_features - train.mean(0)) / train.std(0).clip(0.02)).clip(-5, 5)
    for d in data.values():
        d["cond"] = np.concatenate(
            [features[d["id"]], np.eye(3, dtype="f")[d["line"]] * 6], axis=1
        )
        d["coverage"] = (all_features[d["id"], 204::205] > 0).sum(1)
        d["observed"] = all_features[d["id"], d["line"] * 205 + 204] > 0
    ratio = np.empty((3, 3), "f")
    for i in range(3):
        ok = np.flatnonzero((a["line"] == i) & (a["idx"] >= 0))
        for j in range(3):
            g = a["idx"][ok] + j * G
            x = base[i, g]
            y = a["z"][ok, 0, g]
            ratio[i, j] = np.clip((x @ y) / (x @ x + 1e-8), 0, 1)

    def apply(z, d):
        z = z.copy()
        k = np.flatnonzero(d["idx"] >= 0)
        for j in range(3):
            g = d["idx"][k] + j * G
            z[k, g] = base[d["line"][k], g] * ratio[d["line"][k], j]
        return project(z).astype("f")

    avg = np.stack([a["z"][a["line"] == i, 0].mean(0) for i in range(3)])
    for d in [a, v, t]:
        d["simple"] = apply(avg[d["line"]], d)
    # Keep the conditional target readout separate from the learned effects.
    train_z = a["z"].copy()
    for j in range(3):
        k = np.flatnonzero(a["idx"] >= 0)
        g = a["idx"][k] + j * G
        train_z[k, :, g] = avg[a["line"][k], g][:, None]

    def basis(kind):
        width = G if kind == "mean" else 3 * G + 2
        delta = train_z[:, :, :width] - base[a["line"], None, :width]
        template = avg[:, :width] - base[:, :width]
        residual = delta[:, 0] - template[a["line"]]
        scales = np.ones(width, "f")
        for j in range(0, width, G):
            scales[j : j + G] = np.sqrt(np.mean(residual[:, j : j + G] ** 2)).clip(1e-5)
        y = residual / scales
        mat = torch.from_numpy(y)
        torch.manual_seed(9100)
        _, _, q = torch.pca_lowrank(
            mat, q=(272 if kind == "joint" else 80), center=False, niter=5
        )
        b = q.numpy()
        train_coords = delta @ (b / scales[:, None])
        std = train_coords[:, 0].std(0).clip(1e-3)
        inv = b.T * scales
        control = (controls[:, :, :width] - base[:, None, :width]) @ (
            b / scales[:, None]
        )
        prior = template @ (b / scales[:, None])
        return (
            train_coords / std,
            control / std,
            inv * std[:, None],
            prior / std,
            b / (scales[:, None] * std),
        )

    return data, base, avg, ratio, apply, basis


class Velocity(nn.Module):
    def __init__(self, dim, features, reg):
        super().__init__()
        self.reg = reg
        self.condition = nn.Sequential(
            nn.Linear(features, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(96, 96),
        )
        self.body = nn.Sequential(
            nn.Linear(96 + dim + 3, 160),
            nn.SiLU(),
            nn.Linear(160, 160),
            nn.SiLU(),
            nn.Linear(160, dim),
        )

    def forward(self, x, t, c):
        if self.reg:
            x, t = x * 0, t * 0
        return self.body(torch.cat([x, t, t**2, t * (1 - t), c], 1))


@torch.no_grad()
def predict(net, d, ctl, prior, steps):
    net.eval()
    n = cfg["draws"]
    z = ctl[d["line"], :n].flatten(0, 1)
    c = net.condition(torch.from_numpy(d["cond"])).repeat_interleave(n, 0)
    t = z[:, :1].new_zeros((len(z), 1))
    if net.reg:
        return net(z, t, c).view(-1, n, z.shape[1])
    for j in range(steps):
        v = net(z, t + j / steps, c)
        z = z + net(z + v / (2 * steps), t + (j + 0.5) / steps, c) / steps
    return z.view(-1, n, z.shape[1])


def main():
    out.mkdir(exist_ok=True, parents=True)
    data, base, avg, ratio, apply, basis = build()
    a, v, t = data.values()
    for role, d in data.items():
        print(
            role,
            len(d["line"]),
            "target",
            sum(d["idx"] >= 0),
            "any feature",
            sum(d["coverage"] > 0),
            "same line",
            sum(d["observed"]),
        )
        np.savez(
            out / f"{role}.npz",
            **{
                k: d[k]
                for k in (
                    "line",
                    "idx",
                    "id",
                    "names",
                    "coverage",
                    "observed",
                    "simple",
                    "cond",
                )
            },
            base=base,
            average=avg,
            ratio=ratio,
        )
    print("direct ratios", ratio)
    c = torch.from_numpy(a["cond"])
    lines = torch.from_numpy(a["line"])
    for kind in ["mean", "joint"]:
        coords, ctl, inv, prior, enc = basis(kind)
        np.savez(out / f"basis_{kind}.npz", enc=enc, inv=inv, prior=prior, ctl=ctl)
        for arm in cfg["arms"]:
            if arm.startswith("mean") != (kind == "mean"):
                continue
            dim = int("".join(k for k in arm if k.isdigit()))
            reg = arm.startswith("reg")
            p = prior[:, :dim]
            end = torch.from_numpy(coords[:, 1:, :dim])
            start = torch.from_numpy(ctl[:, :, :dim])

            def decode(z, d, dim=dim, p=p, inv=inv, kind=kind):
                y = avg[d["line"]].copy()
                y[:, : inv.shape[1]] += (z - p[d["line"]]) @ inv[:dim]
                return apply(y, d)

            for seed in cfg["seeds"]:
                torch.manual_seed(seed)
                net = Velocity(dim, c.shape[1], reg)
                opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.02)
                best = np.inf
                hist = []
                stamp = time.monotonic()
                for it in range(1, cfg["train_steps"] + 1):
                    net.train()
                    batch = cfg["batch"]
                    ix = torch.randint(len(lines), (batch,))
                    x0 = start[lines[ix], torch.randint(start.shape[1], (batch,))]
                    x1 = end[ix, torch.randint(end.shape[1], (batch,))]
                    timepoint = torch.rand(batch, 1)
                    pred = net(
                        torch.lerp(x0, x1, timepoint), timepoint, net.condition(c[ix])
                    )
                    loss = (pred - (x1 if reg else x1 - x0)).square().mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
                    opt.step()
                    if it % cfg["validation_interval"] == 0:
                        z = predict(net, v, start, p, cfg["flow_steps"]).mean(1).numpy()
                        diff = (decode(z, v)[:, :G] - v["z"][:, 0, :G]) ** 2
                        ok = np.flatnonzero(v["idx"] >= 0)
                        diff[ok, v["idx"][ok]] = 0
                        score = float(
                            np.mean([diff[v["line"] == i].mean() for i in range(3)])
                        )
                        hist.append([it, score])
                        if score < best:
                            best = score
                            state = {k: r.clone() for k, r in net.state_dict().items()}
                            step = it
                net.load_state_dict(state)
                elapsed = time.monotonic() - stamp
                print(
                    arm,
                    seed,
                    "best",
                    step,
                    best,
                    "params",
                    sum(x.numel() for x in net.parameters()),
                    "seconds",
                    round(elapsed, 1),
                )
                torch.save(
                    dict(
                        weights=state,
                        history=hist,
                        seed=seed,
                        dim=dim,
                        step=step,
                        elapsed=elapsed,
                    ),
                    out / f"{arm}_{seed}.pt",
                )
                for name, d in [("validation", v), ("test", t)]:
                    draws = predict(net, d, start, p, cfg["flow_steps"]).numpy()
                    y = decode(draws.mean(1), d)
                    np.savez(out / f"{arm}_{seed}_{name}.npz", draws=draws, pred=y)
    print("Finished")


if __name__ == "__main__":
    main()
