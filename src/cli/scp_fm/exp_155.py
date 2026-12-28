"""Select transport condition profiles before observing validation outputs."""

import hashlib
import json

import numpy as np

from src.cli.pop_fm import kolf
from src.cli.scp_fm.exp_143 import out as previous
from src.cli.scp_fm.exp_143 import root
from src.cli.scp_fm.exp_149 import centers
from src.cli.scp_fm.exp_154 import out as external
from src.cli.scp_fm.screens import partition
from src.nn.sc_fm.nu_covariance import robust_weights
from src.nn.sc_fm.transfer import (
    descriptors,
    fit_weights,
    moments,
    objective,
    operators,
    prepare_grams,
)
from src.nn.scp_fm.phi import directions
from src.nn.scp_fm.psi import AllocatedFlow

out = external.parent / "exp_155"
data = ["Replogle_22_RPE1", "Nadig_24_Jurkat", "Replogle_22_K562_essential", "KOLF_aux"]
labels = [
    "common",
    "psi",
    "trio",
    "aux",
    "all",
    "abundance",
    "stack",
    "without_aux",
    "by_block",
]
panels = ["H1", *kolf.panels]


def features(panel, m, query):
    b = m.field.codec.model
    idx = np.r_[b.train["idx"], query]
    if len(np.unique(idx)) != len(idx):
        raise ValueError("Query overlaps training set")
    if panel == "H1":
        lookup = {v: k for k, v in kolf.h1()[1].items()}
        gene_ids = np.asarray([lookup[m.genes[i]] for i in idx])
    else:
        a = np.load(kolf.out / panel / "panel.npz")
        np.testing.assert_array_equal(a["genes"], m.genes)
        gene_ids = a["ensembl"][idx]
    banks = []
    for name in data:
        a = np.load(external / (name + ".npz"))
        pos = np.searchsorted(a["query"], gene_ids)
        np.testing.assert_array_equal(a["query"][pos], gene_ids)
        banks.append(
            dict(
                values=a["values"][..., pos],
                reliability=a["reliability"][:, pos],
                usable=a["usable"][pos],
            )
        )
    mean = b.baseline[idx]
    sd = b.codec.noise[idx]
    abundance = np.column_stack(
        [
            np.ones(len(mean)),
            mean,
            np.log1p(20 * mean),
            sd * 30,
            np.exp(-3 * mean),
            np.log1p(mean / sd.clip(1.0e-6)),
        ]
    )
    gram, available = descriptors(banks, abundance)
    return prepare_grams(gram), b.train["profiles"][:, idx], available, gene_ids


def responses(m, train):
    model = m.field.codec.model
    idx = model.train["idx"]
    direct = train["full"][np.arange(len(idx)), 0, idx]
    y = centers(m, train).astype(float)
    y += (
        directions(m.field.codec, idx)
        * (model.baseline[idx] - direct)[:, None]
        * m.field.scale
    )
    np.testing.assert_allclose(train["weights"] @ y, m.field.mean, atol=1.0e-5)
    np.testing.assert_allclose((y - y.mean(0)) @ m.field.basis, m.field.y, atol=1.0e-5)
    return y


def combinations(m, y, gram, profiles):
    coef = []
    eigen = m.field.basis
    n = len(y)
    projected = y @ eigen
    total = []
    for seed in [15501, 15502, 15503]:
        ids = np.random.default_rng(seed).permutation(n)
        delta = np.empty_like(y)
        count = np.zeros(n, int)
        score = None
        for hold in np.array_split(ids, 5):
            keep = np.setdiff1d(ids, hold)
            keys, op = operators(gram, profiles, keep, hold)
            if score is None:
                score = np.zeros((len(op), n, projected.shape[1]))
            score[:, hold] = op @ projected[keep]
            w = robust_weights(y[keep, m.chart.start : m.chart.j])
            delta[hold] = y[hold] - w @ y[keep]
            count[hold] += 1
        assert np.all(count == 1)
        coef.append(score)
        total.append(delta)
    parts = m.chart.sections
    summary = moments(np.stack(coef, axis=1), np.stack(total), eigen, parts)
    keep = np.array(
        [i for i, k in enumerate(keys) if not k.startswith(("aux_", "all_"))]
    )
    joint = fit_weights(summary.mean(0))
    clean = fit_weights(summary.mean(0), keep)
    each = np.stack([fit_weights(b) for b in summary])

    def unit(key):
        v = np.zeros(len(keys))
        v[keys.index(key)] = 0.5
        return v

    items = {
        "common": np.zeros(len(keys)),
        "psi": unit("profile"),
        "trio": unit("trio_adjusted_linear_3"),
        "aux": unit("aux_adjusted_linear_3"),
        "all": unit("all_adjusted_linear_3"),
        "abundance": unit("control_linear_3"),
        "stack": joint,
        "without_aux": clean,
    }
    result = np.stack(
        [np.tile(items[k], (len(parts), 1)) if k in items else each for k in labels]
    )
    val = np.array(
        [[objective(b, w) for b, w in zip(summary, res, strict=True)] for res in result]
    )
    return keys, result, summary, val


def predict(m, gram, profiles, weights, keys):
    n = len(m.field.y)
    names, a = operators(
        gram, profiles, np.arange(n), np.arange(n, len(gram[next(iter(gram))]))
    )
    assert keys == names
    v = a @ m.field.y
    result = np.empty((len(weights), v.shape[1], m.width))
    for j, s in enumerate(m.chart.sections):
        result[..., s] = (weights[:, j] @ v.reshape(len(v), -1)).reshape(
            len(weights), *v.shape[1:]
        ) @ m.field.basis[s].T
    return result


def run(panel):
    model = AllocatedFlow.load(previous / panel / "psi")
    query = partition(panel, "validation")[2]
    gram, profiles, coverage, ens = features(panel, model, query)
    y = responses(model, np.load(root / panel / "training.npz"))
    keys, w, s, loss = combinations(model, y, gram, profiles)
    drift = predict(model, gram, profiles, w, keys)
    c, d = model.prepare(model.genes[query])
    np.testing.assert_allclose(drift[labels.index("psi")], c, atol=2.0e-7)
    drift[labels.index("psi")] = c
    dest = out / panel
    dest.mkdir(parents=True, exist_ok=True)
    np.savez(
        dest / "condition.npz",
        keys=keys,
        weights=w,
        criteria=s,
        loss=loss,
        arms=labels,
        indirect=drift,
        direct=d,
        names=model.genes[query],
        ensembl=ens,
        available=coverage,
    )
    print(
        panel, "fit", loss.mean(1).round(5), "coverage", coverage[-len(query) :].sum(0)
    )
    return dict(
        digest=hashlib.sha256((dest / "condition.npz").read_bytes()).hexdigest(),
        train=len(y),
        queries=len(query),
        stack={
            k: float(a)
            for k, a in zip(keys, w[labels.index("stack"), 0], strict=True)
            if a > 0.0001
        },
    )


if __name__ == "__main__":
    assert (external / "audit.json").exists()
    out.mkdir(exist_ok=True, parents=True)
    freeze = {panel: run(panel) for panel in panels}
    (out / "freeze.json").write_text(json.dumps(freeze, indent=2))
    print(freeze)
