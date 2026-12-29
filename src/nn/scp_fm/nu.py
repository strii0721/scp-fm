"""Deployable H1 predictor, given a control library and independent decoder controls."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.nn.pop_fm.beta.imputation.state import PopulationCodec
from src.nn.sc_fm.nu_condition import predict
from src.nn.sc_fm.nu_flow import AffineFlow


@dataclass
class Predictor:
    codec: PopulationCodec
    flow: AffineFlow
    genes: np.ndarray
    baseline: np.ndarray
    train: dict
    choices: dict

    @classmethod
    def load(cls, path):
        path = Path(path)
        with np.load(path / "training.npz", allow_pickle=False) as f:
            a = dict(f)
        genes = a.pop("genes")
        baseline = a.pop("baseline")
        return cls(
            PopulationCodec.load(path / "codec.npz"),
            AffineFlow.load(path / "flow.npz"),
            genes,
            baseline,
            a,
            json.loads((path / "choice.json").read_text()),
        )

    def conditions(self, names, style="selected"):
        selection = self.choices[style]
        index = {g: i for i, g in enumerate(self.genes)}
        if not all(g in index for g in names):
            raise ValueError("Target is outside the fixed training gene panel")
        ix = np.array([index[g] for g in names])
        v = predict(
            **self.train,
            query=ix,
            **{k: selection[k] for k in ["style", "kind", "ridge"]},
        )
        return ix, selection["factor"] * v

    def target_prior(self, j):
        return j, self.baseline[j] * self.flow.direct

    def generate(self, source, target, bank, seed=17, method="flow"):
        idx, v = self.conditions([target])
        if len(bank) < len(source):
            raise ValueError("Decoder bank is too small")
        rng = np.random.default_rng(seed)
        init = bank[rng.choice(len(bank), len(source), replace=False)]
        x = self.codec.encode(source)
        endpoint = self.flow.predict(x, v[0], method)
        y = self.codec.decode(endpoint, init, seed, known=self.target_prior(idx[0]))
        return y, x, endpoint
