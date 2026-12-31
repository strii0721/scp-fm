"""Isolated interfaces: fitted parameters, observed code and exogenous draws."""

from collections import Counter
import json

import torch
from .data import BASE, P, SEEDS, sha


class Codec:
    def __init__(self, exp, seed):
        assert seed in SEEDS
        self.exp = exp
        self.seed = seed
        self.audit = Counter()
        self.audit["requests"] = 0
        self.audit["failures"] = 0
        self.extra = {}
        self.out = BASE / "outputs" / f"exp_{exp}" / f"seed{seed}"
        self.out.mkdir(exist_ok=True, parents=True)
        if exp in (271, 272):
            fit = json.loads((self.out / "fit.json").read_text())
            assert (
                sha(self.out / "model.pt") == fit["weight_hash"] and fit["seed"] == seed
            )
            state = torch.load(
                self.out / "model.pt", map_location="cuda", weights_only=True
            )
            self.extra["model_hash"] = fit["weight_hash"]
        if exp == 271:
            from src.nn.pop_fm.alpha.conditional_nb import ConditionalNB

            self.model = ConditionalNB(P).cuda().eval()
            self.model.load_state_dict(state, strict=True)
            self.depth = "external_pre_truncation"
        elif exp == 272:
            from src.nn.pop_fm.beta.population_counts import CompactCounts

            self.model = CompactCounts(state)
            self.depth = "encoded_histogram"
        elif exp == 273:
            from src.nn.pop_fm.gamma.count_moments import CountMoments

            self.model = CountMoments(P, seed).cuda()
            self.depth = "recovered_support"
        elif exp == 274:
            from src.nn.pop_fm.delta.count_diagnostic import continuous

            self.continuous = continuous
            self.depth = "privileged_diagnostic"
        else:
            raise ValueError(exp)

    def encode(self, x):
        if self.exp == 274:
            return self.continuous(x)
        return self.model.encode(x)

    def _output(self, y, n, batch):
        if y.shape != (batch, n, P):
            raise ValueError("Bad shape")
        bad = (~torch.isfinite(y)).flatten(1).any(1) | (y < 0).flatten(1).any(1)
        if y.is_floating_point():
            bad = bad | (y != y.round()).flatten(1).any(1)
        bad = bad | (y.sum(-1) <= 0).any(1)
        if bad.any():
            raise ValueError(f"Invalid count matrix in {int(bad.sum())} batches")

    def extrema(self, key, x, fn=max):
        x = float(x)
        self.extra[key] = fn(self.extra.get(key, x), x)

    def decode(self, p, n, seed, depth=None, source_for_delta=None):
        """Only the separately labelled control can access the withheld allocation."""
        self.audit["requests"] += len(p)
        try:
            if self.exp != 274 and source_for_delta is not None:
                raise ValueError("Inputs are unavailable to formal decoders")
            if self.exp == 271:
                y, mean, logp = self.model.decode(p, n, seed, depth, audit=True)
                rel = (mean / depth.double() - 1).abs().max()
                self.extrema("max_pre_relative_error", rel)
                self.extrema("max_log_pzero", logp.max())
                if rel > 1e-5 or not (logp < 0).all():
                    raise ValueError("Depth contract mismatch")
            elif self.exp == 272:
                y, rep = self.model.decode(p, n, seed, audit=True)
                self.audit["exchange_accepted"] += int(rep[:, 2].sum())
                self.audit["improved_populations"] += int((rep[:, 1] < rep[:, 0]).sum())
                self.extrema("max_exchange_increase", (rep[:, 1] - rep[:, 0]).max())
            elif self.exp == 273:
                y, ranks, condition, residual = self.model.decode(
                    p, n, seed, audit=True
                )
                self.extrema("min_rank", ranks.min(), min)
                self.extrema("max_condition", condition.max())
                self.extrema("max_integer_residual", residual.max())
            elif self.exp == 274:
                if source_for_delta is None:
                    raise ValueError("Delta requires additional allocation bits")
                from src.nn.pop_fm.delta.count_diagnostic import canonical, diagnostic

                canon = torch.stack([canonical(x) for x in source_for_delta])
                if not torch.equal(self.encode(canon), p):
                    raise ValueError("Mismatched marginal code")
                y, positive = diagnostic(canon, n, seed)
                self.audit["verified_exact"] += len(p)
                self.audit["record_positive_values"] += positive
                self.audit["record_bits"] += len(p) * (canon.shape[1] - 1) * P
            self._output(y, n, len(p))
        except Exception:
            self.audit["failures"] += len(p)
            raise
        return y

    def trace(self):
        return dict(
            self.audit, **self.extra, depth=self.depth, formal_interface=self.exp != 274
        )
