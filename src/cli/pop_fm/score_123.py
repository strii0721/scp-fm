"""Pair the grouped measurements with a 595-field covariance readout."""

import json
from dataclasses import replace

from src.cli.pop_fm.exp_107 import spec
from src.cli.pop_fm.exp_123 import out
from src.cli.pop_fm.score_118 import fit_inputs
from src.cli.pop_fm.score_121 import evaluate
from src.nn.pop_fm.beta.sparse.adaptive import Adaptive
from src.nn.pop_fm.beta.sparse.covariance import Cross


def main():
    names = fit_inputs("validation")
    t = spec["tau"]
    b = t.model.codec
    methods = {"tau": b, "tau_12": b}
    c = Cross.load(out.parent / "exp_122/ordered12.npz")
    for item in json.loads((out / "choice.json").read_text()).values():
        k = item["key"]
        methods[k] = Adaptive.load(out / f"{k}.npz", b.ref)
        assert methods[k].width + 256 - 1225 + c.size == item["width"]
    m = methods["96_3072_16_16"]
    methods["no_extra"] = replace(m, extra=m.extra[:, :0])
    methods["one_peak"] = replace(m, strategy="peak")
    spec.update(methods=methods, reduce=c)
    evaluate(names, methods, out)


if __name__ == "__main__":
    main()
