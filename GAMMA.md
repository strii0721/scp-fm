# Pop-FM gamma and continuous support recovery

Branch `arch/pop-fm/gamma`. EXP_085 extended the expression dictionary to continuous moments. EXP_086 used multiple tags. EXP_087 added distance features without changing the EXP_086 decoder. EXP_088 retested it and EXP_089 rescaled the fields. The validated scope is a population of 128 cells and 6,836 genes in EXP_002 order, normalized to 10,000 before log1p and restriction to shared genes. The model requires NumPy. No learned checkpoint is needed for the codec. The field scaler below is fitted on training data only.

## Minimal usage

Run from this worktree. Supply an array X in the registered input order. The sibling main repository stores the fitted scales. On a new training set, use FieldScaler.fit(model, training_populations) and keep that scaler fixed.

```python
import json
from pathlib import Path
import numpy as np
from src.nn.pop_fm.gamma.geometry import GeometricMoments
from src.nn.pop_fm.gamma.geometry.scaling import FieldScaler

model = GeometricMoments()
path = Path("../scp-fm/outputs/exp_089/scales.json")
scaler = FieldScaler(**json.loads(path.read_text()))
assert tuple(scaler.offsets) == FieldScaler.boundaries(model)

def encode(X):
    packed = model.encode(X)
    return scaler.transform(model.flat(packed))

def decode(u, n=128, seed=17):
    packed = model.unpack(scaler.transform(u, inverse=True))
    return model.sample(packed, n, np.random.default_rng(seed))

# u = encode(X)
# cells = decode(u)
# d = scaler.distance(u, encode(Y))
```

The coordinates used by EXP_087 are z = model.flat(packed). The scaled representation u = z / s supports a fixed linear change of variables. For retrieval, scaler.distance(u, v) computes the norm of s times the difference. A standard Euclidean distance on u gave 31.33% recall, compared with 83.15% after restoring the metric. Field scaling changes the weighting of a squared velocity loss. No velocity field has been trained here.

A packed sample uses 3,139,080 bytes. An unpacked float32 endpoint uses 5,750,432 bytes including geometric fields. The decoded support is capped at 128 atoms. Inputs with more distinct atoms, badly conditioned moment matrices, and arbitrary predicted endpoints are outside the validated recovery regime. Sample size on output can be changed independently. The support decoder uses only the multi-tag fields from EXP_086. No label, source cell index, or input expression matrix is passed to it.

## Reproduction

The runner layout assumes sibling worktrees and the main project's uv environment in ../scp-fm/.venv on the compute host. The registered EXP_002 input caches reside on /sketch. Each entry below is run on its own exp/pop-fm/NNN branch. The commit IDs identify the code actually executed before later maintenance.

| Study | Pinned commit | Entry point |
| --- | --- | --- |
| 084 historical frozen readout | aacb066 | tasks/exp_084.sh |
| 085 real-valued single tag | f8aa204, d0ff3ad | tasks/exp_085.sh then tasks/exp_085.sh geometry |
| 086 multi-tag recovery | a9c09a8, d1ac2f4, d3391eb | tasks/exp_086.sh then geometry and audit as separate arguments |
| 087 geometry | 72e6237, 190e7f4, b41840c | tasks/exp_087.sh then geometry and stress as separate arguments |
| 088 repeatability | a3e5ed1 | tasks/exp_088.sh |
| 089 field scaling | eceb03e, 8365bcd | tasks/exp_089.sh then tasks/exp_089.sh roundtrip |

Use an empty output namespace for a fresh run. Some geometry jobs reuse completed per-round files. The historical EXP_082 weights and references, original EXP_002 refine thresholds and output trees for 086 and 087 are required by downstream audits. The runs cover the same 71 test conditions. The 100 repetitions measure sampling uncertainty only.

From this branch, run the following offline checks with NumPy and pytest installed.

```bash
python -m pytest -q tests/test_gamma_continuous.py tests/test_gamma_multitag.py tests/test_gamma_geometry.py tests/test_gamma_scaling.py
python scripts/verify_pop_fm_089.py
(cd ../scp-fm && sha256sum --quiet -c outputs/exp_089/cluster-files.sha256)
```

The verifier checks the retrieved arrays, per-condition ordering, thresholds, held-out reference controls and repeated outcomes. The study records under Pop-FM/experiments/ in the research workspace document how selection, geometry, sensitivity and generation were assessed.
