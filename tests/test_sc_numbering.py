"""Check replay of the two historical runs without relaxing config or checkpoint checks."""

import pytest

from src.cli.sc_fm.runner import archived_spec, checked_job, job_stamp
from src.review.epsilon.shared import save, sha


@pytest.mark.parametrize("old, new", [("exp_001", "exp_080"), ("exp_002", "exp_081")])
def test_global_numbers_keep_archived_job_ids(tmp_path, old, new):
    root = tmp_path / new
    current = {
        "runtime": {"exp_name": new, "output_root": "outputs", "log_root": "logs"},
        "cells": 500,
    }
    assert archived_spec(root, current) is None
    original = {
        "runtime": {
            "exp_name": old,
            "output_root": "outputs/sc_fm",
            "log_root": "logs/sc_fm",
        },
        "cells": 500,
    }
    revision = "training-revision"
    save(root / "config.json", {"config": current, "revision": revision})
    save(root / "provenance/config.json", {"config": original, "revision": revision})
    dest = root / "split_1/seed_17"
    save(dest / "prediction.json", [2])
    save(
        dest / "done.json",
        {
            "split": 1,
            "seed": 17,
            "run_id": job_stamp(original, 1, 17, commit=revision),
            "revision": revision,
            "files": {"prediction.json": sha(dest / "prediction.json")},
        },
    )
    assert checked_job(root, current, 1, 17)["revision"] == revision
    with pytest.raises(ValueError, match="Archive does not match"):
        checked_job(root, {**current, "cells": 400}, 1, 17)
    save(dest / "prediction.json", [1])
    with pytest.raises(ValueError, match="Changed experiment"):
        checked_job(root, current, 1, 17)
