"""Condition-level regression on the same training control features as SC-FM."""

import numpy as np

from src.data.scp_fm.epsilon_cellflow import target_ids
from src.evaluation.sc_fm.means import r2_scores


def design(names, symbols, features):
    # Add in float64 to preserve linear dependencies between singles and doubles.
    ids = target_ids(names, symbols, "cpu").numpy()
    mask = ids >= 0
    values = features.astype("f8")[np.maximum(ids, 0)] * mask[..., None]
    return np.column_stack((values.sum(1), mask.sum(1)))


def fit_responses(x, y, x_valid, valid_response, control):
    """Return minimum-norm OLS and ridge fit; validation selects a positive penalty."""
    mx, my = x.mean(0), y.mean(0)
    center = x - mx
    u, s, vt = np.linalg.svd(center, full_matrices=False)
    keep = s > np.finfo(np.float64).eps * max(x.shape) * s[0]
    if not keep.any():
        raise ValueError("No variation in the training descriptors")
    u, s, vt = u[:, keep], s[keep], vt[keep]
    right = u.T @ (y - my)
    left = (x_valid - mx) @ vt.T

    def validation(alpha):
        fitted = (left * (s / (s * s + alpha))) @ right + my + control
        return float(np.median(r2_scores(valid_response, fitted)))

    candidates = [dict(alpha=float(a), r2=validation(a)) for a in np.unique(s * s)]
    selected = max(candidates, key=lambda r: r["r2"])
    stats = dict(
        rank=len(s), selection=selected, validation=candidates, ols_validation=validation(0.0)
    )
    return dict(
        center=mx,
        intercept=my,
        ols=(vt.T / s) @ right,
        ridge=(vt.T * (s / (s * s + selected["alpha"]))) @ right,
    ), stats


def fit_baselines(train, valid, valid_truth, features):
    names = sorted(set(train.labels) - {"control"})
    ref = train.expression[train.labels == "control"].mean(0, dtype="f8")
    shifts = np.stack(
        [train.expression[train.labels == label].mean(0, dtype="f8") - ref for label in names]
    )
    return fit_responses(
        design(names, train.symbols, features),
        shifts,
        design(valid.targets, train.symbols, features),
        valid_truth,
        valid.controls.mean(0, dtype="f8"),
    )


def predict_baselines(fits, query, symbols, features):
    source = query.controls.mean(0, dtype="f8")
    ctrl = np.broadcast_to(source, (len(query.targets), len(source)))
    average = ctrl + fits["intercept"]
    x = design(query.targets, symbols, features) - fits["center"]
    return dict(
        control=ctrl,
        average=average,
        ols=average + x @ fits["ols"],
        ridge=average + x @ fits["ridge"],
    )
