"""Compare independent and stratified cell batches at fixed mixture weights."""

from src.nn.pop_fm.beta.grouped.population_sampler import full_experts


def experts(cfg, basis, info, arm, device, root):
    if arm not in ("iid", "stratified"):
        raise ValueError(arm)
    return full_experts(cfg, basis, len(info["cuts"]) + 1, device), arm == "stratified"
