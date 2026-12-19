"""Generate Nature-style vector SVG figures and PNG previews strictly matching Pop-FM/draft.md metrics."""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np


PALETTE = {
    "pop_fm": "#E64B35",
    "split_half_ceiling": "#00A087",
    "single_cell_ae": "#8491B4",
    "diagonal_gaussian": "#4DBBD5",
    "unperturbed_control": "#3C5488",
    "v1": "#8491B4",
    "v2": "#E64B35",
}

METHOD_LABELS = {
    "split_half_ceiling": "Split-Half Ceiling",
    "pop_fm": "Pop-FM (Ours)",
    "diagonal_gaussian": "Diagonal Gaussian",
    "single_cell_ae": "Single-Cell AE",
    "unperturbed_control": "Unperturbed Control",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "svg.fonttype": "none",
        }
    )


def save_svg_and_preview(fig: plt.Figure, svg_path: Path, png_dir: Path | None) -> None:
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg", bbox_inches="tight", pad_inches=0.14)
    if png_dir is not None:
        png_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_dir / f"{svg_path.stem}.png", format="png", dpi=200, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)

    root = ET.parse(svg_path).getroot()
    for elem in root.iter():
        if elem.tag.endswith("text") or elem.tag.endswith("tspan"):
            txt = "".join(elem.itertext())
            for bad in ("\\", "||"):
                if bad in txt:
                    raise ValueError(f"Unrendered math token {bad!r} in {svg_path.name}: {txt!r}")


def plot_fig3_exp1(exp1_v2: dict[str, Any], svg_path: Path, png_dir: Path | None) -> None:
    """2x3 panels strictly covering all 6 Experiment 1 metrics across N=32..512 and Full Pool."""
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.2))
    plt.subplots_adjust(hspace=0.40, wspace=0.30, bottom=0.16)

    cond_styles = [
        ("Replogle_22_RPE1::non-targeting", "RPE1 Ctrl", "#E64B35", "o", "-"),
        ("Replogle_22_RPE1::TFAM", "RPE1 TFAM", "#E64B35", "s", "--"),
        ("Nadig_24_Jurkat::non-targeting", "Jurkat Ctrl", "#4DBBD5", "o", "-"),
        ("Nadig_24_Jurkat::TFAM", "Jurkat TFAM", "#4DBBD5", "s", "--"),
        ("Replogle_22_K562_essential::non-targeting", "K562 Ctrl", "#00A087", "o", "-"),
        ("Replogle_22_K562_essential::RPL3", "K562 RPL3", "#00A087", "^", "--"),
    ]
    n_vals = np.asarray(exp1_v2["sample_sizes"], dtype=np.float64)
    n_keys = [str(int(n)) for n in n_vals]
    x_idx = np.arange(len(n_vals) + 1)
    x_labels = n_keys + ["Full"]

    # Panel a: Latent sampling variance Var(N)
    ax = axes[0, 0]
    ref_vars: list[float] = []
    for key, label, color, marker, ls in cond_styles:
        c_data = exp1_v2["conditions"][key]["by_sample_size"]
        y = np.asarray([c_data[nk]["var_frob"] for nk in n_keys], dtype=np.float64)
        ref_vars.append(float(y[0]))
        ax.loglog(n_vals, y, marker=marker, linestyle=ls, color=color, linewidth=1.6, markersize=4.8, label=label)
    ax.loglog(n_vals, np.mean(ref_vars) * (n_vals[0] / n_vals), linestyle=":", color="#333333", linewidth=1.4, label=r"$O(1/N)$ slope")
    ax.set_xticks(n_vals)
    ax.set_xticklabels(n_keys)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.set_xlabel("Subsample Size N")
    ax.set_ylabel(r"Latent Variance $\mathrm{Var}(N)$")
    ax.set_title("Subsample Latent Variance", pad=12)
    ax.grid(True, which="both", linestyle=":", alpha=0.35)
    ax.text(-0.17, 1.07, "a", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel b: Latent percentage mean shift Bias(N) (%)
    ax = axes[0, 1]
    for key, label, color, marker, ls in cond_styles:
        c_data = exp1_v2["conditions"][key]["by_sample_size"]
        y = np.asarray([c_data[nk]["bias_pct"] for nk in n_keys], dtype=np.float64)
        ax.loglog(n_vals, y, marker=marker, linestyle=ls, color=color, linewidth=1.6, markersize=4.8, label=label)
    ax.set_xticks(n_vals)
    ax.set_xticklabels(n_keys)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.set_xlabel("Subsample Size N")
    ax.set_ylabel(r"Mean Shift $\mathrm{Bias}(N)$ (%)")
    ax.set_title("Percentage Mean Shift", pad=12)
    ax.grid(True, which="both", linestyle=":", alpha=0.35)
    ax.text(-0.17, 1.07, "b", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel c: Decoded MMD^2 (PCA-50) vs N + Full Pool
    ax = axes[0, 2]
    for key, label, color, marker, ls in cond_styles:
        c_entry = exp1_v2["conditions"][key]
        y = [c_entry["by_sample_size"][nk]["decoded"]["mmd2_pca"]["mean"] for nk in n_keys]
        y.append(c_entry["full_pool"]["mmd2_pca"]["mean"])
        ax.plot(x_idx, y, marker=marker, linestyle=ls, color=color, linewidth=1.5, markersize=4.5)
    ax.axvline(len(n_vals) - 0.5, color="#888888", linestyle=":", linewidth=1.0)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Subsample Size N")
    ax.set_ylabel(r"Unbiased $\mathrm{MMD}^2$ (PCA-50)")
    ax.set_title(r"Decoded $\mathrm{MMD}^2$ vs. Fixed $X_{\mathrm{eval}}$", pad=12)
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.text(-0.17, 1.07, "c", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel d: Decoded W2 (PCA-50) vs N + Full Pool
    ax = axes[1, 0]
    for key, label, color, marker, ls in cond_styles:
        c_entry = exp1_v2["conditions"][key]
        y = [c_entry["by_sample_size"][nk]["decoded"]["w2_pca"]["mean"] for nk in n_keys]
        y.append(c_entry["full_pool"]["w2_pca"]["mean"])
        ax.plot(x_idx, y, marker=marker, linestyle=ls, color=color, linewidth=1.5, markersize=4.5)
    ax.axvline(len(n_vals) - 0.5, color="#888888", linestyle=":", linewidth=1.0)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Subsample Size N")
    ax.set_ylabel(r"2-Wasserstein Distance $W_2$")
    ax.set_title(r"Decoded $W_2$ vs. Fixed $X_{\mathrm{eval}}$", pad=12)
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.text(-0.17, 1.07, "d", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel e: Decoded tail quantile correlations (q95 solid, q05 dashed)
    ax = axes[1, 1]
    for key, label, color, marker, _ in cond_styles:
        c_entry = exp1_v2["conditions"][key]
        y95 = [c_entry["by_sample_size"][nk]["decoded"]["r_q95_deg"]["mean"] for nk in n_keys]
        y95.append(c_entry["full_pool"]["r_q95_deg"]["mean"])
        y05 = [c_entry["by_sample_size"][nk]["decoded"]["r_q05_deg"]["mean"] for nk in n_keys]
        y05.append(c_entry["full_pool"]["r_q05_deg"]["mean"])
        ax.plot(x_idx, y95, marker=marker, linestyle="-", color=color, linewidth=1.4, markersize=4.0)
        ax.plot(x_idx, y05, marker=marker, linestyle="--", color=color, linewidth=1.2, markersize=3.6, alpha=0.75)
    ax.axvline(len(n_vals) - 0.5, color="#888888", linestyle=":", linewidth=1.0)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(0.76, 1.02)
    ax.set_xlabel("Subsample Size N")
    ax.set_ylabel(r"Pearson Correlation ($q_{95}$ / $q_{05}$)")
    ax.set_title(r"Tail Quantiles ($r_{q95}$ solid, $r_{q05}$ dashed)", pad=12)
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.text(-0.17, 1.07, "e", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel f: Low-density rare-cell tail distance D_tail
    ax = axes[1, 2]
    for key, label, color, marker, ls in cond_styles:
        c_entry = exp1_v2["conditions"][key]
        y = [c_entry["by_sample_size"][nk]["decoded"]["d_tail"]["mean"] for nk in n_keys]
        y.append(c_entry["full_pool"]["d_tail"]["mean"])
        ax.plot(x_idx, y, marker=marker, linestyle=ls, color=color, linewidth=1.5, markersize=4.5)
    ax.axvline(len(n_vals) - 0.5, color="#888888", linestyle=":", linewidth=1.0)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Subsample Size N")
    ax.set_ylabel(r"10-NN Tail Distance $D_{\mathrm{tail}}$")
    ax.set_title(r"Rare-Cell Tail Distance vs. Fixed $X_{\mathrm{eval}}$", pad=12)
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.text(-0.17, 1.07, "f", transform=ax.transAxes, fontsize=12, fontweight="bold")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, bbox_to_anchor=(0.5, 0.02), frameon=False)
    save_svg_and_preview(fig, svg_path, png_dir)


def plot_fig4_exp2(
    exp2_v2: dict[str, Any],
    exp2_v2_per: list[dict[str, Any]],
    m6_v1: dict[str, Any],
    m6_v2: dict[str, Any],
    svg_path: Path,
    png_dir: Path | None,
) -> None:
    """2x3 panels covering Experiment 2 Metrics 2-6 across the 39 single-gene perturbation conditions."""
    methods = ["split_half_ceiling", "pop_fm", "diagonal_gaussian", "single_cell_ae", "unperturbed_control"]
    short_labels = [METHOD_LABELS[m].replace(" ", "\n") for m in methods]
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.6))
    plt.subplots_adjust(top=0.87, hspace=0.44, wspace=0.28)

    # Panel a: Moments & Quantile correlations (higher better)
    ax = axes[0, 0]
    m_keys = ["r_mean_deg", "r_var_deg", "r_q05_deg", "r_q95_deg"]
    m_names = [r"$r_{\mathrm{mean}}$", r"$r_{\mathrm{var}}$", r"$r_{q05}$", r"$r_{q95}$"]
    x = np.arange(len(m_keys))
    w = 0.15
    for idx, m in enumerate(methods):
        means = [exp2_v2[m][k]["mean"] for k in m_keys]
        stds = [exp2_v2[m][k]["std"] for k in m_keys]
        ax.bar(x + (idx - 2) * w, means, width=w, yerr=stds, capsize=1.8, color=PALETTE[m], label=METHOD_LABELS[m], error_kw={"lw": 0.7})
    ax.set_xticks(x)
    ax.set_xticklabels(m_names)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Pearson Correlation (DEG)")
    ax.set_title("Moment & Quantile Fidelity (39 Targets)", pad=10)
    ax.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax.text(-0.16, 1.07, "a", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel b: Exact E_corr = ||C - C_ref||_F / G_mark (lower better)
    ax = axes[0, 1]
    e_means = [exp2_v2[m]["e_corr"]["mean"] for m in methods]
    e_stds = [exp2_v2[m]["e_corr"]["std"] for m in methods]
    x_m = np.arange(len(methods))
    bars = ax.bar(x_m, e_means, width=0.58, yerr=e_stds, capsize=2.8, color=[PALETTE[m] for m in methods], error_kw={"lw": 0.8})
    for b, val, sd in zip(bars, e_means, e_stds):
        ax.text(b.get_x() + b.get_width() / 2.0, val + sd + 0.006, f"{val:.3f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x_m)
    ax.set_xticklabels(short_labels, fontsize=7.4)
    ax.set_ylim(0.0, max(m + s for m, s in zip(e_means, e_stds)) * 1.18)
    ax.set_ylabel(r"Co-expression Error $E_{\mathrm{corr}}$")
    ax.set_title("Gene Co-expression Error (Lower Better)", pad=10)
    ax.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax.text(-0.16, 1.07, "b", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel c: Joint PCA-50 MMD^2 (lower better)
    ax = axes[0, 2]
    mmd_m = [exp2_v2[m]["mmd2_pca"]["mean"] for m in methods]
    mmd_s = [exp2_v2[m]["mmd2_pca"]["std"] for m in methods]
    bars = ax.bar(x_m, mmd_m, width=0.58, yerr=mmd_s, capsize=2.8, color=[PALETTE[m] for m in methods], error_kw={"lw": 0.8})
    for b, val, sd in zip(bars, mmd_m, mmd_s):
        ax.text(b.get_x() + b.get_width() / 2.0, val + sd + 0.002, f"{val:.3f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x_m)
    ax.set_xticklabels(short_labels, fontsize=7.4)
    ax.set_ylim(0.0, max(m + s for m, s in zip(mmd_m, mmd_s)) * 1.20)
    ax.set_ylabel(r"Unbiased $\mathrm{MMD}^2$ (PCA-50)")
    ax.set_title(r"Joint PCA-50 $\mathrm{MMD}^2$ (Lower Better)", pad=10)
    ax.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax.text(-0.16, 1.07, "c", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel d: Joint PCA-50 W2 (lower better)
    ax = axes[1, 0]
    w2_m = [exp2_v2[m]["w2_pca"]["mean"] for m in methods]
    w2_s = [exp2_v2[m]["w2_pca"]["std"] for m in methods]
    bars = ax.bar(x_m, w2_m, width=0.58, yerr=w2_s, capsize=2.8, color=[PALETTE[m] for m in methods], error_kw={"lw": 0.8})
    for b, val, sd in zip(bars, w2_m, w2_s):
        ax.text(b.get_x() + b.get_width() / 2.0, val + sd + 0.35, f"{val:.2f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x_m)
    ax.set_xticklabels(short_labels, fontsize=7.4)
    ax.set_ylim(0.0, max(m + s for m, s in zip(w2_m, w2_s)) * 1.18)
    ax.set_ylabel(r"2-Wasserstein Distance $W_2$ (PCA-50)")
    ax.set_title(r"Joint PCA-50 $W_2$ Distance (Lower Better)", pad=10)
    ax.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax.text(-0.16, 1.07, "d", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel e: Rare-cell tail distance D_tail by dataset (39 perturbed conditions)
    ax = axes[1, 1]
    ds_list = ["Replogle_22_RPE1", "Nadig_24_Jurkat", "Replogle_22_K562_essential"]
    ds_names = ["RPE1 (n=18)", "Jurkat (n=15)", "K562 (n=6)"]
    x_d = np.arange(len(ds_list))
    w_d = 0.15
    max_t = 0.0
    for idx, m in enumerate(methods):
        vals, errs = [], []
        for ds in ds_list:
            sub = [r["metrics"][m]["d_tail"] for r in exp2_v2_per if r["dataset"] == ds and not r["is_control"]]
            vals.append(float(np.mean(sub)))
            errs.append(float(np.std(sub)))
        max_t = max(max_t, max(v + e for v, e in zip(vals, errs)))
        ax.bar(x_d + (idx - 2) * w_d, vals, width=w_d, yerr=errs, capsize=1.8, color=PALETTE[m], error_kw={"lw": 0.7})
    ax.set_xticks(x_d)
    ax.set_xticklabels(ds_names)
    ax.set_ylim(0.0, max_t * 1.15)
    ax.set_ylabel(r"10-NN Tail Distance $D_{\mathrm{tail}}$")
    ax.set_title("Rare-Cell Tail Distance (Lower Better)", pad=10)
    ax.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax.text(-0.16, 1.07, "e", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel f: Metric 6 on unlabeled test sets (cell-wise weight std mean, rho_kappa annotated)
    ax = axes[1, 2]
    s1_m = m6_v1["perturbed_only"]["sigma_kappa_mean"]["mean"] * 1e4
    s1_s = m6_v1["perturbed_only"]["sigma_kappa_mean"]["std"] * 1e4
    s2_m = m6_v2["perturbed_only"]["sigma_kappa_mean"]["mean"] * 1e4
    s2_s = m6_v2["perturbed_only"]["sigma_kappa_mean"]["std"] * 1e4
    r1_m = m6_v1["perturbed_only"]["rho_kappa"]["mean"]
    r2_m = m6_v2["perturbed_only"]["rho_kappa"]["mean"]
    bars = ax.bar([0, 1], [s1_m, s2_m], width=0.50, yerr=[s1_s, s2_s], capsize=3.5, color=[PALETTE["v1"], PALETTE["v2"]], error_kw={"lw": 0.9})
    ax.text(0, s1_m + s1_s + 0.35, f"{s1_m:.2f}\n" + r"($\bar{\rho}_\kappa$=" + f"{r1_m:.2f})", ha="center", va="bottom", fontsize=7.8)
    ax.text(1, s2_m + s2_s + 0.35, f"{s2_m:.2f}\n" + r"($\bar{\rho}_\kappa$=" + f"{r2_m:.2f})", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["v1 Euclidean Keys\n(EXP_002)", "v2 Normalized Keys\n(EXP_004)"])
    ax.set_ylim(0.0, (s2_m + s2_s) * 1.28)
    ax.set_ylabel(r"Center Weight Std $\bar{\sigma}_{\kappa}$ ($\times 10^{-4}$)")
    ax.set_title("Metric 6: Unlabeled Center Weights", pad=10)
    ax.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax.text(-0.16, 1.07, "f", transform=ax.transAxes, fontsize=12, fontweight="bold")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.93), frameon=False)
    save_svg_and_preview(fig, svg_path, png_dir)


def plot_fig5_ablation(
    hist_v1: list[dict[str, float]],
    hist_v2: list[dict[str, float]],
    m6_v1: dict[str, Any],
    m6_v2: dict[str, Any],
    exp2_v1: dict[str, Any],
    exp2_v2: dict[str, Any],
    svg_path: Path,
    png_dir: Path | None,
) -> None:
    """1x3 ablation comparison of EXP_001/002 (v1) vs EXP_003/004 (v2) using strictly draft.md metrics."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))
    plt.subplots_adjust(wspace=0.32)

    # Panel a: Decoder reconstruction training loss
    ax = axes[0]
    ep1 = [r["epoch"] for r in hist_v1]
    l1 = [r["loss_dec"] for r in hist_v1]
    ep2 = [r["epoch"] for r in hist_v2]
    l2 = [r["loss_dec"] for r in hist_v2]
    ax.plot(ep1, l1, color="#8491B4", linewidth=1.8, linestyle="--", label="v1 Velocity Bottleneck (EXP_001)")
    ax.plot(ep2, l2, color="#E64B35", linewidth=2.0, label="v2 Direct-x1 Gated (EXP_003)")
    ax.set_ylim(0.0, max(max(l1), max(l2)) * 1.18)
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Flow Decoder Loss")
    ax.set_title("Flow Parameterization Convergence", pad=14)
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.legend(loc="upper right", frameon=False)
    ax.text(-0.16, 1.07, "a", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel b: Metric 6 cell-wise weight std & correlation across 39 perturbations
    ax = axes[1]
    s1 = m6_v1["perturbed_only"]["sigma_kappa_mean"]["mean"] * 1e3
    s2 = m6_v2["perturbed_only"]["sigma_kappa_mean"]["mean"] * 1e3
    r1 = m6_v1["perturbed_only"]["rho_kappa"]["mean"]
    r2 = m6_v2["perturbed_only"]["rho_kappa"]["mean"]
    x_b = np.arange(2)
    w_b = 0.30
    ax.bar(x_b - w_b / 2, [s1, r1], width=w_b, color="#8491B4", label="v1 Euclidean Keys (EXP_002)")
    ax.bar(x_b + w_b / 2, [s2, r2], width=w_b, color="#E64B35", label="v2 Normalized Keys (EXP_004)")
    ax.set_xticks(x_b)
    ax.set_xticklabels([r"Weight Std $\bar{\sigma}_{\kappa}$" + "\n" + r"($\times 10^{-3}$)", r"Center Corr $\bar{\rho}_{\kappa}$"])
    ax.set_ylim(0.0, 1.28)
    ax.set_ylabel("Value")
    ax.set_title("Metric 6: Center Weight Variation", pad=14)
    ax.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax.legend(loc="upper left", frameon=False)
    ax.text(-0.16, 1.07, "b", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel c: Downstream recovery metrics across 39 single-gene perturbations
    ax = axes[2]
    m_keys = ["r_var_deg", "e_corr", "mmd2_pca"]
    x_c = np.arange(len(m_keys))
    w_c = 0.24
    v1_vals = [exp2_v1["pop_fm"][k]["mean"] for k in m_keys]
    v2_vals = [exp2_v2["pop_fm"][k]["mean"] for k in m_keys]
    ceil_vals = [exp2_v2["split_half_ceiling"][k]["mean"] for k in m_keys]
    ax.bar(x_c - w_c, v1_vals, width=w_c, color="#8491B4", label="Pop-FM v1 (EXP_002)")
    ax.bar(x_c, v2_vals, width=w_c, color="#E64B35", label="Pop-FM v2 (EXP_004)")
    ax.bar(x_c + w_c, ceil_vals, width=w_c, color="#00A087", label="Split-Half Ceiling")
    ax.set_xticks(x_c)
    ax.set_xticklabels([r"$r_{\mathrm{var}}$ (Higher)", r"$E_{\mathrm{corr}}$ (Lower)", r"$\mathrm{MMD}^2$ (Lower)"])
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Metric Value")
    ax.set_title("Downstream Recovery Gain (39 Targets)", pad=14)
    ax.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax.legend(loc="upper right", frameon=False)
    ax.text(-0.16, 1.07, "c", transform=ax.transAxes, fontsize=12, fontweight="bold")

    save_svg_and_preview(fig, svg_path, png_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Nature-style SVGs for Pop-FM validation.")
    parser.add_argument("--outputs-root", default="outputs")
    parser.add_argument("--fig-dir", required=True)
    parser.add_argument("--png-dir", default=None)
    args = parser.parse_args()

    configure_style()
    out_root = Path(args.outputs_root)
    fig_dir = Path(args.fig_dir)
    png_dir = Path(args.png_dir) if args.png_dir else None

    hist_v1 = json.loads((out_root / "exp_001/train_history.json").read_text())
    exp2_v1 = json.loads((out_root / "exp_002/eval/exp2_summary.json").read_text())
    m6_v1 = json.loads((out_root / "exp_002/eval/exp2_metric6.json").read_text())

    hist_v2 = json.loads((out_root / "exp_003/train_history.json").read_text())
    exp1_v2 = json.loads((out_root / "exp_003/eval/exp1_subsampling.json").read_text())
    exp2_v2 = json.loads((out_root / "exp_004/eval/exp2_summary.json").read_text())
    exp2_v2_per = json.loads((out_root / "exp_004/eval/exp2_per_condition.json").read_text())
    m6_v2 = json.loads((out_root / "exp_004/eval/exp2_metric6.json").read_text())

    plot_fig3_exp1(exp1_v2, fig_dir / "fig3_exp1_subsampling_invariance.svg", png_dir)
    plot_fig4_exp2(exp2_v2, exp2_v2_per, m6_v1, m6_v2, fig_dir / "fig4_exp2_distribution_recovery.svg", png_dir)
    plot_fig5_ablation(hist_v1, hist_v2, m6_v1, m6_v2, exp2_v1, exp2_v2, fig_dir / "fig5_ablation_decoder_and_kernel.svg", png_dir)
    print("Generated fig3, fig4, fig5 SVGs cleanly in", fig_dir)


if __name__ == "__main__":
    main()
