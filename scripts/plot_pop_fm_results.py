"""Generate Nature-style vector SVG figures and PNG previews for Pop-FM validation results."""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.ticker import NullFormatter
import matplotlib.pyplot as plt
import numpy as np


PALETTE = {
    "pop_fm": "#E64B35",
    "split_half_ceiling": "#00A087",
    "single_cell_ae": "#8491B4",
    "diagonal_gaussian": "#4DBBD5",
    "unperturbed_control": "#3C5488",
    "v1": "#7E6148",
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
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "svg.fonttype": "none",
        }
    )


def save_svg_and_preview(fig: plt.Figure, svg_path: Path, png_dir: Path | None) -> None:
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg", bbox_inches="tight", pad_inches=0.12)
    if png_dir is not None:
        png_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_dir / f"{svg_path.stem}.png", format="png", dpi=200, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    # Verify zero stray raw ASCII/LaTeX markers inside SVG text elements.
    root = ET.parse(svg_path).getroot()
    for elem in root.iter():
        if elem.tag.endswith("text") or elem.tag.endswith("tspan"):
            txt = "".join(elem.itertext())
            for bad in ("\\", "||"):
                if bad in txt:
                    raise ValueError(f"Unrendered math token {bad!r} in {svg_path.name}: {txt!r}")


def plot_fig3_exp1(exp1_v2: dict[str, Any], exp1_v1: dict[str, Any], svg_path: Path, png_dir: Path | None) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    plt.subplots_adjust(wspace=0.34)

    cond_styles = [
        ("Replogle_22_RPE1::non-targeting", "RPE1 Ctrl", "#E64B35", "o", "-"),
        ("Replogle_22_RPE1::TFAM", "RPE1 TFAM", "#E64B35", "s", "--"),
        ("Nadig_24_Jurkat::non-targeting", "Jurkat Ctrl", "#4DBBD5", "o", "-"),
        ("Nadig_24_Jurkat::TFAM", "Jurkat TFAM", "#4DBBD5", "s", "--"),
        ("Replogle_22_K562_essential::non-targeting", "K562 Ctrl", "#00A087", "o", "-"),
        ("Replogle_22_K562_essential::RPL3", "K562 RPL3", "#00A087", "^", "--"),
    ]
    n_vals = np.asarray(exp1_v2["sample_sizes"], dtype=np.float64)

    # Panel a: Variance scaling vs 1/N
    ax = axes[0]
    ref_vars: list[float] = []
    for key, label, color, marker, ls in cond_styles:
        c_data = exp1_v2["conditions"][key]["by_sample_size"]
        y = np.asarray([c_data[str(int(n))]["var_rel"] for n in n_vals], dtype=np.float64)
        ref_vars.append(float(y[0]))
        ax.loglog(n_vals, y, marker=marker, linestyle=ls, color=color, linewidth=1.6, markersize=5, label=label)
    y_ref = np.mean(ref_vars) * (n_vals[0] / n_vals)
    ax.loglog(n_vals, y_ref, linestyle=":", color="#333333", linewidth=1.4, label=r"$O(1/N)$ slope")
    ax.set_xticks(n_vals)
    ax.set_xticklabels([str(int(n)) for n in n_vals])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.set_xlabel("Subsample Size N")
    ax.set_ylabel(r"Relative Variance $\mathrm{Var}_{\mathrm{rel}}(N)$")
    ax.set_title("Subsample Variance Scaling", pad=16)
    ax.grid(True, which="both", linestyle=":", alpha=0.35)
    ax.text(-0.16, 1.08, "a", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel b: Relative Bias convergence
    ax = axes[1]
    for key, label, color, marker, ls in cond_styles:
        c_data = exp1_v2["conditions"][key]["by_sample_size"]
        y = np.asarray([c_data[str(int(n))]["bias_rel"] for n in n_vals], dtype=np.float64)
        ax.loglog(n_vals, y, marker=marker, linestyle=ls, color=color, linewidth=1.6, markersize=5, label=label)
    ax.set_xticks(n_vals)
    ax.set_xticklabels([str(int(n)) for n in n_vals])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.set_xlabel("Subsample Size N")
    ax.set_ylabel(r"Relative Bias $\mathrm{Bias}_{\mathrm{rel}}(N)$")
    ax.set_title("Expectation Bias Convergence", pad=16)
    ax.grid(True, which="both", linestyle=":", alpha=0.35)
    ax.text(-0.16, 1.08, "b", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel c: Center specialization & redundancy (v1 vs v2)
    ax = axes[2]
    x_pos = np.arange(len(cond_styles))
    act_v1 = [exp1_v1["conditions"][k]["metric6"]["active_center_frac"] for k, *_ in cond_styles]
    act_v2 = [exp1_v2["conditions"][k]["metric6"]["active_center_frac"] for k, *_ in cond_styles]
    rho_v2 = [exp1_v2["conditions"][k]["metric6"]["rho_kappa"] for k, *_ in cond_styles]
    w = 0.27
    ax.bar(x_pos - w, act_v1, width=w, color="#8491B4", label="v1 Active Ratio (EXP_001)")
    ax.bar(x_pos, act_v2, width=w, color="#00A087", label="v2 Active Ratio (EXP_003)")
    ax.bar(x_pos + w, rho_v2, width=w, color="#E64B35", label=r"v2 Center Corr $\bar{\rho}_{\kappa}$ (EXP_003)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["RPE1\nCtrl", "RPE1\nTFAM", "Jurkat\nCtrl", "Jurkat\nTFAM", "K562\nCtrl", "K562\nRPL3"], fontsize=7.8)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Ratio / Correlation")
    ax.set_title("Kernel Center Activation & Redundancy", pad=16)
    ax.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax.text(-0.16, 1.08, "c", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Shared non-overlapping legends positioned cleanly beneath left (a-b) and right (c) groups
    handles_ab, labels_ab = axes[0].get_legend_handles_labels()
    fig.legend(handles_ab, labels_ab, loc="upper center", ncol=4, bbox_to_anchor=(0.34, -0.08), frameon=False)
    handles_c, labels_c = axes[2].get_legend_handles_labels()
    fig.legend(handles_c, labels_c, loc="upper center", ncol=2, bbox_to_anchor=(0.82, -0.08), frameon=False)

    save_svg_and_preview(fig, svg_path, png_dir)


def plot_fig4_exp2(exp2_summary: dict[str, Any], exp2_per_cond: list[dict[str, Any]], svg_path: Path, png_dir: Path | None) -> None:
    methods = ["split_half_ceiling", "pop_fm", "diagonal_gaussian", "single_cell_ae", "unperturbed_control"]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.8))
    plt.subplots_adjust(top=0.88, hspace=0.44, wspace=0.30)

    # Panel a: Moments & Tail correlations (higher is better)
    ax = axes[0, 0]
    m_keys = ["r_mean_deg", "r_var_deg", "r_q05_deg", "r_q95_deg"]
    m_names = [r"$r_{\mathrm{mean}}$ (DEG)", r"$r_{\mathrm{var}}$ (DEG)", r"$r_{q05}$ (DEG)", r"$r_{q95}$ (DEG)"]
    x = np.arange(len(m_keys))
    w = 0.15
    for idx, m in enumerate(methods):
        means = [exp2_summary[m][k]["mean"] for k in m_keys]
        stds = [exp2_summary[m][k]["std"] for k in m_keys]
        ax.bar(x + (idx - 2) * w, means, width=w, yerr=stds, capsize=2, color=PALETTE[m], label=METHOD_LABELS[m], error_kw={"lw": 0.8})
    ax.set_xticks(x)
    ax.set_xticklabels(m_names)
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Pearson Correlation")
    ax.set_title("Moment & Quantile Fidelity (42 Targets)", pad=12)
    ax.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax.text(-0.14, 1.07, "a", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel b: Gene co-expression error E_corr (lower is better)
    ax = axes[0, 1]
    e_means = [exp2_summary[m]["e_corr_rmse"]["mean"] for m in methods]
    e_stds = [exp2_summary[m]["e_corr_rmse"]["std"] for m in methods]
    x_m = np.arange(len(methods))
    bars = ax.bar(x_m, e_means, width=0.55, yerr=e_stds, capsize=3, color=[PALETTE[m] for m in methods], error_kw={"lw": 0.9})
    for b, val, sd in zip(bars, e_means, e_stds):
        ax.text(b.get_x() + b.get_width() / 2.0, val + sd + 0.006, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x_m)
    ax.set_xticklabels([METHOD_LABELS[m].replace(" ", "\n") for m in methods], fontsize=8)
    ax.set_ylim(0.0, (max(m + s for m, s in zip(e_means, e_stds))) * 1.18)
    ax.set_ylabel(r"Co-expression Error $E_{\mathrm{corr}}$ (RMSE)")
    ax.set_title("Gene-Gene Co-expression Error (Lower Better)", pad=12)
    ax.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax.text(-0.14, 1.07, "b", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel c: Joint PCA-50 MMD^2 & W2 (normalized side-by-side)
    ax = axes[1, 0]
    mmd_means = [exp2_summary[m]["mmd2_pca"]["mean"] for m in methods]
    mmd_stds = [exp2_summary[m]["mmd2_pca"]["std"] for m in methods]
    w2_means = [exp2_summary[m]["w2_pca"]["mean"] for m in methods]
    w2_stds = [exp2_summary[m]["w2_pca"]["std"] for m in methods]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    x_c = np.arange(len(methods))
    w_c = 0.34
    ax.bar(x_c - w_c / 2, mmd_means, width=w_c, yerr=mmd_stds, capsize=2.5, color="#E64B35", alpha=0.9, label=r"$\mathrm{MMD}^2$ (PCA-50)")
    ax2.bar(x_c + w_c / 2, w2_means, width=w_c, yerr=w2_stds, capsize=2.5, color="#3C5488", alpha=0.85, label=r"$W_2$ (PCA-50)")
    ax.set_xticks(x_c)
    ax.set_xticklabels([METHOD_LABELS[m].replace(" ", "\n") for m in methods], fontsize=8)
    ax.set_ylim(0.0, max(m + s for m, s in zip(mmd_means, mmd_stds)) * 1.28)
    ax2.set_ylim(0.0, max(m + s for m, s in zip(w2_means, w2_stds)) * 1.28)
    ax.set_ylabel(r"Unbiased $\mathrm{MMD}^2$", color="#E64B35")
    ax2.set_ylabel(r"2-Wasserstein Distance $W_2$", color="#3C5488")
    ax.set_title("Joint PCA-50 Distributional Distance (Lower Better)", pad=12)
    ax.grid(True, axis="y", linestyle=":", alpha=0.35)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, frameon=False)
    ax.text(-0.14, 1.07, "c", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel d: Per-dataset tail distance D_tail (lower is better)
    ax = axes[1, 1]
    ds_list = ["Replogle_22_RPE1", "Nadig_24_Jurkat", "Replogle_22_K562_essential"]
    ds_names = ["RPE1 (n=19)", "Jurkat (n=16)", "K562 (n=7)"]
    x_d = np.arange(len(ds_list))
    w_d = 0.15
    max_tail = 0.0
    for idx, m in enumerate(methods):
        vals = []
        errs = []
        for ds in ds_list:
            sub = [r["metrics"][m]["d_tail"] for r in exp2_per_cond if r["dataset"] == ds and (not r["is_control"] or m != "unperturbed_control")]
            vals.append(float(np.mean(sub)))
            errs.append(float(np.std(sub)))
        max_tail = max(max_tail, max(v + e for v, e in zip(vals, errs)))
        ax.bar(x_d + (idx - 2) * w_d, vals, width=w_d, yerr=errs, capsize=2, color=PALETTE[m], error_kw={"lw": 0.8})
    ax.set_xticks(x_d)
    ax.set_xticklabels(ds_names)
    ax.set_ylim(0.0, max_tail * 1.15)
    ax.set_ylabel(r"10-NN Tail Chamfer $D_{\mathrm{tail}}$")
    ax.set_title("Rare-Cell Tail Distance by Dataset (Lower Better)", pad=12)
    ax.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax.text(-0.14, 1.07, "d", transform=ax.transAxes, fontsize=12, fontweight="bold")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.95), frameon=False)
    save_svg_and_preview(fig, svg_path, png_dir)


def plot_fig5_ablation(
    hist_v1: list[dict[str, float]],
    hist_v2: list[dict[str, float]],
    exp1_v1: dict[str, Any],
    exp1_v2: dict[str, Any],
    exp2_v1: dict[str, Any],
    exp2_v2: dict[str, Any],
    svg_path: Path,
    png_dir: Path | None,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    plt.subplots_adjust(wspace=0.32)

    # Panel a: Decoder reconstruction training loss
    ax = axes[0]
    ep1 = [r["epoch"] for r in hist_v1]
    l1 = [r["loss_dec"] for r in hist_v1]
    ep2 = [r["epoch"] for r in hist_v2]
    l2 = [r["loss_dec"] for r in hist_v2]
    ax.plot(ep1, l1, color="#8491B4", linewidth=1.8, linestyle="--", label="v1 Velocity Bottleneck (EXP_001)")
    ax.plot(ep2, l2, color="#E64B35", linewidth=2.0, label="v2 Full-Rank Endpoint (EXP_003)")
    ax.set_ylim(0.0, max(max(l1), max(l2)) * 1.18)
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Flow Decoder Loss")
    ax.set_title("Flow Parameterization Convergence", pad=16)
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.legend(loc="upper right", frameon=False)
    ax.text(-0.16, 1.07, "a", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel b: Kernel diagnostics mean across 6 targets
    ax = axes[1]
    act1 = float(np.mean([v["metric6"]["active_center_frac"] for v in exp1_v1["conditions"].values()]))
    act2 = float(np.mean([v["metric6"]["active_center_frac"] for v in exp1_v2["conditions"].values()]))
    rho1 = float(np.mean([v["metric6"]["rho_kappa"] for v in exp1_v1["conditions"].values()]))
    rho2 = float(np.mean([v["metric6"]["rho_kappa"] for v in exp1_v2["conditions"].values()]))
    x_b = np.arange(2)
    w_b = 0.30
    ax.bar(x_b - w_b / 2, [act1, rho1], width=w_b, color="#8491B4", label="v1 Euclidean Keys (EXP_001)")
    ax.bar(x_b + w_b / 2, [act2, rho2], width=w_b, color="#E64B35", label="v2 Spherical Anchored (EXP_003)")
    ax.set_xticks(x_b)
    ax.set_xticklabels(["Active Center\nRatio", r"Center Corr $\bar{\rho}_{\kappa}$"])
    ax.set_ylim(0.0, 1.28)
    ax.set_ylabel("Score")
    ax.set_title("Key Center Manifold Coverage", pad=16)
    ax.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax.legend(loc="upper left", frameon=False)
    ax.text(-0.16, 1.07, "b", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel c: Downstream Distribution Metrics v1 vs v2 vs Split-Half Ceiling
    ax = axes[2]
    m_keys = ["r_var_deg", "e_corr_rmse", "mmd2_pca"]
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
    ax.set_title("Downstream Recovery Ablation Gain", pad=16)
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
    exp1_v1 = json.loads((out_root / "exp_001/eval/exp1_subsampling.json").read_text())
    exp2_v1 = json.loads((out_root / "exp_002/eval/exp2_summary.json").read_text())

    hist_v2 = json.loads((out_root / "exp_003/train_history.json").read_text())
    exp1_v2 = json.loads((out_root / "exp_003/eval/exp1_subsampling.json").read_text())
    exp2_v2 = json.loads((out_root / "exp_004/eval/exp2_summary.json").read_text())
    exp2_v2_per = json.loads((out_root / "exp_004/eval/exp2_per_condition.json").read_text())

    plot_fig3_exp1(exp1_v2, exp1_v1, fig_dir / "fig3_exp1_subsampling_invariance.svg", png_dir)
    plot_fig4_exp2(exp2_v2, exp2_v2_per, fig_dir / "fig4_exp2_distribution_recovery.svg", png_dir)
    plot_fig5_ablation(hist_v1, hist_v2, exp1_v1, exp1_v2, exp2_v1, exp2_v2, fig_dir / "fig5_ablation_decoder_and_kernel.svg", png_dir)
    print("Generated fig3, fig4, fig5 SVGs cleanly in", fig_dir)


if __name__ == "__main__":
    main()
