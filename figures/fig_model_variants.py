"""
Publication figure: Model variants comparison.

Creates a three-column faceted figure showing:
- Column 1: Distance to bias point
- Column 2: Cluster accuracy
- Column 3: Condition accuracy
- Rows: 6 datasets
- Colors: 10 model variants

Uses matplotlib directly since plotnine's facet_grid shares y-scales across rows.
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import os

# Set font to match theme_nxn (Helvetica)
plt.rcParams["font.sans-serif"] = ["Helvetica", "DejaVu Sans", "Arial"]
plt.rcParams["font.family"] = "sans-serif"

# Paths
ABLATION_DIR = "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Blog/260116 - d - SCVI joint embedding/ablation"
OUTPUT_DIR = "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Blog/260116 - d - SCVI joint embedding/figures"

# Model variant colors - grouped by type
MODEL_COLORS = {
    "Reference": "#333333",
    # Thinned variants (brown tones)
    "ThinnedSCVI": "#8c564b",
    "DeterministicThinned": "#c49c94",  # lighter brown
    # JointEmbed variants (blue gradient)
    "JointEmbed w=0.1": "#c6dbef",
    "JointEmbed w=1": "#9ecae1",
    "JointEmbed w=10": "#6baed6",
    "JointEmbed w=100": "#3182bd",
    "JointEmbed w=1000": "#08519c",
    # No recon variant
    "JointEmbed (no recon)": "#7b4173",
}

MODEL_ORDER = [
    "Reference",
    "ThinnedSCVI",
    "DeterministicThinned",
    "JointEmbed w=0.1",
    "JointEmbed w=1",
    "JointEmbed w=10",
    "JointEmbed w=100",
    "JointEmbed w=1000",
    "JointEmbed (no recon)",
]

# Dataset order and labels
DATASET_LABELS = {
    "OMIX002221": "OMIX002221\nMouse spleen",
    "GSE310923": "GSE310923\nMouse PBMC",
    "GSE308009": "GSE308009\nMouse knee joints",
    "GSE282881": "GSE282881\nHuman PBMC",
    "GSE288481": "GSE288481\nMouse intestine",
    "GSE288761": "GSE288761\nMouse brain",
}

DATASET_ORDER = list(DATASET_LABELS.keys())


def load_bias_point():
    """Load distance to bias point data from per-dataset files (includes 1 and 10 UMI)."""
    all_dfs = []
    for dataset in DATASET_ORDER:
        path = f"{ABLATION_DIR}/datasets/{dataset}/results/model_variants/bias_point_results.csv"
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["value"] = df["distance_to_bias"].fillna(df["mean_dist_to_bias"])
            all_dfs.append(df[["dataset", "model", "depth", "value"]])
    return pd.concat(all_dfs, ignore_index=True)


def load_cluster_accuracy():
    """Load and combine cluster accuracy from per-dataset files."""
    all_dfs = []
    for dataset in DATASET_ORDER:
        path = f"{ABLATION_DIR}/datasets/{dataset}/results/model_variants/cluster_accuracy_results.csv"
        if os.path.exists(path):
            df = pd.read_csv(path)
            df = df.rename(columns={"accuracy": "value"})
            all_dfs.append(df[["dataset", "model", "depth", "value"]])
    return pd.concat(all_dfs, ignore_index=True)


def load_condition_accuracy():
    """Load condition accuracy data from per-dataset files."""
    all_dfs = []
    for dataset in DATASET_ORDER:
        path = f"{ABLATION_DIR}/datasets/{dataset}/results/model_variants/condition_accuracy_results.csv"
        if os.path.exists(path):
            df = pd.read_csv(path)
            df = df.rename(columns={"accuracy": "value"})
            all_dfs.append(df[["dataset", "model", "depth", "value"]])
    return pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()


def create_figure():
    """Create the full publication figure using matplotlib."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load all data
    bias_point = load_bias_point()
    cluster_acc = load_cluster_accuracy()
    condition_acc = load_condition_accuracy()

    # Filter to only models we want
    bias_point = bias_point[bias_point["model"].isin(MODEL_ORDER)]
    cluster_acc = cluster_acc[cluster_acc["model"].isin(MODEL_ORDER)]
    condition_acc = condition_acc[condition_acc["model"].isin(MODEL_ORDER)]

    # Figure setup
    fig_width = 3.5
    fig_height = 7.5

    fig = plt.figure(figsize=(fig_width, fig_height))

    # Grid: top row for whitespace/illustration, then 6 data rows, bottom for legend
    # Heights: illustration (1), 6 data rows (1 each), legend space (1.2 for more breathing room)
    gs = gridspec.GridSpec(8, 3, figure=fig,
                           height_ratios=[0.8] + [1]*6 + [1.2],
                           hspace=0.35, wspace=0.25)

    # Define metrics with their x-axis limits
    # Bias point has data from 1 UMI, accuracy metrics start at 50 UMI
    metrics = [
        ("Distance to\nBias Point", bias_point, (0.8, 5000)),   # includes 1, 10 UMI
        ("Cluster\nAccuracy", cluster_acc, (40, 5000)),          # starts at 50 UMI
        ("Condition\nAccuracy", condition_acc, (40, 5000)),      # starts at 50 UMI
    ]

    # Illustration panel (whitespace at top for manual overlay)
    ax_illust = fig.add_subplot(gs[0, :])
    ax_illust.axis("off")

    # Data panels
    for col_idx, (title, data, xlims) in enumerate(metrics):
        for row_idx, dataset in enumerate(DATASET_ORDER):
            ax = fig.add_subplot(gs[row_idx + 1, col_idx])

            subset = data[data["dataset"] == dataset]

            # Draw Reference last so it appears on top
            plot_order = [m for m in MODEL_ORDER if m != "Reference"] + ["Reference"]
            for model in plot_order:
                model_data = subset[subset["model"] == model].sort_values("depth")
                if len(model_data) > 0:
                    ax.plot(model_data["depth"], model_data["value"],
                           color=MODEL_COLORS[model], linewidth=0.5, alpha=0.8,
                           marker="o", markersize=1.0)

            ax.set_xscale("log")
            ax.set_xlim(xlims)  # Set consistent x-limits per column
            ax.tick_params(labelsize=6, length=2, pad=1)

            # Remove top and right spines (matching plotnine theme_nxn)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_linewidth(0.5)
            ax.spines["bottom"].set_linewidth(0.5)

            # X-axis: only label bottom row
            if row_idx == 5:
                ax.set_xlabel("UMI Depth", fontsize=8)
                if col_idx == 0:  # Bias point column - has 1, 10 UMI
                    ax.set_xticks([1, 10, 100, 1000])
                    ax.set_xticklabels(["1", "10", "100", "1k"], fontsize=6)
                else:  # Accuracy columns - cleaner with fewer ticks
                    ax.set_xticks([100, 1000])
                    ax.set_xticklabels(["100", "1k"], fontsize=6)
            else:
                ax.set_xticklabels([])

            # Column titles on top row only
            if row_idx == 0:
                ax.set_title(title, fontsize=8, pad=3)

            # Dataset labels in first column only
            if col_idx == 0:
                # Add label in top-left of panel
                ax.text(0.02, 0.98, DATASET_LABELS[dataset],
                       transform=ax.transAxes, fontsize=6,
                       ha="left", va="top", multialignment="left")

    # Legend at bottom
    legend_elements = [
        Line2D([0], [0], color=MODEL_COLORS[model], linewidth=1.5,
               marker="o", markersize=3, label=model)
        for model in MODEL_ORDER
    ]

    ax_legend = fig.add_subplot(gs[7, :])
    ax_legend.axis("off")
    ax_legend.legend(handles=legend_elements, loc="center", ncol=3,
                    fontsize=6, frameon=False, columnspacing=1,
                    handletextpad=0.4, handlelength=1.5)

    # Save
    plt.savefig(f"{OUTPUT_DIR}/fig_model_variants.pdf", dpi=300, bbox_inches="tight")
    plt.savefig(f"{OUTPUT_DIR}/fig_model_variants.png", dpi=300, bbox_inches="tight")
    print(f"Saved to {OUTPUT_DIR}/fig_model_variants.pdf")
    plt.close(fig)


if __name__ == "__main__":
    create_figure()
