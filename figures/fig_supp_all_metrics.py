"""
Supplementary figure: All embedding metrics vs UMI depth.

Creates a full-page figure showing:
- 5 columns: bias_point, centering, cluster_accuracy, condition_accuracy, sample_accuracy
- 6 rows: one per dataset
- 15 models: model variants + KL ablation variants

Uses matplotlib directly for independent y-scales per panel.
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

# Model colors - grouped by type
MODEL_COLORS = {
    # Reference
    "Reference": "#333333",
    # Thinned variants (brown tones)
    "ThinnedSCVI": "#8c564b",
    "DeterministicThinned": "#c49c94",
    # JointEmbed variants (blue gradient)
    "JointEmbed w=0.1": "#c6dbef",
    "JointEmbed w=1": "#9ecae1",
    "JointEmbed w=10": "#6baed6",
    "JointEmbed w=100": "#3182bd",
    "JointEmbed w=1000": "#08519c",
    "JointEmbed (no recon)": "#7b4173",
    # KL variants (red gradient)
    "KL=0.1x": "#fee5d9",
    "KL=1x": "#fcbba1",
    "KL=10x": "#fc9272",
    "KL=100x": "#de2d26",
    "KL=1000x": "#a50f15",
}

# Model order for legend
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
    "KL=0.1x",
    "KL=1x",
    "KL=10x",
    "KL=100x",
    "KL=1000x",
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

# Metrics configuration: (metric_name, display_title, x_limits)
# Note: centering starts at 50 UMI, bias_point starts at 1 UMI
METRICS = [
    ("centering", "Distance to\nOrigin", (40, 5000)),
    ("bias_point", "Distance to\nBias Point", (0.8, 5000)),
    ("cluster_accuracy", "Cluster\nAccuracy", (40, 5000)),
    ("condition_accuracy", "Condition\nAccuracy", (40, 5000)),
    ("sample_accuracy", "Sample\nAccuracy", (40, 5000)),
]


def create_figure():
    """Create the full supplementary figure using matplotlib."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load master CSV
    df = pd.read_csv(f"{ABLATION_DIR}/all_metrics.csv")

    # Figure setup - full page
    fig_width = 7.5
    fig_height = 9.5

    fig = plt.figure(figsize=(fig_width, fig_height))

    # Grid: 6 data rows + 1 legend row
    gs = gridspec.GridSpec(7, 5, figure=fig,
                           height_ratios=[1]*6 + [0.8],
                           hspace=0.35, wspace=0.25)

    # Data panels
    for col_idx, (metric_name, title, xlims) in enumerate(METRICS):
        metric_data = df[df["metric"] == metric_name]

        for row_idx, dataset in enumerate(DATASET_ORDER):
            ax = fig.add_subplot(gs[row_idx, col_idx])

            subset = metric_data[metric_data["dataset"] == dataset]

            # Plot each model
            for model in MODEL_ORDER:
                if model not in MODEL_COLORS:
                    continue
                model_data = subset[subset["model"] == model].sort_values("depth")
                if len(model_data) > 0:
                    ax.plot(model_data["depth"], model_data["value"],
                           color=MODEL_COLORS[model], linewidth=0.5, alpha=0.8,
                           marker="o", markersize=1.5)

            ax.set_xscale("log")
            ax.set_xlim(xlims)
            ax.tick_params(labelsize=5, length=2, pad=1)

            # Remove top and right spines
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_linewidth(0.5)
            ax.spines["bottom"].set_linewidth(0.5)

            # X-axis: only label bottom row
            if row_idx == 5:
                ax.set_xlabel("UMI Depth", fontsize=6)
                if col_idx == 1:  # bias_point - includes 1, 10 UMI
                    ax.set_xticks([1, 10, 100, 1000])
                    ax.set_xticklabels(["1", "10", "100", "1k"], fontsize=5)
                else:  # centering and accuracy metrics - start at 50 UMI
                    ax.set_xticks([50, 100, 500, 1000, 4000])
                    ax.set_xticklabels(["50", "100", "500", "1k", "4k"], fontsize=5)
            else:
                ax.set_xticklabels([])

            # Column titles on top row only
            if row_idx == 0:
                ax.set_title(title, fontsize=7, fontweight="bold", pad=3)

            # Dataset labels in first column only
            if col_idx == 0:
                ax.text(0.02, 0.98, DATASET_LABELS[dataset],
                       transform=ax.transAxes, fontsize=5,
                       ha="left", va="top", multialignment="left")

    # Legend at bottom
    legend_elements = [
        Line2D([0], [0], color=MODEL_COLORS[model], linewidth=1.5,
               marker="o", markersize=3, label=model)
        for model in MODEL_ORDER if model in MODEL_COLORS
    ]

    ax_legend = fig.add_subplot(gs[6, :])
    ax_legend.axis("off")
    ax_legend.legend(handles=legend_elements, loc="center", ncol=5,
                    fontsize=6, frameon=False, columnspacing=1,
                    handletextpad=0.4, handlelength=1.5)

    # Save
    plt.savefig(f"{OUTPUT_DIR}/fig_supp_all_metrics.pdf", dpi=300, bbox_inches="tight")
    plt.savefig(f"{OUTPUT_DIR}/fig_supp_all_metrics.png", dpi=300, bbox_inches="tight")
    print(f"Saved to {OUTPUT_DIR}/fig_supp_all_metrics.pdf")
    plt.close(fig)


if __name__ == "__main__":
    create_figure()
