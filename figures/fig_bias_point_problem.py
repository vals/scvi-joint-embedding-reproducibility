"""
Publication figure: Bias point problem illustration.

Creates a two-column faceted figure showing:
- Left column: Distance to origin (centering effect)
- Right column: Distance to bias point
- Rows: 6 datasets
- Colors: KL weight variants

Top portion of figure is whitespace for manual illustration overlay.
"""

import pandas as pd
from plotnine import (
    ggplot, aes, geom_line, geom_point,
    facet_grid, scale_x_log10, scale_color_manual,
    labs, theme, element_text, element_blank, element_rect,
    guides, guide_legend
)
from theme_nxn import theme_nxn
import os

# Paths
ABLATION_DIR = "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Blog/260116 - d - SCVI joint embedding/ablation"
OUTPUT_DIR = "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Blog/260116 - d - SCVI joint embedding/figures"

# KL weight colors
KL_COLORS = {
    "Reference": "#333333",
    "KL=0.1x": "#2166AC",
    "KL=1x": "#67A9CF",
    "KL=10x": "#FDDBC7",
    "KL=100x": "#EF8A62",
    "KL=1000x": "#B2182B",
}

# Model order
MODEL_ORDER = ["Reference", "KL=0.1x", "KL=1x", "KL=10x", "KL=100x", "KL=1000x"]

# Dataset order and short labels (ID above description)
DATASET_LABELS = {
    "OMIX002221": "OMIX002221\nMouse spleen",
    "GSE310923": "GSE310923\nMouse PBMC",
    "GSE308009": "GSE308009\nMouse knee joints",
    "GSE282881": "GSE282881\nHuman PBMC",
    "GSE288481": "GSE288481\nMouse intestine",
    "GSE288761": "GSE288761\nMouse brain",
}

DATASET_ORDER = list(DATASET_LABELS.keys())


def load_and_combine_data():
    """Load centering and bias point data, combine into single dataframe."""
    centering = pd.read_csv(f"{ABLATION_DIR}/kl_centering_all.csv")
    bias_point = pd.read_csv(f"{ABLATION_DIR}/kl_bias_point_all.csv")

    # Add metric column and standardize
    centering["metric"] = "Distance to Origin"
    centering = centering.rename(columns={"mean_dist_to_origin": "distance"})
    centering = centering[["dataset", "model", "depth", "distance", "metric"]]

    bias_point["metric"] = "Distance to Bias Point"
    bias_point = bias_point.rename(columns={"mean_dist_to_bias": "distance"})
    bias_point = bias_point[["dataset", "model", "depth", "distance", "metric"]]

    # Combine
    combined = pd.concat([centering, bias_point], ignore_index=True)

    # Add dataset labels
    combined["dataset_label"] = combined["dataset"].map(DATASET_LABELS)

    # Order factors
    combined["model"] = pd.Categorical(combined["model"], categories=MODEL_ORDER, ordered=True)
    combined["dataset_label"] = pd.Categorical(
        combined["dataset_label"],
        categories=[DATASET_LABELS[d] for d in DATASET_ORDER],
        ordered=True
    )
    combined["metric"] = pd.Categorical(
        combined["metric"],
        categories=["Distance to Origin", "Distance to Bias Point"],
        ordered=True
    )

    return combined


def create_figure():
    """Create the full publication figure."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = load_and_combine_data()

    # Figure dimensions
    # Width: 3.5 inches (journal column)
    # Height: We want data panels to be 3/4, but plotnine doesn't easily do whitespace
    # So we'll make the figure taller and crop/add space in post
    fig_width = 3.5
    fig_height = 5.5  # Data + legend, no illustration space

    p = (
        ggplot(df, aes(x="depth", y="distance", color="model"))
        + geom_line(size=0.5, alpha=0.8)
        + geom_point(size=1.0, alpha=0.9)
        + facet_grid("dataset_label ~ metric", scales="free")
        + scale_x_log10(
            breaks=[1, 10, 100, 1000],
            labels=["1", "10", "100", "1k"]
        )
        + scale_color_manual(values=KL_COLORS, name="KL Weight")
        + labs(x="UMI Depth", y="")
        + theme_nxn()
        + theme(
            figure_size=(fig_width, fig_height),
            strip_text_y=element_text(size=6, rotation=0, ha="left", multialignment="left"),
            strip_text_x=element_text(size=8, weight="bold"),
            axis_text=element_text(size=6),
            axis_title=element_text(size=8),
            axis_text_x=element_text(rotation=0),
            legend_position="bottom",
            legend_direction="horizontal",
            legend_text=element_text(size=6),
            legend_title=element_text(size=7),
            legend_box_margin=0,
            legend_key_size=12,
            panel_spacing_x=0.15,
            panel_spacing_y=0.08,
            plot_margin_top=0.02,
        )
        + guides(color=guide_legend(nrow=2))
    )

    # Save
    p.save(f"{OUTPUT_DIR}/fig_bias_point_problem.pdf", width=fig_width, height=fig_height, dpi=300)
    p.save(f"{OUTPUT_DIR}/fig_bias_point_problem.png", width=fig_width, height=fig_height, dpi=300)
    print(f"Saved to {OUTPUT_DIR}/fig_bias_point_problem.pdf")


if __name__ == "__main__":
    create_figure()
