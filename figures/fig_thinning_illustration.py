"""
Simple illustration of binomial thinning effect on count distributions.

Three small histograms showing counts shifting left and zeros accumulating
as UMI depth decreases.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Match theme_nxn font
plt.rcParams["font.sans-serif"] = ["Helvetica", "DejaVu Sans", "Arial"]
plt.rcParams["font.family"] = "sans-serif"

OUTPUT_DIR = "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Blog/260116 - d - SCVI joint embedding/figures"


def simulate_thinning():
    """Simulate counts and apply binomial thinning."""
    rng = np.random.default_rng(42)

    # Simulate ~5000 counts from a negative binomial (realistic scRNA-seq)
    # Use moderate mean so the distribution is visible in 0-10 range
    n_counts = 5000
    counts = rng.negative_binomial(n=2, p=0.3, size=n_counts)

    # Original: keep as is
    # Thinned: binomial sampling with p (simulating lower capture)
    thin_moderate = rng.binomial(counts, p=0.3)
    thin_heavy = rng.binomial(counts, p=0.05)

    return counts, thin_moderate, thin_heavy


def create_figure():
    rng = np.random.default_rng(42)
    counts, thin_mod, thin_heavy = simulate_thinning()

    panels = [
        ("Original", counts),
        ("Moderate\nthinning", thin_mod),
        ("Heavy\nthinning", thin_heavy),
    ]

    max_count = 12  # Show counts 0 through this value
    bins = np.arange(0, max_count + 2) - 0.5  # Bin edges centered on integers

    fig_width = 3.5
    fig_height = 0.8

    fig = plt.figure(figsize=(fig_width, fig_height))

    # 3 histogram panels with small gaps for arrows
    gs = gridspec.GridSpec(1, 5, figure=fig,
                           width_ratios=[1, 0.15, 1, 0.15, 1],
                           wspace=0.05)

    # Compute y-limit: use the non-zero portion to set scale,
    # then truncate the zero bar
    all_hists = []
    for _, data in panels:
        hist, _ = np.histogram(data, bins=bins)
        all_hists.append(hist)

    # Find max of non-zero bins (index 1+) across all panels for consistent y-scale
    max_nonzero_freq = max(h[1:].max() for h in all_hists)
    # Let zero bar be truncated — set ylim to ~1.5x the max non-zero frequency
    y_max = max_nonzero_freq * 1.8

    bar_color = "#242323"  # off-black from theme_nxn

    for i, (label, data) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i * 2])

        hist, _ = np.histogram(data, bins=bins)
        x_vals = np.arange(0, max_count + 1)

        ax.bar(x_vals, hist, width=0.7, color=bar_color, alpha=1.0, linewidth=0)

        ax.set_xlim(-0.8, max_count + 0.8)
        ax.set_ylim(0, y_max)

        ax.set_xticks([0, 5, 10])
        ax.tick_params(labelsize=6, length=2, pad=1)

        # Panel label in top-right corner inside axes
        ax.text(0.97, 0.95, label, transform=ax.transAxes,
                fontsize=6, ha="right", va="top", multialignment="right")
        if i == 1:
            ax.set_xlabel("Counts", fontsize=7, labelpad=2)
        else:
            ax.set_xlabel("", fontsize=7)

        # Minimal spines
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.5)
        ax.spines["bottom"].set_linewidth(0.5)

        # Y-axis: label on first panel, no tick labels on any
        ax.set_yticklabels([])
        if i == 0:
            ax.set_ylabel("Frequency", fontsize=7, labelpad=2)
        else:
            ax.spines["left"].set_visible(False)
            ax.tick_params(left=False)

    # Right-pointing triangles between panels
    for arrow_idx in [1, 3]:
        ax_arrow = fig.add_subplot(gs[0, arrow_idx])
        ax_arrow.axis("off")
        ax_arrow.plot(0.5, 0.4, marker=">", color="#666666",
                      markersize=6, transform=ax_arrow.transAxes,
                      clip_on=False)

    fig.suptitle("Binomial thinning", fontsize=8, x=0.02, ha="left", y=1.15)

    plt.savefig(f"{OUTPUT_DIR}/fig_thinning_illustration.pdf",
                dpi=300, bbox_inches="tight")
    plt.savefig(f"{OUTPUT_DIR}/fig_thinning_illustration.png",
                dpi=300, bbox_inches="tight")
    print(f"Saved to {OUTPUT_DIR}/fig_thinning_illustration.pdf")
    plt.close(fig)


if __name__ == "__main__":
    create_figure()
