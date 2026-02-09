"""
Generate representative ablation table for paper.

Creates a compact table showing:
- Embedding metrics: Cluster accuracy, Condition accuracy at 100 and 1000 UMI
- Reconstruction metrics: NLL (nz), r (nz)

For dataset OMIX002221 (Mouse spleen) with key model variants.
"""

import pandas as pd
from pathlib import Path

ABLATION_DIR = Path("/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Blog/260116 - d - SCVI joint embedding/ablation")

# Key models for the main-text table
MODEL_ORDER = [
    "Reference",
    "KL=1000x",
    "ThinnedSCVI",
    "JointEmbed (no recon)",
    "JointEmbed w=100",
]

# Display names for models
MODEL_DISPLAY = {
    "Reference": "Reference SCVI",
    "KL=1000x": "KL=1000×",
    "ThinnedSCVI": "ThinnedSCVI",
    "JointEmbed (no recon)": "#box[JointEmbed(no recon)]",
    "JointEmbed w=100": "#box[JointEmbed($w$ = 100)]",
}


def load_embedding_metrics():
    """Load and pivot embedding metrics for OMIX002221."""
    df = pd.read_csv(ABLATION_DIR / "all_metrics.csv")
    omix = df[df["dataset"] == "OMIX002221"]

    # Cluster accuracy
    cluster = omix[omix["metric"] == "cluster_accuracy"]
    cluster = cluster[cluster["depth"].isin([100, 1000])]
    cluster_pivot = cluster.pivot(index="model", columns="depth", values="value")
    cluster_pivot.columns = ["cluster_100", "cluster_1000"]

    # Condition accuracy
    condition = omix[omix["metric"] == "condition_accuracy"]
    condition = condition[condition["depth"].isin([100, 1000])]
    condition_pivot = condition.pivot(index="model", columns="depth", values="value")
    condition_pivot.columns = ["condition_100", "condition_1000"]

    return cluster_pivot, condition_pivot


def load_reconstruction_metrics():
    """Load reconstruction metrics for OMIX002221."""
    df = pd.read_csv(ABLATION_DIR / "results" / "reconstruction_metrics.csv")
    omix = df[df["dataset"] == "OMIX002221"]

    # Filter to actual models (exclude baselines)
    omix = omix[omix["model"].isin(MODEL_ORDER)]

    # Select columns
    recon = omix[["model", "nll_per_gene_nonzero", "correlation_nonzero"]].copy()
    recon = recon.set_index("model")
    recon.columns = ["nll_nz", "r_nz"]

    return recon


def generate_typst_table(table_df):
    """Generate Typst table markup wrapped in a full-width figure."""

    # Filter to only models in MODEL_ORDER
    valid_models = [m for m in MODEL_ORDER if m in table_df.index]
    filtered_df = table_df.loc[valid_models]

    # Find best values per column (higher is better, except NLL where lower is better)
    best = {
        "cluster_100": filtered_df["cluster_100"].max(),
        "cluster_1000": filtered_df["cluster_1000"].max(),
        "condition_100": filtered_df["condition_100"].max(),
        "condition_1000": filtered_df["condition_1000"].max(),
        "nll_nz": filtered_df["nll_nz"].min(),  # lower is better
        "r_nz": filtered_df["r_nz"].max(),
    }

    def format_cell(val, col, decimals):
        """Format value, bolding if it's the best."""
        if pd.isna(val):
            return "—"
        formatted = f"{val:.{decimals}f}"
        if col in best and not pd.isna(best[col]):
            if abs(val - best[col]) < 1e-6:
                return f"*{formatted}*"
        return formatted

    lines = [
        "#figure(",
        "  table(",
        "    columns: 7,",
        "    align: (left,) + (center,) * 6,",
        "    stroke: none,",
        "    inset: (x: 4pt, y: 4pt),",
        "",
        "    // Two-row header with angled grouped columns",
        "    [],",
        "    table.cell(colspan: 2)[#rotate(-45deg, reflow: true)[*Cluster Acc.*]],",
        "    table.cell(colspan: 2)[#rotate(-45deg, reflow: true)[*Condition Acc.*]],",
        "    table.cell(colspan: 2)[#rotate(-45deg, reflow: true)[*Reconstruction*]],",
        "    [*Model*], [\\@100], [\\@1k], [\\@100], [\\@1k], [NLL], [r],",
        "    table.hline(stroke: 0.5pt),",
        "",
    ]

    for model in MODEL_ORDER:
        if model not in table_df.index:
            continue

        row = table_df.loc[model]
        display_name = MODEL_DISPLAY.get(model, model)

        c100 = format_cell(row.get("cluster_100"), "cluster_100", 3)
        c1000 = format_cell(row.get("cluster_1000"), "cluster_1000", 3)
        cond100 = format_cell(row.get("condition_100"), "condition_100", 3)
        cond1000 = format_cell(row.get("condition_1000"), "condition_1000", 3)
        nll = format_cell(row.get("nll_nz"), "nll_nz", 2)
        r = format_cell(row.get("r_nz"), "r_nz", 3)

        lines.append(f"    [{display_name}], [{c100}], [{c1000}], [{cond100}], [{cond1000}], [{nll}], [{r}],")

    lines.append("  ),")
    lines.append("  caption: [Representative ablation results on OMIX002221 (Mouse spleen). Cluster accuracy and condition accuracy at 100 and 1000 UMI depth, plus reconstruction metrics (NLL and correlation on non-zero entries).],")
    # Removed placement: bottom so table flows naturally after the figure
    lines.append(") <tbl-ablation>")
    return "\n".join(lines)


def main():
    print("Loading data...")

    # Load all metrics
    cluster_pivot, condition_pivot = load_embedding_metrics()
    recon = load_reconstruction_metrics()

    # Merge all
    table = cluster_pivot.join(condition_pivot, how="outer")
    table = table.join(recon, how="outer")

    # Add JointEmbed (no recon) if missing from reconstruction
    if "JointEmbed (no recon)" not in table.index:
        embed_df = pd.read_csv(ABLATION_DIR / "all_metrics.csv")
        omix = embed_df[(embed_df["dataset"] == "OMIX002221") &
                        (embed_df["model"] == "JointEmbed (no recon)")]

        if len(omix) > 0:
            cluster = omix[(omix["metric"] == "cluster_accuracy") & (omix["depth"].isin([100, 1000]))]
            condition = omix[(omix["metric"] == "condition_accuracy") & (omix["depth"].isin([100, 1000]))]

            new_row = pd.Series({
                "cluster_100": cluster[cluster["depth"] == 100]["value"].values[0] if len(cluster[cluster["depth"] == 100]) > 0 else None,
                "cluster_1000": cluster[cluster["depth"] == 1000]["value"].values[0] if len(cluster[cluster["depth"] == 1000]) > 0 else None,
                "condition_100": condition[condition["depth"] == 100]["value"].values[0] if len(condition[condition["depth"] == 100]) > 0 else None,
                "condition_1000": condition[condition["depth"] == 1000]["value"].values[0] if len(condition[condition["depth"] == 1000]) > 0 else None,
                "nll_nz": None,
                "r_nz": None,
            }, name="JointEmbed (no recon)")
            table = pd.concat([table, new_row.to_frame().T])

    # Filter to key models only
    table = table[table.index.isin(MODEL_ORDER)]

    print(f"Table has {len(table)} models")
    print(f"Columns: {list(table.columns)}")

    # Generate Typst
    typst_output = generate_typst_table(table)

    # Save
    output_path = ABLATION_DIR / "results" / "representative_ablation_table.typ"
    with open(output_path, "w") as f:
        f.write(typst_output)
    print(f"Saved Typst table to: {output_path}")

    # Also save CSV for reference
    csv_path = ABLATION_DIR / "results" / "representative_ablation_table.csv"
    table_out = table.reset_index()
    table_out = table_out.rename(columns={"index": "model"})
    table_out["model_order"] = table_out["model"].apply(lambda x: MODEL_ORDER.index(x) if x in MODEL_ORDER else 999)
    table_out = table_out.sort_values("model_order").drop(columns=["model_order"])
    col_order = ["model", "cluster_100", "cluster_1000", "condition_100", "condition_1000", "nll_nz", "r_nz"]
    table_out = table_out[[c for c in col_order if c in table_out.columns]]
    table_out.to_csv(csv_path, index=False)
    print(f"Saved CSV to: {csv_path}")

    # Print preview
    print("\nTable preview:")
    print(table_out.to_string(index=False))


if __name__ == "__main__":
    main()
