"""
Consolidate reconstruction NLL results from markdown files into CSV.

Parses the markdown tables in notes/reconstruction_nll_results_*.md
and creates a single consolidated CSV file.
"""

import re
from pathlib import Path
import pandas as pd

NOTES_DIR = Path(__file__).parent.parent.parent / "notes"
OUTPUT_DIR = Path(__file__).parent.parent / "results"

DATASETS = [
    "OMIX002221",
    "GSE310923",
    "GSE308009",
    "GSE282881",
    "GSE288481",
    "GSE288761",
]

# Standardize model names
MODEL_NAME_MAP = {
    "Predict ~0 (μ=1e-6)": "Baseline: Predict ~0",
    "Gene mean × library size": "Baseline: Gene mean × lib",
    "Gene mean (constant)": "Baseline: Gene mean (constant)",
    "SCVI reference": "Reference",
    "w=0.1": "JointEmbed w=0.1",
    "w=1": "JointEmbed w=1",
    "w=10": "JointEmbed w=10",
    "w=100": "JointEmbed w=100",
    "w=1000": "JointEmbed w=1000",
    "Thinned SCVI": "ThinnedSCVI",
    "Deterministic Thinned": "DeterministicThinned",
    "NonZero SCVI": "NonZeroSCVI",
    "KL=0.1x": "KL=0.1x",
    "KL=1x (baseline)": "KL=1x",
    "KL=10x": "KL=10x",
    "KL=100x": "KL=100x",
    "KL=1000x": "KL=1000x",
    "Constant rate": "Baseline: Constant rate",
}


def parse_value(s):
    """Parse a table cell value, handling bold markers and dashes."""
    s = s.strip()
    # Remove bold markers
    s = s.replace("**", "")
    # Handle empty/dash values
    if s in ["-", ""]:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_markdown_table(lines):
    """Parse a markdown table into a list of dicts."""
    rows = []
    headers = None

    for line in lines:
        line = line.strip()
        if not line.startswith("|"):
            continue

        # Skip separator lines (lines with only dashes, colons, pipes, spaces)
        if re.match(r"^\|[\s\-:|]+\|$", line):
            continue

        # Skip horizontal rule lines
        if line.startswith("| ---"):
            continue

        # Replace escaped pipes with a placeholder before splitting
        line_escaped = line.replace("\\|", "PIPE_PLACEHOLDER")

        # Split cells
        cells = [c.strip().replace("PIPE_PLACEHOLDER", "|") for c in line_escaped.split("|")[1:-1]]

        if headers is None:
            headers = cells
            continue

        # Skip section headers (bold text with no data)
        if cells[0].startswith("**") and all(c == "" for c in cells[1:]):
            continue

        # Skip separator rows in the data
        if cells[0].strip().startswith("---"):
            continue

        rows.append(dict(zip(headers, cells)))

    return rows


def extract_nll_table(content):
    """Extract the NLL summary table from markdown content."""
    # Find the summary table section
    lines = content.split("\n")
    in_table = False
    table_lines = []

    for i, line in enumerate(lines):
        if "## Summary Table" in line:
            in_table = True
            continue
        if in_table:
            if line.startswith("|"):
                table_lines.append(line)
            elif table_lines and not line.startswith("|") and line.strip() and not line.startswith("#"):
                # End of table
                break

    return parse_markdown_table(table_lines)


def extract_correlation_table(content):
    """Extract the correlation results table from markdown content."""
    lines = content.split("\n")
    in_table = False
    table_lines = []

    for i, line in enumerate(lines):
        if "### Correlation Results" in line:
            in_table = True
            continue
        if in_table:
            if line.startswith("|"):
                table_lines.append(line)
            elif table_lines and not line.startswith("|") and line.strip() and not line.startswith("#"):
                break

    return parse_markdown_table(table_lines)


def process_dataset(dataset):
    """Process a single dataset's markdown file."""
    md_path = NOTES_DIR / f"reconstruction_nll_results_{dataset}.md"

    if not md_path.exists():
        print(f"  Warning: {md_path} not found")
        return [], []

    content = md_path.read_text()

    # Extract NLL metrics
    nll_rows = extract_nll_table(content)
    nll_results = []

    for row in nll_rows:
        model_raw = row.get("Model", "")
        model = MODEL_NAME_MAP.get(model_raw, model_raw)

        if not model or model.startswith("**"):
            continue

        nll_results.append({
            "dataset": dataset,
            "model": model,
            "abs_log2_fold_change": parse_value(row.get("|log2(μ/x)|", "")),
            "log2_fold_change": parse_value(row.get("log2(μ/x)", "")),
            "nll_per_gene_nonzero": parse_value(row.get("NLL/gene (nz)", "")),
            "nll_per_gene_zero": parse_value(row.get("NLL/gene (z)", "")),
            "nll_per_gene_all": parse_value(row.get("NLL/gene (all)", "")),
        })

    # Extract correlation metrics
    corr_rows = extract_correlation_table(content)
    corr_results = []

    for row in corr_rows:
        model_raw = row.get("Model", "")
        model = MODEL_NAME_MAP.get(model_raw, model_raw)

        if not model or model.startswith("**"):
            continue

        corr_results.append({
            "dataset": dataset,
            "model": model,
            "correlation_all_cells": parse_value(row.get("All Cells", "")),
            "correlation_nonzero": parse_value(row.get("Non-Zero", "")),
        })

    return nll_results, corr_results


def main():
    print("Consolidating reconstruction results from markdown files...")
    print(f"Notes directory: {NOTES_DIR}")
    print()

    all_nll = []
    all_corr = []

    for dataset in DATASETS:
        print(f"Processing {dataset}...")
        nll_results, corr_results = process_dataset(dataset)
        all_nll.extend(nll_results)
        all_corr.extend(corr_results)
        print(f"  NLL rows: {len(nll_results)}, Correlation rows: {len(corr_results)}")

    # Create dataframes
    df_nll = pd.DataFrame(all_nll)
    df_corr = pd.DataFrame(all_corr)

    # Merge NLL and correlation results
    df_merged = pd.merge(df_nll, df_corr, on=["dataset", "model"], how="outer")

    # Sort by dataset and model
    model_order = [
        "Baseline: Predict ~0",
        "Baseline: Gene mean × lib",
        "Baseline: Gene mean (constant)",
        "Baseline: Constant rate",
        "Reference",
        "JointEmbed w=0.1",
        "JointEmbed w=1",
        "JointEmbed w=10",
        "JointEmbed w=100",
        "JointEmbed w=1000",
        "ThinnedSCVI",
        "DeterministicThinned",
        "NonZeroSCVI",
        "KL=0.1x",
        "KL=1x",
        "KL=10x",
        "KL=100x",
        "KL=1000x",
    ]

    df_merged["model_order"] = df_merged["model"].apply(
        lambda x: model_order.index(x) if x in model_order else 999
    )
    df_merged = df_merged.sort_values(["dataset", "model_order"]).drop(columns=["model_order"])

    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "reconstruction_metrics.csv"
    df_merged.to_csv(output_path, index=False)

    print()
    print(f"Saved consolidated results to: {output_path}")
    print(f"Total rows: {len(df_merged)}")
    print()

    # Print summary
    print("Models found:")
    for model in df_merged["model"].unique():
        count = len(df_merged[df_merged["model"] == model])
        print(f"  {model}: {count} datasets")

    print()
    print("Preview:")
    print(df_merged.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
