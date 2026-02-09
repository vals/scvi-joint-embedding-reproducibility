"""Generate Typst tables from reconstruction metrics CSV."""

import pandas as pd
from pathlib import Path

INPUT_CSV = Path(__file__).parent.parent / "results" / "reconstruction_metrics.csv"
OUTPUT_DIR = Path(__file__).parent.parent / "results"

# Column configuration: (csv_column, display_label, lower_is_better)
METRICS = [
    ("abs_log2_fold_change", "|log₂(μ/x)|", True),   # Lower = less bias
    ("log2_fold_change", "log₂(μ/x)", "abs"),        # Closer to 0 is better
    ("nll_per_gene_nonzero", "NLL (nz)", True),      # Lower = better fit
    ("nll_per_gene_zero", "NLL (z)", True),          # Lower = better fit
    ("nll_per_gene_all", "NLL (all)", True),         # Lower = better fit
    ("correlation_all_cells", "r (all)", False),     # Higher = better
    ("correlation_nonzero", "r (nz)", False),        # Higher = better
]

# Models to exclude from output
EXCLUDE_MODELS = {"Baseline: Constant rate"}

# Models that should show 0.000 for correlation columns instead of missing
ZERO_CORRELATION_MODELS = {
    "Predict ~0",
    "Gene mean (const)",
}

# Model display names (shorter for table)
MODEL_NAMES = {
    "Baseline: Predict ~0": "Predict ~0",
    "Baseline: Gene mean × lib": "Gene mean × lib",
    "Baseline: Gene mean (constant)": "Gene mean (const)",
    "Reference": "Reference SCVI",
    "JointEmbed w=0.1": "JointEmbed 0.1",
    "JointEmbed w=1": "JointEmbed 1",
    "JointEmbed w=10": "JointEmbed 10",
    "JointEmbed w=100": "JointEmbed 100",
    "JointEmbed w=1000": "JointEmbed 1000",
    "ThinnedSCVI": "Thinned SCVI",
    "DeterministicThinned": "Det. Thinned",
    "NonZeroSCVI": "NonZero SCVI",
    "KL=0.1x": "KL 0.1×",
    "KL=1x": "KL 1×",
    "KL=10x": "KL 10×",
    "KL=100x": "KL 100×",
    "KL=1000x": "KL 1000×",
}

# Dataset order and display names
DATASETS = [
    ("OMIX002221", "OMIX002221"),
    ("GSE310923", "GSE310923"),
    ("GSE308009", "GSE308009"),
    ("GSE282881", "GSE282881"),
    ("GSE288481", "GSE288481"),
    ("GSE288761", "GSE288761"),
]

# Model categories for adding separators
MODEL_CATEGORIES = {
    "baselines": ["Predict ~0", "Gene mean × lib", "Gene mean (const)"],
    "reference": ["Reference SCVI"],
    "thinned": ["Thinned SCVI", "Det. Thinned"],
    "jointembed": [
        "JointEmbed 0.1",
        "JointEmbed 1",
        "JointEmbed 10",
        "JointEmbed 100",
        "JointEmbed 1000",
    ],
    "kl_ablation": ["KL 0.1×", "KL 1×", "KL 10×", "KL 100×", "KL 1000×"],
}

# Table configurations: (filename, categories_to_include)
TABLE_CONFIGS = [
    (
        "reconstruction_table_model_variants.typ",
        ["baselines", "reference", "thinned", "jointembed"],
    ),
    (
        "reconstruction_table_kl_ablation.typ",
        ["baselines", "reference", "kl_ablation"],
    ),
]

# Number of datasets per page
DATASETS_PER_PAGE = 3


def format_value(val, metric):
    """Format a value for display."""
    if pd.isna(val):
        return "—"
    # Format based on metric type
    if "nll" in metric:
        return f"{val:.2f}"
    elif "correlation" in metric:
        return f"{val:.3f}"
    else:
        return f"{val:.2f}"


def get_category_for_model(model_name):
    """Return the category name for a model."""
    for category, models in MODEL_CATEGORIES.items():
        if model_name in models:
            return category
    return None


def get_models_for_categories(categories):
    """Get flat list of model names for given categories, preserving order."""
    models = []
    for cat in categories:
        models.extend(MODEL_CATEGORIES.get(cat, []))
    return models


def get_model_sort_key(model_name, include_categories):
    """Get sort key for a model based on category order."""
    models_ordered = get_models_for_categories(include_categories)
    try:
        return models_ordered.index(model_name)
    except ValueError:
        return 999


def find_best_values(dataset_models):
    """Find the best value for each metric among the dataset models.

    Returns a dict mapping metric_col -> best_value.
    """
    best_values = {}

    for metric_col, _, lower_is_better in METRICS:
        values = []
        for row, model_name in dataset_models:
            # Skip "Predict ~0" for NLL (z) since it's minimal by definition
            if model_name == "Predict ~0" and metric_col == "nll_per_gene_zero":
                continue

            val = row[metric_col]
            # Handle special case for correlation baselines
            if (
                model_name in ZERO_CORRELATION_MODELS
                and "correlation" in metric_col
                and pd.isna(val)
            ):
                val = 0.0
            if not pd.isna(val):
                values.append(val)

        if not values:
            best_values[metric_col] = None
            continue

        if lower_is_better == "abs":
            # Closest to 0 is best
            best_values[metric_col] = min(values, key=abs)
        elif lower_is_better:
            best_values[metric_col] = min(values)
        else:
            best_values[metric_col] = max(values)

    return best_values


def is_best_value(val, best_val, metric_col):
    """Check if val equals the best value for this metric."""
    if best_val is None or pd.isna(val):
        return False

    # Find the metric config
    for m_col, _, lower_is_better in METRICS:
        if m_col == metric_col:
            if lower_is_better == "abs":
                return abs(val) == abs(best_val)
            else:
                return val == best_val
    return False


def generate_single_table(df, include_categories, datasets_subset):
    """Generate a single Typst table for specified categories and datasets."""
    lines = []
    include_models = set(get_models_for_categories(include_categories))

    n_cols = len(METRICS) + 1  # +1 for model column

    # Table header
    lines.append("#table(")
    lines.append(f"  columns: {n_cols},")
    lines.append(f"  align: (left,) + (right,) * {len(METRICS)},")
    lines.append("  stroke: none,")
    lines.append("  inset: (x: 6pt, y: 4pt),")
    lines.append("")

    # Header row
    lines.append("  table.header(")
    lines.append("    [*Model*],")
    for _, label, _ in METRICS:
        lines.append(f"    [*{label}*],")
    lines.append("  ),")
    lines.append("  table.hline(stroke: 0.5pt),")
    lines.append("")

    # Data rows grouped by dataset
    datasets_with_data = 0
    for dataset_id, dataset_label in datasets_subset:
        dataset_df = df[df["dataset"] == dataset_id]

        if dataset_df.empty:
            continue

        # Check if any models in this dataset match our filter
        dataset_models = []
        for _, row in dataset_df.iterrows():
            if row["model"] in EXCLUDE_MODELS:
                continue
            model_name = MODEL_NAMES.get(row["model"], row["model"])
            if model_name in include_models:
                dataset_models.append((row, model_name))

        if not dataset_models:
            continue

        # Sort by category order
        dataset_models.sort(key=lambda x: get_model_sort_key(x[1], include_categories))

        # Find best values for this dataset
        best_values = find_best_values(dataset_models)

        # Add separator before dataset (except first)
        if datasets_with_data > 0:
            lines.append("  table.hline(stroke: 0.5pt),")
            lines.append("")

        datasets_with_data += 1

        # Dataset section header (spans all columns)
        lines.append(
            f"  table.cell(colspan: {n_cols}, fill: luma(240))[*{dataset_label}*],"
        )

        prev_category = None

        # Model rows
        for row, model_name in dataset_models:
            current_category = get_category_for_model(model_name)

            # Add horizontal line between categories
            if (
                prev_category is not None
                and current_category is not None
                and current_category != prev_category
            ):
                lines.append("  table.hline(stroke: 0.3pt + luma(180)),")

            prev_category = current_category

            cells = [f"[{model_name}]"]
            for metric_col, _, _ in METRICS:
                val = row[metric_col]
                # Use 0.000 for correlation columns for certain baselines
                if (
                    model_name in ZERO_CORRELATION_MODELS
                    and "correlation" in metric_col
                    and pd.isna(val)
                ):
                    display_val = 0.0
                    formatted = "0.000"
                else:
                    display_val = val
                    formatted = format_value(val, metric_col)

                # Bold if this is the best value
                if is_best_value(display_val, best_values.get(metric_col), metric_col):
                    formatted = f"*{formatted}*"

                cells.append(f"[{formatted}]")
            lines.append(f"  {', '.join(cells)},")

    lines.append(")")
    return "\n".join(lines)


def generate_typst_tables(df, include_categories):
    """Generate Typst tables with pagebreaks between groups of datasets."""
    sections = []

    # Split datasets into groups
    for i in range(0, len(DATASETS), DATASETS_PER_PAGE):
        datasets_subset = DATASETS[i : i + DATASETS_PER_PAGE]
        table = generate_single_table(df, include_categories, datasets_subset)
        sections.append(table)

    # Join with pagebreaks
    return "\n\n#pagebreak()\n\n".join(sections)


def main():
    if not INPUT_CSV.exists():
        print(f"Error: Input CSV not found: {INPUT_CSV}")
        return 1

    df = pd.read_csv(INPUT_CSV)
    print(f"Read {len(df)} rows from {INPUT_CSV}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for filename, categories in TABLE_CONFIGS:
        output_path = OUTPUT_DIR / filename
        typst_code = generate_typst_tables(df, categories)
        output_path.write_text(typst_code)
        print(f"Generated: {output_path}")
        print(f"  Categories: {categories}")
        print(f"  Size: {len(typst_code)} characters")
        print()

    return 0


if __name__ == "__main__":
    exit(main())
