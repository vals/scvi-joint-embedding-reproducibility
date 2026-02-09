"""
Collect all embedding metrics results into a master CSV file.

Combines:
- Bias point (distance to bias)
- Centering (distance to origin)
- Cluster accuracy
- Condition accuracy
- Sample accuracy

For all model variants (including KL ablation), datasets, and thinning depths.
"""

import pandas as pd
from pathlib import Path

ABLATION_DIR = Path("/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Blog/260116 - d - SCVI joint embedding/ablation")

DATASETS = [
    "OMIX002221",
    "GSE310923",
    "GSE308009",
    "GSE282881",
    "GSE288481",
    "GSE288761",
]

# Model variant metrics (per-dataset files)
METRICS = {
    "bias_point": {
        "filename": "bias_point_results.csv",
        "value_col": "distance_to_bias",
        "alt_value_col": "mean_dist_to_bias",  # for low depths
        "std_col": "distance_std",
        "alt_std_col": "std_dist_to_bias",
    },
    "centering": {
        "filename": "centering_results.csv",
        "value_col": "mean_dist_to_origin",
        "std_col": "std_dist_to_origin",
    },
    "cluster_accuracy": {
        "filename": "cluster_accuracy_results.csv",
        "value_col": "accuracy",
        "std_col": "accuracy_std",
    },
    "condition_accuracy": {
        "filename": "condition_accuracy_results.csv",
        "value_col": "accuracy",
        "std_col": "accuracy_std",
    },
    "sample_accuracy": {
        "filename": "sample_accuracy_results.csv",
        "value_col": "accuracy",
        "std_col": "accuracy_std",
    },
}

# KL ablation metrics (combined files or per-dataset)
KL_METRICS = {
    "bias_point": {
        "combined_file": "kl_bias_point_all.csv",
        "value_col": "mean_dist_to_bias",
        "std_col": "std_dist_to_bias",
    },
    "centering": {
        "combined_file": "kl_centering_all.csv",
        "value_col": "mean_dist_to_origin",
        "std_col": "std_dist_to_origin",
    },
    "cluster_accuracy": {
        "per_dataset_file": "kl_weight_ablation_results.csv",
        "value_col": "accuracy",
        "std_col": "accuracy_std",
    },
    "condition_accuracy": {
        "combined_file": "kl_condition_accuracy_all.csv",
        "value_col": "accuracy",
        "std_col": "accuracy_std",
    },
    "sample_accuracy": {
        "per_dataset_file": "kl_sample_accuracy_results.csv",
        "value_col": "accuracy",
        "std_col": "accuracy_std",
    },
}


def load_metric(metric_name, metric_config):
    """Load a single metric from all datasets (model variants)."""
    all_dfs = []

    for dataset in DATASETS:
        filepath = ABLATION_DIR / "datasets" / dataset / "results" / "model_variants" / metric_config["filename"]

        if not filepath.exists():
            print(f"  Missing: {dataset} / {metric_name}")
            continue

        df = pd.read_csv(filepath)

        # Standardize value column
        value_col = metric_config["value_col"]
        alt_value_col = metric_config.get("alt_value_col")

        if alt_value_col and alt_value_col in df.columns:
            # Use primary column, fill missing with alternative
            df["value"] = df[value_col].fillna(df[alt_value_col])
        else:
            df["value"] = df[value_col]

        # Standardize std column
        std_col = metric_config["std_col"]
        alt_std_col = metric_config.get("alt_std_col")

        if alt_std_col and alt_std_col in df.columns:
            df["value_std"] = df[std_col].fillna(df[alt_std_col]) if std_col in df.columns else df[alt_std_col]
        elif std_col in df.columns:
            df["value_std"] = df[std_col]
        else:
            df["value_std"] = None

        # Add metric name
        df["metric"] = metric_name

        # Keep only standard columns
        df = df[["dataset", "model", "depth", "metric", "value", "value_std"]]
        all_dfs.append(df)

    if all_dfs:
        return pd.concat(all_dfs, ignore_index=True)
    return pd.DataFrame()


def load_kl_metric(metric_name, metric_config):
    """Load a single metric for KL ablation variants."""
    all_dfs = []

    if "combined_file" in metric_config:
        # Load from combined file
        filepath = ABLATION_DIR / metric_config["combined_file"]
        if not filepath.exists():
            print(f"  Missing KL combined file: {metric_name}")
            return pd.DataFrame()

        df = pd.read_csv(filepath)
        df["value"] = df[metric_config["value_col"]]
        if metric_config["std_col"] in df.columns:
            df["value_std"] = df[metric_config["std_col"]]
        else:
            df["value_std"] = None
        df["metric"] = metric_name
        df = df[["dataset", "model", "depth", "metric", "value", "value_std"]]
        all_dfs.append(df)

    elif "per_dataset_file" in metric_config:
        # Load from per-dataset files
        for dataset in DATASETS:
            filepath = ABLATION_DIR / "datasets" / dataset / "results" / metric_config["per_dataset_file"]
            if not filepath.exists():
                print(f"  Missing KL: {dataset} / {metric_name}")
                continue

            df = pd.read_csv(filepath)
            df["value"] = df[metric_config["value_col"]]
            if metric_config["std_col"] in df.columns:
                df["value_std"] = df[metric_config["std_col"]]
            else:
                df["value_std"] = None
            df["metric"] = metric_name
            df = df[["dataset", "model", "depth", "metric", "value", "value_std"]]
            all_dfs.append(df)

    if all_dfs:
        return pd.concat(all_dfs, ignore_index=True)
    return pd.DataFrame()


def main():
    print("Collecting embedding metrics...")
    print("=" * 60)

    all_metrics = []

    # Load model variant metrics
    print("\n--- Model Variants ---")
    for metric_name, metric_config in METRICS.items():
        print(f"\nLoading {metric_name}...")
        df = load_metric(metric_name, metric_config)
        if len(df) > 0:
            print(f"  Loaded {len(df)} rows from {df['dataset'].nunique()} datasets")
            all_metrics.append(df)
        else:
            print(f"  No data found")

    # Load KL ablation metrics
    print("\n--- KL Ablation Variants ---")
    for metric_name, metric_config in KL_METRICS.items():
        print(f"\nLoading KL {metric_name}...")
        df = load_kl_metric(metric_name, metric_config)
        if len(df) > 0:
            # Filter to only KL variants (exclude Reference which is already in model variants)
            kl_models = [m for m in df["model"].unique() if m.startswith("KL=")]
            df = df[df["model"].isin(kl_models)]
            print(f"  Loaded {len(df)} rows from {df['dataset'].nunique()} datasets")
            all_metrics.append(df)
        else:
            print(f"  No data found")

    # Combine all metrics
    master_df = pd.concat(all_metrics, ignore_index=True)

    # Sort for readability
    master_df = master_df.sort_values(["metric", "dataset", "model", "depth"])

    # Save
    output_path = ABLATION_DIR / "all_metrics.csv"
    master_df.to_csv(output_path, index=False)

    print("\n" + "=" * 60)
    print(f"Saved master file to: {output_path}")
    print(f"Total rows: {len(master_df)}")
    print(f"\nUnique models: {sorted(master_df['model'].unique())}")
    print(f"\nSummary by metric:")
    print(master_df.groupby("metric")["dataset"].nunique().to_string())

    # Print pivot summary
    print("\n\nMetrics x Datasets coverage:")
    coverage = master_df.groupby(["metric", "dataset"]).size().unstack(fill_value=0)
    print(coverage.to_string())


if __name__ == "__main__":
    main()
