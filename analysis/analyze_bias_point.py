"""
Analyze encoder bias point and embedding stability under thinning.

Usage:
    python analyze_bias_point.py OMIX002221
    python analyze_bias_point.py GSE310923

Outputs:
- bias_point_thinned.csv: Metrics at various thinning depths
"""

import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import sys
from pathlib import Path

sys.path.insert(0, "/Users/val/Documents/Software/scvi-joint-embedding/src")

import anndata as ad
import numpy as np
import pandas as pd
import scvi

# Dataset configurations
DATASETS = {
    "OMIX002221": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/OMIX002221/OMIX002221.h5ad",
    },
    "GSE310923": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/GSE310923/GSE310923_PBMC.h5ad",
    },
}

# Models to evaluate
MODELS = [
    ("reference/scvi", "scvi"),
    ("thinned/thinned_scvi", "thinned"),
    ("joint_embedding/w_10", "joint"),
    ("joint_embedding/w_100", "joint"),
]

# Thinning targets
THINNING_TARGETS = [10, 25, 50, 100, 250, 500, 1000, 2000, 4000, 8000]
N_CELLS = 200


def get_dirs(dataset_name: str):
    """Get model and results directories for a dataset."""
    base = Path(__file__).parent.parent / "datasets" / dataset_name
    models_dir = base / "models"
    results_dir = base / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    return models_dir, results_dir


def get_bias_point(model, adata):
    """Get encoder output for all-zeros input."""
    X_zeros = np.zeros((1, adata.n_vars), dtype=np.float32)
    adata_zeros = ad.AnnData(X=X_zeros, var=adata.var)
    return model.get_latent_representation(adata_zeros)[0]


def thin_counts(X, target_lib_size, rng):
    """Thin counts to target library size via binomial sampling."""
    X = np.asarray(X)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    current_lib_sizes = X.sum(axis=1, keepdims=True)
    p = np.minimum(target_lib_size / current_lib_sizes, 1.0)
    return rng.binomial(X.astype(int), p).astype(np.float32)


def load_model(models_dir, model_path, model_type, adata):
    """Load a model by type."""
    full_path = models_dir / model_path

    if model_type == "scvi":
        scvi.model.SCVI.setup_anndata(adata)
        return scvi.model.SCVI.load(full_path, adata=adata)
    elif model_type == "joint":
        scvi.model.JointEmbeddingSCVI.setup_anndata(adata)
        return scvi.model.JointEmbeddingSCVI.load(full_path, adata=adata)
    elif model_type == "thinned":
        scvi.model.ThinnedSCVI.setup_anndata(adata)
        return scvi.model.ThinnedSCVI.load(full_path, adata=adata)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python analyze_bias_point.py <dataset_name>")
        print(f"Available datasets: {list(DATASETS.keys())}")
        sys.exit(1)

    dataset_name = sys.argv[1]
    if dataset_name not in DATASETS:
        print(f"Unknown dataset: {dataset_name}")
        sys.exit(1)

    models_dir, results_dir = get_dirs(dataset_name)

    print("=" * 60)
    print(f"BIAS POINT ANALYSIS: {dataset_name}")
    print("=" * 60)

    # Load data
    print("\nLoading data...")
    adata = ad.read_h5ad(DATASETS[dataset_name]["path"])
    print(f"Data shape: {adata.shape}")

    if "total_counts" not in adata.obs.columns:
        adata.obs["total_counts"] = np.array(adata.X.sum(axis=1)).flatten()

    # Sample high-UMI cells
    lib_sizes = adata.obs["total_counts"].values
    high_umi_idx = np.where(lib_sizes > 10000)[0]

    rng = np.random.default_rng(42)
    sample_idx = rng.choice(high_umi_idx, size=min(N_CELLS, len(high_umi_idx)), replace=False)

    X_original = adata.X[sample_idx]
    if hasattr(X_original, "toarray"):
        X_original = X_original.toarray()

    print(f"Sampled {len(sample_idx)} high-UMI cells (>10000 UMI)")

    all_results = []

    for model_path, model_type in MODELS:
        print(f"\n{'=' * 60}")
        print(f"Processing {model_path}")
        print("=" * 60)

        try:
            model = load_model(models_dir, model_path, model_type, adata)
        except Exception as e:
            print(f"  Could not load: {e}")
            continue

        # Get bias point
        bias_point = get_bias_point(model, adata)
        bias_norm = np.linalg.norm(bias_point)
        print(f"  Bias point ||z||: {bias_norm:.3f}")

        # Get full embeddings
        adata_full = ad.AnnData(X=X_original, var=adata.var)
        z_full = model.get_latent_representation(adata_full)
        print(f"  Full embedding - mean ||z||: {np.linalg.norm(z_full, axis=1).mean():.3f}")

        # Thin to various depths
        for target in THINNING_TARGETS:
            X_thinned = thin_counts(X_original, target, rng)
            adata_thinned = ad.AnnData(X=X_thinned, var=adata.var)
            z_thinned = model.get_latent_representation(adata_thinned)

            dist_to_origin = np.linalg.norm(z_thinned, axis=1)
            dist_to_bias = np.linalg.norm(z_thinned - bias_point, axis=1)
            dist_to_full = np.linalg.norm(z_thinned - z_full, axis=1)

            all_results.append({
                "model": model_path,
                "target_lib_size": target,
                "bias_norm": bias_norm,
                "mean_dist_to_origin": dist_to_origin.mean(),
                "std_dist_to_origin": dist_to_origin.std(),
                "mean_dist_to_bias": dist_to_bias.mean(),
                "std_dist_to_bias": dist_to_bias.std(),
                "mean_dist_to_full": dist_to_full.mean(),
                "std_dist_to_full": dist_to_full.std(),
            })

    # Save results
    results_df = pd.DataFrame(all_results)
    results_path = results_dir / "bias_point_thinned.csv"
    results_df.to_csv(results_path, index=False)
    print(f"\nSaved results to {results_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("KEY FINDINGS AT 10 UMI")
    print("=" * 60)
    low = results_df[results_df["target_lib_size"] == 10][
        ["model", "mean_dist_to_bias", "mean_dist_to_full", "std_dist_to_origin"]
    ]
    print(low.to_string(index=False))


if __name__ == "__main__":
    main()
