"""
Run sample preservation ablation study for KL weight variants.

Measures how well embeddings preserve sample identity when cells are
downsampled to lower UMI depths, comparing different KL weight multipliers.

Unlike cluster accuracy (which uses computed clusters), this metric uses
the actual sample labels from the experiment metadata. This verifies that
sample-level biological variation is preserved under thinning.

Usage:
    python run_kl_sample_accuracy.py OMIX002221
    python run_kl_sample_accuracy.py --all
"""

import gc
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import sys
from pathlib import Path

sys.path.insert(0, "/Users/val/Documents/Software/scvi-joint-embedding/src")

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
import scvi

# Dataset configurations with sample keys
DATASETS = {
    "OMIX002221": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/OMIX002221/OMIX002221.h5ad",
        "sample_key": "sample_folder",
    },
    "GSE310923": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/GSE310923/GSE310923_PBMC.h5ad",
        "sample_key": "sample_id",
    },
    "GSE308009": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/GSE308009/GSE308009_combined.h5ad",
        "layer": "counts",
        "sample_key": "sample_id",
    },
    "GSE282881": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/GSE282881/GSM8652069_processed_gex.h5ad",
        "layer": "counts",
        "sample_key": "sample",
    },
    "GSE288481": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/GSE288481/GSE288481_mm_pdgfra.h5ad",
        "layer": "counts",
        "sample_key": "Sample",
    },
    "GSE288761": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/GSE288761/GSE288761_adata_CX3_cell_types.h5ad",
        "layer": "raw_counts",
        "sample_key": "SampleID",
    },
}

# Evaluation configuration
HIGH_UMI_QUANTILE = 0.75
DOWNSAMPLE_DEPTHS = [50, 100, 250, 500, 1000, 2000, 4000]
N_DOWNSAMPLE_REPLICATES = 5
N_PER_SAMPLE = 500  # Number of cells to sample from each sample

# KL weight models to evaluate
KL_MODELS = [
    ("reference/scvi", "scvi", "Reference"),
    ("kl_weight/kl_mult_0_1", "scvi", "KL=0.1x"),
    ("kl_weight/kl_mult_1_0", "scvi", "KL=1x"),
    ("kl_weight/kl_mult_10_0", "scvi", "KL=10x"),
    ("kl_weight/kl_mult_100_0", "scvi", "KL=100x"),
    ("kl_weight/kl_mult_1000_0", "scvi", "KL=1000x"),
]


def get_dirs(dataset_name: str):
    """Get model and results directories for a dataset."""
    base = Path(__file__).parent.parent / "datasets" / dataset_name
    models_dir = base / "models"
    results_dir = base / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    return models_dir, results_dir


def stratified_sample_cells(adata, sample_key, n_per_sample=N_PER_SAMPLE, high_umi_quantile=HIGH_UMI_QUANTILE, seed=42):
    """
    Sample equal numbers of cells from each sample, preferring high-UMI cells.

    This ensures balanced representation across samples for fair evaluation,
    with baseline accuracy = 1/n_samples.
    """
    rng = np.random.default_rng(seed)
    threshold = np.quantile(adata.obs["total_counts"], high_umi_quantile)
    sampled_idx = []

    samples = adata.obs[sample_key].unique()

    for sample in samples:
        sample_mask = (adata.obs[sample_key] == sample).values
        high_umi_mask = (adata.obs["total_counts"] >= threshold).values
        candidates = np.where(sample_mask & high_umi_mask)[0]

        # Fall back to all cells from this sample if not enough high-UMI
        if len(candidates) < n_per_sample:
            candidates = np.where(sample_mask)[0]

        n_take = min(n_per_sample, len(candidates))
        sampled_idx.extend(rng.choice(candidates, size=n_take, replace=False))

    return np.array(sampled_idx)


def get_sample_labels(adata, eval_idx, sample_key):
    """Get sample labels for evaluation cells."""
    return eval_idx, adata.obs[sample_key].iloc[eval_idx].values


def downsample_counts(X, target_lib_size, rng):
    """Binomial thinning to target library size."""
    if sparse.issparse(X):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float64)

    current_lib_sizes = X.sum(axis=1, keepdims=True)
    p = np.minimum(target_lib_size / current_lib_sizes, 1.0)
    X_down = rng.binomial(X.astype(np.int64), p).astype(np.float32)

    return X_down


def evaluate_sample_preservation(model, adata, eval_idx, ref_labels, model_z_full, depth, rng, layer=None):
    """Evaluate how well sample identity is preserved after downsampling."""
    X_orig = adata.X[eval_idx]
    if sparse.issparse(X_orig):
        X_orig = X_orig.toarray()

    # Downsample
    X_down = downsample_counts(X_orig, depth, rng)
    adata_down = ad.AnnData(X=X_down, var=adata.var, obs=adata.obs.iloc[eval_idx].copy())

    if layer is not None:
        adata_down.layers[layer] = X_down

    # Get embeddings from same model
    z_down = model.get_latent_representation(adata_down)

    # Nearest neighbor accuracy - find nearest neighbor in full embeddings
    nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn.fit(model_z_full)
    _, indices = nn.kneighbors(z_down)
    predicted_labels = ref_labels[indices.flatten()]
    accuracy = (predicted_labels == ref_labels).mean()

    del X_down, adata_down, z_down
    gc.collect()

    return accuracy


def load_model(models_dir, model_path, model_type, adata, layer=None, batch_key=None):
    """Load a model by type."""
    full_path = models_dir / model_path

    if model_type == "scvi":
        scvi.model.SCVI.setup_anndata(adata, layer=layer, batch_key=batch_key)
        return scvi.model.SCVI.load(full_path, adata=adata)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def run_ablation(dataset_name: str):
    """Run KL weight sample accuracy study for a single dataset."""
    models_dir, results_dir = get_dirs(dataset_name)
    dataset_config = DATASETS[dataset_name]
    layer = dataset_config.get("layer", None)
    batch_key = dataset_config.get("batch_key", None)
    sample_key = dataset_config["sample_key"]

    print("=" * 60)
    print(f"KL SAMPLE ACCURACY: {dataset_name}")
    print("=" * 60)

    # Load data
    print("\nLoading data...")
    adata = ad.read_h5ad(dataset_config["path"])
    print(f"Data shape: {adata.shape}")

    if layer is not None:
        print(f"Using counts from layer '{layer}'")
        adata.X = adata.layers[layer]

    if "total_counts" not in adata.obs.columns:
        adata.obs["total_counts"] = np.array(adata.X.sum(axis=1)).flatten()

    # Get sample information
    n_samples = adata.obs[sample_key].nunique()
    baseline_accuracy = 1 / n_samples
    print(f"Sample key: '{sample_key}' with {n_samples} unique samples")
    print(f"Baseline (random) accuracy: {baseline_accuracy:.3f} ({baseline_accuracy*100:.1f}%)")

    # Stratified sampling of cells
    eval_idx = stratified_sample_cells(adata, sample_key, n_per_sample=N_PER_SAMPLE)
    eval_idx, sample_labels = get_sample_labels(adata, eval_idx, sample_key)
    print(f"Using {len(eval_idx)} cells for evaluation ({N_PER_SAMPLE} per sample)")

    # Verify stratification
    sample_counts = pd.Series(sample_labels).value_counts()
    print(f"Cells per sample: min={sample_counts.min()}, max={sample_counts.max()}")

    # Prepare evaluation data
    adata_eval = adata[eval_idx].copy()

    all_results = []
    rng = np.random.default_rng(42)

    # Evaluate each KL weight model
    for model_path, model_type, model_label in KL_MODELS:
        print(f"\n{'=' * 60}")
        print(f"Evaluating: {model_label} ({model_path})")
        print("=" * 60)

        try:
            model = load_model(models_dir, model_path, model_type, adata, layer=layer, batch_key=batch_key)
        except Exception as e:
            print(f"  Could not load: {e}")
            continue

        # Get this model's full embeddings on eval cells
        model_z_full = model.get_latent_representation(adata_eval)

        for depth in DOWNSAMPLE_DEPTHS:
            print(f"  Depth {depth}...", end=" ", flush=True)

            accs = []
            for rep in range(N_DOWNSAMPLE_REPLICATES):
                acc = evaluate_sample_preservation(
                    model, adata, eval_idx, sample_labels, model_z_full, depth, rng, layer=layer
                )
                accs.append(acc)

            mean_acc = np.mean(accs)
            std_acc = np.std(accs)

            print(f"acc={mean_acc:.3f} (±{std_acc:.3f})")

            all_results.append({
                "dataset": dataset_name,
                "model": model_label,
                "model_path": model_path,
                "depth": depth,
                "accuracy": mean_acc,
                "accuracy_std": std_acc,
                "n_samples": n_samples,
                "baseline_accuracy": baseline_accuracy,
            })

        del model, model_z_full
        gc.collect()

    # Save results
    results_df = pd.DataFrame(all_results)
    results_path = results_dir / "kl_sample_accuracy_results.csv"
    results_df.to_csv(results_path, index=False)
    print(f"\nSaved results to {results_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    pivot = results_df.pivot(index="depth", columns="model", values="accuracy")
    print(pivot.round(3))

    return results_df


def main():
    if len(sys.argv) < 2:
        print("Usage: python run_kl_sample_accuracy.py <dataset_name>")
        print("       python run_kl_sample_accuracy.py --all")
        print(f"Available datasets: {list(DATASETS.keys())}")
        sys.exit(1)

    if sys.argv[1] == "--all":
        all_results = []
        for dataset_name in DATASETS.keys():
            try:
                df = run_ablation(dataset_name)
                all_results.append(df)
            except Exception as e:
                print(f"\nError processing {dataset_name}: {e}")
                import traceback
                traceback.print_exc()

        if all_results:
            combined_df = pd.concat(all_results, ignore_index=True)
            combined_path = Path(__file__).parent.parent / "kl_sample_accuracy_all.csv"
            combined_df.to_csv(combined_path, index=False)
            print(f"\nSaved combined results to {combined_path}")
    else:
        dataset_name = sys.argv[1]
        if dataset_name not in DATASETS:
            print(f"Unknown dataset: {dataset_name}")
            sys.exit(1)
        run_ablation(dataset_name)


if __name__ == "__main__":
    main()
