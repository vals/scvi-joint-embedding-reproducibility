"""
Run cluster preservation ablation study for model variants.

Measures how well embeddings preserve cluster identity when cells are
downsampled to lower UMI depths, comparing different model architectures.

Usage:
    python run_model_variants_cluster_accuracy.py OMIX002221
    python run_model_variants_cluster_accuracy.py --all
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
import scanpy as sc
import torch
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
import scvi

# Dataset configurations
DATASETS = {
    "OMIX002221": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/OMIX002221/OMIX002221.h5ad",
    },
    "GSE310923": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/GSE310923/GSE310923_PBMC.h5ad",
    },
    "GSE308009": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/GSE308009/GSE308009_combined.h5ad",
        "layer": "counts",
    },
    "GSE282881": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/GSE282881/GSM8652069_processed_gex.h5ad",
        "layer": "counts",
    },
    "GSE288481": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/GSE288481/GSE288481_mm_pdgfra.h5ad",
        "layer": "counts",
    },
    "GSE288761": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/GSE288761/GSE288761_adata_CX3_cell_types.h5ad",
        "layer": "raw_counts",
    },
}

# Evaluation configuration
HIGH_UMI_QUANTILE = 0.75
DOWNSAMPLE_DEPTHS = [50, 100, 250, 500, 1000, 2000, 4000]
N_DOWNSAMPLE_REPLICATES = 5
N_EVAL_CELLS = 5000
N_CLUSTERS = 20

# Model variants to evaluate (path, model_class, display_name)
MODEL_VARIANTS = [
    ("reference/scvi", scvi.model.SCVI, "Reference"),
    ("joint_embedding/w_0_1", scvi.model.JointEmbeddingSCVI, "JointEmbed w=0.1"),
    ("joint_embedding/w_1", scvi.model.JointEmbeddingSCVI, "JointEmbed w=1"),
    ("joint_embedding/w_10", scvi.model.JointEmbeddingSCVI, "JointEmbed w=10"),
    ("joint_embedding/w_100", scvi.model.JointEmbeddingSCVI, "JointEmbed w=100"),
    ("joint_embedding/w_1000", scvi.model.JointEmbeddingSCVI, "JointEmbed w=1000"),
    ("joint_embedding/cco_only", scvi.model.JointEmbeddingSCVI, "JointEmbed (no recon)"),
    ("thinned/thinned_scvi", scvi.model.ThinnedSCVI, "ThinnedSCVI"),
    ("thinned/deterministic_thinned_scvi", scvi.model.DeterministicThinnedSCVI, "DeterministicThinned"),
    ("nonzero/nonzero_scvi", scvi.model.NonZeroSCVI, "NonZeroSCVI"),
]


def get_dirs(dataset_name: str):
    """Get model and results directories for a dataset."""
    base = Path(__file__).parent.parent / "datasets" / dataset_name
    models_dir = base / "models"
    results_dir = base / "results" / "model_variants"
    results_dir.mkdir(parents=True, exist_ok=True)
    return models_dir, results_dir


def identify_high_umi_cells(adata, quantile=HIGH_UMI_QUANTILE, n_subsample=N_EVAL_CELLS):
    """Identify high-UMI cells for reference clustering."""
    threshold = np.quantile(adata.obs["total_counts"], quantile)
    high_umi_mask = adata.obs["total_counts"] >= threshold
    high_umi_idx = np.where(high_umi_mask)[0]

    if n_subsample is not None and len(high_umi_idx) > n_subsample:
        rng = np.random.default_rng(42)
        high_umi_idx = rng.choice(high_umi_idx, size=n_subsample, replace=False)

    return high_umi_idx


def get_reference_clusters(ref_model, adata, high_umi_idx):
    """Get reference clusters from high-UMI cells using reference model."""
    adata_high = adata[high_umi_idx].copy()
    z_high = ref_model.get_latent_representation(adata_high)

    # Leiden clustering
    adata_z = ad.AnnData(X=z_high)
    sc.pp.neighbors(adata_z, use_rep="X", n_neighbors=15)
    sc.tl.leiden(adata_z, resolution=1.0)

    # Limit to N_CLUSTERS
    cluster_counts = adata_z.obs["leiden"].value_counts()
    top_clusters = cluster_counts.nlargest(N_CLUSTERS).index.tolist()
    mask = adata_z.obs["leiden"].isin(top_clusters)

    return high_umi_idx[mask], adata_z.obs["leiden"].values[mask]


def downsample_counts(X, target_lib_size, rng):
    """Binomial thinning to target library size."""
    if sparse.issparse(X):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float64)

    current_lib_sizes = X.sum(axis=1, keepdims=True)
    p = np.minimum(target_lib_size / current_lib_sizes, 1.0)
    X_down = rng.binomial(X.astype(np.int64), p).astype(np.float32)

    return X_down


def evaluate_cluster_preservation(model, adata, eval_idx, ref_labels, model_z_full, depth, rng, layer=None):
    """Evaluate how well clusters are preserved after downsampling."""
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

    # Nearest neighbor accuracy
    nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn.fit(model_z_full)
    _, indices = nn.kneighbors(z_down)
    predicted_labels = ref_labels[indices.flatten()]
    accuracy = (predicted_labels == ref_labels).mean()

    del X_down, adata_down, z_down
    gc.collect()

    return accuracy


def load_model(models_dir, model_path, model_cls, adata, layer=None, batch_key=None):
    """Load a model by class."""
    full_path = models_dir / model_path

    # Setup anndata based on model type
    if model_cls == scvi.model.SCVI:
        scvi.model.SCVI.setup_anndata(adata, layer=layer, batch_key=batch_key)
    elif model_cls == scvi.model.JointEmbeddingSCVI:
        scvi.model.JointEmbeddingSCVI.setup_anndata(adata, layer=layer, batch_key=batch_key)
    elif model_cls == scvi.model.ThinnedSCVI:
        scvi.model.ThinnedSCVI.setup_anndata(adata, layer=layer, batch_key=batch_key)
    elif model_cls == scvi.model.DeterministicThinnedSCVI:
        scvi.model.DeterministicThinnedSCVI.setup_anndata(adata, layer=layer, batch_key=batch_key)
    elif model_cls == scvi.model.NonZeroSCVI:
        scvi.model.NonZeroSCVI.setup_anndata(adata, layer=layer, batch_key=batch_key)

    model = model_cls.load(full_path, adata=adata)

    # Move to MPS if available
    if torch.backends.mps.is_available():
        model.to_device("mps")

    return model


def run_ablation(dataset_name: str):
    """Run model variants ablation study for a single dataset."""
    models_dir, results_dir = get_dirs(dataset_name)
    dataset_config = DATASETS[dataset_name]
    layer = dataset_config.get("layer", None)
    batch_key = dataset_config.get("batch_key", None)

    print("=" * 60)
    print(f"MODEL VARIANTS CLUSTER ACCURACY: {dataset_name}")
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

    # Identify high-UMI cells
    high_umi_idx = identify_high_umi_cells(adata)
    print(f"Using {len(high_umi_idx)} high-UMI cells for evaluation")

    # Load reference model and get clusters
    print("\nLoading reference model and computing clusters...")
    ref_model = load_model(models_dir, "reference/scvi", scvi.model.SCVI, adata, layer=layer, batch_key=batch_key)
    eval_idx, ref_labels = get_reference_clusters(ref_model, adata, high_umi_idx)
    print(f"Got {len(np.unique(ref_labels))} clusters from {len(eval_idx)} cells")

    # Prepare evaluation data
    adata_eval = adata[eval_idx].copy()

    all_results = []
    rng = np.random.default_rng(42)

    # Evaluate each model variant
    for model_path, model_cls, model_label in MODEL_VARIANTS:
        print(f"\n{'=' * 60}")
        print(f"Evaluating: {model_label} ({model_path})")
        print("=" * 60)

        try:
            model = load_model(models_dir, model_path, model_cls, adata, layer=layer, batch_key=batch_key)
        except Exception as e:
            print(f"  Could not load: {e}")
            continue

        # Get this model's full embeddings on eval cells
        model_z_full = model.get_latent_representation(adata_eval)

        for depth in DOWNSAMPLE_DEPTHS:
            print(f"  Depth {depth}...", end=" ", flush=True)

            accs = []
            for rep in range(N_DOWNSAMPLE_REPLICATES):
                acc = evaluate_cluster_preservation(
                    model, adata, eval_idx, ref_labels, model_z_full, depth, rng, layer=layer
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
            })

        del model, model_z_full
        gc.collect()

    # Save results
    results_df = pd.DataFrame(all_results)
    results_path = results_dir / "cluster_accuracy_results.csv"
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
        print("Usage: python run_model_variants_cluster_accuracy.py <dataset_name>")
        print("       python run_model_variants_cluster_accuracy.py --all")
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
            combined_path = Path(__file__).parent.parent / "model_variants_cluster_accuracy_all.csv"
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
