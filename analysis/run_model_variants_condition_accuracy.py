"""
Run condition preservation ablation study for model variants.

Measures how well embeddings preserve experimental condition identity when cells are
downsampled to lower UMI depths, comparing different model architectures.

Usage:
    python run_model_variants_condition_accuracy.py OMIX002221
    python run_model_variants_condition_accuracy.py --all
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
import torch
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
import scvi

# Dataset configurations with condition mappings
# Note: GSE282881 skipped - no experimental conditions
DATASETS = {
    "OMIX002221": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/OMIX002221/OMIX002221.h5ad",
        "sample_key": "sample_folder",
        "condition_mapping": lambda x: x[:2],  # SA, SM, SC
    },
    "GSE310923": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/GSE310923/GSE310923_PBMC.h5ad",
        "condition_key": "Age",  # Direct column
    },
    "GSE308009": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/GSE308009/GSE308009_combined.h5ad",
        "layer": "counts",
        "condition_keys": ["age", "treatment"],  # Combine columns
    },
    "GSE288481": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/GSE288481/GSE288481_mm_pdgfra.h5ad",
        "layer": "counts",
        "sample_key": "Sample",
        "condition_key": "Treatment",  # Direct column: Acute, Chronic
    },
    "GSE288761": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/GSE288761/GSE288761_adata_CX3_cell_types.h5ad",
        "layer": "raw_counts",
        "condition_keys": ["Condition", "B_region"],  # 4-way combination
    },
}

# Evaluation configuration
HIGH_UMI_QUANTILE = 0.75
DOWNSAMPLE_DEPTHS = [50, 100, 250, 500, 1000, 2000, 4000]
N_DOWNSAMPLE_REPLICATES = 5
N_PER_CONDITION = 500

# Model variants to evaluate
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


def get_condition_labels(adata, dataset_config):
    """Get condition labels for each cell based on dataset configuration."""
    if "condition_key" in dataset_config:
        return adata.obs[dataset_config["condition_key"]].values
    elif "condition_keys" in dataset_config:
        keys = dataset_config["condition_keys"]
        return adata.obs[keys].apply(lambda row: "_".join(row.astype(str)), axis=1).values
    elif "condition_mapping" in dataset_config:
        sample_key = dataset_config["sample_key"]
        mapping_fn = dataset_config["condition_mapping"]
        return np.array([mapping_fn(s) for s in adata.obs[sample_key].values])
    else:
        raise ValueError("No condition configuration found")


def stratified_sample_cells(adata, conditions, n_per_condition=N_PER_CONDITION, high_umi_quantile=HIGH_UMI_QUANTILE, seed=42):
    """Sample equal numbers of cells from each condition, preferring high-UMI cells."""
    rng = np.random.default_rng(seed)
    threshold = np.quantile(adata.obs["total_counts"], high_umi_quantile)
    sampled_idx = []

    unique_conditions = np.unique(conditions)

    for condition in unique_conditions:
        condition_mask = (conditions == condition)
        high_umi_mask = (adata.obs["total_counts"] >= threshold).values
        candidates = np.where(condition_mask & high_umi_mask)[0]

        if len(candidates) < n_per_condition:
            candidates = np.where(condition_mask)[0]

        n_take = min(n_per_condition, len(candidates))
        sampled_idx.extend(rng.choice(candidates, size=n_take, replace=False))

    return np.array(sampled_idx)


def downsample_counts(X, target_lib_size, rng):
    """Binomial thinning to target library size."""
    if sparse.issparse(X):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float64)

    current_lib_sizes = X.sum(axis=1, keepdims=True)
    p = np.minimum(target_lib_size / current_lib_sizes, 1.0)
    X_down = rng.binomial(X.astype(np.int64), p).astype(np.float32)

    return X_down


def evaluate_condition_preservation(model, adata, eval_idx, ref_labels, model_z_full, depth, rng, layer=None):
    """Evaluate how well condition identity is preserved after downsampling."""
    X_orig = adata.X[eval_idx]
    if sparse.issparse(X_orig):
        X_orig = X_orig.toarray()

    X_down = downsample_counts(X_orig, depth, rng)
    adata_down = ad.AnnData(X=X_down, var=adata.var, obs=adata.obs.iloc[eval_idx].copy())

    if layer is not None:
        adata_down.layers[layer] = X_down

    z_down = model.get_latent_representation(adata_down)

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

    if torch.backends.mps.is_available():
        model.to_device("mps")

    return model


def run_ablation(dataset_name: str):
    """Run model variants condition accuracy study for a single dataset."""
    models_dir, results_dir = get_dirs(dataset_name)
    dataset_config = DATASETS[dataset_name]
    layer = dataset_config.get("layer", None)
    batch_key = dataset_config.get("batch_key", None)

    print("=" * 60)
    print(f"MODEL VARIANTS CONDITION ACCURACY: {dataset_name}")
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

    # Get condition labels
    all_conditions = get_condition_labels(adata, dataset_config)
    n_conditions = len(np.unique(all_conditions))
    baseline_accuracy = 1.0 / n_conditions
    print(f"Found {n_conditions} conditions, baseline accuracy = {baseline_accuracy:.3f}")

    # Sample cells stratified by condition
    eval_idx = stratified_sample_cells(adata, all_conditions)
    ref_labels = all_conditions[eval_idx]
    print(f"Using {len(eval_idx)} cells for evaluation")

    adata_eval = adata[eval_idx].copy()

    all_results = []
    rng = np.random.default_rng(42)

    for model_path, model_cls, model_label in MODEL_VARIANTS:
        print(f"\n{'=' * 60}")
        print(f"Evaluating: {model_label} ({model_path})")
        print("=" * 60)

        try:
            model = load_model(models_dir, model_path, model_cls, adata, layer=layer, batch_key=batch_key)
        except Exception as e:
            print(f"  Could not load: {e}")
            continue

        model_z_full = model.get_latent_representation(adata_eval)

        for depth in DOWNSAMPLE_DEPTHS:
            print(f"  Depth {depth}...", end=" ", flush=True)

            accs = []
            for rep in range(N_DOWNSAMPLE_REPLICATES):
                acc = evaluate_condition_preservation(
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
                "n_conditions": n_conditions,
                "baseline_accuracy": baseline_accuracy,
            })

        del model, model_z_full
        gc.collect()

    results_df = pd.DataFrame(all_results)
    results_path = results_dir / "condition_accuracy_results.csv"
    results_df.to_csv(results_path, index=False)
    print(f"\nSaved results to {results_path}")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    pivot = results_df.pivot(index="depth", columns="model", values="accuracy")
    print(pivot.round(3))

    return results_df


def main():
    if len(sys.argv) < 2:
        print("Usage: python run_model_variants_condition_accuracy.py <dataset_name>")
        print("       python run_model_variants_condition_accuracy.py --all")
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
            combined_path = Path(__file__).parent.parent / "model_variants_condition_accuracy_all.csv"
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
