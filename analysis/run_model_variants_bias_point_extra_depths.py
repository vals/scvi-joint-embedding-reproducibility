"""
Add extra low-depth thinning points (1, 10 UMI) to existing bias point results.

Usage:
    python run_model_variants_bias_point_extra_depths.py OMIX002221
    python run_model_variants_bias_point_extra_depths.py --all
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
import scvi

ABLATION_DIR = Path(__file__).parent.parent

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

# Only the new depths
EXTRA_DEPTHS = [1, 10]
N_DOWNSAMPLE_REPLICATES = 5
N_EVAL_CELLS = 1000
HIGH_UMI_QUANTILE = 0.75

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


def get_bias_point(model, adata, layer=None):
    X_zeros = np.zeros((1, adata.n_vars), dtype=np.float32)
    adata_zeros = ad.AnnData(X=X_zeros, var=adata.var)
    if layer is not None:
        adata_zeros.layers[layer] = X_zeros
    return model.get_latent_representation(adata_zeros)[0]


def downsample_counts(X, target_lib_size, rng):
    if sparse.issparse(X):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float64)
    current_lib_sizes = X.sum(axis=1, keepdims=True)
    p = np.minimum(target_lib_size / current_lib_sizes, 1.0)
    return rng.binomial(X.astype(np.int64), p).astype(np.float32)


def load_model(models_dir, model_path, model_cls, adata, layer=None, batch_key=None):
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


def run_extra_depths(dataset_name):
    dataset_config = DATASETS[dataset_name]
    layer = dataset_config.get("layer", None)
    batch_key = dataset_config.get("batch_key", None)

    base = ABLATION_DIR / "datasets" / dataset_name
    models_dir = base / "models"
    results_dir = base / "results" / "model_variants"

    print(f"\n{'='*60}")
    print(f"EXTRA DEPTHS FOR: {dataset_name}")
    print("="*60)

    # Load existing results
    existing_path = results_dir / "bias_point_results.csv"
    if not existing_path.exists():
        print(f"  No existing results found at {existing_path}")
        return None

    existing_df = pd.read_csv(existing_path)
    print(f"  Loaded {len(existing_df)} existing rows")

    # Load data
    adata = ad.read_h5ad(dataset_config["path"])
    if layer is not None:
        adata.X = adata.layers[layer]

    if "total_counts" not in adata.obs.columns:
        adata.obs["total_counts"] = np.array(adata.X.sum(axis=1)).flatten()

    # Get high-UMI cells
    threshold = np.quantile(adata.obs["total_counts"], HIGH_UMI_QUANTILE)
    high_umi_idx = np.where(adata.obs["total_counts"] >= threshold)[0]
    rng = np.random.default_rng(42)
    eval_idx = rng.choice(high_umi_idx, size=min(N_EVAL_CELLS, len(high_umi_idx)), replace=False)

    X_orig = adata.X[eval_idx]
    if sparse.issparse(X_orig):
        X_orig = X_orig.toarray()

    new_results = []

    for model_path, model_cls, model_label in MODEL_VARIANTS:
        print(f"\n  {model_label}...")

        try:
            model = load_model(models_dir, model_path, model_cls, adata, layer=layer, batch_key=batch_key)
        except Exception as e:
            print(f"    Could not load: {e}")
            continue

        bias_point = get_bias_point(model, adata, layer=layer)
        bias_norm = np.linalg.norm(bias_point)

        for depth in EXTRA_DEPTHS:
            dists = []
            for rep in range(N_DOWNSAMPLE_REPLICATES):
                X_down = downsample_counts(X_orig, depth, rng)
                adata_down = ad.AnnData(X=X_down, var=adata.var)
                if layer is not None:
                    adata_down.layers[layer] = X_down
                z_down = model.get_latent_representation(adata_down)
                dist_to_bias = np.linalg.norm(z_down - bias_point, axis=1)
                dists.append(dist_to_bias.mean())

            mean_dist = np.mean(dists)
            std_dist = np.std(dists)
            print(f"    Depth {depth}: {mean_dist:.3f} (±{std_dist:.3f})")

            new_results.append({
                "dataset": dataset_name,
                "model": model_label,
                "model_path": model_path,
                "depth": depth,
                "bias_norm": bias_norm,
                "mean_dist_to_bias": mean_dist,
                "std_dist_to_bias": std_dist,
            })

        del model
        gc.collect()

    # Combine with existing results
    new_df = pd.DataFrame(new_results)
    combined_df = pd.concat([existing_df, new_df], ignore_index=True)
    combined_df = combined_df.sort_values(["model", "depth"])

    # Save
    combined_df.to_csv(existing_path, index=False)
    print(f"\n  Saved combined results ({len(combined_df)} rows) to {existing_path}")

    return combined_df


def main():
    if len(sys.argv) < 2:
        print("Usage: python run_model_variants_bias_point_extra_depths.py <dataset_name>")
        print("       python run_model_variants_bias_point_extra_depths.py --all")
        print(f"Available datasets: {list(DATASETS.keys())}")
        sys.exit(1)

    if sys.argv[1] == "--all":
        for dataset_name in DATASETS.keys():
            try:
                run_extra_depths(dataset_name)
            except Exception as e:
                print(f"\nError processing {dataset_name}: {e}")
                import traceback
                traceback.print_exc()
    else:
        dataset_name = sys.argv[1]
        if dataset_name not in DATASETS:
            print(f"Unknown dataset: {dataset_name}")
            sys.exit(1)
        run_extra_depths(dataset_name)


if __name__ == "__main__":
    main()
