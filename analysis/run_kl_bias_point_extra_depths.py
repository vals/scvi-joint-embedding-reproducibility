"""
Add extra low-depth thinning points (1, 10 UMI) to existing bias point results.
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

KL_MODELS = [
    ("reference/scvi", "scvi", "Reference"),
    ("kl_weight/kl_mult_0_1", "scvi", "KL=0.1x"),
    ("kl_weight/kl_mult_1_0", "scvi", "KL=1x"),
    ("kl_weight/kl_mult_10_0", "scvi", "KL=10x"),
    ("kl_weight/kl_mult_100_0", "scvi", "KL=100x"),
    ("kl_weight/kl_mult_1000_0", "scvi", "KL=1000x"),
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


def run_extra_depths(dataset_name):
    base = ABLATION_DIR / "datasets" / dataset_name
    models_dir = base / "models"
    results_dir = base / "results"

    dataset_config = DATASETS[dataset_name]
    layer = dataset_config.get("layer", None)

    print(f"\n{'='*60}\n{dataset_name}\n{'='*60}")

    adata = ad.read_h5ad(dataset_config["path"])
    if layer is not None:
        adata.X = adata.layers[layer]

    if "total_counts" not in adata.obs.columns:
        adata.obs["total_counts"] = np.array(adata.X.sum(axis=1)).flatten()

    # Get same cells as original run
    threshold = np.quantile(adata.obs["total_counts"], HIGH_UMI_QUANTILE)
    high_umi_idx = np.where(adata.obs["total_counts"] >= threshold)[0]
    rng = np.random.default_rng(42)
    eval_idx = rng.choice(high_umi_idx, size=min(N_EVAL_CELLS, len(high_umi_idx)), replace=False)

    new_results = []

    for model_path, model_type, model_label in KL_MODELS:
        print(f"  {model_label}...", end=" ", flush=True)

        try:
            scvi.model.SCVI.setup_anndata(adata, layer=layer)
            model = scvi.model.SCVI.load(models_dir / model_path, adata=adata)
        except Exception as e:
            print(f"skip ({e})")
            continue

        bias_point = get_bias_point(model, adata, layer=layer)
        bias_norm = np.linalg.norm(bias_point)

        X_orig = adata.X[eval_idx]
        if sparse.issparse(X_orig):
            X_orig = X_orig.toarray()

        for depth in EXTRA_DEPTHS:
            dists = []
            for _ in range(N_DOWNSAMPLE_REPLICATES):
                X_down = downsample_counts(X_orig, depth, rng)
                adata_down = ad.AnnData(X=X_down, var=adata.var)
                if layer is not None:
                    adata_down.layers[layer] = X_down
                z_down = model.get_latent_representation(adata_down)
                dists.append(np.linalg.norm(z_down - bias_point, axis=1))

            all_dists = np.concatenate(dists)
            new_results.append({
                "dataset": dataset_name,
                "model": model_label,
                "model_path": model_path,
                "depth": depth,
                "bias_norm": bias_norm,
                "mean_dist_to_bias": all_dists.mean(),
                "std_dist_to_bias": all_dists.std(),
            })

        print(f"depth 1: {new_results[-2]['mean_dist_to_bias']:.3f}, depth 10: {new_results[-1]['mean_dist_to_bias']:.3f}")
        del model
        gc.collect()

    # Load existing and append
    existing_path = results_dir / "kl_bias_point_results.csv"
    existing_df = pd.read_csv(existing_path)
    new_df = pd.DataFrame(new_results)
    combined = pd.concat([existing_df, new_df], ignore_index=True)
    combined = combined.sort_values(["model", "depth"]).reset_index(drop=True)
    combined.to_csv(existing_path, index=False)
    print(f"  Updated {existing_path}")

    return new_df


def main():
    all_new = []
    for ds in DATASETS:
        df = run_extra_depths(ds)
        all_new.append(df)

    # Update combined file
    all_dfs = []
    for ds in DATASETS:
        path = ABLATION_DIR / "datasets" / ds / "results" / "kl_bias_point_results.csv"
        all_dfs.append(pd.read_csv(path))
    combined = pd.concat(all_dfs, ignore_index=True)
    combined.to_csv(ABLATION_DIR / "kl_bias_point_all.csv", index=False)
    print(f"\nUpdated combined file")


if __name__ == "__main__":
    main()
