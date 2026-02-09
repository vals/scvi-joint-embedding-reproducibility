#!/usr/bin/env python
"""Compute per-gene correlation metrics for KL weight variant models.

Usage:
    python compute_kl_variant_correlations.py  # All datasets
    python compute_kl_variant_correlations.py OMIX002221  # Single dataset
"""

import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import sys
from pathlib import Path

sys.path.insert(0, "/Users/val/Documents/Software/scvi-joint-embedding/src")

import anndata as ad
import numpy as np
import torch
from scipy import stats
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

# KL multipliers
KL_MULTIPLIERS = [0.1, 1.0, 10.0, 100.0, 1000.0]

# Sampling parameters
N_CELLS_SAMPLE = 5000
N_GENES_SAMPLE = 5000
MIN_EXPRESSING_CELLS = 100
PSEUDOCOUNT = 1e-4


def get_model_dir(dataset_name: str) -> Path:
    """Get model directory for a dataset."""
    return Path(__file__).parent.parent / "ablation" / "datasets" / dataset_name / "models"


def compute_correlation_metrics(
    model, adata, n_cells: int = N_CELLS_SAMPLE, n_genes: int = N_GENES_SAMPLE,
    min_expressing: int = MIN_EXPRESSING_CELLS, pseudocount: float = PSEUDOCOUNT
) -> dict:
    """Compute per-gene correlation metrics."""
    from scvi import REGISTRY_KEYS

    # Sample cells
    np.random.seed(42)
    if adata.n_obs > n_cells:
        cell_idx = np.random.choice(adata.n_obs, n_cells, replace=False)
    else:
        cell_idx = np.arange(adata.n_obs)

    # Sample genes
    if adata.n_vars > n_genes:
        gene_idx = np.random.choice(adata.n_vars, n_genes, replace=False)
    else:
        gene_idx = np.arange(adata.n_vars)

    # Get observed counts
    adata_sub = adata[cell_idx, :][:, gene_idx].copy()

    # Get counts matrix
    adata_manager = model.get_anndata_manager(adata)
    X_key = adata_manager.data_registry[REGISTRY_KEYS.X_KEY]
    layer = X_key.get("attr_key", None)

    if layer:
        X = adata_sub.layers[layer]
    else:
        X = adata_sub.X

    if hasattr(X, 'toarray'):
        X = X.toarray()
    X = np.asarray(X)

    # Get library sizes
    lib_sizes = X.sum(axis=1, keepdims=True)
    lib_sizes = np.maximum(lib_sizes, 1)

    # Get model predictions for sampled cells
    model.module.eval()
    device = model.device

    # Run inference on the subset
    adata_full_genes = adata[cell_idx, :].copy()
    scvi.model.SCVI.setup_anndata(adata_full_genes, layer=layer)

    with torch.inference_mode():
        # Get latent representation
        qz = model.get_latent_representation(adata_full_genes, give_mean=True)

        # Get generative outputs
        scdl = model._make_data_loader(adata_full_genes, batch_size=256)

        mu_list = []
        for tensors in scdl:
            inference_outputs = model.module.inference(**model.module._get_inference_input(tensors))
            generative_inputs = model.module._get_generative_input(tensors, inference_outputs)
            generative_outputs = model.module.generative(**generative_inputs)
            mu_list.append(generative_outputs["px"].mean.cpu().numpy())

        mu_full = np.vstack(mu_list)

    # Subset to sampled genes
    mu = mu_full[:, gene_idx]

    # Compute rates (normalize by library size)
    observed_rate = X / lib_sizes
    predicted_rate = mu / lib_sizes

    # Log transform with pseudocount
    log_obs = np.log10(observed_rate + pseudocount)
    log_pred = np.log10(predicted_rate + pseudocount)

    # All-cells correlation (per gene)
    all_cells_corrs = []
    for g in range(X.shape[1]):
        r, _ = stats.pearsonr(log_obs[:, g], log_pred[:, g])
        if not np.isnan(r):
            all_cells_corrs.append(r)

    # Non-zero correlation (per gene, only for genes with enough expressing cells)
    nonzero_corrs = []
    for g in range(X.shape[1]):
        nonzero_mask = X[:, g] > 0
        n_expressing = nonzero_mask.sum()

        if n_expressing >= min_expressing:
            obs_nz = np.log10(observed_rate[nonzero_mask, g] + 1e-10)  # tiny epsilon only
            pred_nz = np.log10(predicted_rate[nonzero_mask, g] + pseudocount)
            r, _ = stats.pearsonr(obs_nz, pred_nz)
            if not np.isnan(r):
                nonzero_corrs.append(r)

    return {
        "all_cells": float(np.mean(all_cells_corrs)) if all_cells_corrs else 0.0,
        "nonzero": float(np.mean(nonzero_corrs)) if nonzero_corrs else 0.0,
        "n_genes_all": len(all_cells_corrs),
        "n_genes_nz": len(nonzero_corrs),
    }


def process_dataset(dataset_name: str):
    """Process all KL variant models for a dataset."""
    config = DATASETS[dataset_name]
    model_dir = get_model_dir(dataset_name)
    layer = config.get("layer", None)

    print(f"\n{'='*60}")
    print(f"DATASET: {dataset_name}")
    print(f"{'='*60}")

    # Load data
    print(f"Loading data from {config['path']}...")
    adata = ad.read_h5ad(config["path"])
    print(f"Data shape: {adata.shape}")

    results = {}

    for mult in KL_MULTIPLIERS:
        mult_str = str(mult).replace(".", "_")
        model_path = model_dir / "kl_weight" / f"kl_mult_{mult_str}"

        if not model_path.exists():
            print(f"  Skipping {mult}x: model not found")
            continue

        print(f"\n  Processing KL={mult}x...")

        # Setup and load model
        scvi.model.SCVI.setup_anndata(adata, layer=layer)
        model = scvi.model.SCVI.load(model_path, adata=adata)

        # Compute metrics
        metrics = compute_correlation_metrics(model, adata)
        results[mult] = metrics

        print(f"    All cells:  {metrics['all_cells']:.3f} ({metrics['n_genes_all']} genes)")
        print(f"    Non-zero:   {metrics['nonzero']:.3f} ({metrics['n_genes_nz']} genes)")

    return results


def main():
    datasets_to_process = sys.argv[1:] if len(sys.argv) > 1 else list(DATASETS.keys())

    all_results = {}

    for dataset_name in datasets_to_process:
        if dataset_name not in DATASETS:
            print(f"Unknown dataset: {dataset_name}")
            continue

        results = process_dataset(dataset_name)
        all_results[dataset_name] = results

    # Print formatted table rows
    print("\n" + "="*80)
    print("FORMATTED TABLE ROWS FOR EACH DATASET")
    print("="*80)

    for dataset_name, results in all_results.items():
        print(f"\n### {dataset_name}")
        print("| Model | All Cells | Non-Zero |")
        print("| --- | --- | --- |")
        for mult in sorted(results.keys()):
            m = results[mult]
            label = f"KL={mult}x" if mult != 1.0 else "KL=1x (baseline)"
            print(f"| {label} | {m['all_cells']:.3f} | {m['nonzero']:.3f} |")


if __name__ == "__main__":
    main()
