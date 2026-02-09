#!/usr/bin/env python
"""Compute reconstruction metrics for KL weight variant models.

Usage:
    python compute_kl_variant_metrics.py  # All datasets
    python compute_kl_variant_metrics.py OMIX002221  # Single dataset
"""

import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import sys
from pathlib import Path

sys.path.insert(0, "/Users/val/Documents/Software/scvi-joint-embedding/src")

import anndata as ad
import numpy as np
import torch
from tqdm import tqdm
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

# KL multipliers (same as in train_models.py)
KL_MULTIPLIERS = [0.1, 1.0, 10.0, 100.0, 1000.0]


def get_model_dir(dataset_name: str) -> Path:
    """Get model directory for a dataset."""
    return Path(__file__).parent.parent / "ablation" / "datasets" / dataset_name / "models"


def compute_reconstruction_metrics(model, adata, batch_size: int = 256) -> dict:
    """Compute reconstruction metrics for a trained model."""
    from scvi import REGISTRY_KEYS
    from scvi.dataloaders import AnnDataLoader

    adata_manager = model.get_anndata_manager(adata)
    dataloader = AnnDataLoader(
        adata_manager,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    device = model.device
    module = model.module
    module.eval()

    full_nll_list = []
    nonzero_nll_list = []
    n_nonzero_list = []
    zero_nll_list = []
    n_zeros_list = []
    mean_abs_log2fc_list = []
    mean_signed_log2fc_list = []

    with torch.inference_mode():
        for tensors in dataloader:
            x = tensors[REGISTRY_KEYS.X_KEY].to(device)

            inference_outputs = module.inference(**module._get_inference_input(tensors))
            z = inference_outputs["qz"].mean
            library = inference_outputs["library"]

            generative_inputs = module._get_generative_input(tensors, inference_outputs)
            generative_outputs = module.generative(**generative_inputs)

            px = generative_outputs["px"]
            log_prob = px.log_prob(x)

            # Full NLL
            full_nll = -log_prob.sum(dim=-1)

            # Non-zero mask and NLL
            nonzero_mask = x > 0
            n_nonzero = nonzero_mask.sum(dim=-1).float()
            nonzero_log_prob = log_prob * nonzero_mask.float()
            nonzero_nll = -nonzero_log_prob.sum(dim=-1)

            # Log2 fold change
            mu = px.mean
            log2_mu = torch.log2(mu.clamp(min=1e-10))
            log2_x = torch.log2(x.clamp(min=1))
            log2_fc = log2_mu - log2_x

            log2_fc_masked = log2_fc * nonzero_mask.float()
            mean_abs_log2fc = torch.abs(log2_fc_masked).sum(dim=-1) / n_nonzero.clamp(min=1)
            mean_signed_log2fc = log2_fc_masked.sum(dim=-1) / n_nonzero.clamp(min=1)

            # Zero NLL
            theta = px.theta
            if theta.dim() == 1:
                theta = theta.unsqueeze(0).expand(mu.shape[0], -1)
            nll_zero = -theta * torch.log(theta / (theta + mu))
            zero_mask = x == 0
            n_zeros = zero_mask.sum(dim=-1).float()
            nll_zero_masked = nll_zero * zero_mask.float()
            zero_nll = nll_zero_masked.sum(dim=-1)

            full_nll_list.append(full_nll.cpu().numpy())
            nonzero_nll_list.append(nonzero_nll.cpu().numpy())
            n_nonzero_list.append(n_nonzero.cpu().numpy())
            zero_nll_list.append(zero_nll.cpu().numpy())
            n_zeros_list.append(n_zeros.cpu().numpy())
            mean_abs_log2fc_list.append(mean_abs_log2fc.cpu().numpy())
            mean_signed_log2fc_list.append(mean_signed_log2fc.cpu().numpy())

    return {
        "full_nll": np.concatenate(full_nll_list),
        "nonzero_nll": np.concatenate(nonzero_nll_list),
        "n_nonzero": np.concatenate(n_nonzero_list),
        "zero_nll": np.concatenate(zero_nll_list),
        "n_zeros": np.concatenate(n_zeros_list),
        "n_genes": adata.n_vars,
        "mean_abs_log2fc": np.concatenate(mean_abs_log2fc_list),
        "mean_signed_log2fc": np.concatenate(mean_signed_log2fc_list),
    }


def summarize_metrics(results: dict) -> dict:
    """Compute summary statistics from per-cell metrics."""
    n_genes = results["n_genes"]
    n_nonzero = results["n_nonzero"]
    n_zeros = results["n_zeros"]

    full_nll_per_gene = results["full_nll"] / n_genes
    nonzero_nll_per_gene = results["nonzero_nll"] / n_nonzero
    zero_nll_per_gene = results["zero_nll"] / n_zeros

    return {
        "abs_log2fc": float(results["mean_abs_log2fc"].mean()),
        "signed_log2fc": float(results["mean_signed_log2fc"].mean()),
        "nll_nz": float(nonzero_nll_per_gene.mean()),
        "nll_z": float(zero_nll_per_gene.mean()),
        "nll_all": float(full_nll_per_gene.mean()),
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
            print(f"  Skipping {mult}x: model not found at {model_path}")
            continue

        print(f"\n  Processing KL={mult}x...")

        # Setup and load model
        scvi.model.SCVI.setup_anndata(adata, layer=layer)
        model = scvi.model.SCVI.load(model_path, adata=adata)

        # Compute metrics
        raw_metrics = compute_reconstruction_metrics(model, adata)
        summary = summarize_metrics(raw_metrics)
        results[mult] = summary

        print(f"    |log2(μ/x)|: {summary['abs_log2fc']:.2f}")
        print(f"    log2(μ/x):   {summary['signed_log2fc']:+.2f}")
        print(f"    NLL/gene (nz): {summary['nll_nz']:.4f}")
        print(f"    NLL/gene (z):  {summary['nll_z']:.4f}")
        print(f"    NLL/gene (all): {summary['nll_all']:.4f}")

    return results


def format_table_row(mult: float, metrics: dict) -> str:
    """Format a metrics dict as a markdown table row."""
    return (
        f"| KL={mult}x | "
        f"{metrics['abs_log2fc']:.2f} | "
        f"{metrics['signed_log2fc']:+.2f} | "
        f"{metrics['nll_nz']:.2f} | "
        f"{metrics['nll_z']:.3f} | "
        f"{metrics['nll_all']:.3f} |"
    )


def main():
    datasets_to_process = sys.argv[1:] if len(sys.argv) > 1 else list(DATASETS.keys())

    all_results = {}

    for dataset_name in datasets_to_process:
        if dataset_name not in DATASETS:
            print(f"Unknown dataset: {dataset_name}")
            continue

        results = process_dataset(dataset_name)
        all_results[dataset_name] = results

    # Print formatted table rows for each dataset
    print("\n" + "="*80)
    print("FORMATTED TABLE ROWS FOR EACH DATASET")
    print("="*80)

    for dataset_name, results in all_results.items():
        print(f"\n### {dataset_name}")
        print("| Model | |log2(μ/x)| | log2(μ/x) | NLL/gene (nz) | NLL/gene (z) | NLL/gene (all) |")
        print("| --- | --- | --- | --- | --- | --- |")
        for mult in sorted(results.keys()):
            print(format_table_row(mult, results[mult]))


if __name__ == "__main__":
    main()
