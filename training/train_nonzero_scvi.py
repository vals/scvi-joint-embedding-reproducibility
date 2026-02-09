"""
Train NonZeroSCVI on all datasets and compute reconstruction metrics.

This script trains the NonZeroSCVI model variant that only computes reconstruction
loss on non-zero observations, then evaluates reconstruction quality.

KL Weight Scaling:
    Uses scaled KL weight: kl_weight = KL_SCALE_CONSTANT * n_genes / n_latent
    This is especially important for NonZeroSCVI because normalize_by_nonzero=True
    reduces reconstruction loss to per-gene scale, which would otherwise cause
    posterior collapse due to KL dominating.

Usage:
    python train_nonzero_scvi.py              # Train on all datasets
    python train_nonzero_scvi.py OMIX002221   # Train on single dataset
    python train_nonzero_scvi.py --eval-only  # Only compute metrics (models must exist)
"""

import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import sys
from pathlib import Path

sys.path.insert(0, "/Users/val/Documents/Software/scvi-joint-embedding/src")

import json
import anndata as ad
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
import scvi

# Dataset configurations
DATASETS = {
    "OMIX002221": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/OMIX002221/OMIX002221.h5ad",
        "description": "Mouse brain scRNA-seq",
    },
    "GSE310923": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/GSE310923/GSE310923_PBMC.h5ad",
        "description": "Human PBMC scRNA-seq",
    },
    "GSE308009": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/GSE308009/GSE308009_combined.h5ad",
        "description": "Mouse aged/young treatment scRNA-seq",
        "layer": "counts",
    },
    "GSE282881": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/GSE282881/GSM8652069_processed_gex.h5ad",
        "description": "Human PBMC scRNA-seq (HVG subset)",
        "layer": "counts",
    },
    "GSE288481": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/GSE288481/GSE288481_mm_pdgfra.h5ad",
        "description": "Mouse PDGFRa+ fibroblasts scRNA-seq",
        "layer": "counts",
    },
    "GSE288761": {
        "path": "/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data/GSE288761/GSE288761_adata_CX3_cell_types.h5ad",
        "description": "Human brain cortex/brainstem scRNA-seq",
        "layer": "raw_counts",
    },
}

# Training hyperparameters (same as other ablation models)
N_LATENT = 32
MAX_EPOCHS = 25
BATCH_SIZE = 512
LEARNING_RATE = 0.004
GENE_LIKELIHOOD = "nb"

# KL weight scaling constant
# Formula: kl_weight = KL_SCALE_CONSTANT * n_genes / n_latent
# This keeps KL at a consistent ~0.1% of total loss regardless of gene count or latent dims
#
# NOTE: NonZeroVAE now normalizes BOTH reconstruction and KL by n_nonzero per cell,
# maintaining a consistent ratio and preventing the posterior collapse that occurred
# when only reconstruction was normalized.
KL_SCALE_CONSTANT = 0.005


def compute_scaled_kl_weight(n_genes: int, n_latent: int = N_LATENT) -> float:
    """Compute KL weight scaled by gene count and latent dimensions.

    Parameters
    ----------
    n_genes
        Number of genes in the dataset
    n_latent
        Number of latent dimensions

    Returns
    -------
    Scaled KL weight
    """
    return KL_SCALE_CONSTANT * n_genes / n_latent


def get_plan_kwargs(n_genes: int, n_latent: int = N_LATENT) -> dict:
    """Get training plan kwargs with scaled KL weight."""
    kl_weight = compute_scaled_kl_weight(n_genes, n_latent)
    return {
        "lr": LEARNING_RATE,
        "n_epochs_kl_warmup": None,
        "max_kl_weight": kl_weight,
    }


def get_output_dir(dataset_name: str) -> Path:
    """Get output directory for a dataset."""
    base = Path(__file__).parent.parent / "datasets" / dataset_name / "models"
    base.mkdir(parents=True, exist_ok=True)
    return base


def train_nonzero_scvi(adata, output_dir: Path, layer: str | None = None, batch_key: str | None = None):
    """Train NonZeroSCVI model."""
    print("\n" + "=" * 60)
    print("Training: NonZeroSCVI")
    print("=" * 60)

    save_path = output_dir / "nonzero" / "nonzero_scvi"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    plan_kwargs = get_plan_kwargs(adata.n_vars, N_LATENT)
    print(f"Scaled KL weight: {plan_kwargs['max_kl_weight']:.4f}")

    scvi.model.NonZeroSCVI.setup_anndata(adata, layer=layer, batch_key=batch_key)
    model = scvi.model.NonZeroSCVI(
        adata,
        n_latent=N_LATENT,
        gene_likelihood=GENE_LIKELIHOOD,
        normalize_by_nonzero=True,
    )
    print(model)

    model.train(
        max_epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        plan_kwargs=plan_kwargs,
        accelerator="mps",
    )

    model.save(save_path, overwrite=True)
    print(f"Saved to {save_path}")

    train_loss = float(model.history["elbo_train"].values[-1])
    print(f"Final training loss: {train_loss:.2f}")

    return model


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
        for tensors in tqdm(dataloader, desc="Computing metrics"):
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
        "n_genes": int(n_genes),
        "mean_nonzero_genes": float(n_nonzero.mean()),
        "sparsity": float(1 - n_nonzero.mean() / n_genes),
        "nll_per_gene_all": float(full_nll_per_gene.mean()),
        "nll_per_gene_nz": float(nonzero_nll_per_gene.mean()),
        "nll_per_gene_z": float(zero_nll_per_gene.mean()),
        "mean_abs_log2fc": float(results["mean_abs_log2fc"].mean()),
        "mean_signed_log2fc": float(results["mean_signed_log2fc"].mean()),
    }


def train_and_evaluate_dataset(dataset_name: str, eval_only: bool = False):
    """Train NonZeroSCVI and compute metrics for a single dataset."""
    dataset_config = DATASETS[dataset_name]
    output_dir = get_output_dir(dataset_name)
    layer = dataset_config.get("layer", None)
    batch_key = dataset_config.get("batch_key", None)

    print("=" * 60)
    print(f"DATASET: {dataset_name}")
    print(f"Description: {dataset_config['description']}")
    print("=" * 60)

    # Load data
    print(f"\nLoading data from {dataset_config['path']}...")
    adata = ad.read_h5ad(dataset_config["path"])
    print(f"Data shape: {adata.shape}")

    save_path = output_dir / "nonzero" / "nonzero_scvi"

    if eval_only:
        # Load existing model
        print(f"\nLoading existing model from {save_path}...")
        scvi.model.NonZeroSCVI.setup_anndata(adata, layer=layer, batch_key=batch_key)
        model = scvi.model.NonZeroSCVI.load(save_path, adata=adata)
    else:
        # Train model
        model = train_nonzero_scvi(adata, output_dir, layer=layer, batch_key=batch_key)

    # Compute metrics
    print("\nComputing reconstruction metrics...")
    results = compute_reconstruction_metrics(model, adata)
    summary = summarize_metrics(results)

    # Print summary
    print("\n" + "-" * 40)
    print("RECONSTRUCTION METRICS")
    print("-" * 40)
    print(f"Sparsity:           {summary['sparsity']:.1%}")
    print(f"NLL/gene (all):     {summary['nll_per_gene_all']:.4f}")
    print(f"NLL/gene (nz):      {summary['nll_per_gene_nz']:.4f}")
    print(f"NLL/gene (z):       {summary['nll_per_gene_z']:.4f}")
    print(f"|log2(μ/x)|:        {summary['mean_abs_log2fc']:.3f}")
    print(f"log2(μ/x) bias:     {summary['mean_signed_log2fc']:+.3f}")
    print("-" * 40)

    return summary


def main():
    eval_only = "--eval-only" in sys.argv
    datasets_to_process = [arg for arg in sys.argv[1:] if not arg.startswith("--")]

    if not datasets_to_process:
        datasets_to_process = list(DATASETS.keys())

    print("=" * 60)
    print("NonZeroSCVI Training and Evaluation")
    print("=" * 60)
    print(f"\nDatasets: {datasets_to_process}")
    print(f"Eval only: {eval_only}")
    print(f"\nTraining parameters:")
    print(f"  n_latent: {N_LATENT}")
    print(f"  max_epochs: {MAX_EPOCHS}")
    print(f"  batch_size: {BATCH_SIZE}")
    print(f"  learning_rate: {LEARNING_RATE}")
    print(f"  gene_likelihood: {GENE_LIKELIHOOD}")
    print(f"  n_epochs_kl_warmup: None")
    print(f"  KL scaling constant: {KL_SCALE_CONSTANT}")

    all_results = {}

    for dataset_name in datasets_to_process:
        if dataset_name not in DATASETS:
            print(f"\nUnknown dataset: {dataset_name}")
            continue

        try:
            summary = train_and_evaluate_dataset(dataset_name, eval_only=eval_only)
            all_results[dataset_name] = summary
        except Exception as e:
            print(f"\nError processing {dataset_name}: {e}")
            import traceback
            traceback.print_exc()

    # Print summary table
    if all_results:
        print("\n" + "=" * 80)
        print("SUMMARY: NonZeroSCVI Reconstruction Metrics")
        print("=" * 80)
        print(f"{'Dataset':<12} {'Sparsity':>10} {'NLL/g (nz)':>12} {'NLL/g (z)':>12} {'|log2FC|':>10} {'bias':>10}")
        print("-" * 80)
        for name, summary in all_results.items():
            print(
                f"{name:<12} "
                f"{summary['sparsity']:>10.1%} "
                f"{summary['nll_per_gene_nz']:>12.4f} "
                f"{summary['nll_per_gene_z']:>12.4f} "
                f"{summary['mean_abs_log2fc']:>10.3f} "
                f"{summary['mean_signed_log2fc']:>+10.3f}"
            )
        print("=" * 80)

        # Save results
        results_path = Path(__file__).parent.parent / "nonzero_scvi_results.json"
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nResults saved to: {results_path}")


if __name__ == "__main__":
    main()
