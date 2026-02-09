#!/usr/bin/env python
"""Compute reconstruction and correlation metrics for all models.

Outputs results in a format ready for updating the reconstruction_nll_results notes.

Usage:
    python compute_all_metrics.py                    # All datasets, all models
    python compute_all_metrics.py --dataset OMIX002221
    python compute_all_metrics.py --models reference joint  # Just reference and joint_embedding models
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from tqdm import tqdm

# Add scvi source to path
sys.path.insert(0, "/Users/val/Documents/Software/scvi-joint-embedding/src")

# Base directories
DATA_DIR = Path("/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Single cell data")
ABLATION_DIR = Path("/Users/val/Library/CloudStorage/GoogleDrive-valentine.svensson@gmail.com/My Drive/Blog/260116 - d - SCVI joint embedding/ablation/datasets")

# Dataset configurations
DATASETS = {
    "OMIX002221": {
        "data": DATA_DIR / "OMIX002221" / "OMIX002221.h5ad",
        "layer": None,
    },
    "GSE310923": {
        "data": DATA_DIR / "GSE310923" / "GSE310923_PBMC.h5ad",
        "layer": None,
    },
    "GSE308009": {
        "data": DATA_DIR / "GSE308009" / "GSE308009_combined.h5ad",
        "layer": "counts",
    },
    "GSE282881": {
        "data": DATA_DIR / "GSE282881" / "GSM8652069_processed_gex.h5ad",
        "layer": "counts",
    },
    "GSE288481": {
        "data": DATA_DIR / "GSE288481" / "GSE288481_mm_pdgfra.h5ad",
        "layer": "counts",
    },
    "GSE288761": {
        "data": DATA_DIR / "GSE288761" / "GSE288761_adata_CX3_cell_types.h5ad",
        "layer": "raw_counts",
    },
}

# Model configurations - grouped by category
MODEL_GROUPS = {
    "reference": {
        "SCVI reference": "reference/scvi",
    },
    "joint": {
        "w=0.1": "joint_embedding/w_0_1",
        "w=1": "joint_embedding/w_1",
        "w=10": "joint_embedding/w_10",
        "w=100": "joint_embedding/w_100",
        "w=1000": "joint_embedding/w_1000",
    },
    "thinned": {
        "Thinned SCVI": "thinned/thinned_scvi",
        "Deterministic Thinned": "thinned/deterministic_thinned_scvi",
    },
    "kl": {
        "KL=0.1x": "kl_weight/kl_0_1",
        "KL=1x": "kl_weight/kl_1_0",
        "KL=10x": "kl_weight/kl_10_0",
        "KL=100x": "kl_weight/kl_100_0",
        "KL=1000x": "kl_weight/kl_1000_0",
    },
}


def detect_model_type(model_path: Path) -> str:
    """Auto-detect model type from saved registry."""
    registry_path = model_path / "model.pt"
    if not registry_path.exists():
        raise FileNotFoundError(f"Model file not found: {registry_path}")

    checkpoint = torch.load(registry_path, map_location="cpu", weights_only=False)
    attr_dict = checkpoint.get("attr_dict", {})
    registry = attr_dict.get("registry_", {})
    model_name = registry.get("model_name", "SCVI")

    model_name_map = {
        "SCVI": "scvi",
        "JointEmbeddingSCVI": "joint",
        "ThinnedSCVI": "thinned",
        "DeterministicThinnedSCVI": "deterministic_thinned",
        "NonZeroSCVI": "nonzero",
    }
    return model_name_map.get(model_name, "scvi")


def load_model(model_path: Path, adata, model_type: str):
    """Load a model of the specified type."""
    import scvi

    model_classes = {
        "scvi": scvi.model.SCVI,
        "joint": scvi.model.JointEmbeddingSCVI,
        "thinned": scvi.model.ThinnedSCVI,
        "deterministic_thinned": scvi.model.DeterministicThinnedSCVI,
        "nonzero": scvi.model.NonZeroSCVI,
    }

    model_cls = model_classes.get(model_type, scvi.model.SCVI)
    allowed_classes = list(model_classes.keys())

    model = model_cls.load(
        str(model_path),
        adata=adata,
        allowed_classes_names_list=["SCVI", "JointEmbeddingSCVI", "ThinnedSCVI", "DeterministicThinnedSCVI", "NonZeroSCVI"],
    )
    model.module.eval()

    if torch.backends.mps.is_available():
        model.to_device("mps")

    return model


def compute_reconstruction_metrics(model, adata, batch_size: int = 256) -> dict:
    """Compute NLL and log2 fold change metrics."""
    from scvi import REGISTRY_KEYS
    from scvi.dataloaders import AnnDataLoader

    adata_manager = model.get_anndata_manager(adata)
    dataloader = AnnDataLoader(adata_manager, batch_size=batch_size, shuffle=False, drop_last=False)
    device = model.device
    module = model.module

    full_nll_list = []
    nonzero_nll_list = []
    n_nonzero_list = []
    zero_nll_list = []
    n_zeros_list = []
    mean_abs_log2fc_list = []
    mean_signed_log2fc_list = []

    with torch.inference_mode():
        for tensors in tqdm(dataloader, desc="Computing metrics", leave=False):
            x = tensors[REGISTRY_KEYS.X_KEY].to(device)
            inference_outputs = module.inference(**module._get_inference_input(tensors))
            generative_inputs = module._get_generative_input(tensors, inference_outputs)
            generative_outputs = module.generative(**generative_inputs)
            px = generative_outputs["px"]

            log_prob = px.log_prob(x)
            full_nll = -log_prob.sum(dim=-1)

            nonzero_mask = x > 0
            n_nonzero = nonzero_mask.sum(dim=-1).float()
            nonzero_log_prob = log_prob * nonzero_mask.float()
            nonzero_nll = -nonzero_log_prob.sum(dim=-1)

            mu = px.mean
            log2_mu = torch.log2(mu.clamp(min=1e-10))
            log2_x = torch.log2(x.clamp(min=1))
            log2_fc = log2_mu - log2_x

            log2_fc_masked = log2_fc * nonzero_mask.float()
            mean_abs_log2fc = torch.abs(log2_fc_masked).sum(dim=-1) / n_nonzero.clamp(min=1)
            mean_signed_log2fc = log2_fc_masked.sum(dim=-1) / n_nonzero.clamp(min=1)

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

    n_genes = adata.n_vars
    full_nll = np.concatenate(full_nll_list)
    nonzero_nll = np.concatenate(nonzero_nll_list)
    n_nonzero = np.concatenate(n_nonzero_list)
    zero_nll = np.concatenate(zero_nll_list)
    n_zeros = np.concatenate(n_zeros_list)
    mean_abs_log2fc = np.concatenate(mean_abs_log2fc_list)
    mean_signed_log2fc = np.concatenate(mean_signed_log2fc_list)

    return {
        "abs_log2fc": mean_abs_log2fc.mean(),
        "signed_log2fc": mean_signed_log2fc.mean(),
        "nll_per_gene_nz": (nonzero_nll / n_nonzero).mean(),
        "nll_per_gene_z": (zero_nll / n_zeros).mean(),
        "nll_per_gene_all": (full_nll / n_genes).mean(),
    }


def compute_correlation_metrics(model, adata, n_cells: int = 5000, n_genes: int = 5000, seed: int = 42) -> dict:
    """Compute per-gene correlation between observed and predicted."""
    np.random.seed(seed)

    n_cells = min(n_cells, adata.n_obs)
    n_genes = min(n_genes, adata.n_vars)

    cell_idx = np.sort(np.random.choice(adata.n_obs, n_cells, replace=False))
    gene_idx = np.sort(np.random.choice(adata.n_vars, n_genes, replace=False))

    adata_cells = adata[cell_idx]
    X = adata_cells.X
    if sparse.issparse(X):
        X = X.toarray()
    else:
        X = np.asarray(X)

    lib_sizes = X.sum(axis=1, keepdims=True)
    X_subset = X[:, gene_idx]

    pseudocount = 1e-4
    observed = np.log10(X_subset / lib_sizes + pseudocount)

    with torch.inference_mode():
        rate = model.get_normalized_expression(adata_cells, library_size=1.0, return_numpy=True)
    rate_subset = rate[:, gene_idx]
    predicted = np.log10(rate_subset + pseudocount)

    # All cells correlation
    obs_centered = observed - observed.mean(axis=0)
    pred_centered = predicted - predicted.mean(axis=0)
    num = (obs_centered * pred_centered).sum(axis=0)
    denom = np.sqrt((obs_centered**2).sum(axis=0) * (pred_centered**2).sum(axis=0))
    with np.errstate(divide='ignore', invalid='ignore'):
        all_corr = np.nan_to_num(num / denom, nan=0.0)

    # Non-zero correlation (for genes with >= 100 expressing cells)
    min_nonzero = 100
    observed_rate = X_subset / lib_sizes
    nz_corrs = []
    for g in range(n_genes):
        mask = X_subset[:, g] > 0
        if mask.sum() < min_nonzero:
            continue
        obs_log = np.log10(observed_rate[mask, g])
        pred_log = np.log10(rate_subset[mask, g] + 1e-10)
        obs_c = obs_log - obs_log.mean()
        pred_c = pred_log - pred_log.mean()
        d = np.sqrt((obs_c**2).sum() * (pred_c**2).sum())
        if d > 0:
            nz_corrs.append((obs_c * pred_c).sum() / d)

    return {
        "corr_all": all_corr.mean(),
        "corr_nonzero": np.mean(nz_corrs) if nz_corrs else np.nan,
    }


def main():
    parser = argparse.ArgumentParser(description="Compute all metrics for models")
    parser.add_argument("--dataset", type=str, default=None, help="Specific dataset (default: all)")
    parser.add_argument("--models", nargs="+", default=None,
                       choices=["reference", "joint", "thinned", "kl", "all"],
                       help="Model groups to run (default: all)")
    parser.add_argument("--skip-correlation", action="store_true", help="Skip correlation metrics")
    args = parser.parse_args()

    import anndata

    datasets = [args.dataset] if args.dataset else list(DATASETS.keys())
    model_groups = args.models if args.models and "all" not in args.models else list(MODEL_GROUPS.keys())

    # Collect all models to run
    models_to_run = {}
    for group in model_groups:
        models_to_run.update(MODEL_GROUPS[group])

    all_results = []

    for dataset_name in datasets:
        if dataset_name not in DATASETS:
            print(f"Unknown dataset: {dataset_name}")
            continue

        config = DATASETS[dataset_name]
        data_path = config["data"]

        print(f"\n{'='*70}")
        print(f"DATASET: {dataset_name}")
        print(f"{'='*70}")

        if not data_path.exists():
            print(f"  Data not found: {data_path}")
            continue

        # Load data once per dataset
        print(f"Loading {data_path}...")
        adata = anndata.read_h5ad(data_path)
        if config["layer"]:
            adata.X = adata.layers[config["layer"]]
        print(f"  {adata.n_obs} cells x {adata.n_vars} genes")

        for model_name, model_subpath in models_to_run.items():
            model_path = ABLATION_DIR / dataset_name / "models" / model_subpath

            if not model_path.exists():
                print(f"  {model_name}: not found")
                continue

            print(f"\n  {model_name}...")
            try:
                model_type = detect_model_type(model_path)
                model = load_model(model_path, adata, model_type)

                # Reconstruction metrics
                recon = compute_reconstruction_metrics(model, adata)

                # Correlation metrics
                if not args.skip_correlation:
                    corr = compute_correlation_metrics(model, adata)
                else:
                    corr = {"corr_all": np.nan, "corr_nonzero": np.nan}

                result = {
                    "dataset": dataset_name,
                    "model": model_name,
                    **recon,
                    **corr,
                }
                all_results.append(result)

                print(f"    |log2fc|={recon['abs_log2fc']:.2f}  log2fc={recon['signed_log2fc']:+.2f}  "
                      f"NLL(nz)={recon['nll_per_gene_nz']:.2f}  NLL(z)={recon['nll_per_gene_z']:.3f}  "
                      f"NLL(all)={recon['nll_per_gene_all']:.3f}")
                if not args.skip_correlation:
                    print(f"    corr(all)={corr['corr_all']:.3f}  corr(nz)={corr['corr_nonzero']:.3f}")

            except Exception as e:
                print(f"    ERROR: {e}")
                import traceback
                traceback.print_exc()

    # Print summary tables
    if all_results:
        df = pd.DataFrame(all_results)

        print("\n\n" + "="*80)
        print("RECONSTRUCTION METRICS SUMMARY")
        print("="*80)
        for dataset in df["dataset"].unique():
            dfd = df[df["dataset"] == dataset]
            print(f"\n{dataset}:")
            print(f"{'Model':<25} {'|log2fc|':>8} {'log2fc':>8} {'NLL(nz)':>8} {'NLL(z)':>8} {'NLL(all)':>8}")
            print("-"*75)
            for _, row in dfd.iterrows():
                print(f"{row['model']:<25} {row['abs_log2fc']:>8.2f} {row['signed_log2fc']:>+8.2f} "
                      f"{row['nll_per_gene_nz']:>8.2f} {row['nll_per_gene_z']:>8.3f} {row['nll_per_gene_all']:>8.3f}")

        if not args.skip_correlation:
            print("\n\n" + "="*80)
            print("CORRELATION METRICS SUMMARY")
            print("="*80)
            for dataset in df["dataset"].unique():
                dfd = df[df["dataset"] == dataset]
                print(f"\n{dataset}:")
                print(f"{'Model':<25} {'All Cells':>10} {'Non-Zero':>10}")
                print("-"*50)
                for _, row in dfd.iterrows():
                    print(f"{row['model']:<25} {row['corr_all']:>10.3f} {row['corr_nonzero']:>10.3f}")

        # Save to CSV
        output_path = Path(__file__).parent.parent / "metrics_results.csv"
        df.to_csv(output_path, index=False)
        print(f"\n\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
