"""
Train all ablation models for a given dataset.

Usage:
    python train_models.py OMIX002221
    python train_models.py GSE310923
    python train_models.py GSE308009
    python train_models.py GSE308009 --kl-only  # Only train KL weight variants

Models trained:
- reference/scvi: Standard SCVI baseline
- joint_embedding/w_{0.1,1,10,100,1000}: JointEmbeddingSCVI with varying CCO weights
- thinned/thinned_scvi: ThinnedSCVI ablation (thinned input, no CCO loss)
- kl_weight/kl_mult_{0.1,1,10,100,1000}: SCVI with KL weight multipliers

KL Weight Scaling:
    All models use scaled KL weight: kl_weight = KL_SCALE_CONSTANT * n_genes / n_latent
    This ensures consistent KL influence (~0.1%) regardless of gene count or latent dims.
    The KL weight variants test multipliers (0.1x, 0.5x, 2x, 5x) of this baseline.

All models trained with n_epochs_kl_warmup=None to ensure full KL from epoch 1.
"""

import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import sys
from pathlib import Path

sys.path.insert(0, "/Users/val/Documents/Software/scvi-joint-embedding/src")

import anndata as ad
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

# Training hyperparameters
N_LATENT = 32
MAX_EPOCHS = 25
BATCH_SIZE = 512
LEARNING_RATE = 0.004
GENE_LIKELIHOOD = "nb"

# KL weight scaling constant
# Formula: kl_weight = KL_SCALE_CONSTANT * n_genes / n_latent
# This keeps KL at a consistent ~0.1% of total loss regardless of gene count or latent dims
# Rationale: reconstruction loss scales with n_genes, KL scales with n_latent
# Without scaling, KL influence varies from ~0.02% (32k genes) to ~0.3% (2k genes)
KL_SCALE_CONSTANT = 0.005


def compute_scaled_kl_weight(n_genes: int, n_latent: int = N_LATENT) -> float:
    """Compute KL weight scaled by gene count and latent dimensions.

    This ensures consistent KL influence (~0.1% of loss) regardless of:
    - Number of genes (reconstruction scales with n_genes)
    - Latent dimensionality (KL scales with n_latent)

    Parameters
    ----------
    n_genes
        Number of genes in the dataset
    n_latent
        Number of latent dimensions (default: N_LATENT)

    Returns
    -------
    Scaled KL weight
    """
    return KL_SCALE_CONSTANT * n_genes / n_latent


def get_plan_kwargs(n_genes: int, n_latent: int = N_LATENT) -> dict:
    """Get training plan kwargs with scaled KL weight.

    Parameters
    ----------
    n_genes
        Number of genes in the dataset
    n_latent
        Number of latent dimensions

    Returns
    -------
    Dictionary of plan kwargs including scaled max_kl_weight
    """
    kl_weight = compute_scaled_kl_weight(n_genes, n_latent)
    return {
        "lr": LEARNING_RATE,
        "n_epochs_kl_warmup": None,  # Apply full KL from epoch 1
        "max_kl_weight": kl_weight,
    }


# CCO weights to test
CCO_WEIGHTS = [0.1, 1.0, 10.0, 100.0, 1000.0]

# KL weight multipliers to test (relative to scaled baseline)
# These multiply the scaled KL weight to test sensitivity across a wide range:
#   0.1x  → ~0.01% KL (negligible)
#   1x    → ~0.1%  KL (baseline)
#   10x   → ~1%    KL (noticeable)
#   100x  → ~10%   KL (substantial)
#   1000x → ~50%   KL (dominant)
KL_WEIGHT_MULTIPLIERS = [0.1, 1.0, 10.0, 100.0, 1000.0]


def get_output_dir(dataset_name: str) -> Path:
    """Get output directory for a dataset."""
    base = Path(__file__).parent.parent / "datasets" / dataset_name / "models"
    base.mkdir(parents=True, exist_ok=True)
    return base


def train_reference_scvi(adata, output_dir: Path, layer: str | None = None, batch_key: str | None = None):
    """Train standard SCVI reference model."""
    print("\n" + "=" * 60)
    print("Training: Reference SCVI")
    print("=" * 60)

    save_path = output_dir / "reference" / "scvi"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    plan_kwargs = get_plan_kwargs(adata.n_vars, N_LATENT)
    print(f"Scaled KL weight: {plan_kwargs['max_kl_weight']:.4f}")

    scvi.model.SCVI.setup_anndata(adata, layer=layer, batch_key=batch_key)
    model = scvi.model.SCVI(
        adata,
        n_latent=N_LATENT,
        gene_likelihood=GENE_LIKELIHOOD,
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


def train_joint_embedding_models(adata, output_dir: Path, layer: str | None = None, batch_key: str | None = None):
    """Train JointEmbeddingSCVI with different CCO weights."""
    plan_kwargs = get_plan_kwargs(adata.n_vars, N_LATENT)

    for w in CCO_WEIGHTS:
        print(f"\n{'=' * 60}")
        print(f"Training: JointEmbeddingSCVI (CCO weight={w})")
        print("=" * 60)
        print(f"Scaled KL weight: {plan_kwargs['max_kl_weight']:.4f}")

        w_str = str(w).replace(".0", "").replace(".", "_")
        save_path = output_dir / "joint_embedding" / f"w_{w_str}"
        save_path.parent.mkdir(parents=True, exist_ok=True)

        scvi.model.JointEmbeddingSCVI.setup_anndata(adata, layer=layer, batch_key=batch_key)
        model = scvi.model.JointEmbeddingSCVI(
            adata,
            n_latent=N_LATENT,
            gene_likelihood=GENE_LIKELIHOOD,
            joint_embedding_weight=w,
            use_joint_embedding=True,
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


def train_joint_embedding_only(adata, output_dir: Path, layer: str | None = None, batch_key: str | None = None):
    """Train JointEmbeddingSCVI with CCO loss only (no reconstruction).

    This ablation tests whether the CCO self-supervised loss alone can learn
    useful representations, without the reconstruction signal.
    """
    print("\n" + "=" * 60)
    print("Training: JointEmbedding-only (CCO only, no reconstruction)")
    print("=" * 60)

    save_path = output_dir / "joint_embedding" / "cco_only"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    plan_kwargs = get_plan_kwargs(adata.n_vars, N_LATENT)
    print(f"Scaled KL weight: {plan_kwargs['max_kl_weight']:.4f}")
    print("Reconstruction weight: 0.0 (CCO loss only)")

    scvi.model.JointEmbeddingSCVI.setup_anndata(adata, layer=layer, batch_key=batch_key)
    model = scvi.model.JointEmbeddingSCVI(
        adata,
        n_latent=N_LATENT,
        gene_likelihood=GENE_LIKELIHOOD,
        joint_embedding_weight=10.0,  # Use w=10 as baseline CCO weight
        use_joint_embedding=True,
        reconstruction_weight=0.0,  # Disable reconstruction loss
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


def train_thinned_scvi(adata, output_dir: Path, layer: str | None = None, batch_key: str | None = None):
    """Train ThinnedSCVI for ablation (thinned input, no CCO loss)."""
    print("\n" + "=" * 60)
    print("Training: ThinnedSCVI (ablation)")
    print("=" * 60)

    save_path = output_dir / "thinned" / "thinned_scvi"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    plan_kwargs = get_plan_kwargs(adata.n_vars, N_LATENT)
    print(f"Scaled KL weight: {plan_kwargs['max_kl_weight']:.4f}")

    scvi.model.ThinnedSCVI.setup_anndata(adata, layer=layer, batch_key=batch_key)
    model = scvi.model.ThinnedSCVI(
        adata,
        min_library_size=10.0,
        n_latent=N_LATENT,
        gene_likelihood=GENE_LIKELIHOOD,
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


def train_kl_weight_models(adata, output_dir: Path, layer: str | None = None, batch_key: str | None = None):
    """Train SCVI with different KL weight multipliers.

    Tests sensitivity to KL weight by applying multipliers to the scaled baseline.
    This ensures the test range is meaningful regardless of gene count.
    """
    base_kl_weight = compute_scaled_kl_weight(adata.n_vars, N_LATENT)
    print(f"\nBase scaled KL weight: {base_kl_weight:.4f}")

    for multiplier in KL_WEIGHT_MULTIPLIERS:
        kl_w = base_kl_weight * multiplier
        print(f"\n{'=' * 60}")
        print(f"Training: SCVI (KL multiplier={multiplier}x, weight={kl_w:.4f})")
        print("=" * 60)

        mult_str = str(multiplier).replace(".", "_")
        save_path = output_dir / "kl_weight" / f"kl_mult_{mult_str}"
        save_path.parent.mkdir(parents=True, exist_ok=True)

        scvi.model.SCVI.setup_anndata(adata, layer=layer, batch_key=batch_key)
        model = scvi.model.SCVI(
            adata,
            n_latent=N_LATENT,
            gene_likelihood=GENE_LIKELIHOOD,
        )
        print(model)

        model.train(
            max_epochs=MAX_EPOCHS,
            batch_size=BATCH_SIZE,
            plan_kwargs={
                "lr": LEARNING_RATE,
                "n_epochs_kl_warmup": None,
                "max_kl_weight": kl_w,
            },
            accelerator="mps",
        )

        model.save(save_path, overwrite=True)
        print(f"Saved to {save_path}")

        train_loss = float(model.history["elbo_train"].values[-1])
        print(f"Final training loss: {train_loss:.2f}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python train_models.py <dataset_name> [options]")
        print("\nOptions:")
        print("  --all             Train all models (default if no options)")
        print("  --reference       Train reference SCVI only")
        print("  --joint           Train JointEmbeddingSCVI models (all CCO weights)")
        print("  --joint-only      Train JointEmbedding CCO-only model (no reconstruction)")
        print("  --thinned         Train ThinnedSCVI and DeterministicThinnedSCVI")
        print("  --kl              Train KL weight multiplier variants")
        print(f"\nAvailable datasets: {list(DATASETS.keys())}")
        sys.exit(1)

    dataset_name = sys.argv[1]
    args = sys.argv[2:]

    if dataset_name not in DATASETS:
        print(f"Unknown dataset: {dataset_name}")
        print(f"Available datasets: {list(DATASETS.keys())}")
        sys.exit(1)

    # Parse options
    train_all = "--all" in args or len(args) == 0
    train_reference = "--reference" in args or train_all
    train_joint = "--joint" in args or train_all
    train_joint_only = "--joint-only" in args or train_all
    train_thinned = "--thinned" in args  # Not included in --all (already done)
    train_kl = "--kl" in args  # Not included in --all (already done)

    dataset_config = DATASETS[dataset_name]
    output_dir = get_output_dir(dataset_name)
    layer = dataset_config.get("layer", None)
    batch_key = dataset_config.get("batch_key", None)

    print("=" * 60)
    print(f"TRAINING MODELS FOR: {dataset_name}")
    print(f"Description: {dataset_config['description']}")
    print("=" * 60)

    # Load data first to get n_genes for KL scaling
    print(f"\nLoading data from {dataset_config['path']}...")
    adata = ad.read_h5ad(dataset_config["path"])
    print(f"Data shape: {adata.shape}")

    # Compute scaled KL weight
    scaled_kl_weight = compute_scaled_kl_weight(adata.n_vars, N_LATENT)

    print(f"\nTraining parameters:")
    print(f"  n_latent: {N_LATENT}")
    print(f"  max_epochs: {MAX_EPOCHS}")
    print(f"  batch_size: {BATCH_SIZE}")
    print(f"  learning_rate: {LEARNING_RATE}")
    print(f"  gene_likelihood: {GENE_LIKELIHOOD}")
    print(f"  n_epochs_kl_warmup: None (disabled)")
    print(f"  KL scaling: {KL_SCALE_CONSTANT} * {adata.n_vars} / {N_LATENT} = {scaled_kl_weight:.4f}")
    if layer:
        print(f"  layer: {layer}")
    if batch_key:
        print(f"  batch_key: {batch_key}")
    print(f"\nOutput directory: {output_dir}")

    # Print what will be trained
    print("\nModels to train:")
    if train_reference:
        print("  - Reference SCVI")
    if train_joint:
        print("  - JointEmbeddingSCVI (CCO weights: 0.1, 1, 10, 100, 1000)")
    if train_joint_only:
        print("  - JointEmbedding CCO-only (no reconstruction)")
    if train_thinned:
        print("  - ThinnedSCVI")
    if train_kl:
        print("  - KL weight variants (0.1x, 1x, 10x, 100x, 1000x)")

    # Train models
    if train_reference:
        train_reference_scvi(adata, output_dir, layer=layer, batch_key=batch_key)

    if train_joint:
        train_joint_embedding_models(adata, output_dir, layer=layer, batch_key=batch_key)

    if train_joint_only:
        train_joint_embedding_only(adata, output_dir, layer=layer, batch_key=batch_key)

    if train_thinned:
        train_thinned_scvi(adata, output_dir, layer=layer, batch_key=batch_key)

    if train_kl:
        train_kl_weight_models(adata, output_dir, layer=layer, batch_key=batch_key)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Models saved to: {output_dir}")


if __name__ == "__main__":
    main()
