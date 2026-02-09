#!/usr/bin/env python3
"""
Compute baseline reconstruction losses for count data.

Computes negative log probability under NB distribution for naive baselines:
1. Predict ~0 (very small constant)
2. Gene means (marginal gene expression)
3. Library-scaled gene means (accounting for cell library size)

Uses sparse-aware computation to minimize memory usage.

Usage:
    python compute_baseline_reconstruction.py <h5ad_path> [--dispersion <value>]
"""

import argparse
import sys
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse
from scipy.special import gammaln


def nb_nll_sparse(X_sparse, mu_gene, theta, lib_scale=None, nonzero_only=False, return_per_cell=False):
    """
    Compute NB negative log likelihood efficiently for sparse data.

    Parameters
    ----------
    X_sparse : scipy.sparse matrix
        Sparse count matrix (cells x genes)
    mu_gene : np.ndarray
        Mean per gene, shape (n_genes,)
    theta : np.ndarray or float
        Dispersion per gene, shape (n_genes,) or scalar
    lib_scale : np.ndarray, optional
        Library size scaling factor per cell, shape (n_cells,)
        If provided, mu = mu_gene * lib_scale
    nonzero_only : bool
        If True, only compute NLL for genes with observed non-zero counts
    return_per_cell : bool
        If True, return the per-cell NLL array instead of mean/std

    Returns
    -------
    If return_per_cell=False: mean_nll, std_nll : float
        Mean and std of NLL across cells
    If return_per_cell=True: nll_per_cell : np.ndarray
        NLL for each cell, shape (n_cells,)
    """
    n_cells, n_genes = X_sparse.shape

    # Ensure theta is array
    theta = np.atleast_1d(theta).astype(np.float64)
    if len(theta) == 1:
        theta = np.full(n_genes, theta[0])

    mu_gene = np.asarray(mu_gene, dtype=np.float64)

    # Clip for numerical stability
    eps = 1e-10
    mu_gene = np.maximum(mu_gene, eps)
    theta = np.maximum(theta, eps)

    # For NB: log P(x|mu,theta) =
    #   gammaln(x+theta) - gammaln(theta) - gammaln(x+1)
    #   + theta*log(theta/(theta+mu)) + x*log(mu/(theta+mu))

    # For x=0: log P(0|mu,theta) = theta*log(theta/(theta+mu))
    # This is the "base" contribution assuming all zeros

    # Precompute gene-level terms (don't depend on x)
    # log(theta/(theta+mu)) and log(mu/(theta+mu))

    nll_per_cell = np.zeros(n_cells, dtype=np.float64)

    # Process in batches to manage memory
    batch_size = 1000

    for start in range(0, n_cells, batch_size):
        end = min(start + batch_size, n_cells)
        batch_idx = slice(start, end)
        batch_size_actual = end - start

        # Get library scaling for this batch
        if lib_scale is not None:
            lib_batch = lib_scale[batch_idx, np.newaxis]  # (batch, 1)
            mu_batch = mu_gene[np.newaxis, :] * lib_batch  # (batch, n_genes)
            mu_batch = np.maximum(mu_batch, eps)
        else:
            mu_batch = None

        if not nonzero_only:
            # Base contribution (assuming x=0 everywhere)
            # log P(0|mu,theta) = theta * log(theta/(theta+mu))
            if mu_batch is not None:
                log_p0 = theta * np.log(theta / (theta + mu_batch))
                base_nll = -log_p0.sum(axis=1)  # (batch,)
            else:
                mu_use = np.maximum(mu_gene, eps)
                log_p0 = theta * np.log(theta / (theta + mu_use))
                base_nll_scalar = -log_p0.sum()
                base_nll = np.full(batch_size_actual, base_nll_scalar)
        else:
            base_nll = np.zeros(batch_size_actual)

        # Now handle non-zero entries
        X_batch = X_sparse[batch_idx]

        if sparse.issparse(X_batch):
            X_batch_csr = X_batch.tocsr()

            for i in range(batch_size_actual):
                row = X_batch_csr.getrow(i)
                if row.nnz == 0:
                    nll_per_cell[start + i] = base_nll[i]
                    continue

                # Get non-zero indices and values
                _, cols, x_vals = sparse.find(row)
                x_vals = x_vals.astype(np.float64)

                # Get corresponding mu and theta
                if mu_batch is not None:
                    mu_vals = mu_batch[i, cols]
                else:
                    mu_vals = np.maximum(mu_gene[cols], eps)
                theta_vals = theta[cols]

                if nonzero_only:
                    # Full log prob for non-zero entries only
                    log_prob = (
                        gammaln(x_vals + theta_vals)
                        - gammaln(theta_vals)
                        - gammaln(x_vals + 1)
                        + theta_vals * np.log(theta_vals / (theta_vals + mu_vals))
                        + x_vals * np.log(mu_vals / (theta_vals + mu_vals) + eps)
                    )
                    nll_per_cell[start + i] = -log_prob.sum()
                else:
                    # Correction: subtract log P(0) and add log P(x)
                    correction = (
                        gammaln(x_vals + theta_vals)
                        - gammaln(theta_vals)
                        - gammaln(x_vals + 1)
                        + x_vals * np.log(mu_vals / (theta_vals + mu_vals) + eps)
                    )
                    nll_per_cell[start + i] = base_nll[i] - correction.sum()
        else:
            # Dense fallback
            X_dense = np.asarray(X_batch)
            for i in range(batch_size_actual):
                x_row = X_dense[i]
                nonzero_mask = x_row > 0

                if not nonzero_mask.any():
                    nll_per_cell[start + i] = base_nll[i]
                    continue

                x_vals = x_row[nonzero_mask]
                if mu_batch is not None:
                    mu_vals = mu_batch[i, nonzero_mask]
                else:
                    mu_vals = np.maximum(mu_gene[nonzero_mask], eps)
                theta_vals = theta[nonzero_mask]

                if nonzero_only:
                    log_prob = (
                        gammaln(x_vals + theta_vals)
                        - gammaln(theta_vals)
                        - gammaln(x_vals + 1)
                        + theta_vals * np.log(theta_vals / (theta_vals + mu_vals))
                        + x_vals * np.log(mu_vals / (theta_vals + mu_vals) + eps)
                    )
                    nll_per_cell[start + i] = -log_prob.sum()
                else:
                    correction = (
                        gammaln(x_vals + theta_vals)
                        - gammaln(theta_vals)
                        - gammaln(x_vals + 1)
                        + x_vals * np.log(mu_vals / (theta_vals + mu_vals) + eps)
                    )
                    nll_per_cell[start + i] = base_nll[i] - correction.sum()

    if return_per_cell:
        return nll_per_cell
    return nll_per_cell.mean(), nll_per_cell.std()


def compute_n_nonzero_per_cell(X):
    """Compute number of non-zero genes per cell."""
    if sparse.issparse(X):
        return np.asarray((X > 0).sum(axis=1)).flatten()
    else:
        return (X > 0).sum(axis=1)


def compute_log2fc_metrics(X_sparse, mu_gene, lib_scale=None):
    """
    Compute log2 fold change metrics for baseline predictions.

    Parameters
    ----------
    X_sparse : scipy.sparse matrix or ndarray
        Count matrix (cells x genes)
    mu_gene : np.ndarray
        Predicted mean per gene, shape (n_genes,)
    lib_scale : np.ndarray, optional
        Library size scaling factor per cell, shape (n_cells,)
        If provided, mu = mu_gene * lib_scale

    Returns
    -------
    mean_abs_log2fc, mean_signed_log2fc : float
        Mean of per-cell mean |log2(μ/x)| and mean log2(μ/x)
    """
    n_cells, n_genes = X_sparse.shape
    eps = 1e-10

    mu_gene = np.asarray(mu_gene, dtype=np.float64)
    mu_gene = np.maximum(mu_gene, eps)

    abs_log2fc_per_cell = np.zeros(n_cells, dtype=np.float64)
    signed_log2fc_per_cell = np.zeros(n_cells, dtype=np.float64)

    batch_size = 1000

    for start in range(0, n_cells, batch_size):
        end = min(start + batch_size, n_cells)
        batch_idx = slice(start, end)
        batch_size_actual = end - start

        # Compute mu for this batch
        if lib_scale is not None:
            lib_batch = lib_scale[batch_idx, np.newaxis]
            mu_batch = mu_gene[np.newaxis, :] * lib_batch
        else:
            mu_batch = np.tile(mu_gene, (batch_size_actual, 1))

        mu_batch = np.maximum(mu_batch, eps)

        # Get batch data
        X_batch = X_sparse[batch_idx]
        if sparse.issparse(X_batch):
            X_batch_csr = X_batch.tocsr()

            for i in range(batch_size_actual):
                row = X_batch_csr.getrow(i)
                if row.nnz == 0:
                    continue

                _, cols, x_vals = sparse.find(row)
                x_vals = x_vals.astype(np.float64)
                mu_vals = mu_batch[i, cols]

                # log2(mu/x) = log2(mu) - log2(x)
                log2_fc = np.log2(mu_vals) - np.log2(x_vals)

                abs_log2fc_per_cell[start + i] = np.abs(log2_fc).mean()
                signed_log2fc_per_cell[start + i] = log2_fc.mean()
        else:
            X_dense = np.asarray(X_batch)
            for i in range(batch_size_actual):
                x_row = X_dense[i]
                nonzero_mask = x_row > 0

                if not nonzero_mask.any():
                    continue

                x_vals = x_row[nonzero_mask]
                mu_vals = mu_batch[i, nonzero_mask]

                log2_fc = np.log2(mu_vals) - np.log2(x_vals)

                abs_log2fc_per_cell[start + i] = np.abs(log2_fc).mean()
                signed_log2fc_per_cell[start + i] = log2_fc.mean()

    return abs_log2fc_per_cell.mean(), signed_log2fc_per_cell.mean()


def compute_zero_nll_per_cell(X_sparse, mu_gene, theta, lib_scale=None):
    """
    Compute NLL for observed zeros, per cell.

    Parameters
    ----------
    X_sparse : scipy.sparse matrix or ndarray
        Count matrix (cells x genes)
    mu_gene : np.ndarray
        Predicted mean per gene, shape (n_genes,)
    theta : np.ndarray or float
        Dispersion per gene, shape (n_genes,) or scalar
    lib_scale : np.ndarray, optional
        Library size scaling factor per cell, shape (n_cells,)
        If provided, mu = mu_gene * lib_scale

    Returns
    -------
    zero_nll_per_cell : np.ndarray
        Total NLL for zeros per cell, shape (n_cells,)
    n_zeros_per_cell : np.ndarray
        Number of zeros per cell, shape (n_cells,)
    """
    n_cells, n_genes = X_sparse.shape
    eps = 1e-10

    # Ensure theta is array
    theta = np.atleast_1d(theta).astype(np.float64)
    if len(theta) == 1:
        theta = np.full(n_genes, theta[0])

    mu_gene = np.asarray(mu_gene, dtype=np.float64)
    mu_gene = np.maximum(mu_gene, eps)
    theta = np.maximum(theta, eps)

    zero_nll_per_cell = np.zeros(n_cells, dtype=np.float64)
    n_zeros_per_cell = np.zeros(n_cells, dtype=np.float64)

    batch_size = 1000

    for start in range(0, n_cells, batch_size):
        end = min(start + batch_size, n_cells)
        batch_idx = slice(start, end)
        batch_size_actual = end - start

        # Compute mu for this batch
        if lib_scale is not None:
            lib_batch = lib_scale[batch_idx, np.newaxis]
            mu_batch = mu_gene[np.newaxis, :] * lib_batch
        else:
            mu_batch = np.tile(mu_gene, (batch_size_actual, 1))

        mu_batch = np.maximum(mu_batch, eps)

        # NLL for x=0: -log P(x=0|μ,θ) = -θ * log(θ/(θ+μ))
        nll_zero_all = -theta * np.log(theta / (theta + mu_batch))

        # Get batch data
        X_batch = X_sparse[batch_idx]
        if sparse.issparse(X_batch):
            X_batch_dense = X_batch.toarray()
        else:
            X_batch_dense = np.asarray(X_batch)

        # Mask for zeros
        zero_mask = X_batch_dense == 0

        for i in range(batch_size_actual):
            n_zeros = zero_mask[i].sum()
            n_zeros_per_cell[start + i] = n_zeros
            if n_zeros > 0:
                zero_nll_per_cell[start + i] = nll_zero_all[i, zero_mask[i]].sum()

    return zero_nll_per_cell, n_zeros_per_cell


def extract_dispersion_from_model(model_path: str) -> np.ndarray:
    """Extract learned per-gene dispersion from a trained scVI model."""
    import torch

    model_file = Path(model_path) / "model.pt"
    if not model_file.exists():
        raise FileNotFoundError(f"Model file not found: {model_file}")

    checkpoint = torch.load(model_file, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model_state_dict", {})

    # The dispersion is stored as log(theta) in px_r
    if "px_r" in state_dict:
        log_theta = state_dict["px_r"].numpy()
        theta = np.exp(log_theta)
        return theta
    else:
        raise KeyError("Could not find 'px_r' (dispersion) in model state dict")


def main():
    parser = argparse.ArgumentParser(description="Compute baseline reconstruction losses")
    parser.add_argument("h5ad_path", type=str, help="Path to h5ad file")
    parser.add_argument("--layer", type=str, default=None,
                        help="Layer to use for counts (default: use .X)")
    parser.add_argument("--dispersion", type=float, default=None,
                        help="Dispersion parameter for NB (default: 1.0)")
    parser.add_argument("--dispersion-file", type=str, default=None,
                        help="Path to .npy file with per-gene dispersion")
    parser.add_argument("--dispersion-from-model", type=str, default=None,
                        help="Path to trained scVI model to extract learned dispersion")
    args = parser.parse_args()

    # Load data
    print(f"Loading {args.h5ad_path}...")
    adata = ad.read_h5ad(args.h5ad_path)
    if args.layer:
        print(f"Using layer: {args.layer}")
        X = adata.layers[args.layer]
    else:
        X = adata.X

    n_cells, n_genes = X.shape
    print(f"Data shape: {n_cells:,} cells × {n_genes:,} genes")

    # Check sparsity
    if sparse.issparse(X):
        nnz = X.nnz
        sparsity = 1 - nnz / (n_cells * n_genes)
        print(f"Sparse matrix: {nnz:,} non-zeros ({sparsity*100:.1f}% sparse)")
    else:
        nnz = np.count_nonzero(X)
        sparsity = 1 - nnz / (n_cells * n_genes)
        print(f"Dense matrix: {nnz:,} non-zeros ({sparsity*100:.1f}% sparse)")

    # Compute library sizes
    if sparse.issparse(X):
        lib_sizes = np.asarray(X.sum(axis=1)).flatten()
    else:
        lib_sizes = X.sum(axis=1)

    mean_lib = lib_sizes.mean()
    lib_scale = lib_sizes / mean_lib

    print(f"Library sizes: {lib_sizes.min():.0f} - {lib_sizes.max():.0f} (mean: {mean_lib:.0f})")

    # Compute non-zero genes per cell
    n_nonzero = compute_n_nonzero_per_cell(X)
    mean_nonzero = n_nonzero.mean()
    print(f"Non-zero genes per cell: {mean_nonzero:.1f} ({100 * mean_nonzero / n_genes:.1f}%)")

    # Compute gene means
    if sparse.issparse(X):
        gene_means = np.asarray(X.mean(axis=0)).flatten()
    else:
        gene_means = X.mean(axis=0)

    # Dispersion
    if args.dispersion_from_model:
        theta = extract_dispersion_from_model(args.dispersion_from_model)
        print(f"Using dispersion from model (mean: {theta.mean():.2f}, median: {np.median(theta):.2f})")
    elif args.dispersion_file:
        theta = np.load(args.dispersion_file)
        print(f"Using dispersion from file (mean: {theta.mean():.2f}, median: {np.median(theta):.2f})")
    elif args.dispersion:
        theta = args.dispersion
        print(f"Using fixed dispersion: {theta}")
    else:
        theta = 1.0
        print(f"Using default dispersion: {theta}")

    print("\n" + "=" * 80)
    print("BASELINE RECONSTRUCTION RESULTS")
    print("=" * 80)

    # Compute all baselines
    print("\nComputing baselines...")

    # Compute n_zeros per cell (same for all baselines)
    n_zeros = n_genes - n_nonzero

    # 1. Predict ~0
    mu_tiny = np.full(n_genes, 1e-6)
    nll_tiny, std_tiny = nb_nll_sparse(X, mu_tiny, theta)
    nll_tiny_nz_per_cell = nb_nll_sparse(X, mu_tiny, theta, nonzero_only=True, return_per_cell=True)
    nll_tiny_zero_per_cell, _ = compute_zero_nll_per_cell(X, mu_tiny, theta)
    # Skip log2fc for tiny mu (would be extremely negative)

    # 2. Gene means
    nll_gene, std_gene = nb_nll_sparse(X, gene_means, theta)
    nll_gene_nz_per_cell = nb_nll_sparse(X, gene_means, theta, nonzero_only=True, return_per_cell=True)
    nll_gene_zero_per_cell, _ = compute_zero_nll_per_cell(X, gene_means, theta)
    abs_log2fc_gene, signed_log2fc_gene = compute_log2fc_metrics(X, gene_means)

    # 3. Library-scaled gene means
    nll_lib, std_lib = nb_nll_sparse(X, gene_means, theta, lib_scale=lib_scale)
    nll_lib_nz_per_cell = nb_nll_sparse(X, gene_means, theta, lib_scale=lib_scale, nonzero_only=True, return_per_cell=True)
    nll_lib_zero_per_cell, _ = compute_zero_nll_per_cell(X, gene_means, theta, lib_scale=lib_scale)
    abs_log2fc_lib, signed_log2fc_lib = compute_log2fc_metrics(X, gene_means, lib_scale=lib_scale)

    # Compute per-gene averages
    # NLL/gene (all): divide total NLL by n_genes, then average across cells
    nll_tiny_per_gene = nll_tiny / n_genes
    nll_gene_per_gene = nll_gene / n_genes
    nll_lib_per_gene = nll_lib / n_genes

    # NLL/gene (nz): divide each cell's NLL by its n_nonzero, then average across cells
    nll_tiny_nz_per_gene = (nll_tiny_nz_per_cell / n_nonzero).mean()
    nll_gene_nz_per_gene = (nll_gene_nz_per_cell / n_nonzero).mean()
    nll_lib_nz_per_gene = (nll_lib_nz_per_cell / n_nonzero).mean()

    # NLL/gene (zeros): divide each cell's zero NLL by its n_zeros, then average across cells
    nll_tiny_zero_per_gene = (nll_tiny_zero_per_cell / n_zeros).mean()
    nll_gene_zero_per_gene = (nll_gene_zero_per_cell / n_zeros).mean()
    nll_lib_zero_per_gene = (nll_lib_zero_per_cell / n_zeros).mean()

    # Print results table
    print("\n" + "-" * 110)
    print(f"{'Baseline':<26} {'|log2(μ/x)|':>12} {'log2(μ/x)':>12} {'NLL/gene(nz)':>14} {'NLL/gene(z)':>14} {'NLL/gene(all)':>14}")
    print("-" * 110)
    print(f"{'Predict ~0 (μ=1e-6)':<26} {'-':>12} {'-':>12} {nll_tiny_nz_per_gene:>14.4f} {nll_tiny_zero_per_gene:>14.4f} {nll_tiny_per_gene:>14.4f}")
    print(f"{'Gene means':<26} {abs_log2fc_gene:>12.3f} {signed_log2fc_gene:>+12.3f} {nll_gene_nz_per_gene:>14.4f} {nll_gene_zero_per_gene:>14.4f} {nll_gene_per_gene:>14.4f}")
    print(f"{'Library-scaled gene means':<26} {abs_log2fc_lib:>12.3f} {signed_log2fc_lib:>+12.3f} {nll_lib_nz_per_gene:>14.4f} {nll_lib_zero_per_gene:>14.4f} {nll_lib_per_gene:>14.4f}")
    print("-" * 110)

    print("\nInterpretation:")
    print("  |log2(μ/x)| = 1.0 means ~2-fold error on average")
    print("  |log2(μ/x)| = 2.0 means ~4-fold error on average")
    print("  log2(μ/x) < 0 means baseline under-predicts observed counts")
    print("  NLL/gene decomposition: NLL(zeros) + NLL(non-zeros) ≈ NLL(all) × n_genes")

    print("=" * 80)


if __name__ == "__main__":
    main()
