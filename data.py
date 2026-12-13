"""Dataset loading.

MVP uses synthetic single-cell-like data so the whole pipeline runs on a laptop.
Swap `load_synthetic` for a CELLxGENE Census loader for the real benchmark.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class SingleCellData:
    """A minimal single-cell dataset."""
    X: np.ndarray          # (n_cells, n_genes) expression matrix
    y: np.ndarray          # (n_cells,) integer cell-type labels
    cell_types: list       # label index -> name
    batch: np.ndarray      # (n_cells,) batch id, for integration tasks later


def load_synthetic(n_cells=3000, n_genes=500, n_types=6, n_batches=2, seed=0,
                   separation=2.0, noise=3.0, batch_strength=2.5):
    """Generate cells from `n_types` clusters with batch effects.

    Each cell type is a Gaussian blob in gene space; a per-batch shift simulates
    the batch effects that make real single-cell analysis hard. This is enough
    to show a model-vs-baseline comparison end to end.
    """
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, separation, size=(n_types, n_genes))
    y = rng.integers(0, n_types, size=n_cells)
    batch = rng.integers(0, n_batches, size=n_cells)
    batch_shift = rng.normal(0, batch_strength, size=(n_batches, n_genes))

    X = centers[y] + rng.normal(0, noise, size=(n_cells, n_genes)) + batch_shift[batch]
    X = np.maximum(X, 0.0)  # expression is non-negative
    cell_types = [f"celltype_{i}" for i in range(n_types)]
    return SingleCellData(X=X, y=y, cell_types=cell_types, batch=batch)


def load_cellxgene(*args, **kwargs):
    """TODO: real data.

    Use the CELLxGENE Census API (TileDB-SOMA) to pull a labeled subset, e.g.
    Homo sapiens, is_primary_data=True, a chosen tissue. Return a SingleCellData.
    Docs: https://registry.opendata.aws/czi-cellxgene-census
    """
    raise NotImplementedError("Plug in CELLxGENE Census here for the real benchmark.")
