"""
Dataset and DataLoader utilities for patient mutation graph data.

Graph topology (NCG_network.txt) is shared across all patients.
Node features = binary mutation presence per gene.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset, DataLoader, random_split


DATA_DIR = Path(__file__).parent / "data"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_gene_index(edge_path: Path) -> dict[str, int]:
    """Assign a stable integer index to every gene in the network file."""
    genes: set[str] = set()
    with open(edge_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                genes.update(parts[:2])
    return {g: i for i, g in enumerate(sorted(genes))}


def build_edge_index(edge_path: Path, gene_index: dict[str, int]) -> Tensor:
    """
    Build a symmetric COO edge_index tensor from a weighted edge list.
    Edges where either gene is absent from gene_index are silently dropped.

    Returns edge_index of shape [2, num_edges * 2] (both directions included).
    """
    src, dst = [], []
    with open(edge_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            a, b = parts[0], parts[1]
            if a in gene_index and b in gene_index:
                i, j = gene_index[a], gene_index[b]
                src.extend([i, j])
                dst.extend([j, i])
    return torch.tensor([src, dst], dtype=torch.long)


def build_adj(edge_path: Path, gene_index: dict[str, int]) -> Tensor:
    """
    Build a symmetric float32 adjacency tensor from a weighted edge list.
    Edges where either gene is not in gene_index are silently dropped.
    Returns raw (unnormalized) adjacency of shape (N, N).
    """
    n = len(gene_index)
    adj = torch.zeros(n, n, dtype=torch.float32)
    with open(edge_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            a, b = parts[0], parts[1]
            w = float(parts[2]) if len(parts) >= 3 else 1.0
            if a in gene_index and b in gene_index:
                i, j = gene_index[a], gene_index[b]
                adj[i, j] = w
                adj[j, i] = w
    return adj


def normalize_adj(adj: Tensor, add_self_loops: bool = True) -> Tensor:
    """Symmetric normalization: D^{-1/2} (A + I) D^{-1/2}."""
    if add_self_loops:
        adj = adj + torch.eye(adj.size(0), device=adj.device)
    deg = adj.sum(dim=1)
    d_inv_sqrt = deg.pow(-0.5)
    d_inv_sqrt[d_inv_sqrt.isinf()] = 0.0
    return d_inv_sqrt.unsqueeze(1) * adj * d_inv_sqrt.unsqueeze(0)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class PatientMutationDataset(Dataset):
    """
    Each item: x – float32 binary mutation vector, shape (N, 1).

    The dataset also stores `edge_index` [2, E] and `num_nodes` N so that
    callers don't need to reconstruct the graph topology separately.

    Usage with MutationAutoencoder:
        x = batch               # [B, N, 1]
        node_embs, recon = model(x, dataset.edge_index.to(device))
    """

    def __init__(
        self,
        gene_index: dict[str, int],
        edge_index: Tensor,
        joined_path: Path = DATA_DIR / "joined.parquet",
    ):
        self.edge_index = edge_index    # [2, E] – shared graph topology
        self.num_nodes = len(gene_index)

        joined = pd.read_parquet(joined_path)
        n = self.num_nodes
        xs = []
        for _, row in joined.iterrows():
            x = torch.zeros(n, 1, dtype=torch.float32)  # [N, 1]
            genes = row["Hugo_Symbol_mutation"]
            if isinstance(genes, (list, np.ndarray)):
                for g in genes:
                    if g in gene_index:
                        x[gene_index[g], 0] = 1.0
            xs.append(x)

        # Stack upfront: (P, N, 1) — DataLoader will produce (B, N, 1) batches.
        self.x = torch.stack(xs)  # (P, N, 1)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> Tensor:
        return self.x[idx]  # [N, 1]


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def make_loaders(
    dataset: PatientMutationDataset,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Deterministic train / val / test split.
    Returns (train_loader, val_loader, test_loader).
    """
    total = len(dataset)
    n_train = int(total * train_frac)
    n_val = int(total * val_frac)
    n_test = total - n_train - n_val

    train_ds, val_ds, test_ds = random_split(
        dataset,
        [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(seed),
    )

    kwargs = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    return (
        DataLoader(train_ds, shuffle=True, **kwargs),
        DataLoader(val_ds, shuffle=False, **kwargs),
        DataLoader(test_ds, shuffle=False, **kwargs),
    )
