"""
MutationAutoencoder – GNN encoder/decoder for somatic mutations on a shared PPI graph.
Pure PyTorch, no torch_geometric dependency.

Per-patient loop: each patient graph is processed individually through
the GNN; resulting node embeddings and reconstruction logits are stacked.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class GraphNorm(nn.Module):
    """
    Per-graph normalization: mean and std computed over all nodes,
    followed by learnable affine transform.
    Designed for single-graph forward (no batch tensor needed).
    """

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        # x: [num_nodes, channels]
        mu = x.mean(dim=0, keepdim=True)
        sigma = x.std(dim=0, keepdim=True)
        return self.gamma * (x - mu) / (sigma + self.eps) + self.beta


class GNNLayer(nn.Module):
    """
    One message-passing step (GraphSAGE mean aggregation).

        h_neigh_i = mean { x_j : (j→i) ∈ edge_index }
        out_i     = W_self · x_i + W_neigh · h_neigh_i

    Nodes with no in-edges get h_neigh = 0 (isolated nodes keep
    their self-projection only).
    """

    def __init__(self, in_channels: int, out_channels: int, bias: bool = True):
        super().__init__()
        self.W_self  = nn.Linear(in_channels, out_channels, bias=False)
        self.W_neigh = nn.Linear(in_channels, out_channels, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        nn.init.xavier_uniform_(self.W_self.weight)
        nn.init.xavier_uniform_(self.W_neigh.weight)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """
        x          : [N, in_channels]
        edge_index : [2, E]  — row 0 = source, row 1 = destination
        returns    : [N, out_channels]
        """
        N = x.size(0)
        src, dst = edge_index[0], edge_index[1]

        # Sum neighbor features at each destination node
        neigh_sum = x.new_zeros(N, x.size(1))
        neigh_sum.scatter_add_(
            0,
            dst.unsqueeze(1).expand(-1, x.size(1)),
            x[src],
        )

        # Count in-degree per node; clamp to avoid div-by-zero for isolates
        deg = x.new_zeros(N)
        deg.scatter_add_(0, dst, torch.ones(src.size(0), device=x.device))
        deg = deg.clamp(min=1)

        neigh_mean = neigh_sum / deg.unsqueeze(1)

        out = self.W_self(x) + self.W_neigh(neigh_mean)
        if self.bias is not None:
            out = out + self.bias
        return out


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

class GNNEncoder(nn.Module):
    """
    Two-layer GNN encoder.

    Layer 1: GNNLayer → GraphNorm → ELU → Dropout
    Layer 2: GNNLayer → GraphNorm → ELU
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.conv1 = GNNLayer(in_channels, hidden_channels)
        self.norm1 = GraphNorm(hidden_channels)
        self.conv2 = GNNLayer(hidden_channels, out_channels)
        self.norm2 = GraphNorm(out_channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """
        x          : [N, in_channels]
        edge_index : [2, E]
        returns    : [N, out_channels]
        """
        x = F.elu(self.norm1(self.conv1(x, edge_index)))
        x = self.drop(x)
        x = F.elu(self.norm2(self.conv2(x, edge_index)))
        return x


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------

class NodeDecoder(nn.Module):
    """
    Per-node decoder: attention gate → Linear → BatchNorm1d → ELU → Linear.
    Returns raw logits for binary mutation reconstruction.
    """

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
        super().__init__()
        self.attn_gate = nn.Linear(in_channels, in_channels)
        self.fc1 = nn.Linear(in_channels, hidden_channels)
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.fc2 = nn.Linear(hidden_channels, out_channels)

    def forward(self, z: Tensor) -> Tensor:
        """
        z       : [N, in_channels]
        returns : [N, out_channels]  — raw logits, no sigmoid
        """
        gate = torch.sigmoid(self.attn_gate(z))
        h = F.elu(self.bn1(self.fc1(gate * z)))
        return self.fc2(h)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class MutationAutoencoder(nn.Module):
    """
    GNN autoencoder for somatic mutations on a shared PPI graph.

    Per-patient forward:
        for i in batch:
            node_emb_i   = GNNEncoder(x_i, edge_index)   [N, emb_dim]
            recon_logits_i = NodeDecoder(node_emb_i)      [N, in_channels]
        node_embs    = stack(node_emb_i)                  [B, N, emb_dim]
        recon_logits = stack(recon_logits_i)              [B, N, in_channels]

    Args:
        in_channels     : node feature dim (1 for binary mutation indicator)
        hidden_channels : GNN hidden width
        embedding_dim   : GNN output / node embedding dim
        decoder_hidden  : NodeDecoder hidden width
        dropout         : dropout rate in encoder
    """

    def __init__(
        self,
        in_channels: int = 1,
        hidden_channels: int = 128,
        embedding_dim: int = 64,
        decoder_hidden: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.encoder = GNNEncoder(
            in_channels, hidden_channels, embedding_dim, dropout=dropout
        )
        self.decoder = NodeDecoder(embedding_dim, decoder_hidden, in_channels)

    def encode(self, x_i: Tensor, edge_index: Tensor) -> Tensor:
        """
        x_i        : [N, in_channels]
        edge_index : [2, E]
        Returns node_emb [N, emb_dim].
        """
        return self.encoder(x_i, edge_index)

    def forward(
        self,
        batch_x: Tensor,
        edge_index: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """
        batch_x    : [B, N, in_channels]
        edge_index : [2, E]  — shared topology for all patients

        Returns
        -------
        node_embs    : [B, N, embedding_dim]   node-level representations
        recon_logits : [B, N, in_channels]     pre-sigmoid reconstruction logits
        """
        emb_list: list[Tensor] = []
        recon_list: list[Tensor] = []

        for i in range(batch_x.size(0)):
            node_emb = self.encode(batch_x[i], edge_index)
            emb_list.append(node_emb)
            recon_list.append(self.decoder(node_emb))

        return torch.stack(emb_list), torch.stack(recon_list)
