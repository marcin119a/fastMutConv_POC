"""
Entry point: train MutationAutoencoder on TCGA somatic mutation data.

Usage:
    python main.py
    python main.py --epochs 100 --batch 16 --lr 5e-4 --hidden 256 --emb 128
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset import DATA_DIR, PatientMutationDataset, build_edge_index, build_gene_index, make_loaders
from model import MutationAutoencoder
from train import TrainConfig, Trainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()#hidden=10, emb=10
    p.add_argument("--epochs",  type=int,   default=50)
    p.add_argument("--batch",   type=int,   default=32)
    p.add_argument("--lr",      type=float, default=1e-3)
    p.add_argument("--hidden",  type=int,   default=10,  help="GNN hidden channels")
    p.add_argument("--emb",     type=int,   default=10,   help="node embedding dim")
    p.add_argument("--dec",     type=int,   default=10,  help="decoder hidden channels")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--ckpt",    type=str,   default="checkpoints")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ------------------------------------------------------------------ graph
    edge_path = DATA_DIR / "NCG_network.txt"
    print("Building gene index…")
    gene_index = build_gene_index(edge_path)
    print(f"  {len(gene_index)} genes")

    print("Building edge_index…")
    edge_index = build_edge_index(edge_path, gene_index)
    print(f"  {edge_index.size(1)} directed edges")

    # ----------------------------------------------------------------- dataset
    print("Loading dataset…")
    dataset = PatientMutationDataset(gene_index, edge_index)
    print(f"  {len(dataset)} patients")

    train_loader, val_loader, test_loader = make_loaders(
        dataset, batch_size=args.batch
    )
    print(
        f"  train={len(train_loader.dataset)}  "
        f"val={len(val_loader.dataset)}  "
        f"test={len(test_loader.dataset)}"
    )

    # ------------------------------------------------------------------ model
    model = MutationAutoencoder(
        in_channels=1,
        hidden_channels=args.hidden,
        embedding_dim=args.emb,
        decoder_hidden=args.dec,
        dropout=args.dropout,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    # --------------------------------------------------------------- optimizer
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    # ----------------------------------------------------------------- trainer
    config = TrainConfig(
        epochs=args.epochs,
        lr=args.lr,
        ckpt_dir=Path(args.ckpt),
    )
    trainer = Trainer(
        model=model,
        edge_index=edge_index,
        optimizer=optimizer,
        config=config,
        scheduler=scheduler,
        device=device,
    )

    # -------------------------------------------------------------------- fit
    trainer.fit(train_loader, val_loader)

    # --------------------------------------------------------- test evaluation
    trainer.load_best()
    test_loss = trainer.eval_epoch(test_loader)
    print(f"\nTest recon loss={test_loss:.4f}")


if __name__ == "__main__":
    main()
