"""
Entry point: train MutationAutoencoder (DGMS) on TCGA somatic mutation data
and export mean-pooled patient embeddings for the survival downstream task.

Usage:
    python main.py                                   # train 50 epochs, export data/dgms_embeddings.parquet
    python main.py --epochs 100 --batch 16 --lr 5e-4 --hidden 256 --emb 128
    python main.py --no-train                        # load checkpoints/best.pt and only export embeddings
    python main.py --wandb --wandb-project dgms      # log losses / lr / test loss / embeddings to Weights & Biases
                                                     # (needs `wandb login`; --wandb-mode offline works without it)
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset import DATA_DIR, PatientMutationDataset, build_edge_index, build_gene_index, make_loaders
from model import MutationAutoencoder
from train import TrainConfig, Trainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()  # paper defaults: hidden=10, emb=10
    p.add_argument("--epochs",  type=int,   default=50)
    p.add_argument("--batch",   type=int,   default=32)
    p.add_argument("--lr",      type=float, default=1e-3)
    p.add_argument("--hidden",  type=int,   default=10,  help="GNN hidden channels")
    p.add_argument("--emb",     type=int,   default=10,  help="node embedding dim")
    p.add_argument("--dec",     type=int,   default=10,  help="decoder hidden channels")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--seed",    type=int,   default=42)
    p.add_argument("--ckpt",    type=str,   default="checkpoints")
    p.add_argument("--device",  type=str,   default=None,
                   help="cuda | mps | cpu (default: best available)")
    p.add_argument("--no-train", action="store_true",
                   help="skip training, load <ckpt>/best.pt and export embeddings")
    p.add_argument("--emb-out", type=str, default=str(DATA_DIR / "dgms_embeddings.parquet"),
                   help="where to write patient embeddings (index=case_barcode); '' disables export")
    # Weights & Biases (optional; `pip install wandb`)
    p.add_argument("--wandb", action="store_true", help="log the run to Weights & Biases")
    p.add_argument("--wandb-project", type=str, default="mono_drug_deep")
    p.add_argument("--wandb-entity",  type=str, default=None, help="W&B team/user (default: your account)")
    p.add_argument("--wandb-name",    type=str, default=None, help="run name (default: auto)")
    p.add_argument("--wandb-group",   type=str, default="DGMS")
    p.add_argument("--wandb-mode",    type=str, default=None, choices=[None, "online", "offline", "disabled"],
                   help="online (default) | offline (sync later with `wandb sync`) | disabled")
    p.add_argument("--wandb-tags",    type=str, nargs="*", default=None)
    return p.parse_args()


def pick_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def init_wandb(args: argparse.Namespace, extra_config: dict):
    """Start a W&B run (or return None when --wandb is not set)."""
    if not args.wandb:
        return None
    try:
        import wandb
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("--wandb requires the wandb package: pip install wandb") from exc
    config = {k: v for k, v in vars(args).items() if not k.startswith("wandb")}
    config.update(extra_config)
    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_name,
        group=args.wandb_group,
        tags=args.wandb_tags,
        mode=args.wandb_mode,
        config=config,
        job_type="train" if not args.no_train else "embed",
    )
    run.define_metric("epoch")
    run.define_metric("train/*", step_metric="epoch")
    run.define_metric("val/*", step_metric="epoch")
    run.define_metric("lr", step_metric="epoch")
    run.define_metric("epoch_time_s", step_metric="epoch")
    run.define_metric("val/loss", summary="min")
    print(f"W&B run: {run.name}  ({run.url if run.url else 'offline'})")
    return run


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = pick_device(args.device)
    print(f"Device: {device}   seed: {args.seed}")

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
    print(f"  {len(dataset)} patients   mutation rate {dataset.mutation_rate:.2%}"
          f"   panel genes outside network: {dataset.n_panel_genes_missing}")

    train_loader, val_loader, test_loader = make_loaders(
        dataset, batch_size=args.batch, seed=args.seed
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

    run = init_wandb(args, {
        "device": str(device),
        "n_params": n_params,
        "n_genes": len(gene_index),
        "n_directed_edges": int(edge_index.size(1)),
        "n_patients": len(dataset),
        "mutation_rate": dataset.mutation_rate,
        "n_train": len(train_loader.dataset),
        "n_val": len(val_loader.dataset),
        "n_test": len(test_loader.dataset),
        "weight_decay": 1e-4,
        "scheduler": "CosineAnnealingLR(eta_min=1e-5)",
        "grad_clip": 1.0,
        "focal_alpha": 0.25,
        "focal_gamma": 2.0,
        "model": "DGMS / MutationAutoencoder (SAGE mean aggregation, GraphNorm, gated node decoder)",
    })
    if run is not None:
        run.watch(model, log="gradients", log_freq=50)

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
        log_fn=(lambda metrics, step: run.log(metrics)) if run is not None else None,
    )

    # -------------------------------------------------------------------- fit
    if args.no_train:
        print("Skipping training (--no-train).")
    else:
        trainer.fit(train_loader, val_loader)

    # --------------------------------------------------------- test evaluation
    trainer.load_best()
    test_loss = trainer.eval_epoch(test_loader)
    print(f"\nTest recon loss={test_loss:.4f}")
    if run is not None:
        run.summary["test/loss"] = test_loss
        run.summary["val/best_loss"] = trainer.best_val
        run.summary["val/best_epoch"] = trainer.best_epoch

    # ------------------------------------------------------- embedding export
    if args.emb_out:
        print("Extracting patient embeddings (mean-pooled node embeddings)…")
        emb = trainer.extract_embeddings(dataset, batch_size=max(args.batch, 64))
        df = pd.DataFrame(
            emb,
            index=pd.Index(dataset.barcodes, name="case_barcode"),
            columns=[f"dgms_{i}" for i in range(emb.shape[1])],
        )
        out = Path(args.emb_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out)
        print(f"Saved embeddings {df.shape} -> {out}")
        if run is not None:
            import wandb
            run.summary["embedding/n_patients"] = df.shape[0]
            run.summary["embedding/dim"] = df.shape[1]
            run.log({"embedding/std_per_dim": wandb.Histogram(df.std(axis=0).values)})
            art = wandb.Artifact("dgms_embeddings", type="embeddings",
                                 description="mean-pooled DGMS patient embeddings, index=case_barcode")
            art.add_file(str(out))
            best_ckpt = Path(args.ckpt) / "best.pt"
            if best_ckpt.exists():
                art.add_file(str(best_ckpt))
            run.log_artifact(art)

    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
