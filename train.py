"""
Training loop for MutationAutoencoder.

Loss: FocalLoss(recon_logits, x_target)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

import torch
from torch import Tensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader, Dataset

from losses import FocalLoss
from model import MutationAutoencoder


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    epochs: int = 50
    lr: float = 1e-3
    weight_decay: float = 1e-4
    focal_gamma: float = 2.0
    focal_alpha: float = 0.25
    ckpt_dir: Path = Path("checkpoints")
    save_every: int = 10


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """
    Encapsulates one train/eval cycle for MutationAutoencoder.

    Parameters
    ----------
    model      : MutationAutoencoder instance
    edge_index : [2, E] shared graph topology; moved to device internally
    optimizer  : any torch.optim.Optimizer
    config     : TrainConfig
    scheduler  : optional LR scheduler (called once per epoch)
    device     : target device; defaults to CUDA if available
    log_fn     : optional callback(metrics: dict, step: int) called after every
                 epoch with train/val loss, lr, epoch time and best-so-far
                 (used for Weights & Biases logging in main.py)
    """

    def __init__(
        self,
        model: MutationAutoencoder,
        edge_index: Tensor,
        optimizer: Optimizer,
        config: TrainConfig,
        scheduler: Optional[LRScheduler] = None,
        device: Optional[torch.device] = None,
        log_fn: Optional[Callable[[dict, int], None]] = None,
    ):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = model.to(self.device)
        self.edge_index = edge_index.to(self.device)
        self.optimizer = optimizer
        self.config = config
        self.scheduler = scheduler
        self.log_fn = log_fn
        self.best_val = float("inf")
        self.best_epoch = 0

        self.recon_loss_fn = FocalLoss(
            gamma=config.focal_gamma,
            alpha=config.focal_alpha,
            reduction="mean",
        )

        self.history: dict[str, list[float]] = {
            "train_loss": [], "val_loss": [],
        }

    # ------------------------------------------------------------------

    def _forward_loss(self, x: Tensor) -> Tensor:
        """
        x : [B, N, 1]  — patient mutation features (target = input)
        Returns reconstruction loss.
        """
        _, recon_logits = self.model(x, self.edge_index)
        return self.recon_loss_fn(recon_logits, x)

    # ------------------------------------------------------------------

    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = len(loader)

        for x in loader:
            x = x.to(self.device)   # [B, N, 1]

            self.optimizer.zero_grad(set_to_none=True)
            loss = self._forward_loss(x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / n_batches

    @torch.no_grad()
    def eval_epoch(self, loader: DataLoader) -> float:
        self.model.eval()
        total_loss = 0.0
        n_batches = len(loader)

        for x in loader:
            x = x.to(self.device)
            total_loss += self._forward_loss(x).item()

        return total_loss / n_batches

    # ------------------------------------------------------------------

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> None:
        cfg = self.config
        cfg.ckpt_dir.mkdir(parents=True, exist_ok=True)

        best_val = float("inf")
        best_epoch = 0

        for epoch in range(1, cfg.epochs + 1):
            t0 = time.time()
            lr = self.optimizer.param_groups[0]["lr"]
            tr_loss = self.train_epoch(train_loader)
            va_loss = self.eval_epoch(val_loader)

            if self.scheduler is not None:
                self.scheduler.step()

            self.history["train_loss"].append(tr_loss)
            self.history["val_loss"].append(va_loss)

            elapsed = time.time() - t0
            print(
                f"Epoch {epoch:3d}/{cfg.epochs}  "
                f"train={tr_loss:.4f}  val={va_loss:.4f}  "
                f"{elapsed:.1f}s"
            )

            if va_loss < best_val:
                best_val = va_loss
                best_epoch = epoch
                torch.save(
                    {"epoch": epoch, "model": self.model.state_dict(),
                     "optimizer": self.optimizer.state_dict()},
                    cfg.ckpt_dir / "best.pt",
                )

            if epoch % cfg.save_every == 0:
                torch.save(
                    {"epoch": epoch, "model": self.model.state_dict()},
                    cfg.ckpt_dir / f"epoch_{epoch:04d}.pt",
                )

            if self.log_fn is not None:
                self.log_fn(
                    {
                        "epoch": epoch,
                        "train/loss": tr_loss,
                        "val/loss": va_loss,
                        "val/best_loss": best_val,
                        "val/best_epoch": best_epoch,
                        "lr": lr,
                        "epoch_time_s": elapsed,
                    },
                    epoch,
                )

        self.best_val, self.best_epoch = best_val, best_epoch
        print(f"\nBest val loss {best_val:.4f} at epoch {best_epoch}.")

    def load_best(self) -> None:
        ckpt = torch.load(
            self.config.ckpt_dir / "best.pt", map_location=self.device
        )
        self.model.load_state_dict(ckpt["model"])
        print(f"Loaded best checkpoint (epoch {ckpt['epoch']}).")

    # ------------------------------------------------------------------

    @torch.no_grad()
    def extract_embeddings(self, dataset: Dataset, batch_size: int = 64) -> np.ndarray:
        """
        Run every patient through the encoder (eval mode, no dropout) and
        mean-pool the node embeddings into one vector per patient — the same
        read-out as DeepGraphMut's `global_mean_pool`.

        Returns float32 array of shape (P, embedding_dim) in dataset order.
        """
        self.model.eval()
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        parts: list[Tensor] = []
        for x in loader:
            x = x.to(self.device)                       # [B, N, 1]
            node_embs, _ = self.model(x, self.edge_index)   # [B, N, d]
            parts.append(node_embs.mean(dim=1).cpu())   # [B, d]
        return torch.cat(parts, dim=0).numpy().astype(np.float32)
