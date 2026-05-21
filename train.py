"""
Training loop for MutationAutoencoder.

Loss: FocalLoss(recon_logits, x_target)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from torch import Tensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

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
    """

    def __init__(
        self,
        model: MutationAutoencoder,
        edge_index: Tensor,
        optimizer: Optimizer,
        config: TrainConfig,
        scheduler: Optional[LRScheduler] = None,
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = model.to(self.device)
        self.edge_index = edge_index.to(self.device)
        self.optimizer = optimizer
        self.config = config
        self.scheduler = scheduler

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

        print(f"\nBest val loss {best_val:.4f} at epoch {best_epoch}.")

    def load_best(self) -> None:
        ckpt = torch.load(
            self.config.ckpt_dir / "best.pt", map_location=self.device
        )
        self.model.load_state_dict(ckpt["model"])
        print(f"Loaded best checkpoint (epoch {ckpt['epoch']}).")
