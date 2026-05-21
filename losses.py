"""
Focal Loss for binary classification.

Addresses class imbalance by down-weighting easy examples.
Reference: Lin et al., "Focal Loss for Dense Object Detection" (2017).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class FocalLoss(nn.Module):
    """
    Sigmoid focal loss for binary targets.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma: focusing parameter — higher = more focus on hard examples (default 2.0)
        alpha: positive-class weight in [0, 1] (default 0.25).
               Set to None to disable per-class weighting.
        reduction: 'mean' | 'sum' | 'none'
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float | None = 0.25,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """
        logits:  (B,) raw (pre-sigmoid) scores
        targets: (B,) binary float labels {0.0, 1.0}
        """
        # numerically stable cross-entropy per sample
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )

        # p_t: probability of the true class
        p = torch.sigmoid(logits)
        p_t = targets * p + (1.0 - targets) * (1.0 - p)

        # focal modulating factor
        focal_weight = (1.0 - p_t) ** self.gamma

        loss = focal_weight * bce

        if self.alpha is not None:
            alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss  # 'none'
