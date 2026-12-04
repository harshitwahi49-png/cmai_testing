"""Sultani et al. Deep MIL Ranking Loss with temporal smoothness and sparsity constraints."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MILRankingLoss(nn.Module):
    """Deep Multiple Instance Learning Ranking Loss for weakly supervised video anomaly detection."""

    def __init__(
        self,
        margin: float = 1.0,
        sparsity_weight: float = 8e-5,
        smoothness_weight: float = 8e-5,
    ):
        super().__init__()
        self.margin = float(margin)
        self.sparsity_weight = float(sparsity_weight)
        self.smoothness_weight = float(smoothness_weight)

    def forward(
        self,
        abnormal_scores: torch.Tensor,
        normal_scores: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute ranking, temporal smoothness, and sparsity loss over paired bags.

        Args:
            abnormal_scores: Tensor of shape (B, K) with segment scores in [0, 1].
            normal_scores: Tensor of shape (B, K) with segment scores in [0, 1].
        """
        max_abnormal, _ = torch.max(abnormal_scores, dim=1)
        max_normal, _ = torch.max(normal_scores, dim=1)

        # Hinge ranking loss: encourage max(abnormal) >= max(normal) + margin
        ranking_loss = F.relu(self.margin - (max_abnormal - max_normal)).mean()

        # Temporal smoothness on abnormal bags: sum((s_i - s_{i+1})^2)
        temporal_diff = abnormal_scores[:, :-1] - abnormal_scores[:, 1:]
        smoothness_loss = torch.sum(temporal_diff ** 2, dim=1).mean()

        # Sparsity on abnormal bags: sum(s_i)
        sparsity_loss = torch.sum(abnormal_scores, dim=1).mean()

        total = (
            ranking_loss
            + self.smoothness_weight * smoothness_loss
            + self.sparsity_weight * sparsity_loss
        )
        metrics = {
            "total": float(total.item()),
            "ranking": float(ranking_loss.item()),
            "smoothness": float(smoothness_loss.item()),
            "sparsity": float(sparsity_loss.item()),
            "max_abn": float(max_abnormal.mean().item()),
            "max_norm": float(max_normal.mean().item()),
        }
        return total, metrics
