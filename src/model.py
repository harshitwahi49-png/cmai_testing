"""3D Spatio-Temporal Backbone and Temporal-Attention MIL Anomaly Scorer."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models.video import R3D_18_Weights, r3d_18


class SpatioTemporalEncoder3D(nn.Module):
    """3D CNN encoding each (C, T=8, H=112, W=112) segment into a 512-D feature vector."""

    def __init__(
        self,
        in_channels: int = 5,
        feature_dim: int = 512,
        backbone: str = "lightweight_3d",
        pretrained: bool = False,
    ):
        super().__init__()
        self.backbone_type = backbone
        self.feature_dim = feature_dim

        if backbone == "r3d_18":
            weights = R3D_18_Weights.DEFAULT if pretrained else None
            net = r3d_18(weights=weights)
            old_conv = net.stem[0]
            new_conv = nn.Conv3d(
                in_channels,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=False,
            )
            if pretrained:
                with torch.no_grad():
                    new_conv.weight[:, :3] = old_conv.weight
                    if in_channels > 3:
                        mean_w = old_conv.weight.mean(dim=1, keepdim=True)
                        new_conv.weight[:, 3:] = mean_w.repeat(1, in_channels - 3, 1, 1, 1)
            net.stem[0] = new_conv
            net.fc = nn.Identity() if feature_dim == 512 else nn.Linear(512, feature_dim)
            self.encoder = net
        else:
            # Lightweight 3D CNN tailored for fast CPU/GPU training on (C, 8, 112, 112)
            self.encoder = nn.Sequential(
                nn.Conv3d(in_channels, 32, kernel_size=3, stride=(1, 2, 2), padding=1, bias=False),
                nn.BatchNorm3d(32),
                nn.ReLU(inplace=True),
                nn.Conv3d(32, 64, kernel_size=3, stride=(2, 2, 2), padding=1, bias=False),
                nn.BatchNorm3d(64),
                nn.ReLU(inplace=True),
                nn.Conv3d(64, 128, kernel_size=3, stride=(2, 2, 2), padding=1, bias=False),
                nn.BatchNorm3d(128),
                nn.ReLU(inplace=True),
                nn.Conv3d(128, 256, kernel_size=3, stride=(1, 2, 2), padding=1, bias=False),
                nn.BatchNorm3d(256),
                nn.ReLU(inplace=True),
                nn.Conv3d(256, feature_dim, kernel_size=3, stride=(1, 2, 2), padding=1, bias=False),
                nn.BatchNorm3d(feature_dim),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool3d((1, 1, 1)),
                nn.Flatten(start_dim=1),
            )

    def forward(self, bags: torch.Tensor) -> torch.Tensor:
        """Encode bag tensor (B, K, C, T, H, W) -> (B, K, 512)."""
        b, k, c, t, h, w = bags.shape
        x = bags.view(b * k, c, t, h, w)
        feats = self.encoder(x)
        return feats.view(b, k, self.feature_dim)


class MILAnomalyHead(nn.Module):
    """Temporal self-attention + 1D context + MLP scorer (512 -> 128 -> 32 -> 1)."""

    def __init__(self, feature_dim: int = 512, dropout: float = 0.6):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=4,
            dropout=0.1,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(feature_dim)
        self.temporal_conv = nn.Conv1d(feature_dim, feature_dim, kernel_size=3, padding=1)
        self.norm2 = nn.LayerNorm(feature_dim)

        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, bag_features: torch.Tensor) -> torch.Tensor:
        """Score (B, K, 512) -> segment anomaly probabilities (B, K) in [0, 1]."""
        attn_out, _ = self.attn(bag_features, bag_features, bag_features, need_weights=False)
        h = self.norm1(bag_features + attn_out)
        conv_out = self.temporal_conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.norm2(h + conv_out)
        scores = self.mlp(h).squeeze(-1)
        return scores


class ThreeDMILModel(nn.Module):
    """End-to-end 3D Spatio-Temporal Multiple Instance Learning network."""

    def __init__(
        self,
        in_channels: int = 5,
        feature_dim: int = 512,
        backbone: str = "lightweight_3d",
        pretrained: bool = False,
        dropout: float = 0.6,
    ):
        super().__init__()
        self.backbone = SpatioTemporalEncoder3D(
            in_channels=in_channels,
            feature_dim=feature_dim,
            backbone=backbone,
            pretrained=pretrained,
        )
        self.head = MILAnomalyHead(feature_dim=feature_dim, dropout=dropout)

    def forward(self, bags: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (segment_scores [B, K], segment_features [B, K, 512])."""
        feats = self.backbone(bags)
        scores = self.head(feats)
        return scores, feats
