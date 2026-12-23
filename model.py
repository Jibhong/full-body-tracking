from __future__ import annotations

import torch
from torch import nn


class MultiViewPoseNet(nn.Module):
    """Geometry-aware 3-view 2D-to-3D pose network.

    Input:  (B, V, J, 7) = camera origin xyz, world ray xyz, confidence
    Output: (B, J, 3) pelvis-centred XYZ in metres, world-axis aligned
    """
    def __init__(self, num_joints: int = 23, num_views: int = 3,
                 dim: int = 128, heads: int = 4, layers: int = 3):
        super().__init__()
        self.num_joints = num_joints
        self.num_views = num_views

        self.input = nn.Sequential(
            nn.Linear(7, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.joint_embedding = nn.Parameter(torch.randn(1, 1, num_joints, dim) * 0.02)
        self.view_embedding = nn.Parameter(torch.randn(1, num_views, 1, dim) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 4,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion = nn.TransformerEncoder(layer, num_layers=layers)
        self.joint_fusion = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=dim, nhead=heads, dim_feedforward=dim * 4,
                dropout=0.05, activation="gelu", batch_first=True,
                norm_first=True,
            ),
            num_layers=2,
        )
        self.output = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: B,V,J,7
        b, v, j, _ = x.shape
        h = self.input(x)
        h = h + self.joint_embedding[:, :, :j] + self.view_embedding[:, :v]
        h = self.fusion(h.reshape(b, v * j, -1))
        h = h.reshape(b, v, j, -1).mean(dim=1)
        h = self.joint_fusion(h)
        return self.output(h)
