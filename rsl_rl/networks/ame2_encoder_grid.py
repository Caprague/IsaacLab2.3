# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""AME-2 style attention encoder over a dense elevation grid.

Encodes the cropped 17x11 robot-centric elevation grid (channels: elevation,
uncertainty, age) into a compact map embedding conditioned on a proprioception
embedding. A stride-1 CNN preserves the 187 spatial cells, a pooled global
branch supplies long-range context, and a single state-conditioned query attends
over all cells.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.networks.mlp import MLP
from rsl_rl.utils import resolve_nn_activation


class AME2EncoderGrid(nn.Module):
    """CNN-on-grid AME-2 map encoder."""

    def __init__(
        self,
        grid_channels: int = 3,
        grid_h: int = 11,
        grid_w: int = 17,
        token_dim: int = 64,
        state_dim: int = 64,
        map_dim: int = 64,
        num_heads: int = 8,
        dropout: float = 0.05,
        activation: str = "elu",
    ) -> None:
        super().__init__()
        if token_dim % num_heads != 0:
            raise ValueError("token_dim must be divisible by num_heads")

        act = resolve_nn_activation(activation)
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.num_cells = grid_h * grid_w

        self.cnn = nn.Sequential(
            nn.Conv2d(grid_channels, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), act,
            nn.Conv2d(32, token_dim, kernel_size=3, padding=1), nn.BatchNorm2d(token_dim), act,
        )

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_mlp = MLP(input_dim=token_dim, output_dim=64, hidden_dims=(128,), activation=activation)

        self.query_fn = MLP(
            input_dim=64 + state_dim, output_dim=token_dim, hidden_dims=(128,), activation=activation
        )
        self.mha = nn.MultiheadAttention(
            embed_dim=token_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.fuse = MLP(
            input_dim=token_dim + 64, output_dim=map_dim, hidden_dims=(token_dim,), activation=activation
        )

    def forward(
        self, grid: torch.Tensor, state_embedding: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a cropped elevation grid.

        Args:
            grid: ``[B, grid_channels, grid_h, grid_w]``.
            state_embedding: ``[B, state_dim]`` proprioception embedding.

        Returns:
            ``(map_embedding [B, map_dim], attention_weights [B, num_heads, 1, num_cells])``.
        """
        features = self.cnn(grid)  # [B, token_dim, H, W]
        tokens = features.flatten(2).transpose(1, 2)  # [B, num_cells, token_dim]

        pooled = self.global_pool(features).flatten(1)
        global_feat = self.global_mlp(pooled)  # [B, 64]

        query = self.query_fn(torch.cat([global_feat, state_embedding], dim=-1)).unsqueeze(1)
        attended, weights = self.mha(query, tokens, tokens, need_weights=True)
        map_embedding = self.fuse(torch.cat([global_feat, attended.squeeze(1)], dim=-1))
        return map_embedding, weights.detach()
