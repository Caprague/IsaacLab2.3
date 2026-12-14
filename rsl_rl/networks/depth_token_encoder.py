# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Geometry-aware depth image encoder that preserves spatial terrain tokens."""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.utils import resolve_nn_activation


class DepthTokenEncoder(nn.Module):
    """Encode a 360-degree range image into a fixed grid of terrain tokens.

    The convolutional backbone intentionally follows :class:`StudentDepthCNN`
    from the validated GRU pipeline. It retains the feature map instead of
    globally pooling it, then resamples the map to the teacher terrain-token
    grid used by :class:`SlotMiTAEncoder`.
    """

    def __init__(
        self,
        grid_h: int = 11,
        grid_w: int = 17,
        token_dim: int = 64,
        activation: str = "elu",
    ) -> None:
        super().__init__()
        if grid_h <= 0 or grid_w <= 0:
            raise ValueError(f"grid dimensions must be positive, got ({grid_h}, {grid_w})")
        if token_dim != 64:
            raise ValueError(f"the convolutional backbone outputs 64 channels, got token_dim={token_dim}")

        act_fn = resolve_nn_activation(activation)
        self.grid_h = grid_h
        self.grid_w = grid_w

        # Match StudentDepthCNN: horizontal wrap-around is applied explicitly,
        # while Conv2d padding only covers the non-cyclic vertical direction.
        self.conv1 = nn.Conv2d(1, 16, kernel_size=5, stride=1, padding=(2, 0))
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, stride=2, padding=(2, 0))
        self.conv3 = nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=(2, 0))
        self.act = act_fn
        self.pool = nn.AdaptiveAvgPool2d((grid_h, grid_w))

    def forward(self, depth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return terrain tokens and a coarse support mask.

        Args:
            depth: Range image ``[B, 1, 32, 180]`` in normalized log-range space.

        Returns:
            Terrain tokens ``[B, grid_h * grid_w, token_dim]`` and a boolean
            support mask ``[B, grid_h * grid_w]``. A grid cell is considered
            supported when at least one pixel in its receptive neighborhood has
            a valid non-zero depth.
        """
        if depth.ndim != 4 or depth.shape[1] != 1:
            raise ValueError("depth must have shape [B, 1, H, W]")

        support = (depth > 0.0).to(depth.dtype)
        support = nn.functional.adaptive_max_pool2d(support, (self.grid_h, self.grid_w))
        support = support.squeeze(1) > 0.0

        x = torch.cat([depth[..., -2:], depth, depth[..., :2]], dim=-1)
        x = self.act(self.conv1(x))
        x = torch.cat([x[..., -2:], x, x[..., :2]], dim=-1)
        x = self.act(self.conv2(x))
        x = torch.cat([x[..., -2:], x, x[..., :2]], dim=-1)
        x = self.act(self.conv3(x))

        x = self.pool(x)
        tokens = x.flatten(2).transpose(1, 2)
        return tokens, support.flatten(1)
