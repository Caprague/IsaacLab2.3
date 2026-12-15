# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# =============================================================================
# DEPRECATED — 已弃用
# This module is only retained so the frozen stage4 teacher checkpoint can load.
# New code must NOT import or extend it. It will be removed once the teacher is
# migrated to the AME-2 CNN-on-grid encoder.
# =============================================================================


"""AME-2 style grid terrain local feature extractor.

The paper computes per-cell terrain features by fusing a positional MLP over the
full grid coordinates with a small CNN over the elevation channel, followed by an
optional fusion MLP.  This module reproduces that design for the teacher's gridded
elevation scan and the student's completion-regressed Cartesian grid.

When ``use_fusion`` is ``False`` the CNN and positional branches are concatenated
directly, and the later SlotMiTAEncoder projections are responsible for mixing
channels.  This removes the paper's intermediate fusion MLP, which is redundant
when a slot-conditioned attention module follows.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.utils import resolve_nn_activation


class TerrainLocalEncoder(nn.Module):
    """Grid terrain feature encoder with an optional CNN elevation branch."""

    def __init__(
        self,
        in_channels: int,
        out_dim: int,
        *,
        grid_h: int,
        grid_w: int,
        positional_dim: int = 16,
        cnn_channels: tuple[int, ...] = (8, 48),
        kernel_size: int = 5,
        use_fusion: bool = False,
        activation: str = "elu",
    ) -> None:
        super().__init__()
        if in_channels < 3:
            raise ValueError("Grid mode requires at least 3 channels (observation + x/y coordinates)")
        if grid_h <= 0 or grid_w <= 0:
            raise ValueError("grid_h and grid_w must both be positive")
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        if not use_fusion and out_dim != positional_dim + cnn_channels[-1]:
            raise ValueError(
                "Without a fusion MLP, out_dim must equal positional_dim + last CNN channels "
                f"({positional_dim} + {cnn_channels[-1]} = {positional_dim + cnn_channels[-1]}), got {out_dim}"
            )

        self.in_channels = in_channels
        self.out_dim = out_dim
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.positional_dim = positional_dim
        self.cnn_channels = cnn_channels
        self.kernel_size = kernel_size
        self.use_fusion = use_fusion

        act = resolve_nn_activation(activation)

        # Positional branch: CoordConv-style embedding over the full cell vector.
        self.pos_mlp = nn.Sequential(nn.Linear(in_channels, positional_dim), act)

        # CNN branch over the non-coordinate channels (e.g. elevation only).
        cnn_in = in_channels - 2
        cnn_layers: list[nn.Module] = []
        prev_channels = cnn_in
        for channels in cnn_channels:
            cnn_layers.append(nn.Conv2d(prev_channels, channels, kernel_size, padding=kernel_size // 2))
            cnn_layers.append(act)
            prev_channels = channels
        self.cnn = nn.Sequential(*cnn_layers)
        fused_dim = positional_dim + cnn_channels[-1]
        self.fusion = nn.Linear(fused_dim, out_dim) if use_fusion else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a terrain grid ``[B, H, W, C]`` into ``[B, H * W, out_dim]`` tokens."""
        if x.ndim != 4 or x.shape[1] != self.grid_h or x.shape[2] != self.grid_w or x.size(-1) != self.in_channels:
            raise ValueError("grid must have shape [B, grid_h, grid_w, in_channels]")

        batch_size = x.shape[0]
        pos_features = self.pos_mlp(x)  # [B, H, W, positional_dim]
        cnn_in = x[..., 2:].permute(0, 3, 1, 2)  # [B, C-2, H, W]
        cnn_features = self.cnn(cnn_in).permute(0, 2, 3, 1)  # [B, H, W, cnn_dim]
        fused = torch.cat((pos_features, cnn_features), dim=-1)
        fused = self.fusion(fused)
        return fused.reshape(batch_size, self.grid_h * self.grid_w, self.out_dim)
