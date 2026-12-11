# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""AME-2 style terrain local feature extractor.

The paper computes point-wise local terrain features by fusing a per-point
positional MLP (CoordConv-style, over the full point coordinates) with a small
CNN over the elevation channel, followed by an optional fusion MLP.  This
module reproduces that design for the teacher's gridded elevation scan and also
provides a point-wise fallback for unordered point clouds (the Mid360 student),
where a CNN is not applicable.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.networks.mlp import MLP
from rsl_rl.utils import resolve_nn_activation


class TerrainLocalEncoder(nn.Module):
    """Point-wise terrain feature encoder with an optional CNN elevation branch.

    Two input layouts are supported:

    * Grid mode: ``x`` of shape ``[B, H, W, C]``.  The first ``C - 2``
      channels are treated as non-coordinate observations (the last two
      channels are assumed to be the explicit x/y coordinates, matching the
      teacher's ``(x, y, z)`` scan convention).  A CNN runs over the
      non-coordinate channels while an MLP embeds the full per-cell channel
      vector as the positional branch.
    * Point mode: ``x`` of shape ``[B, P, C]``.  Only the per-point MLP branch
      is used, which acts as the positional/tokenizer for unordered points.

    When ``use_fusion`` is ``False`` the CNN and positional branches are
    concatenated directly, and the later MH-MiTA / multi-head attention
    projections are responsible for mixing channels.  This removes the paper's
    intermediate ``local_proj`` fusion MLP, which is redundant when a
    self-attention module follows.
    """

    def __init__(
        self,
        in_channels: int,
        out_dim: int,
        *,
        grid_h: int | None = None,
        grid_w: int | None = None,
        positional_dim: int = 16,
        cnn_channels: tuple[int, ...] = (8, 48),
        kernel_size: int = 5,
        point_hidden_dims: tuple[int, ...] = (64,),
        use_fusion: bool = False,
        activation: str = "elu",
    ) -> None:
        super().__init__()
        if in_channels <= 0 or out_dim <= 0:
            raise ValueError("in_channels and out_dim must be positive")
        if not use_fusion and out_dim != positional_dim + cnn_channels[-1]:
            raise ValueError(
                "Without a fusion MLP, out_dim must equal positional_dim + last CNN channels "
                f"({positional_dim} + {cnn_channels[-1]} = {positional_dim + cnn_channels[-1]}), got {out_dim}"
            )

        self.grid = grid_h is not None and grid_w is not None
        if self.grid:
            if grid_h is None or grid_w is None or grid_h <= 0 or grid_w <= 0:
                raise ValueError("grid_h and grid_w must both be positive for grid mode")
            if in_channels < 3:
                raise ValueError("Grid mode requires at least 3 channels (observation + x/y coordinates)")
            if kernel_size <= 0 or kernel_size % 2 == 0:
                raise ValueError("kernel_size must be a positive odd integer")

        self.in_channels = in_channels
        self.out_dim = out_dim
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.positional_dim = positional_dim
        self.cnn_channels = cnn_channels
        self.kernel_size = kernel_size
        self.use_fusion = use_fusion

        act = resolve_nn_activation(activation)

        # Positional branch: CoordConv-style embedding over the full point vector.
        self.pos_mlp = nn.Sequential(nn.Linear(in_channels, positional_dim), act)

        if self.grid:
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
        else:
            # Point mode: a plain per-point MLP tokenizer.
            self.point_mlp = MLP(
                input_dim=in_channels,
                output_dim=out_dim,
                hidden_dims=list(point_hidden_dims),
                activation=activation,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode terrain observations into ``[B, N, out_dim]`` tokens.

        Args:
            x: Grid ``[B, H, W, C]`` or point set ``[B, P, C]``.

        Returns:
            Token tensor ``[B, H * W, out_dim]`` (grid) or ``[B, P, out_dim]``
            (point mode).
        """
        if not self.grid:
            if x.ndim != 3 or x.size(-1) != self.in_channels:
                raise ValueError(f"Point mode expects [B, P, {self.in_channels}], got {tuple(x.shape)}")
            return self.point_mlp(x)

        if x.ndim != 4 or x.shape[1] != self.grid_h or x.shape[2] != self.grid_w or x.size(-1) != self.in_channels:
            raise ValueError(
                f"Grid mode expects [B, {self.grid_h}, {self.grid_w}, {self.in_channels}], got {tuple(x.shape)}"
            )

        batch_size = x.shape[0]
        pos_features = self.pos_mlp(x)  # [B, H, W, positional_dim]
        cnn_in = x[..., 2:].permute(0, 3, 1, 2)  # [B, C-2, H, W]
        cnn_features = self.cnn(cnn_in).permute(0, 2, 3, 1)  # [B, H, W, cnn_dim]
        fused = torch.cat((pos_features, cnn_features), dim=-1)
        fused = self.fusion(fused)
        return fused.reshape(batch_size, self.grid_h * self.grid_w, self.out_dim)
