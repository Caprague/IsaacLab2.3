# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Learned LiDAR pose estimator for the ray-projection front-end.

Estimates the base pitch/roll and the lidar->base offset from a short
proprioceptive history so the ray projection can be computed without an
external state estimator.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.networks.mlp import MLP


class PoseEstimator(nn.Module):
    """Proprioception history -> ``(pitch, roll, d_lidar_base)``.

    Input is the frame-major proprioceptive history ``[B, T, D]`` (T=6, D=45 in
    the GRU environment). A temporal conv reduces the history dimension and the
    pooled feature drives two heads: the world-frame base pitch/roll and the
    lidar->base offset in the horizontal base frame.
    """

    def __init__(
        self,
        history_length: int = 6,
        proprio_dim: int = 45,
        hidden_dim: int = 128,
        activation: str = "elu",
    ) -> None:
        super().__init__()
        self.history_length = history_length
        # Conv1d over the time axis. With kernel 3 and no padding the time dim
        # shrinks to T-2; a single conv keeps the backbone small.
        self.temporal_conv = nn.Conv1d(proprio_dim, hidden_dim, kernel_size=3, stride=1)
        self.pool = nn.AdaptiveAvgPool1d(1)

        self.angle_head = MLP(
            input_dim=hidden_dim, output_dim=2, hidden_dims=(64,), activation=activation
        )
        self.delta_head = MLP(
            input_dim=hidden_dim, output_dim=3, hidden_dims=(64,), activation=activation
        )

    def forward(self, proprio_history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict pose parameters.

        Args:
            proprio_history: ``[B, T, D]`` frame-major history.

        Returns:
            ``angle [B, 2]`` ordered ``(pitch, roll)`` and
            ``d_lidar_base [B, 3]``.
        """
        # [B, T, D] -> [B, D, T]
        x = torch.nn.functional.pad(proprio_history.transpose(1, 2), (0, 2))
        x = self.temporal_conv(x)
        x = self.pool(x).squeeze(-1)
        return self.angle_head(x), self.delta_head(x)
