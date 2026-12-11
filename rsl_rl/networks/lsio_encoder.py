# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Long-Short I/O (LSIO) proprioception encoder.

Following the AME-2 student design, the deployable policy has no direct base
linear-velocity measurement.  It instead observes a short history of angular
velocity, gravity, joint states and previous actions, from which velocity and
environment dynamics are inferred through two complementary branches:

* a long branch (1D CNN over the full history) that captures gait phase and
  slowly varying dynamics, and
* a short branch (MLP over the latest three steps) that keeps the fast,
  reactive component.

Commands are excluded from the history and appended at the latest step, as in
the reference implementation.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.networks.mlp import MLP
from rsl_rl.utils import resolve_nn_activation


class LSIOEncoder(nn.Module):
    """Dual-history proprioception encoder."""

    def __init__(
        self,
        history_length: int,
        proprio_dim: int,
        *,
        command_dim: int = 3,
        output_dim: int = 64,
        conv_channels: int = 16,
        kernel_size: int = 5,
        long_dim: int = 64,
        short_dim: int = 60,
        hidden_dims: tuple[int, ...] = (256, 128),
        activation: str = "elu",
    ) -> None:
        super().__init__()
        if history_length < kernel_size or history_length < 3:
            raise ValueError(f"history_length must be >= max(kernel_size, 3), got {history_length}")
        if proprio_dim <= command_dim:
            raise ValueError("proprio_dim must be larger than command_dim")

        self.history_length = history_length
        self.proprio_dim = proprio_dim
        self.command_dim = command_dim
        self.output_dim = output_dim
        self.kernel_size = kernel_size

        hist_dim = proprio_dim - command_dim
        act = resolve_nn_activation(activation)

        # Long branch: 1D CNN over the full history.
        conv_out_len = history_length - kernel_size + 1
        self.long_encoder = nn.Sequential(
            nn.Conv1d(hist_dim, conv_channels, kernel_size, padding=0),
            act,
            nn.Flatten(),
            nn.Linear(conv_channels * conv_out_len, long_dim),
            act,
        )

        # Short branch: the latest three steps.
        self.short_encoder = nn.Sequential(
            nn.Linear(3 * hist_dim, short_dim),
            act,
        )

        self.fusion_mlp = MLP(
            input_dim=long_dim + short_dim + command_dim,
            output_dim=output_dim,
            hidden_dims=list(hidden_dims),
            activation=activation,
        )

    def forward(self, proprio: torch.Tensor) -> torch.Tensor:
        """Encode a proprioception history into a state embedding.

        Args:
            proprio: Tensor of shape ``[B, T, D]``.  The first
                :attr:`command_dim` channels are commands; the remaining
                channels form the proprioception history.

        Returns:
            State embedding of shape ``[B, output_dim]``.
        """
        if proprio.ndim != 3 or proprio.shape[1] != self.history_length or proprio.shape[2] != self.proprio_dim:
            raise ValueError(
                f"proprio must have shape [B, {self.history_length}, {self.proprio_dim}], got {tuple(proprio.shape)}"
            )

        commands = proprio[:, -1, : self.command_dim]
        history = proprio[:, :, self.command_dim :]

        long_features = self.long_encoder(history.transpose(1, 2))  # [B, long_dim]
        short_features = self.short_encoder(history[:, -3:].reshape(proprio.shape[0], -1))  # [B, short_dim]
        fused = torch.cat((long_features, short_features, commands), dim=-1)
        return self.fusion_mlp(fused)
