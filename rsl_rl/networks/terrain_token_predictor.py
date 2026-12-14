# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""State-conditioned predictive refinement of depth terrain tokens."""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.networks.mlp import MLP
from rsl_rl.utils import resolve_nn_activation


class TerrainTokenPredictor(nn.Module):
    """Predict 50 Hz terrain tokens from cached 10 Hz depth features.

    The depth token encoder is refreshed at 10 Hz. Between depth updates, this
    action-conditioned predictor uses the LSIO state, previous action and depth
    age to generate a fresh 50 Hz token representation. The output predicts the
    frozen teacher terrain-token representation directly, avoiding dense height
    reconstruction.
    """

    def __init__(
        self,
        token_dim: int = 64,
        state_dim: int = 64,
        action_dim: int = 12,
        age_dim: int = 1,
        grid_h: int = 11,
        grid_w: int = 17,
        hidden_dim: int = 128,
        activation: str = "elu",
    ) -> None:
        super().__init__()
        if token_dim != 64:
            raise ValueError(f"token_dim must be 64 to match the depth CNN, got {token_dim}")

        self.token_dim = token_dim
        self.grid_h = grid_h
        self.grid_w = grid_w
        act = resolve_nn_activation(activation)

        self.condition = MLP(
            input_dim=state_dim + action_dim + age_dim,
            output_dim=hidden_dim,
            hidden_dims=[hidden_dim],
            activation=activation,
        )
        self.modulation = nn.Linear(hidden_dim, 3 * token_dim)
        self.residual = nn.Sequential(
            nn.Conv2d(token_dim, token_dim, kernel_size=3, padding=1),
            act,
            nn.Conv2d(token_dim, token_dim, kernel_size=3, padding=1),
        )

        # Start as an identity transform. The residual gate and modulation learn
        # how strongly the 50 Hz state should update the held depth features.
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(
        self,
        depth_tokens: torch.Tensor,
        state_embedding: torch.Tensor,
        previous_action: torch.Tensor,
        depth_age: torch.Tensor,
    ) -> torch.Tensor:
        """Predict state-conditioned terrain tokens.

        Args:
            depth_tokens: Observed tokens ``[B, P, token_dim]``.
            state_embedding: Current LSIO embedding ``[B, state_dim]``.
            previous_action: Last executed action ``[B, action_dim]``.
            depth_age: Normalized depth-frame age ``[B, 1]``.

        Returns:
            Predicted 50 Hz terrain tokens ``[B, P, token_dim]``.
        """
        if depth_tokens.ndim != 3 or depth_tokens.size(-1) != self.token_dim:
            raise ValueError(f"depth_tokens must have shape [B, P, {self.token_dim}]")
        num_tokens = self.grid_h * self.grid_w
        if depth_tokens.size(1) != num_tokens:
            raise ValueError(f"expected {num_tokens} depth tokens, got {depth_tokens.size(1)}")

        condition = self.condition(torch.cat((state_embedding, previous_action, depth_age), dim=-1))
        scale, bias, gate = self.modulation(condition).chunk(3, dim=-1)

        tokens = depth_tokens.transpose(1, 2).reshape(-1, self.token_dim, self.grid_h, self.grid_w)
        residual = self.residual(tokens)
        residual = residual * (1.0 + torch.tanh(scale))[:, :, None, None]
        residual = residual + bias[:, :, None, None]
        predicted = tokens + torch.sigmoid(gate)[:, :, None, None] * residual
        return predicted.flatten(2).transpose(1, 2)
