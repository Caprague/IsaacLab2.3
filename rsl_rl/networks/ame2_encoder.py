# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""AME-2 style attention-based terrain encoder.

The encoder turns a variable set of local terrain points into a compact map
embedding conditioned on a proprioceptive embedding. It extracts point-wise
local features, computes a global context with masked max pooling, and queries
the local features with a state-conditioned single query.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.utils import resolve_nn_activation


class AME2Encoder(nn.Module):
    """Attention-based map encoder with global and local terrain branches."""

    def __init__(
        self,
        point_dim: int = 3,
        state_dim: int = 64,
        attention_dim: int = 64,
        map_dim: int = 64,
        num_heads: int = 8,
        dropout: float = 0.05,
        point_hidden_dims: tuple[int, ...] = (64, 64),
        activation: str = "elu",
    ) -> None:
        super().__init__()
        if attention_dim <= 0 or attention_dim % num_heads != 0:
            raise ValueError("attention_dim must be positive and divisible by num_heads")

        self.point_dim = point_dim
        self.state_dim = state_dim
        self.attention_dim = attention_dim
        self.map_dim = map_dim

        act = resolve_nn_activation(activation)
        point_layers: list[nn.Module] = []
        in_dim = point_dim
        for hidden in point_hidden_dims:
            point_layers.append(nn.Linear(in_dim, hidden))
            point_layers.append(act)
            in_dim = hidden
        point_layers.append(nn.Linear(in_dim, attention_dim))
        self.point_mlp = nn.Sequential(*point_layers)

        self.query_mlp = nn.Sequential(
            nn.Linear(state_dim + attention_dim, attention_dim),
            act,
            nn.Linear(attention_dim, attention_dim),
        )
        self.mha = nn.MultiheadAttention(
            embed_dim=attention_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.fuse = nn.Sequential(
            nn.Linear(2 * attention_dim, attention_dim),
            act,
            nn.Linear(attention_dim, map_dim),
        )

    def forward(
        self,
        points: torch.Tensor,
        state_embedding: torch.Tensor,
        point_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode terrain points conditioned on a state embedding.

        Args:
            points: Local point tensor of shape ``[B, P, C]``.
            state_embedding: State embedding of shape ``[B, D]``.
            point_mask: Optional boolean ``[B, P]`` mask where ``True`` is valid.

        Returns:
            Tuple of ``(map_embedding [B, map_dim], attention [B, H, 1, P])``.
        """
        if points.ndim != 3 or points.size(-1) != self.point_dim:
            raise ValueError(f"points must have shape [B, P, {self.point_dim}], got {tuple(points.shape)}")
        if state_embedding.ndim != 2 or state_embedding.size(-1) != self.state_dim:
            raise ValueError(f"state_embedding must have shape [B, {self.state_dim}]")

        batch_size, num_points, _ = points.shape
        if point_mask is None:
            valid = torch.ones((batch_size, num_points), dtype=torch.bool, device=points.device)
        else:
            valid = point_mask.to(device=points.device, dtype=torch.bool)

        local_features = self.point_mlp(points)
        return self.encode_from_features(local_features, valid, state_embedding)

    def encode_from_features(
        self,
        local_features: torch.Tensor,
        valid: torch.Tensor,
        state_embedding: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode precomputed point-wise local features."""
        batch_size, num_points, feature_dim = local_features.shape
        if feature_dim != self.attention_dim:
            raise ValueError(
                f"local_features must have last dim {self.attention_dim}, got {feature_dim}"
            )
        if valid.shape != (batch_size, num_points):
            raise ValueError(f"valid mask must have shape {(batch_size, num_points)}")

        masked_local = local_features.masked_fill(~valid[..., None], -torch.inf)
        global_features = masked_local.max(dim=1).values

        query = self.query_mlp(torch.cat((state_embedding, global_features), dim=-1)).unsqueeze(1)
        attended, attention = self.mha(
            query,
            local_features,
            local_features,
            key_padding_mask=~valid,
            average_attn_weights=False,
        )
        map_embedding = self.fuse(torch.cat((global_features, attended.squeeze(1)), dim=-1))
        return map_embedding, attention.detach()

