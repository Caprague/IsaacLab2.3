# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Learned short-horizon displacement estimator.

Estimates the world-frame base displacement and yaw increment between two
consecutive control steps from the two most recent proprioception frames. The
estimates drive the persistent grid warp between depth updates.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.networks.mlp import MLP


class DisplacementEstimator(nn.Module):
    """``concat(proprio_t, proprio_{t-1}) -> (dx, dy, dz, dyaw)``.

    The latest proprioception frame is 45-d in the GRU environment, so the
    concatenated input is 90-d. Outputs are ordered ``(dx, dy, dz, dyaw)``.
    """

    def __init__(
        self,
        proprio_dim: int = 45,
        hidden_dims: tuple[int, int] = (128, 64),
        activation: str = "elu",
    ) -> None:
        super().__init__()
        self.mlp = MLP(
            input_dim=2 * proprio_dim,
            output_dim=4,
            hidden_dims=list(hidden_dims),
            activation=activation,
        )

    def forward(self, proprio_t: torch.Tensor, proprio_t_1: torch.Tensor) -> torch.Tensor:
        """Estimate the incremental displacement.

        Args:
            proprio_t: ``[B, D]`` latest proprioception frame.
            proprio_t_1: ``[B, D]`` previous proprioception frame.

        Returns:
            ``[B, 4]`` ordered ``(dx, dy, dz, dyaw)``.
        """
        x = torch.cat([proprio_t, proprio_t_1], dim=-1)
        return self.mlp(x)
