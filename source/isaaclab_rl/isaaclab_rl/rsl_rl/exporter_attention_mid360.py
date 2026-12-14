# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""TorchScript exporter for the direct depth-token Attention student."""

from __future__ import annotations

import copy
import os

import torch


class _TorchStudentAttentionMid360Exporter(torch.nn.Module):
    """Export the deployable ``(proprio history, depth range image + age)`` policy."""

    def __init__(self, policy: torch.nn.Module) -> None:
        super().__init__()
        self.state_encoder = copy.deepcopy(policy.student_state_encoder)
        self.depth_encoder = copy.deepcopy(policy.student_depth_encoder)
        self.terrain_predictor = copy.deepcopy(policy.student_terrain_predictor)
        self.terrain_encoder = copy.deepcopy(policy.student_terrain_encoder)
        self.actor = copy.deepcopy(policy.student_actor)
        self.depth_height = policy.depth_height
        self.depth_width = policy.depth_width
        self.depth_channels = policy.depth_channels
        self.depth_flat_dim = policy.depth_flat_dim
        self.depth_aux_dim = policy.depth_aux_dim
        self.action_dim = policy.action_dim

    def forward(self, proprio: torch.Tensor, depth_flat: torch.Tensor) -> torch.Tensor:
        state_embedding = self.state_encoder(proprio)
        depth = depth_flat[:, : self.depth_flat_dim].view(
            -1, self.depth_height, self.depth_width, self.depth_channels
        )
        depth = depth.permute(0, 3, 1, 2).contiguous()
        depth_aux = depth_flat[:, self.depth_flat_dim : self.depth_flat_dim + self.depth_aux_dim]
        previous_action = proprio[:, -1, -self.action_dim :]

        depth_tokens, token_mask = self.depth_encoder(depth)
        terrain_tokens = self.terrain_predictor(
            depth_tokens,
            state_embedding,
            previous_action,
            depth_aux,
        )
        map_embedding, _ = self.terrain_encoder(terrain_tokens, state_embedding, point_mask=token_mask)
        return self.actor(torch.cat((state_embedding, map_embedding), dim=-1))


def export_policy_as_attention_mid360(
    policy: torch.nn.Module,
    path: str,
    filename: str = "policy.pt",
) -> str:
    """Export the student policy to a TorchScript file."""
    os.makedirs(path, exist_ok=True)
    output_path = os.path.join(path, filename)
    exporter = _TorchStudentAttentionMid360Exporter(policy).to("cpu")
    scripted = torch.jit.script(exporter)
    scripted.save(output_path)
    return output_path
