# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""TorchScript exporter for the AME-2 Mid360 student policy."""

from __future__ import annotations

import copy
import os

import torch


class _TorchStudentAttentionMid360Exporter(torch.nn.Module):
    """Export the student's (proprio history, depth image) -> action mapping."""

    def __init__(self, policy: torch.nn.Module, conf_floor: float) -> None:
        super().__init__()
        self.state_encoder = copy.deepcopy(policy.student_state_encoder)
        self.completion = copy.deepcopy(policy.student_completion)
        self.local_encoder = copy.deepcopy(policy.student_local_encoder)
        self.terrain_encoder = copy.deepcopy(policy.student_terrain_encoder)
        self.map_head = copy.deepcopy(policy.student_map_head)
        self.actor = copy.deepcopy(policy.student_actor)
        self.conf_floor = conf_floor

        x2 = torch.linspace(-0.8, 2.4, policy.scan_size_x)
        y2 = torch.linspace(-1.0, 1.0, policy.scan_size_y)
        grid_y2, grid_x2 = torch.meshgrid(y2, x2, indexing="ij")
        self.register_buffer("grid_x2", grid_x2)
        self.register_buffer("grid_y2", grid_y2)

    def forward(self, proprio: torch.Tensor, depth_image: torch.Tensor) -> torch.Tensor:
        state_embedding = self.state_encoder(proprio)
        depth = depth_image.permute(0, 3, 1, 2).contiguous()
        elevation, confidence, _ = self.completion(depth)

        batch_size = elevation.shape[0]
        x = self.grid_x2.unsqueeze(0).unsqueeze(-1).expand(batch_size, -1, -1, -1)
        y = self.grid_y2.unsqueeze(0).unsqueeze(-1).expand(batch_size, -1, -1, -1)
        grid = torch.cat((x, y, elevation.unsqueeze(-1)), dim=-1)

        local_features = self.local_encoder(grid)
        local_features = local_features * confidence.reshape(batch_size, -1, 1)
        valid = (confidence > self.conf_floor).reshape(batch_size, -1)
        terrain_features, _ = self.terrain_encoder(
            local_features,
            padding_mask=~valid,
            return_attention=False,
        )
        pooled = (terrain_features * valid.unsqueeze(-1).to(terrain_features.dtype)).sum(dim=1)
        pooled = pooled / valid.sum(dim=1, keepdim=True).clamp_min(1.0).to(pooled.dtype)
        map_embedding = self.map_head(pooled)
        return self.actor(torch.cat((state_embedding, map_embedding), dim=-1))


def export_policy_as_attention_mid360(
    policy: torch.nn.Module,
    path: str,
    filename: str = "policy.pt",
) -> str:
    """Export the student policy to a TorchScript file."""
    os.makedirs(path, exist_ok=True)
    output_path = os.path.join(path, filename)
    exporter = _TorchStudentAttentionMid360Exporter(policy, policy.completion_conf_floor).to("cpu")
    scripted = torch.jit.script(exporter)
    scripted.save(output_path)
    return output_path
