# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""TorchScript exporter for the geometric-pipeline Attention student."""

from __future__ import annotations

import copy
import os

import torch


class _TorchStudentAttentionMid360Exporter(torch.nn.Module):
    """Export the deployable ``(proprio history, depth range image + age)`` policy."""

    def __init__(self, policy: torch.nn.Module) -> None:
        super().__init__()
        self.pose_estimator = copy.deepcopy(policy.pose_estimator)
        self.ray_projection = copy.deepcopy(policy.ray_projection)
        self.elevation_predictor = copy.deepcopy(policy.elevation_predictor)
        self.ame2_encoder = copy.deepcopy(policy.ame2_encoder)
        self.prop_emb = copy.deepcopy(policy.prop_emb)
        self.actor = copy.deepcopy(policy.student_actor)

        self.depth_height = policy.depth_height
        self.depth_width = policy.depth_width
        self.depth_channels = policy.depth_channels
        self.depth_flat_dim = policy.depth_flat_dim
        self.depth_aux_dim = policy.depth_aux_dim
        self.history_length = policy.history_length
        self.proprio_dim = policy.proprio_dim

    def forward(self, proprio: torch.Tensor, depth_flat: torch.Tensor) -> torch.Tensor:
        depth = depth_flat[:, : self.depth_flat_dim].view(
            -1, self.depth_height, self.depth_width, self.depth_channels
        )
        depth = depth.permute(0, 3, 1, 2).contiguous()
        depth_ranges = depth.reshape(depth.shape[0], -1)
        depth_age = depth_flat[:, self.depth_flat_dim : self.depth_flat_dim + self.depth_aux_dim]

        angle, d_lidar_base = self.pose_estimator(proprio)
        pitch, roll = angle[:, 0], angle[:, 1]

        local_elev = self.ray_projection(depth_ranges, pitch, roll, d_lidar_base)
        valid_mask = (local_elev > self.ray_projection.hole_value + 1e-6).float()
        elev_in = torch.stack([local_elev.clamp(-3.0, 3.0), valid_mask], dim=1)
        elevation, log_var = self.elevation_predictor(elev_in)

        crop = elevation[:, 10:21, 7:24].unsqueeze(1)
        unc = torch.exp(0.5 * log_var)[:, 10:21, 7:24].unsqueeze(1)
        age = depth_age[:, :1].reshape(-1, 1, 1, 1).expand(-1, 1, 11, 17)

        prop_latest = proprio[:, -1, :]
        state_embedding = self.prop_emb(prop_latest)
        grid = torch.cat([crop, unc, age], dim=1)
        map_embedding, _ = self.ame2_encoder(grid, state_embedding)

        proprio_feat = proprio.reshape(proprio.shape[0], -1)
        actor_input = torch.cat([proprio_feat, map_embedding], dim=-1)
        return self.actor(actor_input)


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
