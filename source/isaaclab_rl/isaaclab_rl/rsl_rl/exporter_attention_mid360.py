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
    """Export the student's (proprio history, points, mask) -> action mapping."""

    def __init__(self, policy: torch.nn.Module) -> None:
        super().__init__()
        self.state_encoder = copy.deepcopy(policy.student_state_encoder)
        self.local_encoder = copy.deepcopy(policy.student_local_encoder)
        self.terrain_encoder = copy.deepcopy(policy.student_terrain_encoder)
        self.actor = copy.deepcopy(policy.student_actor)

    def forward(self, proprio: torch.Tensor, points: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        state_embedding = self.state_encoder(proprio)
        local_features = self.local_encoder(points)
        map_embedding, _ = self.terrain_encoder(local_features, state_embedding, point_mask=mask)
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

