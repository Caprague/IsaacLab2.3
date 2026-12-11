# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pure-PyTorch tests for the Mid360 elevation-completion student path."""

from __future__ import annotations

import torch
from tensordict import TensorDict

from rsl_rl.modules import StudentAttentionAME2


def test_elevation_completion_shapes_and_grad() -> None:
    from rsl_rl.networks import Mid360ElevationCompletion

    net = Mid360ElevationCompletion(in_channels=4, image_h=32, image_w=180, grid_h=11, grid_w=17)
    x = torch.randn(2, 4, 32, 180, requires_grad=True)
    elevation, confidence, body_mask = net(x)
    assert elevation.shape == (2, 11, 17)
    assert confidence.shape == (2, 11, 17)
    assert body_mask.shape == (2, 32, 180)
    assert torch.all((confidence >= 0.0) & (confidence <= 1.0))
    assert torch.all((body_mask >= 0.0) & (body_mask <= 1.0))

    loss = elevation.square().mean() + confidence.mean() + body_mask.mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def _make_obs(batch: int) -> TensorDict:
    return TensorDict(
        {
            "proprioception_noised": torch.randn(batch, 20, 42),
            "mid360_depth_image": torch.randn(batch, 32, 180, 4),
            "mapScans": torch.randn(batch, 17 * 11 * 3),
            "proprioception": torch.randn(batch, 30),
            "privileged": torch.randn(batch, 12),
            "mapScansCritic": torch.randn(batch, 17 * 11),
            "mid360_body_label": torch.rand(batch, 32, 180).round(),
        },
        batch_size=[batch],
    )


def test_student_depth_image_forward() -> None:
    obs = _make_obs(2)
    obs_groups = {
        "policy": ["proprioception_noised", "mid360_depth_image"],
        "critic": ["proprioception", "mapScansCritic", "privileged"],
        "teacher_basic": ["proprioception", "privileged"],
        "teacher_scan": ["mapScans"],
    }
    policy = StudentAttentionAME2(
        obs,
        obs_groups,
        num_actions=12,
        depth_obs_group="mid360_depth_image",
        teacher_scan_group="mapScans",
        proprio_obs_group="proprioception_noised",
        scan_size_x=17,
        scan_size_y=11,
        scan_channels=3,
        history_length=20,
        command_dim=3,
        slot_num_slots=4,
        slot_top_k=8,
    )
    policy.eval()
    with torch.no_grad():
        action = policy.act_inference(obs)
    assert action.shape == (2, 12)
    assert policy.last_teacher_grid.shape == (2, 11, 17, 3)
    assert policy.last_predicted_elevation.shape == (2, 11, 17)
    assert policy.body_mask.shape == (2, 32 * 180)

    # Switching to the predicted grid must gate tokens by the confidence mask.
    policy.use_teacher_grid = False
    with torch.no_grad():
        action = policy.act_inference(obs)
    assert action.shape == (2, 12)
