# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Smoke test for the rewritten geometric-pipeline attention student."""

from __future__ import annotations

import torch
from tensordict import TensorDict

from rsl_rl.modules import StudentAttentionAME2


def _make_obs(batch: int) -> TensorDict:
    return TensorDict(
        {
            "proprioception_noised": torch.randn(batch, 10, 45),
            "mid360_depth": torch.cat((torch.rand(batch, 32 * 180), torch.rand(batch, 1)), dim=-1),
            "mapScans": torch.randn(batch, 17 * 11 * 3),
            "proprioception": torch.randn(batch, 135),
            "privileged": torch.randn(batch, 12),
            "mapScansCritic": torch.randn(batch, 17 * 11),
        },
        batch_size=[batch],
    )


def test_student_forward() -> None:
    obs = _make_obs(2)
    obs_groups = {
        "policy": ["proprioception_noised", "mid360_depth"],
        "critic": ["proprioception", "mapScansCritic", "privileged"],
        "teacher_basic": ["proprioception"],
        "teacher_scan": ["mapScans"],
    }
    policy = StudentAttentionAME2(
        obs,
        obs_groups,
        num_actions=12,
        history_length=10,
        command_dim=3,
        action_dim=12,
        actor_hidden_dims=[128, 64],
        critic_hidden_dims=[128, 64],
        teacher_hidden_dims=[128, 64],
    )
    policy.train()
    action = policy.act(obs)
    assert action.shape == (2, 12)

    elevation = policy.get_student_elevation(obs)
    assert elevation.shape == (2, 30, 30)

    map_emb = policy.get_student_map_embedding(obs)
    assert map_emb.shape == (2, 64)

    # Re-trigger a full encode for gradient flow.
    actor_input, _, _ = policy._student_encode(obs)
    loss = policy.student_actor(actor_input).square().mean()
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in policy.parameters() if p.requires_grad)
