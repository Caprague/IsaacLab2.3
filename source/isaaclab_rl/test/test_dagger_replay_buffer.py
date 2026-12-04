# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the recurrent DAgger replay buffer."""

import torch
from tensordict import TensorDict

from rsl_rl.storage import DaggerReplayBuffer, RolloutStorage


def _make_rollout(num_envs: int = 4, num_steps: int = 8, num_actions: int = 3) -> RolloutStorage:
    """Create a small distillation rollout."""
    observations = TensorDict(
        {
            "proprio": torch.arange(num_envs * 5, dtype=torch.float32).view(num_envs, 5),
            "depth": torch.zeros(num_envs, 7, 1),
        },
        batch_size=[num_envs],
    )
    rollout = RolloutStorage("distillation", num_envs, num_steps, observations, [num_actions])
    for step in range(num_steps):
        transition = rollout.Transition()
        transition.observations = observations.clone()
        transition.actions = torch.full((num_envs, num_actions), float(step))
        transition.student_actions = torch.full((num_envs, num_actions), float(step) + 0.5)
        transition.privileged_actions = torch.full((num_envs, num_actions), float(step) + 1.0)
        transition.rewards = torch.zeros(num_envs, 1)
        transition.dones = torch.zeros(num_envs, 1, dtype=torch.long)
        transition.teacher_drive_mask = torch.zeros(num_envs, 1, dtype=torch.bool)
        transition.action_error_norm = torch.full((num_envs, 1), 0.5)
        transition.terrain_level = torch.arange(num_envs, dtype=torch.float32).view(num_envs, 1)
        rollout.add_transitions(transition)
    return rollout


def test_add_and_sample_sequences():
    """The replay preserves time-major trajectories and recurrent hidden states."""
    rollout = _make_rollout()
    hidden_state = torch.zeros(1, rollout.num_envs, 6)
    replay = DaggerReplayBuffer(capacity_sequences=6, store_dtype="float16")

    num_added = replay.add_rollout(
        rollout=rollout,
        initial_hidden_state=hidden_state,
        keep_sequences=4,
        policy_iteration=3,
        difficult_ratio=0.5,
    )
    assert num_added == 4
    assert len(replay) == 4

    sample = replay.sample_sequences(num_sequences=3, priority_ratio=0.5)
    assert sample["observations"].batch_size == torch.Size([rollout.num_transitions_per_env, 3])
    assert sample["teacher_actions"].shape == (rollout.num_transitions_per_env, 3, 3)
    assert sample["initial_hidden_states"].shape == (1, 3, 6)
    assert sample["observations"]["depth"].dtype == torch.float32


def test_capacity_and_state_dict_roundtrip():
    """The bounded buffer can be serialized and restored."""
    rollout = _make_rollout(num_envs=4)
    hidden_state = torch.zeros(1, rollout.num_envs, 6)
    replay = DaggerReplayBuffer(capacity_sequences=3)
    replay.add_rollout(rollout, hidden_state, keep_sequences=4, policy_iteration=1)
    assert len(replay) == 3

    state = replay.state_dict()
    restored = DaggerReplayBuffer(capacity_sequences=3)
    restored.load_state_dict(state)

    assert len(restored) == len(replay)
    assert torch.equal(restored.valid, replay.valid)
    assert torch.equal(restored.priorities, replay.priorities)
    assert restored.observations.batch_size == replay.observations.batch_size
