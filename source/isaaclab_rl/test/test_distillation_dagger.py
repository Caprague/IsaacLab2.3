# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for recurrent DAgger distillation updates."""

import torch
from tensordict import TensorDict

from rsl_rl.algorithms import DistillationDaggerAlign
from rsl_rl.modules import StudentTeacherDepthImageRecurrent
from rsl_rl.storage import DaggerReplayBuffer


def _make_policy_and_observation(num_envs: int = 2):
    """Create a small recurrent depth student-teacher policy."""
    obs = TensorDict(
        {
            "proprioception_noised": torch.zeros(num_envs, 6, 3),
            "mid360_depth": torch.zeros(num_envs, 5761),
            "proprioception": torch.zeros(num_envs, 15),
            "mapScans": torch.zeros(num_envs, 187),
            "privileged": torch.zeros(num_envs, 54),
        },
        batch_size=[num_envs],
    )
    obs_groups = {
        "policy": ["proprioception_noised", "mid360_depth"],
        "teacher": ["proprioception", "mapScans", "privileged"],
    }
    policy = StudentTeacherDepthImageRecurrent(
        obs,
        obs_groups,
        num_actions=12,
        student_hidden_dims=[16],
        teacher_hidden_dims=[16],
        rnn_type="gru",
        rnn_hidden_dim=8,
        rnn_num_layers=1,
        init_noise_std=0.05,
    )
    return policy, obs


def _fill_storage(algorithm, obs: TensorDict, num_steps: int):
    """Fill a rollout with neutral DAgger transitions."""
    num_envs = obs.batch_size[0]
    for _ in range(num_steps):
        transition = algorithm.transition
        transition.observations = obs.clone()
        transition.actions = torch.zeros(num_envs, 12)
        transition.student_actions = torch.zeros(num_envs, 12)
        transition.privileged_actions = torch.zeros(num_envs, 12)
        transition.rewards = torch.zeros(num_envs, 1)
        transition.dones = torch.zeros(num_envs, 1, dtype=torch.long)
        transition.teacher_drive_mask = torch.zeros(num_envs, 1, dtype=torch.bool)
        transition.action_error_norm = torch.zeros(num_envs, 1)
        transition.terrain_level = torch.ones(num_envs, 1)
        algorithm.storage.add_transitions(transition)
        algorithm.transition = algorithm.storage.Transition()


def test_dagger_update_preserves_collection_hidden_state():
    """Replay and live updates must not overwrite the rollout hidden state."""
    num_steps = 3
    policy, obs = _make_policy_and_observation()
    algorithm = DistillationDaggerAlign(
        policy,
        num_learning_epochs=1,
        gradient_length=1,
        learning_rate=1.0e-3,
        replay_sequences_per_update=2,
        burn_in_steps=1,
        device="cpu",
    )
    algorithm.init_storage("distillation", obs.batch_size[0], num_steps, obs, [12])
    _fill_storage(algorithm, obs, num_steps)

    rollout_initial_hidden_state = torch.zeros(1, obs.batch_size[0], 8)
    collection_hidden_state = torch.ones_like(rollout_initial_hidden_state)
    policy.set_student_hidden_state(collection_hidden_state)

    replay = DaggerReplayBuffer(capacity_sequences=2, store_dtype="float32")
    replay.add_rollout(
        algorithm.storage,
        rollout_initial_hidden_state,
        keep_sequences=2,
        policy_iteration=0,
    )
    loss_dict = algorithm.update(
        replay_buffer=replay,
        rollout_initial_hidden_state=rollout_initial_hidden_state,
    )

    assert "behavior_replay" in loss_dict
    assert algorithm.last_replay_sequences == 2
    assert torch.equal(policy.get_student_hidden_state(), collection_hidden_state)
