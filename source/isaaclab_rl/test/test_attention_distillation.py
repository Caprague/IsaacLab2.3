# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import torch
from tensordict import TensorDict

from rsl_rl.algorithms import AttentionDistillation
from rsl_rl.modules import StudentAttentionAME2


def _make_observation(num_envs: int = 2):
    obs = TensorDict(
        {
            "proprioception_noised": torch.randn(num_envs, 6, 15),
            "mid360_points": torch.randn(num_envs, 32, 3),
            "mid360_points_mask": torch.ones(num_envs, 32, dtype=torch.bool),
            "proprioception": torch.randn(num_envs, 45),
            "privileged": torch.randn(num_envs, 30),
            "mapScans": torch.randn(num_envs, 17 * 11 * 3),
            "mapScansCritic": torch.randn(num_envs, 17 * 11),
        },
        batch_size=[num_envs],
    )
    return obs


def test_student_attention_forward_and_teacher_load():
    torch.manual_seed(0)
    obs = _make_observation()
    obs_groups = {
        "policy": ["proprioception_noised", "mid360_points", "mid360_points_mask"],
        "critic": ["proprioception", "mapScansCritic", "privileged"],
        "teacher_basic": ["proprioception", "privileged"],
        "teacher_scan": ["mapScans"],
    }
    policy = StudentAttentionAME2(
        obs,
        obs_groups,
        num_actions=12,
        state_embedding_dim=32,
        map_embedding_dim=32,
        mha_embed_dim=32,
        mha_num_heads=4,
        mh_mita_landmarks=8,
        mh_mita_top_k=8,
        actor_hidden_dims=[32],
        critic_hidden_dims=[32],
        teacher_hidden_dims=[32],
    )

    action = policy.act(obs)
    value = policy.evaluate(obs)
    teacher_action = policy.evaluate_teacher(obs)
    student_embedding = policy.get_student_map_embedding(obs)
    teacher_embedding = policy.get_teacher_map_embedding(obs)
    assert action.shape == (2, 12)
    assert value.shape == (2, 1)
    assert teacher_action.shape == (2, 12)
    assert student_embedding.shape == (2, 32)
    assert teacher_embedding.shape == (2, 32)
    assert not policy.loaded_teacher

    resumed = policy.load_state_dict(policy.teacher.state_dict())
    assert resumed is False
    assert policy.loaded_teacher


def test_attention_distillation_update():
    torch.manual_seed(1)
    obs = _make_observation()
    obs_groups = {
        "policy": ["proprioception_noised", "mid360_points", "mid360_points_mask"],
        "critic": ["proprioception", "mapScansCritic", "privileged"],
        "teacher_basic": ["proprioception", "privileged"],
        "teacher_scan": ["mapScans"],
    }
    policy = StudentAttentionAME2(
        obs,
        obs_groups,
        num_actions=12,
        state_embedding_dim=32,
        map_embedding_dim=32,
        mha_embed_dim=32,
        mha_num_heads=4,
        mh_mita_landmarks=8,
        mh_mita_top_k=8,
        actor_hidden_dims=[32],
        critic_hidden_dims=[32],
        teacher_hidden_dims=[32],
    )
    policy.load_state_dict(policy.teacher.state_dict())
    algorithm = AttentionDistillation(
        policy,
        num_learning_epochs=1,
        num_mini_batches=2,
        learning_rate=1e-3,
        device="cpu",
    )
    algorithm.init_storage("attention_distillation", obs.batch_size[0], 4, obs, [12])

    for _ in range(4):
        transition = algorithm.transition
        transition.observations = obs.clone()
        transition.actions = torch.randn(2, 12)
        transition.student_actions = transition.actions.clone()
        transition.privileged_actions = torch.randn(2, 12)
        transition.rewards = torch.randn(2, 1)
        transition.dones = torch.zeros(2, 1, dtype=torch.long)
        transition.teacher_drive_mask = torch.zeros(2, 1, dtype=torch.bool)
        transition.action_error_norm = torch.zeros(2, 1)
        transition.terrain_level = torch.zeros(2, 1)
        transition.values = torch.randn(2, 1)
        transition.actions_log_prob = torch.randn(2, 1)
        transition.action_mean = transition.actions.clone()
        transition.action_sigma = torch.ones(2, 12)
        algorithm.storage.add_transitions(transition)
        algorithm.transition = type(algorithm.transition)()

    algorithm.compute_returns(obs)
    loss_dict = algorithm.update()
    assert "action_distillation" in loss_dict
    assert "embedding_alignment" in loss_dict
    assert all(torch.isfinite(torch.tensor(value)) for value in loss_dict.values())

