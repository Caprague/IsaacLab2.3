# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from tensordict import TensorDict

from rsl_rl.algorithms import AttentionDistillation
from rsl_rl.modules import StudentAttentionAME2


def _make_observation(num_envs: int = 2) -> TensorDict:
    return TensorDict(
        {
            "proprioception_noised": torch.randn(num_envs, 10, 45),
            "mid360_depth": torch.cat((torch.rand(num_envs, 32 * 180), torch.rand(num_envs, 1)), dim=-1),
            "proprioception": torch.randn(num_envs, 135),
            "privileged": torch.randn(num_envs, 30),
            "mapScans": torch.randn(num_envs, 17 * 11 * 3),
            "mapScansCritic": torch.randn(num_envs, 17 * 11),
        },
        batch_size=[num_envs],
    )


def _make_policy(obs: TensorDict) -> StudentAttentionAME2:
    obs_groups = {
        "policy": ["proprioception_noised", "mid360_depth"],
        "critic": ["proprioception", "mapScansCritic", "privileged"],
        "teacher_basic": ["proprioception"],
        "teacher_scan": ["mapScans"],
    }
    return StudentAttentionAME2(
        obs,
        obs_groups,
        num_actions=12,
        state_embedding_dim=64,
        map_embedding_dim=64,
        mha_embed_dim=64,
        slot_num_heads=4,
        slot_num_slots=4,
        slot_top_k=8,
        actor_hidden_dims=[32],
        critic_hidden_dims=[32],
        teacher_hidden_dims=[32],
    )


def test_student_attention_forward_and_teacher_load() -> None:
    torch.manual_seed(0)
    obs = _make_observation()
    policy = _make_policy(obs)

    action = policy.act(obs)
    value = policy.evaluate(obs)
    teacher_action = policy.evaluate_teacher(obs)
    student_embedding = policy.get_student_map_embedding(obs)
    teacher_embedding = policy.get_teacher_map_embedding(obs)
    assert action.shape == (2, 12)
    assert value.shape == (2, 1)
    assert teacher_action.shape == (2, 12)
    assert student_embedding.shape == (2, 64)
    assert teacher_embedding.shape == (2, 64)
    assert policy.get_student_terrain_tokens(obs).shape == (2, 17 * 11, 64)
    assert policy.get_teacher_terrain_tokens(obs).shape == (2, 17 * 11, 64)
    assert not policy.loaded_teacher

    resumed = policy.load_state_dict(policy.teacher.state_dict())
    assert resumed is False
    assert policy.loaded_teacher


def test_attention_distillation_update() -> None:
    torch.manual_seed(1)
    obs = _make_observation()
    policy = _make_policy(obs)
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
    assert "state_alignment" in loss_dict
    assert "embedding_alignment" in loss_dict
    assert "terrain_token_alignment" in loss_dict
    assert all(torch.isfinite(torch.tensor(value)) for value in loss_dict.values())


def test_optimizer_scope_and_teacher_restore() -> None:
    torch.manual_seed(2)
    obs = _make_observation()
    policy = _make_policy(obs)
    algorithm = AttentionDistillation(policy, learning_rate=1e-3, device="cpu")

    optimizer_ids = {id(parameter) for group in algorithm.optimizer.param_groups for parameter in group["params"]}
    names_in_optimizer = [name for name, parameter in policy.named_parameters() if id(parameter) in optimizer_ids]
    assert any(name.startswith("student_depth_encoder.") for name in names_in_optimizer)
    assert any(name.startswith("student_terrain_predictor.") for name in names_in_optimizer)
    assert not any(name.startswith("teacher.") for name in names_in_optimizer)

    # A student-style checkpoint contains both student_* and teacher.* keys.  Loading
    # it must restore the frozen teacher as well as the student modules.
    state = {key: value.clone() for key, value in policy.state_dict().items()}
    teacher_before = sum(parameter.sum() for parameter in policy.teacher.parameters())
    with torch.no_grad():
        for parameter in policy.teacher.parameters():
            parameter.add_(1.0)
    assert policy.load_state_dict(state) is True
    teacher_after = sum(parameter.sum() for parameter in policy.teacher.parameters())
    assert torch.allclose(teacher_after, teacher_before)
