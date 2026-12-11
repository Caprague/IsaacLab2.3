# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlAttentionDistillationAlgorithmCfg,
    RslRlAttentionDistillationPolicyCfg,
    RslRlAttentionDistillationRunnerCfg,
)


@configclass
class UnitreeGo2LocoSkillDistillationRunnerCfg(RslRlAttentionDistillationRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 8001
    save_interval = 250
    experiment_name = "Go2-Loco-Attention-Walk-Mid360Depth-10Hz"
    teacher_experiment_name = "Go2-Loco-Attention-Walk-Mid360Depth-10Hz"
    required_teacher_stage = "stage3"

    obs_groups = {
        "policy": ["proprioception_noised", "mid360_points", "mid360_points_mask"],
        "critic": ["proprioception", "mapScansCritic", "privileged"],
        "teacher_basic": ["proprioception", "privileged"],
        "teacher_scan": ["mapScans"],
    }
    policy = RslRlAttentionDistillationPolicyCfg(
        init_noise_std=1.0,
        point_obs_group="mid360_points",
        point_mask_obs_group="mid360_points_mask",
        proprio_obs_group="proprioception_noised",
        point_dim=3,
        state_embedding_dim=64,
        map_embedding_dim=64,
        mha_embed_dim=64,
        slot_num_heads=8,
        slot_num_slots=16,
        slot_top_k=32,
        slot_routed_slots=1,
        slot_layers=1,
        slot_dropout=0.05,
        history_length=20,
        command_dim=3,
        lsio_conv_channels=16,
        lsio_kernel_size=5,
        lsio_long_dim=64,
        lsio_short_dim=60,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        teacher_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlAttentionDistillationAlgorithmCfg(
        num_learning_epochs=5,
        num_mini_batches=8,
        clip_param=0.2,
        gamma=0.99,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.005,
        learning_rate=1.0e-4,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule="adaptive",
        desired_kl=0.01,
        action_distill_weight=1.0,
        embed_distill_weight=1.0,
        loss_type="mse",
        optimizer="adam",
    )

