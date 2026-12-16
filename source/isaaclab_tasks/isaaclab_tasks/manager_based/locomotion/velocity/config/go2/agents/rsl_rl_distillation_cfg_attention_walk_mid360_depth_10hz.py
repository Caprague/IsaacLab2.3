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
    num_steps_per_env = 48
    max_iterations = 8001
    save_interval = 250
    experiment_name = "Go2-Loco-Attention-Walk-Mid360Depth-10Hz"
    teacher_experiment_name = "Go2-Loco-Attention-Walk"
    required_teacher_stage = "stage3"

    obs_groups = {
        "policy": ["proprioception_noised", "mid360_depth_raw"],
        "critic": ["proprioception", "mapScansCritic", "privileged"],
        "teacher_basic": ["proprioception"],
        "teacher_scan": ["mapScans"],
    }
    policy = RslRlAttentionDistillationPolicyCfg(
        init_noise_std=1.0,
        depth_obs_group="mid360_depth_raw",
        teacher_scan_group="mapScans",
        proprio_obs_group="proprioception_noised",
        scan_size_x=17,
        scan_size_y=11,
        scan_channels=3,
        state_embedding_dim=64,
        map_embedding_dim=64,
        mha_embed_dim=64,
        slot_num_heads=8,
        slot_dropout=0.05,
        history_length=10,
        command_dim=3,
        action_dim=12,
        depth_height=32,
        depth_width=180,
        depth_channels=1,
        grid_size=30,
        grid_resolution=0.1,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        teacher_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlAttentionDistillationAlgorithmCfg(
        num_learning_epochs=3,
        num_mini_batches=32,
        clip_param=0.2,
        gamma=0.99,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.005,
        learning_rate=5.0e-4,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule="adaptive",
        desired_kl=0.01,
        action_distill_weight=1.0,
        state_align_weight=0.5,
        embed_distill_weight=1.0,
        elevation_mse_weight=0.05,
        loss_type="mse",
        optimizer="adam",
    )

