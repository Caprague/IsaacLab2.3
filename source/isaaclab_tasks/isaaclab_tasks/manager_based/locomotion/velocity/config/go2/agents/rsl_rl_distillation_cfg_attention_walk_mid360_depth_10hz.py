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
    print_interval = 1
    save_interval = 250
    experiment_name = "Go2-Loco-Attention-Walk-Mid360Depth-10Hz"
    teacher_experiment_name = "Go2-Loco-Attention-Walk-Mid360Depth-10Hz"
    required_teacher_stage = "stage3"

    obs_groups = {
        "policy": ["proprioception_noised", "mid360_depth_image"],
        "critic": ["proprioception", "mapScansCritic", "privileged"],
        "teacher_basic": ["proprioception"],
        "teacher_scan": ["mapScans"],
        "student_aux": ["mid360_body_label"],
    }
    policy = RslRlAttentionDistillationPolicyCfg(
        init_noise_std=1.0,
        depth_obs_group="mid360_depth_image",
        teacher_scan_group="mapScans",
        proprio_obs_group="proprioception_noised",
        scan_size_x=17,
        scan_size_y=11,
        scan_channels=3,
        state_embedding_dim=64,
        map_embedding_dim=64,
        mha_embed_dim=64,
        slot_num_heads=8,
        slot_num_slots=8,
        slot_top_k=8,
        slot_routed_slots=1,
        slot_layers=1,
        slot_dropout=0.05,
        terrain_positional_dim=16,
        terrain_cnn_channels=(8, 48),
        terrain_kernel_size=5,
        terrain_use_fusion=False,
        history_length=10,
        command_dim=3,
        lsio_conv_channels=16,
        lsio_kernel_size=5,
        lsio_long_dim=64,
        lsio_short_dim=60,
        completion_in_channels=4,
        completion_image_h=32,
        completion_image_w=180,
        completion_encoder_channels=(16, 32, 64),
        completion_bottleneck_dim=64,
        completion_coord_dim=16,
        completion_state_cond_dim=32,
        completion_conf_floor=0.05,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        teacher_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlAttentionDistillationAlgorithmCfg(
        num_learning_epochs=5,
        num_mini_batches=16,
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
        state_align_weight=0.5,
        embed_distill_weight=1.0,
        loss_type="mse",
        optimizer="adam",
        completion_grid_weight=1.0,
        completion_body_weight=0.1,
        completion_conf_weight=0.5,
        completion_conf_error_margin=0.1,
        completion_switch_warmup_iters=500,
        completion_switch_threshold=0.05,
        completion_switch_ema_decay=0.99,
        completion_switch_min_hold_iters=100,
        teacher_scan_group="mapScans",
        body_label_group="mid360_body_label",
    )

