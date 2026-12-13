# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration classes for the AME-2 + MH-MiTA attention pipeline."""

from __future__ import annotations

from dataclasses import MISSING

from isaaclab.utils import configclass

from .rl_cfg_attention import RslRlBaseRunnerCfgAttention, RslRlPpoAlgorithmCfgAttention


@configclass
class RslRlPpoActorCriticAttentionAME2Cfg:
    """Policy configuration for the AME-2 teacher actor-critic."""

    class_name: str = "ActorCriticAttentionAME2"

    init_noise_std: float = MISSING
    basic_obs_normalization: bool = False
    scan_obs_normalization: bool = False
    critic_obs_normalization: bool = False
    actor_hidden_dims: list[int] = MISSING
    critic_hidden_dims: list[int] = MISSING
    activation: str = "elu"
    map_obs_group: str = "mapScans"
    scan_size_x: int = 17
    scan_size_y: int = 11
    scan_channels: int = 3
    state_embedding_dim: int = 64
    map_embedding_dim: int = 64
    mha_embed_dim: int = 64
    slot_num_heads: int = 8
    slot_num_slots: int = 16
    slot_top_k: int = 8
    slot_routed_slots: int = 1
    slot_layers: int = 1
    slot_dropout: float = 0.05
    terrain_positional_dim: int = 16
    terrain_cnn_channels: tuple[int, ...] = (8, 48)
    terrain_kernel_size: int = 5
    terrain_use_fusion: bool = False


@configclass
class RslRlOnPolicyRunnerCfgAttentionAME2(RslRlBaseRunnerCfgAttention):
    """On-policy runner configuration for the AME-2 teacher."""

    class_name: str = "OnPolicyRunnerAttention"
    policy: RslRlPpoActorCriticAttentionAME2Cfg = MISSING
    algorithm: RslRlPpoAlgorithmCfgAttention = MISSING


@configclass
class RslRlAttentionDistillationPolicyCfg:
    """Policy configuration for the deployable AME-2 student."""

    class_name: str = "StudentAttentionAME2"

    init_noise_std: float = MISSING
    depth_obs_group: str = "mid360_depth_image"
    teacher_scan_group: str = "mapScans"
    proprio_obs_group: str = "proprioception_noised"
    scan_size_x: int = 17
    scan_size_y: int = 11
    scan_channels: int = 3
    state_embedding_dim: int = 64
    map_embedding_dim: int = 64
    mha_embed_dim: int = 64
    slot_num_heads: int = 8
    slot_num_slots: int = 16
    slot_top_k: int = 8
    slot_routed_slots: int = 1
    slot_layers: int = 1
    slot_dropout: float = 0.05
    terrain_positional_dim: int = 16
    terrain_cnn_channels: tuple[int, ...] = (8, 48)
    terrain_kernel_size: int = 5
    terrain_use_fusion: bool = False
    history_length: int = 20
    command_dim: int = 3
    lsio_conv_channels: int = 16
    lsio_kernel_size: int = 5
    lsio_long_dim: int = 64
    lsio_short_dim: int = 60
    completion_in_channels: int = 4
    completion_image_h: int = 32
    completion_image_w: int = 180
    completion_encoder_channels: tuple[int, ...] = (32, 64, 128)
    completion_bottleneck_dim: int = 128
    completion_coord_dim: int = 16
    completion_state_cond_dim: int = 32
    completion_conf_floor: float = 0.05
    actor_hidden_dims: list[int] = MISSING
    critic_hidden_dims: list[int] = MISSING
    teacher_hidden_dims: list[int] = MISSING
    activation: str = "elu"


@configclass
class RslRlAttentionDistillationAlgorithmCfg:
    """Algorithm configuration for PPO + action + embedding distillation."""

    class_name: str = "AttentionDistillation"

    num_learning_epochs: int = MISSING
    num_mini_batches: int = MISSING
    clip_param: float = 0.2
    gamma: float = 0.99
    lam: float = 0.95
    value_loss_coef: float = 1.0
    entropy_coef: float = 0.01
    learning_rate: float = MISSING
    max_grad_norm: float = 1.0
    use_clipped_value_loss: bool = True
    schedule: str = "adaptive"
    desired_kl: float = 0.01
    action_distill_weight: float = 1.0
    state_align_weight: float = 0.5
    embed_distill_weight: float = 1.0
    loss_type: str = "mse"
    optimizer: str = "adam"
    completion_grid_weight: float = 1.0
    completion_body_weight: float = 0.1
    completion_conf_weight: float = 0.5
    completion_conf_error_margin: float = 0.1
    completion_switch_warmup_iters: int = 500
    completion_switch_threshold: float = 0.05
    completion_switch_ema_decay: float = 0.99
    completion_switch_min_hold_iters: int = 100
    teacher_scan_group: str = "mapScans"
    body_label_group: str = "mid360_body_label"


@configclass
class RslRlAttentionDistillationRunnerCfg(RslRlBaseRunnerCfgAttention):
    """Runner configuration for Stage4 AME-2 student distillation."""

    class_name: str = "AttentionDistillationRunner"
    policy: RslRlAttentionDistillationPolicyCfg = MISSING
    algorithm: RslRlAttentionDistillationAlgorithmCfg = MISSING
    required_teacher_stage: str = "stage3"
    teacher_experiment_name: str | None = None

