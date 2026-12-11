# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfgAttentionAME2,
    RslRlPpoActorCriticAttentionAME2Cfg,
    RslRlPpoAlgorithmCfgAttention,
    RslRlSymmetryCfg,
)

from isaaclab_tasks.manager_based.locomotion.velocity.mdp.symmetry import go2_attention_walk


@configclass
class UnitreeGo2LocoSkillPPORunnerCfg(RslRlOnPolicyRunnerCfgAttentionAME2):
    num_steps_per_env = 24
    max_iterations: int = 14001
    save_interval = 250
    experiment_name = "Go2-Loco-Attention-Walk-Mid360Depth-10Hz"

    env_stage = "stage1"

    def __post_init__(self):
        if self.env_stage == "stage1":
            self.max_iterations = 7001
        elif self.env_stage in ("stage2", "stage3"):
            self.max_iterations = 14001
        else:
            raise ValueError(
                "env_stage must be stage1, stage2, or stage3. "
                "Stage4 uses the distillation agent configuration."
            )

    obs_groups = {
        "basic": ["proprioception", "privileged"],
        "scan": ["mapScans"],
        "critic": ["proprioception", "mapScansCritic", "privileged"],
    }
    policy = RslRlPpoActorCriticAttentionAME2Cfg(
        init_noise_std=1.0,
        basic_obs_normalization=False,
        scan_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        map_obs_group="mapScans",
        scan_size_x=17,
        scan_size_y=11,
        scan_channels=3,
        state_embedding_dim=64,
        map_embedding_dim=64,
        mha_embed_dim=64,
        slot_num_heads=8,
        slot_num_slots=8,
        slot_top_k=32,
        slot_routed_slots=1,
        slot_layers=1,
        slot_dropout=0.05,
        terrain_positional_dim=16,
        terrain_cnn_channels=(8, 48),
        terrain_kernel_size=5,
        terrain_use_fusion=False,
    )
    algorithm = RslRlPpoAlgorithmCfgAttention(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=8,
        learning_rate=1.0e-5,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        rnd_cfg=None,
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=True,
            for_critic_only=True,
            data_augmentation_func=go2_attention_walk.compute_symmetric_states,
        ),
    )

