# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticScanCfg,
    RslRlPpoAlgorithmCfg,
    RslRlSymmetryCfg,
)

from isaaclab_tasks.manager_based.locomotion.velocity.mdp.symmetry import go2_mid360_teacher_walk


@configclass
class UnitreeGo2LocoSkillPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 32
    max_iterations: int = 10
    save_interval = 250
    experiment_name = "Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU"

    env_stage = "stage1"        # stage1 or stage2

    def __post_init__(self):
        if self.env_stage == "stage1":
            self.max_iterations = 6001
        elif self.env_stage == "stage2":
            self.max_iterations = 4001
        elif self.env_stage == "stage3":
            raise ValueError(
                "stage3 is the student distillation phase. Use <--agent rsl_rl_distillation_cfg_entry_point>."
            )
        else:
            raise ValueError(f"Unknown stage: {self.env_stage}, choose from: stage1, stage2")

    obs_groups = {
        "policy": ["proprioception", "mapScans", "privileged"],
        "critic": ["proprioception", "mapScans", "privileged"],
    }
    policy = RslRlPpoActorCriticScanCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        noise_std_type="scalar",
        scan_obs_group="mapScans",
        scan_latent_dim=32,
        privilege_obs_group="privileged",
        privilege_latent_dim=32,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        rnd_cfg=None,
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=True,
            data_augmentation_func=go2_mid360_teacher_walk.compute_symmetric_states,
            use_mirror_loss=True,
            mirror_loss_coeff=0.1,
        ),
    )


@configclass
class UnitreeGo2LocoSkillPPOStage2RunnerCfg(UnitreeGo2LocoSkillPPORunnerCfg):
    """Stage2 omnidirectional teacher PPO configuration."""

    env_stage: str = "stage2"
