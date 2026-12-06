# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlDaggerReplayCfg,
    RslRlDistillationDaggerAlignAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlDistillationStudentTeacherDepthImageRecurrentCfg,
)


@configclass
class UnitreeGo2LocoSkillDaggerDistillationRunnerCfg(RslRlDistillationRunnerCfg):
    """DAgger student distillation for the Go2 Mid360 depth GRU task."""

    required_teacher_stage: str = "stage2"

    experiment_name = "Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-DAgger"
    teacher_experiment_name = "Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU"

    # Keep the live-training profile aligned with standard Stage3 distillation.
    num_steps_per_env = 120
    max_iterations = 8001
    teacher_driving = False
    dagger_replay = RslRlDaggerReplayCfg(
        enabled=True,
        capacity_sequences=256,
        keep_per_iteration=32,
        difficult_ratio=0.5,
        store_dtype="float16",
        priority_ratio=0.5,
        save_replay=True,
        load_replay=True,
    )
    save_interval = 250
    obs_groups = {
        "policy": ["proprioception_noised", "mid360_depth"],
        "teacher": ["proprioception", "mapScans", "privileged"],
    }
    policy = RslRlDistillationStudentTeacherDepthImageRecurrentCfg(
        init_noise_std=0.05,
        noise_std_type="scalar",
        student_obs_normalization=False,
        teacher_obs_normalization=False,
        student_hidden_dims=[512, 256, 128],
        teacher_hidden_dims=[512, 256, 128],
        activation="elu",
        rnn_type="gru",
        rnn_hidden_dim=256,
        rnn_num_layers=1,
        teacher_recurrent=False,
    )
    algorithm = RslRlDistillationDaggerAlignAlgorithmCfg(
        num_learning_epochs=2,
        learning_rate=1.0e-3,
        gradient_length=10,
        optimizer="adam",
        loss_type="mse",
        align_weight_depth=1.0,
        align_weight_privilege=1.0,
        replay_sequences_per_update=32,
        replay_priority_ratio=0.5,
        burn_in_steps=16,
        replay_loss_weight=1.0,
    )
