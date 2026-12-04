# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import MISSING
from typing import Literal

from isaaclab.utils import configclass

from .rl_cfg import RslRlBaseRunnerCfg

#########################
# Policy configurations #
#########################


@configclass
class RslRlDistillationStudentTeacherCfg:
    """Configuration for the distillation student-teacher networks."""

    class_name: str = "StudentTeacher"
    """The policy class name. Default is StudentTeacher."""

    init_noise_std: float = MISSING
    """The initial noise standard deviation for the student policy."""

    noise_std_type: Literal["scalar", "log"] = "scalar"
    """The type of noise standard deviation for the policy. Default is scalar."""

    student_obs_normalization: bool = MISSING
    """Whether to normalize the observation for the student network."""

    teacher_obs_normalization: bool = MISSING
    """Whether to normalize the observation for the teacher network."""

    student_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the student network."""

    teacher_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the teacher network."""

    activation: str = MISSING
    """The activation function for the student and teacher networks."""


@configclass
class RslRlDistillationStudentTeacherRecurrentCfg(RslRlDistillationStudentTeacherCfg):
    """Configuration for the distillation student-teacher recurrent networks."""

    class_name: str = "StudentTeacherRecurrent"
    """The policy class name. Default is StudentTeacherRecurrent."""

    rnn_type: str = MISSING
    """The type of the RNN network. Either "lstm" or "gru"."""

    rnn_hidden_dim: int = MISSING
    """The hidden dimension of the RNN network."""

    rnn_num_layers: int = MISSING
    """The number of layers of the RNN network."""

    teacher_recurrent: bool = MISSING
    """Whether the teacher network is recurrent too."""


@configclass
class RslRlDistillationStudentTeacherDepthImageCfg(RslRlDistillationStudentTeacherCfg):
    """Configuration for the distillation student-teacher networks with depth image encoder."""

    class_name: str = "StudentTeacherDepthImage"
    """The policy class name. Default is StudentTeacherDepthImage."""


@configclass
class RslRlDistillationStudentTeacherDepthImageRecurrentCfg(
    RslRlDistillationStudentTeacherRecurrentCfg
):
    """Configuration for distillation with depth image + GRU fusion."""

    class_name: str = "StudentTeacherDepthImageRecurrent"
    """The policy class name. Default is StudentTeacherDepthImageRecurrent."""


@configclass
class RslRlDaggerReplayCfg:
    """Configuration for recurrent DAgger trajectory replay."""

    enabled: bool = False
    """Whether to enable DAgger replay collection and training."""

    capacity_sequences: int = 1024
    """Maximum number of trajectories stored in the replay buffer."""

    keep_per_iteration: int = 128
    """Number of trajectories retained from each rollout."""

    difficult_ratio: float = 0.5
    """Fraction of retained trajectories selected by action-error and terrain priority."""

    store_dtype: Literal["float16", "float32"] = "float16"
    """Storage dtype for floating-point replay observations."""

    priority_ratio: float = 0.5
    """Fraction of sampled replay trajectories selected by priority."""

    save_replay: bool = True
    """Whether to save the replay buffer beside periodic model checkpoints."""

    load_replay: bool = True
    """Whether to restore a replay buffer when one is available."""


############################
# Algorithm configurations #
############################


@configclass
class RslRlDistillationAlgorithmCfg:
    """Configuration for the distillation algorithm."""

    class_name: str = "Distillation"
    """The algorithm class name. Default is Distillation."""

    num_learning_epochs: int = MISSING
    """The number of updates performed with each sample."""

    learning_rate: float = MISSING
    """The learning rate for the student policy."""

    gradient_length: int = MISSING
    """The number of environment steps the gradient flows back."""

    max_grad_norm: None | float = None
    """The maximum norm the gradient is clipped to."""

    optimizer: Literal["adam", "adamw", "sgd", "rmsprop"] = "adam"
    """The optimizer to use for the student policy."""

    loss_type: Literal["mse", "huber"] = "mse"
    """The loss type to use for the student policy."""


@configclass
class RslRlDistillationAlignAlgorithmCfg(RslRlDistillationAlgorithmCfg):
    """Configuration for the distillation algorithm with latent alignment."""

    class_name: str = "DistillationAlign"
    """The algorithm class name. Default is DistillationAlign."""

    align_weight_depth: float = 1.0
    """Weight of the depth/scan latent alignment loss. Default is 1.0."""

    align_weight_privilege: float = 1.0
    """Weight of the privilege latent alignment loss. Default is 1.0."""


@configclass
class RslRlDistillationDaggerAlignAlgorithmCfg(RslRlDistillationAlignAlgorithmCfg):
    """Configuration for DAgger distillation with recurrent trajectory replay."""

    class_name: str = "DistillationDaggerAlign"
    """The algorithm class name. Default is DistillationDaggerAlign."""

    replay_sequences_per_update: int = 64
    """Number of historical trajectories sampled for each update."""

    replay_priority_ratio: float = 0.5
    """Fraction of replay sequences sampled according to priority."""

    burn_in_steps: int = 10
    """Number of no-gradient recurrent warm-up steps before replay BPTT."""

    replay_loss_weight: float = 1.0
    """Loss weight applied to historical replay trajectories."""


#########################
# Runner configurations #
#########################


@configclass
class RslRlDistillationRunnerCfg(RslRlBaseRunnerCfg):
    """Configuration of the runner for distillation algorithms."""

    class_name: str = "DistillationRunner"
    """The runner class name. Default is DistillationRunner."""

    policy: RslRlDistillationStudentTeacherCfg = MISSING
    """The policy configuration."""

    algorithm: RslRlDistillationAlgorithmCfg = MISSING
    """The algorithm configuration."""

    dagger_replay: RslRlDaggerReplayCfg | None = None
    """Optional recurrent DAgger replay configuration. Defaults to disabled."""

    teacher_experiment_name: str | None = None
    """Optional experiment directory used only to load the initial teacher checkpoint."""

    teacher_driving: bool = False
    """Whether to use teacher driving for data collection (DAgger-style). Default is False."""

    teacher_driving_mode: str = "all"
    """Teacher driving mode. Default is "all".

    - ``"all"``: all environments are driven by the teacher until
      ``teacher_driving_switch_iter``, then all environments switch to the student
      (legacy behaviour).
    - ``"mixed"``: a random subset of environments (``teacher_driving_ratio``) is
      driven by the teacher throughout training, while the rest are student-driven.
    """

    teacher_driving_switch_iter: int = 0
    """The iteration number at which driving switches from teacher to student. Default is 0."""

    teacher_driving_ratio: float = 0.0
    """Fraction of environments driven by the teacher in ``"mixed"`` mode. Default is 0.0."""
