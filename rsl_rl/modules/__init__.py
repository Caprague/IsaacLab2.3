# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Definitions for neural-network components for RL-agents."""

from .actor_critic import ActorCritic
from .actor_critic_scan import ActorCriticScan
from .actor_critic_recurrent import ActorCriticRecurrent
from .actor_critic_depth_image import ActorCriticDepthImage
from .rnd import RandomNetworkDistillation, resolve_rnd_config
from .student_teacher import StudentTeacher
from .student_teacher_recurrent import StudentTeacherRecurrent
from .student_teacher_depth_image import StudentTeacherDepthImage
from .student_teacher_depth_image_recurrent import StudentTeacherDepthImageRecurrent
from .symmetry import resolve_symmetry_config

from .actor_critic_attention import ActorCriticAttention
from .actor_critic_attention_mid360 import ActorCriticAttentionAME2
from .student_attention_mid360 import StudentAttentionAME2

__all__ = [
    "ActorCritic",
    "ActorCriticScan",
    "ActorCriticRecurrent",
    "ActorCriticDepthImage",
    "ActorCriticAttention",
    "ActorCriticAttentionAME2",
    "StudentAttentionAME2",
    "RandomNetworkDistillation",
    "StudentTeacher",
    "StudentTeacherRecurrent",
    "StudentTeacherDepthImage",
    "StudentTeacherDepthImageRecurrent",
    "resolve_rnd_config",
    "resolve_symmetry_config",
]
