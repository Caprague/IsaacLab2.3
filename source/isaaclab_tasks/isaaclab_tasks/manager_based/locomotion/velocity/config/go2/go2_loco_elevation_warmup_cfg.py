# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment configuration for the elevation warm-up pipeline.

Reuses the Stage3 GRU student environment (frozen-locomotion data collection)
including the simplified Mid360 grid lidar, the privileged 17x11 height scanner
and the noisy proprioceptive history.
"""

from isaaclab.utils import configclass

from .go2_loco_skill_walk_mid360_depth_10hz_gru_cfg import (
    Go2LocomotionSkillEnvCfg_Stage3Student,
)


@configclass
class Go2ElevationWarmupEnvCfg(Go2LocomotionSkillEnvCfg_Stage3Student):
    """Elevation warm-up environment: frozen GRU locomotion + elevation GT."""
