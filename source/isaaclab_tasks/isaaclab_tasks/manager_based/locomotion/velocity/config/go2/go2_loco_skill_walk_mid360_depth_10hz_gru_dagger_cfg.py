# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stage4 environment configuration for the Go2 GRU DAgger distillation pipeline."""

from isaaclab.utils import configclass

from .go2_loco_skill_walk_mid360_depth_10hz_gru_cfg import (
    Go2LocomotionSkillEnvCfg as _Go2LocomotionSkillEnvCfg,
)
from .go2_loco_skill_walk_mid360_depth_10hz_gru_cfg import (
    Go2LocomotionSkillEnvCfg_Play as _Go2LocomotionSkillEnvCfg_Play,
)


@configclass
class Go2LocomotionSkillDaggerEnvCfg(_Go2LocomotionSkillEnvCfg):
    """DAgger training environment with Stage4 initialized before Hydra overrides.

    The generic GRU task defaults to Stage1 and expects ``env.stage=stage4`` to be
    applied by Hydra. The current config pipeline applies that override after
    construction without rerunning ``__post_init__()``, so the Stage4 observation
    groups are never created. This task owns Stage4 as its default value and
    therefore runs the Stage4 initialization deterministically.
    """

    stage: str = "stage4"


@configclass
class Go2LocomotionSkillDaggerEnvCfg_Play(_Go2LocomotionSkillEnvCfg_Play):
    """Play configuration for the DAgger student policy."""

    pass
