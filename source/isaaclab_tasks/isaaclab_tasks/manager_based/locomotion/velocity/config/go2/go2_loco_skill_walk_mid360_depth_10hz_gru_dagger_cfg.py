# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stage3 environment configuration for the Go2 GRU DAgger distillation pipeline."""

from isaaclab.utils import configclass

from .go2_loco_skill_walk_mid360_depth_10hz_gru_cfg import (
    Go2LocomotionSkillEnvCfg_Play as _Go2LocomotionSkillEnvCfg_Play,
)
from .go2_loco_skill_walk_mid360_depth_10hz_gru_cfg import (
    Go2LocomotionSkillEnvCfg_Stage3Student as _Go2LocomotionSkillEnvCfg_Stage3Student,
)


@configclass
class Go2LocomotionSkillDaggerEnvCfg(_Go2LocomotionSkillEnvCfg_Stage3Student):
    """DAgger training environment initialized for the Stage3 student.

    The dedicated Stage3 config ensures the student observation groups and simplified Mid360 robot are initialized
    before Hydra applies command-line overrides.
    """


@configclass
class Go2LocomotionSkillDaggerEnvCfg_Play(_Go2LocomotionSkillEnvCfg_Play):
    """Play configuration for the DAgger student policy."""

    pass
