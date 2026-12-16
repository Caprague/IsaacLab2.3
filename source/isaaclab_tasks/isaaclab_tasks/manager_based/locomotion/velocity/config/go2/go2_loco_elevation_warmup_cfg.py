# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment configuration for the elevation warm-up pipeline.

Reuses the Stage3 GRU student environment (frozen-locomotion data collection)
including the simplified Mid360 grid lidar, the privileged 17x11 height scanner
and the noisy proprioceptive history.

Additionally a wide-coverage height scanner (``height_scanner_full``) is added so
the elevation completion network can be supervised over the *entire* 30x30
prediction grid (3m x 3m) instead of only the central 17x11 window.
"""

from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass

from .go2_loco_skill_walk_mid360_depth_10hz_gru_cfg import (
    Go2LocomotionSkillEnvCfg_Stage3Student,
)


@configclass
class Go2ElevationWarmupEnvCfg(Go2LocomotionSkillEnvCfg_Stage3Student):
    """Elevation warm-up environment: frozen GRU locomotion + elevation GT."""

    def __post_init__(self):
        super().__post_init__()
        # Wide-coverage elevation GT: 3m x 3m @ 0.1m -> 30x30 points whose cell
        # centers (-1.45 .. +1.45) match RayProjection's 30x30 grid exactly.
        # Kept separate from the 17x11 ``height_scanner`` so the frozen GRU
        # policy / teacher observation shapes are untouched.
        self.scene.height_scanner_full = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
            max_distance=100.0,
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(2.9, 2.9)),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
        )
