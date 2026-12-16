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

from isaaclab.envs import mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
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

        # Raw metric depth for the elevation front-end.
        #
        # The inherited ``mid360_depth`` group belongs to the frozen GRU policy and
        # stores ``2 * log(1+10r) / log(1+25) * 2.5`` (log-range compression then a
        # x2 scaling). That is a perfectly good *policy feature*, but the elevation
        # front-end feeds it into ``RayProjection`` as if it were metres, so the
        # ray endpoints land several times too far away (0.4 m reads as ~2.47).
        # Two further losses come on top: returns beyond ``max_range_m=2.5`` are
        # zeroed, and ``fill_invalid`` interpolates neighbours in the compressed
        # domain. De-compressing analytically is therefore both fragile and lossy.
        # The elevation pipeline reads this un-compressed copy (metres, ``log_k=0``)
        # while the frozen policy keeps consuming the original term untouched.
        self.observations.mid360_depth_raw = _make_raw_depth_group()


def _make_raw_depth_group() -> ObsGroup:
    """Un-compressed Mid360 depth (metres) + frame age, 5761 dims."""

    @configclass
    class Mid360DepthRaw(ObsGroup):
        depth_scan = ObsTerm(
            func=mdp.mid360_grid_depth_image,
            params={
                "sensor_cfg": SceneEntityCfg("head_mid360_scanner"),
                "width": 180,
                "height": 32,
                "min_range_m": 0.06,
                "max_range_m": 10.0,
                "log_k": 0.0,
                "dropout_prob": 0.0,
                "fill_invalid": True,
            },
            scale=1.0,
            clip=(0.0, 10.0),
        )
        depth_image_age = ObsTerm(
            func=mdp.depth_image_age,
            params={"sensor_cfg": SceneEntityCfg("head_mid360_scanner"), "max_age": 5},
            scale=5.0,
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 1

    return Mid360DepthRaw()
