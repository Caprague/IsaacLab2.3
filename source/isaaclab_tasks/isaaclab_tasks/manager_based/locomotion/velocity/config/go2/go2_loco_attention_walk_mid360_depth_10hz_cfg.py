# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Self-contained Go2 Mid360 attention environment configuration."""

from __future__ import annotations

import math

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.markers.config import RAY_CASTER_ATTENTION_MARKER_CFG
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import (
    ContactSensorCfg,
    ImuCfg,
    patterns,
    RayCasterCfg,
    RayCasterColorCfg,
    RayCasterLidarCfg,
)
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.terrains.config.rough import ATTENTION_WALK_TERRAINS_S1_CFG, ATTENTION_WALK_TERRAINS_S2_CFG
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab.utils.noise import NoiseModelWithAdditiveBiasCfg

from isaaclab_assets.robots.unitree import UNITREE_GO2_MID360_CFG

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp


def _mid360_ray_points(env, sensor_cfg: SceneEntityCfg):
    """Return raw Mid360 ray hits in the robot base frame."""
    return env.scene.sensors[sensor_cfg.name].data.ray_hits_b


def _mid360_ray_points_mask(env, sensor_cfg: SceneEntityCfg):
    """Return the valid mask for Mid360 ray hits."""
    return env.scene.sensors[sensor_cfg.name].data.ray_hits_mask


def _mid360_depth_image_4ch(env, sensor_cfg: SceneEntityCfg):
    """Build a structured 4-channel Mid360 depth image in base frame."""
    sensor = env.scene.sensors[sensor_cfg.name]
    num_envs = env.num_envs
    width = sensor.cfg.pattern_cfg.width
    height = sensor.cfg.pattern_cfg.height

    points_b = sensor.data.ray_hits_b
    mask = sensor.data.ray_hits_mask
    points = points_b.view(num_envs, width, height, 3).transpose(1, 2)
    valid = mask.view(num_envs, width, height).transpose(1, 2).unsqueeze(-1)
    # Missed rays carry NaN coordinates in ``ray_hits_b``; replace them with 0
    # before feeding the CNN.  ``clamp`` alone keeps NaN, which would poison the
    # whole completion feature map (and later trigger a BCE device-side assert).
    points = torch.nan_to_num(points / sensor.cfg.max_distance, nan=0.0).clamp(-1.0, 1.0)
    return torch.cat((points, valid.float()), dim=-1)


def _mid360_body_mask_label(env, sensor_cfg: SceneEntityCfg):
    """Return a per-pixel self-occlusion label ``[B, 32, 180]``."""
    sensor = env.scene.sensors[sensor_cfg.name]
    num_envs = env.num_envs
    width = sensor.cfg.pattern_cfg.width
    height = sensor.cfg.pattern_cfg.height

    mesh_ids = sensor.data.ray_mesh_ids
    mask = sensor.data.ray_hits_mask
    body = (mesh_ids != 0) & mask
    return body.view(num_envs, width, height).transpose(1, 2).float()


@configclass
class Mid360SceneCfg(InteractiveSceneCfg):
    """Scene with terrain, a repaired Mid360 Go2, and Mid360 sensors."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=ATTENTION_WALK_TERRAINS_S2_CFG,
        max_init_terrain_level=5,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = UNITREE_GO2_MID360_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    base_imu = ImuCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=ImuCfg.OffsetCfg(pos=(-0.02557, 0.0, 0.04232)),
        debug_vis=False,
    )
    base_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        max_distance=100.0,
        ray_alignment="yaw",
        pattern_cfg=patterns.SingleRayPatternCfg(direction=(0.0, 0.0, -1.0)),
        debug_vis=True,
        mesh_prim_paths=["/World/ground"],
    )
    FL_foot_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/FL_foot",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        max_distance=100.0,
        ray_alignment="yaw",
        pattern_cfg=patterns.SingleRayPatternCfg(direction=(0.0, 0.0, -1.0)),
        debug_vis=True,
        mesh_prim_paths=["/World/ground"],
    )
    FR_foot_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/FR_foot",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        max_distance=100.0,
        ray_alignment="yaw",
        pattern_cfg=patterns.SingleRayPatternCfg(direction=(0.0, 0.0, -1.0)),
        debug_vis=True,
        mesh_prim_paths=["/World/ground"],
    )
    RL_foot_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/RL_foot",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        max_distance=100.0,
        ray_alignment="yaw",
        pattern_cfg=patterns.SingleRayPatternCfg(direction=(0.0, 0.0, -1.0)),
        debug_vis=True,
        mesh_prim_paths=["/World/ground"],
    )
    RR_foot_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/RR_foot",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        max_distance=100.0,
        ray_alignment="yaw",
        pattern_cfg=patterns.SingleRayPatternCfg(direction=(0.0, 0.0, -1.0)),
        debug_vis=True,
        mesh_prim_paths=["/World/ground"],
    )
    base_map_scanner = RayCasterColorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterColorCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        max_distance=100.0,
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(1.6, 1.0)),
        debug_vis=True,
        mesh_prim_paths=["/World/ground"],
    )
    FL_foot_edge_detecter = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/FL_foot",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        max_distance=100.0,
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.035, size=(0.07, 0.07)),
        debug_vis=True,
        mesh_prim_paths=["/World/ground"],
    )
    FR_foot_edge_detecter = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/FR_foot",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        max_distance=100.0,
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.035, size=(0.07, 0.07)),
        debug_vis=True,
        mesh_prim_paths=["/World/ground"],
    )
    RL_foot_edge_detecter = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/RL_foot",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        max_distance=100.0,
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.035, size=(0.07, 0.07)),
        debug_vis=True,
        mesh_prim_paths=["/World/ground"],
    )
    RR_foot_edge_detecter = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/RR_foot",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        max_distance=100.0,
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.035, size=(0.07, 0.07)),
        debug_vis=True,
        mesh_prim_paths=["/World/ground"],
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )
    head_mid360_scanner: RayCasterLidarCfg | None = None


@configclass
class Mid360CommandsCfg:
    """Command specifications for the MDP."""

    base_velocity = mdp.UniformVelocityCommandCfgUser(
        asset_name="robot",
        resampling_time_range=(10.0, 20.0),
        rel_standing_envs=0.05,
        rel_vel_world_envs=1.0,
        heading_control_stiffness=0.5,
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfgUser.Ranges(
            lin_vel_x=(-1.0, 1.0),
            lin_vel_y=(-1.0, 1.0),
            ang_vel_z=(-0.5, 0.5),
            heading=(-0.0, 0.0),
        ),
    )


@configclass
class Mid360ActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale={
            ".*_hip_joint": 0.125,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
        },
        use_default_offset=True,
        clip={".*": (-5.0, 5.0)},
    )


@configclass
class Mid360ObservationsCfg:
    """Teacher and Stage4 student observations."""

    @configclass
    class Proprioception(ObsGroup):
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            scale=2.0,
            clip=(-5.0, 5.0),
            params={"command_name": "base_velocity"},
        )
        imu_ang_vel = ObsTerm(
            func=mdp.imu_ang_vel,
            params={"asset_cfg": SceneEntityCfg("base_imu")},
            scale=0.25,
            clip=(-100.0, 100.0),
            noise=Unoise(n_min=-0.2, n_max=0.2),
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            scale=2.0,
            clip=(-1.0, 1.0),
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            scale=2.0,
            clip=(-5.0, 5.0),
            noise=NoiseModelWithAdditiveBiasCfg(
                noise_cfg=Unoise(operation="add", n_min=-0.005, n_max=0.005),
                bias_noise_cfg=Unoise(operation="abs", n_min=-0.005, n_max=0.005),
                sample_bias_per_component=True,
            ),
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            scale=0.1,
            clip=(-100.0, 100.0),
            noise=Unoise(n_min=-1.5, n_max=1.5),
        )
        actions = ObsTerm(func=mdp.last_action, scale=2.0, clip=(-5.0, 5.0))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 3

    @configclass
    class MapScans(ObsGroup):
        height_scan_3d = ObsTerm(
            func=mdp.height_scan_3d,
            params={"sensor_cfg": SceneEntityCfg("base_map_scanner"), "offset": 0.0},
            scale=2.0,
            clip=(-1.5, 1.5),
            noise=NoiseModelWithAdditiveBiasCfg(
                noise_cfg=Unoise(operation="add", n_min=-0.015, n_max=0.015),
                bias_noise_cfg=Unoise(operation="abs", n_min=-0.01, n_max=0.01),
                sample_bias_per_component=False,
            ),
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 1

    @configclass
    class MapScansCritic(ObsGroup):
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("base_map_scanner"), "offset": 0.0},
            scale=2.0,
            clip=(-1.5, 1.5),
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 1

    @configclass
    class Privileged(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, scale=2.0, clip=(-10.0, 10.0))
        feet_distance = ObsTerm(func=mdp.feet_distance, scale=20.0, clip=(-0.5, 0.5))
        feet_contact_mask = ObsTerm(
            func=mdp.feet_contact_mask,
            scale=2.0,
            clip=(-1.0, 1.0),
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"), "threshold": 2.0},
        )
        FL_foot_height = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("FL_foot_height_scanner"), "offset": 0.0},
            scale=10.0,
            clip=(-0.0, 0.5),
        )
        FR_foot_height = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("FR_foot_height_scanner"), "offset": 0.0},
            scale=10.0,
            clip=(-0.0, 0.5),
        )
        RL_foot_height = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("RL_foot_height_scanner"), "offset": 0.0},
            scale=10.0,
            clip=(-0.0, 0.5),
        )
        RR_foot_height = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("RR_foot_height_scanner"), "offset": 0.0},
            scale=10.0,
            clip=(-0.0, 0.5),
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 3

    @configclass
    class ProprioceptionNoised(ObsGroup):
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            scale=2.0,
            clip=(-5.0, 5.0),
            params={"command_name": "base_velocity"},
        )
        imu_ang_vel = ObsTerm(
            func=mdp.imu_ang_vel,
            params={"asset_cfg": SceneEntityCfg("base_imu")},
            scale=0.25,
            clip=(-100.0, 100.0),
            noise=Unoise(n_min=-0.2, n_max=0.2),
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            scale=2.0,
            clip=(-1.0, 1.0),
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            scale=2.0,
            clip=(-5.0, 5.0),
            noise=NoiseModelWithAdditiveBiasCfg(
                noise_cfg=Unoise(operation="add", n_min=-0.005, n_max=0.005),
                bias_noise_cfg=Unoise(operation="abs", n_min=-0.005, n_max=0.005),
                sample_bias_per_component=True,
            ),
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            scale=0.1,
            clip=(-100.0, 100.0),
            noise=Unoise(n_min=-1.5, n_max=1.5),
        )
        actions = ObsTerm(func=mdp.last_action, scale=2.0, clip=(-5.0, 5.0))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 10
            self.flatten_history_dim = False

    @configclass
    class Mid360Points(ObsGroup):
        points = ObsTerm(func=_mid360_ray_points, params={"sensor_cfg": SceneEntityCfg("head_mid360_scanner")})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0

    @configclass
    class Mid360PointsMask(ObsGroup):
        mask = ObsTerm(func=_mid360_ray_points_mask, params={"sensor_cfg": SceneEntityCfg("head_mid360_scanner")})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0

    @configclass
    class Mid360DepthImage(ObsGroup):
        depth = ObsTerm(func=_mid360_depth_image_4ch, params={"sensor_cfg": SceneEntityCfg("head_mid360_scanner")})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0

    @configclass
    class Mid360BodyLabel(ObsGroup):
        body = ObsTerm(func=_mid360_body_mask_label, params={"sensor_cfg": SceneEntityCfg("head_mid360_scanner")})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0

    proprioception: Proprioception = Proprioception()
    mapScans: MapScans = MapScans()
    mapScansCritic: MapScansCritic = MapScansCritic()
    privileged: Privileged = Privileged()
    proprioception_noised: ProprioceptionNoised | None = None
    mid360_points: Mid360Points | None = None
    mid360_points_mask: Mid360PointsMask | None = None
    mid360_depth_image: Mid360DepthImage | None = None
    mid360_body_label: Mid360BodyLabel | None = None


@configclass
class Mid360EventCfg:
    """Domain-randomization events used by the four training stages."""

    physics_material: EventTerm | None = None
    root_state_random: EventTerm | None = None
    reset_joints_by_scale: EventTerm | None = None
    robot_joint_stiffness_and_damping: EventTerm | None = None
    mul_hip_mass: EventTerm | None = None
    mul_thigh_mass: EventTerm | None = None
    mul_calf_mass: EventTerm | None = None
    add_base_mass: EventTerm | None = None
    random_base_com: EventTerm | None = None
    push_jump: EventTerm | None = None


@configclass
class Mid360RewardsCfg:
    """Reward terms for the MDP."""

    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=4.0,
        params={"command_name": "base_velocity", "std": math.sqrt(1.0)},
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.5)},
    )
    gallop_gait = RewTerm(
        func=mdp.gallop_gait_v2,
        weight=1.2,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "force_threshold": 5.0,
            "sync_std": math.sqrt(0.4),
            "target_contact_duration": 0.3,
            "duration_std": math.sqrt(0.5),
        },
    )
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-100.0)
    base_height_l2 = RewTerm(
        func=mdp.base_height_to_feet_range_l1,
        weight=-3.0,
        params={"height_gap_target": 0.33, "diff_range": 0.05, "asset_cfg": SceneEntityCfg("robot", body_names="base")},
    )
    default_stand_pos = RewTerm(
        func=mdp.default_stand_pose,
        weight=-1.0,
        params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot")},
    )
    hip_pos_fb_limits = RewTerm(
        func=mdp.hip_joint_pos_fb_limits,
        weight=-1.5,
        params={"command_name": "base_velocity", "hip_limit_pos": -0.25, "asset_cfg": SceneEntityCfg("robot")},
    )
    stand_still_vel = RewTerm(func=mdp.stand_still_vel, weight=-0.025, params={"command_name": "base_velocity"})
    joint_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-2.0e-5)
    joint_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.0e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2_limit, weight=-0.005)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-0.05)
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.15,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
        },
    )
    contact_force_penalty = RewTerm(
        func=mdp.contact_forces,
        weight=-2.0e-5,
        params={"threshold": 200.0, "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
    )
    undesired_contacts_base = RewTerm(
        func=mdp.undesired_contacts,
        weight=-5.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 30.0},
    )
    undesired_contacts_thigh = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.5,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_thigh"), "threshold": 1.0},
    )
    undesired_contacts_calf = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.5,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_calf"), "threshold": 1.0},
    )
    ang_vel_x_l2 = RewTerm(func=mdp.ang_vel_x_l2, weight=-0.1)
    foot_edge = RewTerm(
        func=mdp.foot_edge_contact,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "contact_threshold": 5.0,
            "FL_foot_edge_detecter": SceneEntityCfg("FL_foot_edge_detecter"),
            "FR_foot_edge_detecter": SceneEntityCfg("FR_foot_edge_detecter"),
            "RL_foot_edge_detecter": SceneEntityCfg("RL_foot_edge_detecter"),
            "RR_foot_edge_detecter": SceneEntityCfg("RR_foot_edge_detecter"),
            "height_threshold": 0.5,
            "cnt_threshold": 1,
        },
    )
    feet_self_collision = RewTerm(func=mdp.feet_self_collision, weight=-1.0, params={"collision_distance": 0.05})
    base_acc_l2 = RewTerm(
        func=mdp.base_acc_l2,
        weight=-5e-7,
        params={"sensor_cfg": SceneEntityCfg("base_imu")},
    )
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-0.5)
    ang_vel_y_l2 = RewTerm(func=mdp.ang_vel_y_l2, weight=-0.01)


@configclass
class Mid360TerminationsCfg:
    """Termination conditions for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={"limit_angle": math.pi * 80.0 / 180.0},
    )


@configclass
class Mid360CurriculumCfg:
    """Curriculum terms for the MDP."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)


@configclass
class Go2AttentionMid360EnvCfg(ManagerBasedRLEnvCfg):
    """Attention-Mid360Depth-10Hz environment with explicit training stages."""

    stage: str = "stage1"

    scene: Mid360SceneCfg = Mid360SceneCfg(num_envs=16, env_spacing=2.5)
    observations: Mid360ObservationsCfg = Mid360ObservationsCfg()
    actions: Mid360ActionsCfg = Mid360ActionsCfg()
    commands: Mid360CommandsCfg = Mid360CommandsCfg()
    rewards: Mid360RewardsCfg = Mid360RewardsCfg()
    terminations: Mid360TerminationsCfg = Mid360TerminationsCfg()
    events: Mid360EventCfg = Mid360EventCfg()
    curriculum: Mid360CurriculumCfg = Mid360CurriculumCfg()

    def __post_init__(self):
        self.scene.robot = UNITREE_GO2_MID360_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.disable_contact_processing = True
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 20 * 2**17

        self.observations.proprioception.enable_corruption = False
        self.observations.mapScans.enable_corruption = False
        self.observations.mapScansCritic.enable_corruption = False
        self.observations.privileged.enable_corruption = False

        if self.stage == "stage1":
            self.rewards.base_acc_l2 = None
            self.rewards.flat_orientation_l2 = None
            self.rewards.ang_vel_y_l2 = None

        self.events.root_state_random = EventTerm(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-math.pi, math.pi)},
                "velocity_range": {
                    "x": (-0.25, 0.25),
                    "y": (-0.25, 0.25),
                    "z": (-0.2, 0.2),
                    "roll": (-0.3, 0.3),
                    "pitch": (-0.3, 0.3),
                    "yaw": (-0.3, 0.3),
                },
            },
        )
        self.events.reset_joints_by_scale = EventTerm(
            func=mdp.reset_joints_by_scale,
            mode="reset",
            params={"position_range": (0.7, 1.3), "velocity_range": (0.0, 0.0)},
        )

        if self.stage == "stage1":
            self._apply_stage1_config()
        elif self.stage == "stage2":
            self._apply_stage2_config()
        elif self.stage == "stage3":
            self._apply_stage3_config()
        elif self.stage == "stage4":
            self._apply_stage4_config()
        else:
            raise ValueError(f"Unknown stage: {self.stage}")

        self._set_debug_visualization(False)

        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = self.sim.dt
        if self.scene.base_imu is not None:
            self.scene.base_imu.update_period = self.sim.dt
        for scanner_name in (
            "base_height_scanner",
            "FL_foot_height_scanner",
            "FR_foot_height_scanner",
            "RL_foot_height_scanner",
            "RR_foot_height_scanner",
            "base_map_scanner",
            "FL_foot_edge_detecter",
            "FR_foot_edge_detecter",
            "RL_foot_edge_detecter",
            "RR_foot_edge_detecter",
        ):
            scanner = getattr(self.scene, scanner_name, None)
            if scanner is not None:
                scanner.update_period = self.decimation * self.sim.dt
        if self.scene.head_mid360_scanner is not None:
            self.scene.head_mid360_scanner.update_period = 20 * self.sim.dt

        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.curriculum = (
                getattr(self.curriculum, "terrain_levels", None) is not None
            )

    def _set_debug_visualization(self, enabled: bool) -> None:
        """Toggle command and ray-caster debug visualization."""
        self.commands.base_velocity.debug_vis = enabled
        for sensor_name in (
            "base_height_scanner",
            "FL_foot_height_scanner",
            "FR_foot_height_scanner",
            "RL_foot_height_scanner",
            "RR_foot_height_scanner",
            "base_map_scanner",
            "FL_foot_edge_detecter",
            "FR_foot_edge_detecter",
            "RL_foot_edge_detecter",
            "RR_foot_edge_detecter",
            "head_mid360_scanner",
        ):
            sensor = getattr(self.scene, sensor_name, None)
            if sensor is not None:
                sensor.debug_vis = enabled

    def _apply_low_speed_commands(self):
        self.commands.base_velocity.rel_vel_world_envs = 1.0
        self.commands.base_velocity.ranges = mdp.UniformVelocityCommandCfgUser.Ranges(
            lin_vel_x=(0.5, 1.0),
            lin_vel_y=(-0.3, 0.3),
            ang_vel_z=(-0.5, 0.5),
            heading=(0.0, 0.0),
        )

    def _apply_omni_commands(self):
        self.commands.base_velocity.rel_vel_world_envs = 1.0
        self.commands.base_velocity.ranges = mdp.UniformVelocityCommandCfgUser.Ranges(
            lin_vel_x=(-1.0, 1.0),
            lin_vel_y=(-1.0, 1.0),
            ang_vel_z=(-0.5, 0.5),
            heading=(0.0, 0.0),
        )

    def _apply_stage1_events(self):
        self.events.physics_material = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "static_friction_range": (0.75, 0.85),
                "dynamic_friction_range": (0.6, 0.7),
                "restitution_range": (0.0, 0.0),
                "num_buckets": 64,
            },
        )
        self.events.mul_hip_mass = None
        self.events.mul_thigh_mass = None
        self.events.mul_calf_mass = None
        self.events.add_base_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="base"),
                "mass_distribution_params": (-1.0, 1.0),
                "operation": "add",
            },
        )
        self.events.random_base_com = EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="base"),
                "com_range": {
                    "x": (-0.07, 0.03),
                    "y": (-0.02, 0.02),
                    "z": (0.0, 0.08),
                },
            },
        )
        self.events.robot_joint_stiffness_and_damping = EventTerm(
            func=mdp.randomize_actuator_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "stiffness_distribution_params": (0.85, 1.15),
                "damping_distribution_params": (0.8, 1.2),
                "operation": "scale",
                "distribution": "log_uniform",
            },
        )
        self.events.push_jump = EventTerm(
            func=mdp.push_when_still_stucked_random,
            mode="interval",
            interval_range_s=(1.0, 1.0),
            params={
                "command_name": "base_velocity",
                "stucked_counter_cnt": 3,
                "push_vel_range": {
                    "x": (1.0, 2.0),
                    "y": (0.0, 0.0),
                    "z": (1.0, 2.0),
                    "roll": (0.0, 0.0),
                    "pitch": (0.0, 0.0),
                    "yaw": (0.0, 0.0),
                },
                "lin_diff_threshold": 0.3,
                "ang_diff_threshold": 0.5,
            },
        )

    def _apply_stage23_events(self, enable_push_jump: bool):
        self.events.physics_material = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "static_friction_range": (0.7, 0.9),
                "dynamic_friction_range": (0.6, 0.8),
                "restitution_range": (0.0, 0.0),
                "num_buckets": 64,
            },
        )
        self.events.mul_hip_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_hip"),
                "mass_distribution_params": (0.9, 1.1),
                "operation": "scale",
            },
        )
        self.events.mul_thigh_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_thigh"),
                "mass_distribution_params": (0.9, 1.1),
                "operation": "scale",
            },
        )
        self.events.mul_calf_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_calf"),
                "mass_distribution_params": (0.9, 1.1),
                "operation": "scale",
            },
        )
        self.events.add_base_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="base"),
                "mass_distribution_params": (-1.0, 2.0),
                "operation": "add",
            },
        )
        self.events.random_base_com = EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="base"),
                "com_range": {
                    "x": (-0.07, 0.03),
                    "y": (-0.03, 0.03),
                    "z": (0.0, 0.08),
                },
            },
        )
        self.events.robot_joint_stiffness_and_damping = EventTerm(
            func=mdp.randomize_actuator_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "stiffness_distribution_params": (0.75, 1.25),
                "damping_distribution_params": (0.5, 1.5),
                "operation": "scale",
                "distribution": "log_uniform",
            },
        )
        self.events.push_jump = None
        if enable_push_jump:
            self.events.push_jump = EventTerm(
                func=mdp.push_when_still_stucked_random,
                mode="interval",
                interval_range_s=(1.0, 1.0),
                params={
                    "command_name": "base_velocity",
                    "stucked_counter_cnt": 3,
                    "push_vel_range": {
                        "x": (1.0, 2.0),
                        "y": (0.0, 0.0),
                        "z": (1.0, 2.0),
                        "roll": (0.0, 0.0),
                        "pitch": (0.0, 0.0),
                        "yaw": (0.0, 0.0),
                    },
                    "lin_diff_threshold": 0.3,
                    "ang_diff_threshold": 0.5,
                },
            )

    def _apply_stage1_config(self):
        self.scene.terrain.terrain_generator = ATTENTION_WALK_TERRAINS_S1_CFG
        self._apply_low_speed_commands()
        self._apply_stage1_events()

    def _apply_stage2_config(self):
        self.scene.terrain.terrain_generator = ATTENTION_WALK_TERRAINS_S2_CFG
        self._apply_low_speed_commands()
        self._apply_stage23_events(enable_push_jump=True)

    def _apply_stage3_config(self):
        self.scene.terrain.terrain_generator = ATTENTION_WALK_TERRAINS_S2_CFG
        self._apply_omni_commands()
        self._apply_stage23_events(enable_push_jump=False)

    def _apply_stage4_config(self):
        self.scene.terrain.terrain_generator = ATTENTION_WALK_TERRAINS_S2_CFG
        self._apply_omni_commands()
        self._apply_stage23_events(enable_push_jump=False)
        self.observations.proprioception_noised = Mid360ObservationsCfg.ProprioceptionNoised()
        self.observations.mid360_points = None
        self.observations.mid360_points_mask = None
        self.observations.mid360_depth_image = Mid360ObservationsCfg.Mid360DepthImage()
        self.observations.mid360_body_label = Mid360ObservationsCfg.Mid360BodyLabel()
        self.scene.head_mid360_scanner = RayCasterLidarCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base",
            offset=RayCasterLidarCfg.OffsetCfg(pos=(0.3002, 0.0, -0.0816), rot=(0.0, 0.99134, 0.0, 0.13132)),
            max_distance=3.0,
            ray_alignment="base",
            yaw_inv=True,
            drift_range=(0.0, 0.01),
            noise_cfg=RayCasterLidarCfg.NoiseCfg(
                enable_range_noise=True,
                range_noise_std_base=0.005,
                range_noise_std_factor=0.0015,
                enable_angle_noise=True,
                angle_noise_std_deg=0.15,
            ),
            debug_vis=True,
            visualizer_cfg=RAY_CASTER_ATTENTION_MARKER_CFG.replace(prim_path="/Visuals/RayCasterLidarAttention"),
            pattern_cfg=patterns.Mid360GridPatternCfg(),
            dynamic_pattern=False,
            update_mesh_ids=True,
            mesh_prim_paths=[
                "/World/ground",
                RayCasterLidarCfg.RaycastTargetCfg(
                    prim_expr="{ENV_REGEX_NS}/Robot/.*_thigh",
                    track_mesh_transforms=True,
                    merge_prim_meshes=True,
                ),
                RayCasterLidarCfg.RaycastTargetCfg(
                    prim_expr="{ENV_REGEX_NS}/Robot/.*_calf",
                    track_mesh_transforms=True,
                    merge_prim_meshes=True,
                ),
                RayCasterLidarCfg.RaycastTargetCfg(
                    prim_expr="{ENV_REGEX_NS}/Robot/.*_foot",
                    track_mesh_transforms=True,
                    merge_prim_meshes=True,
                ),
            ],
            data_collection=False,
            data_save_path=None,
        )


@configclass
class Go2AttentionMid360EnvCfg_Stage1Teacher(Go2AttentionMid360EnvCfg):
    stage: str = "stage1"


@configclass
class Go2AttentionMid360EnvCfg_Stage2Teacher(Go2AttentionMid360EnvCfg):
    stage: str = "stage2"


@configclass
class Go2AttentionMid360EnvCfg_Stage3Teacher(Go2AttentionMid360EnvCfg):
    stage: str = "stage3"


@configclass
class Go2AttentionMid360EnvCfg_Stage4Student(Go2AttentionMid360EnvCfg):
    stage: str = "stage4"


@configclass
class Go2AttentionMid360EnvCfg_Stage3TeacherPlay(Go2AttentionMid360EnvCfg_Stage3Teacher):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.env_spacing = 2.5
        self.episode_length_s = 30.0
        self.events.push_jump = None
        self._set_debug_visualization(True)


class Go2AttentionMid360EnvCfg_Play(Go2AttentionMid360EnvCfg):
    def __post_init__(self) -> None:
        self.stage = "stage4"
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.env_spacing = 2.5
        self.episode_length_s = 30.0
        self.commands.base_velocity.ranges.lin_vel_x = (0.5, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
        self.events.push_jump = None
        self._set_debug_visualization(True)
