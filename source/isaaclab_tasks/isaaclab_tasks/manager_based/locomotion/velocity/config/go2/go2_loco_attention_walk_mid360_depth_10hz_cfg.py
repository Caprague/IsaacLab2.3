# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Independent Go2 attention pipeline with Mid360 raw-point student input."""

from __future__ import annotations

import math

import torch

from isaaclab.assets import ArticulationCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.markers.config import RAY_CASTER_ATTENTION_MARKER_CFG
from isaaclab.sensors import RayCasterColorCfg, RayCasterLidarCfg, patterns
from isaaclab.terrains.config.rough import ATTENTION_WALK_TERRAINS_S1_CFG, ATTENTION_WALK_TERRAINS_S2_CFG
from isaaclab.utils import configclass
from isaaclab.utils.noise import NoiseModelWithAdditiveBiasCfg
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from isaaclab_assets.robots.unitree import UNITREE_GO2_MID360_CFG

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp

from .go2_loco_attention_walk_cfg import (
    EventCfg as _OldEventCfg,
    Go2LocomotionSkillEnvCfg as _OldGo2LocomotionSkillEnvCfg,
    MySceneCfg as _OldSceneCfg,
    ObservationsCfg as _OldObservationsCfg,
    RewardsCfg as _OldRewardsCfg,
)


def _forward_map_scan_3d(
    env,
    sensor_cfg: SceneEntityCfg,
    z_scale: float = 2.0,
    xy_scale: float = 2.0,
    z_offset: float = 0.0,
) -> torch.Tensor:
    """Return the teacher elevation scan with a forward-shifted x axis.

    The grid size and resolution are inherited from the base scene, while the
    sensor offset adds +0.4 m along the robot x axis.  The coordinates returned
    here include that forward offset, so the encoder receives more forward
    terrain without changing the number of scan points.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    resolution = sensor.cfg.pattern_cfg.resolution
    size = sensor.cfg.pattern_cfg.size
    x_shift = float(sensor.cfg.offset.pos[0])

    x = (
        torch.arange(start=-size[0] / 2, end=size[0] / 2 + 1.0e-9, step=resolution, device=env.device)
        + x_shift
    ) * xy_scale
    y = torch.arange(
        start=-size[1] / 2, end=size[1] / 2 + 1.0e-9, step=resolution, device=env.device
    ) * xy_scale
    grid_x, grid_y = torch.meshgrid(x, y, indexing="xy")

    height_x = grid_x.reshape(1, -1, 1).repeat(env.num_envs, 1, 1)
    height_y = grid_y.reshape(1, -1, 1).repeat(env.num_envs, 1, 1)
    height_z = (
        sensor.data.pos_w[:, 2].unsqueeze(1) - sensor.data.ray_hits_w[..., 2] - z_offset
    ).unsqueeze(-1) * z_scale

    height_3d = torch.cat((height_x, height_y, height_z), dim=-1).reshape(env.num_envs, -1)
    return height_3d


def _mid360_ray_points(env, sensor_cfg: SceneEntityCfg):
    """Return raw Mid360 ray hits in the robot base frame."""
    sensor = env.scene.sensors[sensor_cfg.name]
    return sensor.data.ray_hits_b


def _mid360_ray_points_mask(env, sensor_cfg: SceneEntityCfg):
    """Return the valid mask for Mid360 ray hits."""
    sensor = env.scene.sensors[sensor_cfg.name]
    return sensor.data.ray_hits_mask


def _mid360_depth_image_4ch(env, sensor_cfg: SceneEntityCfg):
    """Return the Mid360 hits as a structured 4-channel depth image.

    Channels are ``(x, y, z, valid)`` in the robot base frame, with x/y/z
    normalized by the scanner's ``max_distance`` and valid being the per-ray
    hit mask.  The output layout is ``[B, 32, 180, 4]`` (elevation x azimuth).
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    points_b = sensor.data.ray_hits_b
    mask = sensor.data.ray_hits_mask
    num_envs = env.num_envs
    width = sensor.cfg.pattern_cfg.width
    height = sensor.cfg.pattern_cfg.height

    # The Mid360GridPatternCfg flattens rays azimuth-major (azimuth outer loop,
    # elevation inner loop).  Rebuild [B, width, height, ...] and transpose.
    pts = points_b.view(num_envs, width, height, 3).transpose(1, 2)
    valid = mask.view(num_envs, width, height).transpose(1, 2).unsqueeze(-1)
    scale = sensor.cfg.max_distance
    pts = (pts / scale).clamp(-1.0, 1.0)
    return torch.cat((pts, valid.float()), dim=-1)


def _mid360_body_mask_label(env, sensor_cfg: SceneEntityCfg):
    """Return a per-pixel self-occlusion label ``[B, 32, 180]``.

    The label is derived from the ray-caster's per-ray mesh id: mesh id 0 is
    the terrain (first entry of ``mesh_prim_paths``) and all other ids are the
    robot's own links.  Values are 1 for self-body hits and 0 otherwise.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    mesh_ids = sensor.data.ray_mesh_ids
    mask = sensor.data.ray_hits_mask
    num_envs = env.num_envs
    width = sensor.cfg.pattern_cfg.width
    height = sensor.cfg.pattern_cfg.height

    body = (mesh_ids != 0) & mask
    return body.view(num_envs, width, height).transpose(1, 2).float()


@configclass
class Mid360SceneCfg(_OldSceneCfg):
    """Scene with the repaired Mid360 Go2 and an optional raw LiDAR."""

    robot: ArticulationCfg = UNITREE_GO2_MID360_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    base_map_scanner: RayCasterColorCfg = RayCasterColorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterColorCfg.OffsetCfg(pos=(0.4, 0.0, 20.0)),
        max_distance=100.0,
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(1.6, 1.0)),
        debug_vis=True,
        mesh_prim_paths=["/World/ground"],
    )
    head_mid360_scanner: RayCasterLidarCfg | None = None


@configclass
class Mid360ObservationsCfg(_OldObservationsCfg):
    """Teacher observations plus the Stage4 student raw-point groups."""

    @configclass
    class MapScans(ObsGroup):
        height_scan_3d = ObsTerm(
            func=_forward_map_scan_3d,
            params={"sensor_cfg": SceneEntityCfg("base_map_scanner")},
            scale=1.0,
            clip=(-2.5, 2.5),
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

    mapScans: MapScans = MapScans()

    @configclass
    class ProprioceptionNoised(ObsGroup):
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, scale=2.0, clip=(-5.0, 5.0), params={"command_name": "base_velocity"}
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
            self.history_length = 20
            self.flatten_history_dim = False

    @configclass
    class Mid360Points(ObsGroup):
        points = ObsTerm(
            func=_mid360_ray_points,
            params={"sensor_cfg": SceneEntityCfg("head_mid360_scanner")},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0

    @configclass
    class Mid360PointsMask(ObsGroup):
        mask = ObsTerm(
            func=_mid360_ray_points_mask,
            params={"sensor_cfg": SceneEntityCfg("head_mid360_scanner")},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0

    @configclass
    class Mid360DepthImage(ObsGroup):
        depth = ObsTerm(
            func=_mid360_depth_image_4ch,
            params={"sensor_cfg": SceneEntityCfg("head_mid360_scanner")},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0

    @configclass
    class Mid360BodyLabel(ObsGroup):
        body = ObsTerm(
            func=_mid360_body_mask_label,
            params={"sensor_cfg": SceneEntityCfg("head_mid360_scanner")},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0

    proprioception_noised: ProprioceptionNoised | None = None
    mid360_points: Mid360Points | None = None
    mid360_points_mask: Mid360PointsMask | None = None
    mid360_depth_image: Mid360DepthImage | None = None
    mid360_body_label: Mid360BodyLabel | None = None


@configclass
class Mid360EventCfg(_OldEventCfg):
    """Teacher domain-randomization events plus Stage1/2 push-jump."""

    push_jump: EventTerm | None = None


@configclass
class Mid360RewardsCfg(_OldRewardsCfg):
    """Rewards for the independent Mid360 attention pipeline.

    This keeps the base Attention Walk rewards untouched and only overrides the
    gait, swing, height, and orientation terms that require Mid360-specific
    tuning.
    """

    gallop_gait = RewTerm(
        func=mdp.gallop_gait_v3,
        weight=1.2,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "asset_cfg": SceneEntityCfg("robot"),
            "force_threshold": 5.0,
            "sync_std": math.sqrt(0.4),
            "target_contact_duration": 0.16,
            "duration_std": math.sqrt(0.08),
            "v_min": 0.45,
            "v_scale": 0.15,
            "flight_bonus": 1.0,
        },
    )
    feet_air_time = RewTerm(
        func=mdp.feet_air_time,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "threshold": 0.06,
        },
    )
    base_height_l2 = RewTerm(
        func=mdp.base_height_to_feet_range_l1,
        weight=-1.5,
        params={"height_gap_target": 0.33, "diff_range": 0.05, "asset_cfg": SceneEntityCfg("robot", body_names="base")},
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2_limit, weight=-0.003)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-0.2)


@configclass
class Go2AttentionMid360EnvCfg(_OldGo2LocomotionSkillEnvCfg):
    """Attention-Mid360Depth-10Hz environment with explicit training stages."""

    stage: str = "stage1"

    scene: Mid360SceneCfg = Mid360SceneCfg(num_envs=16, env_spacing=2.5)
    observations: Mid360ObservationsCfg = Mid360ObservationsCfg()
    events: Mid360EventCfg = Mid360EventCfg()
    rewards: Mid360RewardsCfg = Mid360RewardsCfg()

    def __post_init__(self):
        self.scene.robot = UNITREE_GO2_MID360_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.disable_contact_processing = True
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 20 * 2**17

        # Teacher observations are always noiseless privileged observations.
        self.observations.proprioception.enable_corruption = False
        self.observations.mapScans.enable_corruption = False
        self.observations.mapScansCritic.enable_corruption = False
        self.observations.privileged.enable_corruption = False
        self.rewards.undesired_contacts_head = None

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

