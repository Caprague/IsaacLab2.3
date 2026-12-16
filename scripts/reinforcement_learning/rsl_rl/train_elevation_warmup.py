# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Warm-up the v0.2.1 geometric elevation front-end.

Freezes the GRU locomotion policy from ``Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU``
and trains PoseEstimator / DisplacementEstimator / NeuralElevationPredictor
against simulator ground truth.
"""

import argparse
import math
import os
import sys
from datetime import datetime

import torch
from torch.utils.tensorboard import SummaryWriter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from isaaclab.app import AppLauncher  # noqa: E402

import cli_args  # isort: skip

TASK = "Go2-Loco-Elevation-Warmup"
FREEZE_CHECKPOINT = (
    "logs/rsl_rl/Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU/"
    "2026-12-08_00-37-36_4090_24g_no_video_1024_stage3/model_8000.pt"
)

parser = argparse.ArgumentParser(description="Warm up the geometric elevation pipeline.")
parser.add_argument("--task", type=str, default=TASK, help="Name of the task.")
parser.add_argument("--agent", type=str, default="rsl_rl_distillation_cfg_entry_point", help="Agent config entry point.")
parser.add_argument("--num_envs", type=int, default=256, help="Number of environments.")
parser.add_argument("--max_steps", type=int, default=20000, help="Total supervised steps.")
parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate (cosine start).")
parser.add_argument("--lr_min", type=float, default=1e-5, help="Minimum learning rate (cosine end).")
parser.add_argument("--no_cosine", action="store_true", default=False, help="Disable cosine LR decay.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment.")
parser.add_argument("--freeze_checkpoint", type=str, default=FREEZE_CHECKPOINT, help="Frozen GRU policy checkpoint.")
parser.add_argument(
    "--init_checkpoint",
    type=str,
    default=None,
    help="Warm-start the three front-end nets from an existing warmup_*.pt (channel-growth aware).",
)
parser.add_argument(
    "--no_memory",
    action="store_true",
    default=False,
    help="Disable the persistent elevation grid (memory-conditioned completion).",
)
parser.add_argument(
    "--memory_l1_weight",
    type=float,
    default=0.25,
    help="Weight of the memory-consistency term (current prediction vs warped fused map on hole cells).",
)
parser.add_argument(
    "--gravity_slice",
    type=int,
    nargs=2,
    default=[8, 11],
    metavar=("START", "END"),
    help="Indices of the projected-gravity triple inside one proprioceptive frame (GRU env: 8 11, "
    "attention env: 6 9). The analytic gravity prior makes pitch/roll exact.",
)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

sys.path.insert(0, PROJECT_ROOT)
for _name in [name for name in list(sys.modules) if name == "rsl_rl" or name.startswith("rsl_rl.")]:
    sys.modules.pop(_name, None)

import gymnasium as gym  # noqa: E402

from rsl_rl.algorithms import ElevationWarmup  # noqa: E402
from rsl_rl.networks import (  # noqa: E402
    DisplacementEstimator,
    NeuralElevationPredictor,
    PersistentElevationGrid,
    PoseEstimator,
    RayProjection,
)
from rsl_rl.runners import DistillationRunner  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import isaaclab_tasks  # noqa: F401


def _load_pretrained(module, state: dict, name: str) -> None:
    """Load ``state`` into ``module``, tolerating input-channel growth.

    Used to warm-start the 4-channel (memory-conditioned) elevation predictor from a
    2-channel checkpoint: the extra input channels are zero-initialised, so the prior
    starts with no effect and is learned from there.
    """
    target = module.state_dict()
    patched, skipped = {}, []
    for key, value in state.items():
        if key not in target:
            skipped.append(key)
            continue
        tgt = target[key]
        if value.shape == tgt.shape:
            patched[key] = value
        elif value.dim() == 4 and tgt.dim() == 4 and value.shape[0] == tgt.shape[0] and value.shape[2:] == tgt.shape[2:]:
            grown = tgt.clone().zero_()
            grown[:, : value.shape[1]] = value
            patched[key] = grown
            print(f"[init] {name}.{key}: {tuple(value.shape)} -> {tuple(tgt.shape)} (extra channels zeroed)", flush=True)
        else:
            skipped.append(f"{key} {tuple(value.shape)} vs {tuple(tgt.shape)}")
    module.load_state_dict(patched, strict=False)
    if skipped:
        print(f"[init] {name}: skipped {len(skipped)} tensors: {skipped[:4]}", flush=True)


def _quat_to_rpy(q_wxyz: torch.Tensor):
    """Quaternion (w,x,y,z) -> (roll, pitch, yaw)."""
    w, x, y, z = q_wxyz[..., 0], q_wxyz[..., 1], q_wxyz[..., 2], q_wxyz[..., 3]
    r = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    sinp = (2 * (w * y - z * x)).clamp(-1.0, 1.0)
    p = torch.asin(sinp)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return r, p, yaw


def _rot_y(a):
    c, s = torch.cos(a), torch.sin(a)
    z = torch.zeros_like(c)
    o = torch.ones_like(c)
    return torch.stack(
        [torch.stack([c, z, s], -1), torch.stack([z, o, z], -1), torch.stack([-s, z, c], -1)], -2
    )


def _rot_x(a):
    c, s = torch.cos(a), torch.sin(a)
    z = torch.zeros_like(c)
    o = torch.ones_like(c)
    return torch.stack(
        [torch.stack([o, z, z], -1), torch.stack([z, c, -s], -1), torch.stack([z, s, c], -1)], -2
    )


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed
    env = gym.make(TASK, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    device = env.unwrapped.device

    # Load and freeze the GRU locomotion policy.
    runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=device)
    runner.load(args_cli.freeze_checkpoint, load_optimizer=False)
    # get_inference_policy returns the bound ``act_inference`` method; fetch the
    # underlying module to freeze its parameters.
    frozen_module = runner.alg.policy
    frozen_policy = frozen_module.act_inference
    for param in frozen_module.parameters():
        param.requires_grad = False
    frozen_module.eval()

    obs = env.get_observations()

    # Instantiate the three learnable front-end networks. The per-frame
    # proprioceptive dimension is inferred from the actual observation.
    proprio_dim = obs["proprioception_noised"].shape[-1]
    pose_estimator = PoseEstimator(
        history_length=obs["proprioception_noised"].shape[1],
        proprio_dim=proprio_dim,
        gravity_slice=tuple(args_cli.gravity_slice),
    )
    displacement_estimator = DisplacementEstimator(proprio_dim=proprio_dim)
    elevation_predictor = NeuralElevationPredictor(grid_size=30, in_channels=4)
    ray_projection = RayProjection(grid_size=30, resolution=0.1)
    if args_cli.init_checkpoint:
        print(f"[INFO] Warm-starting front-end from: {args_cli.init_checkpoint}", flush=True)
        init = torch.load(args_cli.init_checkpoint, map_location="cpu", weights_only=False)
        _load_pretrained(pose_estimator, init["pose_estimator"], "pose_estimator")
        _load_pretrained(displacement_estimator, init["displacement_estimator"], "displacement_estimator")
        _load_pretrained(elevation_predictor, init["elevation_predictor"], "elevation_predictor")

    # Persistent robot-centric elevation grid: previous predictions are warped by
    # the estimated displacement and fed back as the U-Net's memory channels.
    grid_memory = None
    if not args_cli.no_memory:
        grid_memory = PersistentElevationGrid(
            batch_size=env.num_envs, grid_size=30, resolution=0.1, device=device
        )

    trainer = ElevationWarmup(
        pose_estimator,
        displacement_estimator,
        elevation_predictor,
        ray_projection,
        learning_rate=args_cli.lr,
        lr_min=args_cli.lr_min,
        total_steps=args_cli.max_steps,
        cosine_schedule=not args_cli.no_cosine,
        device=device,
        grid_memory=grid_memory,
        memory_l1_weight=args_cli.memory_l1_weight,
    )

    lidar_offset = ray_projection.t_offset  # [3], lidar->base in the base frame

    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if args_cli.run_name:
        log_dir += f"_{args_cli.run_name}"
    log_dir = os.path.join("logs", "rsl_rl", "Go2-ElevationWarmup", log_dir)
    os.makedirs(log_dir, exist_ok=True)

    writer = SummaryWriter(log_dir=log_dir)
    writer.add_text("config/args", str(vars(args_cli)))

    prev_base_pos = None
    prev_yaw = None
    global_step = 0
    loss_log: dict[str, list[float]] = {}

    print(f"[INFO] Starting elevation warm-up rollouts (num_envs={args_cli.num_envs}, max_steps={args_cli.max_steps}).", flush=True)
    while global_step < args_cli.max_steps:
        with torch.no_grad():
            actions = frozen_policy(obs)
        obs, _, dones, _ = env.step(actions)

        # ---- extract simulator ground truth ----
        scene = env.unwrapped.scene
        base_pos = scene["robot"].data.root_pos_w
        base_quat = scene["robot"].data.root_quat_w
        roll, pitch, yaw = _quat_to_rpy(base_quat)

        # Pose GT: world-frame pitch/roll plus lidar->base in the horizontal frame.
        d_gt = torch.bmm(_rot_y(-pitch), _rot_x(-roll)) @ lidar_offset.unsqueeze(0).expand(base_pos.shape[0], -1).unsqueeze(-1)
        d_gt = d_gt.squeeze(-1)
        angle_gt = torch.stack([pitch, roll], dim=-1)

        # Displacement GT: consecutive world-frame base deltas.
        #
        # Frames in which an environment was reset (episode termination) contain a
        # discontinuous teleport back to the spawn pose. Leaving them in the GT
        # injects multi-metre deltas into a signal whose physical scale is a few
        # centimetres per step, which previously blew the displacement loss up to
        # ~20 (and corrupted the final checkpoint). Those samples are masked out.
        if prev_base_pos is None:
            delta_gt = torch.zeros(base_pos.shape[0], 4, device=device)
            delta_valid = torch.zeros(base_pos.shape[0], dtype=torch.bool, device=device)
        else:
            dpos = base_pos - prev_base_pos
            dyaw = yaw - prev_yaw
            # wrap heading difference into [-pi, pi]
            dyaw = torch.atan2(torch.sin(dyaw), torch.cos(dyaw))
            delta_gt = torch.cat([dpos, dyaw.unsqueeze(-1)], dim=-1)
            # ``dones`` marks environments that were reset on this step.
            reset_mask = dones.to(torch.bool).reshape(-1)
            delta_valid = (~reset_mask) & (delta_gt.abs().max(dim=-1).values < 0.5)
            delta_gt = torch.where(delta_valid.unsqueeze(-1), delta_gt, torch.zeros_like(delta_gt))
        prev_base_pos = base_pos.clone()
        prev_yaw = yaw.clone()

        # Elevation GT over the FULL 30x30 prediction grid (wide-coverage scanner,
        # 3m x 3m @0.1). Supervising every cell removes the unconstrained outer ring.
        #
        # Sign convention (matches AME-2 ``z`` relative to the sensor and the
        # deterministic ``RayProjection`` output): the value is the hit height
        # *relative to the base frame*, i.e. NEGATIVE below the base
        # (``hit_z - base_z``). Using the positive clearance instead forces the
        # gated residual to learn a sign flip, which destroys the pass-through
        # path and was a direct cause of stair edges being flattened.
        hs = scene.sensors["height_scanner_full"]
        heights_m = hs.data.ray_hits_w[..., 2] - hs.data.pos_w[:, 2].unsqueeze(1)  # [B, 900], z below base
        b = heights_m.shape[0]
        gt = heights_m.clamp(-3.0, 2.0).reshape(b, 30, 30)  # [y, x], z relative to base
        mask = torch.isfinite(gt)
        gt = torch.where(mask, gt, torch.zeros_like(gt))

        # ---- supervised update ----
        proprio = obs["proprioception_noised"]  # [B, T, D]
        # Metric (un-compressed) depth: the frozen policy keeps using the
        # log-compressed ``mid360_depth``; the elevation front-end needs metres.
        depth_flat = obs["mid360_depth_raw"]  # [B, 5761]
        depth_ranges, prev_proprio = None, None
        depth_ranges = depth_flat[:, : ray_projection.dir_base.shape[0]]
        prev_proprio = proprio[:, -2, :]

        stats = trainer.update(
            proprio, depth_ranges, prev_proprio,
            angle_gt, d_gt, delta_gt, gt, mask,
            hole_value=ray_projection.hole_value,
            delta_mask=delta_valid,
            depth_age=depth_flat[:, ray_projection.dir_base.shape[0] :],
            # NOTE: no simulator yaw is passed on purpose - the grid anchor heading is
            # dead-reckoned from the displacement estimator's own dyaw prediction, so the
            # map pipeline stays deployable without external odometry.
            base_yaw=None,
            reset_mask=dones,
        )
        for key, value in stats.items():
            loss_log.setdefault(key, []).append(value)
            writer.add_scalar(f"train/{key}", value, global_step)

        global_step += 1
        if global_step % 100 == 0 or global_step == 1:
            means = {k: sum(v[-100:]) / len(v[-100:]) for k, v in loss_log.items()}
            print(f"[step {global_step}] " + "  ".join(f"{k}={v:.5f}" for k, v in means.items()), flush=True)
            torch.save(
                {
                    "pose_estimator": pose_estimator.state_dict(),
                    "displacement_estimator": displacement_estimator.state_dict(),
                    "elevation_predictor": elevation_predictor.state_dict(),
                    "ray_projection": ray_projection.state_dict(),
                },
                os.path.join(log_dir, f"warmup_{global_step}.pt"),
            )

    writer.close()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
