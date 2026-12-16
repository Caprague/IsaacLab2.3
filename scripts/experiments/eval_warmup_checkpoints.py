# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate warm-up checkpoints on the frozen-GRU roll-out.

For each checkpoint, rolls out ``eval_steps`` steps with the frozen GRU policy
and reports the three supervised metrics (elevation MAE, pose MAE, displacement
MAE) against simulator ground truth.
"""

import argparse
import glob
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
RSL_RL_SCRIPTS = os.path.join(PROJECT_ROOT, "scripts", "reinforcement_learning", "rsl_rl")
if RSL_RL_SCRIPTS not in sys.path:
    sys.path.insert(0, RSL_RL_SCRIPTS)

from isaaclab.app import AppLauncher  # noqa: E402

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Evaluate warm-up checkpoints.")
parser.add_argument("--task", type=str, default="Go2-Loco-Elevation-Warmup")
parser.add_argument("--agent", type=str, default="rsl_rl_distillation_cfg_entry_point")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--eval_steps", type=int, default=200, help="Roll-out steps per checkpoint.")
parser.add_argument(
    "--checkpoints",
    nargs="*",
    default=None,
    help="Explicit checkpoint paths; defaults to all warmup_*.pt sorted by step.",
)
parser.add_argument("--freeze_checkpoint", type=str, default=None, help="Frozen GRU policy checkpoint.")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

sys.path.insert(0, PROJECT_ROOT)
for _name in [name for name in list(sys.modules) if name == "rsl_rl" or name.startswith("rsl_rl.")]:
    sys.modules.pop(_name, None)

import math  # noqa: E402

import torch  # noqa: E402
import gymnasium as gym  # noqa: E402

from rsl_rl.networks import (  # noqa: E402
    DisplacementEstimator,
    NeuralElevationPredictor,
    PoseEstimator,
    RayProjection,
)
from rsl_rl.runners import DistillationRunner  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import isaaclab_tasks  # noqa: F401

FREEZE_CHECKPOINT_DEFAULT = (
    "logs/rsl_rl/Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU/"
    "2026-12-08_00-37-36_4090_24g_no_video_1024_stage3/model_8000.pt"
)


def _quat_to_pitch_roll(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    sp = (2 * (w * y - z * x)).clamp(-1, 1)
    pitch = torch.asin(sp)
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    return roll, pitch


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


def _resolve_checkpoints():
    if args_cli.checkpoints:
        return args_cli.checkpoints
    root = "logs/rsl_rl/Go2-ElevationWarmup"
    runs = sorted(glob.glob(os.path.join(root, "*")))
    run = runs[-1]
    ckpts = sorted(
        glob.glob(os.path.join(run, "warmup_*.pt")),
        key=lambda p: int(os.path.basename(p).split("_")[1].split(".")[0]),
    )
    if len(ckpts) <= 5:
        return ckpts
    # sample representative steps across the run.
    steps = [int(os.path.basename(c).split("_")[1].split(".")[0]) for c in ckpts]
    picked = []
    for target in [min(steps), 1000, 2000, 3000, max(steps)]:
        closest = min(ckpts, key=lambda c: abs(int(os.path.basename(c).split("_")[1].split(".")[0]) - target))
        if closest not in picked:
            picked.append(closest)
    return picked


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg: RslRlBaseRunnerCfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    device = env.unwrapped.device

    freeze_path = args_cli.freeze_checkpoint or FREEZE_CHECKPOINT_DEFAULT
    runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=device)
    runner.load(freeze_path, load_optimizer=False)
    frozen_policy = runner.alg.policy.act_inference
    for p in runner.alg.policy.parameters():
        p.requires_grad = False
    runner.alg.policy.eval()

    obs = env.get_observations()
    proprio_dim = obs["proprioception_noised"].shape[-1]
    hist_len = obs["proprioception_noised"].shape[1]
    pose_estimator = PoseEstimator(history_length=hist_len, proprio_dim=proprio_dim).to(device)
    displacement_estimator = DisplacementEstimator(proprio_dim=proprio_dim).to(device)
    elevation_predictor = NeuralElevationPredictor(grid_size=30).to(device)
    ray_projection = RayProjection(grid_size=30, resolution=0.1).to(device)
    lidar_offset = ray_projection.t_offset

    checkpoints = _resolve_checkpoints()
    print(f"[INFO] Evaluating {len(checkpoints)} checkpoints over {args_cli.eval_steps} steps:")
    for c in checkpoints:
        print(f"  - {c}")

    results = []
    for ckpt_path in checkpoints:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        pose_estimator.load_state_dict(ck["pose_estimator"])
        displacement_estimator.load_state_dict(ck["displacement_estimator"])
        elevation_predictor.load_state_dict(ck["elevation_predictor"])
        ray_projection.load_state_dict(ck.get("ray_projection", {}), strict=False)
        pose_estimator.eval()
        displacement_estimator.eval()
        elevation_predictor.eval()

        prev_base = None
        prev_yaw = None
        accum = {"elev_mae": 0.0, "pitch_mae": 0.0, "roll_mae": 0.0, "d_mae": 0.0, "disp_mae": 0.0, "n": 0}

        obs = env.get_observations()
        for _ in range(args_cli.eval_steps):
            with torch.no_grad():
                actions = frozen_policy(obs)
            obs, _, _, _ = env.step(actions)

            scene = env.unwrapped.scene
            base_pos = scene["robot"].data.root_pos_w
            base_quat = scene["robot"].data.root_quat_w
            roll, pitch = _quat_to_pitch_roll(base_quat)
            yaw = torch.atan2(
                2 * (base_quat[:, 0] * base_quat[:, 3] + base_quat[:, 1] * base_quat[:, 2]),
                1 - 2 * (base_quat[:, 2] ** 2 + base_quat[:, 3] ** 2),
            )

            d_gt = torch.bmm(
                _rot_y(-pitch), _rot_x(-roll)
            ) @ lidar_offset.unsqueeze(0).expand(base_pos.shape[0], -1).unsqueeze(-1)
            d_gt = d_gt.squeeze(-1)
            angle_gt = torch.stack([pitch, roll], dim=-1)

            if prev_base is None:
                delta_gt = torch.zeros(base_pos.shape[0], 4, device=device)
            else:
                dpos = base_pos - prev_base
                dyaw = yaw - prev_yaw
                delta_gt = torch.cat([dpos, dyaw.unsqueeze(-1)], dim=-1)
            prev_base = base_pos.clone()
            prev_yaw = yaw.clone()

            hs = scene.sensors["height_scanner"]
            heights_m = hs.data.pos_w[:, 2].unsqueeze(1) - hs.data.ray_hits_w[..., 2]
            b = heights_m.shape[0]
            gt = torch.full((b, 30, 30), -3.0, device=device)
            mask = torch.zeros((b, 30, 30), dtype=torch.bool, device=device)
            finite = torch.isfinite(heights_m.reshape(b, 11, 17))
            gt[:, 10:21, 7:24] = heights_m.reshape(b, 11, 17)
            mask[:, 10:21, 7:24] = finite

            proprio = obs["proprioception_noised"]
            depth_key = "mid360_depth_raw" if "mid360_depth_raw" in obs else "mid360_depth"
            depth_ranges = obs[depth_key][:, : ray_projection.dir_base.shape[0]]
            prop_latest = proprio[:, -1]
            prop_prev = proprio[:, -2]

            angle, d_pred = pose_estimator(proprio)
            local_elev = ray_projection(depth_ranges, angle[:, 0], angle[:, 1], d_pred)
            valid = (local_elev > ray_projection.hole_value + 1e-6).float()
            elev_in = torch.stack([local_elev.clamp(-3.0, 3.0), valid], dim=1)
            elevation, _ = elevation_predictor(elev_in)
            delta_pred = displacement_estimator(prop_latest, prop_prev)

            with torch.no_grad():
                elev_err = (elevation - gt).abs()[mask]
                accum["elev_mae"] += elev_err.mean().item() if elev_err.numel() else 0.0
                accum["pitch_mae"] += (angle[:, 0] - angle_gt[:, 0]).abs().mean().item()
                accum["roll_mae"] += (angle[:, 1] - angle_gt[:, 1]).abs().mean().item()
                accum["d_mae"] += (d_pred - d_gt).abs().mean().item()
                accum["disp_mae"] += (delta_pred[:, :2] - delta_gt[:, :2]).abs().mean().item()
                accum["n"] += 1

        results.append((os.path.basename(ckpt_path), {k: (v / accum["n"]) for k, v in accum.items() if k != "n"}))

    print("\n" + "=" * 78)
    print(f"{'checkpoint':>16}  {'elev_mae':>9}  {'pitch_mae':>9}  {'roll_mae':>9}  {'d_mae':>8}  {'disp_mae':>9}")
    print("=" * 78)
    for name, m in results:
        print(
            f"{name:>16}  {m['elev_mae']:>9.4f}  {m['pitch_mae']:>9.4f}  "
            f"{m['roll_mae']:>9.4f}  {m['d_mae']:>8.4f}  {m['disp_mae']:>9.5f}"
        )
    print("=" * 78)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
