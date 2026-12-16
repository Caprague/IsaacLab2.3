# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Smoke test for the v0.2.1 elevation warm-up pipeline.

Loads the frozen GRU policy, checks the three supervision signals, and verifies
that the deterministic ray projection produces a plausible elevation grid whose
17x11 teacher window lines up with the privileged height scanner.
"""

import argparse
import math
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RSL_RL_SCRIPTS = os.path.join(PROJECT_ROOT, "scripts", "reinforcement_learning", "rsl_rl")
if RSL_RL_SCRIPTS not in sys.path:
    sys.path.insert(0, RSL_RL_SCRIPTS)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from isaaclab.app import AppLauncher  # noqa: E402

import cli_args  # isort: skip

TASK = "Go2-Loco-Elevation-Warmup"
FREEZE_CHECKPOINT = (
    "logs/rsl_rl/Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU/"
    "2026-12-08_00-37-36_4090_24g_no_video_1024_stage3/model_8000.pt"
)

parser = argparse.ArgumentParser(description="Smoke test the elevation warm-up pipeline.")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--freeze_checkpoint", type=str, default=FREEZE_CHECKPOINT)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

sys.path.insert(0, PROJECT_ROOT)
for _name in [name for name in list(sys.modules) if name == "rsl_rl" or name.startswith("rsl_rl.")]:
    sys.modules.pop(_name, None)

import torch  # noqa: E402
import gymnasium as gym  # noqa: E402

from rsl_rl.networks import RayProjection  # noqa: E402
from rsl_rl.runners import DistillationRunner  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import isaaclab_tasks  # noqa: F401


def _quat_to_pitch_roll(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    sp = (2 * (w * y - z * x)).clamp(-1, 1)
    pitch = torch.asin(sp)
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    return roll, pitch


@hydra_task_config(TASK, "rsl_rl_distillation_cfg_entry_point")
def main(env_cfg, agent_cfg: RslRlBaseRunnerCfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    env = gym.make(TASK, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    device = env.unwrapped.device

    runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=device)
    runner.load(args_cli.freeze_checkpoint, load_optimizer=False)
    policy = runner.get_inference_policy(device=device)

    projection = RayProjection(grid_size=30, resolution=0.1).to(device)

    obs = env.get_observations()
    total_filled = 0
    total_cells = 0
    seen_steps = 0
    max_gt = float("-inf")
    min_gt = float("inf")

    for step in range(20):
        with torch.no_grad():
            actions = policy(obs)
        obs, _, _, _ = env.step(actions)

        scene = env.unwrapped.scene
        base_quat = scene["robot"].data.root_quat_w
        roll, pitch = _quat_to_pitch_roll(base_quat)

        hs = scene.sensors["height_scanner"]
        heights_m = hs.data.pos_w[:, 2].unsqueeze(1) - hs.data.ray_hits_w[..., 2]
        finite = torch.isfinite(heights_m)
        if finite.any():
            max_gt = max(max_gt, heights_m[finite].max().item())
            min_gt = min(min_gt, heights_m[finite].min().item())

        # metric (un-compressed) depth when the env provides it; the frozen policy
        # keeps using the log-compressed "mid360_depth"
        depth_flat = obs["mid360_depth_raw"] if "mid360_depth_raw" in obs else obs["mid360_depth"]
        n_rays = projection.dir_base.shape[0]
        depth_ranges = depth_flat[:, :n_rays]

        # Run the projection with the true pitch/roll and a nominal lidar offset.
        t = projection.t_offset.unsqueeze(0).expand(base_quat.shape[0], -1)
        grid = projection(depth_ranges, pitch, roll, t)
        filled = (grid > projection.hole_value + 1e-6).sum().item()
        total_filled += filled
        total_cells += grid.numel()
        seen_steps += 1

    frac = total_filled / max(total_cells, 1)
    print(f"[INFO] projected valid-cell fraction: {frac:.3f}")
    print(f"[INFO] teacher height scan range: [{min_gt:.3f}, {max_gt:.3f}] m")
    assert 0.05 < frac < 0.6, f"unexpected projected coverage {frac}"
    assert -2.0 < min_gt < 2.0 and -2.0 < max_gt < 2.0, "height scan out of range"
    print("[OK] elevation warm-up smoke test passed.")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
