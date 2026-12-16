# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Headless smoke test for the Stage4 student environment observations."""

import argparse
import sys

import gymnasium as gym
import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=2)
parser.add_argument("--task", type=str, default="Go2-Loco-Attention-Walk-Mid360Depth-10Hz-Stage4Student")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

env_cfg = parse_env_cfg(args_cli.task, device="cuda:0", num_envs=args_cli.num_envs)
env = gym.make(args_cli.task, cfg=env_cfg)
obs, _ = env.reset()
print("mid360_depth_raw:", tuple(obs["mid360_depth_raw"].shape), flush=True)
print("proprioception_noised:", tuple(obs["proprioception_noised"].shape), flush=True)

for _ in range(3):
    action = torch.zeros(env.unwrapped.num_envs, 12, device=env.unwrapped.device)
    obs, _, terminated, truncated, _ = env.step(action)
print("mid360_depth_raw after step:", tuple(obs["mid360_depth_raw"].shape), flush=True)
print("depth valid ratio:", float((obs["mid360_depth_raw"][:, :5760] > 0).float().mean()), flush=True)

env.close()
simulation_app.close()
print("STAGE4_ENV_SMOKE_OK", flush=True)
sys.exit(0)
