# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play or export checkpoints from the AME-2 Mid360 attention pipeline."""

import argparse
import os
import sys
import time

import gymnasium as gym
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from isaaclab.app import AppLauncher  # noqa: E402

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Play the AME-2 Mid360 attention policy.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during play.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point", help="Agent config entry point.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment.")
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time if possible.")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

if args_cli.video:
    args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

sys.path.insert(0, PROJECT_ROOT)
for _name in [name for name in list(sys.modules) if name == "rsl_rl" or name.startswith("rsl_rl.")]:
    sys.modules.pop(_name, None)

from rsl_rl.runners import AttentionDistillationRunner, OnPolicyRunnerAttention  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402

from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlBaseRunnerCfgAttention,
    RslRlVecEnvWrapperAttention,
    export_policy_as_attention_mid360,
)

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlBaseRunnerCfgAttention):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.seed = agent_cfg.seed

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    log_dir = os.path.dirname(resume_path)
    env_cfg.log_dir = log_dir

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if args_cli.video:
        env = gym.wrappers.RecordVideo(
            env,
            os.path.join(log_dir, "videos", "play"),
            step_trigger=lambda step: step == 0,
            video_length=args_cli.video_length,
            disable_logger=True,
        )
    env = RslRlVecEnvWrapperAttention(env, clip_actions=agent_cfg.clip_actions)

    if agent_cfg.class_name == "OnPolicyRunnerAttention":
        runner = OnPolicyRunnerAttention(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "AttentionDistillationRunner":
        runner = AttentionDistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    if agent_cfg.class_name == "AttentionDistillationRunner":
        export_dir = os.path.join(os.path.dirname(resume_path), "exported")
        export_policy_as_attention_mid360(runner.alg.policy, export_dir, filename="policy.pt")

    dt = env.unwrapped.step_dt
    obs = env.get_observations()
    timestep = 0
    while simulation_app.is_running():
        start_time = time.time()
        with torch.inference_mode():
            actions = policy(obs)
            attention = runner.mha_attention_weights
            if attention.ndim >= 4:
                attention = attention.squeeze(-2)
                if attention.ndim >= 3:
                    attention = attention.max(dim=1)[0]
                # Map attention now indexes the 17 x 11 teacher elevation grid.
                sensor = env.unwrapped.scene._sensors.get("base_map_scanner")
                if sensor is not None and hasattr(sensor, "_set_vis_attention"):
                    values = attention.clamp(min=0.0)
                    row_max = values.max(dim=1, keepdim=True)[0].clamp_min(1.0)
                    sensor._set_vis_attention(torch.round((values / row_max) * 100).long().flatten())
            # Visualize the completion network's self-occlusion mask on the LiDAR.
            if agent_cfg.class_name == "AttentionDistillationRunner":
                body_mask = runner.body_mask_weights
                lidar = env.unwrapped.scene._sensors.get("head_mid360_scanner")
                if lidar is not None and hasattr(lidar, "_set_vis_attention") and body_mask.numel() > 1:
                    lidar._set_vis_attention((body_mask.clamp(min=0.0) * 100).long())
            obs, _, _, _ = env.step(actions)
        if args_cli.video:
            timestep += 1
            if timestep == args_cli.video_length:
                break
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()

