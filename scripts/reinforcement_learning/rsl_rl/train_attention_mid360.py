# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train the independent Attention-Mid360Depth-10Hz pipeline."""

import argparse
import os
import sys
from datetime import datetime

import gymnasium as gym
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from isaaclab.app import AppLauncher  # noqa: E402

import cli_args  # isort: skip


class _RecomputeRenderWrapper(gym.Wrapper):
    """Render on demand when the video recorder requests a frame.

    The environment's per-step render loop is disabled while video is enabled,
    so the wrapper explicitly refreshes the simulator and reads a fresh frame
    from the camera annotator.  A few retries absorb the renderer warm-up.
    """

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)

    def render(self):
        env = self.env.unwrapped
        frame = None
        for _ in range(4):
            env.sim.render()
            frame = env.render()
            if frame is not None and frame.size > 0 and float(frame.max()) > 0.0:
                return frame
        return frame


parser = argparse.ArgumentParser(description="Train the AME-2 Mid360 attention pipeline.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=250, help="Length of the recorded video.")
parser.add_argument("--video_interval", type=int, default=20000, help="Interval between video recordings.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point", help="Agent config entry point.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment.")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument(
    "--warmup_checkpoint",
    type=str,
    default=None,
    help="Elevation warm-up checkpoint to initialize the geometric front-end.",
)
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
from isaaclab.utils.io import dump_yaml, load_yaml  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfgAttention, RslRlVecEnvWrapperAttention  # noqa: E402

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402


def _validate_teacher_checkpoint_stage(checkpoint_path: str, required_stage: str) -> None:
    params_path = os.path.join(os.path.dirname(checkpoint_path), "params", "agent.yaml")
    if not os.path.isfile(params_path):
        raise FileNotFoundError(f"Teacher checkpoint metadata not found: {params_path}")
    teacher_cfg = load_yaml(params_path)
    actual_stage = teacher_cfg.get("env_stage")
    if actual_stage is None:
        # Legacy Attention Walk checkpoints predate the ``env_stage`` metadata.
        # They use the same ActorCriticAttention layout and are treated as an
        # already mature teacher for distillation.
        print("[INFO] Legacy teacher checkpoint detected (no env_stage metadata); skipping stage validation.")
        return
    if actual_stage != required_stage:
        raise ValueError(
            f"Teacher checkpoint stage mismatch: expected '{required_stage}', found '{actual_stage}'."
        )
    print(f"[INFO] Teacher checkpoint stage validated: {required_stage}")


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlBaseRunnerCfgAttention):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    # The teacher agent config is shared by Stage1/2/3, so record the actual
    # environment stage in the dumped ``params/agent.yaml``.  Stage4 validates
    # this field when selecting a Stage3 teacher checkpoint.
    if hasattr(env_cfg, "stage") and hasattr(agent_cfg, "env_stage"):
        agent_cfg.env_stage = env_cfg.stage
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )
    env_cfg.seed = agent_cfg.seed

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)
    env_cfg.log_dir = log_dir

    is_distillation = agent_cfg.class_name == "AttentionDistillationRunner"
    if agent_cfg.resume:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    elif is_distillation:
        teacher_log_root = log_root_path
        teacher_experiment_name = getattr(agent_cfg, "teacher_experiment_name", None)
        if teacher_experiment_name:
            teacher_log_root = os.path.abspath(os.path.join("logs", "rsl_rl", teacher_experiment_name))
        resume_path = get_checkpoint_path(
            teacher_log_root, agent_cfg.load_run, agent_cfg.load_checkpoint
        )

    if is_distillation and not agent_cfg.resume:
        required_teacher_stage = getattr(agent_cfg, "required_teacher_stage", None)
        if required_teacher_stage:
            _validate_teacher_checkpoint_stage(resume_path, required_teacher_stage)

    if args_cli.video:
        # Disable the environment's per-step render loop.  Rendering happens only
        # for the short recording windows requested by the RecordVideo wrapper.
        env_cfg.sim.render_interval = 10**9
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if args_cli.video:
        env = _RecomputeRenderWrapper(env)
        env = gym.wrappers.RecordVideo(
            env,
            os.path.join(log_dir, "videos", "train"),
            step_trigger=lambda step: step % args_cli.video_interval == 0,
            video_length=args_cli.video_length,
            disable_logger=True,
        )
    env = RslRlVecEnvWrapperAttention(env, clip_actions=agent_cfg.clip_actions)

    if agent_cfg.class_name == "OnPolicyRunnerAttention":
        runner = OnPolicyRunnerAttention(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    elif agent_cfg.class_name == "AttentionDistillationRunner":
        runner = AttentionDistillationRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")

    runner.add_git_repo_to_log(__file__)
    if agent_cfg.resume or is_distillation:
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        runner.load(resume_path)

    if args_cli.warmup_checkpoint:
        print(f"[INFO]: Loading warm-up front-end from: {args_cli.warmup_checkpoint}")
        runner.alg.policy.load_warmup(args_cli.warmup_checkpoint)

    os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()

