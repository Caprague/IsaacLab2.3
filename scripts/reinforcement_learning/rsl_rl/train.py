# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
parser.add_argument("--export_io_descriptors", action="store_true", default=False, help="Export IO descriptors.")
parser.add_argument(
    "--ray-proc-id", "-rid", type=int, default=None, help="Automatically configured by Ray integration, otherwise None."
)
parser.add_argument(
    "--startup_log_seconds",
    type=float,
    default=180.0,
    help="Capture startup stdout/stderr into <log_dir>/train_startup.log for this many seconds (0 = disable).",
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Check for minimum supported RSL-RL version."""

import importlib.metadata as metadata
import platform

from packaging import version

# check minimum supported rsl-rl version
RSL_RL_VERSION = "3.0.1"
installed_version = metadata.version("rsl-rl-lib")
if version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    if platform.system() == "Windows":
        cmd = [r".\isaaclab.bat", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    else:
        cmd = ["./isaaclab.sh", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    print(
        f"Please install the correct version of RSL-RL.\nExisting version is: '{installed_version}'"
        f" and required version is: '{RSL_RL_VERSION}'.\nTo install the correct version, run:"
        f"\n\n\t{' '.join(cmd)}\n"
    )
    exit(1)

"""Rest everything follows."""

import atexit
import logging
import os
import time
from datetime import datetime

import gymnasium as gym
import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml, load_yaml

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# import logger
logger = logging.getLogger(__name__)

# PLACEHOLDER: Extension template (do not remove this comment)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def _validate_teacher_checkpoint_stage(checkpoint_path: str, required_stage: str) -> None:
    """Validate the stage recorded beside a distillation teacher checkpoint."""
    params_path = os.path.join(os.path.dirname(checkpoint_path), "params", "agent.yaml")
    if not os.path.isfile(params_path):
        raise FileNotFoundError(f"Teacher checkpoint metadata not found: {params_path}")

    teacher_cfg = load_yaml(params_path)
    actual_stage = teacher_cfg.get("env_stage")
    if actual_stage != required_stage:
        raise ValueError(
            f"Teacher checkpoint stage mismatch: expected '{required_stage}', found '{actual_stage}'.\n"
            f"Teacher metadata: {params_path}"
        )
    print(f"[INFO] Teacher checkpoint stage validated: {required_stage}")


class _StartupTee:
    """Tee one stream (stdout or stderr) into a shared startup .log file for a limited window.

    After the deadline, the next write restores BOTH streams automatically via
    ``on_deadline`` (which calls :meth:`restore` on every tee).
    """

    def __init__(self, original, log_file, deadline, on_deadline):
        self._original = original
        self._file = log_file
        self._deadline = deadline
        self._on_deadline = on_deadline
        self._active = True

    def write(self, data: str) -> int:
        if self._active and time.time() >= self._deadline:
            self._on_deadline()
        if self._active:
            self._file.write(data)
            self._file.flush()
        self._original.write(data)
        return len(data)

    def flush(self) -> None:
        self._original.flush()

    def restore(self) -> None:
        if not self._active:
            return
        self._active = False
        if sys.stdout is self:
            sys.stdout = self._original
        if sys.stderr is self:
            sys.stderr = self._original
        self._file.flush()

    def fileno(self) -> int:
        return self._original.fileno()

    def isatty(self) -> bool:
        return self._original.isatty()

    def __getattr__(self, name):
        return getattr(self._original, name)


def _close_startup_tee(tees, log_file) -> None:
    """Restore all tee streams and close the shared log file (idempotent)."""
    for tee in tees:
        tee.restore()
    if log_file is not None and not log_file.closed:
        log_file.close()


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    # check for invalid combination of CPU device with distributed training
    if args_cli.distributed and args_cli.device is not None and "cpu" in args_cli.device:
        raise ValueError(
            "Distributed training is not supported when using CPU device. "
            "Please use GPU device (e.g., --device cuda) for distributed training."
        )

    # multi-gpu training configuration
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        # set seed to have diversity in different threads
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # The Ray Tune workflow extracts experiment name using the logging line below, hence, do not
    # change it (see PR #2346, comment-2819298849)
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    # set the IO descriptors export flag if requested
    if isinstance(env_cfg, ManagerBasedRLEnvCfg):
        env_cfg.export_io_descriptors = args_cli.export_io_descriptors
    else:
        logger.warning(
            "IO descriptors are only supported for manager based RL environments. No IO descriptors will be exported."
        )

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # save resume path before creating a new log_dir
    # NOTE: must run BEFORE the startup-log capture below creates the new run directory,
    # otherwise get_checkpoint_path (default run_dir=".*") would select the empty new run
    # and fail with "No checkpoints ... match 'model_.*.pt'".
    is_distillation = agent_cfg.algorithm.class_name in (
        "Distillation",
        "DistillationAlign",
        "DistillationDaggerAlign",
    )
    if agent_cfg.resume:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    elif is_distillation:
        teacher_log_root_path = log_root_path
        teacher_experiment_name = getattr(agent_cfg, "teacher_experiment_name", None)
        if teacher_experiment_name:
            teacher_log_root_path = os.path.abspath(
                os.path.join("logs", "rsl_rl", teacher_experiment_name)
            )
        resume_path = get_checkpoint_path(
            teacher_log_root_path,
            agent_cfg.load_run,
            agent_cfg.load_checkpoint,
        )

    required_teacher_stage = getattr(agent_cfg, "required_teacher_stage", None)
    if is_distillation and not agent_cfg.resume and required_teacher_stage:
        _validate_teacher_checkpoint_stage(resume_path, required_teacher_stage)

    # capture startup stdout/stderr into <log_dir>/train_startup.log for a short window
    startup_tees, startup_log_file = [], None
    if args_cli.startup_log_seconds > 0:
        os.makedirs(log_dir, exist_ok=True)
        startup_log_path = os.path.join(log_dir, "train_startup.log")
        startup_log_file = open(startup_log_path, "w", encoding="utf-8")
        startup_deadline = time.time() + args_cli.startup_log_seconds

        def _restore_all_startup_tees():
            for tee in startup_tees:
                tee.restore()

        startup_tees = [
            _StartupTee(sys.stdout, startup_log_file, startup_deadline, _restore_all_startup_tees),
            _StartupTee(sys.stderr, startup_log_file, startup_deadline, _restore_all_startup_tees),
        ]
        sys.stdout, sys.stderr = startup_tees
        print(
            f"[INFO] Capturing startup output to {startup_log_path} "
            f"for {args_cli.startup_log_seconds:.0f}s"
        )
        atexit.register(_close_startup_tee, startup_tees, startup_log_file)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    start_time = time.time()

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # create runner from rsl-rl
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # load the checkpoint
    if agent_cfg.resume or is_distillation:
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        runner.load(resume_path)

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    # run training
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    print(f"Training time: {round(time.time() - start_time, 2)} seconds")

    # stop capturing startup output (also restored automatically at exit)
    _close_startup_tee(startup_tees, startup_log_file)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
