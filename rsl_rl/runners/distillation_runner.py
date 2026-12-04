# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os
import time
import torch
from collections import deque
from tensordict import TensorDict

import rsl_rl
from rsl_rl.algorithms import Distillation, DistillationAlign, DistillationDaggerAlign
from rsl_rl.env import VecEnv
from rsl_rl.modules import StudentTeacher, StudentTeacherRecurrent, StudentTeacherDepthImage, StudentTeacherDepthImageRecurrent
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.storage import DaggerReplayBuffer
from rsl_rl.utils import resolve_obs_groups, store_code_state


class DistillationRunner(OnPolicyRunner):
    """On-policy runner for training and evaluation of teacher-student training."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        self.cfg = train_cfg
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env

        # Check if multi-GPU is enabled
        self._configure_multi_gpu()

        # Store training configuration
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]

        # Teacher driving configuration (DAgger-style)
        self.teacher_driving = self.cfg.get("teacher_driving", False)
        self.teacher_driving_mode = self.cfg.get("teacher_driving_mode", "all")
        self.teacher_driving_switch_iter = self.cfg.get("teacher_driving_switch_iter", 0)
        self.teacher_driving_ratio = float(self.cfg.get("teacher_driving_ratio", 0.0))
        if self.teacher_driving_mode not in ("all", "mixed"):
            raise ValueError(
                f"Unknown teacher_driving_mode: {self.teacher_driving_mode}. "
                "Should be 'all' or 'mixed'."
            )
        if not 0.0 <= self.teacher_driving_ratio <= 1.0:
            raise ValueError(
                f"teacher_driving_ratio must be in [0.0, 1.0], got {self.teacher_driving_ratio}."
            )

        # Query observations from environment for algorithm construction
        obs = self.env.get_observations()
        self.cfg["obs_groups"] = resolve_obs_groups(obs, self.cfg["obs_groups"], default_sets=["teacher"])
        print("[INFO] Resolved obs groups and shapes:")
        for group_name, group_list in self.cfg["obs_groups"].items():
            shapes = {g: list(obs[g].shape) for g in group_list if g in obs}
            print(f"  {group_name}: {group_list} -> {shapes}")
        self.print_interval = self.cfg.get("print_interval", 100)

        # Create the algorithm
        self.alg = self._construct_algorithm(obs)

        # Optional recurrent DAgger replay
        self.dagger_cfg = self.cfg.get("dagger_replay")
        self.dagger_enabled = bool(self.dagger_cfg and self.dagger_cfg.get("enabled", False))
        self.replay_buffer: DaggerReplayBuffer | None = None
        uses_dagger_algorithm = isinstance(self.alg, DistillationDaggerAlign)
        if self.dagger_enabled != uses_dagger_algorithm:
            raise ValueError(
                "dagger_replay.enabled and the distillation algorithm must both be configured for DAgger."
            )
        if self.dagger_enabled:
            if self.is_distributed:
                raise ValueError("DAgger replay currently supports single-GPU training only.")
            if self.teacher_driving:
                raise ValueError(
                    "DAgger replay requires student-driven rollouts. Set teacher_driving=False for standard DAgger."
                )
            self.replay_buffer = DaggerReplayBuffer(
                capacity_sequences=self.dagger_cfg["capacity_sequences"],
                store_dtype=self.dagger_cfg["store_dtype"],
                device="cpu",
            )

        # Decide whether to disable logging
        # Note: We only log from the process with rank 0 (main process)
        self.disable_logs = self.is_distributed and self.gpu_global_rank != 0

        # Logging
        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.git_status_repos = [rsl_rl.__file__]

    def load(self, path: str, load_optimizer: bool = True, map_location: str | None = None) -> dict:
        """Load model checkpoint, including pretrained teacher encoder weights.

        Extends ``OnPolicyRunner.load()`` to also load the teacher scan encoder
        weights (``scan_encoder.*`` keys, trained jointly inside the teacher policy
        during PPO). These weights are loaded and frozen for distillation training.

        When loading from a teacher PPO checkpoint (``resumed_training == False``),
        the encoder weights are loaded from the top-level checkpoint keys.
        When resuming from a distillation checkpoint (``resumed_training == True``),
        the encoders are already part of ``model_state_dict`` and need no separate
        loading.

        Args:
            path: Path to the checkpoint file.
            load_optimizer: Whether to load the optimizer state. Defaults to ``True``.
            map_location: Device to map tensors to. Defaults to ``None``.

        Returns:
            The ``infos`` dict from the checkpoint.

        """
        loaded_dict = torch.load(path, weights_only=False, map_location=map_location)

        # Load model (teacher MLP from PPO, or full student from distillation checkpoint)
        resumed_training = self.alg.policy.load_state_dict(loaded_dict["model_state_dict"])
        print(f"[INFO] Loading checkpoint: {path}")
        print(f"  checkpoint_iter: {loaded_dict.get('iter', 'N/A')}  resumed_training: {resumed_training}")
        model_keys = list(loaded_dict.get("model_state_dict", {}).keys())
        print(
            "  keys -> actor: {}, scan_encoder: {}, privilege_encoder: {}, student: {}".format(
                sum(1 for k in model_keys if "actor." in k),
                sum(1 for k in model_keys if "scan_encoder." in k),
                sum(1 for k in model_keys if "privilege_encoder." in k),
                sum(1 for k in model_keys if "student" in k),
            )
        )

        # Load optimizer if resuming from a distillation checkpoint
        if load_optimizer and resumed_training and "optimizer_state_dict" in loaded_dict:
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
        if resumed_training:
            self.current_learning_iteration = loaded_dict["iter"]

        if self.replay_buffer is not None and self.dagger_cfg.get("load_replay", True):
            replay_path = os.path.join(os.path.dirname(path), "dagger_replay.pt")
            if os.path.isfile(replay_path):
                self.replay_buffer.load_state_dict(torch.load(replay_path, weights_only=False, map_location="cpu"))
                print(f"[INFO] Loaded DAgger replay buffer from: {replay_path}")

        return loaded_dict.get("infos", {})

    def save(self, path: str, infos: dict | None = None) -> None:
        """Save the model and, when enabled, the separate DAgger replay buffer."""
        super().save(path, infos)
        if self.replay_buffer is not None and self.dagger_cfg.get("save_replay", True):
            replay_path = os.path.join(os.path.dirname(path), "dagger_replay.pt")
            torch.save(self.replay_buffer.state_dict(), replay_path)

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        # Initialize writer
        self._prepare_logging_writer()
        # Check if teacher is loaded
        if not self.alg.policy.loaded_teacher:
            raise ValueError("Teacher model parameters not loaded. Please load a teacher model to distill.")

        # Randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        # Start learning
        obs = self.env.get_observations().to(self.device)
        self.train_mode()  # switch to train mode (for dropout for example)

        # Book keeping
        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # Ensure all parameters are in-synced
        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()

        # Start training
        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        for it in range(start_iter, tot_iter):
            start = time.time()
            rollout_initial_hidden_state = None
            if self.dagger_enabled:
                rollout_initial_hidden_state = self.alg.policy.get_student_hidden_state(
                    num_envs=self.env.num_envs, clone=True
                ).to(self.device)
            # (Re-)sample the teacher-driven environment mask for mixed mode (per rollout)
            teacher_driving_mask = None
            if self.teacher_driving and self.teacher_driving_mode == "mixed":
                teacher_driving_mask = self._sample_teacher_driving_mask()
                if it == start_iter:
                    print(
                        f"[INFO] Mixed teacher driving enabled: "
                        f"{teacher_driving_mask.sum().item()}/{self.env.num_envs} envs "
                        f"teacher-driven (ratio {self.teacher_driving_ratio:.2f})"
                    )
            # Switch logging for teacher-to-student driving transition (legacy "all" mode)
            if self.teacher_driving and self.teacher_driving_mode == "all" and it == self.teacher_driving_switch_iter:
                print(f"[INFO] Switching from teacher driving to student driving at iteration {it}")
            # Rollout
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    # Sample actions
                    if self.teacher_driving and self.teacher_driving_mode == "mixed":
                        actions = self.alg.mixed_act(obs, teacher_driving_mask)
                    elif self.teacher_driving and it < self.teacher_driving_switch_iter:
                        actions = self.alg.teacher_act(obs)
                    else:
                        actions = self.alg.act(obs)
                    terrain_levels = self._get_terrain_levels()
                    # Step the environment
                    obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                    # Move to device
                    obs, rewards, dones = (obs.to(self.device), rewards.to(self.device), dones.to(self.device))
                    # Process the step
                    self.alg.process_env_step(obs, rewards, dones, extras, terrain_levels=terrain_levels)
                    # Book keeping
                    if self.log_dir is not None:
                        if "episode" in extras:
                            ep_infos.append(extras["episode"])
                        elif "log" in extras:
                            ep_infos.append(extras["log"])
                        # Update rewards
                        cur_reward_sum += rewards
                        # Update episode length
                        cur_episode_length += 1
                        # Clear data for completed episodes
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0

                stop = time.time()
                collection_time = stop - start
                start = stop

            # Update policy
            if self.dagger_enabled:
                assert self.replay_buffer is not None
                self.replay_buffer.add_rollout(
                    rollout=self.alg.storage,
                    initial_hidden_state=rollout_initial_hidden_state,
                    keep_sequences=self.dagger_cfg["keep_per_iteration"],
                    policy_iteration=it,
                    difficult_ratio=self.dagger_cfg["difficult_ratio"],
                )
                loss_dict = self.alg.update(
                    replay_buffer=self.replay_buffer,
                    rollout_initial_hidden_state=rollout_initial_hidden_state,
                )
            else:
                loss_dict = self.alg.update()

            if it % self.print_interval == 0:
                total_timesteps = (it + 1) * self.num_steps_per_env * self.env.num_envs
                print(
                    f"[TRAIN] iter {it} | timesteps {total_timesteps} | "
                    + " | ".join(f"{k}: {v:.4f}" for k, v in loss_dict.items())
                )

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it

            if self.log_dir is not None and not self.disable_logs:
                # Log information
                self.log(locals())
                if self.dagger_enabled:
                    self.writer.add_scalar("Dagger/replay_size", len(self.replay_buffer), it)
                    self.writer.add_scalar("Dagger/replay_sequences_sampled", self.alg.last_replay_sequences, it)
                    self.writer.add_scalar(
                        "Dagger/mean_action_error",
                        self.alg.storage.action_error_norm.mean().item(),
                        it,
                    )
                    self.writer.add_scalar(
                        "Dagger/teacher_drive_ratio",
                        self.alg.storage.teacher_drive_mask.float().mean().item(),
                        it,
                    )
                # Save model
                if it % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

            # Clear episode infos
            ep_infos.clear()
            # Save code state
            if it == start_iter and not self.disable_logs:
                # Obtain all the diff files
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
                # If possible store them to wandb or neptune
                if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

        # Save the final model after training
        if self.log_dir is not None and not self.disable_logs:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def _sample_teacher_driving_mask(self) -> torch.Tensor:
        """Sample a boolean mask selecting environments driven by the teacher (mixed mode).

        The mask is re-sampled at the start of every rollout so that the teacher-driven
        subset changes over training while the proportion stays at
        ``teacher_driving_ratio``.

        Returns:
            Boolean mask of shape ``[num_envs]``.
        """
        return torch.rand(self.env.num_envs, device=self.device) < self.teacher_driving_ratio

    def _get_terrain_levels(self) -> torch.Tensor | None:
        """Return current terrain levels when the environment exposes them."""
        try:
            terrain_levels = self.env.unwrapped.scene.terrain.terrain_levels
        except AttributeError:
            return None
        return terrain_levels.to(device=self.device, dtype=torch.float32).view(-1, 1)

    def _construct_algorithm(self, obs: TensorDict) -> Distillation:
        """Construct the distillation algorithm."""
        # Initialize the policy
        student_teacher_class = eval(self.policy_cfg.pop("class_name"))
        student_teacher: StudentTeacher | StudentTeacherRecurrent | StudentTeacherDepthImage | StudentTeacherDepthImageRecurrent = student_teacher_class(
            obs, self.cfg["obs_groups"], self.env.num_actions, **self.policy_cfg
        ).to(self.device)

        # Initialize the algorithm
        alg_class = eval(self.alg_cfg.pop("class_name"))
        alg: Distillation = alg_class(
            student_teacher, device=self.device, **self.alg_cfg, multi_gpu_cfg=self.multi_gpu_cfg
        )

        # Initialize the storage
        alg.init_storage(
            "distillation",
            self.env.num_envs,
            self.num_steps_per_env,
            obs,
            [self.env.num_actions],
        )

        return alg
