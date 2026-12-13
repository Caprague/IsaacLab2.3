# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""On-policy runner for AME-2 attention student distillation."""

from __future__ import annotations

import os
import statistics
import time
from collections import deque

import torch

from rsl_rl.algorithms import AttentionDistillation
from rsl_rl.env import VecEnv
from rsl_rl.modules import StudentAttentionAME2
from rsl_rl.utils import store_code_state


class AttentionDistillationRunner:
    """Runner that trains a deployable AME-2 student from a frozen teacher."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        self.cfg = train_cfg
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]
        self.print_interval = self.cfg.get("print_interval", 100)

        obs = self.env.get_observations()
        self.alg = self._construct_algorithm(obs)

        self.log_dir = log_dir
        self.writer = None
        self.logger_type = self.cfg.get("logger", "tensorboard")
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.git_status_repos = []

    def _construct_algorithm(self, obs):
        policy_class = eval(self.policy_cfg.pop("class_name"))
        policy: StudentAttentionAME2 = policy_class(
            obs, self.cfg["obs_groups"], self.env.num_actions, **self.policy_cfg
        ).to(self.device)
        alg_class = eval(self.alg_cfg.pop("class_name"))
        alg: AttentionDistillation = alg_class(policy, device=self.device, **self.alg_cfg)
        alg.init_storage(
            "attention_distillation",
            self.env.num_envs,
            self.num_steps_per_env,
            obs,
            [self.env.num_actions],
        )
        return alg

    def _prepare_logging_writer(self) -> None:
        if self.log_dir is None or self.writer is not None:
            return
        if self.logger_type in ("neptune", "wandb"):
            raise ValueError("Only tensorboard logging is supported by AttentionDistillationRunner.")
        from torch.utils.tensorboard import SummaryWriter

        self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)

    def _visualize_attention(self) -> None:
        """Write AME-2 map attention to the teacher elevation scanner visualizer."""
        sensor = getattr(self.env.unwrapped.scene, "base_map_scanner", None)
        if sensor is None or not hasattr(sensor, "_set_vis_attention"):
            return
        attention = self.alg.policy.mha_attention_weights
        if attention.ndim < 4:
            return
        attention = attention.squeeze(-2)
        if attention.ndim != 3:
            return
        attention = attention.max(dim=1)[0]
        row_max = attention.max(dim=1, keepdim=True)[0].clamp_min(1.0e-8)
        attention = ((attention / row_max) * 100.0).round().long().clamp(0, 100)
        sensor._set_vis_attention(attention.flatten())

    def _log_episode_infos(self, episode_infos: list[dict], iteration: int) -> None:
        """Log reward, curriculum, termination and command statistics from the environment."""
        if self.writer is None:
            return
        keys = dict.fromkeys(key for info in episode_infos for key in info)
        for key in keys:
            values = [
                torch.as_tensor(info[key], device=self.device, dtype=torch.float32).detach().reshape(-1)
                for info in episode_infos
                if key in info
            ]
            values = [value for value in values if value.numel() > 0]
            if values:
                tag = key if "/" in key else f"Episode/{key}"
                self.writer.add_scalar(tag, torch.cat(values).mean().item(), iteration)

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        if not self.alg.policy.loaded_teacher:
            raise ValueError("Teacher model parameters not loaded.")
        self._prepare_logging_writer()

        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        obs = self.env.get_observations().to(self.device)
        self.alg.policy.train()
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations

        for iteration in range(start_iter, tot_iter):
            episode_infos = []
            start = time.time()
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    actions = self.alg.act(obs)
                    obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                    obs, rewards, dones = obs.to(self.device), rewards.to(self.device), dones.to(self.device)
                    self.alg.process_env_step(obs, rewards, dones, extras)
                    self._visualize_attention()
                    if self.log_dir is not None:
                        info = extras.get("episode", extras.get("log", {}))
                        # Snapshot values: environment managers may reuse their log dictionaries.
                        episode_infos.append(
                            {
                                key: value.detach().clone() if isinstance(value, torch.Tensor) else value
                                for key, value in info.items()
                            }
                        )
                        cur_reward_sum += rewards
                        cur_episode_length += 1
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0
                self.alg.compute_returns(obs)

            collection_time = time.time() - start
            start = time.time()
            loss_dict = self.alg.update()
            learn_time = time.time() - start
            self.current_learning_iteration = iteration

            if iteration % self.print_interval == 0:
                print(
                    f"[TRAIN] iter {iteration} | "
                    + " | ".join(f"{key}: {value:.4f}" for key, value in loss_dict.items())
                )

            if self.log_dir is not None and self.writer is not None:
                self._log_episode_infos(episode_infos, iteration)
                for key, value in loss_dict.items():
                    self.writer.add_scalar(f"Loss/{key}", value, iteration)
                self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, iteration)
                self.writer.add_scalar("Policy/mean_noise_std", self.alg.policy.action_std.mean().item(), iteration)
                if rewbuffer:
                    self.writer.add_scalar("Train/mean_reward", statistics.mean(rewbuffer), iteration)
                    self.writer.add_scalar("Train/mean_episode_length", statistics.mean(lenbuffer), iteration)
                self.writer.add_scalar("Perf/collection_time", collection_time, iteration)
                self.writer.add_scalar("Perf/learning_time", learn_time, iteration)
                if iteration % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f"model_{iteration}.pt"))

            if iteration == start_iter and self.log_dir is not None:
                store_code_state(self.log_dir, self.git_status_repos)

        if self.log_dir is not None:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def save(self, path: str, infos: dict | None = None) -> None:
        torch.save(
            {
                "model_state_dict": self.alg.policy.state_dict(),
                "optimizer_state_dict": self.alg.optimizer.state_dict(),
                "iter": self.current_learning_iteration,
                "infos": infos,
                "use_teacher_grid": bool(self.alg.policy.use_teacher_grid),
                "completion_ema": self.alg.completion_ema,
                "hold_counter": self.alg.hold_counter,
                "update_count": self.alg.update_count,
            },
            path,
        )

    def load(self, path: str, load_optimizer: bool = True, map_location: str | None = None) -> dict:
        loaded = torch.load(path, weights_only=False, map_location=map_location)
        resumed = self.alg.policy.load_state_dict(loaded["model_state_dict"])
        if resumed and load_optimizer and "optimizer_state_dict" in loaded:
            self.alg.optimizer.load_state_dict(loaded["optimizer_state_dict"])
        if resumed:
            self.current_learning_iteration = loaded["iter"]
            if "use_teacher_grid" in loaded:
                self.alg.policy.use_teacher_grid = bool(loaded["use_teacher_grid"])
            if "completion_ema" in loaded:
                self.alg.completion_ema = loaded["completion_ema"]
            if "hold_counter" in loaded:
                self.alg.hold_counter = loaded["hold_counter"]
            if "update_count" in loaded:
                self.alg.update_count = loaded["update_count"]
        return loaded.get("infos", {})

    def get_inference_policy(self, device: str | None = None):
        self.alg.policy.eval()
        if device is not None:
            self.alg.policy.to(device)
        return self.alg.policy.act_inference

    @property
    def mha_attention_weights(self) -> torch.Tensor:
        return self.alg.policy.mha_attention_weights

    @property
    def body_mask_weights(self) -> torch.Tensor:
        return self.alg.policy.body_mask

    def add_git_repo_to_log(self, repo_file_path: str) -> None:
        self.git_status_repos.append(repo_file_path)

