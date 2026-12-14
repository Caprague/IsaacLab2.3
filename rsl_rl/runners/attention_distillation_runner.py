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
        self.print_interval = max(1, int(self.cfg.get("print_interval", 1)))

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
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        # Episode / curriculum / reward-term infos published by the env managers
        # through `extras["log"]`. Collected per rollout step and averaged at
        # the end of the iteration, mirroring `OnPolicyRunner`.
        ep_infos: list[dict] = []
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations

        for iteration in range(start_iter, tot_iter):
            start = time.time()
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    actions = self.alg.act(obs)
                    obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                    obs, rewards, dones = obs.to(self.device), rewards.to(self.device), dones.to(self.device)
                    self.alg.process_env_step(obs, rewards, dones, extras)
                    self._visualize_attention()
                    if self.log_dir is not None:
                        if "episode" in extras:
                            ep_infos.append(extras["episode"])
                        elif "log" in extras:
                            ep_infos.append(extras["log"])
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
            self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
            self.tot_time += collection_time + learn_time

            ep_stats = self._reduce_episode_infos(ep_infos)

            if iteration % self.print_interval == 0 or iteration == tot_iter - 1:
                self.log(
                    {
                        "it": iteration,
                        "tot_iter": tot_iter,
                        "start_iter": start_iter,
                        "num_learning_iterations": num_learning_iterations,
                        "collection_time": collection_time,
                        "learn_time": learn_time,
                        "loss_dict": loss_dict,
                        "rewbuffer": rewbuffer,
                        "lenbuffer": lenbuffer,
                        "ep_stats": ep_stats,
                    }
                )

            if self.log_dir is not None and self.writer is not None:
                for key, value in loss_dict.items():
                    self.writer.add_scalar(f"Loss/{key}", value, iteration)
                self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, iteration)
                self.writer.add_scalar("Policy/mean_noise_std", self.alg.policy.action_std.mean().item(), iteration)
                if rewbuffer:
                    self.writer.add_scalar("Train/mean_reward", statistics.mean(rewbuffer), iteration)
                    self.writer.add_scalar("Train/mean_episode_length", statistics.mean(lenbuffer), iteration)
                self.writer.add_scalar("Perf/collection_time", collection_time, iteration)
                self.writer.add_scalar("Perf/learning_time", learn_time, iteration)
                self.writer.add_scalar(
                    "Perf/total_fps",
                    int(self.num_steps_per_env * self.env.num_envs / max(collection_time + learn_time, 1.0e-9)),
                    iteration,
                )
                for key, value in ep_stats.items():
                    self.writer.add_scalar(key, value, iteration)
                if iteration % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f"model_{iteration}.pt"))

            ep_infos.clear()

            if iteration == start_iter and self.log_dir is not None:
                store_code_state(self.log_dir, self.git_status_repos)

        if self.log_dir is not None:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def _reduce_episode_infos(self, ep_infos: list[dict]) -> dict[str, float]:
        """Average the per-step env log entries collected during one iteration.

        The managers publish `Episode_Reward/*`, `Curriculum/*`,
        `Episode_Termination/*` and `Metrics/*` tensors through
        `extras["log"]`; this reduces them to one scalar per key.
        """
        if not ep_infos:
            return {}
        stats: dict[str, float] = {}
        for key in ep_infos[0]:
            values = []
            for ep_info in ep_infos:
                if key not in ep_info:
                    continue
                value = ep_info[key]
                if not isinstance(value, torch.Tensor):
                    value = torch.tensor([float(value)], device=self.device)
                if value.ndim == 0:
                    value = value.unsqueeze(0)
                values.append(value.reshape(-1).to(self.device).float())
            if not values:
                continue
            stats[key] = torch.mean(torch.cat(values)).item()
        return stats

    def log(self, locs: dict, width: int = 80, pad: int = 35) -> None:
        """Print one training iteration in the standard rsl_rl block layout."""
        collection_size = self.num_steps_per_env * self.env.num_envs
        iteration_time = locs["collection_time"] + locs["learn_time"]

        mean_std = self.alg.policy.action_std.mean()
        fps = int(collection_size / max(iteration_time, 1.0e-9))

        header = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "
        log_string = f"{'#' * width}\n{header.center(width, ' ')}\n\n"
        log_string += (
            f"{'Computation:':>{pad}} {fps:.0f} steps/s "
            f"(collection: {locs['collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"
        )
        log_string += f"{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"
        for key, value in locs["loss_dict"].items():
            log_string += f"{f'Mean {key} loss:':>{pad}} {value:.4f}\n"
        if locs["rewbuffer"]:
            log_string += f"{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"
            log_string += f"{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"
        ep_stats = locs.get("ep_stats") or {}
        if ep_stats:
            log_string += f"{'-' * width}\n"
            for key, value in ep_stats.items():
                log_string += f"{f'{key}:':>{pad}} {value:.4f}\n"

        log_string += f"{'-' * width}\n"
        log_string += f"{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"
        log_string += f"{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"
        log_string += f"{'Time elapsed:':>{pad}} {time.strftime('%H:%M:%S', time.gmtime(self.tot_time))}\n"
        remaining = locs["tot_iter"] - locs["it"] - 1
        if remaining > 0:
            completed = locs["it"] - locs["start_iter"] + 1
            eta = self.tot_time / max(completed, 1) * remaining
            log_string += f"{'ETA:':>{pad}} {time.strftime('%H:%M:%S', time.gmtime(eta))}\n"
        if torch.cuda.is_available():
            gib = 1024.0**3
            log_string += (
                f"{'Peak CUDA memory:':>{pad}} "
                f"{torch.cuda.max_memory_allocated() / gib:.2f} GiB allocated / "
                f"{torch.cuda.max_memory_reserved() / gib:.2f} GiB reserved\n"
            )

        print(log_string, flush=True)

    def save(self, path: str, infos: dict | None = None) -> None:
        torch.save(
            {
                "model_state_dict": self.alg.policy.state_dict(),
                "optimizer_state_dict": self.alg.optimizer.state_dict(),
                "iter": self.current_learning_iteration,
                "infos": infos,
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
            self.tot_timesteps = self.current_learning_iteration * self.num_steps_per_env * self.env.num_envs
        return loaded.get("infos", {})

    def get_inference_policy(self, device: str | None = None):
        self.alg.policy.eval()
        if device is not None:
            self.alg.policy.to(device)
        return self.alg.policy.act_inference

    @property
    def mha_attention_weights(self) -> torch.Tensor:
        return self.alg.policy.mha_attention_weights

    def add_git_repo_to_log(self, repo_file_path: str) -> None:
        self.git_status_repos.append(repo_file_path)

