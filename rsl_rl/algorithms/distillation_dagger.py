# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""DAgger-style distillation with persistent recurrent trajectory replay."""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.algorithms.distillation_align import DistillationAlign
from rsl_rl.storage.dagger_replay_buffer import DaggerReplayBuffer


class DistillationDaggerAlign(DistillationAlign):
    """Distill teacher actions on aggregated student trajectories.

    The learner drives the environment, the frozen teacher labels every visited
    state, and selected trajectories are retained in a sequence-level replay
    buffer. Each update combines the current rollout with historical replay and
    keeps replay training hidden states isolated from the environment rollout.
    """

    def __init__(
        self,
        policy,
        num_learning_epochs: int = 1,
        gradient_length: int = 15,
        learning_rate: float = 1e-3,
        max_grad_norm: float | None = None,
        loss_type: str = "mse",
        optimizer: str = "adam",
        device: str = "cpu",
        align_weight_depth: float = 1.0,
        align_weight_privilege: float = 1.0,
        replay_sequences_per_update: int = 64,
        replay_priority_ratio: float = 0.5,
        burn_in_steps: int = 10,
        replay_loss_weight: float = 1.0,
        multi_gpu_cfg: dict | None = None,
    ) -> None:
        super().__init__(
            policy=policy,
            num_learning_epochs=num_learning_epochs,
            gradient_length=gradient_length,
            learning_rate=learning_rate,
            max_grad_norm=max_grad_norm,
            loss_type=loss_type,
            optimizer=optimizer,
            device=device,
            align_weight_depth=align_weight_depth,
            align_weight_privilege=align_weight_privilege,
            multi_gpu_cfg=multi_gpu_cfg,
        )
        if replay_sequences_per_update <= 0:
            raise ValueError("replay_sequences_per_update must be positive.")
        if not 0.0 <= replay_priority_ratio <= 1.0:
            raise ValueError("replay_priority_ratio must be in [0.0, 1.0].")
        if burn_in_steps < 0:
            raise ValueError("burn_in_steps must be non-negative.")
        if replay_loss_weight < 0.0:
            raise ValueError("replay_loss_weight must be non-negative.")

        self.replay_sequences_per_update = replay_sequences_per_update
        self.replay_priority_ratio = replay_priority_ratio
        self.burn_in_steps = burn_in_steps
        self.replay_loss_weight = replay_loss_weight
        self.last_replay_sequences = 0
        self.last_replay_buffer_size = 0

        required_methods = ("get_student_hidden_state", "set_student_hidden_state")
        for method_name in required_methods:
            if not hasattr(policy, method_name):
                raise TypeError(
                    f"{type(policy).__name__} must implement {method_name}() for recurrent DAgger distillation."
                )

    def _compute_loss(
        self,
        obs: TensorDict,
        teacher_actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute action and latent-alignment losses for one time step."""
        actions = self.policy.act_inference(obs)
        behavior_loss = self.loss_fn(actions, teacher_actions)
        student_depth, student_priv = self.policy.get_student_latents()
        teacher_depth, teacher_priv = self.policy.get_teacher_latents(obs)
        align_depth = self.align_weight_depth * self.loss_fn(student_depth, teacher_depth)
        align_privilege = self.align_weight_privilege * self.loss_fn(student_priv, teacher_priv)
        total_loss = behavior_loss + align_depth + align_privilege
        return total_loss, behavior_loss, align_depth, align_privilege

    def _optimizer_step(self, loss: torch.Tensor) -> None:
        """Apply one truncated-BPTT optimizer step."""
        self.optimizer.zero_grad()
        loss.backward()
        if self.is_multi_gpu:
            self.reduce_parameters()
        if self.max_grad_norm:
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
        self.optimizer.step()
        self.policy.detach_hidden_states()

    def _update_replay(
        self,
        replay_buffer: DaggerReplayBuffer,
        means: dict[str, float],
    ) -> int:
        """Update the student on sampled historical trajectories."""
        if not replay_buffer.is_ready:
            return 0

        sample = replay_buffer.sample_sequences(
            num_sequences=self.replay_sequences_per_update,
            priority_ratio=self.replay_priority_ratio,
        )
        observations = sample["observations"].to(self.device)
        teacher_actions = sample["teacher_actions"].to(self.device)
        dones = sample["dones"].to(self.device)
        initial_hidden_state = sample["initial_hidden_states"].to(self.device)

        num_steps = observations.batch_size[0]
        if self.burn_in_steps >= num_steps:
            raise ValueError(
                f"burn_in_steps ({self.burn_in_steps}) must be smaller than replay sequence length ({num_steps})."
            )

        num_losses = 0
        for _ in range(self.num_learning_epochs):
            loss = None
            epoch_losses = 0
            self.policy.reset(hidden_states=(initial_hidden_state, None))
            self.policy.detach_hidden_states()

            with torch.no_grad():
                for step in range(self.burn_in_steps):
                    self.policy.act_inference(observations[step])
                    done = dones[step].view(-1)
                    self.policy.reset(done)
                    self.policy.detach_hidden_states(done)

            for step in range(self.burn_in_steps, num_steps):
                total_loss, behavior_loss, align_depth, align_privilege = self._compute_loss(
                    observations[step], teacher_actions[step]
                )
                replay_loss = self.replay_loss_weight * total_loss
                loss = replay_loss if loss is None else loss + replay_loss
                means["behavior_replay"] += behavior_loss.item()
                means["align_depth_replay"] += align_depth.item()
                means["align_privilege_replay"] += align_privilege.item()
                num_losses += 1
                epoch_losses += 1

                if epoch_losses % self.gradient_length == 0:
                    self._optimizer_step(loss)
                    loss = None

                done = dones[step].view(-1)
                self.policy.reset(done)
                self.policy.detach_hidden_states(done)

            if loss is not None:
                self._optimizer_step(loss)
        return num_losses

    def update(
        self,
        replay_buffer: DaggerReplayBuffer | None = None,
        rollout_initial_hidden_state: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Update on the current rollout and aggregated DAgger trajectories.

        Args:
            replay_buffer: Persistent DAgger replay buffer.
            rollout_initial_hidden_state: Student hidden state at the beginning
                of the current rollout.

        Returns:
            Scalar loss components for logging.
        """
        if rollout_initial_hidden_state is None:
            raise ValueError("rollout_initial_hidden_state is required for DAgger distillation.")

        self.num_updates += 1
        collection_hidden_state = self.policy.get_student_hidden_state(
            num_envs=self.storage.num_envs,
            clone=True,
        )
        means = {
            "behavior": 0.0,
            "align_depth": 0.0,
            "align_privilege": 0.0,
            "behavior_replay": 0.0,
            "align_depth_replay": 0.0,
            "align_privilege_replay": 0.0,
        }
        loss = None
        live_count = 0

        for _ in range(self.num_learning_epochs):
            epoch_losses = 0
            self.policy.reset(hidden_states=(rollout_initial_hidden_state, None))
            self.policy.detach_hidden_states()
            for obs, _, teacher_actions, _, dones, _, _, _ in self.storage.dagger_generator():
                total_loss, behavior_loss, align_depth, align_privilege = self._compute_loss(obs, teacher_actions)
                loss = total_loss if loss is None else loss + total_loss
                means["behavior"] += behavior_loss.item()
                means["align_depth"] += align_depth.item()
                means["align_privilege"] += align_privilege.item()
                live_count += 1
                epoch_losses += 1

                if epoch_losses % self.gradient_length == 0:
                    self._optimizer_step(loss)
                    loss = None

                done = dones.view(-1)
                self.policy.reset(done)
                self.policy.detach_hidden_states(done)

            if loss is not None:
                self._optimizer_step(loss)
                loss = None

        replay_count = 0
        if replay_buffer is not None:
            replay_count = self._update_replay(replay_buffer, means)
        self.last_replay_sequences = replay_count
        self.last_replay_buffer_size = len(replay_buffer) if replay_buffer is not None else 0

        self.storage.clear()
        self.policy.set_student_hidden_state(collection_hidden_state)
        self.policy.detach_hidden_states()
        self.last_hidden_states = self.policy.get_hidden_states()

        if live_count:
            for key in ("behavior", "align_depth", "align_privilege"):
                means[key] /= live_count
        if replay_count:
            for key in ("behavior_replay", "align_depth_replay", "align_privilege_replay"):
                means[key] /= replay_count

        return means
