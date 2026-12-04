# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sequence-level replay buffer for recurrent DAgger distillation."""

from __future__ import annotations

import math
from typing import Any

import torch
from tensordict import TensorDict

from .rollout_storage import RolloutStorage


class DaggerReplayBuffer:
    """Bounded CPU replay buffer that preserves recurrent trajectory structure.

    Each slot stores one environment trajectory, including observations, teacher
    actions, student actions, done flags, terrain levels and the student hidden
    state at the beginning of the trajectory.

    Args:
        capacity_sequences: Maximum number of trajectories to retain.
        store_dtype: Floating-point storage dtype. ``float16`` halves the depth
            image memory footprint.
        device: Device used for the CPU-side replay tensors. Defaults to ``"cpu"``.
    """

    def __init__(
        self,
        capacity_sequences: int,
        store_dtype: str = "float16",
        device: str = "cpu",
    ) -> None:
        if capacity_sequences <= 0:
            raise ValueError(f"capacity_sequences must be positive, got {capacity_sequences}.")
        if store_dtype not in ("float16", "float32"):
            raise ValueError(f"Unsupported store_dtype: {store_dtype}. Use 'float16' or 'float32'.")

        self.capacity_sequences = capacity_sequences
        self.store_dtype = torch.float16 if store_dtype == "float16" else torch.float32
        self.device = torch.device(device)

        self.observations: TensorDict | None = None
        self.executed_actions: torch.Tensor | None = None
        self.teacher_actions: torch.Tensor | None = None
        self.student_actions: torch.Tensor | None = None
        self.dones: torch.Tensor | None = None
        self.teacher_drive_mask: torch.Tensor | None = None
        self.action_error_norm: torch.Tensor | None = None
        self.terrain_level: torch.Tensor | None = None
        self.initial_hidden_states: torch.Tensor | None = None
        self.priorities = torch.zeros(capacity_sequences, dtype=torch.float32, device=self.device)
        self.policy_iterations = torch.full((capacity_sequences,), -1, dtype=torch.long, device=self.device)
        self.valid = torch.zeros(capacity_sequences, dtype=torch.bool, device=self.device)
        self._write_index = 0
        self._size = 0
        self.num_transitions = -1

    def __len__(self) -> int:
        return self._size

    @property
    def is_ready(self) -> bool:
        """Whether at least one trajectory has been stored."""
        return self._size > 0

    def _allocate(self, rollout: RolloutStorage, initial_hidden_state: torch.Tensor) -> None:
        """Allocate replay tensors from the first rollout."""
        if len(rollout.observations.batch_size) != 2:
            raise ValueError(
                "Expected rollout observations with batch shape [T, N], "
                f"got {rollout.observations.batch_size}."
            )

        num_transitions, num_envs = rollout.observations.batch_size
        self.num_transitions = int(num_transitions)

        observation_tensors: dict[str, torch.Tensor] = {}
        for key, value in rollout.observations.items():
            stored_dtype = self.store_dtype if value.is_floating_point() else value.dtype
            observation_tensors[key] = torch.empty(
                self.capacity_sequences,
                num_transitions,
                *value.shape[2:],
                dtype=stored_dtype,
                device=self.device,
            )
        self.observations = TensorDict(
            observation_tensors,
            batch_size=[self.capacity_sequences, num_transitions],
            device=self.device,
        )

        action_shape = rollout.actions.shape[2:]
        self.executed_actions = torch.empty(
            self.capacity_sequences, num_transitions, *action_shape, dtype=torch.float32, device=self.device
        )
        self.teacher_actions = torch.empty_like(self.executed_actions)
        self.student_actions = torch.empty_like(self.executed_actions)
        self.dones = torch.empty(
            self.capacity_sequences, num_transitions, 1, dtype=rollout.dones.dtype, device=self.device
        )
        self.teacher_drive_mask = torch.empty(
            self.capacity_sequences, num_transitions, 1, dtype=torch.bool, device=self.device
        )
        self.action_error_norm = torch.empty(
            self.capacity_sequences, num_transitions, 1, dtype=torch.float32, device=self.device
        )
        self.terrain_level = torch.empty(
            self.capacity_sequences, num_transitions, 1, dtype=torch.float32, device=self.device
        )
        self.initial_hidden_states = torch.empty(
            self.capacity_sequences,
            initial_hidden_state.shape[0],
            initial_hidden_state.shape[-1],
            dtype=torch.float32,
            device=self.device,
        )

        # Validate that the replay initializes on the expected number of environments.
        if initial_hidden_state.shape[1] != num_envs:
            raise ValueError(
                f"Hidden-state batch size ({initial_hidden_state.shape[1]}) does not match "
                f"rollout environments ({num_envs})."
            )

    def _select_environment_ids(
        self,
        rollout: RolloutStorage,
        keep_sequences: int,
        difficult_ratio: float,
    ) -> torch.Tensor:
        """Select difficult and random trajectories from a rollout."""
        num_envs = rollout.num_envs
        keep_sequences = min(max(1, int(keep_sequences)), num_envs)
        difficult_ratio = min(max(float(difficult_ratio), 0.0), 1.0)

        action_error = rollout.action_error_norm.mean(dim=0).squeeze(-1)
        terrain_level = rollout.terrain_level.mean(dim=0).squeeze(-1)
        priority = action_error.float() + 0.05 * terrain_level.float()

        num_difficult = min(int(math.ceil(keep_sequences * difficult_ratio)), keep_sequences)
        selected: list[torch.Tensor] = []
        if num_difficult > 0:
            selected.append(torch.topk(priority, k=num_difficult, largest=True).indices)

        remaining = keep_sequences - num_difficult
        if remaining > 0:
            selected_values = selected[0] if selected else torch.empty(0, dtype=torch.long, device=priority.device)
            available_mask = torch.ones(num_envs, dtype=torch.bool, device=priority.device)
            if selected_values.numel() > 0:
                available_mask[selected_values] = False
            available_ids = torch.nonzero(available_mask, as_tuple=False).squeeze(-1)
            random_order = torch.randperm(available_ids.numel(), device=priority.device)
            selected.append(available_ids[random_order[:remaining]])

        return torch.cat(selected)

    def add_rollout(
        self,
        rollout: RolloutStorage,
        initial_hidden_state: torch.Tensor,
        keep_sequences: int,
        policy_iteration: int,
        difficult_ratio: float = 0.5,
    ) -> int:
        """Select and append trajectories from a completed rollout.

        Args:
            rollout: Completed recurrent distillation rollout.
            initial_hidden_state: Student hidden state before the rollout, shaped
                ``[num_layers, num_envs, hidden_dim]``.
            keep_sequences: Number of environment trajectories to retain.
            policy_iteration: Iteration that generated the rollout.
            difficult_ratio: Fraction selected by action-error/terrain priority.

        Returns:
            Number of stored trajectories.
        """
        if self.observations is None:
            self._allocate(rollout, initial_hidden_state)
        elif rollout.num_transitions_per_env != self.num_transitions:
            raise ValueError(
                f"Replay rollout length ({rollout.num_transitions_per_env}) does not match "
                f"stored length ({self.num_transitions})."
            )

        selected_env_ids = self._select_environment_ids(rollout, keep_sequences, difficult_ratio)
        action_error = rollout.action_error_norm.mean(dim=0).squeeze(-1)
        terrain_level = rollout.terrain_level.mean(dim=0).squeeze(-1)

        for env_id_tensor in selected_env_ids:
            env_id = int(env_id_tensor.item())
            slot = self._write_index

            assert self.observations is not None
            for key, value in rollout.observations.items():
                stored_dtype = self.observations[key].dtype
                self.observations[key][slot].copy_(value[:, env_id].to(device=self.device, dtype=stored_dtype))
            self.executed_actions[slot].copy_(rollout.actions[:, env_id].to(self.device))
            self.teacher_actions[slot].copy_(rollout.privileged_actions[:, env_id].to(self.device))
            self.student_actions[slot].copy_(rollout.student_actions[:, env_id].to(self.device))
            self.dones[slot].copy_(rollout.dones[:, env_id].to(self.device))
            self.teacher_drive_mask[slot].copy_(rollout.teacher_drive_mask[:, env_id].to(self.device))
            self.action_error_norm[slot].copy_(rollout.action_error_norm[:, env_id].to(self.device))
            self.terrain_level[slot].copy_(rollout.terrain_level[:, env_id].to(self.device))
            self.initial_hidden_states[slot].copy_(initial_hidden_state[:, env_id].to(self.device))
            self.priorities[slot] = action_error[env_id].float().to(self.device) + 0.05 * terrain_level[
                env_id
            ].float().to(self.device)
            self.policy_iterations[slot] = policy_iteration
            self.valid[slot] = True

            self._write_index = (self._write_index + 1) % self.capacity_sequences
            self._size = min(self._size + 1, self.capacity_sequences)

        return selected_env_ids.numel()

    def sample_sequences(
        self,
        num_sequences: int,
        priority_ratio: float = 0.5,
    ) -> dict[str, Any]:
        """Sample a batch of complete trajectories.

        Args:
            num_sequences: Number of trajectories to sample.
            priority_ratio: Fraction sampled proportionally to stored priority.

        Returns:
            A batch dictionary. Observation tensors are time-major ``[T, S]``.
        """
        if not self.is_ready:
            raise RuntimeError("Cannot sample from an empty DAgger replay buffer.")

        valid_ids = torch.nonzero(self.valid, as_tuple=False).squeeze(-1)
        num_sequences = min(max(1, int(num_sequences)), valid_ids.numel())
        priority_ratio = min(max(float(priority_ratio), 0.0), 1.0)
        num_priority = min(int(round(num_sequences * priority_ratio)), num_sequences)

        sampled_groups: list[torch.Tensor] = []
        if num_priority > 0:
            weights = self.priorities[valid_ids].clamp_min(1.0e-6)
            priority_positions = torch.multinomial(weights, num_priority, replacement=False)
            sampled_groups.append(valid_ids[priority_positions])

        num_random = num_sequences - num_priority
        if num_random > 0:
            selected = sampled_groups[0] if sampled_groups else torch.empty(0, dtype=torch.long)
            available_mask = self.valid.clone()
            if selected.numel() > 0:
                available_mask[selected] = False
            random_ids = torch.nonzero(available_mask, as_tuple=False).squeeze(-1)
            random_order = torch.randperm(random_ids.numel())
            sampled_groups.append(random_ids[random_order[:num_random]])

        indices = torch.cat(sampled_groups).to(self.device)
        observations = self._observation_batch(indices)
        return {
            "observations": observations,
            "executed_actions": self.executed_actions[indices].transpose(0, 1),
            "teacher_actions": self.teacher_actions[indices].transpose(0, 1),
            "student_actions": self.student_actions[indices].transpose(0, 1),
            "dones": self.dones[indices].transpose(0, 1),
            "teacher_drive_mask": self.teacher_drive_mask[indices].transpose(0, 1),
            "action_error_norm": self.action_error_norm[indices].transpose(0, 1),
            "terrain_level": self.terrain_level[indices].transpose(0, 1),
            "initial_hidden_states": self.initial_hidden_states[indices].transpose(0, 1),
            "priorities": self.priorities[indices],
            "policy_iterations": self.policy_iterations[indices],
        }

    def _observation_batch(self, indices: torch.Tensor) -> TensorDict:
        """Build a time-major observation batch for sampled sequence indices."""
        assert self.observations is not None
        selected = self.observations[indices]
        tensors: dict[str, torch.Tensor] = {}
        for key, value in selected.items():
            value = value.transpose(0, 1)
            if value.is_floating_point():
                value = value.float()
            tensors[key] = value
        return TensorDict(tensors, batch_size=[self.num_transitions, indices.numel()], device=self.device)

    def state_dict(self) -> dict[str, Any]:
        """Return a serializable replay state."""
        return {
            "capacity_sequences": self.capacity_sequences,
            "store_dtype": str(self.store_dtype).replace("torch.", ""),
            "num_transitions": self.num_transitions,
            "write_index": self._write_index,
            "size": self._size,
            "observations": self.observations,
            "executed_actions": self.executed_actions,
            "teacher_actions": self.teacher_actions,
            "student_actions": self.student_actions,
            "dones": self.dones,
            "teacher_drive_mask": self.teacher_drive_mask,
            "action_error_norm": self.action_error_norm,
            "terrain_level": self.terrain_level,
            "initial_hidden_states": self.initial_hidden_states,
            "priorities": self.priorities,
            "policy_iterations": self.policy_iterations,
            "valid": self.valid,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore a replay state produced by :meth:`state_dict`."""
        if state_dict["capacity_sequences"] != self.capacity_sequences:
            raise ValueError(
                f"Replay capacity mismatch: checkpoint={state_dict['capacity_sequences']}, "
                f"configured={self.capacity_sequences}."
            )
        self.num_transitions = state_dict["num_transitions"]
        self._write_index = state_dict["write_index"]
        self._size = state_dict["size"]
        self.observations = state_dict["observations"].to(self.device)
        self.executed_actions = state_dict["executed_actions"].to(self.device)
        self.teacher_actions = state_dict["teacher_actions"].to(self.device)
        self.student_actions = state_dict["student_actions"].to(self.device)
        self.dones = state_dict["dones"].to(self.device)
        self.teacher_drive_mask = state_dict["teacher_drive_mask"].to(self.device)
        self.action_error_norm = state_dict["action_error_norm"].to(self.device)
        self.terrain_level = state_dict["terrain_level"].to(self.device)
        self.initial_hidden_states = state_dict["initial_hidden_states"].to(self.device)
        self.priorities = state_dict["priorities"].to(self.device)
        self.policy_iterations = state_dict["policy_iterations"].to(self.device)
        self.valid = state_dict["valid"].to(self.device)
