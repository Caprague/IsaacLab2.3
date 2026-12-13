# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO distillation with action and map-embedding alignment for AME-2 students."""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_optimizer


class AttentionDistillation:
    """On-policy PPO plus teacher supervision for the AME-2 student."""

    def __init__(
        self,
        policy,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.01,
        learning_rate: float = 1e-3,
        max_grad_norm: float = 1.0,
        use_clipped_value_loss: bool = True,
        schedule: str = "adaptive",
        desired_kl: float = 0.01,
        action_distill_weight: float = 1.0,
        state_align_weight: float = 0.5,
        embed_distill_weight: float = 1.0,
        loss_type: str = "mse",
        optimizer: str = "adam",
        completion_grid_weight: float = 1.0,
        completion_body_weight: float = 0.1,
        completion_conf_weight: float = 0.5,
        completion_conf_error_margin: float = 0.1,
        completion_switch_warmup_iters: int = 500,
        completion_switch_threshold: float = 0.05,
        completion_switch_ema_decay: float = 0.99,
        completion_switch_min_hold_iters: int = 100,
        teacher_scan_group: str = "mapScans",
        body_label_group: str = "mid360_body_label",
        device: str = "cpu",
        **kwargs,
    ) -> None:
        self.device = device
        self.policy = policy.to(device)
        self.storage: RolloutStorage | None = None
        self.transition = RolloutStorage.Transition()

        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.clip_param = clip_param
        self.gamma = gamma
        self.lam = lam
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.learning_rate = learning_rate
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.schedule = schedule
        self.desired_kl = desired_kl
        self.action_distill_weight = action_distill_weight
        self.state_align_weight = state_align_weight
        self.embed_distill_weight = embed_distill_weight
        self.completion_grid_weight = completion_grid_weight
        self.completion_body_weight = completion_body_weight
        self.completion_conf_weight = completion_conf_weight
        self.completion_conf_error_margin = completion_conf_error_margin
        self.completion_switch_warmup_iters = completion_switch_warmup_iters
        self.completion_switch_threshold = completion_switch_threshold
        self.completion_switch_ema_decay = completion_switch_ema_decay
        self.completion_switch_min_hold_iters = completion_switch_min_hold_iters
        self.teacher_scan_group = teacher_scan_group
        self.body_label_group = body_label_group

        self.update_count = 0
        self.completion_ema: float | None = None
        self.hold_counter = 0

        loss_fns = {"mse": nn.functional.mse_loss, "huber": nn.functional.huber_loss}
        if loss_type not in loss_fns:
            raise ValueError(f"Unknown loss type: {loss_type}")
        self.loss_fn = loss_fns[loss_type]

        student_parameters = [
            parameter
            for name, parameter in policy.named_parameters()
            if name.startswith("student_") or name == "std" or name == "log_std"
        ]
        self.optimizer = resolve_optimizer(optimizer)(student_parameters, lr=learning_rate)

    def init_storage(
        self,
        training_type: str,
        num_envs: int,
        num_transitions_per_env: int,
        obs: TensorDict,
        actions_shape: tuple[int],
    ) -> None:
        self.storage = RolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            obs,
            actions_shape,
            self.device,
        )

    def act(self, obs: TensorDict) -> torch.Tensor:
        self.transition.student_actions = self.policy.act(obs).detach()
        self.transition.privileged_actions = self.policy.evaluate_teacher(obs).detach()
        self.transition.actions = self.transition.student_actions
        self.transition.values = self.policy.evaluate(obs).detach()
        self.transition.actions_log_prob = self.policy.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.policy.action_mean.detach()
        self.transition.action_sigma = self.policy.action_std.detach()
        self.transition.observations = obs
        return self.transition.actions

    def process_env_step(
        self,
        obs: TensorDict,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        extras: dict[str, torch.Tensor],
        terrain_levels: torch.Tensor | None = None,
    ) -> None:
        self.policy.update_normalization(obs)
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        self.transition.terrain_level = terrain_levels
        if "time_outs" in extras:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * extras["time_outs"].unsqueeze(1).to(self.device), 1
            )
        assert self.storage is not None
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def compute_returns(self, obs: TensorDict) -> None:
        assert self.storage is not None
        last_values = self.policy.evaluate(obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def update(self) -> dict[str, float]:
        assert self.storage is not None
        means = {
            "value_function": 0.0,
            "surrogate": 0.0,
            "entropy": 0.0,
            "action_distillation": 0.0,
            "state_alignment": 0.0,
            "embedding_alignment": 0.0,
            "completion_grid": 0.0,
            "completion_body": 0.0,
            "completion_conf": 0.0,
            "completion_grid_error": 0.0,
        }
        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        updates = 0
        grid_error_sum = 0.0
        grid_error_count = 0

        for (
            obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            _,
            _,
        ) in generator:
            self.policy.act(obs_batch)
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            value_batch = self.policy.evaluate(obs_batch)
            entropy_batch = self.policy.entropy
            mu_batch = self.policy.action_mean
            sigma_batch = self.policy.action_std

            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        dim=-1,
                    )
                    kl_mean = torch.mean(kl)
                if kl_mean > self.desired_kl * 2.0:
                    self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                    self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = self.learning_rate

            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_loss = torch.max(
                    (value_batch - returns_batch).pow(2),
                    (value_clipped - returns_batch).pow(2),
                ).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            teacher_actions = self.policy.evaluate_teacher(obs_batch).detach()
            action_distill_loss = self.loss_fn(mu_batch, teacher_actions)
            student_embedding = self.policy.get_student_map_embedding(obs_batch)
            teacher_embedding = self.policy.get_teacher_map_embedding(obs_batch).detach()
            embedding_loss = self.loss_fn(student_embedding, teacher_embedding)
            student_state_embedding = self.policy.get_student_state_embedding(obs_batch)
            teacher_state_embedding = self.policy.get_teacher_state_embedding(obs_batch).detach()
            state_align_loss = self.loss_fn(student_state_embedding, teacher_state_embedding)

            completion_grid_loss = torch.zeros((), device=self.device)
            completion_body_loss = torch.zeros((), device=self.device)
            completion_conf_loss = torch.zeros((), device=self.device)
            if self.policy.use_teacher_grid:
                teacher_grid = self.policy.last_teacher_grid
                target_z = teacher_grid[..., 2]
                valid = (target_z > -2.999) & (target_z < 2.999)
                pred_z = self.policy.last_predicted_elevation
                if valid.any():
                    completion_grid_loss = torch.nn.functional.l1_loss(
                        pred_z[valid], target_z[valid], reduction="mean"
                    )
                    grid_error_sum += completion_grid_loss.detach().item()
                    grid_error_count += 1
                    conf_pred = self.policy.last_predicted_confidence
                    conf_target = ((pred_z.detach() - target_z).abs() < self.completion_conf_error_margin).float()
                    completion_conf_loss = torch.nn.functional.binary_cross_entropy(
                        conf_pred[valid].clamp(1.0e-6, 1.0 - 1.0e-6), conf_target[valid]
                    )

                if self.body_label_group in obs_batch:
                    body_label = obs_batch[self.body_label_group].float()
                    body_pred = self.policy.body_mask_image
                    completion_body_loss = torch.nn.functional.binary_cross_entropy(
                        body_pred.clamp(1.0e-6, 1.0 - 1.0e-6), body_label
                    )

            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy_batch.mean()
                + self.action_distill_weight * action_distill_loss
                + self.state_align_weight * state_align_loss
                + self.embed_distill_weight * embedding_loss
                + self.completion_grid_weight * completion_grid_loss
                + self.completion_body_weight * completion_body_loss
                + self.completion_conf_weight * completion_conf_loss
            )

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

            means["value_function"] += value_loss.item()
            means["surrogate"] += surrogate_loss.item()
            means["entropy"] += entropy_batch.mean().item()
            means["action_distillation"] += action_distill_loss.item()
            means["state_alignment"] += state_align_loss.item()
            means["embedding_alignment"] += embedding_loss.item()
            means["completion_grid"] += completion_grid_loss.item()
            means["completion_body"] += completion_body_loss.item()
            means["completion_conf"] += completion_conf_loss.item()
            updates += 1

        for key in means:
            means[key] /= updates
        update_error = grid_error_sum / grid_error_count if grid_error_count > 0 else None
        means["completion_grid_error"] = update_error if update_error is not None else 0.0

        self._maybe_switch_grid_source(update_error)
        self.storage.clear()
        return means

    def _maybe_switch_grid_source(self, error: float | None) -> None:
        """Flip from teacher grid to predicted grid once completion is reliable."""
        self.update_count += 1
        if not getattr(self.policy, "use_teacher_grid", False):
            return

        if error is not None:
            if self.completion_ema is None:
                self.completion_ema = error
            else:
                self.completion_ema = (
                    self.completion_switch_ema_decay * self.completion_ema
                    + (1.0 - self.completion_switch_ema_decay) * error
                )

        if self.completion_ema is None or self.update_count < self.completion_switch_warmup_iters:
            return

        if self.completion_ema < self.completion_switch_threshold:
            self.hold_counter += 1
        else:
            self.hold_counter = 0
        if self.hold_counter >= self.completion_switch_min_hold_iters:
            self.policy.use_teacher_grid = False

    def broadcast_parameters(self) -> None:
        torch.distributed.broadcast_object_list([self.policy.state_dict()], src=0)

    def reduce_parameters(self) -> None:
        return None

