# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO distillation with action/state/map alignment and elevation completion."""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_optimizer

# Teacher height-scan normalization (matches the mapScansCritic observation).
_HEIGHT_SCAN_SCALE = 2.0
# 30x30 robot-centric grid: the 17x11 teacher window covers rows 10:21, cols 7:24.
_GRID_SIZE = 30
_CROP_Y0, _CROP_Y1, _CROP_X0, _CROP_X1 = 10, 21, 7, 24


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
        elevation_mse_weight: float = 0.05,
        elevation_l1_weight: float = 1.0,
        elevation_grad_weight: float = 0.5,
        elev_full_group: str = "elev_full",
        critic_scan_group: str = "mapScansCritic",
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
        self.elevation_mse_weight = elevation_mse_weight
        self.elevation_l1_weight = elevation_l1_weight
        self.elevation_grad_weight = elevation_grad_weight
        self.elev_full_group = elev_full_group
        self.critic_scan_group = critic_scan_group

        loss_fns = {"mse": nn.functional.mse_loss, "huber": nn.functional.huber_loss}
        if loss_type not in loss_fns:
            raise ValueError(f"Unknown loss type: {loss_type}")
        self.loss_fn = loss_fns[loss_type]

        student_parameters = [
            parameter
            for name, parameter in policy.named_parameters()
            if name.startswith("student_")
            or name.startswith("pose_estimator")
            or name.startswith("ray_projection")
            or name.startswith("elevation_predictor")
            or name.startswith("displacement_estimator")
            or name.startswith("ame2_encoder")
            or name.startswith("prop_emb")
            or name == "std"
            or name == "log_std"
        ]
        self.optimizer = resolve_optimizer(optimizer)(student_parameters, lr=learning_rate)

    def _elevation_gt(self, obs: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the full 30x30 elevation GT and validity mask.

        Uses the wide-coverage height scan (3m x 3m -> 30x30, cell-aligned with the
        prediction grid) so every predicted cell is supervised, removing the
        unconstrained outer ring.

        The observation term stores the *positive* base clearance in metres
        (``base_z - hit_z``, easier to read in the recorded observations) but the
        network and ``RayProjection`` work with the AME-2 convention ``z``
        relative to the sensor, i.e. **negative below the base**. The sign flip
        happens here, in one single place, so the gated residual can act as a
        true pass-through at observed cells (a flipped target forces the network
        to regress the negation and smooths stair edges away).
        """
        scan = obs[self.elev_full_group]  # [B, 900]
        b = scan.shape[0]
        gt = -scan.clamp(-2.0, 3.0)  # z relative to base, negative below
        gt = gt.reshape(b, _GRID_SIZE, _GRID_SIZE)  # [y, x]
        mask = torch.isfinite(gt)
        gt = torch.where(mask, gt, torch.zeros_like(gt))
        return gt, mask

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
        # Record the memory-conditioned encoder input for the PPO update. The update
        # replays minibatches out of order, so the stateful grid cannot be recomputed
        # there; without this the student would train with a different map than the
        # one it acts on.
        last_grid = getattr(self.policy, "last_grid", None)
        self.transition.grid_crop = last_grid() if callable(last_grid) else None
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
            "elevation_completion": 0.0,
        }
        updates = 0

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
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
            grid_batch,
        ) in generator:
            self.policy.act(obs_batch, cached_grid=grid_batch)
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

            teacher_actions, teacher_embedding, teacher_state_embedding = self.policy.get_teacher_outputs(obs_batch)
            action_distill_loss = self.loss_fn(mu_batch, teacher_actions)
            student_embedding = self.policy.get_student_map_embedding(obs_batch, cached_grid=grid_batch)
            embedding_loss = self.loss_fn(student_embedding, teacher_embedding)
            student_state_embedding = self.policy.get_student_state_embedding(obs_batch)
            state_align_loss = self.loss_fn(student_state_embedding, teacher_state_embedding)

            # Full-grid elevation completion + L1 / gradient sharpening (step edges).
            student_elevation = self.policy.get_student_elevation(obs_batch, cached_grid=grid_batch)  # [B, 30, 30]
            elevation_gt, elevation_mask = self._elevation_gt(obs_batch)
            zero = torch.zeros((), device=self.device)
            if elevation_mask.any():
                elev_mse = self.loss_fn(student_elevation[elevation_mask], elevation_gt[elevation_mask])
                elev_l1 = (student_elevation - elevation_gt).abs()[elevation_mask].mean()
            else:
                elev_mse = zero
                elev_l1 = zero
            mdx = elevation_mask[..., 1:] & elevation_mask[..., :-1]
            mdy = elevation_mask[:, 1:, :] & elevation_mask[:, :-1, :]
            gx = ((student_elevation[..., 1:] - student_elevation[..., :-1]) - (elevation_gt[..., 1:] - elevation_gt[..., :-1])).abs()
            gy = ((student_elevation[:, 1:, :] - student_elevation[:, :-1, :]) - (elevation_gt[:, 1:, :] - elevation_gt[:, :-1, :])).abs()
            elev_grad = (gx[mdx].mean() if mdx.any() else zero) + (gy[mdy].mean() if mdy.any() else zero)
            elevation_loss = elev_mse + self.elevation_l1_weight * elev_l1 + self.elevation_grad_weight * elev_grad

            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy_batch.mean()
                + self.action_distill_weight * action_distill_loss
                + self.state_align_weight * state_align_loss
                + self.embed_distill_weight * embedding_loss
                + self.elevation_mse_weight * elevation_loss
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
            means["elevation_completion"] += elevation_loss.item()
            updates += 1

        for key in means:
            means[key] /= updates

        self.storage.clear()
        return means

    def broadcast_parameters(self) -> None:
        torch.distributed.broadcast_object_list([self.policy.state_dict()], src=0)

    def reduce_parameters(self) -> None:
        return None
