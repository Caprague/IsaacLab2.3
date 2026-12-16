# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Supervised warm-up for the geometric elevation pipeline.

Trains the pose estimator, displacement estimator and elevation completion
network against simulator ground truth while a frozen locomotion policy keeps
the robot walking and collecting terrain observations.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.utils import resolve_optimizer


class ElevationWarmup:
    """Supervised trainer for the three learnable front-end networks."""

    def __init__(
        self,
        pose_estimator: nn.Module,
        displacement_estimator: nn.Module,
        elevation_predictor: nn.Module,
        ray_projection: nn.Module,
        learning_rate: float = 1e-3,
        lr_min: float = 1e-5,
        total_steps: int | None = None,
        cosine_schedule: bool = True,
        optimizer: str = "adam",
        max_grad_norm: float = 1.0,
        device: str = "cpu",
        beta_nll: float = 0.5,
        elevation_l1_weight: float = 1.0,
        elevation_grad_weight: float = 0.5,
    ) -> None:
        self.device = device
        self.pose_estimator = pose_estimator.to(device)
        self.displacement_estimator = displacement_estimator.to(device)
        self.elevation_predictor = elevation_predictor.to(device)
        self.ray_projection = ray_projection.to(device)
        self.max_grad_norm = max_grad_norm
        self.beta_nll = beta_nll
        self.elevation_l1_weight = elevation_l1_weight
        self.elevation_grad_weight = elevation_grad_weight
        self.base_lr = learning_rate
        self.lr_min = lr_min

        params = list(self.pose_estimator.parameters()) + list(
            self.displacement_estimator.parameters()
        ) + list(self.elevation_predictor.parameters())
        self.optimizer = resolve_optimizer(optimizer)(params, lr=learning_rate)

        # Cosine decay from learning_rate to lr_min over total_steps optimizer
        # steps; helps the coupled pose->elevation optimisation settle instead of
        # oscillating at a constant high learning rate.
        self.scheduler = None
        if cosine_schedule and total_steps is not None and total_steps > 0:
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=int(total_steps), eta_min=lr_min
            )

    def train(self) -> None:
        self.pose_estimator.train()
        self.displacement_estimator.train()
        self.elevation_predictor.train()

    def eval(self) -> None:
        self.pose_estimator.eval()
        self.displacement_estimator.eval()
        self.elevation_predictor.eval()

    def update(
        self,
        proprio: torch.Tensor,
        depth_ranges: torch.Tensor,
        prev_proprio: torch.Tensor,
        angle_gt: torch.Tensor,
        d_gt: torch.Tensor,
        delta_gt: torch.Tensor,
        elevation_gt: torch.Tensor,
        elevation_mask: torch.Tensor,
        hole_value: float = -3.0,
    ) -> dict[str, float]:
        """One supervised step.

        Args:
            proprio: ``[B, T, D]`` frame-major proprio history.
            depth_ranges: ``[B, R]`` flattened range image.
            prev_proprio: ``[B, D]`` previous control frame.
            angle_gt: ``[B, 2]`` (pitch, roll).
            d_gt: ``[B, 3]`` lidar->base offset in the horizontal base frame.
            delta_gt: ``[B, 4]`` (dx, dy, dz, dyaw) world increments.
            elevation_gt: ``[B, 30, 30]`` denormalized teacher elevation.
            elevation_mask: ``[B, 30, 30]`` bool mask of observed cells.
            hole_value: value marking unobserved projection cells.

        Returns:
            Loss means keyed by name.
        """
        self.train()

        angle, d_pred = self.pose_estimator(proprio)
        pitch, roll = angle[:, 0], angle[:, 1]

        # Deterministic projection (no gradient through the projection itself,
        # but the pose estimates carry gradient into the elevation network).
        local_elev = self.ray_projection(depth_ranges, pitch, roll, d_pred)
        valid = (local_elev > hole_value + 1e-6).float()
        elev_in = torch.stack([local_elev.clamp(-3.0, 3.0), valid], dim=1)
        elevation, log_var = self.elevation_predictor(elev_in)

        delta_pred = self.displacement_estimator(proprio[:, -1], prev_proprio)

        pose_loss = nn.functional.mse_loss(angle, angle_gt) + nn.functional.mse_loss(d_pred, d_gt)
        disp_loss = nn.functional.mse_loss(delta_pred, delta_gt)

        with torch.no_grad():
            elev_mae = (elevation - elevation_gt).abs()[elevation_mask].mean().item() if elevation_mask.any() else 0.0
            elev_mse_value = ((elevation - elevation_gt) ** 2)[elevation_mask].mean().item() if elevation_mask.any() else 0.0

        # Beta-NLL elevation loss on observed cells. ``log_var`` is already
        # bounded by the predictor, so ``var`` stays in a safe range and the NLL
        # cannot collapse to -inf.
        var = torch.exp(log_var)
        beta = self.beta_nll
        mse = (elevation - elevation_gt) ** 2
        nll = mse / var + log_var
        weighted_nll = nll * var.detach() ** beta
        if elevation_mask.any():
            elev_loss = weighted_nll[elevation_mask].mean()
            # L1 sharpening term: keeps step edges crisp vs. MSE smoothing.
            elev_l1 = (elevation - elevation_gt).abs()[elevation_mask].mean()
        else:
            elev_loss = torch.zeros((), device=self.device)
            elev_l1 = torch.zeros((), device=self.device)

        # Gradient-preservation term: penalise mismatch of horizontal gradients so
        # discrete stair edges are not regressed into ramps.
        mdx = elevation_mask[..., 1:] & elevation_mask[..., :-1]
        mdy = elevation_mask[:, 1:, :] & elevation_mask[:, :-1, :]
        gx = ((elevation[..., 1:] - elevation[..., :-1]) - (elevation_gt[..., 1:] - elevation_gt[..., :-1])).abs()
        gy = ((elevation[:, 1:, :] - elevation[:, :-1, :]) - (elevation_gt[:, 1:, :] - elevation_gt[:, :-1, :])).abs()
        grad_loss = gx[mdx].mean() if mdx.any() else torch.zeros((), device=self.device)
        grad_loss = grad_loss + (gy[mdy].mean() if mdy.any() else torch.zeros((), device=self.device))

        loss = (
            pose_loss
            + disp_loss
            + elev_loss
            + self.elevation_l1_weight * elev_l1
            + self.elevation_grad_weight * grad_loss
        )

        # Safety net: if any loss term is non-finite, skip the step so a bad
        # gradient never reaches the shared clip_grad_norm_/optimizer and
        # corrupts all three networks.
        if not torch.isfinite(loss):
            self.optimizer.zero_grad()
            return {
                "pose_loss": 0.0,
                "displacement_loss": 0.0,
                "elevation_loss": 0.0,
                "elevation_mse": elev_mse_value,
                "elevation_mae": elev_mae,
                "skipped": 1.0,
                "lr": self.optimizer.param_groups[0]["lr"],
            }

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.pose_estimator.parameters())
            + list(self.displacement_estimator.parameters())
            + list(self.elevation_predictor.parameters()),
            self.max_grad_norm,
        )
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()

        return {
            "pose_loss": pose_loss.item(),
            "displacement_loss": disp_loss.item(),
            "elevation_loss": elev_loss.item(),
            "elevation_mse": elev_mse_value,
            "elevation_mae": elev_mae,
            "skipped": 0.0,
            "lr": self.optimizer.param_groups[0]["lr"],
        }
