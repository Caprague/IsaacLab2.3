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

from rsl_rl.networks.neural_elevation_predictor import build_elevation_input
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
        elevation_gate_weight: float = 0.05,
        grid_memory: nn.Module | None = None,
        memory_l1_weight: float = 0.25,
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
        self.elevation_gate_weight = elevation_gate_weight
        # Optional persistent elevation grid. When provided, its warped prior is fed
        # to the U-Net as two extra input channels (memory-conditioned completion)
        # and the fused map is monitored against GT.
        self.grid = grid_memory.to(device) if grid_memory is not None else None
        self.memory_l1_weight = memory_l1_weight
        # Heading integrated from the *estimated* yaw increment (dead reckoning).
        # This is the anchor yaw fed to the grid: no simulator/odometry input.
        self._psi_est: torch.Tensor | None = None
        # Previous depth frame, used to detect sensor refresh without relying on the
        # environment's age bookkeeping (and without any external odometry).
        self._prev_depth: torch.Tensor | None = None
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
        delta_mask: torch.Tensor | None = None,
        depth_age: torch.Tensor | None = None,
        base_yaw: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """One supervised step.

        Args:
            proprio: ``[B, T, D]`` frame-major proprio history.
            depth_ranges: ``[B, R]`` flattened range image.
            prev_proprio: ``[B, D]`` previous control frame.
            angle_gt: ``[B, 2]`` (pitch, roll).
            d_gt: ``[B, 3]`` lidar->base offset in the horizontal base frame.
            delta_gt: ``[B, 4]`` (dx, dy, dz, dyaw) world increments.
            elevation_gt: ``[B, 30, 30]`` elevation GT, ``z`` relative to the base
                (negative below the base), consistent with ``ray_projection``.
            elevation_mask: ``[B, 30, 30]`` bool mask of valid GT cells.
            hole_value: value marking unobserved projection cells.
            delta_mask: optional ``[B]`` bool mask selecting displacement samples
                (environments that were reset on this step are excluded).
            depth_age: optional ``[B]`` depth-frame age. ``0`` means the depth image
                is fresh this step, which is when the persistent grid may be fused
                again (fusing a stale frame twice would double count it).
            base_yaw: optional ``[B]`` world yaw used to re-anchor the persistent
                grid after a fusion. **Normally left as ``None``**: the anchor yaw is
                then the heading integrated from the displacement estimator's own
                ``dyaw`` prediction, so the map never consumes simulator odometry
                (required for deployment).
            reset_mask: optional ``[B]`` bool mask of environments that just reset
                (episode termination). Their grid is cleared and their displacement
                is not accumulated.

        Returns:
            Loss means keyed by name.
        """
        self.train()

        angle, d_pred = self.pose_estimator(proprio)
        pitch, roll = angle[:, 0], angle[:, 1]

        delta_pred = self.displacement_estimator(proprio[:, -1], prev_proprio)

        # Deterministic projection (no gradient through the projection itself,
        # but the pose estimates carry gradient into the elevation network).
        local_elev = self.ray_projection(depth_ranges, pitch, roll, d_pred)
        valid = (local_elev > hole_value + 1e-6).float()

        # --- persistent grid: warp by the estimated displacement, expose prior ---
        prior_elev = prior_valid = None
        if self.grid is not None:
            if reset_mask is not None and reset_mask.any():
                self.grid.reset(reset_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1))
            step_delta = delta_pred.detach()
            if reset_mask is not None:
                keep = (~reset_mask.reshape(-1)).to(step_delta.dtype).unsqueeze(-1)
                step_delta = step_delta * keep
            if self._psi_est is None or self._psi_est.shape[0] != step_delta.shape[0]:
                self._psi_est = torch.zeros(step_delta.shape[0], device=step_delta.device)
            if reset_mask is not None and bool(reset_mask.any()):
                self._psi_est = torch.where(
                    reset_mask.reshape(-1).to(torch.bool), torch.zeros_like(self._psi_est), self._psi_est
                )
            # Dead reckoning: the anchor yaw is the integral of the *predicted* dyaw.
            self._psi_est = self._psi_est + step_delta[:, 3]
            self.grid.accumulate_world(
                step_delta[:, 0], step_delta[:, 1], step_delta[:, 3], dz_w=step_delta[:, 2]
            )
            prior_elev, prior_valid = self.grid.prior_channels()

        elev_in = build_elevation_input(local_elev, valid, prior_elev, prior_valid)
        elevation, log_var, gate = self.elevation_predictor(elev_in, return_gate=True)

        # Fuse only on fresh depth frames (age == 0); otherwise the same frame
        # would be counted again every control step.
        fused_readout = None
        anchor_yaw = base_yaw.reshape(-1) if base_yaw is not None else (self._psi_est if self.grid is not None else None)
        # A depth frame is "fresh" when the LiDAR buffer actually changed since the
        # previous control step. This is data driven (works on the real robot where
        # the driver publishes at 10 Hz) and does not depend on the env's age term.
        if self._prev_depth is None or self._prev_depth.shape != depth_ranges.shape:
            fresh = True
        else:
            fresh = bool((depth_ranges != self._prev_depth).any())
        self._prev_depth = depth_ranges.detach().clone()
        if self.grid is not None and anchor_yaw is not None:
            if fresh:
                fused = self.grid.fuse(
                    elevation.detach(),
                    log_var.detach(),
                    anchor_yaw,
                    valid=valid,
                )
                fused_readout = fused

        angle_loss = nn.functional.mse_loss(angle, angle_gt)
        d_loss = nn.functional.mse_loss(d_pred, d_gt)
        pose_loss = angle_loss + d_loss
        if delta_mask is not None and delta_mask.any():
            disp_loss = nn.functional.mse_loss(delta_pred[delta_mask], delta_gt[delta_mask])
        elif delta_mask is not None:
            disp_loss = torch.zeros((), device=self.device)
        else:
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

        # Pass-through pressure: the geometric measurement is exact where a ray
        # returned, so penalise the gate on observed cells. Without it the
        # optimiser drifts to gate~0.95 (preferring its own smooth output) and the
        # stair edges carried by the measurement are lost.
        obs_cells = valid > 0.5
        gate_loss = gate[obs_cells].mean() if obs_cells.any() else torch.zeros((), device=self.device)

        # Memory-consistency term: on cells without a return this frame, the warped
        # persistent map already carries the geometry seen a moment ago. Asking the
        # completion head to agree with it (detached target) teaches hole filling
        # from real past observations instead of pure neighbour extrapolation.
        mem_loss = torch.zeros((), device=self.device)
        mem_cells = 0.0
        if fused_readout is not None and self.memory_l1_weight > 0.0:
            mem_exist = fused_readout > (hole_value + 0.5)
            mem_sel = elevation_mask.unsqueeze(1) & (~obs_cells).unsqueeze(1) & mem_exist
            if bool(mem_sel.any()):
                mem_loss = (elevation.unsqueeze(1) - fused_readout.detach()).abs()[mem_sel].mean()
                mem_cells = float(mem_sel.float().mean())

        loss = (
            pose_loss
            + disp_loss
            + elev_loss
            + self.elevation_l1_weight * elev_l1
            + self.elevation_grad_weight * grad_loss
            + self.elevation_gate_weight * gate_loss
            + self.memory_l1_weight * mem_loss
        )

        # Safety net: if any loss term is non-finite, skip the step so a bad
        # gradient never reaches the shared clip_grad_norm_/optimizer and
        # corrupts all three networks.
        if not torch.isfinite(loss):
            self.optimizer.zero_grad()
            return {
                "pose_loss": 0.0,
                "angle_loss": 0.0,
                "d_loss": 0.0,
                "displacement_loss": 0.0,
                "elevation_loss": 0.0,
                "elevation_gate": 0.0,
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
            "angle_loss": angle_loss.item(),
            "d_loss": d_loss.item(),
            "displacement_loss": disp_loss.item(),
            "elevation_loss": (elev_loss + self.elevation_l1_weight * elev_l1
                               + self.elevation_grad_weight * grad_loss).item(),
            "elevation_nll": elev_loss.item(),
            "elevation_l1": elev_l1.item(),
            "elevation_grad": grad_loss.item(),
            "elevation_gate": gate_loss.item(),
            "elevation_memory": mem_loss.item(),
            "memory_cell_frac": mem_cells,
            "elevation_mse": elev_mse_value,
            "elevation_mae": elev_mae,
            "skipped": 0.0,
            "lr": self.optimizer.param_groups[0]["lr"],
        }
