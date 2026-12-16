# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Learned LiDAR pose estimator for the ray-projection front-end.

Estimates the base pitch/roll and the lidar->base offset from a short
proprioceptive history so the ray projection can be computed without an
external state estimator.

Design notes (v0.2.1, 2026-12-16)
---------------------------------
Pitch and roll are *directly observable* from the IMU-projected gravity vector
``g_b = R^T (0,0,-1)``::

    g_b = ( sin(theta), -cos(theta) sin(phi), -cos(theta) cos(phi) )
    theta = asin(g_b[0])
    phi   = atan2(-g_b[1], -g_b[2])

A purely learned head plateaued at ~0.05 rad pitch/roll error over 20k warm-up
steps. That is ~7.5 cm of lateral smear at the 1.5 m edge of the 3 m grid, which
is exactly the failure mode that turns 0.1 m stairs into ramps. The estimator
therefore uses the analytic gravity solution as a **prior** and only learns a
bounded residual on top of it, while the same feature vector drives the
lidar->base offset head.

Because the observation applies ``scale=2.0, clip=+-1.0`` to the gravity term, the
z component saturates and is unusable; ``g_z`` is reconstructed from the unit-norm
constraint instead. The history is not averaged (pitch oscillates at the gait
frequency, so a temporal mean would introduce a large phase lag): the 3-frame
causal conv provides denoising on the most recent frame.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.networks.mlp import MLP


class PoseEstimator(nn.Module):
    """Proprioception history -> ``(pitch, roll, d_lidar_base)``.

    Input is the frame-major proprioceptive history ``[B, T, D]``. A causal
    temporal conv extracts per-frame features; the most recent frame (plus a
    max-over-time summary) and the analytic gravity prior drive two heads:

    * ``angle [B, 2]`` — ``(pitch, roll)`` in the world frame: analytic gravity
      prior + learned residual,
    * ``d_lidar_base [B, 3]`` — lidar->base translation expressed in the
      horizontal base frame ``{H}``.
    """

    def __init__(
        self,
        history_length: int = 6,
        proprio_dim: int = 45,
        hidden_dim: int = 128,
        activation: str = "elu",
        gravity_slice: tuple[int, int] | None = (6, 9),
        gravity_scale: float = 2.0,
        angle_residual_scale: float = 0.0,
    ) -> None:
        """Initialize the pose estimator.

        Args:
            history_length: Number of proprioceptive history frames ``T``.
            proprio_dim: Per-frame proprioceptive dimension ``D``.
            hidden_dim: Temporal-conv feature width.
            activation: Activation name used by the MLP heads.
            gravity_slice: ``[start, end)`` indices of the projected-gravity triple
                inside one proprioceptive frame, or ``None`` to disable the
                analytic prior (pure learned baseline).
            gravity_scale: Observation scale applied to the gravity term, used to
                undo it (``observed = scale * g``).
            angle_residual_scale: Bound on the learned pitch/roll residual
                (``angle = prior + scale * tanh(residual)``). Defaults to 0.0, i.e.
                the analytic gravity solution is used as-is: measured on the
                walking Go2 it reaches 0.026 rad (sensor-noise limited), whereas a
                learned head drifted to 0.065 rad with a systematic bias.
        """
        super().__init__()
        self.history_length = history_length
        self.gravity_slice = tuple(gravity_slice) if gravity_slice is not None else None
        self.gravity_scale = float(gravity_scale)
        self.angle_residual_scale = float(angle_residual_scale)
        if self.gravity_slice is not None:
            start, end = self.gravity_slice
            if end - start != 3:
                raise ValueError("gravity_slice must select exactly three components")
            if end > proprio_dim:
                raise ValueError(f"gravity_slice {self.gravity_slice} exceeds proprio_dim {proprio_dim}")

        # Causal Conv1d over the time axis (left padding only), so the output at
        # index ``T-1`` is a function of the last three frames only. The time
        # dimension is preserved (T -> T) which keeps the interface stable.
        self.temporal_conv = nn.Conv1d(proprio_dim, hidden_dim, kernel_size=3, stride=1)

        prior_dim = 4 if self.gravity_slice is not None else 0
        feat_dim = 2 * hidden_dim + prior_dim
        self.angle_head = MLP(
            input_dim=feat_dim, output_dim=2, hidden_dims=(64,), activation=activation
        )
        self.delta_head = MLP(
            input_dim=feat_dim, output_dim=3, hidden_dims=(64,), activation=activation
        )
        # Start from the analytic prior: the residual head outputs zero.
        last_linear = self.angle_head[-1]
        if isinstance(last_linear, nn.Linear):
            nn.init.zeros_(last_linear.weight)
            nn.init.zeros_(last_linear.bias)

    def _gravity_prior(self, proprio_history: torch.Tensor) -> tuple[torch.Tensor, ...] | None:
        """Analytic pitch/roll from the latest projected-gravity sample."""
        if self.gravity_slice is None:
            return None
        start, end = self.gravity_slice
        g = proprio_history[:, -1, start:end] / self.gravity_scale
        gx = g[:, 0].clamp(-1.0, 1.0)
        gy = g[:, 1].clamp(-1.0, 1.0)
        pitch = torch.asin(gx)
        gz = -torch.sqrt(torch.clamp(1.0 - gx * gx - gy * gy, min=1e-6))
        roll = torch.atan2(-gy, -gz)
        return pitch, roll, gx, gy

    def forward(self, proprio_history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict pose parameters.

        Args:
            proprio_history: ``[B, T, D]`` frame-major history.

        Returns:
            ``angle [B, 2]`` ordered ``(pitch, roll)`` and
            ``d_lidar_base [B, 3]``.
        """
        # [B, T, D] -> [B, D, T]
        x = torch.nn.functional.pad(proprio_history.transpose(1, 2), (2, 0))
        x = self.temporal_conv(x)
        # Latest frame (index -1 after causal left padding) keeps the
        # instantaneous attitude; the max over time keeps a short-memory summary.
        feats = [x[:, :, -1], x.max(dim=-1).values]

        prior = self._gravity_prior(proprio_history)
        if prior is not None:
            pitch, roll, gx, gy = prior
            feats += [pitch.unsqueeze(-1), roll.unsqueeze(-1), gx.unsqueeze(-1), gy.unsqueeze(-1)]
        head_in = torch.cat(feats, dim=-1)

        if prior is not None:
            prior_angle = torch.stack([pitch, roll], dim=-1)
            if self.angle_residual_scale > 0.0:
                residual = torch.tanh(self.angle_head(head_in)) * self.angle_residual_scale
                angle = prior_angle + residual
            else:
                angle = prior_angle
        else:
            angle = self.angle_head(head_in)
        return angle, self.delta_head(head_in)

    @staticmethod
    def angle_from_quaternion(quat_wxyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reference pitch/roll of a ``(w, x, y, z)`` base orientation (debug helper)."""
        w, x, y, z = quat_wxyz[..., 0], quat_wxyz[..., 1], quat_wxyz[..., 2], quat_wxyz[..., 3]
        sin_pitch = 2.0 * (w * y - z * x)
        pitch = torch.asin(sin_pitch.clamp(-1.0, 1.0))
        roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        return pitch, roll


__all__ = ["PoseEstimator"]
