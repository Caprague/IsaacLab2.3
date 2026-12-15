# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Persistent robot-centric elevation grid with probabilistic fusion.

The grid is stored in the horizontal base frame of the most recent depth update
(origin = base position, x = base yaw). Between updates the accumulated world
displacement keeps the grid aligned with the current base pose. Fusion follows
the probabilistic winner-take-all scheme of the AME-2 lidar neural map.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LIVOX_HOLE: float = -3.0


class PersistentElevationGrid(nn.Module):
    """``elevation`` + ``variance`` grid with warp and probabilistic fusion.

    The grid covers x,y in ``[-half, half]`` at ``resolution`` metres. All
    methods that touch per-env state are batched and run under ``no_grad``.
    """

    def __init__(
        self,
        batch_size: int,
        grid_size: int = 30,
        resolution: float = 0.1,
        init_var: float = 100.0,
        hole_value: float = LIVOX_HOLE,
        device: torch.device | str = "cpu",
        tau_min: float = 0.5,
    ) -> None:
        super().__init__()
        self.grid_size = int(grid_size)
        self.resolution = float(resolution)
        self.half = 0.5 * self.grid_size * self.resolution
        self.x_min = -self.half
        self.y_min = -self.half
        self.init_var = float(init_var)
        self.hole_value = float(hole_value)
        self.tau_min = float(tau_min)

        self.register_buffer(
            "elev",
            torch.full((batch_size, 1, grid_size, grid_size), float(hole_value), device=device),
            persistent=True,
        )
        self.register_buffer(
            "var",
            torch.full((batch_size, 1, grid_size, grid_size), float(init_var), device=device),
            persistent=True,
        )
        # Accumulated base displacement in the anchor frame {G} and world yaw of
        # the anchor frame. ``yaw0`` is only a bookkeeping scalar per env used
        # to fold world-frame displacements into {G}.
        self.register_buffer("dx_g", torch.zeros(batch_size, device=device), persistent=True)
        self.register_buffer("dy_g", torch.zeros(batch_size, device=device), persistent=True)
        self.register_buffer("dpsi", torch.zeros(batch_size, device=device), persistent=True)
        self.register_buffer("yaw0", torch.zeros(batch_size, device=device), persistent=True)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @torch.no_grad()
    def accumulate_world(self, dx_w: torch.Tensor, dy_w: torch.Tensor, dyaw_w: torch.Tensor) -> None:
        """Fold a world-frame base increment into the anchor-frame accumulation."""
        c = torch.cos(self.yaw0)
        s = torch.sin(self.yaw0)
        self.dx_g += c * dx_w + s * dy_w
        self.dy_g += -s * dx_w + c * dy_w
        self.dpsi = wrap_angle(self.dpsi + dyaw_w)

    @torch.no_grad()
    def warp_to_current(self) -> torch.Tensor:
        """Resample the anchor-frame grid into the current base frame.

        Cell centers follow the scatter convention of :class:`RayProjection`,
        i.e. cell ``(i, j)`` is centered at ``x_min + (i + 0.5) * res``. The
        sample coordinates are the anchor-frame cell indices expressed in
        ``grid_sample``'s ``align_corners=False`` normalization.
        """
        gs = self.grid_size
        res = self.resolution
        device = self.elev.device
        centers = self.x_min + (torch.arange(gs, device=device) + 0.5) * res
        gx, gy = torch.meshgrid(centers, centers, indexing="ij")  # [gs, gs]
        c = torch.cos(self.dpsi).view(-1, 1, 1)
        s = torch.sin(self.dpsi).view(-1, 1, 1)
        xg = c * gx.unsqueeze(0) - s * gy.unsqueeze(0) + self.dx_g.view(-1, 1, 1)
        yg = s * gx.unsqueeze(0) + c * gy.unsqueeze(0) + self.dy_g.view(-1, 1, 1)
        ix = (xg - self.x_min) / res - 0.5
        iy = (yg - self.y_min) / res - 0.5
        x_norm = (2.0 * ix + 1.0) / gs - 1.0
        y_norm = (2.0 * iy + 1.0) / gs - 1.0
        grid = torch.stack([x_norm, y_norm], dim=-1)
        return F.grid_sample(
            self.elev, grid, mode="bilinear", padding_mode="border", align_corners=False
        )

    @torch.no_grad()
    def fuse(self, local_elev: torch.Tensor, local_logvar: torch.Tensor, base_yaw_world: torch.Tensor) -> None:
        """Probabilistically fuse a fresh measurement after re-anchoring the grid.

        The previous grid is warped into the new measurement frame first, fused
        with the per-frame prediction, and the anchor is reset to the current
        pose.
        """
        if local_elev.ndim == 3:
            local_elev = local_elev.unsqueeze(1)
            local_logvar = local_logvar.unsqueeze(1)

        warped_elev = self.warp_to_current()

        meas_var = torch.exp(local_logvar)
        valid = local_elev > (self.hole_value + 0.5)

        eps = torch.finfo(meas_var.dtype).eps
        r_eff = torch.maximum(meas_var, self.tau_min * self.var)
        better = torch.logical_or(r_eff < self.var * 1.25, r_eff < 0.04)

        p_meas = torch.zeros_like(r_eff)
        if better.any():
            prec_eff = 1.0 / (r_eff[better] + eps)
            prec_prior = 1.0 / (self.var[better] + eps)
            p_meas[better] = prec_eff / (prec_eff + prec_prior + eps)
        take = torch.rand_like(p_meas) < p_meas
        take = take & valid

        m_new = torch.where(take, local_elev, warped_elev)
        v_new = torch.where(take, r_eff, self.var)

        self.elev.copy_(m_new)
        self.var.copy_(v_new)

        # Re-anchor to the current pose.
        self.yaw0.copy_(wrap_angle(base_yaw_world))
        self.dx_g.zero_()
        self.dy_g.zero_()
        self.dpsi.zero_()

    @torch.no_grad()
    def crop_17x11(self) -> torch.Tensor:
        """Crop the current pose grid to the 17x11 teacher-consistent window.

        The window spans x in [-0.8, 0.8] and y in [-0.5, 0.5] at 0.1 m, i.e.
        rows 10:21 and cols 7:24 of a 30x30 grid anchored at [-1.5, 1.5].
        """
        warped = self.warp_to_current()
        return warped[:, :, 10:21, 7:24]

    @torch.no_grad()
    def reset(self, env_ids: torch.Tensor, prior_elev: torch.Tensor | None = None) -> None:
        """Reset selected envs' grid and anchor."""
        idx = env_ids.to(self.elev.device)
        if prior_elev is None:
            self.elev[idx] = self.hole_value
        else:
            self.elev[idx] = prior_elev[idx].reshape(-1, 1, self.grid_size, self.grid_size)
        self.var[idx] = self.init_var
        self.dx_g[idx] = 0.0
        self.dy_g[idx] = 0.0
        self.dpsi[idx] = 0.0
        self.yaw0[idx] = 0.0


def wrap_angle(a: torch.Tensor) -> torch.Tensor:
    """Wrap angles to ``[-pi, pi)``."""
    return (a + math.pi) % (2 * math.pi) - math.pi
