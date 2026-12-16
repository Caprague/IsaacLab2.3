# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Persistent robot-centric elevation grid with probabilistic fusion.

The grid is stored in the horizontal base frame of the most recent depth update
(origin = base position, x = base yaw). Between updates the accumulated world
displacement keeps the grid aligned with the current base pose. Fusion follows
the probabilistic winner-take-all scheme of the AME-2 lidar neural map.

The grid is consumed in two ways:

1. :meth:`prior_channels` returns ``[elev, valid]`` warped into the current base
   frame, which the elevation U-Net receives as two *extra input channels*
   (``in_channels=4``). This is what makes the network able to use previous
   frames: where the current frame has no return the prior already carries the
   geometry seen a moment ago, so the completion head no longer has to invent it
   from neighbouring cells alone.
2. :meth:`fused` / :meth:`warp_to_current` expose the map itself for monitoring
   (fused elevation MAE vs the single-frame MAE).

State updates run under ``no_grad`` (no BPTT through the map), but the fusion
helper returns a *differentiable* readout so the current frame's prediction still
receives gradient on the cells that were actually measured.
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
        max_age: float = 15.0,
        warp_var_gain: float = 0.5,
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
        # Cells older than ``max_age`` depth frames are treated as unknown again, so a
        # cell observed once at the very beginning cannot block the map forever.
        self.max_age = float(max_age)
        # Variance inflation per metre of accumulated base motion: the warp (dead
        # reckoned) becomes less trustworthy the further the base has moved.
        self.warp_var_gain = float(warp_var_gain)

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
        # Accumulated base height change since the anchor. The map stores height
        # *relative to the base*, so a vertical base motion shifts every stored
        # value: z_now = z_anchor - (base_z_now - base_z_anchor).
        self.register_buffer("dz_g", torch.zeros(batch_size, device=device), persistent=True)
        # Depth-frame age of every cell (number of fusions since it was last written).
        self.register_buffer(
            "age",
            torch.full((batch_size, 1, grid_size, grid_size), 1.0e4, device=device),
            persistent=True,
        )
        self.register_buffer("yaw0", torch.zeros(batch_size, device=device), persistent=True)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @torch.no_grad()
    def accumulate_world(
        self,
        dx_w: torch.Tensor,
        dy_w: torch.Tensor,
        dyaw_w: torch.Tensor,
        dz_w: torch.Tensor | None = None,
    ) -> None:
        """Fold a world-frame base increment into the anchor-frame accumulation."""
        c = torch.cos(self.yaw0)
        s = torch.sin(self.yaw0)
        self.dx_g += c * dx_w + s * dy_w
        self.dy_g += -s * dx_w + c * dy_w
        self.dpsi = wrap_angle(self.dpsi + dyaw_w)
        if dz_w is not None:
            self.dz_g += dz_w
        # Dead-reckoning uncertainty grows with the distance travelled since the
        # anchor: inflate the stored variance so a fresh measurement wins more
        # easily and stale cells lose their "certain" status.
        if self.warp_var_gain > 0.0:
            dist2 = dx_w * dx_w + dy_w * dy_w + (dz_w * dz_w if dz_w is not None else 0.0)
            self.var += (self.warp_var_gain**2) * dist2.view(-1, 1, 1, 1)
            self.var.clamp_(max=self.init_var)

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
        # The grid is stored as [y, x] (rows are y, columns are x, matching
        # RayProjection's ``iy * gs + ix`` scatter). Coordinates are built with
        # explicit broadcasting: ``meshgrid`` with two identical inputs hides the
        # (ij)/(xy) convention, and a transposed warp silently smears the whole map.
        gx = centers.view(1, -1).expand(gs, gs)  # x -> columns
        gy = centers.view(-1, 1).expand(gs, gs)  # y -> rows
        c = torch.cos(self.dpsi).view(-1, 1, 1)
        s = torch.sin(self.dpsi).view(-1, 1, 1)
        xg = c * gx.unsqueeze(0) - s * gy.unsqueeze(0) + self.dx_g.view(-1, 1, 1)
        yg = s * gx.unsqueeze(0) + c * gy.unsqueeze(0) + self.dy_g.view(-1, 1, 1)
        ix = (xg - self.x_min) / res - 0.5
        iy = (yg - self.y_min) / res - 0.5
        x_norm = (2.0 * ix + 1.0) / gs - 1.0
        y_norm = (2.0 * iy + 1.0) / gs - 1.0
        grid = torch.stack([x_norm, y_norm], dim=-1)
        # Warp the coverage mask together with the elevation. ``padding_mode="border"``
        # would flood every cell outside the anchor's footprint with plausible looking
        # heights (the map silently became ~93% "valid"), so sampling uses zero padding
        # and cells whose coverage drops out are restored to the hole sentinel.
        valid = (self.elev > self.hole_value + 0.5).to(self.elev.dtype)
        warped = F.grid_sample(self.elev, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        coverage = F.grid_sample(valid, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        # Height is base-relative, so the base's own vertical motion has to be
        # compensated or the map smears by the gait bob (~1-2 cm per step).
        warped = warped - self.dz_g.view(-1, 1, 1, 1)
        return torch.where(
            coverage > 0.5, warped, torch.full_like(warped, self.hole_value)
        )

    def fuse(
        self,
        local_elev: torch.Tensor,
        local_logvar: torch.Tensor,
        base_yaw_world: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Probabilistically fuse a fresh prediction after re-anchoring the grid.

        The previous grid is warped into the new measurement frame first, fused
        with the per-frame prediction, and the anchor is reset to the current pose.

        Args:
            local_elev: ``[B, gs, gs]`` or ``[B, 1, gs, gs]`` predicted elevation in
                the current base frame.
            local_logvar: matching log-variance.
            base_yaw_world: ``[B]`` world yaw of the current base frame.
            valid: optional ``[B, gs, gs]`` observation mask (cells with a LiDAR
                return). Only observed cells may overwrite the map; inpainted cells
                are a learned prior, not a measurement.

        Returns:
            ``[B, 1, gs, gs]`` readout of the post-fusion map. It is differentiable
            with respect to ``local_elev`` on the cells that were fused.
        """
        if local_elev.ndim == 3:
            local_elev = local_elev.unsqueeze(1)
            local_logvar = local_logvar.unsqueeze(1)
        if valid is not None:
            valid = valid.unsqueeze(1) if valid.ndim == 3 else valid
            valid = valid > 0.5

        with torch.no_grad():
            warped_elev = self.warp_to_current()
            meas_var = torch.exp(local_logvar.detach())

            obs_mask = local_elev.detach() > (self.hole_value + 0.5)
            if valid is not None:
                obs_mask = obs_mask & valid

            eps = torch.finfo(meas_var.dtype).eps
            r_eff = torch.maximum(meas_var, self.tau_min * self.var)
            better = torch.logical_or(r_eff < self.var * 1.25, r_eff < 0.04)

            p_meas = torch.zeros_like(r_eff)
            if better.any():
                prec_eff = 1.0 / (r_eff[better] + eps)
                prec_prior = 1.0 / (self.var[better] + eps)
                p_meas[better] = prec_eff / (prec_eff + prec_prior + eps)
            take = (torch.rand_like(p_meas) < p_meas) & obs_mask

            warped_age = self._warp_age()
            self.elev.copy_(torch.where(take, local_elev.detach(), warped_elev))
            self.var.copy_(torch.where(take, r_eff, self.var))
            self.age.copy_(torch.where(take, torch.zeros_like(warped_age), warped_age + 1.0).clamp_(max=1.0e4))

            # Re-anchor to the current pose.
            self.yaw0.copy_(wrap_angle(base_yaw_world))
            self.dx_g.zero_()
            self.dy_g.zero_()
            self.dpsi.zero_()
            self.dz_g.zero_()

        # Differentiable readout: gradient flows only through the cells fused now.
        return torch.where(take, local_elev, warped_elev)

    @torch.no_grad()
    @torch.no_grad()
    def _warp_age(self) -> torch.Tensor:
        """Nearest-neighbour warp of the age field into the current base frame."""
        gs = self.grid_size
        res = self.resolution
        device = self.elev.device
        centers = self.x_min + (torch.arange(gs, device=device) + 0.5) * res
        gx = centers.view(1, -1).expand(gs, gs)
        gy = centers.view(-1, 1).expand(gs, gs)
        c = torch.cos(self.dpsi).view(-1, 1, 1)
        s = torch.sin(self.dpsi).view(-1, 1, 1)
        xg = c * gx.unsqueeze(0) - s * gy.unsqueeze(0) + self.dx_g.view(-1, 1, 1)
        yg = s * gx.unsqueeze(0) + c * gy.unsqueeze(0) + self.dy_g.view(-1, 1, 1)
        ix = (xg - self.x_min) / res - 0.5
        iy = (yg - self.y_min) / res - 0.5
        x_norm = (2.0 * ix + 1.0) / gs - 1.0
        y_norm = (2.0 * iy + 1.0) / gs - 1.0
        sample = torch.stack([x_norm, y_norm], dim=-1)
        return F.grid_sample(self.age, sample, mode="nearest", padding_mode="zeros", align_corners=False)

    @torch.no_grad()
    def prior_channels(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Warped prior as ``(elev [B,1,gs,gs], valid [B,1,gs,gs])``.

        ``elev`` uses ``hole_value`` where the map has never seen the cell; the
        ``valid`` channel is a 0/1 mask so the U-Net can decide when to trust it.
        """
        warped = self.warp_to_current()
        valid = (warped > self.hole_value + 0.5) & (self._warp_age() <= self.max_age)
        return warped, valid.to(warped.dtype)

    def fused(self) -> torch.Tensor:
        """Current-pose view of the fused map (detached), ``[B,1,gs,gs]``."""
        with torch.no_grad():
            return self.warp_to_current()

    @torch.no_grad()
    def crop_3ch(self) -> torch.Tensor:
        """Current-pose crop ``[B, 3, 11, 17]`` = (elev, sqrt(var), normalized age).

        This is the tensor the AME-2 encoder consumes (design §4.5). ``age`` is
        normalised to [0, 1] by ``max_age`` so the encoder sees a bounded channel.
        """
        warped = self.warp_to_current()
        warped_var = F.grid_sample(
            self.var,
            self._sample_grid(),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        warped_age = self._warp_age()
        unc = warped_var.clamp_min(1e-6).sqrt()
        age_n = (warped_age / max(self.max_age, 1e-6)).clamp(0.0, 1.0)
        stacked = torch.cat([warped, unc, age_n], dim=1)
        return stacked[:, :, 10:21, 7:24]

    @torch.no_grad()
    def _sample_grid(self) -> torch.Tensor:
        """Normalised sampling grid of the current base frame in anchor coordinates."""
        gs = self.grid_size
        res = self.resolution
        device = self.elev.device
        centers = self.x_min + (torch.arange(gs, device=device) + 0.5) * res
        gx = centers.view(1, -1).expand(gs, gs)
        gy = centers.view(-1, 1).expand(gs, gs)
        c = torch.cos(self.dpsi).view(-1, 1, 1)
        s = torch.sin(self.dpsi).view(-1, 1, 1)
        xg = c * gx.unsqueeze(0) - s * gy.unsqueeze(0) + self.dx_g.view(-1, 1, 1)
        yg = s * gx.unsqueeze(0) + c * gy.unsqueeze(0) + self.dy_g.view(-1, 1, 1)
        ix = (xg - self.x_min) / res - 0.5
        iy = (yg - self.y_min) / res - 0.5
        x_norm = (2.0 * ix + 1.0) / gs - 1.0
        y_norm = (2.0 * iy + 1.0) / gs - 1.0
        return torch.stack([x_norm, y_norm], dim=-1)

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
        self.dz_g[idx] = 0.0
        self.age[idx] = 1.0e4
        self.yaw0[idx] = 0.0


def wrap_angle(a: torch.Tensor) -> torch.Tensor:
    """Wrap angles to ``[-pi, pi)``."""
    return (a + math.pi) % (2 * math.pi) - math.pi
