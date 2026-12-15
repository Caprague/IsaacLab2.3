# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Deterministic Mid360 depth -> robot-centric elevation grid projection.

Converts the 5760-range Mid360 grid-pattern depth image into a gravity-aligned,
base-yaw-aligned elevation grid. The transform compensates the base pitch/roll
(estimated by :class:`PoseEstimator`) so the resulting grid is aligned with the
world horizontal plane.

Ray geometry mirrors ``isaaclab.sensors.patterns.mid360_grid_pattern``
(azimuth outer 180, zenith inner 32; zenith 97.2deg->37.8deg). The flattened
order is zenith-major, matching ``mid360_grid_depth_image``'s ``[32, 180]``
reshape.

The projection is chunked over the batch dimension so the ``[B, R, 3]`` ray
endpoint tensor never grows with ``B``; this keeps peak activation memory
bounded for large training batches.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

# Sentinel for cells with no hit, mirroring the AME-2 lockdown.
LIVOX_HOLE: float = -3.0


def mid360_ray_directions(
    width: int = 180,
    height: int = 32,
    min_zenith_deg: float = 37.8,
    max_zenith_deg: float = 97.2,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build Mid360 grid-pattern ray directions in the sensor frame.

    Returns:
        ``[width * height, 3]`` directions, zenith-major order (index
        ``z * width + a`` where ``z`` is the zenith index and ``a`` the
        azimuth index), consistent with ``mid360_grid_depth_image``.
    """
    azimuth = torch.linspace(0.0, 2.0 * math.pi, width, device=device)
    zenith = torch.linspace(
        math.radians(max_zenith_deg), math.radians(min_zenith_deg), height, device=device
    )
    az_grid, ze_grid = torch.meshgrid(azimuth, zenith, indexing="xy")
    # meshgrid(x, y, indexing="xy") yields shape (len(y), len(x)) = (height, width);
    # flatten is row-major so the zenith index is the outer loop.
    az = az_grid.reshape(-1)
    ze = ze_grid.reshape(-1)
    return torch.stack(
        [
            torch.sin(ze) * torch.cos(az),
            torch.sin(ze) * torch.sin(az),
            torch.cos(ze),
        ],
        dim=-1,
    )


def quat_wxyz_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """Convert quaternions ``(w, x, y, z)`` to rotation matrices ``[..., 3, 3]``."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], dim=-1),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], dim=-1),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dim=-1),
        ],
        dim=-2,
    )


def rot_y(theta: torch.Tensor) -> torch.Tensor:
    """Rotation about the y axis, input ``[...,]`` -> ``[..., 3, 3]``."""
    c = torch.cos(theta)
    s = torch.sin(theta)
    zero = torch.zeros_like(c)
    one = torch.ones_like(c)
    return torch.stack(
        [
            torch.stack([c, zero, s], dim=-1),
            torch.stack([zero, one, zero], dim=-1),
            torch.stack([-s, zero, c], dim=-1),
        ],
        dim=-2,
    )


def rot_x(phi: torch.Tensor) -> torch.Tensor:
    """Rotation about the x axis, input ``[...,]`` -> ``[..., 3, 3]``."""
    c = torch.cos(phi)
    s = torch.sin(phi)
    zero = torch.zeros_like(c)
    one = torch.ones_like(c)
    return torch.stack(
        [
            torch.stack([one, zero, zero], dim=-1),
            torch.stack([zero, c, -s], dim=-1),
            torch.stack([zero, s, c], dim=-1),
        ],
        dim=-2,
    )


class RayProjection(nn.Module):
    """Deterministic depth -> ``grid_size x grid_size`` elevation projection.

    The grid covers x,y in ``[-half_size, half_size]`` at ``resolution`` metres.
    Each valid ray endpoint ``r * R_b2h(dir_base) + d`` is scattered into the grid
    with an ``amax`` reduction; empty cells keep the ``hole_value`` sentinel.
    """

    def __init__(
        self,
        grid_size: int = 30,
        resolution: float = 0.1,
        width: int = 180,
        height: int = 32,
        min_zenith_deg: float = 37.8,
        max_zenith_deg: float = 97.2,
        lidar_offset: tuple[float, float, float] = (0.3002, 0.0, -0.0816),
        lidar_rot_wxyz: tuple[float, float, float, float] = (0.0, 0.99134, 0.0, 0.13132),
        hole_value: float = LIVOX_HOLE,
        min_range: float = 0.06,
        chunk_size: int = 1024,
    ) -> None:
        super().__init__()
        self.grid_size = int(grid_size)
        self.resolution = float(resolution)
        self.half_size = 0.5 * self.grid_size * self.resolution
        self.hole_value = float(hole_value)
        self.min_range = float(min_range)
        self.chunk_size = int(chunk_size)

        dir_sensor = mid360_ray_directions(
            width=width, height=height,
            min_zenith_deg=min_zenith_deg, max_zenith_deg=max_zenith_deg,
        )
        r_offset = quat_wxyz_to_matrix(
            torch.tensor(lidar_rot_wxyz, dtype=torch.float32).unsqueeze(0)
        )[0]
        # Sensor -> base directions (fixed rigid mounting rotation).
        dir_base = (r_offset @ dir_sensor.T).T
        self.register_buffer("dir_base", dir_base, persistent=False)

        t_offset = torch.tensor(lidar_offset, dtype=torch.float32)
        self.register_buffer("t_offset", t_offset, persistent=False)

    def project(
        self,
        depth: torch.Tensor,
        pitch: torch.Tensor,
        roll: torch.Tensor,
        d_lidar_base: torch.Tensor,
    ) -> torch.Tensor:
        """Project a flattened depth image into ``[B, grid_size, grid_size]``.

        Args:
            depth: ``[B, R]`` range values (metres, ``R = width * height``).
            pitch: ``[B]`` base pitch in the world frame (rad).
            roll: ``[B]`` base roll in the world frame (rad).
            d_lidar_base: ``[B, 3]`` lidar->base offset expressed in the
                horizontal base frame (metres).

        Returns:
            ``[B, grid_size, grid_size]`` elevation grid, ``hole_value`` for
            empty cells.
        """
        b, r = depth.shape
        ray_count = self.dir_base.shape[0]
        assert r == ray_count, f"expected {ray_count} rays, got {r}"

        gs = self.grid_size
        p_cells = gs * gs
        half = self.half_size
        res = self.resolution
        device = depth.device

        out = torch.full((b, p_cells), self.hole_value, device=device, dtype=depth.dtype)
        dir_base = self.dir_base.to(device)

        for start in range(0, b, self.chunk_size):
            end = min(start + self.chunk_size, b)
            out[start:end] = self._project_chunk(
                depth[start:end],
                pitch[start:end],
                roll[start:end],
                d_lidar_base[start:end],
                dir_base,
                half,
                res,
                gs,
            )
        return out.view(b, gs, gs)

    def _project_chunk(
        self,
        depth: torch.Tensor,
        pitch: torch.Tensor,
        roll: torch.Tensor,
        d_lidar_base: torch.Tensor,
        dir_base: torch.Tensor,
        half: float,
        res: float,
        gs: int,
    ) -> torch.Tensor:
        c = depth.shape[0]
        r = depth.shape[1]
        device = depth.device

        rot = (rot_y(-pitch) @ rot_x(-roll)).transpose(1, 2)  # [C,3,3]
        # dir_h[ci, ray, :] = dir_base[ray] @ rot[ci] (broadcasted matmul)
        dir_h = dir_base.unsqueeze(0) @ rot  # [C, R, 3]

        endpoints = d_lidar_base.unsqueeze(1) + depth.unsqueeze(-1) * dir_h  # [C, R, 3]
        x = endpoints[..., 0]
        y = endpoints[..., 1]
        z = endpoints[..., 2]

        valid = (
            (depth > self.min_range)
            & (x >= -half) & (x <= half)
            & (y >= -half) & (y <= half)
            & torch.isfinite(z)
        )
        ix = torch.round((x - (-half)) / res).to(torch.long).clamp(0, gs - 1)
        iy = torch.round((y - (-half)) / res).to(torch.long).clamp(0, gs - 1)
        cell = iy * gs + ix

        benv = torch.arange(c, device=device).unsqueeze(1).expand(c, r)
        p = gs * gs
        gidx = (benv * p + cell)[valid]
        z_valid = z[valid].to(depth.dtype)

        chunk_out = torch.full((c * p,), self.hole_value, device=device, dtype=depth.dtype)
        chunk_out.scatter_reduce_(0, gidx, z_valid, reduce="amax", include_self=True)
        return chunk_out.view(c, p)

    def forward(
        self,
        depth: torch.Tensor,
        pitch: torch.Tensor,
        roll: torch.Tensor,
        d_lidar_base: torch.Tensor,
    ) -> torch.Tensor:
        return self.project(depth, pitch, roll, d_lidar_base)
