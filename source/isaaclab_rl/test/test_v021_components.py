# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pure PyTorch tests for the v0.2.1 geometric elevation pipeline components."""

from __future__ import annotations

import math

import torch

from rsl_rl.networks import (
    AME2EncoderGrid,
    DisplacementEstimator,
    NeuralElevationPredictor,
    PersistentElevationGrid,
    PoseEstimator,
    RayProjection,
)


def test_pose_estimator_shapes() -> None:
    net = PoseEstimator(history_length=6, proprio_dim=45)
    x = torch.randn(4, 6, 45)
    angle, d = net(x)
    assert angle.shape == (4, 2)
    assert d.shape == (4, 3)
    (angle.square().mean() + d.square().mean()).backward()


def test_displacement_estimator_shapes() -> None:
    net = DisplacementEstimator(proprio_dim=45)
    t, t1 = torch.randn(4, 45), torch.randn(4, 45)
    out = net(t, t1)
    assert out.shape == (4, 4)
    out.square().mean().backward()


def test_ray_projection_flat_ground() -> None:
    proj = RayProjection(grid_size=30, resolution=0.1)
    b = 2
    r = proj.dir_base.shape[0]
    assert r == 180 * 32
    pitch = torch.zeros(b)
    roll = torch.zeros(b)
    d = torch.tensor([0.3, 0.0, -0.08]).unsqueeze(0).expand(b, -1)
    dir_z = proj.dir_base[:, 2]
    downward = dir_z < -1e-4
    depth = torch.zeros(b, r)
    # Place a flat ground ``ground_z`` below the base in the horizontal base
    # frame and only let downward rays hit it; the rest stay invalid.
    ground_z = -0.3
    depth[:, downward] = (
        (ground_z - d[:, 2:3]) / dir_z[downward].unsqueeze(0)
    ).clamp(min=0.06, max=3.0)
    grid = proj(depth, pitch, roll, d)
    assert grid.shape == (b, 30, 30)
    filled = (grid > proj.hole_value + 1e-6).sum().item()
    assert filled > 0


def test_neural_elevation_predictor_shapes() -> None:
    net = NeuralElevationPredictor(grid_size=30)
    x = torch.randn(2, 2, 30, 30, requires_grad=True)
    elev, logvar = net(x)
    assert elev.shape == (2, 30, 30)
    assert logvar.shape == (2, 30, 30)
    elev.square().mean().backward()
    assert x.grad is not None


def test_ame2_encoder_grid_shapes() -> None:
    net = AME2EncoderGrid(grid_channels=3, grid_h=11, grid_w=17)
    grid = torch.randn(2, 3, 11, 17)
    state = torch.randn(2, 64)
    emb, attn = net(grid, state)
    assert emb.shape == (2, 64)
    assert attn.shape[0] == 2


def test_persistent_grid_fusion() -> None:
    grid = PersistentElevationGrid(batch_size=2, grid_size=30, init_var=10.0, tau_min=0.5)
    elev = torch.full((2, 1, 30, 30), -3.0)
    elev[:, :, 10:21, 7:24] = 0.0
    grid.reset(torch.arange(2), prior_elev=elev)
    grid.var[:] = 0.01

    # Measurement is only valid inside the teacher window; elsewhere it is void.
    local_elev = torch.full((2, 30, 30), -3.0)
    local_elev[:, 10:21, 7:24] = 0.0
    local_logvar = torch.full((2, 30, 30), math.log(0.001))
    grid.fuse(local_elev, local_logvar, torch.zeros(2))

    noisy_elev = torch.full((2, 30, 30), -3.0)
    noisy_elev[:, 10:21, 7:24] = 5.0
    noisy_logvar = torch.full((2, 30, 30), math.log(100.0))
    grid.fuse(noisy_elev, noisy_logvar, torch.zeros(2))
    crop = grid.crop_17x11()
    assert crop.shape == (2, 1, 11, 17)
    assert (crop[:, 0].abs() < 1.0).float().mean() > 0.8
