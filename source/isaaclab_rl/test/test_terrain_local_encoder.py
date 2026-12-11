# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

from rsl_rl.networks import TerrainLocalEncoder


def test_grid_mode_shapes_and_gradients():
    torch.manual_seed(0)
    batch, height, width, channels = 2, 11, 17, 3
    encoder = TerrainLocalEncoder(
        in_channels=channels,
        out_dim=64,
        grid_h=height,
        grid_w=width,
        use_fusion=False,
    )
    x = torch.randn(batch, height, width, channels, requires_grad=True)
    tokens = encoder(x)
    assert tokens.shape == (batch, height * width, 64)
    assert torch.isfinite(tokens).all()
    tokens.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_grid_mode_with_fusion():
    torch.manual_seed(1)
    encoder = TerrainLocalEncoder(
        in_channels=3,
        out_dim=96,
        grid_h=11,
        grid_w=17,
        use_fusion=True,
    )
    tokens = encoder(torch.randn(2, 11, 17, 3))
    assert tokens.shape == (2, 11 * 17, 96)


def test_point_mode_shapes():
    torch.manual_seed(2)
    encoder = TerrainLocalEncoder(in_channels=3, out_dim=64, point_hidden_dims=(64,))
    tokens = encoder(torch.randn(2, 100, 3))
    assert tokens.shape == (2, 100, 64)


def test_fusion_off_requires_matching_out_dim():
    with pytest.raises(ValueError):
        TerrainLocalEncoder(
            in_channels=3,
            out_dim=63,
            grid_h=11,
            grid_w=17,
            use_fusion=False,
        )
