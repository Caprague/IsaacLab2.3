# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import torch

from rsl_rl.networks import AME2Encoder


def test_ame2_encoder_shapes_and_gradients():
    torch.manual_seed(0)
    batch, num_points, point_dim = 2, 187, 3
    encoder = AME2Encoder(point_dim=point_dim, state_dim=64, attention_dim=64, map_dim=64, num_heads=4)
    points = torch.randn(batch, num_points, point_dim, requires_grad=True)
    state = torch.randn(batch, 64, requires_grad=True)
    mask = torch.ones(batch, num_points, dtype=torch.bool)
    mask[:, -10:] = False

    map_embedding, attention = encoder(points, state, point_mask=mask)
    assert map_embedding.shape == (batch, 64)
    assert attention.shape == (batch, 4, 1, num_points)
    assert torch.isfinite(map_embedding).all()

    map_embedding.sum().backward()
    assert points.grad is not None and torch.isfinite(points.grad).all()
    assert state.grad is not None and torch.isfinite(state.grad).all()


def test_ame2_encoder_encode_from_features():
    torch.manual_seed(1)
    encoder = AME2Encoder(point_dim=3, state_dim=32, attention_dim=32, map_dim=32, num_heads=4)
    local = torch.randn(2, 20, 32, requires_grad=True)
    mask = torch.ones(2, 20, dtype=torch.bool)
    state = torch.randn(2, 32)
    output, attention = encoder.encode_from_features(local, mask, state)
    assert output.shape == (2, 32)
    assert attention.shape == (2, 4, 1, 20)

