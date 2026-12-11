# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

from rsl_rl.networks import LSIOEncoder


def test_lsio_shapes_and_gradients():
    torch.manual_seed(0)
    batch, history, dim = 2, 20, 45
    encoder = LSIOEncoder(history_length=history, proprio_dim=dim, command_dim=3, output_dim=64)
    x = torch.randn(batch, history, dim, requires_grad=True)
    out = encoder(x)
    assert out.shape == (batch, 64)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_lsio_rejects_wrong_history_length():
    encoder = LSIOEncoder(history_length=20, proprio_dim=45, command_dim=3, output_dim=64)
    with pytest.raises(ValueError):
        encoder(torch.randn(2, 6, 45))


def test_lsio_short_window_uses_latest_steps():
    torch.manual_seed(1)
    encoder = LSIOEncoder(history_length=6, proprio_dim=15, command_dim=3, output_dim=32)
    out = encoder(torch.randn(2, 6, 15))
    assert out.shape == (2, 32)
