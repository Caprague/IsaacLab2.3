# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

from rsl_rl.networks import SlotMiTAEncoder


def test_slot_mita_shapes_and_gradients():
    torch.manual_seed(0)
    batch, num_tokens, token_dim = 2, 32, 64
    encoder = SlotMiTAEncoder(
        token_dim=token_dim,
        state_dim=64,
        map_dim=64,
        num_heads=4,
        num_slots=8,
        top_k=6,
        routed_slots=1,
        slot_layers=1,
        dropout=0.0,
    )
    tokens = torch.randn(batch, num_tokens, token_dim, requires_grad=True)
    state = torch.randn(batch, 64, requires_grad=True)
    mask = torch.ones(batch, num_tokens, dtype=torch.bool)
    mask[:, -6:] = False

    map_embedding, attention = encoder(tokens, state, point_mask=mask)
    assert map_embedding.shape == (batch, 64)
    assert attention.shape == (batch, 4, 1, num_tokens)
    assert torch.isfinite(map_embedding).all()

    map_embedding.sum().backward()
    assert tokens.grad is not None and torch.isfinite(tokens.grad).all()
    assert state.grad is not None and torch.isfinite(state.grad).all()


def test_slot_mita_masks_invalid_tokens():
    torch.manual_seed(1)
    encoder = SlotMiTAEncoder(
        token_dim=32,
        state_dim=32,
        map_dim=32,
        num_heads=4,
        num_slots=6,
        top_k=4,
        routed_slots=1,
        dropout=0.0,
    )
    tokens = torch.randn(2, 20, 32)
    state = torch.randn(2, 32)
    mask = torch.ones(2, 20, dtype=torch.bool)
    mask[:, -5:] = False
    _, attention = encoder(tokens, state, point_mask=mask)
    attention_per_token = attention.sum(dim=(1, 2))  # [B, P]
    assert attention_per_token[~mask].sum() == 0.0


def test_slot_mita_rejects_large_top_k():
    encoder = SlotMiTAEncoder(token_dim=32, state_dim=32, num_heads=4, num_slots=6, top_k=8)
    with pytest.raises(ValueError):
        encoder(torch.randn(2, 6, 32), torch.randn(2, 32))
