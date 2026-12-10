# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import torch

from rsl_rl.networks import MHMiTA


def test_mh_mita_forward_backward_and_mask():
    torch.manual_seed(0)
    batch, seq_len, dim = 2, 32, 64
    model = MHMiTA(dim=dim, num_heads=4, num_landmarks=8, top_k=6, routed_experts=1)
    x = torch.randn(batch, seq_len, dim, requires_grad=True)
    mask = (torch.arange(seq_len).unsqueeze(0) < 20).expand(batch, seq_len)
    output = model(x, padding_mask=mask)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()
    assert torch.count_nonzero(output[:, ~mask[0]]) == 0
    loss = output.pow(2).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None for p in model.parameters())


def test_mh_mita_full_attention_scale_is_finite():
    torch.manual_seed(1)
    batch, seq_len, dim = 1, 32, 64
    model = MHMiTA(dim=dim, num_heads=4, num_landmarks=32, top_k=32, routed_experts=1)
    x = torch.randn(batch, seq_len, dim)
    output, attention = model(x, return_attention=True)

    assert output.shape == x.shape
    assert attention.shape == (batch, 4, seq_len, model.num_landmarks + model.top_k)
    assert torch.isfinite(output).all()

