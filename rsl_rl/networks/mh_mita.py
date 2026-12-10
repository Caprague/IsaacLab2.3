# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Multi-head Mixture-of-Top-k Attention (MH-MiTA) for terrain tokens.

This module implements a masked multi-head version of MiTA self-attention.
It compresses all key-value pairs into ``num_landmarks`` shared values and
routes every query to ``routed_experts`` deformable top-k experts.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import functional as F


def _masked_softmax(scores: torch.Tensor, valid: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Softmax over ``dim`` that returns zero where no key is valid."""
    has_valid = valid.any(dim=dim, keepdim=True)
    safe_valid = valid & has_valid
    masked_scores = scores.masked_fill(~safe_valid, torch.finfo(scores.dtype).min)
    weights = torch.softmax(masked_scores, dim=dim)
    weights = weights * valid.to(weights.dtype)
    denominator = weights.sum(dim=dim, keepdim=True)
    return weights / denominator.clamp_min(torch.finfo(weights.dtype).tiny)


class MHMiTA(nn.Module):
    """Multi-head MiTA self-attention with an optional padding mask."""

    def __init__(
        self,
        dim: int = 64,
        num_heads: int = 8,
        num_landmarks: int = 32,
        top_k: int = 32,
        routed_experts: int = 1,
        *,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        attention_dropout: float = 0.0,
        projection_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if dim <= 0 or dim % num_heads != 0:
            raise ValueError("dim must be positive and divisible by num_heads")
        if num_landmarks <= 0:
            raise ValueError("num_landmarks must be positive")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if routed_experts <= 0:
            raise ValueError("routed_experts must be positive")

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.num_landmarks = num_landmarks
        self.top_k = top_k
        self.routed_experts = routed_experts
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.attention_dropout = nn.Dropout(attention_dropout)
        self.projection = nn.Linear(dim, dim, bias=proj_bias)
        self.projection_dropout = nn.Dropout(projection_dropout)

    def _landmark_queries(self, query: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Pool query tokens into ``num_landmarks`` mask-aware landmark queries."""
        batch_size, num_heads, seq_len, head_dim = query.shape
        if valid.all():
            pooled = F.adaptive_avg_pool1d(
                query.reshape(batch_size * num_heads, head_dim, seq_len),
                self.num_landmarks,
            )
            return pooled.reshape(batch_size, num_heads, head_dim, self.num_landmarks).transpose(-1, -2)

        landmarks = []
        for index in range(self.num_landmarks):
            start = (index * seq_len) // self.num_landmarks
            end = ((index + 1) * seq_len + self.num_landmarks - 1) // self.num_landmarks
            window = query[:, :, start:end]
            mask = valid[:, None, start:end].to(query.dtype)
            denominator = mask.sum(dim=-1, keepdim=True)
            pooled = (window * mask.unsqueeze(-1)).sum(dim=-2, keepdim=True)
            landmarks.append(pooled / denominator.clamp_min(1.0).unsqueeze(-1))
        return torch.cat(landmarks, dim=-2)

    def _landmark_validity(self, valid: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = valid.shape
        masks = []
        for index in range(self.num_landmarks):
            start = (index * seq_len) // self.num_landmarks
            end = ((index + 1) * seq_len + self.num_landmarks - 1) // self.num_landmarks
            masks.append(valid[:, start:end].any(dim=-1))
        landmark_mask = torch.stack(masks, dim=-1)
        return landmark_mask[:, None, :].expand(batch_size, self.num_heads, self.num_landmarks)

    def _gather_experts(self, source: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """Gather ``[B, H, N, D]`` tensors into ``[B, H, m, k, D]`` experts."""
        gathered = []
        for landmark in range(indices.size(2)):
            index = indices[:, :, landmark, :, None].expand(-1, -1, -1, source.size(-1))
            gathered.append(torch.gather(source, dim=2, index=index))
        return torch.stack(gathered, dim=2)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        *,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run masked multi-head MiTA self-attention.

        Args:
            x: Token tensor of shape ``[B, N, C]``.
            padding_mask: Boolean ``[B, N]`` mask where ``True`` marks valid tokens.
            return_attention: Return the final ``[B, H, N, m+s*k]`` attention weights.

        Returns:
            Output tensor, or ``(output, attention_weights)``.
        """
        if x.ndim != 3 or x.size(-1) != self.dim:
            raise ValueError(f"x must have shape [B, N, {self.dim}], got {tuple(x.shape)}")

        batch_size, seq_len, _ = x.shape
        if self.num_landmarks > seq_len or self.top_k > seq_len or self.routed_experts > self.num_landmarks:
            raise ValueError("num_landmarks/top_k/routed_experts exceed the sequence length")

        valid = torch.ones((batch_size, seq_len), dtype=torch.bool, device=x.device)
        if padding_mask is not None:
            if padding_mask.shape != (batch_size, seq_len):
                raise ValueError(f"padding_mask must have shape {(batch_size, seq_len)}")
            valid = padding_mask.to(device=x.device, dtype=torch.bool)

        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        landmark_queries = self._landmark_queries(q, valid)
        landmark_validity = self._landmark_validity(valid).to(q.dtype)

        landmark_key_scores = torch.einsum("bhmd,bhnd->bhmn", landmark_queries, k) * self.scale
        expert_indices = landmark_key_scores.topk(self.top_k, dim=-1, largest=True, sorted=False).indices
        expert_keys = self._gather_experts(k, expert_indices)
        expert_values = self._gather_experts(v, expert_indices)
        expert_mask = self._gather_experts(
            valid[:, None, :, None].expand(-1, self.num_heads, -1, 1).to(k.dtype),
            expert_indices,
        ).squeeze(-1).to(torch.bool)

        shared_weights = _masked_softmax(
            landmark_key_scores,
            valid[:, None, None, :].expand(-1, self.num_heads, self.num_landmarks, -1),
            dim=-1,
        )
        landmark_values = torch.einsum("bhmn,bhnd->bhmd", shared_weights, v)

        routing_logits = torch.einsum("bhnd,bhmd->bhnm", q, landmark_queries)
        routing_logits = routing_logits.masked_fill(
            ~landmark_validity[:, :, None, :].to(torch.bool),
            torch.finfo(routing_logits.dtype).min,
        )
        routed_expert_indices = routing_logits.topk(
            self.routed_experts, dim=-1, largest=True, sorted=False
        ).indices

        routed_key_parts = []
        routed_value_parts = []
        routed_mask_parts = []
        for rank in range(self.routed_experts):
            route_index = routed_expert_indices[..., rank]
            gather_key = route_index[..., None, None].expand(
                -1, -1, -1, self.top_k, self.head_dim
            )
            routed_key_parts.append(torch.gather(expert_keys, dim=2, index=gather_key))
            routed_value_parts.append(torch.gather(expert_values, dim=2, index=gather_key))
            routed_mask_parts.append(
                torch.gather(
                    expert_mask,
                    dim=2,
                    index=route_index[..., None].expand(-1, -1, -1, self.top_k),
                )
            )

        local_keys = torch.cat(routed_key_parts, dim=3)
        local_values = torch.cat(routed_value_parts, dim=3)
        local_mask = torch.cat(routed_mask_parts, dim=-1)

        shared_keys = landmark_queries.unsqueeze(2).expand(-1, -1, seq_len, -1, -1)
        shared_values = landmark_values.unsqueeze(2).expand(-1, -1, seq_len, -1, -1)
        shared_mask = landmark_validity[:, :, None, :].to(torch.bool).expand(-1, -1, seq_len, -1)

        attention_keys = torch.cat((shared_keys, local_keys), dim=3)
        attention_values = torch.cat((shared_values, local_values), dim=3)
        attention_mask = torch.cat((shared_mask, local_mask), dim=3)

        attention_scores = torch.einsum("bhnd,bhned->bhne", q, attention_keys) * self.scale
        attention_weights = _masked_softmax(attention_scores, attention_mask, dim=-1)
        attention_weights = self.attention_dropout(attention_weights)
        output = torch.einsum("bhne,bhned->bhnd", attention_weights, attention_values)
        output = output.transpose(1, 2).reshape(batch_size, seq_len, self.dim)
        output = self.projection_dropout(self.projection(output))
        output = output * valid[:, :, None].to(output.dtype)

        if return_attention:
            return output, attention_weights.detach()
        return output

