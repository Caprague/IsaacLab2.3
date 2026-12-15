# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# =============================================================================
# DEPRECATED — 已弃用
# This module is only retained so the frozen stage4 teacher checkpoint can load.
# New code must NOT import or extend it. It will be removed once the teacher is
# migrated to the AME-2 CNN-on-grid encoder.
# =============================================================================


"""Slot-based Cross-MiTA terrain encoder.

This module uses a Slot Encoder conditioned on the (state + command) embedding
to produce MiTA landmark queries, and then applies standard MiTA unified
attention over the shared landmark and routed local experts.

* The slots play the role of MiTA landmark queries: each slot attends to the
  whole terrain to produce a shared (global) value, and selects its own top-k
  local terrain key-value pairs.
* A single state query routes to a small number of slots and attends over the
  routed local expert key-value pairs, producing the local feature.
* Shared landmark keys/values and routed local keys/values are concatenated and
  consumed by one softmax attention, whose output is then projected to the map
  embedding.

The previous terrain self-attention ``MHMiTA`` is intentionally not used here:
this module performs the MiTA routing directly between the state-conditioned
slots and the terrain tokens.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.utils import resolve_nn_activation


def _masked_softmax(scores: torch.Tensor, valid: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Softmax over ``dim`` that returns zero where no key is valid."""
    has_valid = valid.any(dim=dim, keepdim=True)
    safe_valid = valid & has_valid
    masked_scores = scores.masked_fill(~safe_valid, -1e9)
    weights = torch.softmax(masked_scores, dim=dim)
    weights = weights * valid.to(weights.dtype)
    denominator = weights.sum(dim=dim, keepdim=True)
    return weights / denominator.clamp_min(1e-12)


def _gather_tokens(source: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather ``[B, H, P, D]`` entries at ``[B, H, M, K]`` indices along the token axis."""
    batch_size, num_heads, num_experts, top_k = indices.shape
    feature_dim = source.size(-1)
    chunks = []
    for expert in range(num_experts):
        index = indices[:, :, expert, :, None].expand(-1, -1, -1, feature_dim)
        chunks.append(torch.gather(source, dim=2, index=index))
    return torch.stack(chunks, dim=2)  # [B, H, M, K, D]


def _gather_routed_indices(expert_indices: torch.Tensor, routed_indices: torch.Tensor) -> torch.Tensor:
    """Gather ``[B, H, m, k]`` expert indices at ``[B, H, 1, s]`` slot indices."""
    _, _, _, top_k = expert_indices.shape
    num_routed = routed_indices.size(-1)
    chunks = []
    for rank in range(num_routed):
        index = routed_indices[:, :, :, rank, None].expand(-1, -1, -1, top_k)
        chunks.append(torch.gather(expert_indices, dim=2, index=index))
    return torch.cat(chunks, dim=3)  # [B, H, 1, s * k]


class SlotMiTAEncoder(nn.Module):
    """Slot-conditioned cross-MiTA terrain encoder."""

    def __init__(
        self,
        token_dim: int = 64,
        state_dim: int = 64,
        map_dim: int = 64,
        num_heads: int = 8,
        num_slots: int = 16,
        top_k: int = 8,
        routed_slots: int = 1,
        slot_layers: int = 1,
        dropout: float = 0.05,
        activation: str = "elu",
    ) -> None:
        super().__init__()
        if token_dim <= 0 or token_dim % num_heads != 0:
            raise ValueError("token_dim must be positive and divisible by num_heads")
        if num_slots <= 0 or top_k <= 0 or routed_slots <= 0:
            raise ValueError("num_slots, top_k and routed_slots must be positive")
        if routed_slots > num_slots:
            raise ValueError("routed_slots cannot exceed num_slots")

        self.token_dim = token_dim
        self.state_dim = state_dim
        self.map_dim = map_dim
        self.num_heads = num_heads
        self.head_dim = token_dim // num_heads
        self.num_slots = num_slots
        self.top_k = top_k
        self.routed_slots = routed_slots
        self.slot_layers = slot_layers
        self.scale = self.head_dim**-0.5

        act = resolve_nn_activation(activation)

        # --- Slot Encoder: state/command embedding -> m anchor queries ---
        self.slots = nn.Parameter(torch.empty(num_slots, token_dim))
        nn.init.trunc_normal_(self.slots, std=0.02)
        self.context_proj = nn.Linear(state_dim, token_dim)
        self.slot_norm1 = nn.LayerNorm(token_dim)
        self.slot_attn = nn.MultiheadAttention(
            embed_dim=token_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.slot_norm2 = nn.LayerNorm(token_dim)
        self.slot_ffn = nn.Sequential(
            nn.Linear(token_dim, 2 * token_dim),
            act,
            nn.Linear(2 * token_dim, token_dim),
        )

        # --- Cross-attention projections ---
        self.query_proj = nn.Linear(state_dim, token_dim)
        self.key_proj = nn.Linear(token_dim, token_dim)
        self.value_proj = nn.Linear(token_dim, token_dim)
        self.attention_dropout = nn.Dropout(dropout)

        # --- Standard MiTA output projection ---
        self.output_proj = nn.Linear(token_dim, map_dim)

    def _encode_slots(self, state_embedding: torch.Tensor) -> torch.Tensor:
        """Encode the state/command embedding into ``[B, m, d]`` slot anchors."""
        batch_size = state_embedding.shape[0]
        context = self.context_proj(state_embedding).unsqueeze(1)  # [B, 1, d]
        anchors = self.slots.unsqueeze(0).expand(batch_size, -1, -1)  # [B, m, d]
        for _ in range(self.slot_layers):
            anchors = anchors + self.slot_attn(self.slot_norm1(anchors), context, context)[0]
            anchors = anchors + self.slot_ffn(self.slot_norm2(anchors))
        return anchors

    def forward(
        self,
        tokens: torch.Tensor,
        state_embedding: torch.Tensor,
        point_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode terrain tokens conditioned on a state/command embedding.

        Args:
            tokens: Terrain local features ``[B, P, token_dim]``.
            state_embedding: Fused proprioception/command embedding ``[B, D]``.
            point_mask: Boolean ``[B, P]`` where ``True`` marks a valid token.

        Returns:
            ``(map_embedding [B, map_dim], attention [B, H, 1, P])``.
        """
        if tokens.ndim != 3 or tokens.size(-1) != self.token_dim:
            raise ValueError("tokens must have shape [B, P, token_dim]")
        if state_embedding.ndim != 2 or state_embedding.size(-1) != self.state_dim:
            raise ValueError(f"state_embedding must have shape [B, {self.state_dim}]")

        batch_size, num_tokens, _ = tokens.shape
        if self.top_k > num_tokens:
            raise ValueError(f"top_k ({self.top_k}) cannot exceed the number of tokens ({num_tokens})")

        if point_mask is None:
            valid = torch.ones((batch_size, num_tokens), dtype=torch.bool, device=tokens.device)
        else:
            valid = point_mask.to(device=tokens.device, dtype=torch.bool)

        anchors = self._encode_slots(state_embedding)  # [B, m, d]
        anchors = anchors.reshape(batch_size, self.num_slots, self.num_heads, self.head_dim).transpose(1, 2)
        query = self.query_proj(state_embedding).reshape(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        keys = self.key_proj(tokens).reshape(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values = self.value_proj(tokens).reshape(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        # Shared (global) experts: memory-efficient attention via SDPA.  The dense
        # [B, H, m, P] attention-weight matrix is never materialized in fp32.
        valid_mask = valid[:, None, None, :]  # [B, 1, 1, P], broadcasts over heads/slots
        landmark_values = torch.nn.functional.scaled_dot_product_attention(
            anchors,
            keys,
            values,
            attn_mask=valid_mask,
            dropout_p=0.0,
        )

        # Local routed experts: each slot selects its own top-k terrain tokens.
        shared_scores = torch.einsum("bhmd,bhpd->bhmp", anchors, keys) * self.scale
        expert_indices = shared_scores.topk(self.top_k, dim=-1, largest=True, sorted=False).indices
        del shared_scores
        expert_keys = _gather_tokens(keys, expert_indices)
        expert_values = _gather_tokens(values, expert_indices)
        expert_valid = _gather_tokens(
            valid[:, None, :, None].expand(-1, self.num_heads, -1, 1).to(keys.dtype),
            expert_indices,
        ).squeeze(-1).to(torch.bool)

        # Route the single state query to ``routed_slots`` anchors.
        routing_logits = torch.einsum("bhnd,bhmd->bhnm", query, anchors)
        routed_indices = routing_logits.topk(self.routed_slots, dim=-1, largest=True, sorted=False).indices

        local_keys = []
        local_values = []
        local_mask = []
        for rank in range(self.routed_slots):
            route_index = routed_indices[..., rank]  # [B, H, 1]
            gather_index = route_index[..., None, None].expand(-1, -1, -1, self.top_k, self.head_dim)
            local_keys.append(torch.gather(expert_keys, dim=2, index=gather_index))
            local_values.append(torch.gather(expert_values, dim=2, index=gather_index))
            local_mask.append(
                torch.gather(
                    expert_valid,
                    dim=2,
                    index=route_index[..., None].expand(-1, -1, -1, self.top_k),
                )
            )

        local_keys = torch.cat(local_keys, dim=3)
        local_values = torch.cat(local_values, dim=3)
        local_mask = torch.cat(local_mask, dim=-1)

        # Standard MiTA unified attention over shared landmark and routed local
        # experts (see the MiTA reference implementation).
        shared_keys = anchors.unsqueeze(2)  # [B, H, 1, m, d]
        shared_values = landmark_values.unsqueeze(2)  # [B, H, 1, m, d]
        shared_mask = torch.ones(
            (batch_size, self.num_heads, 1, self.num_slots),
            dtype=torch.bool,
            device=tokens.device,
        )

        unified_keys = torch.cat((shared_keys, local_keys), dim=3)  # [B, H, 1, m+s*k, d]
        unified_values = torch.cat((shared_values, local_values), dim=3)
        unified_mask = torch.cat((shared_mask, local_mask), dim=-1)

        attention_scores = torch.einsum("bhnd,bhned->bhne", query, unified_keys) * self.scale
        attention_weights = _masked_softmax(attention_scores, unified_mask, dim=-1)
        attention_weights = self.attention_dropout(attention_weights)
        unified_out = torch.einsum("bhne,bhned->bhnd", attention_weights, unified_values)
        map_embedding = self.output_proj(
            unified_out.squeeze(2).transpose(1, 2).reshape(batch_size, self.token_dim)
        )

        # Interpretable local attention scattered back over terrain tokens.
        scatter_indices = _gather_routed_indices(expert_indices, routed_indices)
        local_weights = attention_weights[..., self.num_slots :]
        visual_attention = torch.zeros(
            (batch_size, self.num_heads, 1, num_tokens),
            dtype=attention_weights.dtype,
            device=tokens.device,
        )
        visual_attention.scatter_add_(3, scatter_indices, local_weights)

        return map_embedding, visual_attention.detach()
