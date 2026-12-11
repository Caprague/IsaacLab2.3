# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Teacher actor-critic with an AME-2 attention-based terrain encoder."""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict
from torch.distributions import Normal

from rsl_rl.networks import EmpiricalNormalization, MLP, SlotMiTAEncoder, TerrainLocalEncoder


class ActorCriticAttentionAME2(nn.Module):
    """AME-2 teacher policy with a privileged MLP critic."""

    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        *,
        map_obs_group: str = "mapScans",
        scan_size_x: int = 17,
        scan_size_y: int = 11,
        scan_channels: int = 3,
        state_embedding_dim: int = 64,
        map_embedding_dim: int = 64,
        mha_embed_dim: int = 64,
        slot_num_heads: int = 8,
        slot_num_slots: int = 16,
        slot_top_k: int = 32,
        slot_routed_slots: int = 1,
        slot_layers: int = 1,
        slot_dropout: float = 0.05,
        terrain_positional_dim: int = 16,
        terrain_cnn_channels: tuple[int, ...] = (8, 48),
        terrain_kernel_size: int = 5,
        terrain_use_fusion: bool = False,
        actor_hidden_dims: list[int] = [512, 256, 128],
        critic_hidden_dims: list[int] = [512, 256, 128],
        activation: str = "elu",
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        basic_obs_normalization: bool = False,
        scan_obs_normalization: bool = False,
        critic_obs_normalization: bool = False,
        **kwargs,
    ) -> None:
        if kwargs:
            print(
                "ActorCriticAttentionAME2 got unexpected arguments, which will be ignored: "
                + str(sorted(kwargs))
            )
        super().__init__()
        self.obs_groups = obs_groups
        self.map_obs_group = map_obs_group
        self.scan_size_x = scan_size_x
        self.scan_size_y = scan_size_y
        self.scan_channels = scan_channels

        self.num_basic_obs = 0
        for group in obs_groups["basic"]:
            assert len(obs[group].shape) == 2
            self.num_basic_obs += obs[group].shape[-1]
        self.num_scan_obs = obs[map_obs_group].shape[-1]
        self.num_critic_obs = 0
        for group in obs_groups["critic"]:
            assert len(obs[group].shape) == 2
            self.num_critic_obs += obs[group].shape[-1]

        self.state_mlp = MLP(
            input_dim=self.num_basic_obs,
            output_dim=state_embedding_dim,
            hidden_dims=[256, 128],
            activation=activation,
        )
        self.local_encoder = TerrainLocalEncoder(
            in_channels=scan_channels,
            out_dim=mha_embed_dim,
            grid_h=scan_size_y,
            grid_w=scan_size_x,
            positional_dim=terrain_positional_dim,
            cnn_channels=terrain_cnn_channels,
            kernel_size=terrain_kernel_size,
            use_fusion=terrain_use_fusion,
            activation=activation,
        )
        self.terrain_encoder = SlotMiTAEncoder(
            token_dim=mha_embed_dim,
            state_dim=state_embedding_dim,
            map_dim=map_embedding_dim,
            num_heads=slot_num_heads,
            num_slots=slot_num_slots,
            top_k=slot_top_k,
            routed_slots=slot_routed_slots,
            slot_layers=slot_layers,
            dropout=slot_dropout,
            activation=activation,
        )
        self.actor = MLP(
            input_dim=state_embedding_dim + map_embedding_dim,
            output_dim=num_actions,
            hidden_dims=actor_hidden_dims,
            activation=activation,
        )
        self.critic = MLP(
            input_dim=self.num_critic_obs,
            output_dim=1,
            hidden_dims=critic_hidden_dims,
            activation=activation,
        )

        self.basic_obs_normalization = basic_obs_normalization
        self.basic_obs_normalizer = (
            EmpiricalNormalization(self.num_basic_obs) if basic_obs_normalization else nn.Identity()
        )
        self.scan_obs_normalization = scan_obs_normalization
        self.scan_obs_normalizer = (
            EmpiricalNormalization(self.num_scan_obs) if scan_obs_normalization else nn.Identity()
        )
        self.critic_obs_normalization = critic_obs_normalization
        self.critic_obs_normalizer = (
            EmpiricalNormalization(self.num_critic_obs) if critic_obs_normalization else nn.Identity()
        )

        self.noise_std_type = noise_std_type
        if noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown standard deviation type: {noise_std_type}")
        self.distribution: Normal | None = None
        self._last_map_embedding: torch.Tensor | None = None
        self._last_attention: torch.Tensor | None = None
        Normal.set_default_validate_args(False)

    def get_basic_obs(self, obs: TensorDict) -> torch.Tensor:
        return torch.cat([obs[group] for group in self.obs_groups["basic"]], dim=-1)

    def get_scan_obs(self, obs: TensorDict) -> torch.Tensor:
        scan = obs[self.map_obs_group]
        return scan.reshape(-1, self.scan_size_y, self.scan_size_x, self.scan_channels).reshape(
            -1, self.scan_size_y * self.scan_size_x, self.scan_channels
        )

    def get_scan_grid_obs(self, scan_obs: torch.Tensor) -> torch.Tensor:
        """Reshape a flattened scan ``[B, Y * X * C]`` into grid ``[B, Y, X, C]``."""
        return scan_obs.reshape(-1, self.scan_size_y, self.scan_size_x, self.scan_channels)

    def get_critic_obs(self, obs: TensorDict) -> torch.Tensor:
        return torch.cat([obs[group] for group in self.obs_groups["critic"]], dim=-1)

    def _encode(self, obs: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        basic_obs = self.basic_obs_normalizer(self.get_basic_obs(obs))
        scan_obs = self.scan_obs_normalizer(obs[self.map_obs_group])
        state_embedding = self.state_mlp(basic_obs)
        scan_grid = self.get_scan_grid_obs(scan_obs)
        local_features = self.local_encoder(scan_grid)
        batch_size = scan_grid.shape[0]
        valid = torch.ones(
            (batch_size, self.scan_size_y * self.scan_size_x),
            dtype=torch.bool,
            device=scan_grid.device,
        )
        map_embedding, attention = self.terrain_encoder(local_features, state_embedding, point_mask=valid)
        self._last_map_embedding = map_embedding
        self._last_attention = attention
        return state_embedding, map_embedding

    def _update_distribution(self, obs: TensorDict) -> None:
        state_embedding, map_embedding = self._encode(obs)
        mean = self.actor(torch.cat((state_embedding, map_embedding), dim=-1))
        std = self.std.expand_as(mean) if self.noise_std_type == "scalar" else self.log_std.exp().expand_as(mean)
        self.distribution = Normal(mean, std)

    def act(self, obs: TensorDict, **kwargs) -> torch.Tensor:
        self._update_distribution(obs)
        assert self.distribution is not None
        return self.distribution.sample()

    def act_inference(self, obs: TensorDict) -> torch.Tensor:
        state_embedding, map_embedding = self._encode(obs)
        return self.actor(torch.cat((state_embedding, map_embedding), dim=-1))

    def evaluate(self, obs: TensorDict, **kwargs) -> torch.Tensor:
        critic_obs = self.critic_obs_normalizer(self.get_critic_obs(obs))
        return self.critic(critic_obs)

    @property
    def action_mean(self) -> torch.Tensor:
        if self.distribution is None:
            return torch.zeros(1)
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        if self.distribution is None:
            return self.std.detach() if self.noise_std_type == "scalar" else self.log_std.exp().detach()
        return self.distribution.stddev

    @property
    def entropy(self) -> torch.Tensor:
        if self.distribution is None:
            return torch.zeros(1)
        return self.distribution.entropy().sum(dim=-1)

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.log_prob(actions).sum(dim=-1)

    def get_map_embedding(self, obs: TensorDict) -> torch.Tensor:
        _, map_embedding = self._encode(obs)
        return map_embedding

    @property
    def mha_attention_weights(self) -> torch.Tensor:
        if self._last_attention is None:
            return torch.zeros(1, 1)
        return self._last_attention

    def update_normalization(self, obs: TensorDict) -> None:
        if self.basic_obs_normalization:
            self.basic_obs_normalizer.update(self.get_basic_obs(obs))
        if self.scan_obs_normalization:
            self.scan_obs_normalizer.update(obs[self.map_obs_group])
        if self.critic_obs_normalization:
            self.critic_obs_normalizer.update(self.get_critic_obs(obs))

    def reset(self, dones: torch.Tensor | None = None) -> None:
        return None

    def get_hidden_states(self):
        return None

    def detach_hidden_states(self, dones: torch.Tensor | None = None) -> None:
        return None

    def load_state_dict(self, state_dict, strict: bool = True):
        super().load_state_dict(state_dict, strict=strict)
        return True

