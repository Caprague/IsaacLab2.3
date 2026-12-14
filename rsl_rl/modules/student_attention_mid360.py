# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Direct depth-token Attention student with frozen-teacher JEPA alignment."""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict
from torch.distributions import Normal

from rsl_rl.modules.actor_critic_attention import ActorCriticAttention
from rsl_rl.networks import (
    DepthTokenEncoder,
    LSIOEncoder,
    MLP,
    SlotMiTAEncoder,
    TerrainTokenPredictor,
)


class StudentAttentionAME2(nn.Module):
    """Attention student whose deployable path consumes only proprioception and depth.

    The validated GRU pipeline's one-channel Mid360 range image and cyclic CNN
    backbone are retained. Instead of reconstructing a dense elevation grid,
    the depth encoder produces task-relevant terrain tokens. A lightweight
    state-conditioned predictor refreshes those tokens at the 50 Hz control rate
    and predicts the frozen teacher's terrain-token representation.
    """

    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        *,
        depth_obs_group: str = "mid360_depth",
        teacher_scan_group: str = "mapScans",
        proprio_obs_group: str = "proprioception_noised",
        scan_size_x: int = 17,
        scan_size_y: int = 11,
        scan_channels: int = 3,
        state_embedding_dim: int = 64,
        map_embedding_dim: int = 64,
        mha_embed_dim: int = 64,
        slot_num_heads: int = 8,
        slot_num_slots: int = 8,
        slot_top_k: int = 8,
        slot_routed_slots: int = 1,
        slot_layers: int = 1,
        slot_dropout: float = 0.05,
        history_length: int = 10,
        command_dim: int = 3,
        action_dim: int = 12,
        lsio_conv_channels: int = 16,
        lsio_kernel_size: int = 5,
        lsio_long_dim: int = 64,
        lsio_short_dim: int = 60,
        terrain_predictor_hidden_dim: int = 128,
        depth_height: int = 32,
        depth_width: int = 180,
        depth_channels: int = 1,
        actor_hidden_dims: list[int] | None = None,
        critic_hidden_dims: list[int] | None = None,
        teacher_hidden_dims: list[int] | None = None,
        activation: str = "elu",
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        basic_obs_dims_list: list[int] | None = None,
        basic_obs_history_length: int = 3,
        **kwargs,
    ) -> None:
        if kwargs:
            print(
                "StudentAttentionAME2 got unexpected arguments, which will be ignored: "
                + str(sorted(kwargs))
            )
        super().__init__()

        actor_hidden_dims = actor_hidden_dims or [512, 256, 128]
        critic_hidden_dims = critic_hidden_dims or [512, 256, 128]
        teacher_hidden_dims = teacher_hidden_dims or [512, 256, 128]
        basic_obs_dims_list = basic_obs_dims_list or [3, 3, 3, 12, 12, 12]

        if mha_embed_dim != 64:
            raise ValueError(f"the depth CNN emits 64-dimensional tokens, got mha_embed_dim={mha_embed_dim}")

        self.obs_groups = obs_groups
        self.depth_obs_group = depth_obs_group
        self.teacher_scan_group = teacher_scan_group
        self.proprio_obs_group = proprio_obs_group
        self.scan_size_x = scan_size_x
        self.scan_size_y = scan_size_y
        self.scan_channels = scan_channels
        self.history_length = history_length
        self.command_dim = command_dim
        self.action_dim = action_dim
        self.depth_height = depth_height
        self.depth_width = depth_width
        self.depth_channels = depth_channels
        self.depth_flat_dim = depth_height * depth_width * depth_channels

        proprio = obs[proprio_obs_group]
        if proprio.ndim != 3 or proprio.shape[1] != history_length:
            raise ValueError(
                "proprioception observation must be a [B, history_length, proprio_dim] tensor; "
                f"got {tuple(proprio.shape)} with history_length={history_length}"
            )

        depth_flat = obs[depth_obs_group]
        if depth_flat.ndim != 2 or depth_flat.shape[-1] < self.depth_flat_dim:
            raise ValueError(
                f"depth observation must contain at least {self.depth_flat_dim} flattened range pixels; "
                f"got {tuple(depth_flat.shape)}"
            )
        self.depth_aux_dim = depth_flat.shape[-1] - self.depth_flat_dim
        if self.depth_aux_dim < 1:
            raise ValueError("depth observation must append depth_image_age after the flattened range image")

        self.student_state_encoder = LSIOEncoder(
            history_length=history_length,
            proprio_dim=proprio.shape[-1],
            command_dim=command_dim,
            output_dim=state_embedding_dim,
            conv_channels=lsio_conv_channels,
            kernel_size=lsio_kernel_size,
            long_dim=lsio_long_dim,
            short_dim=lsio_short_dim,
            hidden_dims=(256, 128),
            activation=activation,
        )
        self.student_depth_encoder = DepthTokenEncoder(
            grid_h=scan_size_y,
            grid_w=scan_size_x,
            token_dim=mha_embed_dim,
            activation=activation,
        )
        self.student_terrain_predictor = TerrainTokenPredictor(
            token_dim=mha_embed_dim,
            state_dim=state_embedding_dim,
            action_dim=action_dim,
            age_dim=self.depth_aux_dim,
            grid_h=scan_size_y,
            grid_w=scan_size_x,
            hidden_dim=terrain_predictor_hidden_dim,
            activation=activation,
        )
        self.student_terrain_encoder = SlotMiTAEncoder(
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
        self.student_actor = MLP(
            input_dim=state_embedding_dim + map_embedding_dim,
            output_dim=num_actions,
            hidden_dims=actor_hidden_dims,
            activation=activation,
        )

        num_critic_obs = sum(obs[group].shape[-1] for group in obs_groups["critic"])
        self.student_critic = MLP(
            input_dim=num_critic_obs,
            output_dim=1,
            hidden_dims=critic_hidden_dims,
            activation=activation,
        )

        self.teacher = ActorCriticAttention(
            obs,
            {
                "basic": obs_groups["teacher_basic"],
                "scan": obs_groups["teacher_scan"],
                "critic": obs_groups["critic"],
            },
            num_actions,
            mha_embed_dim=mha_embed_dim,
            mha_num_heads=slot_num_heads,
            mha_dropout=slot_dropout,
            scan_size_x=scan_size_x,
            scan_size_y=scan_size_y,
            basic_obs_dims_list=basic_obs_dims_list,
            basic_obs_history_length=basic_obs_history_length,
            actor_hidden_dims=teacher_hidden_dims,
            critic_hidden_dims=critic_hidden_dims,
            activation=activation,
            init_noise_std=init_noise_std,
        )
        self.teacher.eval()
        for parameter in self.teacher.parameters():
            parameter.requires_grad = False
        self.loaded_teacher = False

        self.noise_std_type = noise_std_type
        if noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown standard deviation type: {noise_std_type}")

        self.distribution: Normal | None = None
        self._last_depth_tokens: torch.Tensor | None = None
        self._last_terrain_tokens: torch.Tensor | None = None
        self._last_token_mask: torch.Tensor | None = None
        self._last_state_embedding: torch.Tensor | None = None
        self._last_map_embedding: torch.Tensor | None = None
        self._last_attention: torch.Tensor | None = None
        Normal.set_default_validate_args(False)

    def _depth_and_state_inputs(
        self, obs: TensorDict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        proprio = obs[self.proprio_obs_group]
        depth_flat = obs[self.depth_obs_group]
        depth = depth_flat[:, : self.depth_flat_dim].view(-1, self.depth_height, self.depth_width, self.depth_channels)
        depth = depth.permute(0, 3, 1, 2).contiguous()
        depth_aux = depth_flat[:, self.depth_flat_dim : self.depth_flat_dim + self.depth_aux_dim]
        previous_action = proprio[:, -1, -self.action_dim :]
        return depth, depth_aux, previous_action, proprio

    def _student_encode(self, obs: TensorDict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        depth, depth_aux, previous_action, proprio = self._depth_and_state_inputs(obs)
        state_embedding = self.student_state_encoder(proprio)
        depth_tokens, token_mask = self.student_depth_encoder(depth)
        terrain_tokens = self.student_terrain_predictor(
            depth_tokens,
            state_embedding,
            previous_action,
            depth_aux,
        )
        map_embedding, attention = self.student_terrain_encoder(
            terrain_tokens,
            state_embedding,
            point_mask=token_mask,
        )

        self._last_depth_tokens = depth_tokens
        self._last_terrain_tokens = terrain_tokens
        self._last_token_mask = token_mask
        self._last_state_embedding = state_embedding
        self._last_map_embedding = map_embedding
        self._last_attention = attention
        return state_embedding, map_embedding, attention

    def _update_distribution(self, obs: TensorDict) -> None:
        state_embedding, map_embedding, _ = self._student_encode(obs)
        mean = self.student_actor(torch.cat((state_embedding, map_embedding), dim=-1))
        std = self.std.expand_as(mean) if self.noise_std_type == "scalar" else self.log_std.exp().expand_as(mean)
        self.distribution = Normal(mean, std)

    def act(self, obs: TensorDict, **kwargs) -> torch.Tensor:
        self._update_distribution(obs)
        assert self.distribution is not None
        return self.distribution.sample()

    def act_inference(self, obs: TensorDict) -> torch.Tensor:
        state_embedding, map_embedding, _ = self._student_encode(obs)
        return self.student_actor(torch.cat((state_embedding, map_embedding), dim=-1))

    def evaluate(self, obs: TensorDict, **kwargs) -> torch.Tensor:
        critic_obs = torch.cat([obs[group] for group in self.obs_groups["critic"]], dim=-1)
        return self.student_critic(critic_obs)

    def evaluate_teacher(self, obs: TensorDict) -> torch.Tensor:
        with torch.no_grad():
            return self.teacher.act_inference(obs)

    def get_teacher_map_embedding(self, obs: TensorDict) -> torch.Tensor:
        return self.teacher.get_map_embedding(obs)

    def get_teacher_state_embedding(self, obs: TensorDict) -> torch.Tensor:
        return self.teacher.get_state_embedding(obs)

    def get_teacher_terrain_tokens(self, obs: TensorDict) -> torch.Tensor:
        return self.teacher.get_terrain_tokens(obs)

    def get_student_map_embedding(self, obs: TensorDict) -> torch.Tensor:
        if self._last_map_embedding is None:
            _, map_embedding, _ = self._student_encode(obs)
            return map_embedding
        return self._last_map_embedding

    def get_student_state_embedding(self, obs: TensorDict) -> torch.Tensor:
        if self._last_state_embedding is None:
            _, _, _, proprio = self._depth_and_state_inputs(obs)
            return self.student_state_encoder(proprio)
        return self._last_state_embedding

    def get_student_terrain_tokens(self, obs: TensorDict) -> torch.Tensor:
        if self._last_terrain_tokens is None:
            self._student_encode(obs)
        return self._last_terrain_tokens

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

    @property
    def mha_attention_weights(self) -> torch.Tensor:
        if self._last_attention is None:
            return torch.zeros(1, 1)
        return self._last_attention

    @property
    def terrain_token_mask(self) -> torch.Tensor | None:
        return self._last_token_mask

    def reset(self, dones: torch.Tensor | None = None) -> None:
        return None

    def get_hidden_states(self):
        return None

    def detach_hidden_states(self, dones: torch.Tensor | None = None) -> None:
        return None

    def update_normalization(self, obs: TensorDict) -> None:
        return None

    def train(self, mode: bool = True) -> "StudentAttentionAME2":
        super().train(mode)
        self.teacher.eval()
        return self

    def load_state_dict(self, state_dict, strict: bool = True):
        if any("student_" in key for key in state_dict):
            student_keys = {
                key[len("student_") :]: value for key, value in state_dict.items() if key.startswith("student_")
            }
            for name, module in (
                ("state_encoder", self.student_state_encoder),
                ("depth_encoder", self.student_depth_encoder),
                ("terrain_predictor", self.student_terrain_predictor),
                ("terrain_encoder", self.student_terrain_encoder),
                ("actor", self.student_actor),
                ("critic", self.student_critic),
            ):
                sub_state = {
                    key[len(name) + 1 :]: value for key, value in student_keys.items() if key.startswith(name + ".")
                }
                if sub_state:
                    module.load_state_dict(sub_state, strict=strict)
            if "std" in student_keys:
                self.std.data.copy_(student_keys["std"])
            teacher_keys = {
                key[len("teacher.") :]: value for key, value in state_dict.items() if key.startswith("teacher.")
            }
            if teacher_keys:
                self.teacher.load_state_dict(teacher_keys, strict=False)
            self.teacher.eval()
            self.loaded_teacher = True
            return True

        teacher_keys = {
            key[len("teacher.") :]: value for key, value in state_dict.items() if key.startswith("teacher.")
        }
        if teacher_keys:
            self.teacher.load_state_dict(teacher_keys, strict=False)
        else:
            self.teacher.load_state_dict(state_dict, strict=False)
        self.teacher.eval()
        self.loaded_teacher = True
        return False
