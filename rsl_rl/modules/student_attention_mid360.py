# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Deployable AME-2 student with Mid360 depth-image elevation completion."""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict
from torch.distributions import Normal

from rsl_rl.networks import (
    LSIOEncoder,
    MLP,
    Mid360ElevationCompletion,
    SlotMiTAEncoder,
    TerrainLocalEncoder,
)
from rsl_rl.modules.actor_critic_attention import ActorCriticAttention


class StudentAttentionAME2(nn.Module):
    """Student policy distilling from an AME-2 teacher.

    The deployable input is a structured Mid360 depth image.  A completion
    network regresses the teacher's robot-centric Cartesian elevation grid,
    which is then encoded by the same grid-mode local encoder and
    SlotMiTAEncoder used by the teacher.

    During early distillation the student's local encoder can be fed the
    teacher grid directly (``use_teacher_grid == True``) while the completion
    network is bootstrapped with supervised losses.  Once the predicted grid
    is close enough to the teacher grid the student switches to its own
    predicted grid (``use_teacher_grid == False``).
    """

    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        *,
        depth_obs_group: str = "mid360_depth_image",
        teacher_scan_group: str = "mapScans",
        proprio_obs_group: str = "proprioception_noised",
        scan_size_x: int = 17,
        scan_size_y: int = 11,
        scan_channels: int = 3,
        state_embedding_dim: int = 64,
        map_embedding_dim: int = 64,
        mha_embed_dim: int = 64,
        slot_num_heads: int = 8,
        slot_num_slots: int = 16,
        slot_top_k: int = 8,
        slot_routed_slots: int = 1,
        slot_layers: int = 1,
        slot_dropout: float = 0.05,
        terrain_positional_dim: int = 16,
        terrain_cnn_channels: tuple[int, ...] = (8, 48),
        terrain_kernel_size: int = 5,
        terrain_use_fusion: bool = False,
        history_length: int = 20,
        command_dim: int = 3,
        lsio_conv_channels: int = 16,
        lsio_kernel_size: int = 5,
        lsio_long_dim: int = 64,
        lsio_short_dim: int = 60,
        completion_in_channels: int = 4,
        completion_image_h: int = 32,
        completion_image_w: int = 180,
        completion_encoder_channels: tuple[int, ...] = (32, 64, 128),
        completion_bottleneck_dim: int = 128,
        completion_coord_dim: int = 16,
        completion_state_cond_dim: int = 32,
        completion_conf_floor: float = 0.05,
        actor_hidden_dims: list[int] = [512, 256, 128],
        critic_hidden_dims: list[int] = [512, 256, 128],
        teacher_hidden_dims: list[int] = [512, 256, 128],
        activation: str = "elu",
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        **kwargs,
    ) -> None:
        if kwargs:
            print(
                "StudentAttentionAME2 got unexpected arguments, which will be ignored: "
                + str(sorted(kwargs))
            )
        super().__init__()
        self.obs_groups = obs_groups
        self.depth_obs_group = depth_obs_group
        self.teacher_scan_group = teacher_scan_group
        self.proprio_obs_group = proprio_obs_group
        self.scan_size_x = scan_size_x
        self.scan_size_y = scan_size_y
        self.scan_channels = scan_channels
        self.completion_conf_floor = completion_conf_floor

        proprio_dim = obs[proprio_obs_group].shape[-1]
        if obs[proprio_obs_group].ndim != 3 or obs[proprio_obs_group].shape[1] != history_length:
            raise ValueError(
                "proprioception observation must be a [B, history_length, proprio_dim] tensor; "
                f"got {tuple(obs[proprio_obs_group].shape)} with history_length={history_length}"
            )
        self.history_length = history_length
        self.command_dim = command_dim
        self.student_state_encoder = LSIOEncoder(
            history_length=history_length,
            proprio_dim=proprio_dim,
            command_dim=command_dim,
            output_dim=state_embedding_dim,
            conv_channels=lsio_conv_channels,
            kernel_size=lsio_kernel_size,
            long_dim=lsio_long_dim,
            short_dim=lsio_short_dim,
            hidden_dims=(256, 128),
            activation=activation,
        )
        self.student_completion = Mid360ElevationCompletion(
            in_channels=completion_in_channels,
            image_h=completion_image_h,
            image_w=completion_image_w,
            grid_h=scan_size_y,
            grid_w=scan_size_x,
            encoder_channels=completion_encoder_channels,
            bottleneck_dim=completion_bottleneck_dim,
            coord_dim=completion_coord_dim,
            state_dim=state_embedding_dim,
            state_cond_dim=completion_state_cond_dim,
            activation=activation,
        )
        self.student_local_encoder = TerrainLocalEncoder(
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
        num_critic_obs = 0
        for group in obs_groups["critic"]:
            num_critic_obs += obs[group].shape[-1]
        self.student_critic = MLP(
            input_dim=num_critic_obs,
            output_dim=1,
            hidden_dims=critic_hidden_dims,
            activation=activation,
        )

        # Fixed, teacher-identical Cartesian coordinates for the assembled grid.
        # The teacher map scanner is robot-centered again, and raw x/y are
        # scaled by 2.0 before clipping.
        x2 = torch.linspace(-1.6, 1.6, scan_size_x)
        y2 = torch.linspace(-1.0, 1.0, scan_size_y)
        grid_y2, grid_x2 = torch.meshgrid(y2, x2, indexing="ij")
        self.register_buffer("grid_x2", grid_x2)
        self.register_buffer("grid_y2", grid_y2)

        self.teacher = ActorCriticAttention(
            obs,
            {"basic": obs_groups["teacher_basic"], "scan": obs_groups["teacher_scan"], "critic": obs_groups["critic"]},
            num_actions,
            mha_embed_dim=mha_embed_dim,
            mha_num_heads=slot_num_heads,
            mha_dropout=slot_dropout,
            scan_size_x=scan_size_x,
            scan_size_y=scan_size_y,
            basic_obs_dims_list=[3, 3, 3, 12, 12, 12],
            basic_obs_history_length=3,
            actor_hidden_dims=teacher_hidden_dims,
            critic_hidden_dims=critic_hidden_dims,
            activation=activation,
            init_noise_std=init_noise_std,
        )
        self.teacher.eval()
        for parameter in self.teacher.parameters():
            parameter.requires_grad = False
        self.loaded_teacher = False

        # Distillation curriculum switch.
        self.use_teacher_grid = True

        self.noise_std_type = noise_std_type
        if noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown standard deviation type: {noise_std_type}")
        self.distribution: Normal | None = None
        self._last_state_embedding: torch.Tensor | None = None
        self._last_map_embedding: torch.Tensor | None = None
        self._last_attention: torch.Tensor | None = None
        self._last_elevation: torch.Tensor | None = None
        self._last_confidence: torch.Tensor | None = None
        self._last_teacher_grid: torch.Tensor | None = None
        self._last_body_mask: torch.Tensor | None = None
        self._last_body_mask_image: torch.Tensor | None = None
        Normal.set_default_validate_args(False)

    def _completion_forward(
        self, obs: TensorDict, state_embedding: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        depth = obs[self.depth_obs_group].permute(0, 3, 1, 2).contiguous()
        elevation, confidence, body_mask = self.student_completion(depth, state_embedding)
        self._last_body_mask_image = body_mask
        # Store the body mask in ray order (azimuth-major) for sensor visualization.
        self._last_body_mask = body_mask.transpose(1, 2).reshape(depth.shape[0], -1)
        return elevation, confidence, body_mask

    def _teacher_grid(self, obs: TensorDict) -> torch.Tensor:
        return obs[self.teacher_scan_group].reshape(-1, self.scan_size_y, self.scan_size_x, self.scan_channels)

    def _assemble_grid(self, elevation: torch.Tensor) -> torch.Tensor:
        batch_size = elevation.shape[0]
        x = self.grid_x2.unsqueeze(0).unsqueeze(-1).expand(batch_size, -1, -1, -1)
        y = self.grid_y2.unsqueeze(0).unsqueeze(-1).expand(batch_size, -1, -1, -1)
        return torch.cat((x, y, elevation.unsqueeze(-1)), dim=-1)

    def _student_encode(self, obs: TensorDict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        proprio = obs[self.proprio_obs_group]
        state_embedding = self.student_state_encoder(proprio)
        elevation, confidence, _ = self._completion_forward(obs, state_embedding)
        teacher_grid = self._teacher_grid(obs)

        self._last_elevation = elevation
        self._last_confidence = confidence
        self._last_teacher_grid = teacher_grid

        if self.use_teacher_grid:
            grid = teacher_grid
            valid = torch.ones(
                (grid.shape[0], self.scan_size_y * self.scan_size_x),
                dtype=torch.bool,
                device=grid.device,
            )
            local_features = self.student_local_encoder(grid)
        else:
            grid = self._assemble_grid(elevation)
            # Soft gating: scale token values by the continuous confidence, and
            # keep a conservative hard mask only for near-unobservable cells.
            local_features = self.student_local_encoder(grid)
            local_features = local_features * confidence.reshape(grid.shape[0], -1, 1)
            valid = (confidence > self.completion_conf_floor).reshape(grid.shape[0], -1)

        map_embedding, attention = self.student_terrain_encoder(local_features, state_embedding, point_mask=valid)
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
        with torch.no_grad():
            return self.teacher.get_map_embedding(obs)

    def get_teacher_state_embedding(self, obs: TensorDict) -> torch.Tensor:
        with torch.no_grad():
            return self.teacher.get_state_embedding(obs)

    def get_student_map_embedding(self, obs: TensorDict) -> torch.Tensor:
        # Reuse the embedding produced by the most recent ``_student_encode``
        # (the PPO ``act`` call on the same mini-batch) instead of running the
        # heavy Mid360 completion network a second time.  This halves the
        # update-phase compute and autograd activation memory.
        if self._last_map_embedding is None:
            _, map_embedding, _ = self._student_encode(obs)
            return map_embedding
        return self._last_map_embedding

    def get_student_state_embedding(self, obs: TensorDict) -> torch.Tensor:
        if self._last_state_embedding is None:
            return self.student_state_encoder(obs[self.proprio_obs_group])
        return self._last_state_embedding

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
    def last_predicted_elevation(self) -> torch.Tensor:
        if self._last_elevation is None:
            return torch.zeros(1, self.scan_size_y, self.scan_size_x)
        return self._last_elevation

    @property
    def last_predicted_confidence(self) -> torch.Tensor:
        if self._last_confidence is None:
            return torch.zeros(1, self.scan_size_y, self.scan_size_x)
        return self._last_confidence

    @property
    def last_teacher_grid(self) -> torch.Tensor:
        if self._last_teacher_grid is None:
            return torch.zeros(1, self.scan_size_y, self.scan_size_x, self.scan_channels)
        return self._last_teacher_grid

    @property
    def body_mask(self) -> torch.Tensor:
        if self._last_body_mask is None:
            return torch.zeros(1, self.student_completion.image_h * self.student_completion.image_w)
        return self._last_body_mask

    @property
    def body_mask_image(self) -> torch.Tensor:
        if self._last_body_mask_image is None:
            return torch.zeros(1, self.student_completion.image_h, self.student_completion.image_w)
        return self._last_body_mask_image

    @property
    def mha_attention_weights(self) -> torch.Tensor:
        if self._last_attention is None:
            return torch.zeros(1, 1)
        return self._last_attention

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
                ("completion", self.student_completion),
                ("local_encoder", self.student_local_encoder),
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
