# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""AME-2 geometric-pipeline student for the Attention Mid360 depth task.

The deployable policy consumes only the noisy proprioceptive history and the
Mid360 depth image. It reconstructs a gravity-aligned elevation grid through a
learned pose estimator + deterministic ray projection + U-Net completion, encodes
the cropped 17x11 window with a CNN-on-grid attention encoder, and feeds the map
embedding together with the raw proprioceptive history into the actor MLP.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict
from torch.distributions import Normal

from rsl_rl.modules.actor_critic_attention import ActorCriticAttention
from rsl_rl.networks import (
    AME2EncoderGrid,
    DisplacementEstimator,
    PersistentElevationGrid,
    MLP,
    NeuralElevationPredictor,
    PoseEstimator,
    RayProjection,
    build_elevation_input,
)


class StudentAttentionAME2(nn.Module):
    """Geometric-pipeline attention student with a frozen teacher."""

    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        *,
        depth_obs_group: str = "mid360_depth_raw",
        teacher_scan_group: str = "mapScans",
        proprio_obs_group: str = "proprioception_noised",
        scan_size_x: int = 17,
        scan_size_y: int = 11,
        scan_channels: int = 3,
        state_embedding_dim: int = 64,
        map_embedding_dim: int = 64,
        mha_embed_dim: int = 64,
        slot_num_heads: int = 8,
        slot_dropout: float = 0.05,
        history_length: int = 6,
        command_dim: int = 3,
        action_dim: int = 12,
        depth_height: int = 32,
        depth_width: int = 180,
        depth_channels: int = 1,
        actor_hidden_dims: list[int] | None = None,
        critic_hidden_dims: list[int] | None = None,
        teacher_hidden_dims: list[int] | None = None,
        grid_size: int = 30,
        grid_resolution: float = 0.1,
        activation: str = "elu",
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        gravity_slice: tuple[int, int] | None = (6, 9),
        enable_memory: bool = True,
        memory_max_age: float = 15.0,
        memory_warp_var_gain: float = 0.5,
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

        self.obs_groups = obs_groups
        self.depth_obs_group = depth_obs_group
        self.teacher_scan_group = teacher_scan_group
        self.proprio_obs_group = proprio_obs_group
        self.scan_size_x = scan_size_x
        self.scan_size_y = scan_size_y
        self.scan_channels = scan_channels
        self.history_length = history_length
        self.action_dim = action_dim
        self.depth_height = depth_height
        self.depth_width = depth_width
        self.depth_channels = depth_channels
        self.depth_flat_dim = depth_height * depth_width * depth_channels
        self.grid_size = grid_size
        self.grid_resolution = float(grid_resolution)

        proprio = obs[proprio_obs_group]
        if proprio.ndim != 3 or proprio.shape[1] != history_length:
            raise ValueError(
                "proprioception observation must be [B, history_length, D]; "
                f"got {tuple(proprio.shape)} with history_length={history_length}"
            )
        proprio_dim = proprio.shape[-1]
        self.proprio_dim = proprio_dim

        depth_flat = obs[depth_obs_group]
        if depth_flat.ndim != 2 or depth_flat.shape[-1] < self.depth_flat_dim:
            raise ValueError(
                f"depth observation must contain at least {self.depth_flat_dim} pixels"
            )
        self.depth_aux_dim = depth_flat.shape[-1] - self.depth_flat_dim
        assert self.depth_aux_dim >= 1, "depth observation must append depth_image_age"

        # ------------------------------------------------------------------
        # geometric elevation front-end
        # ------------------------------------------------------------------
        # Gravity lives at [6:9] in the 45-d attention observation
        # (velocity_commands, imu_ang_vel, projected_gravity, ...).
        self.pose_estimator = PoseEstimator(
            history_length=history_length,
            proprio_dim=proprio_dim,
            activation=activation,
            gravity_slice=gravity_slice,
        )
        self.ray_projection = RayProjection(
            grid_size=grid_size,
            resolution=grid_resolution,
            width=depth_width,
            height=depth_height,
        )
        # 4 input channels: current elevation, validity, persistent-grid prior
        # elevation, persistent-grid prior validity. The prior channels are zero
        # until ``self._grid`` has been primed (see :meth:`_memory_prior`).
        self.elevation_predictor = NeuralElevationPredictor(
            in_channels=4, grid_size=grid_size, activation=activation
        )
        self.displacement_estimator = DisplacementEstimator(
            proprio_dim=proprio_dim, activation=activation
        )

        # ------------------------------------------------------------------
        # map encoder + actor
        # ------------------------------------------------------------------
        self.ame2_encoder = AME2EncoderGrid(
            grid_channels=scan_channels,
            grid_h=scan_size_y,
            grid_w=scan_size_x,
            token_dim=mha_embed_dim,
            state_dim=state_embedding_dim,
            map_dim=map_embedding_dim,
            num_heads=slot_num_heads,
            dropout=slot_dropout,
            activation=activation,
        )
        # Map-encoder query embedding from the latest proprioception frame.
        self.prop_emb = MLP(
            input_dim=proprio_dim, output_dim=state_embedding_dim, hidden_dims=(128,), activation=activation
        )

        self.student_actor = MLP(
            input_dim=history_length * proprio_dim + map_embedding_dim,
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

        # ------------------------------------------------------------------
        # frozen teacher
        # ------------------------------------------------------------------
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
        for param in self.teacher.parameters():
            param.requires_grad = False
        self.loaded_teacher = False

        self.noise_std_type = noise_std_type
        if noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown standard deviation type: {noise_std_type}")

        self.distribution: Normal | None = None
        self._last_map_embedding: torch.Tensor | None = None
        self._last_state_embedding: torch.Tensor | None = None
        self._last_elevation: torch.Tensor | None = None
        # Persistent-grid (memory) state. Advanced once per env step in ``act`` and
        # replayed in the PPO update through the grid crop stored in the rollout.
        self.enable_memory = bool(enable_memory)
        self.memory_max_age = float(memory_max_age)
        self.memory_warp_var_gain = float(memory_warp_var_gain)
        self._grid: PersistentElevationGrid | None = None
        self._psi_est: torch.Tensor | None = None
        self._prev_depth: torch.Tensor | None = None
        self._last_grid: torch.Tensor | None = None
        Normal.set_default_validate_args(False)

    # ------------------------------------------------------------------
    # input extraction
    # ------------------------------------------------------------------
    def _extract_inputs(
        self, obs: TensorDict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(depth, depth_age, proprio, prop_latest, prop_prev)``.

        ``depth`` is ``[B, C, H, W]``, ``depth_age`` is ``[B, aux]``,
        ``proprio`` is the full ``[B, T, D]`` history, ``prop_latest`` is
        ``[B, D]`` and ``prop_prev`` the previous ``[B, D]`` frame.
        """
        proprio = obs[self.proprio_obs_group]
        depth_flat = obs[self.depth_obs_group]
        depth = depth_flat[:, : self.depth_flat_dim].view(-1, self.depth_height, self.depth_width, self.depth_channels)
        depth = depth.permute(0, 3, 1, 2).contiguous()
        depth_age = depth_flat[:, self.depth_flat_dim : self.depth_flat_dim + self.depth_aux_dim]
        prop_latest = proprio[:, -1, :]
        prop_prev = proprio[:, max(0, proprio.shape[1] - 2), :]
        return depth, depth_age, proprio, prop_latest, prop_prev

    # ------------------------------------------------------------------
    # persistent grid (memory)
    # ------------------------------------------------------------------
    def _ensure_grid(self, batch: int, device: torch.device) -> PersistentElevationGrid:
        if self._grid is None or self._grid.elev.shape[0] != batch:
            self._grid = PersistentElevationGrid(
                batch_size=batch,
                grid_size=self.grid_size,
                resolution=self.grid_resolution,
                device=device,
                max_age=self.memory_max_age,
                warp_var_gain=self.memory_warp_var_gain,
            )
            self._psi_est = torch.zeros(batch, device=device)
            self._prev_depth = None
        return self._grid

    def _memory_advance(self, prop_latest: torch.Tensor, prop_prev: torch.Tensor, depth_flat: torch.Tensor) -> bool:
        """Warp the grid by the *estimated* displacement; return whether depth is fresh.

        Uses only the displacement estimator's own prediction (no simulator pose, no
        ground-truth odometry) so the map path stays deployable.
        """
        grid = self._ensure_grid(depth_flat.shape[0], depth_flat.device)
        disp = self.displacement_estimator(prop_latest, prop_prev).detach()
        self._psi_est = self._psi_est + disp[:, 3]
        fresh = self._prev_depth is None or bool((depth_flat != self._prev_depth).any())
        self._prev_depth = depth_flat.detach().clone()
        grid.accumulate_world(disp[:, 0], disp[:, 1], disp[:, 3], dz_w=disp[:, 2])
        return fresh

    def _student_encode(
        self,
        obs: TensorDict,
        cached_grid: torch.Tensor | None = None,
        advance_memory: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the geometric front-end and return ``(actor_input, map_emb, elevation)``.

        Args:
            obs: observation batch.
            cached_grid: ``[B, 3, 11, 17]`` grid crop recorded during ``act``. The PPO
                update replays minibatches out of order, so the stateful map cannot be
                recomputed there; the recorded crop keeps train/act consistent.
            advance_memory: advance + fuse the persistent grid (rollout only).
        """
        depth, depth_age, proprio, prop_latest, prop_prev = self._extract_inputs(obs)

        angle, d_lidar_base = self.pose_estimator(proprio)
        pitch, roll = angle[:, 0], angle[:, 1]

        depth_flat = depth.reshape(depth.shape[0], -1)
        depth_ranges = depth_flat[:, : self.depth_flat_dim]
        local_elev = self.ray_projection(depth_flat, pitch, roll, d_lidar_base)  # [B, H, W]

        valid_mask = (local_elev > self.ray_projection.hole_value + 1e-6).float()

        # Memory prior channels (from the persistent map, warped into this frame).
        fresh = False
        prior_elev = prior_valid = None
        if self.enable_memory and cached_grid is None:
            fresh = self._memory_advance(prop_latest, prop_prev, depth_ranges)
            prior_elev, prior_valid = self._grid.prior_channels()

        elev_in = build_elevation_input(local_elev, valid_mask, prior_elev, prior_valid)
        elevation, log_var = self.elevation_predictor(elev_in)  # [B, H, W] each

        # Persist the current prediction, then read the fused map for the encoder.
        if cached_grid is not None:
            grid = cached_grid
        elif self.enable_memory:
            if advance_memory and fresh:
                self._grid.fuse(elevation.detach(), log_var.detach(), self._psi_est, valid=valid_mask)
            grid = self._grid.crop_3ch()                        # [B, 3, 11, 17]
        else:
            crop = elevation[:, 10:21, 7:24].unsqueeze(1)       # [B, 1, 11, 17]
            unc = torch.exp(0.5 * log_var)[:, 10:21, 7:24].unsqueeze(1)
            age = depth_age[:, :1].reshape(-1, 1, 1, 1).expand(-1, 1, 11, 17)
            grid = torch.cat([crop, unc, age], dim=1)           # [B, 3, 11, 17]

        state_embedding = self.prop_emb(prop_latest)
        map_embedding, _ = self.ame2_encoder(grid, state_embedding)

        proprio_feat = proprio.reshape(proprio.shape[0], -1)
        actor_input = torch.cat([proprio_feat, map_embedding], dim=-1)

        self._last_map_embedding = map_embedding
        self._last_state_embedding = state_embedding
        self._last_elevation = elevation
        self._last_grid = grid.detach()
        return actor_input, map_embedding, elevation

    def _update_distribution(
        self, obs: TensorDict, cached_grid: torch.Tensor | None = None, advance_memory: bool = True
    ) -> None:
        actor_input, _, _ = self._student_encode(obs, cached_grid=cached_grid, advance_memory=advance_memory)
        mean = self.student_actor(actor_input)
        std = self.std.expand_as(mean) if self.noise_std_type == "scalar" else self.log_std.exp().expand_as(mean)
        self.distribution = Normal(mean, std)

    # ------------------------------------------------------------------
    # policy interface
    # ------------------------------------------------------------------
    def act(self, obs: TensorDict, cached_grid: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        """Sample an action.

        ``cached_grid`` is used by the PPO update to replay the grid crop recorded
        during rollout; passing it also suppresses state advancement.
        """
        self._update_distribution(obs, cached_grid=cached_grid, advance_memory=cached_grid is None)
        assert self.distribution is not None
        return self.distribution.sample()

    def act_inference(self, obs: TensorDict) -> torch.Tensor:
        actor_input, _, _ = self._student_encode(obs)
        return self.student_actor(actor_input)

    def evaluate(self, obs: TensorDict, **kwargs) -> torch.Tensor:
        critic_obs = torch.cat([obs[group] for group in self.obs_groups["critic"]], dim=-1)
        return self.student_critic(critic_obs)

    def evaluate_teacher(self, obs: TensorDict) -> torch.Tensor:
        with torch.no_grad():
            return self.teacher.act_inference(obs)

    def get_teacher_outputs(self, obs: TensorDict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the frozen teacher once and return ``(action, map_emb, state_emb)``.

        ``act_inference`` already populates the actor's cached embeddings, so a
        single forward pass provides all three distillation targets and avoids
        the three redundant teacher forwards of the legacy path.
        """
        with torch.no_grad():
            action = self.teacher.act_inference(obs)
            return action, self.teacher.actor.map_embedding, self.teacher.actor.state_embedding

    # ------------------------------------------------------------------
    # supervision accessors (used by the distillation algorithm)
    # ------------------------------------------------------------------
    def get_student_map_embedding(self, obs: TensorDict, cached_grid: torch.Tensor | None = None) -> torch.Tensor:
        if cached_grid is not None or self._last_map_embedding is None:
            _, map_embedding, _ = self._student_encode(
                obs, cached_grid=cached_grid, advance_memory=False
            )
            return map_embedding
        return self._last_map_embedding

    def get_teacher_map_embedding(self, obs: TensorDict) -> torch.Tensor:
        return self.teacher.get_map_embedding(obs)

    def get_student_state_embedding(self, obs: TensorDict) -> torch.Tensor:
        if self._last_state_embedding is None:
            _, _, _, prop_latest, _ = self._extract_inputs(obs)
            return self.prop_emb(prop_latest)
        return self._last_state_embedding

    def get_teacher_state_embedding(self, obs: TensorDict) -> torch.Tensor:
        return self.teacher.get_state_embedding(obs)

    def get_student_elevation(
        self, obs: TensorDict, cached_grid: torch.Tensor | None = None
    ) -> torch.Tensor:
        """30x30 elevation prediction (supervised by ``elev_full`` GT in stage 4)."""
        if cached_grid is not None or self._last_elevation is None:
            self._student_encode(obs, cached_grid=cached_grid, advance_memory=False)
        return self._last_elevation

    def get_student_displacement(self, obs: TensorDict) -> torch.Tensor:
        _, _, _, prop_latest, prop_prev = self._extract_inputs(obs)
        return self.displacement_estimator(prop_latest, prop_prev)

    # ------------------------------------------------------------------
    # bookkeeping
    # ------------------------------------------------------------------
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

    def reset(self, dones: torch.Tensor | None = None) -> None:
        """Clear cached embeddings and reset the persistent grid of terminated envs."""
        self._last_map_embedding = None
        self._last_state_embedding = None
        self._last_elevation = None
        self._last_grid = None
        if self._grid is not None and dones is not None:
            idx = dones.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
            if idx.numel():
                self._grid.reset(idx)
                self._psi_est[idx] = 0.0
                self._prev_depth = None

    def last_grid(self) -> torch.Tensor | None:
        """Grid crop recorded by the most recent :meth:`act` (for rollout storage)."""
        return self._last_grid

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

    def load_warmup(self, path: str, strict: bool = True) -> None:
        """Load the pre-warmed geometric front-end weights.

        ``path`` points to a warm-up checkpoint written by
        ``train_elevation_warmup.py`` whose top-level keys match the module
        attribute names below. The teacher and actor weights are untouched.

        The warm-up runs in the GRU environment whose per-frame proprioception is
        47-d (includes a 2-d gait ``phase``), whereas this Attention environment
        is 45-d. The ``phase`` lives in the leading columns, so the warm-up
        weights are truncated to the trailing ``target_prop`` columns per frame
        to match. Only the proprio-consuming input layers need this remap; the
        elevation predictor and ray projection are dimension-agnostic.
        """
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        target_prop = self.proprio_dim

        # --- PoseEstimator: temporal_conv.weight is [out, in_channels, kernel] ---
        if "pose_estimator" in checkpoint:
            sd = dict(checkpoint["pose_estimator"])
            for key, weight in list(sd.items()):
                if weight.dim() == 3 and key.endswith("temporal_conv.weight") and weight.shape[1] != target_prop:
                    src = weight.shape[1]
                    if src > target_prop:
                        sd[key] = weight[:, src - target_prop :, :].contiguous()
                        print(f"[warmup] pose_estimator {key}: {src} -> {target_prop} (drop {src - target_prop} leading)")
                    else:
                        raise ValueError(f"warm-up proprio dim {src} < target {target_prop}")
            self.pose_estimator.load_state_dict(sd, strict=strict)
            print(f"[INFO] Loaded pose_estimator (prop {target_prop}) from: {path}")

        # --- DisplacementEstimator: MLP first linear is [out, 2 * per_frame] ---
        if "displacement_estimator" in checkpoint:
            sd = dict(checkpoint["displacement_estimator"])
            dst_in = 2 * target_prop
            first_key = "mlp.0.weight"
            if first_key in sd and sd[first_key].shape[1] != dst_in:
                weight = sd[first_key]  # [out, 2*src_frame]
                src_in = weight.shape[1]
                if src_in % 2 != 0 or dst_in % 2 != 0:
                    raise ValueError(f"unexpected displacement input dims {src_in}/{dst_in}")
                src_frame = src_in // 2
                skip = src_frame - target_prop
                if skip < 0:
                    raise ValueError(f"warm-up per-frame {src_frame} < target {target_prop}")
                block0 = weight[:, skip:src_frame]
                block1 = weight[:, src_frame + skip : 2 * src_frame]
                sd[first_key] = torch.cat([block0, block1], dim=1).contiguous()
                print(f"[warmup] displacement_estimator {first_key}: {src_in} -> {dst_in} (per-frame {src_frame} -> {target_prop})")
            self.displacement_estimator.load_state_dict(sd, strict=strict)
            print(f"[INFO] Loaded displacement_estimator (2x{target_prop}) from: {path}")

        # --- ElevationPredictor / RayProjection: dimension-agnostic ---
        for name, module in (
            ("elevation_predictor", self.elevation_predictor),
            ("ray_projection", self.ray_projection),
        ):
            if name in checkpoint:
                module.load_state_dict(checkpoint[name], strict=False)
                print(f"[INFO] Loaded {name} from warm-up checkpoint: {path}")
            else:
                print(f"[WARNING] Warm-up checkpoint missing '{name}', skipped.")

    def load_state_dict(self, state_dict, strict: bool = True):
        if any("student_" in key for key in state_dict):
            student_keys = {k[len("student_") :]: v for k, v in state_dict.items() if k.startswith("student_")}
            for name, module in (
                ("pose_estimator", self.pose_estimator),
                ("ray_projection", self.ray_projection),
                ("elevation_predictor", self.elevation_predictor),
                ("displacement_estimator", self.displacement_estimator),
                ("ame2_encoder", self.ame2_encoder),
                ("prop_emb", self.prop_emb),
                ("actor", self.student_actor),
                ("critic", self.student_critic),
            ):
                sub_state = {k[len(name) + 1 :]: v for k, v in student_keys.items() if k.startswith(name + ".")}
                if sub_state:
                    module.load_state_dict(sub_state, strict=strict)
            if "std" in student_keys:
                self.std.data.copy_(student_keys["std"])
            teacher_keys = {k[len("teacher.") :]: v for k, v in state_dict.items() if k.startswith("teacher.")}
            if teacher_keys:
                self.teacher.load_state_dict(teacher_keys, strict=False)
            self.teacher.eval()
            self.loaded_teacher = True
            return True

        teacher_keys = {k[len("teacher.") :]: v for k, v in state_dict.items() if k.startswith("teacher.")}
        if teacher_keys:
            self.teacher.load_state_dict(teacher_keys, strict=False)
        else:
            self.teacher.load_state_dict(state_dict, strict=False)
        self.teacher.eval()
        self.loaded_teacher = True
        return False
