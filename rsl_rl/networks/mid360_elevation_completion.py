# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Mid360 depth image to robot-centric 2.5D elevation completion.

This module regresses the teacher's robot-centric Cartesian elevation grid
(17 x 11, matching ``base_map_scanner``) from a structured Mid360 depth image
that may contain self-body occlusion and LiDAR dropout.  The depth image is
refreshed at 10 Hz, while an optional proprioception state embedding is
injected at the 50 Hz control rate.  Conditioning the elevation and confidence
decoders on that state embedding lets the predicted grid track the robot's
ego-motion between depth refreshes instead of staying frozen until the next
LiDAR frame.

The network has three heads:

* elevation: the teacher-normalized height of each Cartesian grid cell;
* confidence: per-cell validity, used to gate terrain tokens downstream;
* body mask: per-pixel self-occlusion probability, used only for visualization
  during Play (not part of the locomotion control path).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.networks.mlp import MLP
from rsl_rl.utils import resolve_nn_activation


def _cyclic_pad_h(x: torch.Tensor, pad: int) -> torch.Tensor:
    """Pad the horizontal (azimuth) axis with wrap-around columns."""
    if pad <= 0:
        return x
    return torch.cat([x[..., -pad:], x, x[..., :pad]], dim=-1)


class Mid360ElevationCompletion(nn.Module):
    """CNN completion network from Mid360 depth image to Cartesian elevation."""

    def __init__(
        self,
        in_channels: int = 4,
        image_h: int = 32,
        image_w: int = 180,
        grid_h: int = 11,
        grid_w: int = 17,
        encoder_channels: tuple[int, ...] = (32, 64, 128),
        bottleneck_dim: int = 128,
        coord_dim: int = 16,
        state_dim: int = 64,
        state_cond_dim: int = 32,
        activation: str = "elu",
    ) -> None:
        super().__init__()
        if len(encoder_channels) != 3:
            raise ValueError("encoder_channels must contain exactly three channel counts")

        self.in_channels = in_channels
        self.image_h = image_h
        self.image_w = image_w
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.num_cells = grid_h * grid_w
        self.state_dim = state_dim
        self.state_cond_dim = state_cond_dim

        act = resolve_nn_activation(activation)

        # Encoder: three stride-2 conv blocks with cyclic horizontal padding.
        c0, c1, c2 = encoder_channels
        self.conv1 = nn.Conv2d(in_channels, c0, kernel_size=5, stride=2, padding=(2, 0))
        self.conv2 = nn.Conv2d(c0, c1, kernel_size=5, stride=2, padding=(2, 0))
        self.conv3 = nn.Conv2d(c1, c2, kernel_size=5, stride=2, padding=(2, 0))
        self.act = act

        # Feature-map size after the encoder. ``out_h = (in_h + 2*pad_h - k)//s + 1``.
        enc_h = (image_h + 4 - 5) // 2 + 1
        enc_h = (enc_h + 4 - 5) // 2 + 1
        enc_h = (enc_h + 4 - 5) // 2 + 1
        enc_w = (image_w + 4 - 5) // 2 + 1
        enc_w = (enc_w + 4 - 5) // 2 + 1
        enc_w = (enc_w + 4 - 5) // 2 + 1
        self.enc_h = enc_h
        self.enc_w = enc_w

        self.bottleneck = MLP(
            input_dim=c2 * enc_h * enc_w,
            output_dim=bottleneck_dim,
            hidden_dims=(bottleneck_dim,),
            activation=activation,
        )
        self.state_proj = nn.Linear(state_dim, state_cond_dim)

        # Coordinate-conditioned decoders for the Cartesian grid heads.
        self.coord_embed = nn.Parameter(torch.randn(self.num_cells, coord_dim) * 0.02)
        head_input_dim = bottleneck_dim + coord_dim + state_cond_dim
        self.elevation_head = MLP(
            input_dim=head_input_dim,
            output_dim=1,
            hidden_dims=(bottleneck_dim,),
            activation=activation,
        )
        self.confidence_head = MLP(
            input_dim=head_input_dim,
            output_dim=1,
            hidden_dims=(bottleneck_dim,),
            activation=activation,
        )

        # Body-mask decoder: upsample the deepest feature map back to the image.
        self.body_conv1 = nn.Conv2d(c2, 64, kernel_size=3, padding=1)
        self.body_conv2 = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        self.body_conv3 = nn.Conv2d(32, 16, kernel_size=3, padding=1)
        self.body_out = nn.Conv2d(16, 1, kernel_size=1)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        x = _cyclic_pad_h(x, 2)
        x = self.act(self.conv1(x))
        x = _cyclic_pad_h(x, 2)
        x = self.act(self.conv2(x))
        x = _cyclic_pad_h(x, 2)
        x = self.act(self.conv3(x))
        return x

    def _decode_body(self, feature: torch.Tensor) -> torch.Tensor:
        x = self.act(self.body_conv1(feature))
        x = torch.nn.functional.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        x = self.act(self.body_conv2(x))
        x = torch.nn.functional.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        x = self.act(self.body_conv3(x))
        x = torch.nn.functional.interpolate(
            x, size=(self.image_h, self.image_w), mode="bilinear", align_corners=False
        )
        return self.body_out(x).squeeze(1)

    def forward(
        self, x: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict elevation, confidence and body mask.

        Args:
            x: Depth image ``[B, in_channels, image_h, image_w]`` in NCHW order.
            state: Optional 50 Hz proprioception state embedding ``[B, state_dim]``.
                When omitted, a zero state condition is used.

        Returns:
            Tuple ``(elevation [B, grid_h, grid_w], confidence [B, grid_h, grid_w],
            body_mask [B, image_h, image_w])``.
        """
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError("depth image must have shape [B, in_channels, image_h, image_w]")
        feature = self._encode(x)
        bottleneck = self.bottleneck(feature.flatten(1))
        batch_size = x.shape[0]
        coord = self.coord_embed.unsqueeze(0).expand(batch_size, -1, -1)
        state_cond = self.state_proj(state) if state is not None else torch.zeros(
            batch_size, self.state_cond_dim, device=x.device
        )
        condition = torch.cat(
            (
                bottleneck.unsqueeze(1).expand(-1, self.num_cells, -1),
                coord,
                state_cond.unsqueeze(1).expand(-1, self.num_cells, -1),
            ),
            dim=-1,
        )
        elevation = self.elevation_head(condition).squeeze(-1).view(batch_size, self.grid_h, self.grid_w)
        confidence = torch.sigmoid(self.confidence_head(condition).squeeze(-1).view(batch_size, self.grid_h, self.grid_w))
        body_mask = torch.sigmoid(self._decode_body(feature))
        return elevation, confidence, body_mask
