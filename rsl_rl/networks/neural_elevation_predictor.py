# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shallow U-Net with gated residual for elevation completion.

The network denoises / inpaints a deterministic ray-projection grid. It outputs
a predicted elevation and a log-variance per cell. A learned gate blends the
raw input and the network prediction so confident observations can pass through
unchanged while occluded cells are filled by learned priors.

The grid is padded to a multiple of four before the two stride-2 encoder stages
and cropped back after decoding so the feature maps stay symmetric.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rsl_rl.utils import resolve_nn_activation


class NeuralElevationPredictor(nn.Module):
    """U-Net + gated residual elevation completion.

    Input  ``[B, 2, H, W]`` (elevation + validity mask) and outputs
    ``pred [B, H, W]``, ``log_var [B, H, W]``.
    """

    def __init__(
        self,
        in_channels: int = 2,
        grid_size: int = 30,
        enc_channels: tuple[int, int, int] = (16, 32, 64),
        activation: str = "elu",
        hole_value: float = -3.0,
        log_var_min: float = -10.0,
        log_var_max: float = 4.0,
    ) -> None:
        super().__init__()
        if len(enc_channels) != 3:
            raise ValueError("enc_channels must contain exactly three channel counts")
        self.grid_size = int(grid_size)
        self.hole_value = float(hole_value)
        # Bounded log-variance prevents the NLL from collapsing to -inf (which
        # drives exp(log_var) to underflow and produces NaN during backward).
        self.log_var_min = float(log_var_min)
        self.log_var_max = float(log_var_max)
        self.pad_size = (4 - self.grid_size % 4) % 4
        act = resolve_nn_activation(activation)

        c0, c1, c2 = enc_channels
        # Encoder: two stride-2 stages (input padded to a multiple of 4).
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, c0, 3, 2, 1), nn.BatchNorm2d(c0), act
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(c0, c1, 3, 2, 1), nn.BatchNorm2d(c1), act
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(c1, c2, 3, 1, 1), nn.BatchNorm2d(c2), act
        )

        # Decoder with one skip from enc1 and direct input reuse.
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.dec1 = nn.Sequential(
            nn.Conv2d(c2 + c0, c1, 3, 1, 1), nn.BatchNorm2d(c1), act
        )
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.dec2 = nn.Sequential(
            nn.Conv2d(c1 + in_channels, c0, 3, 1, 1), nn.BatchNorm2d(c0), act
        )

        self.raw_head = nn.Conv2d(c0, 1, 3, 1, 1)
        self.logvar_head = nn.Conv2d(c0, 1, 3, 1, 1)
        self.gate_head = nn.Conv2d(c0, 1, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict elevation and log-variance.

        Args:
            x: ``[B, in_channels, H, W]``. Channel 0 is raw elevation and
                channel 1 the validity mask.

        Returns:
            ``(elevation [B, H, W], log_var [B, H, W])``.
        """
        h, w = x.shape[2], x.shape[3]
        p = self.pad_size
        x_pad = F.pad(x, (0, p, 0, p))
        enc1 = self.enc1(x_pad)
        enc2 = self.enc2(enc1)
        bn = self.bottleneck(enc2)

        d1 = self.dec1(torch.cat([self.up1(bn), enc1], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d1), x_pad], dim=1))
        d2 = d2[:, :, :h, :w]

        raw = self.raw_head(d2).squeeze(1)
        log_var = self.logvar_head(d2).squeeze(1).clamp(self.log_var_min, self.log_var_max)
        gate = torch.sigmoid(self.gate_head(d2).squeeze(1))

        final = gate * raw + (1.0 - gate) * x[:, 0]
        return final, log_var
