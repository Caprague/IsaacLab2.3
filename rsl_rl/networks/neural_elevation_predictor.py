# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shallow U-Net with gated residual for elevation completion.

The network cleans up a deterministic ray-projection grid and inpaints cells that
received no return. It outputs a predicted elevation and a log-variance per cell.

Geometry-preserving design notes (v0.2.1, 2026-12-16)
----------------------------------------------------
Two properties matter for keeping stair edges sharp:

1. **Validity-aware gated residual.** The grid stores ``z`` relative to the base
   (negative below the base) and uses ``-3.0`` as the "no return" sentinel. A plain
   ``gate*raw + (1-gate)*input`` blend leaks that sentinel into the output and, more
   importantly, couples the gate decision between observed and empty cells: because
   empty cells dominate (>= 45%), the loss pushes the gate towards 1 everywhere and
   the network stops trusting the geometrically exact measurement where it exists.
   The blend is therefore applied **only inside the valid mask**::

       blended = gate * raw + (1 - gate) * measured
       final   = valid * blended + (1 - valid) * raw

   so empty cells are pure learned inpainting and observed cells can keep the
   measurement bit-exact.

2. **Single stride-2 stage.** A 30x30 grid with two stride-2 stages compresses the
   finest feature map to 8x8, i.e. 0.4 m per feature cell - wider than a stair
   tread. The decoder then cannot represent a one-cell step and regresses it into
   a ramp. With one stride-2 stage (30 -> 15) plus a full-resolution decode that
   sees the raw measurements, one-cell edges remain representable at ~20K params.

``gate`` is initialised close to zero (its weights to zero, so it starts spatially
constant) so training begins as a pure pass-through of the geometric projection and
only learns to replace cells that are not trustworthy.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rsl_rl.utils import resolve_nn_activation


def build_elevation_input(local_elev, valid, prior_elev=None, prior_valid=None) -> torch.Tensor:
    """Assemble the U-Net input ``[B, 4, H, W]`` from the current frame and the memory prior.

    Args:
        local_elev: ``[B, H, W]`` ray-projected elevation (``z`` relative to base).
        valid: ``[B, H, W]`` (or ``[B, 1, H, W]``) observation mask.
        prior_elev: optional ``[B, 1, H, W]`` warped persistent-grid elevation.
        prior_valid: optional ``[B, 1, H, W]`` warped persistent-grid validity.

    Returns:
        ``[B, 4, H, W]`` tensor ``(elev, valid, prior_elev, prior_valid)``. Missing
        priors are zero-filled, which the network learns to read as "no memory".
    """
    current = local_elev.unsqueeze(1) if local_elev.ndim == 3 else local_elev
    current = current.clamp(-3.0, 2.0)
    mask = valid.unsqueeze(1) if valid.ndim == 3 else valid
    if prior_elev is None:
        zeros = torch.zeros_like(current)
        return torch.cat([current, mask, zeros, zeros], dim=1)
    return torch.cat([current, mask, prior_elev, prior_valid], dim=1)


class NeuralElevationPredictor(nn.Module):
    """U-Net + validity-gated residual elevation completion.

    Input channels (``in_channels=4``, the default)::

        0: current-frame ray-projected elevation (``z`` relative to base, hole=-3)
        1: current-frame validity mask (1 where a LiDAR return exists)
        2: persistent-grid prior elevation, warped into the current base frame
        3: persistent-grid prior validity mask

    Channels 2-3 come from :class:`PersistentElevationGrid`; passing zeros is a
    valid "no memory" input (warm-up before the first depth frame, and any stage
    where the grid is disabled). Output ``pred [B, H, W]``, ``log_var [B, H, W]``.
    """

    def __init__(
        self,
        in_channels: int = 4,
        grid_size: int = 30,
        enc_channels: tuple[int, int, int] = (16, 32, 64),
        activation: str = "elu",
        hole_value: float = -3.0,
        log_var_min: float = -10.0,
        log_var_max: float = 4.0,
        gate_bias: float = -5.0,
    ) -> None:
        super().__init__()
        if len(enc_channels) != 3:
            raise ValueError("enc_channels must contain exactly three channel counts")
        if in_channels < 2:
            raise ValueError("in_channels must be at least 2 (elevation + validity)")
        self.grid_size = int(grid_size)
        self.hole_value = float(hole_value)
        # Bounded log-variance prevents the NLL from collapsing to -inf (which
        # drives exp(log_var) to underflow and produces NaN during backward).
        self.log_var_min = float(log_var_min)
        self.log_var_max = float(log_var_max)
        # Pad to a multiple of two so the single stride-2 stage stays symmetric.
        self.pad_size = (2 - self.grid_size % 2) % 2
        act = resolve_nn_activation(activation)

        c0, c1, c2 = enc_channels
        # Encoder: one stride-2 stage (30 -> 15) followed by two stride-1 stages so
        # the receptive field still covers neighbouring cells without destroying
        # one-cell resolution.
        self.enc1 = nn.Sequential(nn.Conv2d(in_channels, c0, 3, 2, 1), nn.BatchNorm2d(c0), act)
        self.enc2 = nn.Sequential(nn.Conv2d(c0, c1, 3, 1, 1), nn.BatchNorm2d(c1), act)
        self.bottleneck = nn.Sequential(nn.Conv2d(c1, c2, 3, 1, 1), nn.BatchNorm2d(c2), act)

        # Full-resolution decode: the upsampled bottleneck is concatenated with the
        # raw measurements so ground-truth edges can be reproduced exactly.
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.dec = nn.Sequential(
            nn.Conv2d(c2 + in_channels, c1, 3, 1, 1), nn.BatchNorm2d(c1), act,
            nn.Conv2d(c1, c0, 3, 1, 1), nn.BatchNorm2d(c0), act,
        )

        self.raw_head = nn.Conv2d(c0, 1, 3, 1, 1)
        self.logvar_head = nn.Conv2d(c0, 1, 3, 1, 1)
        self.gate_head = nn.Conv2d(c0, 1, 3, 1, 1)

        # Start as a pass-through (sigmoid(-5) ~= 0.007): the measured elevation is
        # geometrically exact where a ray hit, so the network must not begin by
        # smoothing observed cells. The raw branch still receives a full-strength
        # learning signal on empty cells, which is where inpainting happens.
        nn.init.constant_(self.gate_head.bias, float(gate_bias))
        nn.init.zeros_(self.gate_head.weight)

    def forward(self, x: torch.Tensor, return_gate: bool = False):
        """Predict elevation and log-variance.

        Args:
            x: ``[B, in_channels, H, W]``. Channel 0 is the ray-projected elevation
                (``z`` relative to the base, ``hole_value`` where no return), channel
                1 the validity mask.

        Args:
            x: Input grid (see above).
            return_gate: Also return the blend gate, used by the warm-up loss to
                keep observed cells close to a pass-through.

        Returns:
            ``(elevation [B, H, W], log_var [B, H, W])`` or
            ``(elevation, log_var, gate)`` when ``return_gate`` is set.
        """
        h, w = x.shape[2], x.shape[3]
        p = self.pad_size
        x_pad = F.pad(x, (0, p, 0, p)) if p else x

        enc1 = self.enc1(x_pad)
        enc2 = self.enc2(enc1)
        bn = self.bottleneck(enc2)

        dec = self.dec(torch.cat([self.up(bn), x_pad], dim=1))
        dec = dec[:, :, :h, :w]

        raw = self.raw_head(dec).squeeze(1)
        log_var = self.logvar_head(dec).squeeze(1).clamp(self.log_var_min, self.log_var_max)
        gate = torch.sigmoid(self.gate_head(dec).squeeze(1))

        valid = (x[:, 1] > 0.5).to(raw.dtype)
        measured = x[:, 0].clamp(self.hole_value, 2.0)
        blended = gate * raw + (1.0 - gate) * measured
        final = valid * blended + (1.0 - valid) * raw
        if return_gate:
            return final, log_var, gate
        return final, log_var
