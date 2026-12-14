# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Definitions for components of modules."""

from .memory import HiddenState, Memory
from .mlp import MLP
from .normalization import EmpiricalDiscountedVariationNormalization, EmpiricalNormalization

from .mha import MHA
from .mh_mita import MHMiTA
from .ame2_encoder import AME2Encoder
from .terrain_local_encoder import TerrainLocalEncoder
from .lsio_encoder import LSIOEncoder
from .slot_mita_encoder import SlotMiTAEncoder
from .mid360_elevation_completion import Mid360ElevationCompletion
from .scan_cnn_encoder import ScanCNNEncoder
from .depth_image_encoder import DepthImageEncoder
from .teacher_encoders import HeightScanEncoder, PrivilegeEncoder
from .student_depth_cnn import StudentDepthCNN
from .depth_token_encoder import DepthTokenEncoder
from .terrain_token_predictor import TerrainTokenPredictor
from .scan_encoder import ScanEncoder

__all__ = [
    "MLP",
    "EmpiricalDiscountedVariationNormalization",
    "EmpiricalNormalization",
    "HiddenState",
    "Memory",
    "MHA",
    "MHMiTA",
    "AME2Encoder",
    "TerrainLocalEncoder",
    "LSIOEncoder",
    "SlotMiTAEncoder",
    "Mid360ElevationCompletion",
    "ScanCNNEncoder",
    "DepthImageEncoder",
    "HeightScanEncoder",
    "PrivilegeEncoder",
    "StudentDepthCNN",
    "DepthTokenEncoder",
    "TerrainTokenPredictor",
    "ScanEncoder",
]
