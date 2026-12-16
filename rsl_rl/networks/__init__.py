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
from .terrain_local_encoder import TerrainLocalEncoder  # Deprecated
from .slot_mita_encoder import SlotMiTAEncoder  # Deprecated
from .scan_cnn_encoder import ScanCNNEncoder
from .depth_image_encoder import DepthImageEncoder
from .teacher_encoders import HeightScanEncoder, PrivilegeEncoder
from .student_depth_cnn import StudentDepthCNN
from .scan_encoder import ScanEncoder

from .pose_estimator import PoseEstimator
from .displacement_estimator import DisplacementEstimator
from .ray_projection import RayProjection
from .neural_elevation_predictor import NeuralElevationPredictor, build_elevation_input
from .elevation_grid_memory import PersistentElevationGrid
from .ame2_encoder_grid import AME2EncoderGrid

__all__ = [
    "MLP",
    "EmpiricalDiscountedVariationNormalization",
    "EmpiricalNormalization",
    "HiddenState",
    "Memory",
    "MHA",
    "MHMiTA",
    "TerrainLocalEncoder",
    "SlotMiTAEncoder",
    "ScanCNNEncoder",
    "DepthImageEncoder",
    "HeightScanEncoder",
    "PrivilegeEncoder",
    "StudentDepthCNN",
    "ScanEncoder",
    "PoseEstimator",
    "DisplacementEstimator",
    "RayProjection",
    "NeuralElevationPredictor",
    "build_elevation_input",
    "PersistentElevationGrid",
    "AME2EncoderGrid",
]
