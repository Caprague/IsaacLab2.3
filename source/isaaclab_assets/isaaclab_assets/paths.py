# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Project-local asset paths shared by custom Isaac Lab configurations."""

from __future__ import annotations

import os
from pathlib import Path


def get_project_root() -> Path:
    """Resolve the Isaac Lab project root.

    The path exported by ``isaaclab.sh`` takes precedence so tasks work regardless of which machine or home
    directory contains the checkout. If the project is imported outside that launch script, the package location is
    used as a fallback.

    Returns:
        Absolute path to the Isaac Lab project root.
    """
    configured_root = os.environ.get("ISAACLAB_PATH")
    if configured_root:
        return Path(configured_root).expanduser().resolve()
    return Path(__file__).resolve().parents[3]


PROJECT_ROOT = get_project_root()
"""Absolute path to the Isaac Lab project root."""

USER_ROOT = PROJECT_ROOT / "User"
"""Root directory for project-maintained user assets and data."""

GO2_ROOT = USER_ROOT / "Go2"
"""Root directory for project-maintained Go2 assets."""

GO2_MID360_USD_PATH = str(GO2_ROOT / "Go2HeadMid360" / "go2_mid360.usd")
"""Path to the simplified Go2 USD with a Mid-360 sensor and no Orin NX payload."""

GO2_MID360_NX_USD_PATH = str(GO2_ROOT / "Go2HeadMid360" / "go2_orin_nx_mid360.usd")
"""Path to the repaired Go2 USD with Mid-360 and Orin NX payloads."""

GO2_D435X2_USD_PATH = str(GO2_ROOT / "Go2HeadD435X2" / "go2_orin_nx_d435x2.usd")
"""Path to the repaired Go2 robot USD with two D435 sensors and an Orin NX payload."""

MID360_CSV_PATH = str(USER_ROOT / "ScanCSV" / "Mid360" / "mid360.csv")
"""Path to the Mid-360 scan pattern CSV."""
