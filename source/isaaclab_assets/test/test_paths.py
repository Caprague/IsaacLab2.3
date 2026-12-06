# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for project-local asset path resolution."""

import importlib.util
from pathlib import Path

PATHS_MODULE_FILE = Path(__file__).resolve().parents[1] / "isaaclab_assets" / "paths.py"
MODULE_SPEC = importlib.util.spec_from_file_location("isaaclab_assets_paths", PATHS_MODULE_FILE)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
paths = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(paths)


def test_project_root_uses_isaaclab_path(monkeypatch, tmp_path):
    """The checkout root exported by isaaclab.sh takes precedence."""
    monkeypatch.setenv("ISAACLAB_PATH", str(tmp_path))

    assert paths.get_project_root() == tmp_path.resolve()


def test_project_root_falls_back_to_package_location(monkeypatch):
    """Imports outside isaaclab.sh resolve the repository from this source tree."""
    monkeypatch.delenv("ISAACLAB_PATH", raising=False)

    assert paths.get_project_root() == Path(__file__).resolve().parents[3]


def test_custom_asset_paths_are_project_local():
    """Custom Go2 assets and scan data resolve below the project User directory."""
    assert Path(paths.GO2_MID360_USD_PATH).parts[-4:] == ("User", "Go2", "Go2HeadMid360", "go2_mid360.usd")
    assert Path(paths.GO2_MID360_NX_USD_PATH).parts[-4:] == (
        "User",
        "Go2",
        "Go2HeadMid360",
        "go2_orin_nx_mid360.usd",
    )
    assert Path(paths.GO2_D435X2_USD_PATH).parts[-4:] == (
        "User",
        "Go2",
        "Go2HeadD435X2",
        "go2_orin_nx_d435x2.usd",
    )
    assert Path(paths.MID360_CSV_PATH).parts[-4:] == ("User", "ScanCSV", "Mid360", "mid360.csv")
