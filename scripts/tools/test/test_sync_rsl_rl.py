# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for RSL RL synchronization path resolution."""

import importlib.util
import io
import sys
from pathlib import Path

import pytest

SYNC_MODULE_FILE = Path(__file__).resolve().parents[1] / "setup_env" / "sync_rsl_rl.py"
MODULE_SPEC = importlib.util.spec_from_file_location("sync_rsl_rl", SYNC_MODULE_FILE)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
sync_rsl_rl = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = sync_rsl_rl
MODULE_SPEC.loader.exec_module(sync_rsl_rl)


def _create_rsl_rl_package(root: Path) -> Path:
    """Create a minimal directory matching the RSL RL package structure."""
    package = root / "rsl_rl"
    (package / "runners").mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "runners" / "__init__.py").write_text("", encoding="utf-8")
    return package


def test_resolve_source_dir_from_new_setup_env_location(tmp_path):
    """The moved script still finds the project-level rsl_rl source."""
    project_root = tmp_path / "IsaacLab2.3"
    source = _create_rsl_rl_package(project_root)
    script_path = project_root / "scripts" / "tools" / "setup_env" / "sync_rsl_rl.py"

    assert sync_rsl_rl.resolve_source_dir(script_path) == source


def test_discover_target_from_isaacsim_path(tmp_path):
    """A unique rsl_rl package under ISAACSIM_PATH is selected automatically."""
    isaacsim_root = tmp_path / "IsaacSim5.1"
    target = _create_rsl_rl_package(isaacsim_root / "kit" / "python" / "lib" / "python3.11" / "site-packages")
    stdout = io.StringIO()

    resolved = sync_rsl_rl.resolve_target_dir(
        None,
        environment={"ISAACSIM_PATH": str(isaacsim_root)},
        stdout=stdout,
    )

    assert resolved == target.resolve()
    assert "将使用该路径作为同步目标" in stdout.getvalue()


def test_explicit_rsl_rl_path_precedes_isaacsim_discovery(tmp_path):
    """RSL_RL_PATH is used without searching ISAACSIM_PATH."""
    isaacsim_root = tmp_path / "IsaacSim5.1"
    _create_rsl_rl_package(isaacsim_root / "site-packages")
    explicit_target = _create_rsl_rl_package(tmp_path / "explicit")
    stdout = io.StringIO()

    resolved = sync_rsl_rl.resolve_target_dir(
        None,
        environment={"ISAACSIM_PATH": str(isaacsim_root), "RSL_RL_PATH": str(explicit_target)},
        stdout=stdout,
    )

    assert resolved == explicit_target
    assert stdout.getvalue() == ""


def test_multiple_discovered_targets_require_explicit_selection(tmp_path):
    """Ambiguous ISAACSIM_PATH matches are rejected to prevent destructive syncs."""
    isaacsim_root = tmp_path / "IsaacSim5.1"
    _create_rsl_rl_package(isaacsim_root / "python3.10" / "site-packages")
    _create_rsl_rl_package(isaacsim_root / "python3.11" / "site-packages")

    with pytest.raises(ValueError, match="Multiple rsl_rl packages"):
        sync_rsl_rl.resolve_target_dir(
            None,
            environment={"ISAACSIM_PATH": str(isaacsim_root)},
            stdout=io.StringIO(),
        )
