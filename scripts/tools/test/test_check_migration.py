# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the migration path check tool."""

import importlib.util
import io
import sys
from pathlib import Path

CHECK_MODULE_FILE = Path(__file__).resolve().parents[1] / "setup_env" / "check_migration.py"
MODULE_SPEC = importlib.util.spec_from_file_location("check_migration", CHECK_MODULE_FILE)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
check_migration = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = check_migration
MODULE_SPEC.loader.exec_module(check_migration)


def _create_isaacsim(tmp_path: Path, version: str = "5.1.0-rc.19") -> Path:
    """Create a minimal Isaac Sim directory with a VERSION file."""
    isaacsim_root = tmp_path / "IsaacSim5.1"
    isaacsim_root.mkdir()
    (isaacsim_root / "VERSION").write_text(version, encoding="utf-8")
    return isaacsim_root


def test_parse_isaacsim_version_series():
    """Only Isaac Sim 5.1 series versions are accepted."""
    assert check_migration.parse_isaacsim_version("5.1.0-rc.19+release") == (5, 1)
    assert check_migration.is_isaacsim_5_1("5.1") is True
    assert check_migration.is_isaacsim_5_1("5.0.0") is False
    assert check_migration.is_isaacsim_5_1("6.1.0") is False
    assert check_migration.parse_isaacsim_version("invalid") is None


def test_migration_checks_create_symlink_and_validate_both_paths(tmp_path):
    """A valid Isaac Sim 5.1 installation creates the project symlink."""
    project_root = tmp_path / "IsaacLab2.3"
    project_root.mkdir()
    link_path = project_root / "_isaac_sim"
    isaacsim_root = _create_isaacsim(tmp_path)
    stdout = io.StringIO()
    stderr = io.StringIO()

    passed = check_migration.run_migration_checks(
        project_root,
        link_path,
        {"ISAACSIM_PATH": str(isaacsim_root), "ISAACLAB_PATH": str(project_root)},
        stdout,
        stderr,
    )

    assert passed is True
    assert link_path.is_symlink()
    assert link_path.resolve() == isaacsim_root.resolve()
    assert "[OK] 已创建 _isaac_sim" in stdout.getvalue()
    assert stderr.getvalue() == ""
    assert "./isaaclab.sh --install rsl_rl" in stdout.getvalue()
    assert "./isaaclab.sh --install rl_games" in stdout.getvalue()
    assert "./isaaclab.sh --install skrl" in stdout.getvalue()
    assert "./isaaclab.sh --install sb3" in stdout.getvalue()
    assert "./isaaclab.sh --install none" in stdout.getvalue()
    assert "./isaaclab.sh --install all" in stdout.getvalue()


def test_migration_checks_reject_wrong_isaacsim_version(tmp_path):
    """An incompatible Isaac Sim version does not create the symlink."""
    project_root = tmp_path / "IsaacLab2.3"
    project_root.mkdir()
    link_path = project_root / "_isaac_sim"
    isaacsim_root = _create_isaacsim(tmp_path, version="5.0.0")
    stderr = io.StringIO()

    passed = check_migration.run_migration_checks(
        project_root,
        link_path,
        {"ISAACSIM_PATH": str(isaacsim_root), "ISAACLAB_PATH": str(project_root)},
        io.StringIO(),
        stderr,
    )

    assert passed is False
    assert not link_path.exists()
    assert "当前项目需要 5.1.x" in stderr.getvalue()


def test_migration_checks_report_missing_and_mismatched_project_path(tmp_path):
    """Missing or stale ISAACLAB_PATH values produce corrective examples."""
    project_root = tmp_path / "IsaacLab2.3"
    project_root.mkdir()
    isaacsim_root = _create_isaacsim(tmp_path)
    link_path = project_root / "_isaac_sim"

    missing_stderr = io.StringIO()
    missing_passed = check_migration.run_migration_checks(
        project_root,
        link_path,
        {"ISAACSIM_PATH": str(isaacsim_root)},
        io.StringIO(),
        missing_stderr,
    )
    assert missing_passed is False
    assert "未设置 ISAACLAB_PATH" in missing_stderr.getvalue()
    assert f"export ISAACLAB_PATH={project_root}" in missing_stderr.getvalue()

    mismatched_stderr = io.StringIO()
    mismatched_passed = check_migration.run_migration_checks(
        project_root,
        link_path,
        {"ISAACSIM_PATH": str(isaacsim_root), "ISAACLAB_PATH": str(tmp_path)},
        io.StringIO(),
        mismatched_stderr,
    )
    assert mismatched_passed is False
    assert "ISAACLAB_PATH 与当前项目不匹配" in mismatched_stderr.getvalue()


def test_migration_checks_do_not_replace_wrong_symlink(tmp_path):
    """A pre-existing symlink to another installation is reported, not replaced."""
    project_root = tmp_path / "IsaacLab2.3"
    project_root.mkdir()
    link_path = project_root / "_isaac_sim"
    link_path.symlink_to(tmp_path / "other-isaacsim", target_is_directory=True)
    isaacsim_root = _create_isaacsim(tmp_path)
    stderr = io.StringIO()

    passed = check_migration.run_migration_checks(
        project_root,
        link_path,
        {"ISAACSIM_PATH": str(isaacsim_root), "ISAACLAB_PATH": str(project_root)},
        io.StringIO(),
        stderr,
    )

    assert passed is False
    assert link_path.resolve() == (tmp_path / "other-isaacsim").resolve()
    assert "ln -sfn" in stderr.getvalue()
