# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project packaging tool."""

import importlib.util
import sys
import zipfile
from pathlib import Path

import pytest

PACKAGE_MODULE_FILE = Path(__file__).resolve().parents[1] / "package_project.py"
MODULE_SPEC = importlib.util.spec_from_file_location("package_project", PACKAGE_MODULE_FILE)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
package_project = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = package_project
MODULE_SPEC.loader.exec_module(package_project)


def _create_fake_project(tmp_path: Path) -> Path:
    """Create a small project tree containing retained and excluded entries."""
    project_root = tmp_path / "IsaacLab2.3"
    (project_root / "source" / "__pycache__").mkdir(parents=True)
    (project_root / ".git").mkdir()
    (project_root / ".thumbs").mkdir()
    (project_root / "logs" / "rsl_rl" / "run").mkdir(parents=True)
    (project_root / "outputs" / "run").mkdir(parents=True)

    (project_root / "README.md").write_text("keep", encoding="utf-8")
    (project_root / "source" / "module.py").write_text("keep", encoding="utf-8")
    (project_root / "source" / "__pycache__" / "module.pyc").write_bytes(b"skip")
    (project_root / ".git" / "config").write_text("skip", encoding="utf-8")
    (project_root / ".thumbs" / "preview.usd").write_bytes(b"skip")
    (project_root / "logs" / "rsl_rl" / "run" / "model.pt").write_bytes(b"skip")
    (project_root / "outputs" / "run" / "config.yaml").write_text("keep", encoding="utf-8")
    (project_root / "_isaac_sim").symlink_to("/opt/isaac-sim", target_is_directory=True)
    return project_root


def test_archive_preserves_rsl_rl_directory_and_excludes_generated_content(tmp_path):
    """The archive keeps the rsl_rl path but excludes its files and local tool data."""
    project_root = _create_fake_project(tmp_path)
    output_path = tmp_path / "package.zip"

    summary = package_project.create_archive(project_root, output_path)

    assert summary.file_count == 3
    assert summary.archive_bytes == output_path.stat().st_size
    assert output_path.stat().st_mode & 0o777 == 0o644
    with zipfile.ZipFile(output_path) as archive:
        names = set(archive.namelist())

    assert "IsaacLab2.3/README.md" in names
    assert "IsaacLab2.3/source/module.py" in names
    assert "IsaacLab2.3/outputs/run/config.yaml" in names
    assert "IsaacLab2.3/logs/rsl_rl/" in names
    assert "IsaacLab2.3/logs/rsl_rl/run/model.pt" not in names
    assert "IsaacLab2.3/.git/config" not in names
    assert "IsaacLab2.3/_isaac_sim" not in names
    assert "IsaacLab2.3/source/__pycache__/module.pyc" not in names
    assert "IsaacLab2.3/.thumbs/preview.usd" not in names


def test_existing_archive_requires_force(tmp_path):
    """The packager refuses to replace an existing archive unless requested."""
    project_root = _create_fake_project(tmp_path)
    output_path = tmp_path / "package.zip"
    output_path.write_bytes(b"existing")

    with pytest.raises(FileExistsError):
        package_project.create_archive(project_root, output_path)

    summary = package_project.create_archive(project_root, output_path, force=True)
    assert summary.archive_bytes is not None
    assert summary.sha256 is not None


def test_dry_run_does_not_create_archive(tmp_path):
    """Dry-run reports counts without writing the output file."""
    project_root = _create_fake_project(tmp_path)
    output_path = tmp_path / "package.zip"

    summary = package_project.create_archive(project_root, output_path, dry_run=True)

    assert summary.file_count == 3
    assert summary.archive_bytes is None
    assert not output_path.exists()
