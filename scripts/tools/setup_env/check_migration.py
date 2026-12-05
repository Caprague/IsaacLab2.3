# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Validate Isaac Sim and Isaac Lab migration paths."""

from __future__ import annotations

import os
import re
import shlex
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import TextIO

PROJECT_ROOT = Path(__file__).resolve().parents[3]
"""Path to the current Isaac Lab project."""

ISAACSIM_LINK = PROJECT_ROOT / "_isaac_sim"
"""Project-local symlink used to access the Isaac Sim installation."""

REQUIRED_ISAACSIM_MAJOR = 5
REQUIRED_ISAACSIM_MINOR = 1


def parse_isaacsim_version(version_text: str) -> tuple[int, int] | None:
    """Parse the major and minor components of an Isaac Sim version string.

    Args:
        version_text: Version string read from the Isaac Sim ``VERSION`` file.

    Returns:
        A ``(major, minor)`` tuple, or ``None`` if the format is invalid.
    """
    match = re.match(r"^\s*(\d+)\.(\d+)", version_text)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def is_isaacsim_5_1(version_text: str) -> bool:
    """Return whether a version string belongs to the Isaac Sim 5.1 series."""
    version = parse_isaacsim_version(version_text)
    return version == (REQUIRED_ISAACSIM_MAJOR, REQUIRED_ISAACSIM_MINOR)


def _print_isaacsim_example(stderr: TextIO) -> None:
    """Print an example for configuring ``ISAACSIM_PATH``."""
    print("  示例:", file=stderr)
    print("    export ISAACSIM_PATH=/path/to/IsaacSim5.1", file=stderr)


def _print_isaaclab_example(stderr: TextIO, project_root: Path) -> None:
    """Print an example for configuring ``ISAACLAB_PATH``."""
    print("  示例:", file=stderr)
    print(f"    export ISAACLAB_PATH={shlex.quote(str(project_root))}", file=stderr)


def print_install_examples(stdout: TextIO) -> None:
    """Print supported project package installation and reinstallation commands."""
    print("\n功能包安装/重装（按需选择一项）:", file=stdout)
    print("  ./isaaclab.sh --install rsl_rl    # 仅安装/重装 RSL-RL", file=stdout)
    print("  ./isaaclab.sh --install rl_games  # 仅安装/重装 RL-Games", file=stdout)
    print("  ./isaaclab.sh --install skrl      # 仅安装/重装 skrl", file=stdout)
    print("  ./isaaclab.sh --install sb3       # 仅安装/重装 Stable-Baselines3", file=stdout)
    print("  ./isaaclab.sh --install none      # 重装项目包，不安装额外 RL 框架", file=stdout)
    print("  ./isaaclab.sh --install all       # 安装/重装全部 RL 框架", file=stdout)


def check_isaacsim_path(
    environment: Mapping[str, str],
    link_path: Path,
    stdout: TextIO,
    stderr: TextIO,
) -> bool:
    """Validate ``ISAACSIM_PATH`` and ensure the project-local symlink exists.

    Args:
        environment: Environment variables to inspect.
        link_path: Path of the project-local ``_isaac_sim`` symlink.
        stdout: Stream for successful status messages.
        stderr: Stream for errors and corrective examples.

    Returns:
        ``True`` if the Isaac Sim path is valid and the link is correct.
    """
    configured_path = environment.get("ISAACSIM_PATH", "").strip()
    if not configured_path:
        print("[ERROR] 未设置 ISAACSIM_PATH。", file=stderr)
        _print_isaacsim_example(stderr)
        return False

    isaacsim_root = Path(configured_path).expanduser().resolve()
    if not isaacsim_root.is_dir():
        print(f"[ERROR] ISAACSIM_PATH 指向的目录不存在: {isaacsim_root}", file=stderr)
        _print_isaacsim_example(stderr)
        return False

    version_file = isaacsim_root / "VERSION"
    if not version_file.is_file():
        print(f"[ERROR] 未找到 Isaac Sim 版本文件: {version_file}", file=stderr)
        return False

    try:
        version_text = version_file.read_text(encoding="utf-8").strip()
    except OSError as error:
        print(f"[ERROR] 无法读取 Isaac Sim 版本文件: {error}", file=stderr)
        return False

    if not is_isaacsim_5_1(version_text):
        print(
            f"[ERROR] Isaac Sim 版本不兼容: {version_text or '<empty>'}；当前项目需要 5.1.x。",
            file=stderr,
        )
        _print_isaacsim_example(stderr)
        return False

    if link_path.is_symlink():
        if link_path.resolve() == isaacsim_root:
            print(f"[OK] _isaac_sim 已正确指向: {isaacsim_root}", file=stdout)
            return True

        current_target = os.readlink(link_path)
        print(f"[ERROR] _isaac_sim 已存在，但指向: {current_target}", file=stderr)
        print("  请确认后手动修正，或执行:", file=stderr)
        print(f"    ln -sfn {shlex.quote(str(isaacsim_root))} {shlex.quote(str(link_path))}", file=stderr)
        return False

    if link_path.exists():
        print(f"[ERROR] {link_path} 已存在且不是软链接，脚本不会修改它。", file=stderr)
        return False

    try:
        link_path.symlink_to(isaacsim_root, target_is_directory=True)
    except OSError as error:
        print(f"[ERROR] 创建 _isaac_sim 软链接失败: {error}", file=stderr)
        return False

    print(f"[OK] 已创建 _isaac_sim -> {isaacsim_root}", file=stdout)
    return True


def check_isaaclab_path(
    environment: Mapping[str, str],
    project_root: Path,
    stdout: TextIO,
    stderr: TextIO,
) -> bool:
    """Validate that ``ISAACLAB_PATH`` points to the current project.

    Args:
        environment: Environment variables to inspect.
        project_root: Current Isaac Lab project root.
        stdout: Stream for successful status messages.
        stderr: Stream for errors and corrective examples.

    Returns:
        ``True`` if ``ISAACLAB_PATH`` is set to the current project.
    """
    configured_path = environment.get("ISAACLAB_PATH", "").strip()
    if not configured_path:
        print("[ERROR] 未设置 ISAACLAB_PATH。", file=stderr)
        _print_isaaclab_example(stderr, project_root)
        return False

    configured_root = Path(configured_path).expanduser().resolve()
    expected_root = project_root.resolve()
    if configured_root != expected_root:
        print(f"[ERROR] ISAACLAB_PATH 与当前项目不匹配: {configured_root}", file=stderr)
        print(f"  当前项目: {expected_root}", file=stderr)
        _print_isaaclab_example(stderr, project_root)
        return False

    print(f"[OK] ISAACLAB_PATH 与当前项目匹配: {expected_root}", file=stdout)
    return True


def run_migration_checks(
    project_root: Path,
    link_path: Path,
    environment: Mapping[str, str],
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> bool:
    """Run all migration checks and return whether they passed."""
    output = stdout if stdout is not None else sys.stdout
    error_output = stderr if stderr is not None else sys.stderr

    isaacsim_ok = check_isaacsim_path(environment, link_path, output, error_output)
    isaaclab_ok = check_isaaclab_path(environment, project_root, output, error_output)
    if isaacsim_ok and isaaclab_ok:
        print("[OK] 迁移路径检查通过。", file=output)
    else:
        print("[ERROR] 迁移路径检查未通过，请根据上方提示修正。", file=error_output)

    print_install_examples(output)
    return isaacsim_ok and isaaclab_ok


def main() -> int:
    """Run the migration path check CLI."""
    print("Isaac Lab 迁移路径检查", flush=True)
    print("=" * 60, flush=True)
    passed = run_migration_checks(PROJECT_ROOT, ISAACSIM_LINK, os.environ)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
