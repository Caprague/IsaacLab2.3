# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sync the local ``rsl_rl/`` directory to an Isaac Sim Python environment.

This script copies the project-managed RSL RL library code to the Isaac Sim
Python environment on the training host, ensuring the training algorithm
library stays in sync with the project repository.

Behavior:
    - ``--target`` takes precedence over all automatic path resolution.
    - Otherwise, ``RSL_RL_PATH`` is used when it is set.
    - Otherwise, the script searches ``ISAACSIM_PATH`` for a unique RSL RL package.
    - If the target does not exist, the directory is created before syncing.
    - If the target already exists, all contents are removed and replaced
      with a fresh copy, eliminating any drift.

Usage:

.. code-block:: bash

    # Option 1: let the script discover rsl_rl under ISAACSIM_PATH.
    export ISAACSIM_PATH=/home/ls_gms/Isaac/IsaacSim5.1

    # Run the sync script
    python scripts/tools/setup_env/sync_rsl_rl.py
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import TextIO


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Sync the local rsl_rl/ directory to an Isaac Sim rsl_rl package.",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help=(
            "Path to the local rsl_rl/ source directory. "
            "Defaults to the 'rsl_rl/' folder at the project root (auto-detected relative to this script)."
        ),
    )
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help=("Target path to sync to. Overrides RSL_RL_PATH and ISAACSIM_PATH discovery."),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview the sync operation without making any changes.",
    )
    return parser.parse_args()


def resolve_source_dir(script_path: Path) -> Path:
    """Resolve the rsl_rl source directory.

    The source directory is expected to be at the project root, i.e.,
    ``<project_root>/rsl_rl/``.

    Args:
        script_path: Absolute path to this script file.

    Returns:
        Resolved source directory path.

    Raises:
        FileNotFoundError: If the source directory does not exist.
    """
    for parent in script_path.parents:
        source_dir = parent / "rsl_rl"
        if source_dir.is_dir():
            return source_dir
    raise FileNotFoundError(
        "Source directory not found in any parent of the sync script.\n"
        "Please ensure the 'rsl_rl/' folder exists at the project root or use --source <path>."
    )


def _is_rsl_rl_package(path: Path) -> bool:
    """Return whether a directory has the expected RSL RL package structure."""
    return (path / "__init__.py").is_file() and ((path / "runners").is_dir() or (path / "algorithms").is_dir())


def discover_rsl_rl_dirs(isaacsim_path: Path) -> list[Path]:
    """Search an Isaac Sim installation for valid ``rsl_rl`` package directories.

    Args:
        isaacsim_path: Root directory of the Isaac Sim installation.

    Returns:
        Sorted unique candidate directories.

    Raises:
        NotADirectoryError: If ``isaacsim_path`` is not a directory.
    """
    isaacsim_root = isaacsim_path.expanduser().resolve()
    if not isaacsim_root.is_dir():
        raise NotADirectoryError(f"ISAACSIM_PATH is not a directory: {isaacsim_root}")

    candidates: set[Path] = set()
    for current_dir, directory_names, _ in os.walk(isaacsim_root, topdown=True, followlinks=False):
        current_path = Path(current_dir)
        directory_names[:] = [
            name for name in directory_names if name not in {".git", ".venv", "__pycache__", "node_modules"}
        ]
        if current_path.name == "rsl_rl" and _is_rsl_rl_package(current_path):
            candidates.add(current_path.resolve())
            directory_names[:] = []

    return sorted(candidates)


def resolve_target_dir(
    target_override: str | None,
    environment: Mapping[str, str] | None = None,
    stdout: TextIO | None = None,
) -> Path:
    """Resolve the target directory from CLI, environment, or Isaac Sim discovery.

    Args:
        target_override: Explicit target path from ``--target`` argument.
        environment: Environment variables to inspect. Defaults to ``os.environ``.
        stdout: Stream used to explain automatic target discovery.

    Returns:
        Resolved target directory path.

    Raises:
        ValueError: If no target can be resolved, candidates are ambiguous, or
            the resolved target's last path component is not ``rsl_rl``.
        NotADirectoryError: If ``ISAACSIM_PATH`` does not point to a directory.
    """
    env = os.environ if environment is None else environment
    output = sys.stdout if stdout is None else stdout

    if target_override:
        target = Path(target_override)
    else:
        rsl_rl_path = env.get("RSL_RL_PATH", "").strip()
        if rsl_rl_path:
            target = Path(rsl_rl_path)
        else:
            isaacsim_path = env.get("ISAACSIM_PATH", "").strip()
            if not isaacsim_path:
                raise ValueError(
                    "Target path is not specified.\n"
                    "Use --target <path>, set RSL_RL_PATH, or set ISAACSIM_PATH so the script can discover rsl_rl."
                )

            candidates = discover_rsl_rl_dirs(Path(isaacsim_path))
            if not candidates:
                raise ValueError(f"No valid rsl_rl package found under ISAACSIM_PATH: {Path(isaacsim_path).resolve()}")
            if len(candidates) > 1:
                candidate_list = "\n".join(f"  - {candidate}" for candidate in candidates)
                raise ValueError(
                    "Multiple rsl_rl packages were found under ISAACSIM_PATH; use --target to choose one:\n"
                    f"{candidate_list}"
                )

            target = candidates[0]
            print(
                "[INFO] RSL_RL_PATH/--target 未设置；已从 ISAACSIM_PATH 自动发现 RSL RL 库，"
                f"将使用该路径作为同步目标: {target}",
                file=output,
            )

    # Safety check: the last folder in the path must be "rsl_rl"
    if target.name != "rsl_rl":
        raise ValueError(
            f"Target path's last folder is '{target.name}', but must be 'rsl_rl'.\n"
            f"Resolved path: {target.resolve()}\n"
            "The sync script only writes to directories named 'rsl_rl' to prevent "
            "accidental operations on unrelated folders.\n"
            "Please verify your RSL_RL_PATH or --target value."
        )
    return target


def _ignore_patterns(directory: str, filenames: list[str]) -> list[str]:
    """Return filenames to ignore during copy.

    Args:
        directory: Current directory being processed.
        filenames: List of filenames in the current directory.

    Returns:
        List of filenames to skip.
    """
    ignored = []
    for name in filenames:
        if name == "__pycache__" or name.endswith((".pyc", ".pyo")):
            ignored.append(name)
    return ignored


def clear_directory(target_dir: Path) -> None:
    """Remove all contents inside a directory without deleting the directory itself.

    Args:
        target_dir: Directory to clear.
    """
    for item in target_dir.iterdir():
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()


def sync_rsl_rl(source_dir: Path, target_dir: Path, dry_run: bool = False) -> None:
    """Sync the rsl_rl source directory to the target path.

    If the target does not exist, it is created.
    If the target exists, all its contents are removed and replaced with a
    fresh copy from the source.

    Args:
        source_dir: Path to the local ``rsl_rl/`` source directory.
        target_dir: Resolved RSL RL package path to synchronize.
        dry_run: If True, only preview the operation.
    """
    print(f"Source : {source_dir}")
    print(f"Target : {target_dir}")

    if dry_run:
        print("\n[DRY RUN] No changes will be made.\n")

    if not target_dir.exists():
        print(f"\nTarget does not exist. Creating: {target_dir}")
        if not dry_run:
            target_dir.mkdir(parents=True, exist_ok=True)
            print("Directory created.")
    else:
        if not target_dir.is_dir():
            raise RuntimeError(f"Target path exists but is not a directory: {target_dir}")
        print(f"\nTarget exists. Clearing all contents in: {target_dir}")
        if not dry_run:
            clear_directory(target_dir)
            print("Contents cleared.")

    print(f"Copying files from {source_dir} -> {target_dir} ...")
    if not dry_run:
        shutil.copytree(
            str(source_dir),
            str(target_dir),
            ignore=_ignore_patterns,
            dirs_exist_ok=True,
        )
    print("Sync complete.")


def main() -> None:
    """Entry point for the RSL RL sync script."""
    args = parse_args()

    try:
        script_path = Path(__file__).resolve()
        source_dir = Path(args.source).resolve() if args.source else resolve_source_dir(script_path)
        target_dir = resolve_target_dir(args.target)

        print("=" * 60)
        print("  RSL RL Sync Tool")
        print("=" * 60)

        sync_rsl_rl(source_dir, target_dir, dry_run=args.dry_run)

    except (OSError, ValueError, FileNotFoundError, RuntimeError) as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
