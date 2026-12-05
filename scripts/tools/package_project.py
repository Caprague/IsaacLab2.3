# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Package the Isaac Lab working tree into a portable ZIP archive."""

from __future__ import annotations

import argparse
import hashlib
import os
import stat
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
"""Path to the Isaac Lab project root."""

PRESERVED_EMPTY_DIRECTORY = Path("logs/rsl_rl")
"""Directory that must exist in the archive without its large training contents."""

EXCLUDED_ROOT_ENTRIES = {".git", "_isaac_sim"}
"""Top-level entries that must never be copied into the archive."""

EXCLUDED_DIRECTORY_NAMES = {
    ".cache",
    ".codex",
    ".idea",
    ".ipynb_checkpoints",
    ".mypy_cache",
    ".nox",
    ".pytest_cache",
    ".qoder",
    ".ruff_cache",
    ".thumbs",
    ".tox",
    ".venv",
    "__pycache__",
    "node_modules",
    "venv",
}
"""Generated or tool-specific directory names excluded at any depth."""

EXCLUDED_FILE_NAMES = {".DS_Store", "Thumbs.db"}
"""Operating-system metadata files excluded from the archive."""

EXCLUDED_FILE_SUFFIXES = {".pyc", ".pyo", ".tmp"}
"""Generated temporary or Python bytecode file suffixes excluded from the archive."""


@dataclass(frozen=True)
class ArchiveEntry:
    """A filesystem entry selected for inclusion in the archive."""

    source: Path | None
    arcname: str
    mode: int
    modified_time: float
    is_directory: bool = False
    is_symlink: bool = False
    size: int = 0


@dataclass(frozen=True)
class PackageSummary:
    """Summary information for a completed or dry-run package operation."""

    output: Path
    file_count: int
    directory_count: int
    source_bytes: int
    archive_bytes: int | None
    excluded_files: int
    excluded_directories: int
    duration_s: float
    sha256: str | None


def _is_excluded_directory(name: str) -> bool:
    """Return whether a directory should be excluded."""
    return (
        name in EXCLUDED_DIRECTORY_NAMES
        or name.endswith(".egg-info")
        or name.startswith(".qoder-")
        or name.startswith(".codex-")
    )


def _is_excluded_file(name: str) -> bool:
    """Return whether a file should be excluded."""
    return name in EXCLUDED_FILE_NAMES or Path(name).suffix.lower() in EXCLUDED_FILE_SUFFIXES


def _archive_name(project_root: Path, relative_path: Path, include_root: bool) -> str:
    """Build a POSIX archive member name for a project-relative path."""
    relative_name = "" if relative_path == Path(".") else relative_path.as_posix()
    if not include_root:
        return relative_name
    return project_root.name if not relative_name else f"{project_root.name}/{relative_name}"


def _collect_entries(project_root: Path, output_path: Path, include_root: bool) -> tuple[list[ArchiveEntry], int, int]:
    """Collect files and directories while applying package exclusions."""
    resolved_output = output_path.resolve()
    entries: list[ArchiveEntry] = []
    excluded_files = 0
    excluded_directories = 0
    preserved_directory_found = False

    for current_dir, directory_names, file_names in os.walk(project_root, topdown=True, followlinks=False):
        current_path = Path(current_dir)
        relative_dir = current_path.relative_to(project_root)
        relative_dir_posix = Path(relative_dir.as_posix())

        if relative_dir_posix == PRESERVED_EMPTY_DIRECTORY:
            preserved_directory_found = True
            directory_names[:] = []
            file_names = []
        else:
            retained_directories = []
            for directory_name in directory_names:
                if (relative_dir == Path(".") and directory_name in EXCLUDED_ROOT_ENTRIES) or _is_excluded_directory(
                    directory_name
                ):
                    excluded_directories += 1
                else:
                    retained_directories.append(directory_name)
            directory_names[:] = sorted(retained_directories)

        directory_stat = current_path.lstat()
        entries.append(
            ArchiveEntry(
                source=current_path,
                arcname=_archive_name(project_root, relative_dir, include_root),
                mode=stat.S_IMODE(directory_stat.st_mode),
                modified_time=directory_stat.st_mtime,
                is_directory=True,
            )
        )

        for file_name in sorted(file_names):
            source_path = current_path / file_name
            if (
                (relative_dir == Path(".") and file_name in EXCLUDED_ROOT_ENTRIES)
                or source_path.resolve() == resolved_output
                or _is_excluded_file(file_name)
            ):
                excluded_files += 1
                continue

            file_stat = source_path.lstat()
            entries.append(
                ArchiveEntry(
                    source=source_path,
                    arcname=_archive_name(project_root, source_path.relative_to(project_root), include_root),
                    mode=stat.S_IMODE(file_stat.st_mode),
                    modified_time=file_stat.st_mtime,
                    is_symlink=source_path.is_symlink(),
                    size=file_stat.st_size,
                )
            )

    if not preserved_directory_found:
        now = time.time()
        entries.append(
            ArchiveEntry(
                source=None,
                arcname=_archive_name(project_root, PRESERVED_EMPTY_DIRECTORY, include_root),
                mode=0o755,
                modified_time=now,
                is_directory=True,
            )
        )

    return entries, excluded_files, excluded_directories


def _zip_date_time(timestamp: float) -> tuple[int, int, int, int, int, int]:
    """Convert a filesystem timestamp into a ZIP-compatible timestamp."""
    local_time = time.localtime(timestamp)
    if local_time.tm_year < 1980:
        return (1980, 1, 1, 0, 0, 0)
    return (
        local_time.tm_year,
        local_time.tm_mon,
        local_time.tm_mday,
        local_time.tm_hour,
        local_time.tm_min,
        local_time.tm_sec,
    )


def _write_directory(archive: zipfile.ZipFile, entry: ArchiveEntry) -> None:
    """Write a directory entry to the archive."""
    arcname = entry.arcname.rstrip("/") + "/"
    info = zipfile.ZipInfo(arcname, date_time=_zip_date_time(entry.modified_time))
    info.create_system = 3
    info.external_attr = ((stat.S_IFDIR | entry.mode) << 16) | 0x10
    info.compress_type = zipfile.ZIP_STORED
    archive.writestr(info, b"")


def _write_symlink(archive: zipfile.ZipFile, entry: ArchiveEntry) -> None:
    """Write a symbolic link without dereferencing its target."""
    if entry.source is None:
        raise ValueError("Symlink entry must have a source path.")
    info = zipfile.ZipInfo(entry.arcname, date_time=_zip_date_time(entry.modified_time))
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | entry.mode) << 16
    info.compress_type = zipfile.ZIP_STORED
    archive.writestr(info, os.readlink(entry.source).encode())


def _write_entries(archive: zipfile.ZipFile, entries: list[ArchiveEntry], compression_level: int) -> None:
    """Write collected entries to a ZIP archive."""
    written_names: set[str] = set()
    for entry in entries:
        normalized_name = entry.arcname.rstrip("/")
        if normalized_name in written_names:
            continue
        written_names.add(normalized_name)

        if entry.is_directory:
            _write_directory(archive, entry)
        elif entry.is_symlink:
            _write_symlink(archive, entry)
        else:
            if entry.source is None:
                raise ValueError("File entry must have a source path.")
            archive.write(
                entry.source,
                entry.arcname,
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=compression_level,
            )


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_archive(
    project_root: Path,
    output_path: Path,
    *,
    include_root: bool = True,
    compression_level: int = 6,
    force: bool = False,
    dry_run: bool = False,
) -> PackageSummary:
    """Create a portable ZIP archive of a project working tree.

    Args:
        project_root: Directory to package.
        output_path: Destination ZIP path.
        include_root: Whether to place all entries below the project directory name.
        compression_level: ZIP deflate compression level from 0 to 9.
        force: Replace an existing destination archive.
        dry_run: Scan and summarize the archive without writing it.

    Returns:
        Summary of the package operation.

    Raises:
        FileExistsError: If the output exists and ``force`` is false.
        FileNotFoundError: If the project root does not exist.
        ValueError: If the arguments are inconsistent.
    """
    project_root = project_root.resolve()
    output_path = output_path.resolve()
    if not project_root.is_dir():
        raise FileNotFoundError(f"Project root does not exist: {project_root}")
    if not 0 <= compression_level <= 9:
        raise ValueError("Compression level must be between 0 and 9.")
    if output_path.exists() and not force:
        raise FileExistsError(f"Archive already exists: {output_path}. Use --force to replace it.")
    if output_path.is_dir():
        raise ValueError(f"Output path is a directory: {output_path}")

    start_time = time.monotonic()
    entries, excluded_files, excluded_directories = _collect_entries(project_root, output_path, include_root)
    file_count = sum(not entry.is_directory for entry in entries)
    directory_count = sum(entry.is_directory for entry in entries)
    source_bytes = sum(entry.size for entry in entries if not entry.is_directory and not entry.is_symlink)

    if dry_run:
        return PackageSummary(
            output=output_path,
            file_count=file_count,
            directory_count=directory_count,
            source_bytes=source_bytes,
            archive_bytes=None,
            excluded_files=excluded_files,
            excluded_directories=excluded_directories,
            duration_s=time.monotonic() - start_time,
            sha256=None,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)

        with zipfile.ZipFile(
            temp_path,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            allowZip64=True,
            compresslevel=compression_level,
        ) as archive:
            archive.comment = f"Isaac Lab package created from {project_root.name}".encode()
            _write_entries(archive, entries, compression_level)

        with zipfile.ZipFile(temp_path, mode="r") as archive:
            corrupt_member = archive.testzip()
            if corrupt_member is not None:
                raise RuntimeError(f"ZIP verification failed for archive member: {corrupt_member}")

        os.replace(temp_path, output_path)
        output_path.chmod(0o644)
        temp_path = None
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()

    return PackageSummary(
        output=output_path,
        file_count=file_count,
        directory_count=directory_count,
        source_bytes=source_bytes,
        archive_bytes=output_path.stat().st_size,
        excluded_files=excluded_files,
        excluded_directories=excluded_directories,
        duration_s=time.monotonic() - start_time,
        sha256=_sha256(output_path),
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Package the Isaac Lab working tree into a ZIP archive.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination ZIP path. Defaults to the project parent directory with a timestamped name.",
    )
    parser.add_argument(
        "--no-root-folder",
        action="store_true",
        help="Put project contents at the ZIP root instead of below the project directory name.",
    )
    parser.add_argument(
        "--compression-level",
        type=int,
        default=6,
        choices=range(10),
        metavar="0-9",
        help="ZIP deflate compression level. Defaults to 6.",
    )
    parser.add_argument("--force", action="store_true", help="Replace an existing output archive.")
    parser.add_argument("--dry-run", action="store_true", help="Scan and summarize without writing an archive.")
    return parser.parse_args()


def _default_output_path() -> Path:
    """Return a timestamped archive path next to the project directory."""
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return PROJECT_ROOT.parent / f"{PROJECT_ROOT.name}-{timestamp}.zip"


def _format_size(size: int) -> str:
    """Format a byte count using binary units."""
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    raise AssertionError("Unreachable size formatting branch.")


def main() -> int:
    """Run the project packaging CLI."""
    args = parse_args()
    output_path = args.output.resolve() if args.output is not None else _default_output_path()

    try:
        summary = create_archive(
            PROJECT_ROOT,
            output_path,
            include_root=not args.no_root_folder,
            compression_level=args.compression_level,
            force=args.force,
            dry_run=args.dry_run,
        )
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    print(f"Project root : {PROJECT_ROOT}")
    print(f"Archive      : {summary.output}")
    print(f"Files        : {summary.file_count}")
    print(f"Directories  : {summary.directory_count}")
    print(f"Source size  : {_format_size(summary.source_bytes)}")
    print(f"Skipped files: {summary.excluded_files}")
    print(f"Skipped dirs : {summary.excluded_directories}")
    if summary.archive_bytes is not None:
        print(f"Archive size : {_format_size(summary.archive_bytes)}")
    if summary.sha256 is not None:
        print(f"SHA-256      : {summary.sha256}")
    print(f"Duration     : {summary.duration_s:.2f} s")
    if args.dry_run:
        print("Dry run      : no archive was written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
