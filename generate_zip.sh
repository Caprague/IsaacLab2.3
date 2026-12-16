#!/usr/bin/env bash

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# =============================================================================
# generate_zip.sh — 创建便于迁移的 Isaac Lab 项目 ZIP
#
# 默认输出到项目父目录，并排除 Git 元数据、外部 Isaac Sim 软链接、
# 可再生成缓存和 logs/rsl_rl 下的训练内容。logs/rsl_rl/ 空目录会保留。
#
# 依赖: rsync + 7-Zip（7z/7zz/7za，或用 SEVENZIP 指定路径）。
#       Windows 侧 generate_zip.bat 使用同款 7-Zip，保证两端打包行为一致。
#
# 用法:
#   ./generate_zip.sh
#   ./generate_zip.sh --output /path/to/project.zip
#   ./generate_zip.sh --dry-run
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR"
PROJECT_NAME="$(basename "$PROJECT_ROOT")"
PROJECT_PARENT="$(cd "$PROJECT_ROOT/.." && pwd)"
TIMESTAMP="$(date '+%Y%m%d-%H%M%S')"

OUTPUT_PATH="$PROJECT_PARENT/$PROJECT_NAME-$TIMESTAMP.zip"
NO_ROOT_FOLDER=false
COMPRESSION_LEVEL=6
FORCE=false
DRY_RUN=false
TEMP_ZIP=""
STAGING_PARENT=""

usage() {
    cat <<EOF
用法: $0 [选项]

选项:
  --output PATH              指定输出 ZIP 路径
  --no-root-folder           不在 ZIP 内保留 $PROJECT_NAME 顶层目录
  --compression-level N      ZIP 压缩级别，范围 0-9，默认 6
  --force                    覆盖已存在的输出文件
  --dry-run                  只构建检查视图并输出统计，不生成 ZIP
  -h, --help                 显示帮助
EOF
}

cleanup() {
    if [[ -n "${TEMP_ZIP:-}" ]]; then
        rm -f -- "$TEMP_ZIP"
    fi
    if [[ -n "${STAGING_PARENT:-}" ]]; then
        rm -rf -- "$STAGING_PARENT"
    fi
}
trap cleanup EXIT

while [[ $# -gt 0 ]]; do
    case "$1" in
        --output)
            [[ $# -ge 2 ]] || { echo "[ERROR] --output 缺少路径参数" >&2; exit 1; }
            OUTPUT_PATH="$2"
            shift 2
            ;;
        --no-root-folder)
            NO_ROOT_FOLDER=true
            shift
            ;;
        --compression-level)
            [[ $# -ge 2 ]] || { echo "[ERROR] --compression-level 缺少参数" >&2; exit 1; }
            COMPRESSION_LEVEL="$2"
            shift 2
            ;;
        --force)
            FORCE=true
            shift
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[ERROR] 未知参数: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

for dependency in rsync sha256sum find du realpath; do
    if ! command -v "$dependency" &>/dev/null; then
        echo "[ERROR] 缺少命令: $dependency" >&2
        exit 1
    fi
done

# 解析 7-Zip（优先 $SEVENZIP，其次 7z/7zz/7za）；两端统一用 7-Zip 以消除 Info-ZIP/bsdtar 行为差异
SEVENZIP_CMD=""
if [[ -n "${SEVENZIP:-}" ]] && { [[ -x "$SEVENZIP" ]] || command -v "$SEVENZIP" &>/dev/null; }; then
    SEVENZIP_CMD="$SEVENZIP"
fi
if [[ -z "$SEVENZIP_CMD" ]]; then
    for _c in 7z 7zz 7za; do
        if command -v "$_c" &>/dev/null; then SEVENZIP_CMD="$(command -v "$_c")"; break; fi
    done
fi
if [[ -z "$SEVENZIP_CMD" ]]; then
    echo "[ERROR] 未找到 7-Zip（7z/7zz/7za）。请安装 p7zip-full 或 7-Zip，或用 SEVENZIP 指定可执行文件路径。" >&2
    exit 1
fi

if [[ ! "$COMPRESSION_LEVEL" =~ ^[0-9]$ ]]; then
    echo "[ERROR] 压缩级别必须是 0-9 的整数: $COMPRESSION_LEVEL" >&2
    exit 1
fi

if [[ "$OUTPUT_PATH" != /* ]]; then
    OUTPUT_PATH="$PWD/$OUTPUT_PATH"
fi
OUTPUT_PATH="$(realpath -m -- "$OUTPUT_PATH")"

case "$OUTPUT_PATH" in
    "$PROJECT_ROOT"/*)
        echo "[ERROR] 输出 ZIP 必须位于项目目录之外，避免把打包结果再次纳入打包。" >&2
        exit 1
        ;;
esac

if [[ -d "$OUTPUT_PATH" ]]; then
    echo "[ERROR] 输出路径是目录: $OUTPUT_PATH" >&2
    exit 1
fi
if [[ -e "$OUTPUT_PATH" && "$FORCE" != true ]]; then
    echo "[ERROR] 输出文件已存在: $OUTPUT_PATH" >&2
    echo "        使用 --force 覆盖，或通过 --output 指定其他路径。" >&2
    exit 1
fi

STAGING_PARENT="$(mktemp -d "${TMPDIR:-/tmp}/isaaclab-zip.XXXXXX")"
STAGED_PROJECT="$STAGING_PARENT/$PROJECT_NAME"
mkdir -p -- "$STAGED_PROJECT/logs/rsl_rl"

echo "============================================================"
echo "  Isaac Lab ZIP Generator"
echo "============================================================"
echo "  Project     : $PROJECT_ROOT"
echo "  Output      : $OUTPUT_PATH"
echo "  Compression : $COMPRESSION_LEVEL"
echo "  Root folder : $([[ "$NO_ROOT_FOLDER" == true ]] && echo no || echo yes)"
echo "============================================================"
echo "[INFO] 正在构建排除缓存和训练日志后的检查视图..."

rsync -a \
    --exclude='/.git/' \
    --exclude='/_isaac_sim' \
    --exclude='.cache/' \
    --exclude='.codex/' \
    --exclude='.idea/' \
    --exclude='.ipynb_checkpoints/' \
    --exclude='.mypy_cache/' \
    --exclude='.nox/' \
    --exclude='.pytest_cache/' \
    --exclude='.qoder/' \
    --exclude='.ruff_cache/' \
    --exclude='.thumbs/' \
    --exclude='.tox/' \
    --exclude='.venv/' \
    --exclude='__pycache__/' \
    --exclude='node_modules/' \
    --exclude='venv/' \
    --exclude='*.egg-info/' \
    --exclude='.qoder-*' \
    --exclude='.codex-*' \
    --exclude='.DS_Store' \
    --exclude='Thumbs.db' \
    --exclude='*.pyc' \
    --exclude='*.pyo' \
    --exclude='*.tmp' \
    --exclude='/logs/rsl_rl/*' \
    "$PROJECT_ROOT/" "$STAGED_PROJECT/"

mkdir -p -- "$STAGED_PROJECT/logs/rsl_rl"

FILE_COUNT="$(find "$STAGED_PROJECT" \( -type f -o -type l \) | wc -l | tr -d ' ')"
DIRECTORY_COUNT="$(find "$STAGED_PROJECT" -type d | wc -l | tr -d ' ')"
SOURCE_SIZE="$(du -sh "$STAGED_PROJECT" | cut -f1)"

echo "  Files       : $FILE_COUNT"
echo "  Directories : $DIRECTORY_COUNT"
echo "  Source size : $SOURCE_SIZE"
echo "  Preserved   : logs/rsl_rl/"

if [[ "$DRY_RUN" == true ]]; then
    echo "[OK] dry-run 完成，未生成 ZIP。"
    exit 0
fi

mkdir -p -- "$(dirname "$OUTPUT_PATH")"
TEMP_ZIP="${OUTPUT_PATH}.tmp.$$"
START_SECONDS="$SECONDS"

if [[ "$NO_ROOT_FOLDER" == true ]]; then
    (
        cd "$STAGED_PROJECT"
        "$SEVENZIP_CMD" a -tzip -mx="$COMPRESSION_LEVEL" -y "$TEMP_ZIP" . >/dev/null
    )
else
    (
        cd "$STAGING_PARENT"
        "$SEVENZIP_CMD" a -tzip -mx="$COMPRESSION_LEVEL" -y "$TEMP_ZIP" "$PROJECT_NAME" >/dev/null
    )
fi

if ! "$SEVENZIP_CMD" t -tzip "$TEMP_ZIP" >/dev/null 2>&1; then
    echo "[ERROR] ZIP 完整性检查失败。" >&2
    exit 1
fi

mv -f -- "$TEMP_ZIP" "$OUTPUT_PATH"
TEMP_ZIP=""
chmod 644 -- "$OUTPUT_PATH"

ARCHIVE_SIZE="$(du -h "$OUTPUT_PATH" | cut -f1)"
SHA256="$(sha256sum "$OUTPUT_PATH" | awk '{print $1}')"
DURATION="$((SECONDS - START_SECONDS))"

echo "============================================================"
echo "[OK] ZIP 创建完成"
echo "  Archive     : $OUTPUT_PATH"
echo "  Archive size: $ARCHIVE_SIZE"
echo "  SHA-256     : $SHA256"
echo "  Duration    : ${DURATION}s"
echo "============================================================"
