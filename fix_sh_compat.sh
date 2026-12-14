#!/usr/bin/env bash

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# =============================================================================
# fix_sh_compat.sh — 修复从 Windows 打包/解压后 .sh 脚本的两个问题
#
# 1) 换行符：Windows 工作区的 .sh 可能是 CRLF 换行，Linux 上会报
#    "/bin/bash^M: bad interpreter" 或满屏 "$'\r': command not found"。
# 2) 执行位：ZIP 不保存 Unix 权限，解压后 .sh 通常没有 x 位，直接
#    ./xxx.sh 会报 "权限不够"。
#
# 脚本递归处理项目内所有 *.sh（跳过 .git、_isaac_sim、虚拟环境等目录），
# 可重复执行，已修复的文件不会被重复修改。
#
# 用法:
#   bash fix_sh_compat.sh            # 修复
#   bash fix_sh_compat.sh --check    # 只检查，需要修复时退出码为 1
#   bash fix_sh_compat.sh --dry-run  # 只列出将要修改的文件
# =============================================================================

set -euo pipefail

usage() {
    cat <<'EOF'
用法: bash fix_sh_compat.sh [选项]

选项:
  --fix        修复 CRLF 换行并补齐执行位（默认行为）
  --check      只检查，不修改；存在需要修复的文件时退出码为 1
  --dry-run    只打印将要修改的文件，不做修改
  -h, --help   显示帮助
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR"

MODE="fix"
case "${1:-}" in
    ""|--fix)
        MODE="fix"
        ;;
    --check)
        MODE="check"
        ;;
    --dry-run|-n)
        MODE="dry"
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

if [[ ! -d "$PROJECT_ROOT" ]]; then
    echo "[ERROR] 目录不存在: $PROJECT_ROOT" >&2
    exit 1
fi

CR="$(printf '\r')"

# 列出项目内的 .sh 文件，跳过缓存、外部 Isaac Sim 链接和虚拟环境。
list_sh_files() {
    find "$PROJECT_ROOT" \
        \( -name .git -o -name _isaac_sim -o -name .venv -o -name venv \
        -o -name node_modules -o -name .cache -o -name .codex -o -name .qoder \
        -o -name .tox -o -name .nox -o -name .mypy_cache -o -name .pytest_cache \
        -o -name .ruff_cache -o -name .ipynb_checkpoints -o -name .idea \
        -o -name .thumbs -o -name __pycache__ \) -prune \
        -o -type f -name '*.sh' -print0
}

# 文件中是否含有 CR（即 CRLF 换行）。
# 这里不用 grep：Git for Windows 的 grep 会把 CR 视作行结束符的一部分，
# 导致匹配 '\r' 永远失败；tr 按字节处理，Linux 与 Git Bash 行为一致。
has_crlf() {
    local cr_count
    cr_count="$(tr -cd '\r' < "$1" | wc -c)"
    (( cr_count > 0 ))
}

# 将 CRLF 转换为 LF；兼容 GNU sed 与 BSD/macOS sed 的 -i 语法差异。
convert_crlf() {
    local file="$1"
    if sed -i "s/${CR}\$//" "$file" 2>/dev/null; then
        return 0
    fi
    sed -i '' "s/${CR}\$//" "$file"
}

echo "============================================================"
echo "  .sh 兼容性修复 (CRLF -> LF, 补齐执行位)"
echo "============================================================"
echo "  Project : $PROJECT_ROOT"
echo "  Mode    : $MODE"
echo "============================================================"

scanned=0
crlf_found=0
exec_found=0
changed=0

while IFS= read -r -d '' file; do
    scanned=$((scanned + 1))

    needs_lf=0
    needs_x=0
    if has_crlf "$file"; then
        needs_lf=1
    fi
    if [[ ! -x "$file" ]]; then
        needs_x=1
    fi
    if [[ $needs_lf -eq 0 && $needs_x -eq 0 ]]; then
        continue
    fi

    rel="${file#"$PROJECT_ROOT"/}"
    changed=$((changed + 1))

    desc=""
    if [[ $needs_lf -eq 1 ]]; then
        crlf_found=$((crlf_found + 1))
        desc="CRLF"
    fi
    if [[ $needs_x -eq 1 ]]; then
        exec_found=$((exec_found + 1))
        if [[ -n "$desc" ]]; then
            desc="$desc + 缺少执行位"
        else
            desc="缺少执行位"
        fi
    fi

    case "$MODE" in
        dry)
            echo "[DRY] $rel ($desc)"
            ;;
        check)
            echo "[FAIL] $rel ($desc)"
            ;;
        fix)
            if [[ $needs_lf -eq 1 ]]; then
                convert_crlf "$file"
            fi
            if [[ $needs_x -eq 1 ]]; then
                chmod +x "$file"
            fi
            echo "[FIX] $rel ($desc)"
            ;;
    esac
done < <(list_sh_files)

echo "------------------------------------------------------------"
echo "扫描 .sh 文件 : $scanned"
echo "CRLF 需要转换 : $crlf_found"
echo "缺少执行位   : $exec_found"

case "$MODE" in
    check)
        if [[ $changed -gt 0 ]]; then
            echo "[FAIL] 共 $changed 个文件需要修复，运行 bash fix_sh_compat.sh 即可。"
            exit 1
        fi
        echo "[OK] 所有 .sh 文件都是 LF 换行且带有执行位。"
        ;;
    dry)
        if [[ $changed -gt 0 ]]; then
            echo "[DRY] 共 $changed 个文件需要修改，未做任何改动。"
        else
            echo "[OK] 无需修改。"
        fi
        ;;
    fix)
        if [[ $changed -gt 0 ]]; then
            echo "[OK] 已修复 $changed 个文件。"
            echo "     现在可以运行: ./isaaclab.sh --install rsl_rl"
        else
            echo "[OK] 无需修复。"
        fi
        ;;
esac