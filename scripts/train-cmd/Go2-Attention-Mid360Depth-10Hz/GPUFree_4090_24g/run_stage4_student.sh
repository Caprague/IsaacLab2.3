#!/usr/bin/env bash
# =============================================================================
# Go2 Attention-Mid360Depth-10Hz 阶段2：Stage4 学生蒸馏联合训练
#   加载 stage3 特权教师 + 阶段1 预热权重，PPO + 蒸馏 + 高程补全联合训练。
#
# 训练终端固定为 tmux（单 window、三 pane）：
#   左半 pane        : 训练启动命令
#   右上 pane        : watch -n 1 nvidia-smi
#   右下 pane        : tensorboard --logdir <root>/logs/rsl_rl
#
# 用法（任意目录）：
#   bash scripts/train-cmd/run_stage4_student.sh
# 可选环境变量覆盖：
#   NUM_ENVS=2048 MAX_ITERS=8001 DEVICE=cuda:0 SEED=42 TB_PORT=6006 \
#   WARMUP_CKPT_OVERRIDE=/path/to/warmup.pt
#   DRY_RUN=1 只打印识别到的路径，不启动训练
# =============================================================================
set -uo pipefail

[ -n "${ISAACSIM_PATH:-}" ] && export ISAACSIM_PATH
[ -n "${ISAACLAB_PATH:-}" ] && export ISAACLAB_PATH

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

_resolve_project_root() {
  if [ -n "${ISAACLAB_PATH:-}" ] && [ -f "$ISAACLAB_PATH/isaaclab.sh" ]; then
    echo "$ISAACLAB_PATH"; return 0
  fi
  if [ -n "${PROJECT_ROOT:-}" ] && [ -f "$PROJECT_ROOT/isaaclab.sh" ]; then
    echo "$PROJECT_ROOT"; return 0
  fi
  local d="$SCRIPT_DIR"
  while [ "$d" != "/" ] && [ ! -f "$d/isaaclab.sh" ]; do d="$(dirname "$d")"; done
  if [ -f "$d/isaaclab.sh" ]; then echo "$d"; return 0; fi
  if [ -f "$PWD/isaaclab.sh" ]; then echo "$PWD"; return 0; fi
  return 1
}
PROJECT_ROOT="$(_resolve_project_root)"
if [ -z "$PROJECT_ROOT" ]; then
  echo "[ERROR] 无法定位 IsaacLab 项目根（未找到 isaaclab.sh）。请设置 ISAACLAB_PATH 或 cd 到项目根。" >&2
  exit 1
fi
cd "$PROJECT_ROOT"

# ---- 可覆盖参数 ----
NUM_ENVS="${NUM_ENVS:-2048}"
MAX_ITERS="${MAX_ITERS:-8001}"
DEVICE="${DEVICE:-cuda:0}"
SEED="${SEED:-42}"
# 服务器标签缺省取当前服务器子目录名（scripts/train-cmd/<Pipeline>/<Server>/）
_default_tag="$(basename "$SCRIPT_DIR")"
TAG="${TAG:-${_default_tag:-4090_24g}}"
TB_PORT="${TB_PORT:-6006}"
WARMUP_CKPT_OVERRIDE="${WARMUP_CKPT_OVERRIDE:-}"

TEACHER_LOG_ROOT="$PROJECT_ROOT/logs/rsl_rl/Go2-Loco-Attention-Walk"
STAGE4_LOG_ROOT="$PROJECT_ROOT/logs/rsl_rl/Go2-Loco-Attention-Walk-Mid360Depth-10Hz"
WARMUP_LOG_ROOT="$PROJECT_ROOT/logs/rsl_rl/Go2-ElevationWarmup"
TB_LOG_ROOT="$PROJECT_ROOT/logs/rsl_rl"
SESSION="go2_attn_mid360_stage4_${TAG}_${NUM_ENVS}_$(date +%m%d_%H%M%S)"
CONSOLE_LOG="$PROJECT_ROOT/logs/go2_attn_mid360_stage4_${TAG}_novideo_${NUM_ENVS}.log"
mkdir -p "$PROJECT_ROOT/logs"

# ---- 1) stage3 特权教师（-mindepth 1 排除日志根目录自身）----
TEACHER_RUN=$(find "$TEACHER_LOG_ROOT" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" 2>/dev/null | sort | tail -n 1)
TEACHER_CKPT=$(find "$TEACHER_LOG_ROOT/${TEACHER_RUN:-__none__}" -maxdepth 1 -type f -name "model_*.pt" -printf "%f\n" 2>/dev/null | sort -V | tail -n 1)
if [ -z "${TEACHER_CKPT:-}" ]; then
  echo "[ERROR] 未找到 stage3 教师 checkpoint in: $TEACHER_LOG_ROOT" >&2
  exit 1
fi

# ---- 2) 阶段1 预热权重 ----
if [ -n "$WARMUP_CKPT_OVERRIDE" ]; then
  WARMUP_CKPT="$WARMUP_CKPT_OVERRIDE"
  if [ ! -f "$WARMUP_CKPT" ]; then
    echo "[ERROR] WARMUP_CKPT_OVERRIDE 不存在: $WARMUP_CKPT" >&2
    exit 1
  fi
else
  WARMUP_RUN=$(find "$WARMUP_LOG_ROOT" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" 2>/dev/null | sort | tail -n 1)
  WARMUP_CKPT_FILE=$(find "$WARMUP_LOG_ROOT/${WARMUP_RUN:-__none__}" -maxdepth 1 -type f -name "warmup_*.pt" -printf "%f\n" 2>/dev/null | sort -V | tail -n 1)
  WARMUP_CKPT="$WARMUP_LOG_ROOT/$WARMUP_RUN/${WARMUP_CKPT_FILE:-}"
  if [ ! -f "$WARMUP_CKPT" ]; then
    echo "[ERROR] 未找到阶段1 预热权重 in: $WARMUP_LOG_ROOT" >&2
    exit 1
  fi
fi

echo "项目根: $PROJECT_ROOT"
echo "Stage3 教师: $TEACHER_LOG_ROOT/$TEACHER_RUN/$TEACHER_CKPT"
echo "阶段1 预热权重: $WARMUP_CKPT"
echo "环境数: $NUM_ENVS  迭代: $MAX_ITERS  设备: $DEVICE"
echo "训练日志: $CONSOLE_LOG"

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "[DRY_RUN] teacher=$TEACHER_RUN/$TEACHER_CKPT"
  echo "[DRY_RUN] warmup=$WARMUP_CKPT envs=$NUM_ENVS iters=$MAX_ITERS device=$DEVICE"
  exit 0
fi

command -v tmux >/dev/null 2>&1 || { echo "[ERROR] tmux 未安装" >&2; exit 1; }

TRAIN_CMD="cd '$PROJECT_ROOT' && ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train_attention_mid360.py --task Go2-Loco-Attention-Walk-Mid360Depth-10Hz-Stage4Student --agent rsl_rl_distillation_cfg_entry_point --load_run '$TEACHER_RUN' --checkpoint '$TEACHER_CKPT' --warmup_checkpoint '$WARMUP_CKPT' --num_envs $NUM_ENVS --max_iterations $MAX_ITERS --device $DEVICE --seed $SEED --logger tensorboard --headless --run_name \"${TAG}_novideo_${NUM_ENVS}_stage4\" 2>&1 | tee -a '$CONSOLE_LOG'"
SMI_CMD="watch -n 1 nvidia-smi"
TB_CMD="cd '$PROJECT_ROOT' && tensorboard --logdir '$TB_LOG_ROOT' --port '$TB_PORT' --bind_all --reload_interval 5"

# ---- 建 tmux：单 window 三 pane（用 pane_id 兼容不同 base-index）----
tmux has-session -t "$SESSION" 2>/dev/null && tmux kill-session -t "$SESSION"
tmux new-session -d -s "$SESSION" -n train -c "$PROJECT_ROOT"
tmux set-option -t "$SESSION" remain-on-exit on

# 左半：训练
PANE_LEFT=$(tmux list-panes -t "$SESSION" -F "#{pane_id}" | head -n 1)
tmux send-keys -t "$PANE_LEFT" -l "$TRAIN_CMD"
tmux send-keys -t "$PANE_LEFT" C-m

# 左右分割（-h）：右上 pane -> nvidia-smi
PANE_RIGHT=$(tmux split-window -h -t "$PANE_LEFT" -P -F "#{pane_id}" -c "$PROJECT_ROOT")
tmux send-keys -t "$PANE_RIGHT" -l "$SMI_CMD"
tmux send-keys -t "$PANE_RIGHT" C-m

# 右侧上下分割（-v）：右下 pane -> tensorboard
PANE_RBOT=$(tmux split-window -v -t "$PANE_RIGHT" -P -F "#{pane_id}" -c "$PROJECT_ROOT")
tmux send-keys -t "$PANE_RBOT" -l "$TB_CMD"
tmux send-keys -t "$PANE_RBOT" C-m

tmux select-pane -t "$PANE_LEFT"

echo "tmux session: $SESSION （左训练 / 右上 nvidia-smi / 右下 tensorboard）"
echo "阶段2 训练日志: $CONSOLE_LOG"
echo "TensorBoard logdir: $TB_LOG_ROOT  端口: $TB_PORT"

if [ -n "${TMUX:-}" ]; then
  tmux switch-client -t "$SESSION"
else
  tmux attach -t "$SESSION"
fi
