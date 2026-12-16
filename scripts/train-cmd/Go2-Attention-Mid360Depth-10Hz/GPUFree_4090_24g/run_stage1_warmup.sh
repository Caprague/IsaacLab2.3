#!/usr/bin/env bash
# =============================================================================
# Go2 Attention-Mid360Depth-10Hz 阶段1：高程网络预热
#   冻结 Go2-Mid360Depth-10Hz-GRU 的 stage3 学生策略，监督训练
#   PoseEstimator / DisplacementEstimator / NeuralElevationPredictor。
#
# 训练终端固定为 tmux（单 window、三 pane）：
#   左半 pane        : 训练启动命令
#   右上 pane        : watch -n 1 nvidia-smi
#   右下 pane        : tensorboard --logdir <root>/logs/rsl_rl
#
# 用法（任意目录）：
#   bash scripts/train-cmd/run_stage1_warmup.sh
# 可选环境变量覆盖：
#   NUM_ENVS=2048 MAX_STEPS=20000 LR=1e-3 LR_MIN=1e-5 DEVICE=cuda:0 SEED=42 \
#   TB_PORT=6006 GRU_CKPT_OVERRIDE=/path/to/model.pt TAG=4090_24g
#   DRY_RUN=1 只打印识别到的路径，不启动训练
# =============================================================================
set -uo pipefail

# 复用外部 ISAACSIM_PATH / ISAACLAB_PATH（若已设置则透传给 isaaclab.sh 子进程）
[ -n "${ISAACSIM_PATH:-}" ] && export ISAACSIM_PATH
[ -n "${ISAACLAB_PATH:-}" ] && export ISAACLAB_PATH

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 健壮定位项目根：优先 $ISAACLAB_PATH，其次从脚本目录向上找 isaaclab.sh，再次当前目录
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
MAX_STEPS="${MAX_STEPS:-20000}"
LR="${LR:-1e-3}"
LR_MIN="${LR_MIN:-1e-5}"
DEVICE="${DEVICE:-cuda:0}"
SEED="${SEED:-42}"
# 服务器标签缺省取当前服务器子目录名（scripts/train-cmd/<Pipeline>/<Server>/）
_default_tag="$(basename "$SCRIPT_DIR")"
TAG="${TAG:-${_default_tag:-4090_24g}}"
TB_PORT="${TB_PORT:-6006}"
GRU_CKPT_OVERRIDE="${GRU_CKPT_OVERRIDE:-}"

GRU_LOG_ROOT="$PROJECT_ROOT/logs/rsl_rl/Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU"
WARMUP_LOG_ROOT="$PROJECT_ROOT/logs/rsl_rl/Go2-ElevationWarmup"
TB_LOG_ROOT="$PROJECT_ROOT/logs/rsl_rl"
SESSION="go2_elev_warmup_${TAG}_${NUM_ENVS}_$(date +%m%d_%H%M%S)"
CONSOLE_LOG="$PROJECT_ROOT/logs/go2_elev_warmup_${TAG}_novideo_${NUM_ENVS}.log"
mkdir -p "$PROJECT_ROOT/logs"

# 冻结策略：GRU 下最新含 model_*.pt 的 run（-mindepth 1 排除日志根目录自身）
if [ -n "$GRU_CKPT_OVERRIDE" ]; then
  GRU_CKPT="$GRU_CKPT_OVERRIDE"
else
  GRU_RUN=$(find "$GRU_LOG_ROOT" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" 2>/dev/null | sort | tail -n 1)
  GRU_CKPT_FILE=$(find "$GRU_LOG_ROOT/${GRU_RUN:-__none__}" -maxdepth 1 -type f -name "model_*.pt" -printf "%f\n" 2>/dev/null | sort -V | tail -n 1)
  GRU_CKPT="$GRU_LOG_ROOT/$GRU_RUN/${GRU_CKPT_FILE:-}"
fi
if [ ! -f "$GRU_CKPT" ]; then
  echo "[ERROR] 未找到 GRU 冻结策略 checkpoint: $GRU_CKPT" >&2
  exit 1
fi

echo "项目根: $PROJECT_ROOT"
echo "冻结策略: $GRU_CKPT"
echo "环境数: $NUM_ENVS  步数: $MAX_STEPS  lr: $LR->$LR_MIN"
echo "训练日志: $CONSOLE_LOG"

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "[DRY_RUN] freeze=$GRU_CKPT envs=$NUM_ENVS steps=$MAX_STEPS lr=$LR->$LR_MIN device=$DEVICE"
  exit 0
fi

command -v tmux >/dev/null 2>&1 || { echo "[ERROR] tmux 未安装" >&2; exit 1; }

TRAIN_CMD="cd '$PROJECT_ROOT' && ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train_elevation_warmup.py --task Go2-Loco-Elevation-Warmup --agent rsl_rl_distillation_cfg_entry_point --freeze_checkpoint '$GRU_CKPT' --num_envs $NUM_ENVS --max_steps $MAX_STEPS --lr $LR --lr_min $LR_MIN --device $DEVICE --seed $SEED --logger tensorboard --headless --run_name \"${TAG}_novideo_${NUM_ENVS}_warmup\" 2>&1 | tee -a '$CONSOLE_LOG'"
SMI_CMD="watch -n 1 nvidia-smi"
TB_CMD="cd '$PROJECT_ROOT' && tensorboard --logdir '$TB_LOG_ROOT' --port '$TB_PORT' --bind_all --reload_interval 5"

# ---- 建 tmux：单 window 三 pane（用 pane_id 兼容不同 base-index）----
# 若同名会话已存在，先清理
tmux has-session -t "$SESSION" 2>/dev/null && tmux kill-session -t "$SESSION"
tmux new-session -d -s "$SESSION" -n train -c "$PROJECT_ROOT"
tmux set-option -t "$SESSION" remain-on-exit on

# 初始 pane（左半）：训练
PANE_LEFT=$(tmux list-panes -t "$SESSION" -F "#{pane_id}" | head -n 1)
tmux send-keys -t "$PANE_LEFT" -l "$TRAIN_CMD"
tmux send-keys -t "$PANE_LEFT" C-m

# 左右分割（-h）：右侧新 pane -> 右上
PANE_RIGHT=$(tmux split-window -h -t "$PANE_LEFT" -P -F "#{pane_id}" -c "$PROJECT_ROOT")
tmux send-keys -t "$PANE_RIGHT" -l "$SMI_CMD"
tmux send-keys -t "$PANE_RIGHT" C-m

# 右侧上下分割（-v）：下方新 pane -> 右下
PANE_RBOT=$(tmux split-window -v -t "$PANE_RIGHT" -P -F "#{pane_id}" -c "$PROJECT_ROOT")
tmux send-keys -t "$PANE_RBOT" -l "$TB_CMD"
tmux send-keys -t "$PANE_RBOT" C-m

# 回到训练 pane
tmux select-pane -t "$PANE_LEFT"

echo "tmux session: $SESSION （左训练 / 右上 nvidia-smi / 右下 tensorboard）"
echo "阶段1 训练日志: $CONSOLE_LOG"
echo "TensorBoard logdir: $TB_LOG_ROOT  端口: $TB_PORT"

if [ -n "${TMUX:-}" ]; then
  tmux switch-client -t "$SESSION"
else
  tmux attach -t "$SESSION"
fi
