#!/usr/bin/env bash
# =============================================================================
# Go2 Attention-Mid360Depth-10Hz 阶段1：高程网络预热
#   冻结 Go2-Mid360Depth-10Hz-GRU 的 stage3 学生策略，监督训练
#   PoseEstimator / DisplacementEstimator / NeuralElevationPredictor。
#
# 用法（在任意目录）：
#   bash scripts/reinforcement_learning/rsl_rl/run_stage1_warmup.sh
#
# 可选环境变量覆盖：
#   NUM_ENVS=2048 MAX_STEPS=20000 LR=1e-3 LR_MIN=1e-5 DEVICE=cuda:0 \
#   SEED=42 TB_PORT=6006 USE_TMUX=1 bash run_stage1_warmup.sh
#   GRU_CKPT_OVERRIDE=/path/to/model_8000.pt bash run_stage1_warmup.sh
# =============================================================================
set -uo pipefail

# 复用外部 ISAACSIM_PATH / ISAACLAB_PATH（若已设置则透传给 isaaclab.sh 子进程）
[ -n "${ISAACSIM_PATH:-}" ] && export ISAACSIM_PATH
[ -n "${ISAACLAB_PATH:-}" ] && export ISAACLAB_PATH

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 健壮定位项目根：优先 $PROJECT_ROOT，其次从脚本目录向上找 isaaclab.sh，
# 再其次用当前目录（须含 isaaclab.sh）。避免脚本放在项目根/子目录时按固定
# 层数推断出错（例如脚本放项目根时 ../../.. 会算到 /）。
_resolve_project_root() {
  if [ -n "${ISAACLAB_PATH:-}" ] && [ -f "$ISAACLAB_PATH/isaaclab.sh" ]; then
    echo "$ISAACLAB_PATH"; return 0
  fi
  if [ -n "${PROJECT_ROOT:-}" ] && [ -f "$PROJECT_ROOT/isaaclab.sh" ]; then
    echo "$PROJECT_ROOT"; return 0
  fi
  local d
  d="$SCRIPT_DIR"
  while [ "$d" != "/" ] && [ ! -f "$d/isaaclab.sh" ]; do
    d="$(dirname "$d")"
  done
  if [ -f "$d/isaaclab.sh" ]; then echo "$d"; return 0; fi
  if [ -f "$PWD/isaaclab.sh" ]; then echo "$PWD"; return 0; fi
  return 1
}

PROJECT_ROOT="$(_resolve_project_root)"
if [ -z "$PROJECT_ROOT" ]; then
  echo "[ERROR] 无法定位 IsaacLab 项目根（未找到 isaaclab.sh）。请设置 PROJECT_ROOT 或 cd 到项目根后运行。" >&2
  exit 1
fi
cd "$PROJECT_ROOT"

NUM_ENVS="${NUM_ENVS:-2048}"
MAX_STEPS="${MAX_STEPS:-20000}"
LR="${LR:-1e-3}"
LR_MIN="${LR_MIN:-1e-5}"
DEVICE="${DEVICE:-cuda:0}"
SEED="${SEED:-42}"
TB_PORT="${TB_PORT:-6006}"
USE_TMUX="${USE_TMUX:-0}"
GRU_CKPT_OVERRIDE="${GRU_CKPT_OVERRIDE:-}"

GRU_LOG_ROOT="$PROJECT_ROOT/logs/rsl_rl/Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU"
WARMUP_LOG_ROOT="$PROJECT_ROOT/logs/rsl_rl/Go2-ElevationWarmup"
SESSION="go2_elev_warmup_4090_${NUM_ENVS}_$(date +%m%d_%H%M%S)"
CONSOLE_LOG="$PROJECT_ROOT/logs/go2_elev_warmup_4090_novideo_${NUM_ENVS}.log"
mkdir -p "$PROJECT_ROOT/logs"

# 冻结策略：Go2-Mid360Depth-10Hz-GRU 下最新含 model_*.pt 的 run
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

run_train() {
  if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "[DRY_RUN] freeze=$GRU_CKPT envs=$NUM_ENVS steps=$MAX_STEPS lr=$LR->$LR_MIN device=$DEVICE"
    return 0
  fi
  ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train_elevation_warmup.py \
    --task Go2-Loco-Elevation-Warmup \
    --agent rsl_rl_distillation_cfg_entry_point \
    --freeze_checkpoint "$GRU_CKPT" \
    --num_envs "$NUM_ENVS" \
    --max_steps "$MAX_STEPS" \
    --lr "$LR" \
    --lr_min "$LR_MIN" \
    --device "$DEVICE" \
    --seed "$SEED" \
    --logger tensorboard \
    --headless \
    --run_name "4090_24g_novideo_${NUM_ENVS}_warmup" \
    2>&1 | tee -a "$CONSOLE_LOG"
}

if [ "$USE_TMUX" = "1" ] && [ -z "${TMUX:-}" ]; then
  tmux new-session -d -s "$SESSION" -n train -c "$PROJECT_ROOT"
  tmux set-option -t "$SESSION" remain-on-exit on
  tmux send-keys -t "$SESSION:train" "NUM_ENVS=$NUM_ENVS MAX_STEPS=$MAX_STEPS LR=$LR LR_MIN=$LR_MIN DEVICE=$DEVICE SEED=$SEED USE_TMUX=0 bash '$SCRIPT_DIR/run_stage1_warmup.sh'" C-m
  tmux new-window -d -t "$SESSION" -n tensorboard -c "$PROJECT_ROOT"
  tmux send-keys -t "$SESSION:tensorboard" "tensorboard --logdir '$WARMUP_LOG_ROOT' --port '$TB_PORT' --bind_all --reload_interval 5" C-m
  tmux select-window -t "$SESSION:train"
  echo "tmux session: $SESSION"
  if [ -t 1 ]; then tmux attach -t "$SESSION"; else echo "已后台启动会话 $SESSION"; fi
else
  run_train
fi
