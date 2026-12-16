#!/usr/bin/env bash
# =============================================================================
# Go2 Attention-Mid360Depth-10Hz 阶段2：Stage4 学生蒸馏联合训练
#
# 用法（在任意目录）：
#   bash scripts/reinforcement_learning/rsl_rl/run_stage4_student.sh
#
# 可选环境变量覆盖：
#   NUM_ENVS=1024 MAX_ITERS=8001 DEVICE=cuda:0 SEED=42 TB_PORT=6006 \
#   USE_TMUX=1 bash run_stage4_student.sh
#   WARMUP_CKPT_OVERRIDE=/path/to/warmup_20000.pt bash run_stage4_student.sh
# =============================================================================
set -uo pipefail

# 自适应定位项目根（本脚本位于 <root>/scripts/reinforcement_learning/rsl_rl/）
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

# ---- 可覆盖参数 ----
NUM_ENVS="${NUM_ENVS:-1024}"
MAX_ITERS="${MAX_ITERS:-8001}"
DEVICE="${DEVICE:-cuda:0}"
SEED="${SEED:-42}"
TB_PORT="${TB_PORT:-6006}"
USE_TMUX="${USE_TMUX:-0}"
WARMUP_CKPT_OVERRIDE="${WARMUP_CKPT_OVERRIDE:-}"

TEACHER_LOG_ROOT="$PROJECT_ROOT/logs/rsl_rl/Go2-Loco-Attention-Walk"
STAGE4_LOG_ROOT="$PROJECT_ROOT/logs/rsl_rl/Go2-Loco-Attention-Walk-Mid360Depth-10Hz"
WARMUP_LOG_ROOT="$PROJECT_ROOT/logs/rsl_rl/Go2-ElevationWarmup"
SESSION="go2_attn_mid360_stage4_4090_${NUM_ENVS}_$(date +%m%d_%H%M%S)"
CONSOLE_LOG="$PROJECT_ROOT/logs/go2_attn_mid360_stage4_4090_novideo_${NUM_ENVS}.log"
mkdir -p "$PROJECT_ROOT/logs"

# ---- 1) stage3 特权教师（注意 -mindepth 1：排除日志根目录自身）----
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
  WARMUP_CKPT=$(find "$WARMUP_LOG_ROOT/${WARMUP_RUN:-__none__}" -maxdepth 1 -type f -name "warmup_*.pt" -printf "%f\n" 2>/dev/null | sort -V | tail -n 1)
  if [ -z "${WARMUP_CKPT:-}" ]; then
    echo "[ERROR] 未找到阶段1 预热权重 in: $WARMUP_LOG_ROOT" >&2
    exit 1
  fi
  WARMUP_CKPT="$WARMUP_LOG_ROOT/$WARMUP_RUN/$WARMUP_CKPT"
fi

echo "项目根: $PROJECT_ROOT"
echo "Stage3 教师: $TEACHER_LOG_ROOT/$TEACHER_RUN/$TEACHER_CKPT"
echo "阶段1 预热权重: $WARMUP_CKPT"
echo "环境数: $NUM_ENVS  迭代: $MAX_ITERS  设备: $DEVICE"
echo "训练日志: $CONSOLE_LOG"

# 训练命令（放在函数里，前台/tmux 两种模式复用）
run_train() {
  if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "[DRY_RUN] teacher=$TEACHER_RUN/$TEACHER_CKPT"
    echo "[DRY_RUN] warmup=$WARMUP_CKPT envs=$NUM_ENVS iters=$MAX_ITERS device=$DEVICE"
    return 0
  fi
  ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train_attention_mid360.py \
    --task Go2-Loco-Attention-Walk-Mid360Depth-10Hz-Stage4Student \
    --agent rsl_rl_distillation_cfg_entry_point \
    --load_run "$TEACHER_RUN" \
    --checkpoint "$TEACHER_CKPT" \
    --warmup_checkpoint "$WARMUP_CKPT" \
    --num_envs "$NUM_ENVS" \
    --max_iterations "$MAX_ITERS" \
    --device "$DEVICE" \
    --seed "$SEED" \
    --logger tensorboard \
    --headless \
    --run_name "4090_24g_novideo_${NUM_ENVS}_stage4" \
    2>&1 | tee -a "$CONSOLE_LOG"
}

if [ "$USE_TMUX" = "1" ] && [ -z "${TMUX:-}" ]; then
  tmux new-session -d -s "$SESSION" -n train -c "$PROJECT_ROOT"
  tmux set-option -t "$SESSION" remain-on-exit on
  tmux send-keys -t "$SESSION:train" "NUM_ENVS=$NUM_ENVS MAX_ITERS=$MAX_ITERS DEVICE=$DEVICE SEED=$SEED USE_TMUX=0 bash '$SCRIPT_DIR/run_stage4_student.sh'" C-m
  tmux new-window -d -t "$SESSION" -n tensorboard -c "$PROJECT_ROOT"
  tmux send-keys -t "$SESSION:tensorboard" "tensorboard --logdir '$STAGE4_LOG_ROOT' --port '$TB_PORT' --bind_all --reload_interval 5" C-m
  tmux select-window -t "$SESSION:train"
  echo "tmux session: $SESSION"
  if [ -t 1 ]; then tmux attach -t "$SESSION"; else echo "已后台启动会话 $SESSION"; fi
else
  run_train
fi
