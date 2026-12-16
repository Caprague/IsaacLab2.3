# train-cmd — 训练启动脚本

各训练管线的启动脚本集中在此，**按管线同名子目录组织**，后续可陆续加入更多管线与不同服务器的指令。

## 目录约定

```
scripts/train-cmd/
└── <Pipeline-Name>/            # 与训练管线/实验名同名
    ├── run_stage1_*.sh
    └── run_stage4_*.sh
```

示例：

```
scripts/train-cmd/Go2-Attention-Mid360Depth-10Hz/
├── run_stage1_warmup.sh        # 阶段1：高程网络预热
└── run_stage4_student.sh       # 阶段2：Stage4 学生蒸馏联合训练
```

## 服务器差异

**同一管线的不同服务器不复制脚本**，改用环境变量覆盖（脚本内均有默认值）：

| 变量 | 含义 | 默认 |
|------|------|------|
| `TAG` | 服务器/机型标签（进 run_name、日志名、session 名） | `4090_24g` |
| `NUM_ENVS` | 并行环境数 | stage1: 2048 / stage4: 2048 |
| `DEVICE` | 训练设备 | `cuda:0` |
| `SEED` | 随机种子 | `42` |
| `TB_PORT` | TensorBoard 端口 | `6006` |
| `MAX_STEPS` / `MAX_ITERS` | 训练步数/迭代数 | 20000 / 8001 |
| `LR` / `LR_MIN` | 预热学习率（余弦） | 1e-3 / 1e-5 |
| `<...>_CKPT_OVERRIDE` | 指定 checkpoint | 自动取最新 |

例：A100 上跑阶段2、16384 环境、端口 6007：

```bash
TAG=a100_80g NUM_ENVS=16384 TB_PORT=6007 \
  bash scripts/train-cmd/Go2-Attention-Mid360Depth-10Hz/run_stage4_student.sh
```

## 公共行为

- 项目根：优先 `$ISAACLAB_PATH`，否则自脚本目录向上查找 `isaaclab.sh`，再否则 `$PWD`。
- `ISAACSIM_PATH` / `ISAACLAB_PATH` 会透传给 `isaaclab.sh`。
- 训练终端固定 **tmux 单 window 三 pane**：左（训练）/ 右上（`watch -n 1 nvidia-smi`）/ 右下（`tensorboard --logdir <root>/logs/rsl_rl`）。
- pane 命令分发用 `pane_id`（`%N`），兼容 tmux 的 pane/window base-index 差异（云 0 基 / 本机 1 基）。
- `DRY_RUN=1` 只打印识别到的路径，不启动训练、不开 tmux。
