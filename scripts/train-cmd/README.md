# train-cmd — 训练启动脚本

各训练管线的启动脚本集中在此，**按「管线 / 服务器」两级子目录组织**，便于后续陆续加入更多管线与不同服务器的启动指令。

## 目录约定

```
scripts/train-cmd/
└── <Pipeline-Name>/          # 与训练管线/实验名同名
    └── <Server-Tag>/         # 服务器/实例标识（如 GPUFree_4090_24g）
        ├── run_stage1_*.sh
        └── run_stage4_*.sh
```

当前示例：

```
scripts/train-cmd/Go2-Attention-Mid360Depth-10Hz/
└── GPUFree_4090_24g/
    ├── run_stage1_warmup.sh        # 阶段1：高程网络预热
    └── run_stage4_student.sh       # 阶段2：Stage4 学生蒸馏联合训练
```

> 新增管线：建 `scripts/train-cmd/<Pipeline-Name>/`；新增服务器：在其下再建 `<Server-Tag>/` 放脚本即可。

## 依赖的环境变量（必须）

运行脚本前请在环境里导出这两个变量（云端示例值）：

```bash
export ISAACSIM_PATH=/root/isaacsim
export ISAACLAB_PATH=/root/gpufree-data/IsaacLab2.3
```

| 变量 | 含义 |
|------|------|
| `ISAACLAB_PATH` | Isaac Lab 项目根。脚本优先用它定位项目根、checkpoint 与 `logs/`。 |
| `ISAACSIM_PATH` | Isaac Sim 安装根。脚本会透传给 `isaaclab.sh` 子进程（`isaaclab.sh` 自身依赖 `_isaac_sim` 符号链接，此变量供运行环境使用）。 |

> 未导出时脚本会退化为“自脚本目录向上查找 `isaaclab.sh`”，但仍**强烈建议显式导出**，避免路径歧义。

## 服务器差异

服务器用子目录名区分，脚本的 `TAG` **缺省 = 服务器子目录名**（如 `GPUFree_4090_24g`），用于拼 `run_name`、日志名、tmux session 名。也可用环境变量覆盖。

| 变量 | 含义 | 默认 |
|------|------|------|
| `TAG` | 服务器/机型标签 | 当前服务器子目录名 |
| `NUM_ENVS` | 并行环境数 | stage1: 2048 / stage4: 2048 |
| `DEVICE` | 训练设备 | `cuda:0` |
| `SEED` | 随机种子 | `42` |
| `TB_PORT` | TensorBoard 端口 | `6006` |
| `MAX_STEPS` / `MAX_ITERS` | 训练步数/迭代数 | 20000 / 8001 |
| `LR` / `LR_MIN` | 预热学习率（余弦） | 1e-3 / 1e-5 |
| `<...>_CKPT_OVERRIDE` | 指定 checkpoint | 自动取最新 |

例：A100 上跑阶段2、16384 环境、端口 6007：

```bash
export ISAACSIM_PATH=/root/isaacsim
export ISAACLAB_PATH=/root/gpufree-data/IsaacLab2.3
TAG=a100_80g NUM_ENVS=16384 TB_PORT=6007 \
  bash scripts/train-cmd/Go2-Attention-Mid360Depth-10Hz/GPUFree_4090_24g/run_stage4_student.sh
```

## 公共行为

- 项目根：优先 `$ISAACLAB_PATH`，否则自脚本目录向上查找 `isaaclab.sh`，再否则 `$PWD`。
- 训练终端固定 **tmux 单 window 三 pane**：左（训练）/ 右上（`watch -n 1 nvidia-smi`）/ 右下（`tensorboard --logdir <root>/logs/rsl_rl`）。
- pane 命令分发用 `pane_id`（`%N`），兼容 tmux 的 pane/window base-index 差异（云 0 基 / 本机 1 基）。
- `DRY_RUN=1` 只打印识别到的路径，不启动训练、不开 tmux。
