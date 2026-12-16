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

## 启动脚本规范（所有管线脚本必须遵守）

**1) 仅 tmux 支持**
- 训练终端固定为 tmux，**不提供**前台直跑 / `nohup` / `&` 后台等其它运行模式。
- 所有脚本统一在 tmux 会话中启动训练；会话名带 `<管线>_<服务器TAG>_<环境数>_<时间戳>` 便于区分。

**2) 分屏规则（默认布局）**
- 单 window、三 pane：
  - **左半 pane**：训练启动命令；
  - **右上 pane**：`watch -n 1 nvidia-smi`；
  - **右下 pane**：`tensorboard --logdir <root>/logs/rsl_rl --bind_all --reload_interval 5`。
- 分割顺序固定：先 `split-window -h`（左右），再对右侧 pane 做 `split-window -v`（右下）。
- 命令分发**必须用 `pane_id`（`%N`），禁止使用 pane/window 编号**——以兼容云服务器(0 基)与本机(1 基)的 `base-index` 差异。

**3) 支持 dry run 测试**
- `DRY_RUN=1` 只打印识别到的项目根 / checkpoint / 环境数 / 设备等关键信息，**不启动训练、不创建 tmux、不占 GPU**。
- 新脚本接入、路径或服务器变更后，必须先 `DRY_RUN=1` 校验通过，再正式启动。

> 补充公共约定：项目根优先 `$ISAACLAB_PATH`，否则自脚本目录向上查找 `isaaclab.sh`，再否则 `$PWD`；`ISAACSIM_PATH` / `ISAACLAB_PATH` 必须导出。
