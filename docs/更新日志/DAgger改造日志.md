# DAgger 改造日志

> **开始日期**: 2026-12-04
> **工作分支**: `codex/feat-go2-gru-dagger`
> **原始 Git 恢复点**: `98d5b2b7db489340adb15034d8d6598ec337d86b`
> **项目内 RSL-RL 工作库**: `/home/robot/Isaac/IsaacLab2.3/rsl_rl`
> **本机 RSL-RL 实际使用路径**: `/home/robot/Isaac/IsaacSim5.1/kit/python/lib/python3.11/site-packages/rsl_rl`
> **RSL-RL 改造前快照**: `/home/robot/Isaac/rsl_rl_backups/pre_dagger_20261204_98d5b2b7/rsl_rl`
> **同步脚本**: `/home/robot/Isaac/IsaacLab2.3/scripts/tools/setup_env/sync_rsl_rl.py`

---

## 恢复说明

### Git 恢复点

本轮 DAgger 改造开始前，分支和 HEAD 为：

```text
branch: codex/feat-go2-gru-dagger
HEAD:   98d5b2b7db489340adb15034d8d6598ec337d86b
```

原始提交记录：

```text
98d5b2b7 2026-12-04T11:02:47+08:00 update
```

### RSL-RL 文件快照

改造前已将项目内 `rsl_rl/` 的 Python 源码备份到：

```text
/home/robot/Isaac/rsl_rl_backups/pre_dagger_20261204_98d5b2b7/rsl_rl
```

快照未包含 `__pycache__`、`.pyc` 和 `.pyo`。快照文件数：

```text
40 个源码文件
```

### 工作方式

1. 项目内 `/home/robot/Isaac/IsaacLab2.3/rsl_rl` 是本项目维护的 RSL-RL 工作库；
2. 所有 RSL-RL 底层改造先在此工作库完成；
3. 改造和静态检查完成后，通过 `scripts/tools/setup_env/sync_rsl_rl.py` 同步；
4. 同步目标优先使用 `--target`，其次使用 `RSL_RL_PATH`，否则从 `ISAACSIM_PATH` 自动发现唯一的 `rsl_rl` 包；
5. 同步脚本会清空目标目录内容后重新复制，因此每次同步前必须确认目标路径以 `rsl_rl` 结尾；
6. 不在 Isaac Sim `site-packages` 中原位手工修改。

同步命令：

```bash
export RSL_RL_PATH=/home/robot/Isaac/IsaacSim5.1/kit/python/lib/python3.11/site-packages/rsl_rl
python scripts/tools/setup_env/sync_rsl_rl.py --dry-run
python scripts/tools/setup_env/sync_rsl_rl.py
```

---

## 改造步骤

| 日期/时间 | 步骤 | 状态 | 内容 |
|-----------|------|:----:|------|
| 2026-12-04 | 创建 DAgger 分支 | 已完成 | 从 `v0.1.8` 创建并切换到 `codex/feat-go2-gru-dagger` |
| 2026-12-04 | 确认 RSL-RL 来源与目标 | 已完成 | `RSL_RL_PATH` 指向 Isaac Sim 5.1 Python 环境中的 `site-packages/rsl_rl` |
| 2026-12-04 | 核验项目库与安装库 | 已完成 | 排除 `__pycache__` 后，Python 源码无差异 |
| 2026-12-04 | 备份改造前 RSL-RL | 已完成 | 创建项目外源码快照，记录原始 Git HEAD |
| 2026-12-04 | 建立 DAgger 改造日志 | 已完成 | 新增本文件，后续每一步在此追加 |
| 2026-12-04 | P0: `RolloutStorage` DAgger 字段 | 已完成 | 增加学生动作、教师接管 mask、动作误差、地形等级 |
| 2026-12-04 | P0: 新增 `DaggerReplayBuffer` | 已完成 | 序列级 replay、容量限制、优先级、CPU/FP16 存储 |
| 2026-12-04 | P0: 新增 `DistillationDaggerAlign` | 已完成 | live/replay 混合更新、hidden state 隔离 |
| 2026-12-04 | P0: 改造 `DistillationRunner` | 已完成 | rollout hidden state、轨迹选择、replay 写入、指标 |
| 2026-12-04 | P0: 更新注册与配置 | 已完成 | algorithms/storage 导出、蒸馏配置、GRU 任务配置 |
| 2026-12-04 | P0: 更新训练入口门控 | 已完成 | `train.py` 识别 `DistillationDaggerAlign` 并加载教师 checkpoint |
| 2026-12-04 | P0: 单元测试与 smoke test | 已完成 | replay、hidden state、checkpoint 门控、小规模训练均通过 |
| 2026-12-04 | P0: 同步到实际使用路径 | 已完成 | `sync_rsl_rl.py` 已同步，实际安装库可导入新算法 |
| 2026-12-04 | 原 GRU 蒸馏管线恢复 | 已完成 | 恢复 `DistillationAlign + mixed teacher driving 0.15` |
| 2026-12-04 | 新建独立 DAgger 任务 | 已完成 | 新增独立 task、Stage4 环境入口和 DAgger agent 配置 |
| 2026-12-04 | 修复 Stage4 边界问题 | 已完成 | DAgger task 默认 `stage4`，无需 Hydra 延迟覆盖 |
| 2026-12-04 | 新增 DAgger 训练管线总结 | 已完成 | 在 `记录文档/训练管线` 下补充配置、网络、replay、loss 与命令说明 |
| 待开始 | P1: 纯学生评估 | 待办 | eval env mask、无教师接管、纯学生指标 |
| 待开始 | P2: 困难轨迹优先采样 | 待办 | action discrepancy、terrain level、priority 采样 |
| 待开始 | P3: 安全 DAgger | 待办 | 按步教师接管、滞回状态机、恢复轨迹 |

---

## 每次改造追加格式

后续每完成一个可验证步骤，新增一条记录：

```text
### YYYY-MM-DD HH:MM - 步骤名称

- 状态：完成 / 部分完成 / 阻塞
- 修改文件：
  - path
- 核心改动：
  - ...
- 验证：
  - 命令：
  - 结果：
- 恢复点：
  - ...
```

---

## 当前工作区注意事项

- `source/isaaclab_tasks/.../go2_loco_skill_walk_mid360_depth_10hz_gru_cfg.py` 中 `min_range_m=0.06` 是 DAgger 准备阶段之前已完成的配置修改；
- `docs/` 目录正在按用户最新结构重组，旧路径删除和新目录属于用户改动，DAgger 文档应写入新结构；
- RSL-RL 改造不得覆盖、删除或重置上述无关工作区修改。

---

## P0 实现记录

### 2026-12-04 - Rollout 数据模型

- 状态：完成
- 修改文件：
  - `rsl_rl/storage/rollout_storage.py`
  - `rsl_rl/algorithms/distillation.py`
- 核心改动：
  - `Transition` 和 `RolloutStorage` 新增 `student_actions`；
  - 新增 `teacher_drive_mask`、`action_error_norm`、`terrain_level`；
  - `act()` 和 `mixed_act()` 记录学生动作、实际执行动作、教师动作与 RMS 动作误差；
  - `process_env_step()` 支持写入当前地形等级；
  - 新增 `dagger_generator()`。

### 2026-12-04 - DaggerReplayBuffer

- 状态：完成
- 新增文件：
  - `rsl_rl/storage/dagger_replay_buffer.py`
- 核心改动：
  - 以完整环境轨迹为最小存储单位；
  - 保存 observations、student/teacher/executed actions、done、terrain、hidden state；
  - 支持 capacity 淘汰、困难轨迹与随机轨迹混合选择；
  - 支持 priority/random 混合采样；
  - 观测默认 FP16 CPU 存储，采样后转回 FP32；
  - 实现 `state_dict()` / `load_state_dict()`。

### 2026-12-04 - DistillationDaggerAlign

- 状态：完成
- 新增文件：
  - `rsl_rl/algorithms/distillation_dagger.py`
  - `rsl_rl/algorithms/__init__.py`
  - `rsl_rl/storage/__init__.py`
- 核心改动：
  - 组合当前 rollout 与历史 replay；
  - live 和 replay 均按 `gradient_length` 截断 BPTT；
  - replay 支持无梯度 burn-in；
  - 分项日志：`behavior_replay`、`align_depth_replay`、`align_privilege_replay`；
  - update 开始时保存环境 rollout 末尾 hidden state，训练 replay 后恢复，避免污染下一轮采集。

### 2026-12-04 - Runner 与 hidden state 接口

- 状态：完成
- 修改文件：
  - `rsl_rl/runners/distillation_runner.py`
  - `rsl_rl/modules/student_teacher_depth_image_recurrent.py`
- 核心改动：
  - 每轮 rollout 前保存 student hidden state；
  - rollout 完成后选择轨迹写入 replay；
  - 调用 DAgger update 时传入 rollout 起始 hidden state；
  - 记录 replay size、采样序列数和动作误差；
  - model checkpoint 旁独立保存 `dagger_replay.pt`，resume 时恢复；
  - 新增 `get_student_hidden_state()` / `set_student_hidden_state()`；
  - 第一版 DAgger 明确限制单 GPU，且要求 `teacher_driving=False`。

### 2026-12-04 - 配置与训练入口

- 状态：完成
- 修改文件：
  - `source/isaaclab_rl/isaaclab_rl/rsl_rl/distillation_cfg.py`
  - `source/isaaclab_tasks/.../go2/agents/rsl_rl_distillation_cfg_walk_mid360_depth_10hz_gru.py`
  - `scripts/reinforcement_learning/rsl_rl/train.py`
- 核心改动：
  - 新增 `RslRlDaggerReplayCfg`；
  - 新增 `RslRlDistillationDaggerAlignAlgorithmCfg`；
  - GRU 任务切换为 `DistillationDaggerAlign`；
  - 标准 DAgger 配置为 `teacher_driving=False`；
  - 每轮保留 64 条轨迹，replay 容量 512，每轮采样 64 条 replay 轨迹；
  - 新增 `DistillationDaggerAlign` 教师 checkpoint 自动加载门控。

### 2026-12-04 - 测试

- 状态：完成
- 新增文件：
  - `source/isaaclab_rl/test/test_dagger_replay_buffer.py`
  - `source/isaaclab_rl/test/test_distillation_dagger.py`
- 验证命令：

```bash
TERM=xterm PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  ./isaaclab.sh -p -m pytest -q \
  source/isaaclab_rl/test/test_dagger_replay_buffer.py \
  source/isaaclab_rl/test/test_distillation_dagger.py
```

- 结果：

```text
3 passed
```

- 覆盖内容：
  - replay 容量淘汰；
  - 时间主序样本形状；
  - FP16 存储与 FP32 采样；
  - replay state dict roundtrip；
  - live/replay 联合更新；
  - replay 训练后恢复环境采集 hidden state。

### 2026-12-04 - RSL-RL 同步

- 状态：完成
- 同步源：

```text
/home/robot/Isaac/IsaacLab2.3/rsl_rl
```

- 同步目标：

```text
/home/robot/Isaac/IsaacSim5.1/kit/python/lib/python3.11/site-packages/rsl_rl
```

- 验证：
  - sync `--dry-run` 通过；
  - 实际同步完成；
  - 排除缓存后源目录与目标目录 `diff -qr` 无差异；
  - 从 `/tmp` 导入时显示实际使用路径为 Isaac Sim `site-packages/rsl_rl`；
  - `DistillationDaggerAlign` 可从实际安装库导入。

### 2026-12-04 - Isaac Sim smoke test

- 状态：完成
- 使用任务：

```text
Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-Play
```

- 说明：
  - 普通训练任务使用 `env.stage=stage4` 覆盖时，`from_dict()` 不会重新执行环境阶段配置，仍只生成教师观测组；
  - 该问题属于现有 Hydra/stage 配置机制，不是 DAgger 改动；
  - smoke test 改用始终执行 Stage4 初始化的 `-Play` 环境配置。
- 参数：
  - 4 个环境；
  - 1 次训练迭代；
  - 教师 checkpoint：`2026-08-11_10-53-35/model_16000.pt`。
- 成功结果：
  - student/teacher 观测组正确解析；
  - 教师 checkpoint 与双编码器正常加载；
  - live 和 replay 两组 loss 正常输出；
  - replay 文件正常写入；
  - 学生 driven rollout 与 replay 更新均可执行。
- 首次 smoke run：

```text
logs/rsl_rl/Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU/2026-12-04_15-32-58
```

> 验证完成后已移入系统回收站，不保留在正式训练日志目录。

- resume smoke run：

```text
logs/rsl_rl/Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU/2026-12-04_15-33-41
```

> 验证完成后已移入系统回收站，不保留在正式训练日志目录。

- resume 结果：
  - `model_0.pt` 正常恢复；
  - `dagger_replay.pt` 正常恢复；
  - 恢复后继续完成 1 次 DAgger 更新。

## 当前阶段结论

P0 标准 DAgger 已可运行：

```text
student-driven rollout
  + teacher labels on every visited state
  + persistent recurrent replay
  + live/replay mixed update
  + checkpoint/replay resume
```

尚未实现：

- 固定 eval environment mask 与纯学生评估面板；
- 按状态误差触发的教师安全接管；
- 多 GPU replay；
- replay 老化与 policy-iteration 权重的进一步实验验证。

---

## 独立 DAgger 管线拆分记录

### 2026-12-04 - 原 GRU 蒸馏管线恢复

- 状态：完成
- 恢复文件：
  - `source/isaaclab_tasks/.../agents/rsl_rl_distillation_cfg_walk_mid360_depth_10hz_gru.py`
- 恢复内容：
  - 算法恢复为 `RslRlDistillationAlignAlgorithmCfg`；
  - 恢复 `teacher_driving=True`；
  - 恢复 `teacher_driving_mode="mixed"`；
  - 恢复 `teacher_driving_ratio=0.15`；
  - 删除该文件中的 DAgger replay 配置。
- 说明：
  - `go2_loco_skill_walk_mid360_depth_10hz_gru_cfg.py` 中的 `min_range_m=0.06` 是 DAgger 独立改造前已确认的配置，予以保留。

### 2026-12-04 - 新建独立 DAgger 环境入口

- 状态：完成
- 新增文件：
  - `source/isaaclab_tasks/.../go2/go2_loco_skill_walk_mid360_depth_10hz_gru_dagger_cfg.py`
- 核心改动：
  - 新增 `Go2LocomotionSkillDaggerEnvCfg`；
  - 在配置构造阶段直接设置 `stage="stage4"`；
  - `__post_init__()` 因此会立即创建学生观测、深度传感器和噪声本体观测；
  - 新增 `Go2LocomotionSkillDaggerEnvCfg_Play`。
- 解决的问题：
  - 原任务通过 Hydra `env.stage=stage4` 覆盖时，`from_dict()` 不会再次执行 `__post_init__()`；
  - 新任务不再依赖运行期阶段覆盖，从结构上消除该边界问题。

### 2026-12-04 - 新建独立 DAgger agent 配置

- 状态：完成
- 新增文件：
  - `source/isaaclab_tasks/.../agents/rsl_rl_distillation_dagger_cfg_walk_mid360_depth_10hz_gru.py`
- 核心配置：
  - `experiment_name="Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-DAgger"`；
  - `teacher_experiment_name="Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU"`；
  - `algorithm="DistillationDaggerAlign"`；
  - `teacher_driving=False`；
  - replay capacity 512；
  - 每轮保留 64 条轨迹；
  - 每次更新采样 64 条 replay 轨迹；
  - burn-in 10，BPTT 10。

### 2026-12-04 - 新任务注册

- 状态：完成
- 修改文件：
  - `source/isaaclab_tasks/.../go2/__init__.py`
- 新增任务：

```text
Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-DAgger
Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-DAgger-Play
```

- 原任务仍为：

```text
Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU
Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-Play
```

### 2026-12-04 - 教师 checkpoint 跨实验目录加载

- 状态：完成
- 修改文件：
  - `source/isaaclab_rl/isaaclab_rl/rsl_rl/distillation_cfg.py`
  - `scripts/reinforcement_learning/rsl_rl/train.py`
- 核心改动：
  - 蒸馏配置新增可选 `teacher_experiment_name`；
  - 首次 DAgger 启动时，模型日志写入独立 DAgger 实验目录；
  - teacher checkpoint 从原 GRU 实验目录按 `teacher_experiment_name` 解析；
  - student resume 仍从 DAgger 自身实验目录恢复。

### 2026-12-04 - 分离改造验证

- 状态：完成
- 配置解析验证：

```text
原 GRU:
  stage = stage1
  algorithm = DistillationAlign
  teacher_driving = True
  mode = mixed
  ratio = 0.15

新 GRU-DAgger:
  stage = stage4
  observations includes proprioception_noised + mid360_depth
  algorithm = DistillationDaggerAlign
  teacher_driving = False
  replay enabled = True
```

- 新 DAgger smoke test：

```text
task: Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-DAgger
run:  logs/rsl_rl/Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-DAgger/2026-12-04_16-19-56
result: 成功完成 1 次 live/replay 更新
```

> smoke test 目录已移入系统回收站，正式训练时重新创建实验记录。

- 原 GRU 回归 smoke test：

```text
task: Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-Play
run:  logs/rsl_rl/Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU/2026-12-04_16-20-37
result: 成功完成 1 次 DistillationAlign + mixed teacher driving 更新
```

> 回归 smoke test 目录已移入系统回收站，不影响历史正式训练记录。
