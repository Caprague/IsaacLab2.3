# 总结：Go2-Mid360Depth-10Hz-GRU-DAgger 训练管线

> **日期**: 2026-12-06
> **范围**: `Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-DAgger` 的 Stage3 DAgger 蒸馏配置、数据流、网络结构与训练流程
> **状态**: v0.1.9 已将 DAgger 衔接点调整为 Stage2 教师 checkpoint

---

## 一、任务注册与入口

任务注册位于：

```text
source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/__init__.py
```

| 任务 ID | 环境入口 | RL 入口 |
|---------|----------|---------|
| `Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-Stage2Teacher` | `Go2LocomotionSkillEnvCfg_Stage2Teacher` | Stage2 教师 PPO |
| `Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-Student` | `Go2LocomotionSkillEnvCfg_Stage3Student` | Stage3 学生蒸馏 |
| `Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-Play` | `Go2LocomotionSkillEnvCfg_Play` | 学生回放 |
| `Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-DAgger` | `go2_loco_skill_walk_mid360_depth_10hz_gru_dagger_cfg.py:Go2LocomotionSkillDaggerEnvCfg` | `rsl_rl_distillation_dagger_cfg_walk_mid360_depth_10hz_gru.py` |
| `Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-DAgger-Play` | `Go2LocomotionSkillDaggerEnvCfg_Play` | 同一 DAgger agent 配置 |

脚本入口：

- 教师 PPO：`scripts/reinforcement_learning/rsl_rl/train.py + rsl_rl_cfg_entry_point`
- DAgger 学生：`scripts/reinforcement_learning/rsl_rl/train.py + rsl_rl_distillation_cfg_entry_point`
- 回放：`scripts/reinforcement_learning/rsl_rl/play.py`

### 1.1 Stage2 教师衔接

DAgger 学生固定使用简化 Mid360 Go2（无 Orin NX）。教师 checkpoint 必须来自
`Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-Stage2Teacher`，训练入口会读取教师
run 的 `params/agent.yaml` 并拒绝 `env_stage` 不是 `stage2` 的 checkpoint。

旧 Stage4 编号已移除；原 Stage4 学生阶段现为 Stage3。

### 1.2 历史 Stage4 边界说明

原通用 GRU 环境默认 `stage="stage1"`。通过 Hydra 在运行期传入 `env.stage=stage4` 时，配置 `from_dict()` 不会重新执行 `__post_init__()`，因此 Stage4 的学生观测组不会建立。

新的 DAgger 环境入口直接定义：

```python
@configclass
class Go2LocomotionSkillDaggerEnvCfg(_Go2LocomotionSkillEnvCfg):
    stage: str = "stage4"
```

这样配置在第一次构造时就会进入 Stage4 分支，直接生成：

- `proprioception_noised`
- `mid360_depth`
- `head_mid360_scanner`
- Stage4 奖励、事件和终止配置

DAgger 训练不再需要 `env.stage=stage4` 的运行期覆盖。

---

## 二、环境配置

### 2.1 阶段划分

教师仍然沿用原 GRU 管线的 Stage1–3：

| 阶段 | 内容 | 用途 |
|------|------|------|
| Stage1 | 低速向前，基础 Go2 模型 | 教师 PPO |
| Stage2 | 全向移动，基础模型 | 教师 PPO |
| Stage3 | 全向移动，Mid360 负载模型 | 教师 PPO，生成蒸馏 checkpoint |
| Stage4 | 学生深度图蒸馏 | 原 `DistillationAlign` 或新 DAgger |

新的 DAgger 任务默认且固定为 Stage4；教师 Stage1–3 继续使用原 GRU 任务。

### 2.2 观测组与维度

| 组 | 用途 | 维度 |
|----|------|------|
| `proprioception` | 教师本体观测 | `47 × 5 = 235` |
| `mapScans` | 教师局部高度扫描 | `187`（`17 × 11`） |
| `privileged` | 教师特权观测 | `18 × 3 = 54` |
| `proprioception_noised` | 学生带噪本体历史 | `47 × 6 = 282`，组级 `flatten_history_dim=False`，形状 `[B,6,47]` |
| `mid360_depth` | 学生 Mid360 深度输入 | `5760` 深度像素 + `1` 个 `depth_image_age` |

### 2.3 深度图配置

Stage4 训练默认使用规则网格模式：

- `use_simple_lidar=True`
- `180 × 32` 深度图
- `5760` 条射线
- `min_range_m=0.06`
- `max_range_m=2.5`
- `log_k=10.0`
- 无效像素邻域填充开启
- 深度更新频率 `10 Hz`
- `depth_image_age` 最大值为 `5`

真实 CSV 动态扫描模式同样使用 `min_range_m=0.06`，主要用于回放和拟真测试。

### 2.4 动作、地形与频率

- 动作：12 维关节位置目标；
- 动作 scale：`0.125/0.25/0.25`；
- 动作 clip：`±5`；
- 地形：`SKILL_WALK_PLUS_TERRAINS_HARD_CFG`；
- 课程学习：开启；
- 最大初始地形等级：`5`；
- 物理频率：`200 Hz`；
- 策略/控制频率：`50 Hz`；
- 高度扫描频率：`50 Hz`；
- Mid360 深度频率：`10 Hz`。

---

## 三、教师训练管线（Stage1–3，PPO）

教师部分沿用原 GRU 管线，不在 DAgger 任务中重写。

### 3.1 网络结构：`ActorCriticScan`

```text
mapScans(187) ──► ScanEncoder ──► scan_latent(32)
privileged(54) ──► PrivilegeEncoder ──► privilege_latent(32)

proprio(235) + scan_latent(32) + privilege_latent(32)
    = 299 ──► Actor MLP(512→256→128→12)
         └─► Critic MLP(512→256→128→1)
```

关键点：

- `ScanEncoder` 和 `PrivilegeEncoder` 在教师 PPO 阶段端到端训练；
- 教师 checkpoint 原生包含两个编码器权重；
- teacher actor/critic 在 DAgger 阶段整体冻结；
- 教师数据只用于产生动作标签和 latent 对齐目标。

### 3.2 教师 checkpoint

训练 DAgger 时，教师 checkpoint 仍从原 GRU 实验目录加载：

```text
logs/rsl_rl/Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU/<run>/model_*.pt
```

DAgger 配置通过：

```python
teacher_experiment_name = "Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU"
```

将“学生训练日志目录”和“教师 checkpoint 来源目录”分开。

---

## 四、学生网络结构

学生网络仍为 `StudentTeacherDepthImageRecurrent`：

```text
depth(5760) ──► StudentDepthCNN ──► depth_feature(32)

prop_latest(47) + depth_image_age(1) + depth_feature(32)
    = 80 ──► input MLP(80→128→64)
         ──► GRU(64→256，1 层)
         ──► output MLP(256→128→64)
         ──► depth_latent(32) + privilege_latent(32)

prop_history(282) + depth_latent(32) + privilege_latent(32)
    = 346 ──► Student MLP(512→256→128→12)
```

要点：

- 最新本体帧从 `[B,6,47]` 时间主序展平后取最后 47 维；
- `depth_image_age` 作为 10Hz/50Hz 多速率时钟信号输入 GRU；
- GRU 输出两个 32 维 latent；
- 学生 Actor 同时使用完整本体历史和两个 GRU latent；
- 学生部署结构没有新增教师输入，教师路径只是在训练中提供标签。

---

## 五、DAgger 数据流

```text
学生策略 π_i 驱动全部环境
    │
    ├─ 每步同时计算 teacher action
    ├─ 保存 student action / executed action / teacher action
    ├─ 保存 done、terrain level、action error
    └─ 保存 rollout 起始 student hidden state
           │
           ▼
RolloutStorage（当前 rollout）
    │
    ├─ 50% 按动作误差/地形优先选择困难轨迹
    ├─ 50% 随机选择轨迹
    └─ 每轮保留 64 条轨迹
           │
           ▼
DaggerReplayBuffer（跨迭代持久化）
           │
           ├─ live branch：当前 rollout 全部环境
           └─ replay branch：64 条历史轨迹
                    │
                    ▼
DistillationDaggerAlign
    ├─ replay burn-in 10 步
    ├─ BPTT 截断长度 10
    ├─ action loss + depth latent loss + privilege latent loss
    └─ 更新后恢复环境采集 hidden state
```

标准 DAgger 的核心是跨迭代聚合学生访问过的状态，而不是在 rollout 中固定保留一部分教师驱动环境。

---

## 六、Replay 配置

配置文件：

```text
source/isaaclab_tasks/.../agents/
  rsl_rl_distillation_dagger_cfg_walk_mid360_depth_10hz_gru.py
```

| 参数 | 当前值 | 说明 |
|------|-------:|------|
| `dagger_replay.enabled` | `True` | 启用 DAgger replay |
| `capacity_sequences` | `512` | replay 最多保存 512 条轨迹 |
| `keep_per_iteration` | `64` | 每轮选择 64 条轨迹写入 replay |
| `difficult_ratio` | `0.5` | 50% 困难轨迹 + 50% 随机轨迹 |
| `store_dtype` | `float16` | 浮点观测以 FP16 存储 |
| `priority_ratio` | `0.5` | 采样时 50% 优先样本 + 50% 随机样本 |
| `save_replay` | `True` | 保存 `dagger_replay.pt` |
| `load_replay` | `True` | resume 时恢复 replay |

每条 replay 轨迹保存：

- 学生和教师观测；
- executed/student/teacher action；
- done；
- terrain level；
- teacher drive mask；
- action error；
- rollout 起始 hidden state；
- policy iteration 与 priority。

---

## 七、DAgger 算法与损失

算法文件：

```text
rsl_rl/algorithms/distillation_dagger.py
```

类名：

```text
DistillationDaggerAlign
```

### 7.1 Loss

Live 和 replay 两支使用同一组损失：

```text
L_total = L_action
        + w_depth · L_align_depth
        + w_priv  · L_align_privilege
```

其中：

- `L_action`：学生动作与教师动作的 MSE；
- `L_align_depth`：学生 `depth_latent` 对齐教师 `scan_latent`；
- `L_align_privilege`：学生 `privilege_latent` 对齐教师 `privilege_latent`。

Replay 分支在总损失外再乘：

```text
replay_loss_weight
```

当前 `replay_loss_weight=1.0`。

### 7.2 配置参数

| 参数 | 值 |
|------|-----|
| `num_steps_per_env` | `120` |
| `max_iterations` | `8001` |
| `teacher_driving` | `False` |
| `num_learning_epochs` | `2` |
| `learning_rate` | `1e-3` |
| `gradient_length` | `10` |
| `optimizer` | Adam |
| `loss_type` | MSE |
| `align_weight_depth` | `1.0` |
| `align_weight_privilege` | `1.0` |
| `replay_sequences_per_update` | `32` |
| `replay_priority_ratio` | `0.5` |
| `burn_in_steps` | `16` |
| `replay_loss_weight` | `1.0` |

DAgger 的 live rollout 参数已与普通 Stage3 `DistillationAlign` 对齐：
`num_steps_per_env=120`、`num_learning_epochs=2`、`gradient_length=10`。
Replay 容量、采样数量、burn-in 和 FP16 存储属于 DAgger 专属参数。

### 7.3 Hidden State 隔离

`DistillationDaggerAlign.update()`：

1. 在更新开始前保存环境 rollout 结束时的 student hidden state；
2. live 序列从 rollout 起始 hidden state 开始训练；
3. replay 序列从各自保存的 `initial_hidden_state` 开始；
4. replay 先做无梯度 burn-in；
5. update 结束后恢复环境采集使用的最新 hidden state。

这避免 replay 训练的最后一个 hidden state 污染下一轮环境 rollout。

---

## 八、训练流程

```text
GRU Stage1–2（教师 PPO）
    │
    └─ Stage2 Teacher checkpoint
           │
           ▼
Go2-...-GRU-DAgger（Stage3）
    ├─ 加载并冻结教师 MLP + 双编码器
    ├─ 学生驱动全部环境
    ├─ 教师对全部学生访问状态打标签
    ├─ 当前 rollout 写入序列 replay
    ├─ live rollout + replay 联合训练
    ├─ 保存 model_*.pt 和 dagger_replay.pt
    └─ 产出可部署学生策略
```

### 8.1 启动 DAgger

```bash
cd /home/robot/Isaac/IsaacLab2.3

./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-DAgger \
    --agent rsl_rl_distillation_cfg_entry_point \
    --load_run "<stage2_teacher_run>" \
    --checkpoint "<stage2_teacher_model>" \
    --headless \
    --num_envs 1024 \
    --device cuda:0 \
    --max_iterations 8001
```

教师 checkpoint 必须来自 v0.1.9 的 Stage2 教师任务，其
`params/agent.yaml` 中应记录 `env_stage: stage2`：

```text
logs/rsl_rl/Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU/
  <stage2_teacher_run>/<stage2_teacher_model>
```

训练入口会自动校验该元数据；Stage3 教师或旧 stage4 checkpoint 会被拒绝。

`--load_run` 和 `--checkpoint` 默认从：

```text
Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU
```

教师实验目录解析；学生新日志写入：

```text
Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-DAgger
```

### 8.2 断点续训

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-DAgger \
    --agent rsl_rl_distillation_cfg_entry_point \
    --resume \
    --load_run "<DAgger_run>" \
    --checkpoint "model_<iter>.pt" \
    --headless --num_envs 1024
```

Resume 会同时恢复：

- student/teacher 模型；
- optimizer；
- iteration；
- `dagger_replay.pt`。

### 8.3 回放

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
    --task Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-DAgger-Play \
    --agent rsl_rl_distillation_cfg_entry_point \
    --checkpoint "<DAgger_run>/model_<iter>.pt"
```

---

## 九、训练日志

Live 分支：

- `behavior`
- `align_depth`
- `align_privilege`

Replay 分支：

- `behavior_replay`
- `align_depth_replay`
- `align_privilege_replay`

DAgger 指标：

- `Dagger/replay_size`
- `Dagger/replay_sequences_sampled`
- `Dagger/mean_action_error`
- `Dagger/teacher_drive_ratio`

当前标准 DAgger 中 `teacher_drive_ratio=0`，因为所有环境均由学生驱动。

---

## 十、涉及文件清单

| 文件 | 作用 |
|------|------|
| `.../go2/go2_loco_skill_walk_mid360_depth_10hz_gru_dagger_cfg.py` | 独立 Stage4 DAgger 环境入口 |
| `.../go2/agents/rsl_rl_distillation_dagger_cfg_walk_mid360_depth_10hz_gru.py` | DAgger runner/policy/algorithm 配置 |
| `.../go2/agents/rsl_rl_ppo_cfg_walk_mid360_depth_10hz_gru.py` | 教师 PPO 配置 |
| `.../go2/__init__.py` | 原 GRU 与新 DAgger 任务注册 |
| `source/isaaclab_rl/isaaclab_rl/rsl_rl/distillation_cfg.py` | DAgger replay 和算法配置类 |
| `rsl_rl/algorithms/distillation_dagger.py` | live/replay 联合蒸馏与 hidden state 隔离 |
| `rsl_rl/algorithms/distillation_align.py` | 原 latent 对齐蒸馏 |
| `rsl_rl/storage/dagger_replay_buffer.py` | 序列级持久化 replay |
| `rsl_rl/storage/rollout_storage.py` | DAgger rollout 字段 |
| `rsl_rl/runners/distillation_runner.py` | DAgger rollout/replay/checkpoint 编排 |
| `rsl_rl/modules/student_teacher_depth_image_recurrent.py` | 学生 CNN+GRU 网络与 hidden state 接口 |
| `scripts/reinforcement_learning/rsl_rl/train.py` | 蒸馏 checkpoint 加载门控与教师实验目录解析 |
| `source/isaaclab_rl/test/test_dagger_replay_buffer.py` | replay 单元测试 |
| `source/isaaclab_rl/test/test_distillation_dagger.py` | DAgger 算法与 hidden state 测试 |

---

## 十一、与原 GRU 蒸馏管线的区别

| 项目 | 原 GRU 管线 | 新 DAgger 管线 |
|------|-------------|---------------|
| 任务 ID | `...-GRU` | `...-GRU-DAgger` |
| Stage4 入口 | 原 GRU 环境，默认 Stage1 | 独立环境类，默认 Stage4 |
| 算法 | `DistillationAlign` | `DistillationDaggerAlign` |
| 训练状态来源 | 当前 rollout | 当前 rollout + 历史学生状态 replay |
| 教师驱动 | `mixed`，15% | 关闭，学生驱动全部环境 |
| 数据生命周期 | 每次 update 后清空 | 跨迭代持久化 |
| 动作/隐状态监督 | 当前 rollout | live + replay 两支 |
| checkpoint | `model_*.pt` | `model_*.pt + dagger_replay.pt` |
| 日志实验名 | `...-GRU` | `...-GRU-DAgger` |

---

## 十二、当前边界与待办

已实现：

- 标准 DAgger 数据聚合；
- 学生闭环状态采集；
- 教师逐状态动作标签；
- 困难轨迹与随机轨迹选择；
- sequence-level replay；
- replay burn-in 与 BPTT；
- replay checkpoint/resume；
- 独立 Stage4 环境和独立实验目录。

尚未实现：

- 按动作误差或安全风险触发的教师临时接管；
- 多 GPU replay 聚合；
- replay policy-iteration 权重的长时验证；
- 正式长时训练与旧 5.28 学生基线的 A/B 对比；
- 固定纯学生 eval environment mask。

当前 smoke test 已确认：

- 新任务无需 `env.stage=stage4` 即可正确进入 Stage4；
- 教师 checkpoint 能从原 GRU 实验目录加载；
- live/replay 两队 loss 正常输出；
- 原 `DistillationAlign` 管线仍可运行。

---

*关联文档：*

- `docs/记录文档/架构记录/Dagger/参考-DAgger-Go2-Mid360Depth-10Hz-GRU.md`
- `docs/记录文档/架构记录/Dagger/实现分析-DAgger-Go2-Mid360Depth-10Hz-GRU-底层架构与文件改动.md`
- `docs/更新日志/DAgger改造日志.md`
