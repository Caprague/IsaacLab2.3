# 实现分析：Go2-Mid360Depth-10Hz-GRU 的 DAgger 底层架构与文件改动

> **日期**: 2026-12-04
> **目标分支**: `codex/feat-go2-gru-dagger`
> **适用任务**: `Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU`
> **分析范围**: Stage4 学生蒸馏的 runner、algorithm、storage、policy 接口、配置、训练入口和测试
> **方案依据**: `docs/记录文档/架构记录/Dagger/参考-DAgger-Go2-Mid360Depth-10Hz-GRU.md`
> **结论**: DAgger 第一阶段不需要改教师网络、学生 CNN/GRU 结构或环境物理配置；主要工作是把一次性的 `RolloutStorage` 扩展为“实时 rollout + 持久化序列 replay”的双数据源，并正确隔离环境采集 hidden state 与 replay 训练 hidden state。

---

## 一、当前调用链

当前 GRU 蒸馏的调用链可以概括为：

```text
train.py
  -> DistillationRunner.learn()
       -> Distillation.act() / mixed_act()
            -> 学生动作
            -> 教师动作
       -> env.step()
       -> Distillation.process_env_step()
            -> RolloutStorage
       -> DistillationAlign.update()
            -> 遍历当前 rollout
            -> action loss + latent alignment loss
            -> storage.clear()
```

关键特征：

- `Distillation.act()` 已经同时计算学生动作和教师动作；
- 教师动作保存在 `privileged_actions` 中；
- `RolloutStorage` 只保存当前一次 rollout；
- `DistillationAlign.update()` 结束后清空 rollout；
- 当前 `teacher_driving` 是执行层混合，不是跨迭代数据聚合；
- recurrent hidden state 只在当前 update 内连续。

因此，DAgger 的主要改动不应该发生在教师网络或环境层，而应该发生在：

1. rollout 记录；
2. 持久化 replay；
3. 序列采样；
4. 蒸馏更新；
5. hidden state 生命周期；
6. 评估与 checkpoint。

---

## 二、目标调用链

目标架构：

```text
DistillationRunner.learn()
  -> 保存 rollout 起始 student hidden state
  -> 学生驱动环境
       -> 每步同时计算 teacher action
       -> 记录 student_action / executed_action / teacher_action
       -> 记录 done、terrain level、intervention mask
  -> rollout 完成
       -> 计算每条轨迹的 DAgger priority
       -> 选择高价值环境轨迹
       -> 从 RolloutStorage 转入 DaggerReplayBuffer
       -> 采样 live rollout + historical replay
       -> DistillationDaggerAlign.update()
            -> 恢复每条序列的 initial hidden state
            -> burn-in
            -> action loss + optional latent alignment
            -> 更新学生
       -> 恢复环境采集使用的 hidden state
       -> 记录纯学生/干预状态/action discrepancy
```

建议将系统拆成四个明确层次：

| 层次 | 职责 | 主要组件 |
|------|------|----------|
| 执行层 | 学生驱动、教师打标签、按步干预 | `DistillationRunner`、可选 `DaggerInterventionController` |
| 数据层 | 当前 rollout、历史序列聚合、优先级 | `RolloutStorage`、`DaggerReplayBuffer` |
| 学习层 | live/replay 混合、burn-in、BPTT、损失聚合 | `DistillationDaggerAlign` |
| 评估与持久化 | 纯学生指标、replay checkpoint、配置日志 | runner、config、checkpoint hooks |

---

## 三、必须解决的底层问题

### 3.1 必须区分三种动作

在纯学生 DAgger 中：

```text
student action == executed action
teacher action == supervision target
```

但在教师安全接管阶段：

```text
student action  = 学生网络在当前状态的输出
teacher action  = 监督目标，也是接管动作
executed action = student action 或 teacher action 的逐环境混合
```

当前 `mixed_act()` 把合并后的动作写入 `transition.actions`，再单独保存 teacher action。该结构不足以分析或训练安全 DAgger，因为学生动作已经丢失。

必须增加独立字段：

| Transition 字段 | 含义 |
|-----------------|------|
| `actions` | 实际提交给环境的动作 |
| `student_actions` | 学生网络原始动作 |
| `teacher_actions` | 教师监督动作 |
| `teacher_drive_mask` | 当前哪些环境由教师接管 |
| `action_error_norm` | 学生与教师动作的归一化误差 |

可兼容保留当前字段名：

- `actions` 继续表示实际执行动作；
- `privileged_actions` 继续表示 teacher target；
- 新增 `student_actions`、`teacher_drive_mask` 和 `action_error_norm`。

### 3.2 必须保存连续 rollout 的起始 hidden state

GRU 训练不能只保存单帧观测。

对于一段从时间 `t0` 开始的序列，需要：

```text
h0 = student hidden state before processing obs[t0]
```

训练时从 `h0` 开始顺序前向，并在遇到 done 时清零对应环境。

第一阶段建议直接保存完整 120 步 rollout 中每条被选中轨迹的：

- `h0`；
- observations `[120]`；
- teacher actions `[120]`；
- student actions `[120]`；
- executed actions `[120]`；
- rewards、dones、terrain levels；
- policy iteration。

在 rollout 开始前为所有环境保存一次 `h0` 即可。rollout 结束后只把被选中的环境切片复制到 replay，开销很小。

### 3.3 必须隔离“环境 hidden state”和“replay 训练 hidden state”

当前算法在 update 结束后把 `policy.get_hidden_states()` 作为下一次 rollout 的 hidden state。

新增 replay 训练后，不能沿用这个行为，因为：

```text
当前 rollout 结束时的 hidden state
    != replay 最后一条训练序列结束时的 hidden state
```

否则 replay 训练会把策略内部的 GRU 状态污染为最后一条 replay 的状态，破坏下一轮环境 rollout。

建议：

1. 在 update 开始时保存 `collection_hidden_state = policy.get_hidden_states()[0]`；
2. live/replay 训练过程中只使用显式传入的局部 hidden state；
3. update 结束时恢复 `collection_hidden_state`；
4. 下一次 rollout 从环境实际状态继续。

需要在 GRU policy 上提供清晰的 student hidden state 接口，或者在 `DistillationDaggerAlign` 内直接使用现有 `reset(hidden_states=(h, None))`。

### 3.4 必须按轨迹而不是按随机帧训练

DAgger replay 中的深度图、本体历史和 GRU hidden state构成时间序列。

禁止：

- 随机抽取单帧后把 hidden state 置零；
- 对跨 done 的序列继续传递 hidden state；
- 把不同 episode 的帧拼成一个连续序列。

必须：

- 以轨迹或轨迹切片为最小采样单位；
- 每个序列记录初始 hidden state；
- done 位置重置 hidden state；
- burn-in 和 BPTT 都沿时间顺序执行。

### 3.5 必须区分 live 数据与 replay 数据

推荐更新输入由两部分组成：

```text
current rollout sequences
    + historical replay sequences
```

第一阶段可以固定：

```text
live ratio  = 0.5
replay ratio = 0.5
```

训练日志需要分别记录：

- `Loss/action_live`
- `Loss/action_replay`
- `Loss/align_depth_live`
- `Loss/align_depth_replay`
- `Loss/align_privilege_live`
- `Loss/align_privilege_replay`

这样才能判断 DAgger 收益是否来自 replay，而不是训练步数变化。

### 3.6 必须更新蒸馏 checkpoint 加载门控

`train.py` 当前只在算法名是：

```python
("Distillation", "DistillationAlign")
```

时自动加载教师 checkpoint。

新增 `DistillationDaggerAlign` 后，如果不同时更新这个判断，训练会启动但不会加载教师权重。

建议：

1. 短期把 `DistillationDaggerAlign` 加入两个判断位置；
2. 中期抽取统一函数，例如 `is_distillation_algorithm(class_name)`；
3. `train_attention.py` 如果继续维护，也应复用同一判断，避免字符串列表再次漂移。

### 3.7 replay 的 checkpoint 策略

DAgger 的训练状态不仅是模型参数，还包括：

- replay 序列；
- sequence priority；
- policy iteration metadata；
- intervention 计数器；
- eval environment mask；
- 当前课程/采集统计。

如果 replay 不保存，断点续训只能恢复模型，不能恢复严格意义上的 DAgger 数据集。

但每 250 次迭代把完整 replay 塞进 `model_*.pt` 会造成检查点过大。

建议：

- `model_*.pt` 继续保存模型和 optimizer；
- replay 单独写入 `dagger_replay.pt`；
- 用 `dagger_replay_save_interval` 控制频率；
- 配置 `dagger_resume_require_replay`：
  - `True`: 严格续训，缺失 replay 时报错；
  - `False`: 允许模型热启动并从空 replay 开始。

---

## 四、目标数据模型

### 4.1 RolloutStorage 增量字段

建议在 `RolloutStorage.Transition` 中增加：

| 字段 | 形状 | 默认情况 |
|------|------|----------|
| `student_actions` | `[num_envs, num_actions]` | 纯学生模式下等于 actions |
| `teacher_drive_mask` | `[num_envs, 1]` | False |
| `action_error_norm` | `[num_envs, 1]` | 学生/教师动作误差 |
| `terrain_level` | `[num_envs, 1]` | 当前环境地形等级 |

只在 `training_type == "distillation"` 且 DAgger 开启时分配和保存，避免影响 PPO 和非 DAgger 蒸馏。

### 4.2 DaggerReplayBuffer

建议新增独立 buffer，而不是把 `RolloutStorage` 无限扩展成在线和历史数据混合体。

每条序列记录：

```python
{
    "observations": TensorDict,       # [T, ...]
    "executed_actions": Tensor,       # [T, A]
    "student_actions": Tensor,        # [T, A]
    "teacher_actions": Tensor,        # [T, A]
    "rewards": Tensor,                # [T, 1]
    "dones": Tensor,                  # [T, 1]
    "terrain_level": Tensor,          # [T, 1]
    "teacher_drive_mask": Tensor,     # [T, 1]
    "action_error_norm": Tensor,      # [T, 1]
    "initial_hidden_state": Tensor,   # [layers, 1, hidden_dim]
    "priority": float,
    "policy_iteration": int,
}
```

建议接口：

```python
class DaggerReplayBuffer:
    def add_rollout(
        self,
        rollout: RolloutStorage,
        env_ids: torch.Tensor,
        initial_hidden_state: torch.Tensor,
        policy_iteration: int,
    ) -> None: ...

    def sample_sequences(
        self,
        num_sequences: int,
        priority_ratio: float,
    ) -> tuple[TensorDict, dict[str, torch.Tensor]]: ...

    def state_dict(self) -> dict: ...

    def load_state_dict(self, state_dict: dict) -> None: ...
```

### 4.3 存储位置与精度

建议：

- `RolloutStorage` 继续放在 GPU；
- replay 持久化数据放在 CPU；
- 深度图使用 FP16；
- 动作、hidden state、done、mask、terrain level 使用 FP32 或整数类型；
- 采样后把需要的 tensor 转回 FP32 和训练设备。

不要默认复制 4096 个环境的完整 rollout。按上述规模，完整观测一轮约为十几 GB。建议每轮只选 128～256 条轨迹。

---

## 五、Runner 层改动

### 5.1 标准 DAgger 第一阶段

第一阶段推荐实现为：

```text
teacher_driving = False
dagger_intervention = False
```

所有环境都由学生驱动，但 `Distillation.act()` 继续计算 teacher action。

每轮 rollout 后：

1. 根据 `action_error_norm`、terrain level 和随机采样挑轨迹；
2. 写入 replay；
3. 从 live + replay 更新学生；
4. 保存纯学生日志；
5. 不修改环境。

### 5.2 安全 DAgger 第二阶段

增加按步干预控制器：

```text
intervention_mask[t] =
    action_error_norm[t] > quantile_threshold
    OR safety_risk[t]
```

并使用滞后状态机：

- 触发后至少接管 `H` 步；
- 误差低于较低阈值并保持 `K` 步后交还；
- 教师接管时学生仍前向更新 hidden state；
- eval mask 中的环境永久禁止教师接管。

建议将状态机放在独立文件中，避免 `DistillationRunner` 继续膨胀。

### 5.3 纯学生评估

最轻量方案是在 runner 内预留固定 eval mask：

- 例如 5% 或 10% 环境；
- eval mask 永不接受教师接管；
- eval mask 数据不写入 replay；
- 学生仍正常驱动这些环境；
- 独立累计 reward、episode length、done、terrain level 和 action error。

优点：

- 不需要创建第二个 Isaac Sim 环境；
- 不额外占用十几 GB 显存；
- 能在安全 DAgger 期间持续得到无教师干预的纯学生指标。

局限：

- 它们与训练环境共享课程和随机化过程，不是完全独立测试集；
- 若需要严格 held-out 评估，应另建小规模 eval 环境。

第一阶段建议先使用固定 eval mask，严格独立评估放到后续。

---

## 六、Algorithm 层改动

### 6.1 新增 DistillationDaggerAlign

建议新增：

```text
rsl_rl/algorithms/distillation_dagger.py
```

类名：

```python
class DistillationDaggerAlign(DistillationAlign):
    ...
```

职责：

- 接收 live storage 与 replay buffer；
- 采样固定比例 live/replay 序列；
- 为每条序列恢复 `initial_hidden_state`；
- burn-in；
- BPTT；
- 计算动作损失和现有 latent 对齐损失；
- 恢复环境采集 hidden state；
- 输出分项 loss 和 DAgger 统计量。

### 6.2 建议不要直接重写 DistillationAlign.update()

当前 `DistillationAlign.update()` 同时包含：

- live rollout 遍历；
- 前向；
- latent 对齐；
- 梯度累积；
- hidden state 管理；
- storage 清空。

直接在其中叠加 replay 会快速变成多职责函数。

建议先抽出：

```python
def compute_step_loss(self, obs, teacher_action) -> tuple[Tensor, dict]: ...
def backward_window(self, loss) -> None: ...
def restore_collection_hidden_state(self, hidden_state) -> None: ...
```

旧 `DistillationAlign` 可以选择保持原行为，新类复用这些 helper。

### 6.3 BPTT 与 burn-in

推荐序列训练流程：

```python
# 1. 恢复序列初始状态
policy.reset(hidden_states=(initial_hidden_state, None))

# 2. 无梯度 burn-in，构造上下文
with torch.no_grad():
    for obs_t in sequence[:burn_in_steps]:
        policy.act_inference(obs_t)

# 3. 有梯度 BPTT
for obs_t, teacher_action_t, done_t in sequence[burn_in_steps:]:
    student_action_t = policy.act_inference(obs_t)
    loss += action_loss(student_action_t, teacher_action_t)
    if (step_index % gradient_length == 0) or done_t.any():
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        policy.detach_hidden_states()
        loss = 0
    policy.reset(done_t)
```

实际实现需把 `done_t` 的布尔索引和 hidden state batch 维度处理正确。

### 6.4 loss 权重

第一阶段不增加新的网络头：

```text
L = L_action
  + w_depth * L_align_depth
  + w_privilege * L_align_privilege
```

动作损失仍为主目标。DAgger replay 只改变状态分布和数据来源。

后续要加入 height map、raw privileged 或 teacher value 辅助头时，再单独评估模型接口和 exporter。

---

## 七、逐文件改动矩阵

### 7.1 新增文件

| 文件 | 优先级 | 改动内容 |
|------|:------:|----------|
| `rsl_rl/storage/dagger_replay_buffer.py` | P0 | 序列级聚合 replay、priority、CPU/FP16 存储、采样、state dict |
| `rsl_rl/algorithms/distillation_dagger.py` | P0 | `DistillationDaggerAlign`，live/replay 混合更新、burn-in、BPTT、hidden state 恢复 |
| `rsl_rl/runners/dagger_intervention.py` | P1 | 教师接管阈值、滞回状态机、eval mask 排除逻辑 |
| `source/isaaclab/test/rsl_rl/test_dagger_replay_buffer.py` | P0 | ring capacity、done 边界、priority、dict roundtrip |
| `source/isaaclab/test/rsl_rl/test_distillation_dagger.py` | P0 | hidden state 隔离、loss dict、replay/live 采样 |

如果项目决定不在 `source/isaaclab/test` 下测试外部 `rsl_rl` 包，可以改为与现有测试布局一致的 `rsl_rl/test/`，但应在实施时统一，避免两套测试目录并存。

### 7.2 必须修改的现有文件

| 文件 | 优先级 | 改动内容 |
|------|:------:|----------|
| `rsl_rl/storage/rollout_storage.py` | P0 | 增加 `student_actions`、intervention mask、action error、terrain level；提供按 env 序列提取 |
| `rsl_rl/storage/__init__.py` | P0 | 导出 `DaggerReplayBuffer` |
| `rsl_rl/algorithms/__init__.py` | P0 | 导出 `DistillationDaggerAlign`，保证 runner 的 `eval(class_name)` 可解析 |
| `rsl_rl/algorithms/distillation_align.py` | P0 | 抽出可复用 loss / hidden-state helper，保持旧行为 |
| `rsl_rl/runners/distillation_runner.py` | P0/P1 | 保存 rollout hidden state、选轨迹、写 replay、混合更新、纯学生指标、干预调度 |
| `source/isaaclab_rl/isaaclab_rl/rsl_rl/distillation_cfg.py` | P0/P1 | 新增 Dagger replay/algorithm/intervention 配置类 |
| `source/isaaclab_tasks/.../go2/agents/rsl_rl_distillation_cfg_walk_mid360_depth_10hz_gru.py` | P0 | 切换算法类并增加 GRU 专用 DAgger 配置 |
| `scripts/reinforcement_learning/rsl_rl/train.py` | P0 | 把 `DistillationDaggerAlign` 加入教师 checkpoint 自动加载门控；日志记录 Dagger 配置 |
| `rsl_rl/runners/on_policy_runner.py` | P1 | 可选增加 checkpoint extra-state hooks；若 replay 独立存储则可不改 |

### 7.3 可能需要小改的文件

| 文件 | 条件 | 改动内容 |
|------|------|----------|
| `rsl_rl/modules/student_teacher_depth_image_recurrent.py` | hidden state API 不足时 | 增加显式 student hidden get/set；现有 `reset()` 可满足 MVP |
| `scripts/reinforcement_learning/rsl_rl/cli_args.py` | 需要命令行开关时 | 增加 `--dagger`, `--dagger_eval_interval` 等调试参数 |
| `rsl_rl/runners/__init__.py` | 新增独立 runner 时 | 若继续使用 `DistillationRunner` 则不需要 |
| `source/isaaclab_rl/isaaclab_rl/rsl_rl/__init__.py` | 新增顶层导出时 | `distillation_cfg.py` 使用 wildcard，通常无需额外导入 |

### 7.4 原则上不需要修改的文件

| 文件或模块 | 原因 |
|------------|------|
| `rsl_rl/modules/actor_critic_scan.py` | 教师动作和 encoder 已满足 DAgger |
| `rsl_rl/networks/scan_encoder.py` | P0 不改教师结构 |
| `rsl_rl/networks/teacher_encoders.py` | P0 不改教师结构 |
| `rsl_rl/networks/student_depth_cnn.py` | DAgger 首先解决数据分布，不先改 CNN |
| `source/isaaclab_rl/isaaclab_rl/rsl_rl/exporter.py` | P0 学生推断结构不变 |
| `scripts/reinforcement_learning/rsl_rl/play.py` | P0 回放和导出接口不变 |
| `source/isaaclab_tasks/.../go2/__init__.py` | 继续使用同一 task 和 `DistillationRunner` |
| Go2 环境场景、传感器、奖励和动作配置 | DAgger 是训练方法改动；现有 `min_range_m=0.06` 独立保留 |
| `_isaac_sim/` | 禁止修改 |

---

## 八、建议的配置分层

### 8.1 Replay 配置

```python
@configclass
class RslRlDaggerReplayCfg:
    enabled: bool = True
    capacity_sequences: int = 1024
    keep_per_iteration: int = 128
    sample_sequences_per_update: int = 128
    store_dtype: Literal["float16", "float32"] = "float16"
    priority_ratio: float = 0.5
    recent_ratio: float = 0.5
    policy_iteration_decay: float = 0.995
```

### 8.2 更新配置

```python
@configclass
class RslRlDistillationDaggerAlignAlgorithmCfg(RslRlDistillationAlignAlgorithmCfg):
    class_name: str = "DistillationDaggerAlign"
    live_ratio: float = 0.5
    replay_ratio: float = 0.5
    burn_in_steps: int = 10
    bptt_window: int = 20
```

### 8.3 干预与评估配置

```python
@configclass
class RslRlDaggerInterventionCfg:
    enabled: bool = False
    error_quantile: float = 0.9
    exit_error_quantile: float = 0.7
    min_teacher_steps: int = 10
    recovery_steps: int = 5
    eval_env_ratio: float = 0.05
```

### 8.4 第一阶段 GRU 配置

```python
algorithm = RslRlDistillationDaggerAlignAlgorithmCfg(
    num_learning_epochs=2,
    learning_rate=1.0e-3,
    gradient_length=10,
    optimizer="adam",
    loss_type="mse",
    align_weight_depth=1.0,
    align_weight_privilege=1.0,
    live_ratio=0.5,
    replay_ratio=0.5,
    burn_in_steps=10,
    bptt_window=20,
)
```

第一版建议 `teacher_driving=False`、`intervention.enabled=False`，先验证 replay 和纯学生闭环收益。

---

## 九、关键实现顺序

### P0-A：可运行的标准 DAgger

1. 扩展 `RolloutStorage` 字段；
2. 新增 `DaggerReplayBuffer`；
3. 新增 `DistillationDaggerAlign`；
4. `DistillationRunner` 每轮选择 128 条轨迹写入 replay；
5. 固定 live/replay 各 50% 更新；
6. 修改 `train.py` 的 checkpoint 门控；
7. 保持学生网络、教师网络和导出不变；
8. 跑短程 smoke test。

### P0-B：指标和续训

1. 增加 live/replay 分项 loss；
2. 增加 action MAE；
3. 增加 replay size、priority、采样命中率；
4. 实现 replay state dict；
5. 保存单独 `dagger_replay.pt`；
6. 增加 checkpoint roundtrip 测试。

### P1：纯学生评估

1. 固定 eval env mask；
2. eval env 禁止教师接管；
3. eval env 数据不进入 replay；
4. 单独记录 reward、episode length、terrain level 和 action MAE；
5. 与当前约 `5.28` 基线比较。

### P2：困难轨迹优先级

1. 计算 action discrepancy；
2. 记录 terrain level；
3. 组成 trajectory priority；
4. 使用 priority + random 混合采样；
5. 记录优先级分布，防止采样坍缩。

### P3：安全 DAgger

1. 新增 intrusion controller；
2. 增加 `student_actions` 与 `teacher_drive_mask`；
3. 学生始终运行，教师接管时替换执行动作；
4. 记录干预率和恢复轨迹；
5. 确保 eval env 永不接管。

### P4：recurrent 优化

1. 每条 replay 保存 `initial_hidden_state`；
2. 序列级 burn-in；
3. 窗口化 BPTT；
4. done 截断；
5. 验证训练 hidden state 不污染 rollout hidden state。

---

## 十、测试计划

### 10.1 纯 Python 单元测试

| 测试 | 验证点 |
|------|--------|
| replay capacity | 超过容量时正确淘汰 |
| env sequence extraction | 选中的 env 轨迹、teacher action、done 完全一致 |
| hidden state roundtrip | 保存和恢复后 hidden state 数值不变 |
| done boundary | done 后的 hidden state 被清零 |
| priority sampling | priority 与 random 比例正确 |
| state dict roundtrip | replay 更新后保存/加载一致 |
| live/replay ratio | batch 组成符合配置 |
| checkpoint gate | `DistillationDaggerAlign` 必须触发教师加载 |

### 10.2 Isaac Sim smoke test

建议用小规模环境运行：

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU \
    --agent rsl_rl_distillation_cfg_entry_point \
    --headless --num_envs 32 --max_iterations 20
```

检查：

- 教师 encoder 权重已加载；
- rollout 能写入 replay；
- replay 采样序列长度正确；
- loss 有 live/replay 分项；
- hidden state 不污染下一轮 rollout；
- checkpoint 能保存和恢复；
- 教师关闭驱动时所有执行动作来自学生。

### 10.3 回归测试

- 原 `DistillationAlign` 不开启 DAgger 时行为不变；
- base 任务和 non-GRU 蒸馏配置不受影响；
- play/JIT/ONNX 导出继续使用学生 actor 路径；
- `teacher_driving` 旧配置向后兼容。

---

## 十一、风险与边界

### 11.1 多 GPU

第一版建议明确限制为单 GPU：

```text
WORLD_SIZE == 1
```

原因是：

- 每个 rank 的 replay 数据不同；
- 当前只有 rank 0 保存 checkpoint；
- 完整多 GPU replay 聚合需要额外跨进程通信；
- 每轮序列数据量已经很大。

若后续支持多 GPU，应分别设计：

- 每 rank 本地 replay；
- rank 0 汇总 priority；
- 分 rank replay checkpoint；
- 或周期性 all-gather 选中的轨迹 ID 与标签。

### 11.2 Checkpoint 体积

不要默认将 replay 写入每次 `model_*.pt`。建议采用：

- 轻量模型 checkpoint；
- 单独、低频的 replay checkpoint；
- 明确日志说明 replay 是否恢复。

### 11.3 旧策略数据

replay 太旧会导致目标分布偏离当前学生。第一版使用：

- 容量限制；
- policy iteration；
- recency 权重；
- 困难样本保留。

后续再考虑 off-policy 重要性权重。

### 11.4 教师错误

DAgger 会把教师错误也聚合进 replay。教师是能力上限，不能用 DAgger 自动修正教师缺陷。

### 11.5 训练成本

replay 会增加 CPU/GPU 数据搬运、教师 encoder 前向和额外更新。建议把以下量作为显式配置并记录：

- replay 轨迹数；
- 每条序列长度；
- live/replay ratio；
- burn-in 和 BPTT 长度；
- 每轮学习时间。

---

## 十二、验收标准

### 12.1 架构正确性

- 学生实际访问状态被跨迭代保存；
- teacher action 对应该学生状态；
- 序列跨 done 不传播 hidden state；
- replay 训练不污染环境采集 hidden state；
- `DistillationDaggerAlign` 自动加载教师 checkpoint；
- eval 模式无教师接管；
- 原 `DistillationAlign` 行为不变。

### 12.2 性能

与同一网络结构、同一随机种子下的 `DistillationAlign` 对比：

- 纯学生地形等级不低于约 `5.28`；
- level 4～5 的动作 MAE 下降；
- episode length 不明显下降；
- 训练无 NaN、无 hidden state shape error；
- replay 增长后 FPS 和显存保持在可接受范围。

### 12.3 可复现性

- 保存训练配置、replay 配置和 intervention 配置；
- 保存 replay checkpoint；
- 记录采样比例和 priority 分布；
- 固定 seed 时可复现 replay 采样顺序。

---

## 十三、最小可行改动集

如果只做一次最小实现，应控制为：

### 新增

```text
rsl_rl/storage/dagger_replay_buffer.py
rsl_rl/algorithms/distillation_dagger.py
source/isaaclab/test/rsl_rl/test_dagger_replay_buffer.py
source/isaaclab/test/rsl_rl/test_distillation_dagger.py
```

### 修改

```text
rsl_rl/storage/rollout_storage.py
rsl_rl/storage/__init__.py
rsl_rl/algorithms/__init__.py
rsl_rl/algorithms/distillation_align.py
rsl_rl/runners/distillation_runner.py
source/isaaclab_rl/isaaclab_rl/rsl_rl/distillation_cfg.py
source/isaaclab_tasks/.../go2/agents/rsl_rl_distillation_cfg_walk_mid360_depth_10hz_gru.py
scripts/reinforcement_learning/rsl_rl/train.py
```

### 暂时不改

```text
teacher network
student CNN / GRU
environment physics
sensor configuration
exporter
play
task registration
base distillation pipeline
```

---

## 十四、总结

真正 DAgger 的实现重点不在教师，也不在继续增加学生网络容量，而在于新增一个稳定的数据与训练中间层：

```text
学生闭环 rollout
  -> 教师逐状态标签
  -> 序列级 replay
  -> 困难轨迹优先采样
  -> live/replay 混合蒸馏
  -> 纯学生评估
```

第一版应只实现标准 DAgger 数据聚合，保持现有学生网络和 latent alignment 损失不变。安全教师接管、困难样本优先级和更长 BPTT 应在此基础上逐步增加。

最容易被忽略三个实现风险是：

1. 混合动作会丢失原始学生动作；
2. replay 训练会覆盖环境采集 hidden state；
3. 新增算法类不会被 `train.py` 自动加载教师 checkpoint。

以上三点必须在 P0 阶段解决，否则即使数据能够聚合，训练行为也可能在无报错情况下失真。
