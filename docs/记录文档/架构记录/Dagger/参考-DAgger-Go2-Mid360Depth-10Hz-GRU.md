# 参考：Go2-Mid360Depth-10Hz-GRU 的真正 DAgger 改进方案

> **日期**: 2026-12-04
> **适用任务**: `Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU`
> **改进范围**: Stage4 学生蒸馏
> **状态**: 方案设计，尚未实现
> **目标分支**: `codex/feat-go2-gru-dagger`
> **一句话结论**: 当前管线已经让学生和教师在相同状态上计算动作，但没有持续聚合学生自己访问过的状态；真正的 DAgger 应把每轮学生轨迹和教师标签保存为序列级数据集，在聚合状态分布上反复训练学生，并按需加入教师安全接管。

---

## 一、背景与当前结果

当前 GRU 蒸馏采用：

- 教师：`ActorCriticScan`，输入本体、局部高度扫描和 privileged 信息；
- 学生：Mid360 深度 CNN + GRU + 本体历史；
- 损失：教师动作 MSE + 两个 teacher latent 的 MSE；
- 学生控制频率：50 Hz；
- 深度更新频率：10 Hz；
- 最近一次完整日志中的学生地形等级：约 `5.28`；
- 教师地形等级：约 `5.51`。

这说明当前学生已经能够复现教师的大部分能力，但仍有约 `0.23` 的地形等级差距。主要问题已经不只是网络容量，而是训练状态分布和长期递归行为：

```text
教师训练分布       ≠ 学生实际访问分布
学生单步动作误差   → 闭环轨迹逐渐偏离
偏离后的状态       → 下一轮新 rollout 不再包含
```

仅使用学生当前 rollout 做行为克隆，会形成典型的 compounding error。DAgger 正是为解决这个问题设计的。

---

## 二、当前实现为什么还不是完整的 DAgger

### 2.1 已经具备的部分

`Distillation.act()` 同时计算：

- 学生动作，用于驱动环境；
- 教师动作，用于监督。

因此，为“学生访问状态提供教师标签”的基础接口已经存在。

`mixed_act()` 还会让全部环境跑一次学生前向，以保持 GRU hidden state 连续，只把其中一部分环境的实际执行动作替换成教师动作。

### 2.2 关键缺口

当前实现存在以下缺口：

| 缺口 | 当前行为 | 对 DAgger 的影响 |
|------|----------|------------------|
| 数据生命周期 | 每次 `update()` 后调用 `storage.clear()` | 只使用最近一次 rollout，历史学生状态没有聚合 |
| 教师驱动 | 每个 rollout 固定随机选择 15% 环境 | 近似混合行为克隆，不是按学生错误进行纠错 |
| 状态来源 | 85% 学生驱动，15% 教师驱动 | 完整数据分布被教师轨迹混合，不是纯 `d_pi` |
| 评估 | 训练指标可能包含教师驱动环境 | 不能直接代表纯学生闭环能力 |
| 递归数据 | 当前 rollout 内顺序训练，跨 update 不保留序列 | 无法在历史学生轨迹上做 recurrent DAgger |
| 样本权重 | 所有状态基本等权 | 困难地形、失稳和策略分歧状态没有优先利用 |

因此，当前方案更准确的描述是：

> 混合驱动 + 当前 rollout 行为克隆 + latent 对齐

而不是完整的 DAgger。

---

## 三、DAgger 的核心思想

设学生策略为 `pi_i`，教师策略为 `pi_T`，学生访问状态分布为 `d_pi_i`。

第 `i` 轮采集：

```text
s ~ d_pi_i
a_T = pi_T(s)
```

把新数据加入历史数据集：

```text
D_i = D_{i-1} ∪ {(s, pi_T(s)) | s ~ d_pi_i}
```

训练下一轮学生：

```text
pi_{i+1} = argmin_pi E_(s,a_T)~D_i [ w(s) * L(pi(s), a_T) ]
```

DAgger 的关键不是“教师偶尔执行动作”，而是：

1. 学生负责产生闭环轨迹；
2. 教师在学生访问过的状态上给标签；
3. 数据跨轮次聚合；
4. 学生重新拟合聚合状态分布。

这样可以持续覆盖学生未来会遇到的错误和非稳态状态。

---

## 四、DAgger 对本任务的直接优势

### 4.1 缓解闭环协变量偏移

行为克隆只见过教师轨迹附近的状态。学生一旦产生小误差，下一状态就会落到训练集之外。

DAgger 会把这些“学生自己走出来的状态”重新加入数据集，使训练分布逐步接近学生真实闭环分布。

### 4.2 让高难地形样本得到重复利用

高地形等级、接触临界和即将失稳的状态通常只占少量时间步。

序列级 replay 可以：

- 多次复用高价值轨迹；
- 对困难地形提高采样权重；
- 防止这些关键状态只出现一次就被清空。

### 4.3 更适合 GRU 的长期行为

GRU 的错误具有时间累积性：

```text
错误动作
  → 错误 hidden state
  → 后续多步动作继续偏离
```

训练学生真实轨迹上的连续序列，比只保存单个状态更符合 GRU 的部署行为。

### 4.4 可以加入教师救援轨迹

标准 DAgger 只要求教师给标签。安全 DAgger 可以进一步在学生接近失稳时让教师临时接管：

- 教师控制环境离开危险状态；
- 学生仍继续前向，以保持 hidden state 连续；
- 恢复后再交还学生控制；
- 整段恢复轨迹加入 replay。

这可以训练学生从错误状态中恢复，而不仅是避免进入错误状态。

### 4.5 与现有代码兼容

当前教师动作已经在 `act()` 和 `mixed_act()` 中计算，因此第一阶段不需要修改教师 PPO 或学生网络结构，主要改动集中在：

- runner 的 rollout 数据选择；
- 持久化 replay；
- 蒸馏算法采样；
- 配置和评估。

---

## 五、DAgger 的局限性

DAgger 不能突破教师能力上限。教师无法处理的陡峭阶梯，学生也无法通过 DAgger 自动学会。

其他风险包括：

- 聚合数据越来越多，旧策略数据可能降低当前样本效率；
- 学生早期失败轨迹过多，可能稀释有效监督；
- 固定动作误差阈值可能不适合所有动作维度和地形；
- 教师临时接管会让环境指标虚高，因此必须单独做纯学生评估；
- GRU replay 必须保存连续序列和初始 hidden state，不能逐帧随机打乱；
- 教师动作是确定性动作时，DAgger 主要纠正状态分布，不提供更丰富的探索信息。

因此建议先用标准 DAgger 验证状态聚合收益，再引入安全接管。

---

## 六、期望架构

```text
                         ┌──────────────────────┐
                         │ Student Policy π_i   │
                         │ Depth CNN + GRU      │
                         └──────────┬───────────┘
                                    │ action
                                    ▼
                         ┌──────────────────────┐
                         │ Environment Rollout  │
                         │ states s ~ d_π_i     │
                         └──────────┬───────────┘
                                    │ observations
                     ┌──────────────┴──────────────┐
                     ▼                             ▼
          ┌────────────────────┐        ┌────────────────────┐
          │ Teacher π_T(s)     │        │ Priority Selector  │
          │ label action a_T   │        │ terrain / error    │
          └─────────┬──────────┘        └─────────┬──────────┘
                    │                             │
                    └──────────────┬──────────────┘
                                   ▼
                      ┌──────────────────────────┐
                      │ Recurrent DAgger Replay  │
                      │ sequences + hidden state │
                      │   + teacher actions      │
                      └────────────┬─────────────┘
                                   │ mixed sampling
                                   ▼
                      ┌──────────────────────────┐
                      │ DistillationDaggerAlign  │
                      │ action + optional latent │
                      └────────────┬─────────────┘
                                   │ update
                                   ▼
                              Student π_i+1
```

### 6.1 Rollout Controller

负责：

- 默认使用纯学生策略驱动环境；
- 每步同时计算教师动作标签；
- 判断是否需要教师安全接管；
- 记录学生动作、教师动作、奖励、done 和 hidden state；
- 保证教师在接管时，学生仍完成前向计算。

### 6.2 Teacher Label Provider

复用现有 `policy.evaluate(obs)`：

- 对学生访问到的每个状态计算教师动作；
- 教师参数保持冻结；
- 若后续引入 teacher value，可作为困难样本权重或辅助目标。

### 6.3 Safety Intervention Controller

第一阶段不启用。第二阶段可采用带滞回的状态机：

```text
NORMAL:
    student drives
    if normalized_action_error > tau_hi or safety_risk:
        -> ASSISTED

ASSISTED:
    teacher drives for at least H steps
    student still runs forward
    if normalized_action_error < tau_lo for K steps:
        -> NORMAL
```

阈值建议从当前动作误差分布的高分位数开始，而不是直接使用固定物理单位。

### 6.4 Recurrent DAgger Replay

每条 replay 样本应按轨迹保存：

| 字段 | 形状或含义 | 用途 |
|------|------------|------|
| `observations` | `[T, ...]` 学生与教师观测组 | 学生前向、教师标签及辅助损失 |
| `teacher_actions` | `[T, 12]` | 行为克隆目标 |
| `student_actions` | `[T, 12]` | 优先级、教师/学生差异统计 |
| `dones` | `[T, 1]` | 截断 GRU hidden state |
| `initial_hidden_state` | 学生 GRU 初始状态 | 序列连续训练 |
| `terrain_level` | 标量或序列 | 困难样本筛选 |
| `priority` | 标量 | 优先采样 |
| `policy_iteration` | 标量 | 淘汰过旧数据或控制 recency |

### 6.5 DistillationDaggerAlign

建议新增独立算法类，不直接改变现有 `DistillationAlign`：

```python
class DistillationDaggerAlign(DistillationAlign):
    def update(self):
        # 1. 抽样当前 rollout 与历史 replay
        # 2. 对每条序列恢复 initial_hidden_state
        # 3. 执行无梯度 burn-in
        # 4. 在 BPTT 窗口上计算动作损失
        # 5. 可选计算 latent alignment
        # 6. 使用困难样本权重更新学生
```

基础损失：

```text
L_total = L_action
        + w_latent_depth * L_align_depth
        + w_latent_privilege * L_align_privilege
```

DAgger 第一阶段仍以动作损失为主。latent 对齐可以保留，但不应该替代教师动作监督。

### 6.6 Pure Student Evaluator

训练日志中必须单独记录：

- 纯学生驱动的地形等级；
- 纯学生 episode 长度和成功率；
- 按地形等级分组的动作 MAE；
- 学生与教师的轨迹分歧；
- 教师安全接管次数和持续时长。

教师接管比例越低，纯学生指标越可信。

---

## 七、数据聚合与采样策略

### 7.1 内存约束

当前每个学生状态约包含：

```text
本体历史 282
+ 深度图 5760
+ depth_image_age 1
+ 教师观测约 476
```

4096 个环境、120 步的完整 rollout 约需要十几 GB 内存，不能把每轮数据完整长期保存。

建议：

- 每轮只保留 128～256 条最有价值的环境轨迹；
- 深度图优先使用 FP16 存储；
- 动作、hidden state 和 priority 保持 FP32；
- 使用容量有限的 ring buffer；
- 每个训练 batch 只采部分序列，而不是展开全部环境。

### 7.2 优先级

轨迹优先级可以组合：

```text
priority =
    a * normalized_action_discrepancy
  + b * terrain_level
  + c * safety_risk
  + d * recency
```

建议采用“困难样本 + 随机样本”的混合采样：

- 50% 按 priority 采样；
- 50% 从整个 replay 随机采样。

这样可以同时覆盖困难状态和其他状态，避免策略只优化少数极端轨迹。

### 7.3 新旧数据平衡

DAgger 的目标分布随策略演化。可以设置：

- `recent_data_ratio`: 当前 rollout 保留比例；
- `policy_iteration`: 数据产生轮次；
- 指数衰减权重或 FIFO 淘汰；
- 保留少量早期高难样本，防止遗忘。

---

## 八、实现差距对照

| 模块 | 当前实现 | 期望实现 | 差距性质 |
|------|----------|----------|----------|
| 学生驱动 | 当前为 85% 学生 + 15% 教师固定混合 | 第一阶段纯学生驱动，教师只打标签 | 行为模式不一致 |
| 教师动作 | 已对当前状态计算 | 继续复用，不修改教师 | 基本具备 |
| 数据存储 | 当前 rollout 结束后清空 | 跨迭代持久化序列 replay | 核心缺失 |
| 数据采样 | 顺序遍历当前 rollout | live + replay 混合采样 | 核心缺失 |
| 教师干预 | 整个 rollout 固定 15% 环境 | 按状态误差和风险逐步接管 | 安全 DAgger 缺失 |
| 递归状态 | 当前 update 内连续 | 序列保存 `initial_hidden_state`、burn-in、BPTT | recurrent DAgger 缺失 |
| 困难样本 | 等权 | 地形、误差和风险加权 | 数据效率缺失 |
| 纯学生评估 | 未与混动训练指标分离 | 独立 pure-student 环境与日志 | 评估缺失 |
| 算法类 | `DistillationAlign` | 新增 `DistillationDaggerAlign` | 实现缺失 |
| 配置 | `teacher_driving_*` | 增加 `dagger_*` 完整配置 | 配置缺失 |
| 网络结构 | 深度 CNN + GRU + latent | 第一阶段保持不变 | 非首要改点 |

---

## 九、建议配置

第一阶段（标准 DAgger）建议先使用：

```python
dagger_enabled = True
dagger_teacher_driving = False
dagger_replay_capacity = 1024          # 轨迹数
dagger_keep_per_iter = 128             # 每轮保存轨迹数
dagger_recent_ratio = 0.5              # 当前 rollout 采样占比
dagger_priority_ratio = 0.5            # 优先采样占比
dagger_store_dtype = "float16"         # 深度图压缩存储
dagger_burn_in_steps = 10
dagger_policy_iteration_decay = 0.995
```

第二阶段再启用：

```python
dagger_intervention = True
dagger_intervention_error_quantile = 0.9
dagger_intervention_min_steps = 10
dagger_intervention_recovery_steps = 5
```

---

## 十、分阶段实施路线

### P0：标准 DAgger 数据聚合

目标：证明跨 rollout 聚合学生状态能够降低闭环误差。

- 新增序列级 replay buffer；
- 新增 `DistillationDaggerAlign`；
- 学生驱动环境，教师只提供动作标签；
- 每轮挑选部分轨迹加入 replay；
- 从 live rollout 和 replay 混合采样；
- 保持现有网络和 latent 对齐损失不变。

### P1：纯学生评估

目标：建立可信比较基线。

- 每隔固定迭代数运行纯学生评估；
- 禁止教师接管；
- 记录各 terrain level 的成功率和动作误差；
- 与现有 `5.28` 基线对比。

### P2：困难序列优先采样

目标：提高高难地形和失败恢复状态的利用率。

- 计算教师/学生动作差异；
- 记录 terrain level 和安全事件；
- 采用 priority + random 混合采样。

### P3：安全 DAgger 教师接管

目标：生成学生错误后的恢复轨迹。

- 按步计算教师干预 mask；
- 教师临时接管；
- 学生 hidden state 继续前向；
- 记录接管长度和恢复过程；
- 在纯学生评估中禁用接管。

### P4：Replay 上的 recurrent burn-in

目标：让 GRU 在历史学生轨迹上获得正确的时序上下文。

- 每条序列保存初始 hidden state；
- 每个训练序列先做无梯度 burn-in；
- 再使用 20～30 步 BPTT；
- 遇到 done 严格截断。

---

## 十一、验收指标

至少比较以下两组：

1. 当前 `DistillationAlign` 基线；
2. `DistillationDaggerAlign`，其余网络和超参数保持一致。

建议验收指标：

| 指标 | 目标 |
|------|------|
| 纯学生地形等级 | 不低于当前约 5.28，优先冲击 5.4+ |
| 教师学生动作 MAE | 聚合训练后持续下降 |
| 高地形等级动作误差 | 在 level 4～5 明显下降 |
| episode 长度 | 不低于当前约 960 步 |
| 失稳/接触终止率 | 不增加 |
| 教师接管率 | 安全 DAgger 下随训练下降 |
| 闭环轨迹分歧 | 相对教师轨迹持续减小 |
| 训练稳定性 | 多个 seed 下无显著崩溃或遗忘 |

不能只比较 latent MSE。latent 对齐只是辅助指标，最终目标是学生动作和闭环任务表现。

---

## 十二、预计改动文件

| 文件 | 改动 |
|------|------|
| `rsl_rl/storage/dagger_replay_buffer.py` | 新增序列级 replay、优先级、容量和 dtype 管理 |
| `rsl_rl/algorithms/distillation_dagger_align.py` | 新增 DAgger 蒸馏算法 |
| `rsl_rl/algorithms/distillation.py` | 抽出可复用的 rollout transition 和 hidden state 接口 |
| `rsl_rl/runners/distillation_runner.py` | 增加纯学生 rollout、replay 写入和按步教师干预 |
| `source/isaaclab_rl/isaaclab_rl/rsl_rl/distillation_cfg.py` | 增加 DAgger 配置类和字段 |
| `source/isaaclab_tasks/.../go2/agents/rsl_rl_distillation_cfg_walk_mid360_depth_10hz_gru.py` | 增加 GRU 专用 DAgger 配置 |
| `rsl_rl/modules/student_teacher_depth_image_recurrent.py` | 补充序列 hidden state 存取接口 |
| `source/isaaclab/test` 或新增 `rsl_rl/test` | 增加 replay、采样和 hidden state 单元测试 |

非 GRU 的 base 管线应保持默认关闭 DAgger，避免影响现有行为。

---

## 十三、结论

当前管线已经具备 DAgger 的两个基础条件：

- 学生可以闭环驱动环境；
- 教师可以对相同状态计算动作。

真正需要补充的是：

1. 跨迭代聚合学生访问状态；
2. 序列级保存不连续 rollout 之间的历史；
3. 对困难状态优先采样；
4. 用纯学生闭环指标评估；
5. 在标准 DAgger 稳定后，再加入教师安全接管。

最小可行实现应先完成“纯学生驱动 + 教师全量打标签 + 持久化序列 replay + 聚合数据更新”，这与当前架构兼容，也是验证 DAgger 是否真正有效的关键一步。

---

*关联文档：*

- `总结-Go2-Mid360Depth-10Hz-GRU-训练管线.md`
- `参考-Parkour-GRU方案训练改进.md`
- `参考-Parkour-深度特征提取训练.md`
- `阶段性复盘-Go2-Mid360Depth-10Hz-GRU-早期实现问题与后续修复.md`
