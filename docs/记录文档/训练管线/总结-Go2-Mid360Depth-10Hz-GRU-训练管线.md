# 总结：Go2-Mid360Depth-10Hz-GRU 训练管线现状

> **日期**: 2026-12-06；**更新**: 2026-12-15
> **范围**: Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU 环境当前的配置、底层架构与训练流程
> **状态**: v0.1.9 三阶段管线已跑通；Stage1/2 为教师 PPO，Stage3 为学生蒸馏。修复 USD 模型并完成后续训练管线修复后，GRU 学生地形等级已达到约 **5.5**。

---

## 一、任务注册与入口

`source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/__init__.py`：

| 任务 ID | 环境入口 | RL 入口 |
|---------|----------|---------|
| `Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU` | `Go2LocomotionSkillEnvCfg` | Stage1 教师 PPO |
| `Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-Stage2Teacher` | `Go2LocomotionSkillEnvCfg_Stage2Teacher` | Stage2 教师 PPO |
| `Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-Student` | `Go2LocomotionSkillEnvCfg_Stage3Student` | Stage3 学生蒸馏 |
| `Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-Play` | `Go2LocomotionSkillEnvCfg_Play` | Stage3 学生回放 |

脚本入口：`scripts/reinforcement_learning/rsl_rl/train.py`（教师用 `rsl_rl_cfg_entry_point`，学生用 `rsl_rl_distillation_cfg_entry_point`）、`play.py`（回放）。

---

## 二、环境配置

### 2.1 阶段划分（`stage` 参数，默认 `stage1`）

| 阶段 | 内容 | 备注 |
|------|------|------|
| Stage1 | 低速向前，修复版 Mid360 Go2 | 教师 PPO，与部署形态一致 |
| Stage2 | 全向移动，修复版 Mid360 Go2 | 教师 PPO，与 Stage3 学生形态一致 |
| Stage3 | 修复版 Mid360 Go2，深度图学生蒸馏 | 学生训练 |

Stage1/Stage2/Stage3 均使用 `UNITREE_GO2_MID360_CFG`。该配置指向修复后的
`User/Go2/Go2HeadMid360/go2_mid360.usd`：旧 L1 头部视觉与刚体已删除，
Mid360 和支架合并进 `base`，并采用质量中性替换策略。蒸馏和 DAgger 训练会
校验教师 checkpoint 元数据中的 `env_stage == "stage2"`。

阶段职责：

| 项目 | Stage1 | Stage2 | Stage3 |
|------|--------|--------|--------|
| 训练类型 | 教师 PPO | 教师 PPO | 学生蒸馏 |
| `push_jump` 脱困推力 | 启用 | 禁用 | 禁用 |
| `push_robot` 随机推力 | 启用 | 启用 | 启用 |
| 奖励配置 | 基础配置 | 基础配置 | 与 Stage2 相同 |
| 质量/COM 随机化 | 基础配置 | 基础配置 | 与 Stage2 相同 |
| Mid360 深度观测 | 无 | 无 | 有 |

Stage3 不再使用原三阶段方案中教师 Mid360 阶段的特殊奖励和负载随机化覆盖；
其环境奖励、事件和随机化直接沿用 Stage2，只增加学生蒸馏所需的
`proprioception_noised` 与 `mid360_depth` 观测。

### 2.2 观测组与维度

| 组 | 用途 | 维度 |
|----|------|------|
| `proprioception` | 教师 | 47×5 = 235 |
| `mapScans` | 教师 | 187（17×11 高度扫描） |
| `privileged` | 教师 | 18×3 = 54 |
| `proprioception_noised` | 学生 | 47×6 = 282，`flatten_history_dim=False` → `(B,6,47)` 帧主序 |
| `mid360_depth` | 学生 | 5760 深度像素 + 1 `depth_image_age` |

### 2.3 动作、地形、传感器

- 动作：12 关节位置（scale 0.125/0.25/0.25，clip ±5）；
- 地形：`SKILL_WALK_PLUS_TERRAINS_HARD_CFG`，`max_init_terrain_level=5`，课程学习；
- 传感器更新：IMU/接触 200Hz、高度扫描 50Hz、`head_mid360_scanner` 10Hz（Stage4，规则网格 5760 射线或 CSV 动态模式）；
- 关键配置：`proprioception_noised` 帧主序（组级 `history_length=6` + `flatten_history_dim=False`，保证取最新帧正确）；`depth_image_age` 已接入学生输入（10Hz/50Hz 时钟信号）。

---

## 三、教师训练管线（Stage1–3，PPO）

### 3.1 网络架构：`ActorCriticScan`（双编码器）

`rsl_rl/modules/actor_critic_scan.py`：

```
mapScans(187) ──► ScanEncoder ──► scan_latent(32)
privileged(54) ──► PrivilegeEncoder ──► privilege_latent(32)
proprio(235) + scan_latent(32) + privilege_latent(32) = 299 ──► actor MLP(512→256→128→12)
                                                            ──► critic MLP(512→256→128→1)
```

- 两个编码器随 PPO **端到端训练**，checkpoint 自带其权重；
- 支持对称性数据增强 + mirror loss（`go2_mid360_teacher_walk`），自适应 lr、`entropy_coef=0.01`。

### 3.2 配置参数

| 参数 | 值 |
|------|-----|
| `num_steps_per_env` | 32 |
| `max_iterations` | Stage1 6001 / Stage2 4001 / Stage3 6001 |
| actor/critic hidden | [512, 256, 128] |
| 编码器 latent | scan 32 / privilege 32（组：`mapScans` / `privileged`） |
| 归一化 | 关闭（输入已在 env 侧 scale/clip） |

### 3.3 教师 checkpoint 结构

`model_state_dict` 包含：`actor.*`、`critic.*`、`scan_encoder.encoder.*`、`privilege_encoder.encoder.*`、`std`。

---

## 四、学生蒸馏管线（Stage4）

### 4.1 学生网络架构

实现：`rsl_rl/modules/student_teacher_depth_image_recurrent.py`（`StudentTeacherDepthImageRecurrent`）。
学生每个控制步的前向流程如下（维度均以当前配置实测）：

```text
mid360_depth [B, 5761]
  = depth_scan(32×180 = 5760) + depth_image_age(1)
  │
  ├─ 前 5760 维 ─► reshape [B, 1, 32, 180]
  │                 └─► StudentDepthCNN（水平循环卷积 1→16→32→64，k=5，
  │                     AdaptiveAvgPool → 64，Linear 64→32）
  │                     ─► depth_cnn_latent [B, 32]
  │
  └─ 第 5761 维 = depth_image_age（10Hz 深度帧年龄，max_age=5，scale=5）

proprioception_noised [B, 6, 47]（帧主序，旧帧→新帧）
  └─ 按时间主序展平 ─► prop_all [B, 282]（282 = 6 × 47）
       ├─ 尾部 47 维 ─► prop_latest [B, 47]（最新帧）
       └─ 全量 282 维 ─► student_obs_normalizer（当前关闭）后送 actor

GRU 分支：
  [prop_latest(47), depth_image_age(1), depth_cnn_latent(32)] = 80
    ─► gru_input_mlp：Linear 80→128 → ELU → Linear 128→64 ─► [B, 64]
    ─► memory_s / GRU(input=64, hidden=256, layers=1) ─► [B, 256]
    ─► gru_output_mlp：Linear 256→128 → ELU → Linear 128→64 ─► [B, 64]
    ─► 按通道切分 ─► depth_latent [B, 32] + privilege_latent [B, 32]

动作头：
  [prop_all(282), depth_latent(32), privilege_latent(32)] = 346
    ─► student MLP：346→512→256→128→12 ─► action_mean [B, 12]
    ─► std [B, 12]（scalar，init 0.05）
```

`282` 的来源是 6 帧本体历史，每帧 47 维（`proprioception_noised` 观测项）：

| 观测项 | 维度 | 说明 |
|---|---:|---|
| `phase`（sin/cos） | 2 | 步态周期相位，周期 0.7 s |
| `velocity_commands` | 3 | vx / vy / ωz |
| `imu_ang_vel` | 3 | 机身角速度 |
| `projected_gravity` | 3 | 投影重力 |
| `joint_pos_rel` | 12 | 12 个关节的相对位置 |
| `joint_vel_rel` | 12 | 12 个关节速度 |
| `actions` | 12 | 上一步动作 |
| **每帧合计** | **47** | **6 × 47 = 282** |

关键点：

- `prop_latest` 从帧主序组 `(B, 6, 47)` 按时间主序展平后取尾部 47 维，**最新帧提取正确**；
  观测组必须设置 `flatten_history_dim=False`，否则默认的 term-major 展平会让尾部切片不再是
  同一帧的所有观测项。
- `num_student_basic_obs`（282）与 `proprio_per_frame`（47）由 `obs.shape` 自动推断
  （`282 // 6`），不是硬编码常量；硬编码的只有 `history_length=6` 这一处断言。
- `depth_aux_dim` 也是自动推断的：`depth 观测总维数 − 32×180×1 = 1`，即只有
  `depth_image_age`；以后若在深度组追加辅助通道，GRU 输入宽度会同步变化。
- GRU 输出 64 维后**显式切分**为两个 32 维嵌入：`depth_latent`（对齐教师 `scan_latent`）
  与 `privilege_latent`（对齐教师 `privilege_latent`）。
- `student_obs_normalizer` 只作用于送入 actor 的 `prop_all`；GRU 输入分支使用的是原始
  `prop_latest`（当前 `student_obs_normalization=False`，实际为 `Identity`）。
- GRU 隐藏状态跨控制步保留，环境 `done` 时由 `reset(dones)` 置零；训练时按
  `gradient_length=10` 做截断 BPTT。
- `StudentDepthCNN` 的三层卷积都用水平循环 padding（左右各拼 2 列），保证 360° 方位角
  首尾相接；垂直方向由 `padding=(2, 0)` 零填充。

学生侧参数量（当前配置实例化后 `torch.numel` 实测）：

| 模块 | 结构 | 参数量 |
|---|---|---:|
| `depth_cnn` | Conv 1→16→32→64（k=5）+ AdaptiveAvgPool + Linear 64→32 | 66,592 |
| `gru_input_mlp` | 80→128→64 | 18,624 |
| `memory_s` | GRU 64→256，1 层 | 247,296 |
| `gru_output_mlp` | 256→128→64 | 41,152 |
| `student` | 346→512→256→128→12 | 343,436 |
| `std` | 12 维动作噪声 | 12 |
| **可训练合计** | 学生路径 + `std` | **717,112** |
| 冻结教师 | ScanEncoder + PrivilegeEncoder + MLP(299→12) | 349,996 |
| **模型总计** | | **1,067,108** |

### 4.2 教师镜像与冻结

- 教师侧镜像：`teacher_scan_encoder` + `teacher_privilege_encoder` + teacher MLP（输入 299）；
- `evaluate()` 按 `[proprio, scan_latent, privilege_latent]` 拼接后推理；
- 教师 MLP 与两个编码器构造时即冻结（`requires_grad=False`），蒸馏全程不更新；
- checkpoint 加载：`actor.*`→teacher MLP、`scan_encoder.*`→teacher_scan_encoder、`privilege_encoder.*`→teacher_privilege_encoder（缺失时告警，不崩溃）。

### 4.3 蒸馏算法与损失：`DistillationAlign`

`rsl_rl/algorithms/distillation_align.py`（继承原 `Distillation`，新文件，原管线不受影响）：

```
total_loss = behavior_loss
           + w_depth · MSE(student_depth_latent,   teacher_scan_latent.detach())
           + w_priv  · MSE(student_privilege_latent, teacher_privilege_latent.detach())
```

- 教师 latent 在 `no_grad` 下计算，梯度只流向学生；
- 日志输出 `behavior` / `align_depth` / `align_privilege` 三个分量。

### 4.4 配置参数（`rsl_rl_distillation_cfg_walk_mid360_depth_10hz_gru.py`）

| 参数 | 值 |
|------|-----|
| `num_steps_per_env` | 120（对齐 Parkour，覆盖 12 个 10Hz 深度更新周期） |
| `max_iterations` | 8001 |
| `gradient_length` | 10（BPTT） |
| `num_learning_epochs` / lr | 2 / 1e-3 |
| `align_weight_depth` / `align_weight_privilege` | 1.0 / 1.0 |
| `teacher_driving` | False（全部学生驱动） |
| rnn | gru，hidden 256，1 层，`teacher_recurrent=False` |

---

## 五、训练流程（端到端）

```
Stage1（修复版 Mid360 Go2，低速前进 PPO）
   │
Stage2（修复版 Mid360 Go2，全向移动 PPO，ActorCriticScan）
   │ Stage2 teacher checkpoint
   ▼
Stage3（修复版 Mid360 Go2，DistillationAlign 学生蒸馏）
   ├─ 加载教师 checkpoint（冻结 MLP + 双编码器）
   ├─ 每轮：学生 GRU 前向 → BC + 双 latent 对齐损失 → BPTT（gradient_length=10）
   └─ 产出学生策略（深度 CNN + GRU + 双嵌入 + 学生 MLP）
```

启动命令：

```bash
# Stage1 教师
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU \
    --agent rsl_rl_cfg_entry_point --headless --num_envs 4096

# Stage2 教师（从 Stage1 checkpoint resume）
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-Stage2Teacher \
    --resume --load_run "<stage1_run>" --checkpoint "<stage1_model>" \
    --headless --num_envs 1024

# Stage3 学生（--load_run/--checkpoint 指向 Stage2 teacher）
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-Student \
    --agent rsl_rl_distillation_cfg_entry_point \
    --load_run "<stage2_run>" --checkpoint "<stage2_model>" \
    --headless --num_envs 1024
```

---

## 六、涉及文件清单

| 文件 | 作用 |
|------|------|
| `.../go2/go2_loco_skill_walk_mid360_depth_10hz_gru_cfg.py` | GRU 环境配置（阶段/观测/传感器/奖励） |
| `.../go2/agents/rsl_rl_ppo_cfg_walk_mid360_depth_10hz_gru.py` | 教师 PPO 配置（ActorCriticScan） |
| `.../go2/agents/rsl_rl_distillation_cfg_walk_mid360_depth_10hz_gru.py` | 学生蒸馏配置（DistillationAlign） |
| `.../go2/__init__.py` | 任务注册 |
| `source/isaaclab_rl/isaaclab_rl/rsl_rl/rl_cfg.py` | `RslRlPpoActorCriticScanCfg` |
| `source/isaaclab_rl/isaaclab_rl/rsl_rl/distillation_cfg.py` | 蒸馏策略/算法配置类（`...RecurrentCfg`、`RslRlDistillationAlignAlgorithmCfg`） |
| `rsl_rl/modules/actor_critic_scan.py` | 教师双编码器 Actor-Critic |
| `rsl_rl/modules/student_teacher_depth_image_recurrent.py` | 学生-教师蒸馏模块（GRU 双嵌入） |
| `rsl_rl/networks/scan_encoder.py` | 教师 scan 编码器 |
| `rsl_rl/networks/teacher_encoders.py` | 教师 privilege 编码器（纯编码器版） |
| `rsl_rl/networks/student_depth_cnn.py`、`memory.py` | 学生 CNN / GRU 记忆模块 |
| `rsl_rl/algorithms/distillation.py`、`distillation_align.py` | 原蒸馏算法 / 对齐蒸馏算法 |
| `rsl_rl/runners/distillation_runner.py`、`storage/rollout_storage.py` | 蒸馏 runner / rollout 存储 |
| `.../mdp/symmetry/go2_mid360_teacher_walk.py`、`go2_skill_walk.py` | 教师左右对称增强（term 主序） |
| `scripts/reinforcement_learning/rsl_rl/train.py` | 训练入口（含 `--verify_obs_layout` 探针、`DistillationAlign` 加载门控） |

---

## 七、已实施的关键修复与演进时间线

1. **观测历史拼接 bug 修复**：`flatten_history_dim=False` 帧主序 + 时间主序展平，最新本体帧提取正确（详见 `Go2训练总结/重要经验-IsaacLab-观测历史拼接.md`）；
2. **`depth_image_age` 接入**：10Hz/50Hz 帧龄时钟信号进入学生输入（base 与 GRU 两模块）；
3. **`gradient_length` 1 → 10**：GRU 获得 BPTT 时序梯度；
4. **删除 AE 预训练**：`scripts/tools/encoder_pretrain/` 移除，改为教师 PPO 端到端训练编码器；
5. **教师双编码器**：`ActorCriticScan`（scan 187→32 + privilege 54→32，actor 输入 299）；
6. **学生双嵌入**：GRU 输出 depth_latent + privilege_latent（学生 MLP 输入 346）；
7. **显式特征对齐蒸馏**：`DistillationAlign`（BC + 加权 latent 对齐），yaw 辅助任务未纳入（无相关适配设定）；
8. **对称增强 term 主序修复**：`go2_mid360_teacher_walk.py`/`go2_skill_walk.py` 的 proprio/privileged 变换从"帧主序 view"改为 term 主序扁平索引操作；经 `--verify_obs_layout` 实测确认环境为 term 主序，`SYMMETRY_DEBUG_PRINT` 运行时逐项验证 **ALL OK**；
9. **调试工具**：`train.py --verify_obs_layout`（布局探针：观测组配置/维度 + 全量数值 + 经验判定）；对称函数 `SYMMETRY_DEBUG_PRINT=1`（通用环境变量，打印观测组配置与维度、orig/mirr 全量数值、逐项 OK/FAIL）；
10. **蒸馏加载门控修复**：`train.py`/`train_attention.py` 的 checkpoint 加载条件扩展为 `("Distillation", "DistillationAlign")`，修复 `DistillationAlign` 启动时不加载教师 checkpoint 的阻断问题。

---

## 八、当前可调参数与待办

- **对齐权重**：`align_weight_depth` / `align_weight_privilege`（当前 1.0/1.0），可按 loss 分量调；
- **`teacher_driving`**：可选开启（约 2500 iter 前教师驱动，DAgger 风格）；
- **yaw 预测头**：未实现（如需可后续补充环境 yaw 真值观测）；
- **对齐损失量级监控**：`align_depth`/`align_privilege`（32 维未归一化 latent MSE）与 `behavior`（12 维 action MSE）量级可能差异大，首轮观察三分量曲线，必要时调 `align_weight_*`；
- **GRU 隐状态初始化（已知局限）**：`Distillation.update()` 每 epoch 从上一 update 末尾的 hidden state 续起（首个 update 从零开始），非严格 rollout 序列对齐；`gradient_length=10` 下影响有限；
- **学生续训**：`load_state_dict` 的 student 分支为 `strict=True`，续训时保持配置一致，中途改配置会导致加载失败；
- **部署前验证**：GRU 学生策略的 JIT/ONNX 导出支持需确认（`play.py` 已正确重置 done 环境 hidden state）；
- **已知噪声源**：深度图含机器人自身肢体/负载自遮挡像素，CNN 需自行忽略；当前 `dropout_prob=0.0`，如需传感器鲁棒性可酌情开 0.05；
- **验证**：Stage1–3 与对齐蒸馏已完成训练；修复 USD 和管线后 GRU 学生达到约 5.5。后续仍建议按相同评测协议与 base 学生、教师做正式对照；
- **checkpoint 兼容性**：新教师/学生结构与旧版不兼容，旧 GRU checkpoint 无法复用；base 环境管线不受影响。

---

*关联文档：`Go2参考改进/参考-Parkour-GRU方案训练改进.md`、`Go2参考改进/参考-Parkour-深度特征提取训练.md`、`Go2训练总结/阶段性复盘-Go2-Mid360Depth-10Hz-GRU-早期实现问题与后续修复.md`*
