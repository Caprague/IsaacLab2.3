# 总结：Go2-Attention-Mid360Depth-10Hz 训练管线现状

> **日期**: 2026-12-13；**v0.2.0 更新**: 2026-12-14；**文档修订**: 2026-12-15
> **范围**: `Go2-Loco-Attention-Walk-Mid360Depth-10Hz` 独立管线的配置、网络架构与训练流程
> **状态**: v0.2.0 Stage4 已改为直接深度 token 的 JEPA 式对齐；移除显式高程补全和
> teacher-grid 切换。Stage1/2/3 仍使用 `ActorCriticAttention` 教师结构。

## v0.2.0 Stage4 当前设计

```text
mid360_depth [B,5761] = range image(5760) + depth_age(1)
  -> DepthTokenEncoder
  -> observed tokens [B,187,64]

state_embedding [B,64]
+ previous action [B,12]
+ depth age [B,1]
  -> TerrainTokenPredictor
  -> 50Hz predicted tokens [B,187,64]

predicted tokens + state_embedding
  -> SlotMiTAEncoder
  -> map_embedding [B,64]

[state_embedding, map_embedding] -> actor
```

训练损失保留 PPO、动作蒸馏、state alignment 和 map embedding alignment，并新增：

```text
terrain_token_alignment =
    mean_valid(1 - cosine(predicted_tokens, teacher_tokens.detach()))
```

教师 `mapScans` token 只作为冻结的 JEPA 目标，不进入学生策略路径。Stage4 从第一次
更新开始即可端到端训练 depth encoder、token predictor、SlotMiTA 和 actor。

> v0.1.9 的显式高程补全实现已从 Stage4 路径移除；历史设计与改造过程见
> [attention_mid360 改造日志](../../更新日志/attention_mid360_改造日志.md)。

---

## 一、任务注册与入口

任务注册位于：

```text
source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/__init__.py
```

| 任务 ID | 环境入口 | RL 入口 |
|---------|----------|---------|
| `Go2-Loco-Attention-Walk-Mid360Depth-10Hz-Stage1Teacher` | `Go2AttentionMid360EnvCfg_Stage1Teacher` | 教师 PPO |
| `Go2-Loco-Attention-Walk-Mid360Depth-10Hz-Stage2Teacher` | `Go2AttentionMid360EnvCfg_Stage2Teacher` | 教师 PPO |
| `Go2-Loco-Attention-Walk-Mid360Depth-10Hz-Stage3Teacher` | `Go2AttentionMid360EnvCfg_Stage3Teacher` | 教师 PPO |
| `Go2-Loco-Attention-Walk-Mid360Depth-10Hz-Stage3Teacher-Play` | `Go2AttentionMid360EnvCfg_Stage3TeacherPlay` | Stage3 教师回放 |
| `Go2-Loco-Attention-Walk-Mid360Depth-10Hz-Stage4Student` | `Go2AttentionMid360EnvCfg_Stage4Student` | Stage4 学生蒸馏 |
| `Go2-Loco-Attention-Walk-Mid360Depth-10Hz-Play` | `Go2AttentionMid360EnvCfg_Play` | Stage4 学生回放 |

脚本入口：

- 教师 PPO：`scripts/reinforcement_learning/rsl_rl/train_attention_mid360.py + rsl_rl_cfg_entry_point`
- Stage4 学生：`scripts/reinforcement_learning/rsl_rl/train_attention_mid360.py + rsl_rl_distillation_cfg_entry_point`
- 回放：`scripts/reinforcement_learning/rsl_rl/play_attention_mid360.py`

训练脚本在 AppLauncher 启动前后都会把仓库根目录置入 `sys.path`，并清理 Isaac Sim
site-packages 中可能被预导入的 `rsl_rl` 模块缓存，保证加载仓库内模块。

---

## 二、环境配置

### 2.1 阶段划分

环境类为 `Go2AttentionMid360EnvCfg`，通过 `stage` 参数区分四个阶段。

当前教师阶段全部使用无噪声观测，只有 Stage4 学生使用带噪声的本体和 Mid360
雷达观测。训练配置的奖励、事件、命令和观测参数已经尽可能向旧 Attention Walk
靠齐，仅机器人模型保持 Mid360 形态。

| 阶段 | 继承旧阶段 | 地形 | 命令 | 角色 |
|------|-----------|------|------|------|
| Stage1 | 旧 stage1 | S1 地形 | 低速前向 | 教师 PPO |
| Stage2 | 旧 stage2-1 | S2 地形 | 低速前向 | 教师 PPO |
| Stage3 | 旧 stage2-2 | S2 地形 | 全向运动 | 教师 PPO |
| Stage4 | 新增 | 沿用 Stage3 | 沿用 Stage3 | 学生蒸馏 |

阶段差异：

| 项目 | Stage1 | Stage2 | Stage3 | Stage4 |
|------|--------|--------|--------|--------|
| 训练类型 | 教师 PPO | 教师 PPO | 教师 PPO | 学生蒸馏 |
| 地形 | `ATTENTION_WALK_TERRAINS_S1_CFG` | `ATTENTION_WALK_TERRAINS_S2_CFG` | `ATTENTION_WALK_TERRAINS_S2_CFG` | `ATTENTION_WALK_TERRAINS_S2_CFG` |
| 线速度 x | `0.5–1.0` | `0.5–1.0` | `[-1,1]` | `[-1,1]` |
| 线速度 y | `[-0.3,0.3]` | `[-0.3,0.3]` | `[-1,1]` | `[-1,1]` |
| 教师观测 corruption | 关闭 | 关闭 | 关闭 | 关闭 |
| 学生观测噪声 | 无 | 无 | 无 | 开启 |
| `push_jump` | 启用 | 启用 | 关闭 | 关闭 |
| 域随机化 | 窄 | 宽 | 宽 | 宽 |
| Mid360 深度图 | 无 | 无 | 无 | 有 |

所有阶段机器人均为 `UNITREE_GO2_MID360_CFG`，指向修复版
`User/Go2/Go2HeadMid360/go2_mid360.usd`，不携带 Orin NX。其 Mid360 总成质量与
质心已并入 base，并保持与标准 Go2 一致；碰撞范围仅比原 L1 稍大。

### 2.2 观测组与维度

教师观测：

| 组 | 用途 | 维度 |
|----|------|------|
| `proprioception` | 教师本体历史 | `45×3 = 135` |
| `mapScans` | 教师 3D 高程 token | `17×11×3 = 561` |
| `mapScansCritic` | 教师 Critic 高度图 | `187` |
| `privileged` | 教师特权状态历史 | `15×3 = 45` |

教师 Actor 观测组：`proprioception + mapScans`。
教师 Critic 观测组：`proprioception + mapScansCritic + privileged`。

Stage4 学生观测：

| 组 | 用途 | 维度 |
|----|------|------|
| `proprioception_noised` | 带噪本体历史 | `45×10 = 450`，帧主序 `[B,10,45]` |
| `mid360_depth` | 结构化 range image + frame age | `[B, 5761]` |

Stage4 学生 Actor 使用 `proprioception_noised + mid360_depth`。
Stage4 学生 Critic 保持特权 MLP，观测组与教师 Critic 相同。

### 2.3 动作、地形与传感器

- 动作：12 维关节位置目标，scale `0.125/0.25/0.25`，目标裁剪 `±5 rad`。
- 地形：Stage1 使用 S1 地形，Stage2/3/4 使用 S2 地形；课程学习开启，
  `max_init_terrain_level=5`。
- 物理/控制频率：物理 200 Hz，策略 50 Hz。
- 接触、IMU：200 Hz；高度扫描和足端检测：50 Hz。
- 教师地图：`base_map_scanner` 恢复为机器人中心布局，
  `1.6 m × 1.0 m`、分辨率 `0.1 m`、`x ∈ [-0.8, 0.8]`、`y ∈ [-0.5, 0.5]`。
- Stage4 `head_mid360_scanner`：`RayCasterLidarCfg + Mid360GridPatternCfg`，
  `180×32=5760` 条静态网格射线，10 Hz 更新；输入直接使用 `ray_hits_b` 和
  `ray_hits_mask` 重组为结构化深度图；`mesh_prim_paths` 同时包含地面、
  机器人腿连杆（thigh/calf/foot）和头部 Mid360 组件，使深度图包含真实部署
  环境的身体自遮挡点。`update_mesh_ids=False`：腿连杆仍参与射线检测，但
  v0.2.0 移除 body-label 观测后不再需要逐射线的 `ray_mesh_ids` 缓冲。

---

## 三、教师网络

### 3.1 `ActorCriticAttention`

文件：`rsl_rl/modules/actor_critic_attention.py`。

教师恢复为旧 Attention Walk 的简单结构：

```text
proprioception(135) ──► 取最新帧 45 维
                       ├─ BasicLinear(45→64) ──► state_embedding(64)
                       └─ 全量历史 135 保留给 actor

mapScans(561) ──► reshape [B,11,17,3]
                 ├─ z 通道 ──► ScanCNNEncoder(d=64, keep_d=3)
                 ├─ 与原始 xyz 拼接 ──► [B,187,64]
                 └─ MHA(Q=state_embedding, K/V=terrain tokens)
                        └─► map_embedding [B,64]

actor input = [proprioception_history(135), map_embedding(64)] = 199
            → actor MLP[512,256,128] → 12 动作

critic = MLP[512,256,128](proprioception + mapScansCritic + privileged) → value
```

教师不再使用 SlotMiTA、TerrainLocalEncoder 或 LSIO。教师 Actor 只观察本体和
地图；Critic 观察额外特权状态。

> 图 1：教师 `ActorCriticAttention`（Stage1–3）。actor 312,633 + critic 352,769 +
> std 12 = **665,414 参数**；地形 token 由 `ScanCNNEncoder(z) + xyz` 直接构成。

```mermaid
flowchart TD
  subgraph IN1["教师输入"]
    A["proprioception 135<br/>45×3 帧展平"]
    C["mapScans 561<br/>17×11×3，50Hz 特权高度图"]
    P["critic：proprioception +<br/>mapScansCritic 187 + privileged 45"]
  end
  A --> B["取最新帧 45"]
  B --> S["BasicLinear 45→64<br/>2,944"]
  S --> SQ["state_embedding 64"]
  C --> D["reshape 11×17×3"]
  D --> E["ScanCNNEncoder<br/>z→61 通道，24,877"]
  D --> F["原始 xyz 3 通道"]
  E --> T["terrain tokens 187×64"]
  F --> T
  SQ --> M["MHA 8 heads<br/>Q=state，K/V=tokens，16,640"]
  T --> M
  M --> G["map_embedding 64"]
  A --> H["concat 135 + 64 = 199"]
  G --> H
  H --> I["actor MLP 512→256→128<br/>268,172"]
  I --> O["action mean 12 + std 12"]
  P --> Q["critic MLP 512→256→128<br/>352,769"]
  Q --> V["value 1"]
  subgraph EX["导出给 Stage4 的冻结目标"]
    XA["teacher action"]
    XS["teacher state 64"]
    XM["teacher map 64"]
    XT["teacher terrain tokens 187×64"]
  end
  O -.-> XA
  SQ -.-> XS
  G -.-> XM
  T -.-> XT
```

### 3.2 教师 PPO 参数

- `num_steps_per_env=24`
- Stage1 `max_iterations=7001`；Stage2/3 `max_iterations=14001`
- 5 epochs × 8 mini-batches
- 初始学习率 `1e-5`，自适应 KL 调度
- γ=0.99，λ=0.95，clip=0.2，entropy=0.005
- 左右镜像数据增强启用，mirror loss 关闭
- 教师观测在 Stage1/2/3 均关闭 corruption

Stage1 关闭 `base_acc_l2`、`flat_orientation_l2`、`ang_vel_y_l2` 三项后效惩罚；
Stage2/3 保留。该设置与旧 Attention Walk 的 Stage1/2/3 配置一致。

---

## 四、Stage4 学生网络

### 4.1 `StudentAttentionAME2`

文件：`rsl_rl/modules/student_attention_mid360.py`。

```text
proprioception_noised [B,10,45] ──► LSIOEncoder
                                     ├─ cmd(3, 最近帧)
                                     ├─ long: Conv1d(42→16,k5) over 10 帧 → 64
                                     ├─ short: 最近 3 帧 → 60
                                     └─ MLP[256,128] → state_embedding(64)

mid360_depth [B,5761] = 32×180 单通道 range image(5760) + depth_age(1)
  ──► DepthTokenEncoder（循环卷积 1→16→32→64 + AdaptiveAvgPool 11×17）
  ──► observed depth tokens [B,187,64]

state_embedding(64) + previous_action(12) + depth_age(1)
  ──► TerrainTokenPredictor（MLP 77→128→128，3×64 调制 + 2×Conv3x3 残差）
  ──► 50Hz predicted terrain tokens [B,187,64]

predicted tokens + state_embedding
  ──► SlotMiTAEncoder（8 slots / 8 heads / top-k=8 / 1 layer）
  ──► map_embedding(64)

student action = actor MLP[512,256,128]([state_embedding, map_embedding] = 128) → [B,12]
student critic = critic MLP[512,256,128](特权观测 367) → [B,1]
```

学生内部持有冻结的旧 `ActorCriticAttention` 教师副本（665,414 参数），用于提供
动作、state embedding、map embedding、terrain tokens 四类对齐目标。

> 图 2：Stage4 学生 `StudentAttentionAME2`。部署 actor 路径（LSIO + DepthTokenEncoder +
> Predictor + SlotMiTA + actor + std）共 **567,372 参数**；连同冻结教师与学生 critic
> 的总参数为 **1,585,555**，其中 Stage4 可训练 **920,141**。

```mermaid
flowchart TD
  subgraph IN2["学生输入（部署可用，无特权信息）"]
    A2["proprioception_noised 45×10"]
    C2["mid360_depth 5761<br/>32×180 range + depth_age"]
    P2["critic 特权观测 367"]
  end
  A2 --> LS["LSIOEncoder 91,124<br/>cmd + long Conv1d + short MLP"]
  LS --> S2["state_embedding 64"]
  C2 --> DT["DepthTokenEncoder 64,512<br/>cyclic Conv 1→16→32→64"]
  DT --> T0["depth tokens 187×64"]
  S2 --> TP["TerrainTokenPredictor 125,120<br/>state + action + age 条件"]
  T0 --> TP
  TP --> T1["predicted tokens 187×64<br/>@50Hz"]
  T1 --> MTA["SlotMiTAEncoder 54,784<br/>8 slots / 8 heads / top-k 8"]
  S2 --> MTA
  MTA --> G2["map_embedding 64"]
  S2 --> F2["concat 128"]
  G2 --> F2
  F2 --> H2["student actor 231,820<br/>512→256→128"]
  H2 --> O2["action mean 12 + std"]
  P2 --> Q2["student critic 352,769<br/>512→256→128"]
  Q2 --> R2["value 1"]
  subgraph TG["冻结教师 ActorCriticAttention（665,414）"]
    TCH["teacher forward"]
    TA["teacher action"]
    TS["teacher state 64"]
    TE["teacher map 64"]
    TT["teacher terrain tokens 187×64"]
    TCH --> TA
    TCH --> TS
    TCH --> TE
    TCH --> TT
  end
  O2 --> L1["λa·MSE(action)"]
  S2 --> L2["λs·MSE(state)"]
  G2 --> L3["λm·MSE(map)"]
  T1 --> L4["λt·(1 - cos(tokens))<br/>仅在深度支撑掩码内"]
  TA --> L1
  TS --> L2
  TE --> L3
  TT --> L4
```

### 4.2 深度 token 编码与 50Hz 预测

文件：`rsl_rl/networks/depth_token_encoder.py`、`rsl_rl/networks/terrain_token_predictor.py`。

`DepthTokenEncoder` 与已跑通的 GRU 管线 `StudentDepthCNN` 使用同一套深度输入与
卷积骨干，但保留空间特征图而不做全局池化：

- 输入是单通道 `32×180` log-range 图（`mid360_grid_depth_image`，与 GRU 管线同源），
  `depth_image_age` 作为独立标量拼在观测尾部；
- 宽度方向手工 `cat` 首尾两列实现 360° 循环卷积，高度方向零填充；
- `Conv2d(1→16,k5,s1) → Conv2d(16→32,k5,s2) → Conv2d(32→64,k5,s2)`；
- `AdaptiveAvgPool2d(11,17)` 后展平为 `[B,187,64]` token；
- 用 `adaptive_max_pool2d(depth>0)` 生成逐 token 支撑掩码，供 SlotMiTA 的
  masked attention 使用。

`TerrainTokenPredictor` 把 10 Hz 深度 token 提升为 50 Hz 状态条件 token：

- 条件分支 `[state_embedding(64), previous_action(12), depth_age(1)] → MLP(77→128→128)`；
- `Linear(128→192)` 输出逐通道 `scale / bias / gate`；
- token 网格上做 `Conv3x3(64→64)+ELU+Conv3x3(64→64)` 残差；
- `token + sigmoid(gate) · (1+tanh(scale)) · residual + bias`，`modulation` 零初始化，
  因此训练起点是恒等映射：先学"保留深度特征"，再逐步注入状态修正。

当前实现每个控制步都会重跑一次深度 CNN（环境以 10 Hz 更新 range image，中间帧
复用同一张深度图），`depth_image_age` 用于告诉 predictor 当前帧有多旧，不承担
跳帧门控。

> v0.1.9 的 `Mid360ElevationCompletion` 显式高程补全、置信度/body-mask 监督和
> teacher-grid 课程已整体移除，代码文件保留但不再被 Stage4 引用。

### 4.3 学生 SlotMiTA 统一注意力融合

文件：`rsl_rl/networks/slot_mita_encoder.py`。

学生重新使用 `SlotMiTAEncoder`。输入为 187 个深度/预测 token（`[B,187,64]`）与
`state_embedding(64)`；Slot Encoder 从状态编码生成 state-conditioned landmark
查询，随后按标准 MiTA 流程输出 map_embedding：

```text
shared landmarks：对全部 terrain token 做 masked attention，得到共享 K/V
local experts：每个 landmark 选择 top-k 地形 token
state query：路由到少量 local experts
final：拼接 [shared K/V, local K/V]
     → 一次统一 softmax 注意力
     → 输出投影
```

最终输出不再使用简单线性融合，而是标准 MiTA 的“聚合后 softmax 统一融合 +
投影”，并与冻结教师 MHA 输出的 64 维 map embedding 对齐。深度支撑掩码会传入
masked attention，无效 token 不参与共享 K/V。

### 4.4 蒸馏损失

文件：`rsl_rl/algorithms/attention_distillation.py`。

```text
L = PPO_surrogate
  + value_loss
  - entropy
  + λ_action · MSE(student_action, teacher_action)
  + λ_state  · MSE(student_state, teacher_state)
  + λ_map    · MSE(student_map, teacher_map)
  + λ_token  · mean_valid(1 - cosine(student_tokens, teacher_tokens.detach()))
```

当前权重：

```text
λ_action = 1.0
λ_state  = 0.5
λ_map    = 1.0
λ_token  = 1.0
```

- `terrain_token_alignment` 只在深度支撑掩码为真的 token 上取平均，无效观测不
  参与对齐；
- 教师 token 全程 `detach`，作为冻结的 JEPA 目标，不需要 projector、EMA target
  或 stop-gradient 之外的防坍塌机制；
- 不再有 elevation / confidence / body-mask 监督，也没有 teacher-grid 课程切换。

教师全程冻结（`requires_grad=False`），仅 forward 提供四类目标。

### 4.5 Stage4 配置

- `num_steps_per_env=48`
- `max_iterations=8001`
- 3 epochs × 32 mini-batches
- 初始学习率 `5e-4`，`desired_kl=0.01` 自适应调度
- `terrain_token_weight=1.0`、`action_distill_weight=1.0`、
  `embed_distill_weight=1.0`、`state_align_weight=0.5`
- `required_teacher_stage="stage3"`
- `teacher_experiment_name="Go2-Loco-Attention-Walk-Mid360Depth-10Hz"`

显存与吞吐冒烟（旧 `Go2-Loco-Attention-Walk` 教师 `model_42000.pt`，含真实
update/backward）：

| 配置 | 迭代耗时 | 峰值 allocated | 峰值 reserved |
|---|---|---|---|
| 16 env × 1 iter | 6.39 s | 0.35 GiB | 0.41 GiB |
| 32 env × 2 iter | 6.2~8.6 s | 0.67 GiB | 0.77 GiB |
| 64 env × 4 iter | 7.8~10.3 s | 1.30 GiB | 1.47 GiB |

64 环境连续 4 个迭代峰值完全持平，按约 20 MiB/env 估算，云端 1024 环境约
20 GiB，建议从 256/512 环境起步。

Stage4 教师加载兼容两类 checkpoint：

- 新 checkpoint：`params/agent.yaml` 带 `env_stage`，必须为 `stage3`。
- 旧 Attention Walk checkpoint：无 `env_stage`，按 legacy 教师跳过阶段校验。

### 4.6 教师—学生结构与参数量对比

参数量由当前 agent 配置实例化策略后统计（`torch.numel`，构造时 batch=2，
观测形状与 2.2 节一致）。学生内部冻结教师与独立教师逐参数一致，均为 665,414。

整体口径：

| 口径 | 组成 | 参数量 |
|---|---|---|
| 教师 Stage1–3（训练/推理） | actor 312,633 + critic 352,769 + std 12 | **665,414** |
| Stage4 学生总参数 | 冻结教师 665,414 + 学生路径 567,360 + 学生 critic 352,769 + std 12 | **1,585,555** |
| Stage4 可训练参数 | 学生路径 + 学生 critic + std（教师冻结） | **920,141** |
| 部署导出参数 | LSIO + DepthTokenEncoder + Predictor + SlotMiTA + actor + std | **567,372** |

学生各部分：

| 模块 | 结构 | 参数量 | 占学生总参数 |
|---|---|---:|---:|
| `LSIOEncoder` | Conv1d(42→16,k5)+Linear(96→64)；短支 Linear(126→60)；融合 MLP 127→256→128→64 | 91,124 | 5.7% |
| `DepthTokenEncoder` | Conv 1→16→32→64（k5）+ AdaptiveAvgPool(11×17) | 64,512 | 4.1% |
| `TerrainTokenPredictor` | 条件 MLP 77→128→128；调制 128→192；残差 2×Conv3x3(64→64) | 125,120 | 7.9% |
| `SlotMiTAEncoder` | 8 slots / 8 heads / 1 layer / top-k=8 | 54,784 | 3.5% |
| 学生 actor | MLP 128→512→256→128→12 | 231,820 | 14.6% |
| 学生 critic | MLP 367→512→256→128→1 | 352,769 | 22.2% |
| `std` | 12 维动作噪声 | 12 | ≈0% |
| 冻结教师 | `ActorNetworkMHA` + 教师 critic | 665,414 | 42.0% |

教师 actor 内部：

| 子模块 | 结构 | 参数量 |
|---|---|---:|
| `ScanCNNEncoder` | Conv(1→16,k5) + Conv(16→61,k5) | 24,877 |
| `BasicLinear` | 45→64 | 2,944 |
| `MHA` | d=64，8 heads | 16,640 |
| actor MLP | 199→512→256→128→12 | 268,172 |
| **actor 合计** | | **312,633** |

结构对照：

| 维度 | 教师 Stage1–3 | Stage4 学生 |
|---|---|---|
| 本体输入 | `proprioception` 45×3=135（展平历史） | `proprioception_noised` 45×10，LSIO 长/短双分支 |
| 地形输入 | `mapScans` 17×11×3=561，50 Hz 特权高度图 | `mid360_depth` 5761（32×180 range + age），10 Hz |
| state embedding | `BasicLinear(45→64)`，仅最新帧 | LSIO 10 帧融合 → 64 |
| terrain tokens | ScanCNN(z)+xyz → 187×64 | DepthTokenEncoder → 187×64，再经 predictor 输出 50 Hz |
| map embedding | 单头 MHA（Q=state，K/V=tokens）→ 64 | SlotMiTA（8 slots，top-k 8）→ 64 |
| actor 输入 | 135 proprio + 64 map = 199 | 64 state + 64 map = 128 |
| actor MLP | 512→256→128 | 512→256→128（同宽） |
| 可部署性 | 依赖 50 Hz 特权高度图 | 仅本体 + 10 Hz Mid360 |
| 参数量 | 665,414 | 567,372（actor 路径） |

学生 actor 路径比教师 actor 多约 81.5%（567k vs 313k），增量主要来自 LSIO
（91k）与 TerrainTokenPredictor（125k）；教师侧的 `ScanCNNEncoder + MHA`
（41.5k）比学生的 `DepthTokenEncoder + Predictor + SlotMiTA`（244.4k）轻，
但学生的地形输入不依赖特权高度图，这是部署可用的代价。

---

## 五、训练流程

```text
Stage1（S1 地形，低速前向，旧 ActorCriticAttention 教师 PPO）
   │
Stage2（S2 地形，低速前向，宽域随机化，教师 PPO）
   │
Stage3（S2 地形，全向运动，教师 PPO）
   │ Stage3 teacher checkpoint
   ▼
Stage4（10Hz Mid360 range image → DepthTokenEncoder → 50Hz Token Predictor
        + LSIO + SlotMiTA 学生蒸馏）
   ├─ 加载并冻结 Stage3 教师
   ├─ 学生驱动全部环境
   ├─ PPO + 动作/状态/map/token 四点对齐
   └─ 产出可部署学生策略
```

启动命令与之前一致：

```bash
# Stage1 教师
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train_attention_mid360.py \
    --task Go2-Loco-Attention-Walk-Mid360Depth-10Hz-Stage1Teacher \
    --agent rsl_rl_cfg_entry_point \
    --num_envs 8 --max_iterations 200 --run_name visual_check

# Stage2 教师
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train_attention_mid360.py \
    --task Go2-Loco-Attention-Walk-Mid360Depth-10Hz-Stage2Teacher \
    --agent rsl_rl_cfg_entry_point \
    --headless --num_envs 4096

# Stage3 教师
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train_attention_mid360.py \
    --task Go2-Loco-Attention-Walk-Mid360Depth-10Hz-Stage3Teacher \
    --agent rsl_rl_cfg_entry_point \
    --headless --num_envs 4096

# Stage4 学生（--load_run/--checkpoint 指向 Stage3 teacher）
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train_attention_mid360.py \
    --task Go2-Loco-Attention-Walk-Mid360Depth-10Hz-Stage4Student \
    --agent rsl_rl_distillation_cfg_entry_point \
    --load_run "<stage3_run>" --checkpoint "<stage3_model>" \
    --headless --num_envs 1024

# Stage4 学生回放
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play_attention_mid360.py \
    --task Go2-Loco-Attention-Walk-Mid360Depth-10Hz-Play \
    --agent rsl_rl_distillation_cfg_entry_point \
    --checkpoint "<stage4_model>"
```

---

## 六、注意力可视化与可解释性

- 教师 Stage1/2/3：旧 `ActorCriticAttention` 的 MHA 注意力直接表示
  `state_embedding` 在 187 个地形 token 上的关注分布，写回 `base_map_scanner`。
- Stage4 学生：`SlotMiTAEncoder` 返回的局部路由注意力被 scatter 回
  `base_map_scanner`，形状为 `[B,H,1,P]`，兼容既有 `_set_vis_attention` 接口。
- 深度 token 的支撑掩码（`depth > 0` 的池化结果）表示当前 360° 视场内哪些
  地形格有有效观测；masked attention 与 token 对齐损失都只在这些格上生效。

---

## 七、涉及文件清单

| 文件 | 作用 |
|------|------|
| `go2_loco_attention_walk_mid360_depth_10hz_cfg.py` | 四阶段环境配置 |
| `agents/rsl_rl_ppo_cfg_attention_walk_mid360_depth_10hz.py` | 教师 PPO 配置（旧 ActorCriticAttention） |
| `agents/rsl_rl_distillation_cfg_attention_walk_mid360_depth_10hz.py` | Stage4 学生蒸馏配置 |
| `go2/__init__.py` | 任务注册 |
| `rsl_rl/modules/actor_critic_attention.py` | 旧教师网络与状态/地图编码导出 |
| `rsl_rl/networks/lsio_encoder.py` | 学生 10 帧本体 LSIO 编码器 |
| `rsl_rl/networks/depth_token_encoder.py` | 10Hz Mid360 range image → 187×64 地形 token |
| `rsl_rl/networks/terrain_token_predictor.py` | state+action+age 条件化的 50Hz token 预测 |
| `rsl_rl/networks/slot_mita_encoder.py` | 学生 SlotMiTA 统一注意力融合 |
| `rsl_rl/modules/student_attention_mid360.py` | 学生策略 |
| `rsl_rl/algorithms/attention_distillation.py` | PPO + 动作/状态/map/token 蒸馏 |
| `rsl_rl/runners/attention_distillation_runner.py` | Stage4 runner |
| `source/isaaclab_rl/isaaclab_rl/rsl_rl/rl_cfg_attention.py` | 旧教师策略配置类 |
| `source/isaaclab_rl/isaaclab_rl/rsl_rl/rl_cfg_attention_mid360.py` | 学生策略与蒸馏配置类 |
| `source/isaaclab_rl/isaaclab_rl/rsl_rl/exporter_attention_mid360.py` | 学生 JIT 导出 |
| `train_attention_mid360.py` / `play_attention_mid360.py` | 训练/回放入口 |

---

## 八、当前状态与待验证项

- 静态管线检查 + 纯 PyTorch 蒸馏测试：8 项通过。
- Stage1 旧教师结构已通过 Isaac Sim headless 冒烟。
- 旧 Attention Walk Stage3 checkpoint 已实际加载为冻结教师，动作、状态编码、
  地图编码、terrain token 四类对齐接口均正常。
- Stage4 深度 token 路径（10Hz range image → 187×64 tokens → 50Hz predictor →
  SlotMiTA）已通过 16/32/64 环境 headless 冒烟，每次均包含真实 update 与 backward。
- 显存：64 环境 4 个迭代峰值稳定在 1.30 GiB allocated / 1.47 GiB reserved，
  无逐迭代增长；训练日志已恢复 rsl_rl 标准 `Learning iteration` 区块并逐迭代 flush。
- 仍需在服务器执行：Stage1–3 当前形态的完整重训、Stage4 长时蒸馏、回放导出，
  以及旧 `Go2-Loco-Attention-Walk` 任务回归。

---

*关联文档：`docs/更新日志/attention_mid360_改造日志.md`、论文
`Attention-Based Map Encoding for Learning Generalized Legged Locomotion`、
`AME-2: Agile and Generalized Legged Locomotion via Attention-Based Neural Map Encoding`、
`Mixture-of-Top-k Attention: Efficient Attention via Scalable Fast Weights`。*
