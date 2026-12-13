# 总结：Go2-Attention-Mid360Depth-10Hz 训练管线现状

> **日期**: 2026-12-13（教师回退旧 MHA、学生地形融合改为完整 MiTA；补全网络改为
> 50Hz 状态条件化、LSIO 历史 10 步、补全网络瘦身后的形态更新）
> **范围**: `Go2-Loco-Attention-Walk-Mid360Depth-10Hz` 独立管线的配置、网络架构与训练流程
> **状态**: v0.1.9 管线；Stage1/2/3 使用旧 Attention Walk 的
> `ActorCriticAttention` 教师结构；Stage4 使用 Mid360 深度图学生蒸馏。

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
| `mid360_depth_image` | 结构化深度图 `(x,y,z,valid)`，base 系 | `[B, 32, 180, 4]` |
| `mid360_body_label` | 自遮挡标签（用于补全网络辅助头） | `[B, 32, 180]` |

Stage4 学生 Actor 使用 `proprioception_noised + mid360_depth_image`。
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
  `ray_hits_mask` 重组为结构化深度图；`mesh_prim_paths` 同时包含地面与
  机器人腿连杆（thigh/calf/foot），并开启 `update_mesh_ids=True`，使深度图
  包含真实部署环境的身体自遮挡点。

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

```mermaid
flowchart TD
  A["proprioception 135<br/>(3 帧展平)"] --> B["取最新帧 45"]
  B --> S["BasicLinear 45→64"]
  S --> SQ["state_embedding 64"]
  C["mapScans 561"] --> D["reshape 11×17×3"]
  D --> E["ScanCNNEncoder<br/>z → 61 通道"]
  D --> F["原始 xyz"]
  E --> T["concat → terrain tokens 187×64"]
  F --> T
  SQ --> M["MHA<br/>Q=state, K/V=tokens"]
  T --> M
  M --> G["map_embedding 64"]
  A --> H["concat 135+64=199"]
  G --> H
  H --> I["actor MLP 512→256→128"]
  I --> O["action mean 12 + std"]
  P["proprioception + mapScansCritic + privileged"] --> Q["critic MLP 512→256→128"]
  Q --> V["value V"]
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
                                     └─ short: 最近 3 帧 → 60
                                     └─ MLP[256,128] → state_embedding(64)

mid360_depth_image [B,32,180,4] ──► Mid360ElevationCompletion
state_embedding(64) ──► 状态条件（50Hz）──► Mid360ElevationCompletion
                                     ├─ encoder: 3×Conv stride2 + cyclic-pad（10Hz 深度内容）
                                     ├─ elevation head → z_grid [B,11,17]（50Hz，随状态更新）
                                     ├─ confidence head → conf [B,11,17]（50Hz）
                                     └─ body mask head → [B,32,180]

z_grid + 固定(x,y)坐标 ──► [B,11,17,3] ──► TerrainLocalEncoder(grid)
                                      └─ terrain tokens [B,187,64]

state_embedding(64) ─┐
terrain tokens ───────┼─► SlotMiTAEncoder
                                      ├─ Slot Encoder 生成 state-conditioned landmarks
                                      ├─ 共享 landmark keys/values
                                      └─ 局部 top-k 路由 experts
                                      └─ 统一 softmax 注意力 + 输出投影
                                      └─ map_embedding(64)

student action = student actor MLP[512,256,128]([state, map]) ──► [B,12]
student critic = student critic MLP[512,256,128](特权观测) ──► [B,1]
```

学生内部持有冻结的旧 `ActorCriticAttention` 教师副本，用于生成动作、状态编码
和地图编码三类对齐目标。

```mermaid
flowchart TD
  subgraph SI["学生输入"]
    A2["proprioception_noised 10×45"]
    C2["mid360_depth_image 32×180×4"]
    P2["critic 特权观测"]
  end
  A2 --> LS["LSIO: cmd + long Conv1d + short MLP"]
  LS --> S2["state_embedding 64"]
  C2 --> CP["Mid360ElevationCompletion"]
  S2 -.->|"50Hz 状态条件"| CP
  CP --> ZG["z_grid 11×17 + conf 11×17（50Hz）"]
  CP -.-> BM["body mask 32×180"]
  TGRID["教师 mapScans 17×11×3"] --> SW{"网格源 switch"}
  ZG --> ASM["组装 [B,11,17,3]"]
  ASM --> SW
  SW --> GATE["soft gate：token × conf<br/>+ 硬掩码 conf < 0.05"]
  GATE --> D2["TerrainLocalEncoder grid"]
  D2 --> T2["terrain tokens 187×64"]
  T2 --> MTA["SlotMiTAEncoder<br/>shared landmarks + local top-k experts<br/>统一 softmax + 输出投影"]
  S2 --> MTA
  MTA --> G2["map_embedding 64"]
  S2 --> F2["concat 128"]
  G2 --> F2
  F2 --> H2["student actor MLP 512→256→128"]
  H2 --> O2["action mean 12 + std"]
  P2 --> Q2["student critic MLP 512→256→128"]
  Q2 --> R2["value V"]
  TCH["冻结教师 ActorCriticAttention"] --> TA["teacher actions"]
  TCH --> TE["teacher map_embedding"]
  TCH --> TS["teacher state_embedding"]
  O2 --> LOSS["L = PPO + λa·MSE(action)<br/>+ λs·MSE(state) + λm·MSE(map)<br/>+ completion losses"]
  TA --> LOSS
  TE --> LOSS
  TS --> LOSS
  ZG --> LOSS
  BM -.-> LOSS
```

### 4.2 Mid360 高程补全网络与课程切换

文件：`rsl_rl/networks/mid360_elevation_completion.py`。

`Mid360ElevationCompletion` 把 32×180 的结构化深度图直接回归为教师同格式的
机器人中心 17×11 高程网格（z 与教师 `mapScans` 使用同一套 `scale=2.0,
clip=(-1.5,1.5)` 归一化），另输出逐格置信度和逐像素自遮挡 mask。

输入通道为 `(x, y, z, valid)`。编码器为三层 stride-2 卷积并做水平 cyclic
padding（360° 环绕）；高程/置信度头通过可学习输出坐标嵌入做坐标条件解码；
自遮挡头从最深特征上采样回原图分辨率。

补全网络被进一步改造为**多速率状态条件化**：深度图内容以 10 Hz 刷新，而高程
与置信度解码头额外接受 LSIO 的 50 Hz `state_embedding`（经 `Linear(64→32)` 投影
后拼入坐标条件）。因此两次深度帧之间即使深度内容不变，补全网格也会随本体状态
更新，追踪机器人自运动并输出 50 Hz 的 `z_grid/confidence`。该 50 Hz 输出直接
由 50 Hz 的教师 `mapScans` 网格监督，消除了此前"10 Hz 冻结预测对齐 50 Hz 移动
目标"造成的训练失配。

精简后的补全配置：`completion_encoder_channels=(16,32,64)`、
`completion_bottleneck_dim=64`、`completion_state_cond_dim=32`。

| 头 | 真值 label | 损失 | 阶段 |
|----|-----------|------|------|
| elevation（z 网格） | 教师 `mapScans` 的 z 通道（17×11，归一化） | 有效格 L1 | 教师网格阶段 |
| confidence | `|z_pred - z_teacher| < margin` 的 inlier 二值标签 | BCE | 教师网格阶段 |
| body mask | `ray_mesh_ids`：0=地面、非 0=机器人连杆 | BCE | 教师网格阶段 |

Stage4 蒸馏采用两段课程：

1. **教师网格阶段**：`use_teacher_grid=True`，学生局部编码器直接使用教师
   `mapScans` 网格；补全网络由监督损失引导。
2. **预测网格阶段**：补全网格与教师网格的 L1 EMA 连续低于阈值后切换，
   `use_teacher_grid=False`，学生改用自身补全网格。

预测网格阶段使用软门控：地形 token 乘以连续置信度，仅对
`confidence < completion_conf_floor` 保留硬掩码。

切换配置：

```text
completion_switch_warmup_iters=500
completion_switch_threshold=0.05
completion_switch_ema_decay=0.99
completion_switch_min_hold_iters=100
```

### 4.3 学生 SlotMiTA 统一注意力融合

文件：`rsl_rl/networks/slot_mita_encoder.py`。

学生重新使用 `SlotMiTAEncoder`。Slot Encoder 从 LSIO 状态编码生成
state-conditioned landmark 查询，随后按标准 MiTA 流程输出 map_embedding：

```text
shared landmarks：对全部 terrain token 做 masked attention，得到共享 K/V
local experts：每个 landmark 选择 top-k 地形 token
state query：路由到少量 local experts
final：拼接 [shared K/V, local K/V]
     → 一次统一 softmax 注意力
     → 输出投影
```

最终输出不再使用简单线性融合，而是标准 MiTA 的“聚合后 softmax 统一融合 +
投影”，并与旧教师导出的 64 维 MHA map embedding 对齐。

### 4.4 蒸馏损失

文件：`rsl_rl/algorithms/attention_distillation.py`。

```text
L = PPO_surrogate
  + value_loss
  - entropy
  + λ_action · MSE(student_action, teacher_action)
  + λ_state  · MSE(student_state, teacher_state)
  + λ_map    · MSE(student_map, teacher_map)
  + λ_grid   · L1(student_z_grid, teacher_z_grid)     （仅教师网格阶段）
  + λ_body   · BCE(student_body_mask, body_label)      （仅教师网格阶段）
  + λ_conf   · BCE(student_conf, inlier_label)          （仅教师网格阶段）
```

当前权重：

```text
λ_action = 1.0
λ_state  = 0.5
λ_map    = 1.0
λ_grid   = 1.0
λ_body   = 0.1
λ_conf   = 0.5
```

教师全程冻结。

### 4.5 Stage4 配置

- `num_steps_per_env=24`
- `max_iterations=8001`
- 5 epochs × 16 mini-batches（1024 环境下降 update 峰值激活显存）
- 初始学习率 `1e-4`
- `required_teacher_stage="stage3"`
- `teacher_experiment_name="Go2-Loco-Attention-Walk-Mid360Depth-10Hz"`
- `state_align_weight=0.5`

Stage4 教师加载兼容两类 checkpoint：

- 新 checkpoint：`params/agent.yaml` 带 `env_stage`，必须为 `stage3`。
- 旧 Attention Walk checkpoint：无 `env_stage`，按 legacy 教师跳过阶段校验。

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
Stage4（Mid360 深度图 → 高程补全 + LSIO + SlotMiTA 学生蒸馏）
   ├─ 加载并冻结 Stage3 教师
   ├─ 学生驱动全部环境
   ├─ PPO + 动作/状态/map 三点对齐 + 补全监督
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
- 补全网络置信度表示高程预测可信度，body mask 表示自遮挡像素；两者在 Play
  时可进一步可视化为感知不确定性来源。

---

## 七、涉及文件清单

| 文件 | 作用 |
|------|------|
| `go2_loco_attention_walk_mid360_depth_10hz_cfg.py` | 四阶段环境配置 |
| `agents/rsl_rl_ppo_cfg_attention_walk_mid360_depth_10hz.py` | 教师 PPO 配置（旧 ActorCriticAttention） |
| `agents/rsl_rl_distillation_cfg_attention_walk_mid360_depth_10hz.py` | Stage4 学生蒸馏配置 |
| `go2/__init__.py` | 任务注册 |
| `rsl_rl/modules/actor_critic_attention.py` | 旧教师网络与状态/地图编码导出 |
| `rsl_rl/networks/terrain_local_encoder.py` | 学生 grid 地形局部编码器 |
| `rsl_rl/networks/lsio_encoder.py` | 学生 10 帧本体 LSIO 编码器 |
| `rsl_rl/networks/slot_mita_encoder.py` | 学生 SlotMiTA 统一注意力融合 |
| `rsl_rl/networks/mid360_elevation_completion.py` | 深度图 + 50Hz 状态 → 2.5D 高程补全网络 |
| `rsl_rl/modules/student_attention_mid360.py` | 学生策略 |
| `rsl_rl/algorithms/attention_distillation.py` | PPO + 动作/状态/map/补全蒸馏 |
| `rsl_rl/runners/attention_distillation_runner.py` | Stage4 runner |
| `source/isaaclab_rl/isaaclab_rl/rsl_rl/rl_cfg_attention.py` | 旧教师策略配置类 |
| `source/isaaclab_rl/isaaclab_rl/rsl_rl/rl_cfg_attention_mid360.py` | 学生策略与蒸馏配置类 |
| `source/isaaclab_rl/isaaclab_rl/rsl_rl/exporter_attention_mid360.py` | 学生 JIT 导出 |
| `train_attention_mid360.py` / `play_attention_mid360.py` | 训练/回放入口 |

---

## 八、当前状态与待验证项

- 静态管线检查：12 项通过。
- 纯 PyTorch 蒸馏/补全测试：5 项通过。
- Stage1 旧教师结构已通过 Isaac Sim headless 冒烟。
- 旧 Attention Walk Stage3 checkpoint 已实际加载为冻结教师，动作、状态编码、
  地图编码三类对齐接口均正常。
- 补全网络状态条件化（50Hz 状态 + 10Hz 深度 → 50Hz 高程）、LSIO 历史缩减为
  10 步、补全网络瘦身均已通过本机 Stage4 headless 冒烟。
- 修复 Mid360 深度图未命中射线 NaN 污染（`nan_to_num`），update 阶段不再出现
  BCE `device-side assert`；同时复用 update 内的学生嵌入缓存，避免补全网络在
  `act` 与 `get_student_map_embedding` 中重复前向。
- 仍需在服务器执行：Stage1–3 当前形态的完整重训、Stage4 长时蒸馏、回放导出，
  以及旧 `Go2-Loco-Attention-Walk` 任务回归。

---

*关联文档：`docs/更新日志/attention_mid360_改造日志.md`、论文
`Attention-Based Map Encoding for Learning Generalized Legged Locomotion`、
`AME-2: Agile and Generalized Legged Locomotion via Attention-Based Neural Map Encoding`、
`Mixture-of-Top-k Attention: Efficient Attention via Scalable Fast Weights`。*
