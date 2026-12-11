# 总结：Go2-Attention-Mid360Depth-10Hz 训练管线现状

> **日期**: 2026-12-11（最终形态更新）
> **范围**: `Go2-Loco-Attention-Walk-Mid360Depth-10Hz` 独立管线的配置、网络架构与训练流程
> **状态**: v0.1.9 新增管线；Stage1/2/3 为教师 PPO，Stage4 为 Mid360 深度图学生蒸馏；
> 学生侧先用 `Mid360ElevationCompletion` 从带自遮挡的深度图直接回归机器人中心 2.5D 高程，
> 再复用与教师一致的 `TerrainLocalEncoder(grid) + SlotMiTAEncoder`；
> 地形编码统一采用 Slot Encoder 条件化的 Cross-MiTA（替代早期 AME2Encoder + MH-MiTA 组合）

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

新脚本在 AppLauncher 启动前后都会把仓库根目录置入 `sys.path`，并清理 Isaac Sim
site-packages 中可能被预导入的 `rsl_rl` 模块缓存，保证加载仓库内新增模块。

---

## 二、环境配置

### 2.1 阶段划分

环境类为 `Go2AttentionMid360EnvCfg`，通过 `stage` 参数区分四个阶段。
Stage1/2/3 教师观测均为无噪特权观测，Stage4 学生才引入本体噪声与雷达噪声。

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
| 观测 corruption | 关闭 | 关闭 | 关闭 | 学生本体开启 |
| `push_jump` | 启用 | 启用 | 关闭 | 关闭 |
| 域随机化 | 窄 | 宽 | 宽 | 宽 |
| Mid360 深度图 | 无 | 无 | 无 | 有 |

所有阶段机器人均为 `UNITREE_GO2_MID360_CFG`，指向修复版
`User/Go2/Go2HeadMid360/go2_mid360.usd`，不携带 Orin NX。

### 2.2 观测组与维度

教师观测：

| 组 | 用途 | 维度 |
|----|------|------|
| `proprioception` | 教师本体历史 | `45×3 = 135` |
| `mapScans` | 教师 3D 高程 token | `17×11×3 = 561` |
| `mapScansCritic` | 教师 Critic 高度图 | `187` |
| `privileged` | 教师特权状态历史 | `15×3 = 45` |

教师 Actor 观测组：`proprioception + mapScans + privileged`。
教师 Critic 观测组：`proprioception + mapScansCritic + privileged`。

Stage4 学生观测：

| 组 | 用途 | 维度 |
|----|------|------|
| `proprioception_noised` | 带噪本体历史 | `45×20 = 900`，帧主序 `[B,20,45]` |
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
- Stage4 `head_mid360_scanner`：`RayCasterLidarCfg + Mid360GridPatternCfg`，
  `180×32=5760` 条静态网格射线，10 Hz 更新；输入直接使用 `ray_hits_b` 和
  `ray_hits_mask` 重组为结构化深度图；`mesh_prim_paths` 同时包含地面与
  机器人腿连杆（thigh/calf/foot），并开启 `update_mesh_ids=True`，使深度图
  包含真实部署环境的身体自遮挡点。

---

## 三、教师网络

### 3.1 `ActorCriticAttentionAME2`

文件：`rsl_rl/modules/actor_critic_attention_mid360.py`。

```text
本体观测(3帧展平) ──► state_mlp[256,128] ──► state_embedding(64)

mapScans(561) ──► reshape [B,11,17,3] ──► TerrainLocalEncoder(grid)
                                              ├─ pos_mlp(3→16) 位置编码
                                              └─ CNN(1→8→48) 高程分支
                                              └─ concat → 187×64 terrain tokens

SlotMiTAEncoder:
  ├─ Slot Encoder(state_embedding) ──► 8 anchors
  ├─ 共享专家: softmax(anchor·K)·V ──► 池化 → global(64)
  ├─ 每 anchor 选 top-8 局部专家
  ├─ state query 路由到 1 anchor
  └─ 局部注意力 ──► local(64)

map embedding = fuse([global, local]) ──► [B,64]
action = actor MLP[512,256,128]([state_embedding, map_embedding]) ──► [B,12]
critic = critic MLP[512,256,128]([proprio + mapScansCritic + privileged]) ──► [B,1]
```

教师 Actor 与 Critic 均观察完整特权信息；Critic 使用纯 MLP，Actor 使用
Slot-based Cross-MiTA 地形编码器。教师观测不施加 corruption。

```mermaid
flowchart TD
  subgraph TI["教师输入"]
    A["proprioception (3帧展平) + privileged 特权观测"]
    C["mapScans 真值高程 17×11×3"]
    P["proprioception + mapScansCritic + privileged"]
  end
  A --> B["state_mlp 256→128"]
  B --> S["state_embedding 64"]
  C --> D["TerrainLocalEncoder grid<br/>pos_mlp 3→16 + CNN 1→8→48"]
  D --> T["terrain tokens 187×64"]
  subgraph SLOT["SlotMiTAEncoder"]
    S --> SLC["Slot Encoder → 8 anchors"]
    T --> KV["K,V 投影"]
    SLC --> SH["共享专家 softmax(anchor·K)·V"]
    SLC --> EX["每 slot 选 top-8 局部专家"]
    S --> QR["state query 路由到 1 slot"]
    EX --> LAT["局部注意力 → local 64"]
    SH --> GLB["池化 → global 64"]
  end
  GLB --> G["map_embedding 64"]
  LAT --> G
  S --> F["concat 128"]
  G --> F
  F --> H["actor MLP 512→256→128"]
  H --> O["action mean 12 + std"]
  P --> Q["critic MLP 512→256→128"]
  Q --> R["value V"]
```

### 3.2 教师 PPO 参数

- `num_steps_per_env=24`
- Stage1 `max_iterations=7001`；Stage2/3 `max_iterations=14001`
- 5 epochs × 8 mini-batches
- 初始学习率 `1e-5`，自适应 KL 调度
- γ=0.99，λ=0.95，clip=0.2，entropy=0.005
- 左右镜像数据增强启用，mirror loss 关闭
- 教师 checkpoint 需配合 `params/agent.yaml` 中的 `env_stage` 使用

---

## 四、Stage4 学生网络

### 4.1 `StudentAttentionAME2`

文件：`rsl_rl/modules/student_attention_mid360.py`。

```text
proprioception_noised [B,20,45] ──► LSIOEncoder
                                     ├─ cmd(3, 最近帧)
                                     ├─ long: Conv1d(42→16,k5) over 20 帧 → 64
                                     └─ short: 最近 3 帧 → 60
                                     └─ MLP[256,128] → state_embedding(64)

mid360_depth_image [B,32,180,4] ──► Mid360ElevationCompletion
                                     ├─ encoder: 3×Conv stride2 + cyclic-pad
                                     ├─ elevation head → z_grid [B,11,17]
                                     ├─ confidence head → conf [B,11,17]
                                     └─ body mask head → [B,32,180]（BCE 监督 + Play 可视化）

z_grid + 固定(x,y)坐标 ──► [B,11,17,3] ──► TerrainLocalEncoder(grid)
                                      ├─ pos_mlp(3→16) 位置编码
                                      └─ CNN(1→8→48) 高程分支
                                      └─ concat → 187×64 terrain tokens

SlotMiTAEncoder（与教师同结构）
  ├─ Slot Encoder(state_embedding) ──► 8 anchors
  ├─ 共享专家 → global(64)
  └─ 局部专家 + state query 路由 → local(64)

map embedding = fuse([global, local]) ──► [B,64]
student action = student actor MLP[512,256,128]([state, map]) ──► [B,12]
student critic = student critic MLP[512,256,128](特权观测) ──► [B,1]
```

学生内部持有冻结的 `ActorCriticAttentionAME2` 教师副本，只用于生成动作目标与
map embedding 对齐目标。

```mermaid
flowchart TD
  subgraph SI["学生输入"]
    A2["proprioception_noised 20×45<br/>cmd + imu + gravity + joint + action"]
    C2["mid360_depth_image 32×180×4<br/>(x,y,z,valid，含身体自遮挡)"]
    P2["critic 特权观测"]
  end
  A2 --> LS["LSIO: cmd(3) + long Conv1d(42→16,k5)→64<br/>+ short 最近3步→60"]
  LS --> S2["state_embedding 64"]
  C2 --> CP["Mid360ElevationCompletion<br/>CNN 编码 + 坐标条件解码"]
  CP --> ZG["z_grid 11×17 + conf 11×17"]
  CP -.-> BM["body mask 32×180<br/>教师网格阶段 BCE + Play 可视化"]
  TGRID["教师 mapScans 17×11×3<br/>（教师网格阶段）"] --> SW{"网格源 switch"}
  ZG --> ASM["组装 [B,11,17,3]"]
  ASM --> SW
  SW --> GATE["soft gate：token × conf<br/>+ 硬掩码 conf < 0.05"]
  GATE --> D2["TerrainLocalEncoder grid<br/>pos_mlp 3→16 + CNN 1→8→48"]
  D2 --> T2["terrain tokens 187×64"]
  S2 --> SL2["SlotMiTAEncoder<br/>8 slots × 8 heads，top-8"]
  T2 --> SL2
  SL2 --> G2["map_embedding 64"]
  S2 --> F2["concat 128"]
  G2 --> F2
  F2 --> H2["student actor MLP 512→256→128"]
  H2 --> O2["action mean 12 + std"]
  P2 --> Q2["student critic MLP 512→256→128"]
  Q2 --> R2["value V"]
  TCH["冻结教师 ActorCriticAttentionAME2"] --> TA["teacher actions (目标)"]
  TCH --> TE["teacher map_embedding (目标)"]
  O2 --> LOSS["L = PPO + λa·MSE(action) + λe·MSE(embed)<br/>+ 教师网格阶段：λg·L1(grid) + λc·BCE(conf) + λb·BCE(body)"]
  TA --> LOSS
  TE --> LOSS
  ZG --> LOSS
  BM -.-> LOSS
```

### 4.2 Mid360 高程补全网络与课程切换

文件：`rsl_rl/networks/mid360_elevation_completion.py`。

`Mid360ElevationCompletion` 把 32×180 的结构化深度图直接回归为教师同格式的
机器人中心 17×11 高程网格（z 与教师 `mapScans` 使用同一套 `scale=2.0,
clip=(-1.5,1.5)` 归一化），另输出逐格置信度和逐像素自遮挡 mask。

输入通道为 `(x, y, z, valid)`，其中 x/y/z 按 `max_distance` 归一化。编码器为
三层 stride-2 卷积并做水平 cyclic padding（360° 环绕）；高程/置信度头通过
可学习输出坐标嵌入做坐标条件解码；自遮挡头从最深特征上采样回原图分辨率。

三个头的监督信号均来自 Stage4 环境内可免费获取的真值：

| 头 | 真值 label | 损失 | 阶段 |
|----|-----------|------|------|
| elevation（z 网格） | 教师 `mapScans` 的 z 通道（17×11，归一化） | 有效格 L1 | 教师网格阶段 |
| confidence | `|z_pred - z_teacher| < margin` 的 inlier 二值标签 | BCE | 教师网格阶段 |
| body mask | `ray_mesh_ids`：0=地面、非 0=机器人连杆 | BCE | 教师网格阶段 |

`TerrainLocalEncoder` 已收敛为 grid-only 实现，移除早期无序点云的 point 分支。

Stage4 蒸馏采用两段课程：

1. **教师网格阶段（默认启动）**：`use_teacher_grid=True`，学生局部编码器直接
   使用教师 `mapScans` 网格；补全网络由监督损失（网格 L1 + 自遮挡 BCE）引导。
2. **预测网格阶段**：当补全网格与教师网格的 L1（EMA）连续低于阈值后切换，
   `use_teacher_grid=False`，学生改用自回归补全网格，补全网络经 map embedding
   对齐梯度端到端继续训练。

预测网格阶段的置信度采用**软门控**：地形 token 先乘以连续置信度做值缩放，
仅对极低置信度（`< completion_conf_floor`，默认 0.05）保留硬掩码，避免完全
不可观测区域注入垃圾信息；不再使用固定的 `>0.5` 硬阈值。

切换配置：`completion_switch_warmup_iters=500`、`completion_switch_threshold=0.05`、
`completion_switch_ema_decay=0.99`、`completion_switch_min_hold_iters=100`。

### 4.3 Slot Encoder 与 Cross-MiTA

文件：`rsl_rl/networks/slot_mita_encoder.py`、`rsl_rl/networks/lsio_encoder.py`。

- Slot Encoder：可学习 slot basis + 对状态/指令融合嵌入的条件化，生成 `8` 个锚点。
- 共享专家（全局）：每个锚点对全部地形 token 做 softmax 压缩，池化得到全局特征。
- 路由专家（局部）：每个锚点选 `top-8` 个地形 KV；单一状态 query 路由到
  `1` 个锚点，对其局部 KV 做 masked attention 得到局部特征。
- map embedding = `MLP([global; local])`，采用“显式全局 + 局部”而非统一注意力输出。
- 首版配置 `num_heads=8`、`token_dim=64`、`num_slots=8`、`top_k=8`。

> `AME2Encoder`（`rsl_rl/networks/ame2_encoder.py`）与 `MHMiTA`
> （`rsl_rl/networks/mh_mita.py`）已保留但不再被新管线引用。

### 4.4 蒸馏损失

文件：`rsl_rl/algorithms/attention_distillation.py`。

```text
L = PPO_surrogate
  + value_loss
  - entropy
  + λ_action · MSE(student_action, teacher_action)
  + λ_embed  · MSE(student_map_embed, teacher_map_embed.detach())
  + λ_grid   · L1(student_z_grid, teacher_z_grid)     （仅教师网格阶段）
  + λ_body   · BCE(student_body_mask, body_label)      （仅教师网格阶段）
  + λ_conf   · BCE(student_conf, inlier_label)          （仅教师网格阶段）
```

当前 `λ_action=1.0`、`λ_embed=1.0`、`λ_grid=1.0`、`λ_body=0.1`、`λ_conf=0.5`，
教师全程冻结。

### 4.5 Stage4 配置

- `num_steps_per_env=24`
- `max_iterations=8001`
- 5 epochs × 8 mini-batches
- 初始学习率 `1e-4`
- `required_teacher_stage="stage3"`
- `teacher_experiment_name="Go2-Loco-Attention-Walk-Mid360Depth-10Hz"`

Stage4 首次启动会读取教师 run 的 `params/agent.yaml`，拒绝 `env_stage` 不是
`stage3` 的 checkpoint。

---

## 五、训练流程

```text
Stage1（S1 地形，低速前向，教师 PPO）
   │
Stage2（S2 地形，低速前向，宽域随机化，教师 PPO）
   │
Stage3（S2 地形，全向运动，教师 PPO，Cross-MiTA 编码器）
   │ Stage3 teacher checkpoint
   ▼
Stage4（Mid360 深度图 → 高程补全 + LSIO + Cross-MiTA 学生蒸馏）
   ├─ 加载并冻结 Stage3 教师
   ├─ 学生驱动全部环境
   ├─ PPO + 动作蒸馏 + map embedding 对齐
   └─ 产出可部署学生策略
```

启动命令：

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

## 六、注意力可视化

- 教师 Stage1/2/3：训练与回放均把 Cross-MiTA 的局部注意力写回
  `base_map_scanner`，以 187 个高程点显示地形关注区域（学生沿用 grid token，
  因此同样以 187 点显示）。
- Stage4 学生：训练与回放把 Cross-MiTA 局部注意力写回 `base_map_scanner`
  （187 点）；回放时额外把补全网络的自遮挡 `body mask` 写回
  `head_mid360_scanner`（5760 射线）用于区分身体点，训练时不显示 body mask。
- `SlotMiTAEncoder` 返回的注意力为 `[B,H,1,P]`，把局部注意力 scatter 回地形
  token 轴，兼容既有 `_set_vis_attention` 接口。
- `RayCasterLidar` 已新增 `_set_vis_attention` 接口；无 attention 时自动回退到
  普通点云显示，不影响既有 LiDAR 可视化。

---

## 七、涉及文件清单

| 文件 | 作用 |
|------|------|
| `go2_loco_attention_walk_mid360_depth_10hz_cfg.py` | 新管线四阶段环境配置 |
| `agents/rsl_rl_ppo_cfg_attention_walk_mid360_depth_10hz.py` | 教师 PPO 配置 |
| `agents/rsl_rl_distillation_cfg_attention_walk_mid360_depth_10hz.py` | Stage4 学生蒸馏配置 |
| `go2/__init__.py` | 任务注册 |
| `rsl_rl/networks/terrain_local_encoder.py` | 教师/学生共用的 grid 地形局部编码器 |
| `rsl_rl/networks/lsio_encoder.py` | 学生 20 帧本体 LSIO 编码器 |
| `rsl_rl/networks/slot_mita_encoder.py` | Slot 条件化 Cross-MiTA 地形编码器 |
| `rsl_rl/networks/mid360_elevation_completion.py` | 深度图 → 2.5D 高程补全网络 |
| `rsl_rl/modules/actor_critic_attention_mid360.py` | 教师策略 |
| `rsl_rl/modules/student_attention_mid360.py` | 学生策略 |
| `rsl_rl/algorithms/attention_distillation.py` | PPO + 蒸馏对齐算法 |
| `rsl_rl/runners/attention_distillation_runner.py` | Stage4 runner |
| `source/isaaclab_rl/isaaclab_rl/rsl_rl/rl_cfg_attention_mid360.py` | 新配置类 |
| `source/isaaclab_rl/isaaclab_rl/rsl_rl/exporter_attention_mid360.py` | 学生 JIT 导出 |
| `train_attention_mid360.py` / `play_attention_mid360.py` | 训练/回放入口 |

> 早期 `rsl_rl/networks/mh_mita.py` 与 `rsl_rl/networks/ame2_encoder.py` 已保留
> 但不再被本管线引用。

---

## 八、当前状态与待验证项

- 新增单元测试与静态检查通过：9 passed。
- Stage1 教师已通过真实 Isaac Sim 环境构建与 `max_iterations=0` 冒烟启动。
- Stage4 的完整仿真启动仍需真实 Stage3 教师 checkpoint 后执行。
- Stage4 回放导出、旧 `Go2-Loco-Attention-Walk` 任务回归仍需验证。

---

*关联文档：`docs/更新日志/attention_mid360_改造日志.md`、论文
`Attention-Based Map Encoding for Learning Generalized Legged Locomotion`、
`AME-2: Agile and Generalized Legged Locomotion via Attention-Based Neural Map Encoding`、
`Mixture-of-Top-k Attention: Efficient Attention via Scalable Fast Weights`。*

