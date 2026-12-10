# 总结：Go2-Attention-Mid360Depth-10Hz 训练管线现状

> **日期**: 2026-12-10
> **范围**: `Go2-Loco-Attention-Walk-Mid360Depth-10Hz` 独立管线的配置、网络架构与训练流程
> **状态**: v0.1.9 新增管线；Stage1/2/3 为 AME-2 教师 PPO，Stage4 为 Mid360 原始点云学生蒸馏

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
| Mid360 原始点云 | 无 | 无 | 无 | 有 |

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
| `proprioception_noised` | 带噪本体历史 | `45×6 = 270`，帧主序 |
| `mid360_points` | Mid360 射线命中点，base 系 xyz | `[B, 5760, 3]` |
| `mid360_points_mask` | 有效点 mask | `[B, 5760]` |

Stage4 学生 Actor 使用 `proprioception_noised + mid360_points + mid360_points_mask`。
Stage4 学生 Critic 保持特权 MLP，观测组与教师 Critic 相同。

### 2.3 动作、地形与传感器

- 动作：12 维关节位置目标，scale `0.125/0.25/0.25`，目标裁剪 `±5 rad`。
- 地形：Stage1 使用 S1 地形，Stage2/3/4 使用 S2 地形；课程学习开启，
  `max_init_terrain_level=5`。
- 物理/控制频率：物理 200 Hz，策略 50 Hz。
- 接触、IMU：200 Hz；高度扫描和足端检测：50 Hz。
- Stage4 `head_mid360_scanner`：`RayCasterLidarCfg + Mid360GridPatternCfg`，
  `180×32=5760` 条静态网格射线，10 Hz 更新；输入直接使用 `ray_hits_b` 和
  `ray_hits_mask`，不经过深度图转换或反投影。

---

## 三、教师网络

### 3.1 `ActorCriticAttentionAME2`

文件：`rsl_rl/modules/actor_critic_attention_mid360.py`。

```text
本体观测(180) ──► State MLP ──► state_embedding(64)

mapScans(561) ──► reshape [B,187,3] ──► AME2Encoder
                                           ├─ point MLP ──► local features [B,187,64]
                                           ├─ masked max pool ──► global feature [B,64]
                                           ├─ query = MLP([state_embedding, global]) [B,64]
                                           └─ single-query MHA(local features) ──► attended [B,64]

map embedding = fuse([global, attended]) ──► [B,64]
action = Actor MLP([state_embedding, map_embedding]) ──► [B,12]
critic = Critic MLP([proprio + mapScansCritic + privileged]) ──► [B,1]
```

教师 Actor 与 Critic 均观察完整特权信息；Critic 使用纯 MLP，Actor 使用 AME-2
注意力编码器。教师观测不施加 corruption。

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
proprioception_noised(270) ──► State MLP ──► state_embedding(64)

mid360_points [B,5760,3] + mask
  ──► point MLP ──► local features [B,5760,64]
  ──► MHMiTA self-attention ──► refined features [B,5760,64]
  ──► AME2Encoder(global + single-query cross attention) ──► map embedding [B,64]

student action = Student Actor MLP([state_embedding, map_embedding]) ──► [B,12]
student critic = Student Critic MLP(特权观测) ──► [B,1]
```

学生内部持有冻结的 `ActorCriticAttentionAME2` 教师副本，只用于生成动作目标与
map embedding 对齐目标。

### 4.2 MH-MiTA

文件：`rsl_rl/networks/mh_mita.py`。

- `m=32` 个 landmark query
- 每个 landmark 选择 `k=32` 个 top-k key-value
- 每个 query 路由到 `s=1` 个局部专家
- 共享压缩专家与局部专家拼接后做单次 masked attention
- 首版配置 `H=8`、`d=64`

### 4.3 蒸馏损失

文件：`rsl_rl/algorithms/attention_distillation.py`。

```text
L = PPO_surrogate
  + value_loss
  - entropy
  + λ_action · MSE(student_action, teacher_action)
  + λ_embed  · MSE(student_map_embed, teacher_map_embed.detach())
```

当前 `λ_action=1.0`、`λ_embed=1.0`，教师全程冻结。

### 4.4 Stage4 配置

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
Stage3（S2 地形，全向运动，教师 PPO，AME-2 编码器）
   │ Stage3 teacher checkpoint
   ▼
Stage4（Mid360 原始点云 + MH-MiTA + AME-2 学生蒸馏）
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

- 教师 Stage1/2/3：训练与回放均把 AME-2 注意力写回 `base_map_scanner`，
  以 187 个高程点显示地形关注区域。
- Stage4 学生：训练与回放均把 AME-2 注意力写回 `head_mid360_scanner`，
  以 5760 个原始射线点显示关注区域。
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
| `rsl_rl/networks/mh_mita.py` | MH-MiTA 地形自注意力 |
| `rsl_rl/networks/ame2_encoder.py` | AME-2 局部/全局地形编码器 |
| `rsl_rl/modules/actor_critic_attention_mid360.py` | 教师策略 |
| `rsl_rl/modules/student_attention_mid360.py` | 学生策略 |
| `rsl_rl/algorithms/attention_distillation.py` | PPO + 蒸馏对齐算法 |
| `rsl_rl/runners/attention_distillation_runner.py` | Stage4 runner |
| `source/isaaclab_rl/isaaclab_rl/rsl_rl/rl_cfg_attention_mid360.py` | 新配置类 |
| `source/isaaclab_rl/isaaclab_rl/rsl_rl/exporter_attention_mid360.py` | 学生 JIT 导出 |
| `train_attention_mid360.py` / `play_attention_mid360.py` | 训练/回放入口 |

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

