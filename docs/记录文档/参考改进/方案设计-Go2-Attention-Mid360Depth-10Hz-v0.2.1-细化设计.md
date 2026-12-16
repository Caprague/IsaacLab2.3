# Go2 Attention Mid360Depth 10Hz — v0.2.1 细化设计

> **日期**: 2026-12-15 | **状态**: 细化设计，待评审
> **前置**: [v0.2.0 问题诊断](../训练总结/方案分析-Go2-Attention-Mid360Depth-10Hz-v0.2.0问题诊断与改进方向.md)

---

## 1. 总览

### 1.1 管线全景

```
┌─ 10Hz 深度帧 ────────────────────────────────────────────────────┐
│                                                                    │
│  depth [5760]                                                     │
│    │                                                               │
│    ├─ PoseEstimator(proprio_history) ──────────────────────────┐  │
│    │     → θ(世界系pitch), φ(世界系roll),                       │  │
│    │       d_x,d_y,d_z(世界系 LiDAR→base 位移, {H}系表达)       │  │
│    │                                                             │  │
│    ├─ RayProjection(depth, θ, φ, d_x, d_y, d_z)                │  │
│    │     p_H = r·R_total(θ,φ)·d_S + d_total                    │  │
│    │     → local_elevation [30×30×1]  ({H}系, max-z 聚合)       │  │
│    │                                                             │  │
│    └─ NeuralElevationPredictor (U-Net + gated residual)         │  │
│          → clean_elev [30×30×1] + uncertainty [30×30×1]         │  │
│          → Fusion → PersistentGrid [30×30×3]                     │  │
│            (elev + unc + age, Probabilistic WTA)                  │  │
└────────────────────┬──────────────────────────────────────────────┘
                     │
┌─ 50Hz 控制步 ─────┼──────────────────────────────────────────────┐
│                    ▼                                               │
│  proprio [45]                                                     │
│    │                                                               │
│    ├─ DisplacementEstimator(proprio_t, proprio_{t-1})            │
│    │     → δx,δy,δz,δψ ({G}系增量)  → accumulate                │
│    │     → warp PersistentGrid                                    │
│    │                                                               │
│    ├─ proprio_emb (MLP: 45→64)                                   │
│    │                                                               │
│  warped_grid [30×30×3] → crop [17×11×3]                          │
│    │                                                               │
│    └─ AME-2 Encoder                                               │
│        ├─ CNN(stride-1) → 187 tokens [187×64]                    │
│        ├─ GlobalPool+MLP → global [64]                           │
│        ├─ MLP(global+proprio_emb) → query [64]                   │
│        └─ MHA(query, 187 keys) → map_emb [64]                    │
│                                                                    │
│  concat(prop_all[270], map_emb[64]) = [334]                      │
│    └─ Actor MLP(334→512→256→128→12) → action                     │
└────────────────────────────────────────────────────────────────────┘
```

### 1.2 与 v0.2.0 的关键差异

| # | v0.2.0 | v0.2.1 |
|---|--------|--------|
| 1 | Image-frame token alignment | World-frame elevation grid (重力对齐) |
| 2 | TerrainTokenPredictor (77→11968) | PersistentGrid + odometry warp |
| 3 | LSIO 压缩本体 | prop_all(270) 直连 Actor |
| 4 | SlotMiTA (单 query) | 标准 MHA (全局+局部) |
| 5 | Dense token cosine | Masked elevation MSE + map_emb MSE |
| 6 | IMU 重力向量直接投影 | PoseEstimator learned 投影参数 |
| 7 | 原始里程计 | DisplacementEstimator learned 位移 |
| 8 | 17×11 固定网格 | 30×30 持久网格 → crop 17×11 |
| 9 | 两阶段训练 | 四阶段渐进训练 |

---

## 2. 坐标约定

| 坐标系 | 符号 | 原点 | z 轴 | x 轴 | 备注 |
|--------|------|------|------|------|------|
| 世界 | {W} | 仿真原点 | 反重力 | 世界 x | |
| Base 机体 | {B} | base 原点 | 沿机体上方 | 沿机体前方 | 随 robot pitch/roll |
| 水平 Base | {H} | 同 {B} | 世界 z (反重力) | base 航向水平投影 | {H} = {B} 去 pitch/roll |
| LiDAR 传感器 | {S} | LiDAR 光学中心 | 传感器上方 | 传感器前方 | 固定于 base |
| 网格 | {G} | 最近深度帧时的 base 位置 | 世界 z | 最近深度帧时的 base 航向 | {G} = {H}(t=0) |

**Base RPY (ZYX 约定)**: $\mathbf{R}_B^W = \mathbf{R}_z(\psi) \cdot \mathbf{R}_y(\theta) \cdot \mathbf{R}_x(\varphi)$

其中 $\psi$ = yaw, $\theta$ = pitch, $\varphi$ = roll。

**LiDAR 安装参数**（来自 `head_mid360_scanner` offset 配置）:

$$\mathbf{t}_{\text{offset}} = (0.28945,\; 0.0,\; -0.04682) \quad \text{[m]，{B} 系}$$

$\mathbf{R}_{\text{offset}}$ = 四元数 `(0.13132, 0.0, 0.99134, 0.0)` 对应旋转矩阵（{S} → {B}）

---

## 3. 数学推导

### 3.1 PoseEstimator — 传感器帧 {S} → 水平 Base 帧 {H}

> **2026-12-16 修正**：θ/φ 不再"全靠网络学"。IMU 投影重力 `g_b = Rᵀ(0,0,−1)` 直接给出解析解
> `θ = asin(g_x)`、`φ = atan2(−g_y, −g_z)`（`g_z` 用单位模约束重建，因为观测 `scale=2, clip±1`
> 把 z 裁死）。实测解析先验 0.024 rad（= 传感器噪声下限），纯学习版 20000 步仍停在 0.05 rad 且有
> 系统偏置。网络只保留 `d_lidar_base` 回归头（以及可选、默认关闭的角度残差）。
> 另注：`proprioception_noised` 的重力三元组下标随环境不同——GRU 环境 `[8:11]`，Attention 环境
> `[6:9]`，由 `gravity_slice` 参数显式传入。


对 Mid360 任一条射线：方向 $\mathbf{d}_S$（由 elevation/azimuth 确定），深度 $r$。

**第一步 {S} → {B}**（已知固定刚体变换）:

$$\mathbf{p}_B = \mathbf{R}_{\text{offset}} \cdot (r \cdot \mathbf{d}_S) + \mathbf{t}_{\text{offset}}$$

**第二步 {B} → {H}**（去 pitch/roll，保留 yaw）:

$$\mathbf{R}_{B \to H} = \mathbf{R}_y(-\theta) \cdot \mathbf{R}_x(-\varphi)$$

其中 $\theta = \text{pitch}_B$，$\varphi = \text{roll}_B$。

**合并**:

$$\boxed{\mathbf{p}_H = \underbrace{\mathbf{R}_y(-\theta) \cdot \mathbf{R}_x(-\varphi) \cdot \mathbf{R}_{\text{offset}}}_{\mathbf{R}_{\text{total}}(\theta,\varphi)} \cdot (r \cdot \mathbf{d}_S) \;+\; \underbrace{\mathbf{R}_y(-\theta) \cdot \mathbf{R}_x(-\varphi) \cdot \mathbf{t}_{\text{offset}}}_{\mathbf{d}_{\text{total}}(\theta,\varphi)}}$$

**PoseEstimator 输出**（5 标量）:

| 符号 | 含义 | GT 来源 |
|------|------|---------|
| $\theta$ | base 世界系 pitch | 仿真 base 四元数 RPY 分解 |
| $\varphi$ | base 世界系 roll | 同上 |
| $d_x, d_y, d_z$ | $\mathbf{R}_y(-\theta)\cdot\mathbf{R}_x(-\varphi)\cdot\mathbf{t}_{\text{offset}}$ 各分量 | 代入 $\theta_{gt}, \varphi_{gt}$ 离线计算 |

> 网络不需要知道 $\mathbf{R}_{\text{offset}}$ 和 $\mathbf{t}_{\text{offset}}$。它直接从 proprio history 学习到 $(\theta, \varphi, d_x, d_y, d_z)$ 的映射。

**投影**: $\mathbf{p}_H$ 的 $(x_H, y_H)$ → grid cell `(floor((x_H+1.5)/0.1), floor((y_H+1.5)/0.1))`，每格取 $\max(z_H)$。

### 3.2 DisplacementEstimator — 网格帧 {G} 中的增量位移

**{G} 定义**（每收到新深度帧时重置）:

- 原点: $\mathbf{P}_B^W(t_0)$ — 深度帧到达时刻的 base 世界位置
- 旋转: $\mathbf{R}_{W \to G} = \mathbf{R}_z(-\psi_0)$，$\psi_0 = \text{yaw}_B(t_0)$

**增量位移**（相邻控制步 $t-1 \to t$）:

$$\boxed{\begin{bmatrix} \delta x \\ \delta y \\ \delta z \end{bmatrix} = \mathbf{R}_z(-\psi_0) \cdot \left(\mathbf{P}_B^W(t) - \mathbf{P}_B^W(t-1)\right)}$$

$$\boxed{\delta \psi = \psi_t - \psi_{t-1}}$$

**累积**（外部累加器）:

$$(\Delta x, \Delta y, \Delta z, \Delta \psi) \gets (\Delta x + \delta x,\; \Delta y + \delta y,\; \Delta z + \delta z,\; \Delta \psi + \delta \psi)$$

每收到新深度帧时归零。

**DisplacementEstimator 输出**（4 标量，增量）:

| 符号 | 含义 | GT 来源 |
|------|------|---------|
| $\delta x, \delta y$ | {G} 中 base 水平位移增量 [m/step] | 仿真连续帧 base 位姿差分 |
| $\delta z$ | {G} 中 base 高度增量 [m/step] | 同上 |
| $\delta \psi$ | {G} 中 base 航向增量 [rad/step] | 同上 |

> **设计选择**：估增量而非总量。增量只需当前+前一帧 proprio (60-d)，总量需要可变长度历史。0.1s 窗口内最多累积 5 步增量，漂移可忽略。

### 3.3 网格 Warp

持久网格在 {G} 中定义，读取时根据累积 $(\Delta x, \Delta y, \Delta \psi)$ 做 warp:

1. **旋转**: grid 绕中心转 $-\Delta\psi$（base 转了 $+\Delta\psi$，grid 内容反向转）
2. **平移**: grid 平移 $(-\Delta x/0.1,\; -\Delta y/0.1)$ cells
3. **双线性插值**重采样
4. **裁剪**: 取 base 正前方 17×11 cells (1.7m×1.1m) → 送入 AME-2 Encoder

> 30×30 持久网格提供边界余量：两次深度帧之间 base 最多移动 5×(0.02s×~2m/s)≈0.2m ≈ 2 cells，远小于 30-17=13 cells 的 margin。

---

## 4. 模块规格

### 4.1 PoseEstimator
```
输入:  proprio history 10 frames×45-d = 450-d
结构:  TemporalConv(Conv1d k3 over time) → 128-d → GlobalAvgPool
       ├─ angle_head: MLP(128→64→2) → θ, φ
       └─ delta_head: MLP(128→64→3) → d_x, d_y, d_z
参数:  ~15K
频率:  10Hz
```

### 4.2 DisplacementEstimator
```
输入:  concat(proprio_t, proprio_{t-1}) = 60-d
结构:  MLP(60→128→64→4) → δx, δy, δz, δψ
参数:  ~12K
频率:  50Hz
```

### 4.3 RayProjection（确定性几何，不可学习）
```
输入:  depth [5760], θ, φ, d_x, d_y, d_z  (来自 PoseEstimator)
预计算 (离线):
  dir_B[i] = R_offset · dir_S[i]  for i=0..5759  (传感器方向→base系)
  grid_x[i], grid_y[i]  (每条射线对应的 grid cell 索引, 基于 dir_B 的方位角)

运行时:
  1. dir_H[i] = R_y(-θ) · R_x(-φ) · dir_B[i]    (base系→水平base系)
  2. endpoint_H[i] = (d_x, d_y, d_z) + r[i] · dir_H[i]
  3. (x_H, y_H, z_H) = endpoint_H[i]
  4. 如果 |x_H|≤1.5 且 |y_H|≤1.5:
       u = floor((x_H + 1.5) / 0.1)
       v = floor((y_H + 1.5) / 0.1)
       grid[u,v] = max(grid[u,v], z_H)
  5. 输出: local_elevation [30×30×1], 未命中 cell = -3 (LIVOX_HOLE)
```

> **符号约定（务必统一，2026-12-16 修正）**：网格存的是**相对 base 的 z**，
> 即地面在 base 下方 → **负值**（俯视 amax 等价于"取每格最高表面"，与 AME-2
> `zr = rel_z` 完全一致）。GT 必须用同一约定（`hit_z − base_z`），**不能**用
> `base_z − hit_z` 的正离地高度：符号相反会让 gated residual 失去"透传"语义，
> 网络需要额外回归一次取负，实测会把台阶抹成斜坡。

### 4.4 NeuralElevationPredictor（浅层 U-Net + gated residual）
```
输入:  local_elevation [30×30×1] (NaN→0, 附 valid_mask [30×30×1] → 实际输入 [30×30×2])
结构:
  Encoder: Conv2d(2→16,k3,s2)→BN→ReLU  # 30→15
           Conv2d(16→32,k3,s2)→BN→ReLU # 15→8
           Conv2d(32→64,k3,s1)→BN→ReLU #  8→8
  Decoder: ConvT2d(64→32,k3,s2,op1)+skip #  8→15
           ConvT2d(32→16,k3,s2,op1)+skip # 15→30
  三路输出 (Conv2d(16→1,k3)): raw_pred, log_var, gate
  Gated:  final = sigmoid(gate)⊙raw + (1-sigmoid(gate))⊙clamp(input, -3, 2)
  gate 偏置初始化 = -2.0  → sigmoid≈0.12，起步即"近似透传"
参数:  ~18K
频率:  10Hz
训练:  β-NLL (β=0.5) + 1.0·L1 + 0.5·水平梯度保持
```

> **为什么 gate 必须从小值起步**：射线投影在"有回波"的 cell 上是几何精确的，
> 网络只需要补洞/补遮挡。若 gate 初值≈0.5，等价于把自身平滑预测按 50% 混进观测
> cell，台阶立刻被磨圆；实测旧权重在观测 cell 上 gate≈0.56、平坦区域仍残留
> 0.23 m 的虚假起伏。偏置 -2 让训练从"透传"出发，只在不可信处学习替换。
>
> **为什么加 L1 + 梯度项**：β-NLL/MSE 对阶跃边缘是"平均解"，最优解就是把
> 0.1 m 台阶回归成 0.1/2=0.05 m 的斜坡。L1 提供中位数解、梯度项逐对约束
> Δpred≈Δgt，两者共同把台阶边缘"钉住"。

### 4.5 PersistentGrid
```
尺寸:  30×30×3 (elev + unc + age)
更新:  10Hz, Probabilistic WTA (AME-2 Eq.6-8)
Warp:  50Hz, 双线性插值 grid shift
读取:  warp → crop 17×11×3 → AME-2 Encoder
```

### 4.6 AME-2 Encoder
```
输入:  cropped_grid [17×11×3] + proprio_emb [64]
结构:
  CNN: Conv2d(3→32,k3,s1)→BN→ReLU → Conv2d(32→64,k3,s1)→BN→ReLU
       → reshape → 187 tokens [187×64]
  Global: AvgPool → MLP(64→128→64) → global [64]
  Query: MLP(concat(global[64], proprio_emb[64])→128→64) → query [64]
  MHA:   query[1×64], key[187×64], val[187×64], 8 heads
  → map_emb [64]
参数:  ~50K
频率:  50Hz
```

### 4.7 Actor MLP
```
输入:  concat(prop_all[270], map_emb[64]) = [334]
结构:  MLP(334→512→256→128→12), ELU, tanh out
参数:  ~260K
频率:  50Hz
```

### 4.8 参数汇总

| 模块 | 参数 | Hz |
|------|------|-----|
| PoseEstimator | ~15K | 10 |
| DisplacementEstimator | ~12K | 50 |
| NeuralElevationPredictor | ~18K | 10 |
| AME-2 Encoder | ~50K | 50 |
| Actor MLP | ~260K | 50 |
| **总计** | **~355K** | |

对比: v0.2.0 学生 567K, GRU 管线学生 ~350K。

---

## 5. 训练策略

### 5.1 四阶段总览

```
阶段1 感知预热 (~1000 it)  ──→  阶段2 策略克隆 (~500 it)  ──→  阶段3 蒸馏联合 (~6000 it)  ──→  阶段4 微调 (~1500 it)

GRU策略(冻结)提供控制        GRU策略(冻结)提供参考动作       Teacher(特权) PPO+蒸馏        Teacher(特权) DR+减蒸馏
  训练: PoseEst+DispEst+U-Net   训练: AME-2 Enc+Actor           训练: 全部学生模块             训练: 全部学生模块
  纯监督学习                    行为克隆                       联合优化                       sim2real
```

### 5.2 阶段 1：感知预热

**冻结**: GRU 管线学生策略（提供控制动作）

**优化**: PoseEstimator, DisplacementEstimator, U-Net

**监督范围**：`height_scanner_full`（`GridPatternCfg(resolution=0.1, size=(2.9, 2.9))`
→ 30×30=900 点，cell 中心 −1.45…+1.45 与 `RayProjection` 网格逐格对齐），
即 **U-Net 输出的 30×30 全域都有 GT**，不再只监督中心 17×11 子窗。
（旧做法只覆盖 187/900 cell，外围 713 cell 完全无约束，实测外围 MAE 1.37 m。）

**损失**:

$$
L_1 = \underbrace{\text{MSE}(\theta,\varphi,d_{xyz})}_{\text{pose}}
+ \underbrace{\text{MSE}(\delta x,\delta y,\delta z,\delta \psi)}_{\text{displacement, reset 帧掩码}}
+ \underbrace{\beta\text{-NLL}(\text{elev}) + \lambda_{L1}\|\text{elev}-\text{gt}\|_1 + \lambda_{g}\|\Delta\text{elev}-\Delta\text{gt}\|_1}_{\text{masked, 30×30 全网格}}
$$

其中 $\lambda_{L1}=1.0,\ \lambda_{g}=0.5$，$\Delta$ 为水平（x/y 相邻 cell）差分。
**reset 帧掩码**：episode 终止时 base 会被瞬移回出生点，位移 GT 会出现数米级跳变
（旧实现直接把位移 loss 顶到 21.9 并污染最终权重），这些样本必须从位移监督中剔除。

**过渡条件**（全部达标 → 阶段 2）:

| 指标 | 阈值 |
|------|------|
| Masked Elev MAE（**30×30 全网格**，含空洞 cell 补全） | < 0.05 m |
| Pitch MAE | < 0.03 rad |
| Roll MAE | < 0.03 rad |
| d_xyz MAE | < 0.02 m |
| δx,δy,δz MAE | < 0.005 m/step |
| δψ MAE | < 0.01 rad/step |

> 全网格口径比旧的 17×11 口径严格得多（近一半 cell 是无回波、纯补全）。若全网格难以压到
> 0.05 m，可采用分层验收：中心 17×11 < 0.04 m 且外围 < 0.08 m。
>
> **为什么用 GRU 策略**: 随机策略下机器人频繁摔倒，地形观测分布极度偏斜。GRU 策略稳定行走，提供正常行走视角的地形数据。

### 5.3 阶段 2：策略克隆

**冻结**: PoseEstimator, DisplacementEstimator, U-Net

**优化**: AME-2 Encoder, Actor MLP

**损失**:

$$L_2 = \underbrace{\text{MSE}(a_\text{student}, a_\text{GRU})}_{\text{行为克隆}} + \lambda_{\text{map}} \cdot \underbrace{\text{MSE}(\text{emb}_\text{student}, \text{emb}_\text{teacher})}_{\text{地图嵌入对齐}}$$

**过渡条件**: Action MSE < 0.05, Map Emb Cosine Sim > 0.8, Terrain Level ≥ 3.0

### 5.4 阶段 3：蒸馏联合训练

**解冻**: 全部学生模块

**损失**:

$$L_3 = L_{\text{PPO}} + \lambda_{\text{act}} L_{\text{action}} + \lambda_{\text{map}} L_{\text{map}} + \lambda_{\text{elev}} L_{\text{elev}} + \lambda_{\text{pose}} L_{\text{pose}} + \lambda_{\text{disp}} L_{\text{disp}} + \lambda_{\text{ent}} H$$

| 项 | 权重 | 说明 |
|----|------|------|
| PPO surrogate | 1.0 | 强化学习 |
| Action MSE | 0.5→0.1 | 跟随教师→自主 |
| Map Emb MSE | 0.1 | 地形理解对齐 |
| Masked Elev MSE | 0.05 | 高程监督 |
| Pose MSE | 0.01 | 姿态(已较准) |
| Disp MSE | 0.01 | 位移(已较准) |
| Entropy | 0.01 | 探索 |

### 5.5 阶段 4：微调

- Action MSE → 0.02, Map Emb MSE → 0.05
- 深度 dropout 0→0.1, 深度延迟 0-2 frames, 本体噪声增强
- DR: 地形粗糙度↑, 摩擦[0.5,1.5], 质量[0.8,1.2]×nominal, push 0→0.3 m/s

---

## 6. 超参数

### 6.1 网络

| 参数 | 值 |
|------|-----|
| 持久网格 | 30×30 (3m×3m, 0.1m/cell) |
| 局部窗口 | 17×11 (1.7m×1.1m, crop from 30×30) |
| 网格通道 | 3 (elev, unc, age) |
| U-Net encoder depth | 2× stride-2 (30→15→8) |
| MHA | 8 heads × 8 dim, 187 keys |
| Actor hidden | [512, 256, 128] |
| prop_all | 270-d (6 frames × 45-d) |

### 6.2 训练

| 参数 | 阶段1 | 阶段2 | 阶段3 | 阶段4 |
|------|-------|-------|-------|-------|
| Iterations | ~1000 | ~500 | ~6000 | ~1500 |
| LR | 1e-3 | 1e-3 | 5e-4 | 1e-4 |
| LR schedule | const | const | cosine | cosine |
| PPO epochs | — | — | 5 | 5 |
| Batch size | 4096 | 4096 | 16384 | 16384 |
| Mini-batch | 1024 | 1024 | 4096 | 4096 |
| γ/λ/ε | — | — | 0.99/0.95/0.2 | 0.99/0.95/0.2 |

---

## 7. 实施计划

### 7.1 文件改动

| 文件 | 操作 | 说明 |
|------|------|------|
| `pose_estimator.py` | **新增** | proprio→θ,φ,d_xyz |
| `displacement_estimator.py` | **新增** | proprio→δx,δy,δz,δψ |
| `ray_projection.py` | **新增** | depth+pose→高程网格 |
| `neural_elevation_predictor.py` | **新增** | U-Net + gated residual |
| `elevation_grid_memory.py` | **新增** | 持久网格 + warp + fusion |
| `ame2_encoder.py` | **新增** | CNN+MHA encoder |
| `student_attention_mid360.py` | **重写** | 新架构集成 |
| `terrain_token_predictor.py` | **删除** | 不再需要 |
| `slot_mita_encoder.py` | **删除** | AME-2 替代 |
| `*_cfg.py` | **修改** | 配置项 |

### 7.2 优先级

| 优先级 | 内容 | 估时 |
|--------|------|------|
| P0 | RayProjection + PoseEstimator + U-Net + PersistentGrid | ~1.5 周 |
| P1 | DisplacementEstimator + AME-2 Encoder + Actor 集成 | ~1 周 |
| P2 | 阶段 1-2 训练 | ~1 周 |
| P3 | 阶段 3-4 训练 | ~1.5 周 |

---

## 8. 风险

| 风险 | 缓解 |
|------|------|
| PoseEstimator 精度不足 | 退化为 IMU 重力向量 + 固定 offset |
| DisplacementEstimator 漂移 | 增大 loss 权重；退化为原始里程计 |
| GRU 策略与本管线运动特征差异大 | 阶段 2 短时间克隆 + map_emb 对齐为主 |
| 四阶段训练周期过长 | 阶段 1/2 共享 buffer；必要时合并 1+2 |

---

## 9. 实施记录（2026-12-16）

### 9.1 实施状态

方案已按 v0.2.1 设计落地到 `v0.2.1` 分支。核心结论：

- **网络组件全部落地**：`PoseEstimator` / `DisplacementEstimator` / `RayProjection` /
  `NeuralElevationPredictor`(U-Net+gated) / `PersistentElevationGrid` / `AME2EncoderGrid`。
- **预热管线落地**：新增 task `Go2-Loco-Elevation-Warmup`（继承 GRU Stage3 学生环境），
  冻结 `model_8000.pt` 运控策略，监督训练高程三网。
- **stage4 学生重写**：`StudentAttentionAME2` 换为几何管线，`AttentionDistillation`
  用 masked elevation MSE 替代 terrain-token 对齐。
- **旧残留清理**：删除 `ame2_encoder.py`(point-set)、`mid360_elevation_completion.py`、
  `depth_token_encoder.py`、`terrain_token_predictor.py`、`lsio_encoder.py` 及对应测试；
  `slot_mita_encoder.py`、`terrain_local_encoder.py` 打弃用标记保留（冻结教师仍依赖）。

### 9.2 三步 Sim 验证结果

| 步骤 | 结果 | 关键输出 |
|------|------|---------|
| 冒烟 | ✅ | 投影有效 cell 比例 0.452，高程 GT 范围 [0.083, 0.752]m |
| 预热训练(64 env/300 step) | ✅ | pose 0.040→0.023，disp 0.023→0.013，elevation MAE ~0.10-0.13，无 NaN |
| stage4 蒸馏(64 env/5 iter) | ✅ | elevation_completion loss 0.112，各蒸馏 loss 正常，terrain_level ~2.8 |

### 9.3 与设计的偏差/修正（重要）

| # | 事项 | 最终定案 |
|---|------|---------|
| 1 | 冻结策略 | 用 `model_8000.pt`（多 env GRU 隐状态管理正确）；`exported/policy.pt` 仅作部署对照 |
| 2 | 预热环境 | 未新建 env cfg 复制 GRU，而是新注册 `Go2-Loco-Elevation-Warmup` 继承 `Stage3Student` |
| 3 | teacher_experiment_name | 修正为 `Go2-Loco-Attention-Walk`（stage3 教师真实目录） |
| 4 | proprio 维度 | GRU 实测 **47-d/帧×6帧**（含 `phase` 2-d），非假设的 45-d；改为从观测动态推断 |
| 5 | stage4 高程年龄通道 | 用真实 `depth_image_age` 广播，而非零占位 |
| 6 | 逻辑修复 | `RayProjection` 过滤 depth=0 无效射线；`warp` 坐标改用 cell 中心对齐避免 0.5 cell 偏移 |
| 7 | 性能 | `RayProjection` 分块投影防 OOM；teacher 蒸馏目标由 3 次 forward 合并为 1 次 |
| 8 | 滞空/持久 grid | `PersistentElevationGrid` 组件已实现并通过单测，但当前 stage4/预热训练用单帧路径，训练 mini-batch 时序与持久状态解耦；部署导出时再启用 |

### 9.4 第二轮修复（2026-12-16 下午，详见修复记录）

首轮 20000 步预热暴露出"外围乱飞 / 台阶变斜坡"，逐项定位后做了 5 处结构性修复：

| # | 问题 | 修复 |
|---|------|------|
| 1 | `mid360_depth` 存的是 `2·log(1+10r)/log(26)·2.5`（**对数压缩 + ×2**，r=0.4 m 读作 2.47），高程前端当米制用 → 纯投影误差 1.18 m；另有 `max_range_m=2.5` 外回波置 0 | 高程管线改用米制 `mid360_depth_raw`（`log_k=0, max_range_m=10, scale=1`），与冻结策略的压缩项并存；Attention 环境（teacher/critic 不含深度）直接把 `Mid360Depth` 改米制 |
| 2 | 只监督中心 17×11（187/900 cell） | `height_scanner_full` 3 m×3 m @0.1 → 30×30 全网格监督（预热 + stage4） |
| 3 | GT 用正离地高度，与网格 z 符号相反，破坏 gated 透传 | GT 统一为 `hit_z − base_z`（负值） |
| 4 | PoseEstimator 时间平均 + 全靠学习，0.05 rad 卡死 | 因果 Conv + 重力解析先验（0.024 rad） |
| 5 | U-Net 两级 stride-2（最细 8×8=0.4 m）无法表示一格台阶；门控被空洞 cell 拉到 ≈1 | 单级 stride-2 + 全分辨率解码；有效性感知 gated residual（`final = valid·blend + (1−valid)·raw`）+ 门控透传惩罚 |

另修：位移 GT 剔除 reset 帧（旧实现末期 `displacement_loss` 冲到 21.9）。

本地 8 env / 24 帧（seed 1234）对比（旧 20000 步 ckpt vs 新 **1500 步** ckpt）：

| 指标 | 旧 | 新 |
|------|----|----|
| 全网格 MAE | 1.100 m | **0.088 m** |
| 外围 MAE | 1.369 m | **0.101 m** |
| 纯几何投影误差（观测 cell） | 1.18 m | **0.093 m** |
| 平坦区虚假起伏 | 0.232 m | **0.019 m** |
| 梯度比 pred/gt | 5.72 | **0.949** |
| 位姿误差 pitch/roll | 0.044 / 0.056 rad | **0.025 / 0.024 rad** |

> 结构变更后 v1~v3 的 `warmup_*.pt` 不再兼容，stage4 必须用 v4 预热权重。

> **深度观测双流（决策 2026-12-16）**：`mid360_depth` 保留为 GRU 策略特征（`2·log(1+10r)/log(26)·2.5`，
> 仅预热阶段的冻结策略使用）；几何链路一律使用米制 `mid360_depth_raw`（`log_k=0, max_range_m=10,
> scale=1, clip=(0,10)`，5761 维）。联合蒸馏环境将删除原压缩项并把组名统一为 `mid360_depth_raw`，
> 教师/critic 组不含深度，故不影响 stage3 教师 checkpoint。

### 9.5 遗留项

- **RolloutStorage float32 全量观测**是训练服务器 OOM 的最大隐患（4096 envs 约 5.6GB），
  本次按用户要求未改动；迁移后若批量上不去再行优化（float16 存储 or 降 num_steps_per_env）。
- stage4 蒸馏与高程网络联合训练已跑通小规模，完整收敛训练待训练服务器执行。
