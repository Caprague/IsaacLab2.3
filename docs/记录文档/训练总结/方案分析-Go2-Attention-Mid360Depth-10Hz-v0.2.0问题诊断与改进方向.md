# 方案分析：Go2-Attention-Mid360Depth-10Hz v0.2.0 问题诊断与改进方向

> **日期**: 2026-12-15
> **状态**: 方案分析，待评审后实施
> **适用**: `Go2-Loco-Attention-Walk-Mid360Depth-10Hz` 管线 v0.2.0
> **参考**: AME-2 (2601.08485)、AME-1 (2506.09588)、GRU 管线成功经验

---

## 一、v0.2.0 问题诊断

### 1.1 与 GRU 管线的对照

GRU 管线（`Go2-Mid360Depth-10Hz-GRU`）能达到 terrain_level ≈ 5.5，其成功要素：

| 要素 | GRU 做法 | v0.2.0 做法 | 问题 |
|------|---------|------------|------|
| 教师/学生复杂度 | 简单 MLP (512/256/128) | ActorCriticAttention (MHA + MoE) | 过于复杂 |
| 本体→Actor 路径 | prop_all(282) 直连 actor MLP | LSIO(450→64)→SlotMiTA→actor | 路径过长且曲折 |
| 对齐目标 | 32-d latent（全局压缩） | 187×64 = 11,968-d tokens（密集） | 目标过密、大量无效单元 |
| 空间对齐 | 全局 pooling，天然免于坐标问题 | depth CNN tokens (图像空间) → 对齐 teacher tokens (世界空间) | **核心空间失配** |
| 10→50Hz | GRU 时序建模，单帧 prop 输入 | TerrainTokenPredictor 从 64-d state 预测 11,968-d | 极度欠定 |
| 注意力 | 不需要（全局特征已足够） | SlotMiTA (8 slots, top-k routing) | 单 query 场景收益低 |

### 1.2 五个核心问题

**问题一：空间失配（最根本）**

教师的 17×11 地形 tokens 是**世界坐标系下重力对齐的高程扫描**——在仿真中通过垂直向下射线投射得到，始终与世界水平面平行。

学生的 DepthTokenEncoder 处理的是 Mid360 深度图——**图像坐标系下的极坐标距离值**，经过 CNN + AdaptiveAvgPool2d 强行 resize 成 17×11 网格。这个网格里的每个 "token" 对应的是图像上的某块区域，而非世界中的固定位置。

当机器人 roll/pitch 变化时，同一个世界位置的 terrain cell 在深度图上会映射到完全不同的像素。CNN 被要求隐式地学习这种投影几何变换——这是极其困难的。

```
教师 token[i]: 世界位置 (x_i, y_i) 处的地形高度（重力对齐）
学生 token[i]: 深度图第 i 块区域的 CNN 特征（图像空间）
→ 两者不是同一个东西，强行对齐只会让网络困惑
```

**问题二：10→50Hz 预测欠定**

TerrainTokenPredictor 从 64-d state embedding + 12-d action + 1-d age = 77-d 输入，去预测 187×64 = 11,968 个值。信息压缩比 ~155:1，这是一个极度欠定的回归问题。

GRU 管线的做法不同：它不是预测密集 tokens，而是用 GRU 维护一个 256-d 隐状态，从中解码出两个紧凑的 latent (32-d height + 32-d priv)，然后在**自己的 latent 空间**里与教师对齐。预测目标是 64-d，不是 11,968-d。

**问题三：本体感知路径过长**

v0.2.0 的数据流：
```
proprio [B,10,47] → LSIO [B,64] → (作为 query 的一部分)
                                → TerrainTokenPredictor (condition)
                                → SlotMiTA (query_proj)
                                → concat(map_emb, state_emb) → actor MLP
```

本体信息从原始 47-d/step 被 LSIO 压缩为 64-d 后，又经过多层网络才到达 actor。对于一个依赖快速本体反馈的运动控制任务，这条路径太长。

GRU 管线的做法：prop_all (282-d，6 帧拼接，无压缩) **直接喂给** actor MLP 的第一层。

**问题四：SlotMiTA 过度设计**

SlotMiTA 的核心价值是**多 query 路由**：多个 slot 各自关注不同的地形区域。但 v0.2.0 只用了 `routed_slots=1` —— 单 query。此时 SlotMiTA 退化为一个带 slot-encoded key 的交叉注意力，等价于标准 MHA + 额外的 SlotEncoder 开销。

SlotEncoder 本身还要做一次 slot self-attention + FFN，这增加了参数量和计算量，但单 query 场景下没有带来实际收益。

**问题五：密集 token cosine 对齐**

```python
terrain_token_alignment = mean_valid(1 - cosine(predicted_tokens, teacher_tokens))
```

在当前实现中，`valid` 来自 depth 的 support mask。但教师的 187 个 tokens 覆盖整个 17×11 网格，其中有大量 grid cell 是远距离或机器人后方的未观测区域。对这些未观测区域的 token 做 cosine 对齐相当于在噪声上做回归——模型被要求对齐它根本没见过的区域。

### 1.3 问题因果关系

```
空间失配 (根本原因)
  ├→ 密集 token 对齐无效 (症状)
  ├→ 10→50Hz 预测更加困难 (放大因素)
  └→ 迫使 TokenPredictor 承担过重的隐式几何变换任务

LSIO 压缩 + 长路径
  └→ 本体信息到达 actor 时已严重衰减

SlotMiTA 过度设计
  └→ 增加训练难度和参数量，无实际收益
```

---

## 二、AME-2 的关键启示

AME-2 是 ETH RSL 最新的感知运动工作，在四足 (ANYmal-D) 和双足 (TRON1) 上都验证了敏捷性和泛化能力。其设计中有几个对当前管线有直接参考价值的设计选择。

### 2.1 AME-2 的建图流水线（非 SLAM，轻量几何 + 学习）

AME-2 的建图流水线是**轻量几何投影 + 学习式补全**，不是传统 SLAM：

```
深度点云 → 投影到局部 2D 网格 (纯几何, 已知内参+姿态)
         → 浅层 U-Net 预测高程 + 不确定性 (学习)
         → 里程计融合到全局网格 (概率胜者通吃, 非优化)
         → 查询机器人周围的局部网格 → 输入策略
```

关键设计选择：
- **显式几何投影**：用已知的相机内参和机器人姿态，把深度点投影到世界坐标系网格。这不是 SLAM，只是坐标变换（约 5 行代码）。
- **U-Net 补全 + 去噪**：投影后的局部网格有空洞（遮挡），用浅层 U-Net (gated residual) 预测每格的高程值和不确定性，选择性信任清晰区域、补全遮挡区域。
- **概率融合而非优化**：融合用概率胜者通吃策略，不需要位姿图优化或回环检测。
- **仿真和真实运行同一套建图代码**：训练时就在线建图，直接缩小 sim2real gap。

### 2.2 AME-2 编码器：全局+局部注意力

```
高程图 [L×W×d_map]
  → CNN → 逐点局部特征 [L×W×d_feat]
  → GlobalPool + MLP → 全局特征 [d_global]
  → MLP(全局特征 + 本体嵌入) → query
  → MHA(query, 局部特征, 局部特征) → 加权局部特征
  → concat(全局特征, 加权局部特征) → 地图嵌入 [d_map_emb]
```

与 v0.2.0 SlotMiTA 的关键区别：
- AME-2 使用**标准 MHA**，不引入额外的 slot 机制
- AME-2 显式区分**全局特征**（地形类型）和**局部特征**（地形细节）
- 全局特征帮助策略判断"我现在在什么类型的地形上"，从而调整运动模式
- 注意力根据全局上下文动态选择关注哪些局部区域

### 2.3 AME-2 的学生训练

```
教师：真实高程图 + 简单 MLP 本体编码器 → AME-2 Encoder → MLP → 动作
学生：神经建图（在线） + LSIO 本体编码器 → AME-2 Encoder → MLP → 动作
损失：PPO + 动作蒸馏 MSE + 地图嵌入 MSE
```

关键点：AME-2 的教师和学生使用**相同的 AME-2 Encoder 架构**，只是输入地图的来源不同（真实 vs 神经建图）。对齐发生在**地图嵌入**层面（64-d），不是密集 token 层面。

---

## 三、纯端到端方案可行性分析

### 3.1 问题本质

深度图是**图像空间**的极坐标距离测量。地形理解需要在**世界空间**的笛卡尔坐标中推理。这两者之间的桥梁是**相机的 6-DoF 位姿**——包括位置 (x,y,z) 和朝向 (roll, pitch, yaw)。

"纯端到端"意味着让网络隐式地学习这个坐标变换。这要求网络：
1. 从深度图像素位置推断其对应的世界坐标（需要隐式理解相机模型和当前姿态）
2. 在多帧之间聚合不同视角的观测（需要隐式理解帧间运动）
3. 处理遮挡和缺失区域（需要隐式理解 3D 几何）

实际上，这是在让一个几百 KB 的 CNN 去学习投影几何——人类花了几百年才形式化的数学。**可以学吗？** 理论上可以（万能逼近定理），但需要海量训练数据和极大的网络容量。

### 3.2 为什么不建议完全纯端到端

| 方法 | 需要学习的内容 | 困难程度 |
|------|---------------|---------|
| 纯端到端 | 投影几何 + 帧间运动 + 遮挡推理 | 极高 |
| AME-2 式 (几何投影 + 学习后处理) | 去噪 + 补全 + 地形理解 | 中等 |
| GRU 式 (全局 latent + 时序) | 时序融合 + 隐式地形表征 | 中等偏低 |

AME-2 和 GRU 的成功恰恰说明：**把几何确定的部分交给几何，把不确定/难建模的部分交给学习**，是当前最有效的方法。

### 3.3 什么叫"不用 SLAM"——划清边界

"不用 SLAM"的合理边界：

| 操作 | 性质 | 是否 SLAM | 是否应该用 |
|------|------|----------|-----------|
| 深度射线 → 世界坐标（已知相机内参 + IMU 重力） | 确定性几何变换 | ❌ 不是 | ✅ 应该用 |
| 帧间里程计积分（IMU + 关节编码器） | 传感器融合 | ❌ 不是 SLAM | ✅ 已经在上层运行 |
| 位姿图优化 | 全局优化 | ✅ 是 SLAM | ❌ 不需要 |
| 回环检测 | 特征匹配 | ✅ 是 SLAM | ❌ 不需要 |
| 点云配准 (ICP/NDT) | 局部优化 | ⚠️ 边界 | ❌ 可以用学习替代 |
| 高程图滤波 (卡尔曼/中值) | 经典滤波 | ❌ 不是 | ⚠️ 可以用学习替代 |

**结论**：深度投影（利用重力向量做射线投射）与里程计积分都只是传感器数据的确定性变换，不是 SLAM。这些操作的计算量可以忽略不计（投影 5760 个点 < 0.1ms）。

### 3.4 可以做得多"端到端"

在"不用 SLAM"的前提下，可以做到的最"端到端"方案：

```
方案 D（最端到端）：Latent Terrain Memory
  depth → CNN → latent features
         → cross-attention 写入 persistent latent memory (world-frame)
  control: read from memory → attention → actor
  几何使用：仅用重力向量对齐 depth CNN 的输入（circular shift of range image）
  无显式网格，无投影，无融合公式
```

```
方案 C（推荐）：Neural Elevation Grid (AME-2 式简化)
  depth → 重力投影到局部网格（确定性几何, ~5行代码）
       → CNN 预测 elevation + uncertainty（学习）
       → 概率融合到持久全局网格（学习/启发式）
  control: 查询局部网格 → AME-2 Encoder → actor
  几何使用：重力投影 + 里程计 warp
```

```
方案 B（中间态）：World-Frame Feature Grid
  depth → CNN → image features
       → 按射线几何投影到 world-frame feature grid（确定性几何）
       → GRU/learned 更新每个 grid cell 的 feature
  control: 查询局部 feature grid → MHA → actor
  几何使用：重力投影 + 里程计 warp
```

```
方案 A（当前 v0.2.0）：Image-Frame Token Alignment
  depth → CNN → image tokens → AdaptiveAvgPool → align to world tokens
  几何使用：无（全靠网络隐式学习）
  → 已证明效果差
```

---

## 四、推荐方案：Neural Elevation Grid + AME-2 Encoder

### 4.1 整体架构

```
                    ┌─────────────────────────────────────┐
                    │         Persistent World Grid        │
                    │   ┌──────────────┬──────────────┐   │
                    │   │ elevation [H×W]│ uncertainty  │   │
                    │   │              │ [H×W]        │   │
                    │   └──────┬───────┴──────┬───────┘   │
                    │          │              │            │
                    │    odometry warp    measurement      │
                    │    (50Hz, grid       fusion          │
                    │     shift)          (10Hz)           │
                    └─────────────────────────────────────┘
                              ↑ warp         ↑ update
                              │               │
    ┌──────────┐     ┌────────┴──────┐  ┌────┴───────────┐
    │  actor   │ ←── │ AME-2 Encoder│  │ Neural Elevation│
    │  MLP     │     │ (attention)   │  │ Predictor (CNN) │
    └──────────┘     └──────────────┘  └────────────────┘
         ↑                                   ↑
    ┌────┴────────────────┐         ┌───────┴──────────┐
    │ prop_all [B,282]    │         │ depth → ray cast  │
    │ (6-frame history,   │         │ → local grid      │
    │  no LSIO compress)  │         │ (gravity-aligned) │
    └─────────────────────┘         └──────────────────┘
```

### 4.2 各模块详解

#### 4.2.1 深度→局部网格投影（确定性几何，非 SLAM）

```
输入：Mid360 depth image [5760], IMU gravity vector
输出：局部高程网格 [17×11×3] (height, valid_mask, ray_count)

步骤：
1. 根据 Mid360 的固件参数（16 线, 1° 水平分辨率），
   计算每条射线的方向向量（在传感器坐标系中）
2. 用 IMU 重力向量将射线方向转到世界坐标系
   （仅需重力向量，不需要完整位姿，不需要里程计）
3. 根据深度值计算射线终点在世界坐标系中的位置
4. 投影到以机器人为中心的局部网格（网格与世界水平面平行）
5. 每格取 max-z（和教师的高程扫描方式一致）
```

**关键**：这只用了重力向量，不需要里程计，不需要 SLAM。重力向量是 IMU 的原始输出（200Hz），零计算成本。

#### 4.2.2 Neural Elevation Predictor（浅层 U-Net + Gated Residual，学习）

```
输入：局部高程网格（几何投影后） [17×11×1]  (仅 height，mask 由 NaN 隐式表示)
输出：补全高程 [17×11×1] + 不确定性 [17×11×1]

结构：浅层 U-Net + gated residual（同 AME-2 Section V-B）
  Encoder: 3 层 Conv2d + stride-2 下采样 (1→16, 16→32, 32→64)
  Bottleneck: 64-d, 3×3 grid
  Decoder: 3 层转置卷积上采样 + skip connection 拼接
  三路输出头 (各为 Conv2d→1):
    ├─ raw_pred [17×11×1]     — 原始高程预测
    ├─ log_variance [17×11×1]  — 不确定性 (log-σ²)
    └─ gate [17×11×1]          — 门控图 (sigmoid)

  Gated Residual (核心机制):
    final_elevation = gate ⊙ raw_pred + (1 - gate) ⊙ input
    其中 ⊙ 表示逐元素乘。gate→0 时信任原始投影值（精确区域）；
    gate→1 时用网络预测覆盖（遮挡/噪声区域）。

  参数量：~15-25K

训练：β-NLL loss (β=0.5)
  L = (|pred - gt|² / σ² + log σ²) · stopgrad(σ^(2β))
  在随机地形数据上预训练或与策略联合训练。β<1 降低难样本的权重，
  避免在极高不确定性区域上过度惩罚。
```

**设计要点**：
- **Skip connections** 让 decoder 可引用 encoder 的低层空间细节，对空洞补全和边界去噪至关重要
- **Gated residual** 实现"选择性信任"：清晰区域保留几何投影值，遮挡区域网络补全
- **不确定性估计** 需要多尺度感受野，U-Net 结构天然适合这种上下文推理
- 纯 CNN（无 skip + 无 gate）会不分青红皂白对所有 cell 做变换，无法区分可靠/不可靠区域

#### 4.2.3 持久机器人中心网格 + 概率融合

```
机器人中心持久网格：31×31（覆盖机器人周围 ~3m×3m，分辨率 ~10cm）

> **说明**："全局"是相对于单帧局部网格 (17×11) 而言，而非 SLAM 意义上的世界固定地图。
> 网格始终以机器人为中心，随机器人移动而滑动——里程计 warp 平移网格，新 region 进入边界，
> 已离开的 region 被丢弃。跨时间步持久保持，累积多帧观测。
内存：elevation [31×31] + uncertainty [31×31] + age [31×31]

更新（10Hz，收到新深度帧时）：
  对每个 grid cell (u,v)：
    新测量 h_new, σ²_new（来自 Neural Elevation Predictor 输出）
    旧值 h_old, σ²_old
    融合（概率胜者通吃，同 AME-2 Eq.6-8）

读取（50Hz，每个控制步）：
  1. 用里程计增量 (Δx, Δy, Δψ) warp 网格
     （双线性插值 shift，非 SLAM，是简单的 grid 操作）
  2. 裁剪机器人周围 17×11 窗口
  3. 拼接 [elevation, uncertainty, age] → [17×11×3]
  4. 送入 AME-2 Encoder
```

#### 4.2.4 AME-2 Encoder（标准 MHA，替代 SlotMiTA）

```
输入：局部网格 [17×11×3] + 本体嵌入 [64-d]
输出：地图嵌入 [64-d]

流程（与 AME-2 Fig.3 一致）：
  grid → CNN → 局部特征 [187×64]
       → GlobalAvgPool + MLP → 全局特征 [64]
  
  query = MLP(全局特征 + 本体嵌入)  # 单 query
  MHA(query, 局部特征, 局部特征) → 加权局部特征 [64]
  
  concat(全局特征, 加权局部特征) → MLP → 地图嵌入 [64]
```

与 SlotMiTA 对比：
| 项目 | SlotMiTA (当前) | AME-2 MHA (推荐) |
|------|----------------|-------------------|
| 参数量 | ~150K | ~50K |
| 计算量 | 高 (slot encoding + routing) | 低 (标准 MHA) |
| 单 query 效率 | 低 (slot 机制冗余) | 高 (原生单 query) |
| 全局上下文 | 无显式全局特征 | 显式全局 + 局部分离 |
| 可解释性 | 困难 | 高 (attention map 可视化) |

#### 4.2.5 Actor MLP

```
输入：prop_all [282] + map_embedding [64] = [346]
结构：MLP(346→512→256→128→12)
```

**关键变化**：prop_all 直连 actor，不再经过 LSIO 压缩。这与 GRU 管线一致——本体信息的路径最短。

评价值（critic）仍然可以使用特权观测（噪声本体 + 高度扫描 + 特权信息），这是标准的非对称 actor-critic 做法。

### 4.3 损失函数

```
L = L_PPO + λ_act * L_action_MSE + λ_map * L_map_embed_MSE
    + λ_elev * L_masked_elevation_MSE

L_action_MSE = MSE(student_action, teacher_action)
L_map_embed_MSE = MSE(student_map_emb, teacher_map_emb)
L_masked_elevation_MSE = masked MSE(student_elevation, teacher_elevation)
                         # 只在 observed cells 上计算
```

**不再使用** `terrain_token_alignment`（密集 token cosine）——改为在 elevation grid 层面的 masked MSE，只对齐有观测的 grid cell。

### 4.4 为何这样能解决 10→50Hz 问题

当前 v0.2.0 的 10→50Hz 是通过 TerrainTokenPredictor 预测 11,968 个 token 值——极度欠定。

推荐方案中，10→50Hz 通过**持久网格 + 里程计 warp** 解决：
- 10Hz：新深度帧 → 更新全局网格（measurement fusion）
- 50Hz：里程计增量 → warp 网格（纯几何 grid shift）→ 读取局部窗口

不需要"预测"——只需要在已知的网格上做空间平移。里程计 warp 是确定性操作，不引入新的不确定性。对于被遮挡或从未观测的 grid cell，其 uncertainty 保持高位，AME-2 Encoder 的注意力自然会降低对这些区域的权重。

### 4.5 学生训练流程

```
第一阶段（warmup, ~500-1000 iter）：
  - 冻结 Neural Elevation Predictor（U-Net，或用预训练权重）
  - 仅优化 AME-2 Encoder + Actor MLP
  - 损失：L_action_MSE + L_map_embed_MSE
  - 大学习率 (1e-3)

第二阶段（联合训练）：
  - 解冻所有学生模块
  - 损失：L_PPO + L_action_MSE + L_map_embed_MSE + L_masked_elevation_MSE
  - 正常学习率 (5e-4)

第三阶段（微调）：
  - 减小 PPO 权重，增大蒸馏损失权重
  - 关闭深度 dropout → 适应真实传感器
```

### 4.6 与 GRU 方案和 AME-2 的对比

| 维度 | GRU 管线 | AME-2 原版 | 推荐方案 |
|------|---------|-----------|---------|
| 地形表征 | 全局 32-d latent | 高程网格 31×31 | 高程网格 31×31 (持久) |
| 外部感知编码器 | StudentDepthCNN(32-d) | AME-2 Encoder (MHA) | AME-2 Encoder (MHA) |
| 时序 | GRU(256-d) | 持久网格 (概率融合) | 持久网格 (概率融合) |
| 本体→Actor | prop_all(282) 直连 | proprio_emb(64) concat | prop_all(282) 直连 |
| 注意力 | 无 | 全局+局部 MHA | 全局+局部 MHA |
| 10→50Hz | GRU 隐状态 | 里程计 warp | 里程计 warp |
| 对齐目标 | 32-d latent (全局) | 64-d map emb | 64-d map emb + masked elev |
| 部署端到端程度 | 高（深度→CNN→GRU→actor） | 中（深度→投影→CNN→融合→encoder→actor） | 中（同 AME-2，但投影只用重力） |

**推荐方案的核心优势**：
1. 彻底解决空间失配——网格是世界系、重力对齐的，与教师一致
2. 10→50Hz 通过 warp 而非预测，天然可靠
3. 本体直连 actor，信息路径最短
4. 标准 MHA 替代 SlotMiTA，更简洁高效
5. 对齐发生在网格和嵌入层面，不过度约束

---

## 五、进一步"端到端化"的可能方向（可选探索）

如果推荐方案验证成功后，可以考虑进一步减少几何依赖：

### 5.1 Learned Projection（方案 D）— 对应阶段 1.5

**可参考工作：DPL (Sun et al., 2025, RSS 2026 under review)** [arxiv.org/abs/2510.07152](https://arxiv.org/abs/2510.07152)

DPL 在双足人形机器人上验证了 learned projection + 显式 heightmap 的路线：
```
depth image → CNN encoder → 压缩空间特征
proprioceptive history → MLP → query tokens
→ Cross-Attention Transformer (proprio 做 query, depth 做 key/value)
→ GRU 时序融合
→ 粗略 heightmap 预测 (MSE 监督)
→ 条件 U-Net 细化 (L1 监督)
```

关键区别：DPL **不用射线几何投影**，而是让 cross-attention 隐式学习 depth pixels → world heightmap 的映射。
但它仍然输出**显式 heightmap** 作为中间表征，不是完全隐式的。这验证了渐进路线的合理性。

我们的对应方案：
```
不用显式 elevation grid，改用 persistent latent feature grid：

depth → CNN → features [31×31×64] (直接预测 world-frame features)
              → GRU/learned 更新持久 latent grid [31×31×64]
control: latent grid → attention → actor

投影步骤可以内化到 CNN 中：
  - depth pixels 经过 1×1 conv + positional encoding（每个像素的射线方向）
  - 然后 reshape + grid_sample 到 world frame
  - 这本质上是 learned projection
```

可行性：DPL 已验证了这条路的可行性。需要更多训练数据但相比完全隐式方案更可控。适合在推荐方案成功后的下一步探索。

### 5.2 完全隐式方案（方案 E，最大胆）— 对应渐进路线阶段 2

**可参考工作 A：LocoMamba (Xue et al., 2025)** [arxiv.org/abs/2508.11849](https://arxiv.org/abs/2508.11849)

```
depth image → compact CNN → spatial feature map → patchify → visual tokens [N×D]
proprioceptive → MLP → proprio token [1×D]
→ concat → Mamba SSM stack (selective state-space scan)
→ 直接输出动作
```

完全无显式网格，无投影，无世界坐标系。Mamba SSM 通过序列扫描在 token 间隐式建模空间关系。

**可参考工作 B：RMA 深度视觉变体 (Kumar et al., RSS 2021 + 后续工作)**

原始 RMA 用 ConvNet → RNN 直接从深度图映射到 latent，在 latent 空间中与特权教师对齐。

我们的对应方案：
```
depth → CNN → flat latent
      → cross-attention with learned world-frame queries → terrain tokens
      → MHA → actor

无显式网格，无投影，全靠 attention 隐式学习空间关系
类似 Perceiver IO 的设计
```

可行性：LocoMamba 已初步验证，但 sim2real gap 较大，训练难度高。Perceiver 类架构需要海量数据才能收敛到合理的隐式空间推理。不建议作为首选。

### 5.3 渐进式端到端路线

```
阶段 1 (当前推荐)：几何投影 + 学习后处理 + 持久网格
   参考：AME-2 (ETH RSL, Science Robotics 2025)
   特征：射线几何投影 → U-Net 去噪 → 持久网格 → MHA → Actor
   已验证：ANYmal-D (四足) + TRON1 (双足)

阶段 2 (成功后)：learned projection (CNN 内化投影)
   参考：DPL (Sun et al., 2025)
   特征：CNN + Cross-Attention 隐式学习 depth→world 映射，仍输出显式 heightmap
   已验证：双足人形机器人

阶段 3 (远期末)：完全隐式方案 (attention/SSM-only)
   参考：LocoMamba (Xue et al., 2025)
   特征：无网格、无投影、无世界坐标系，Mamba SSM 隐式建模空间关系
   已验证：初步 (Go2 仿真)
```

每个阶段验证成功后再推进下一阶段，降低风险。
AME-2 → DPL → LocoMamba 恰好形成一条从几何到隐式的完整光谱。

---

## 六、实施建议

### 6.1 文件改动范围

| 模块 | 操作 | 说明 |
|------|------|------|
| `depth_token_encoder.py` | 改造 | 改为 NeuralElevationPredictor (grid→grid CNN) |
| `terrain_token_predictor.py` | **删除** | 不再需要预测密集 tokens |
| `slot_mita_encoder.py` | **删除** | 替换为 AME-2 Encoder |
| `student_attention_mid360.py` | 重写 | 新架构：grid memory + AME-2 Encoder + actor |
| `go2_loco_attention_walk_mid360_depth_10hz_cfg.py` | 修改 | 增加 depth→grid 投影的参数配置 |
| `attention_distillation.py` | 修改 | 调整损失函数（移除 token cosine，增加 elev MSE） |
| `attention_distillation_runner.py` | 修改 | 适配新的模块接口 |
| 新增 `elevation_grid_memory.py` | 新增 | 持久机器人中心网格 + warp + 融合 |
| 新增 `ame2_encoder.py` | 新增 | AME-2 Encoder（全局+局部 MHA） |
| 新增 `neural_elevation_predictor.py` | 新增 | 浅层 U-Net (gated residual) 去噪补全 |
| 测试文件 | 新增/修改 | 各模块的单元测试 |

### 6.2 分阶段实施

**P0（1-2 天）：修复本体路径 + 简化注意力**
- actor 改为 prop_all 直连（去掉 LSIO→actor 路径中的压缩）
- SlotMiTA 替换为标准 MHA
- 移除 `terrain_token_alignment` 密集 cosine loss
- 重新启用 self-hit 过滤
- 目标：验证简单修改是否已能改善训练

**P1（3-5 天）：引入重力对齐的高程网格**
- 实现 depth→世界坐标投影（仅用重力向量）
- 实现 NeuralElevationPredictor（浅层 U-Net + gated residual）
- 教师 tokens 改为从真实高程网格提取（而非直接使用 mapScans 展平）
- 学生对齐目标改为 masked elevation MSE + map embedding MSE
- 目标：解决空间失配问题

**P2（~1 周）：持久网格 + 里程计 warp**
- 实现持久机器人中心网格（31×31, ~3m×3m）
- 实现里程计 warp（50Hz grid shift）
- 实现概率融合（10Hz update）
- 实现 AME-2 Encoder（全局+局部 MHA）
- 目标：解决 10→50Hz 问题

**P3（可选探索）：learned projection**
- 用小的 MLP 替代显式几何投影
- 对比显式投影 vs 学习投影的效果差异

### 6.3 验证方式

- 模块级单元测试（`source/isaaclab_rl/test/`）
- 小规模训练（512 envs, 1000 iters）快速验证架构可行性
- 与 GRU 管线对标 terrain_level 曲线
- 部署到真实 Go2 验证 sim2real 迁移

---

## 七、总结

v0.2.0 的核心问题是**空间失配**——试图让图像空间的 CNN 特征直接对齐世界空间的高程 tokens，中间没有任何几何信息桥接。

解决方案不是抛弃深度学习走回传统 SLAM，而是在**"用几何做它能高效做的事，用学习做几何做不好的事"**的边界上找到最优平衡点：

- **几何负责**：深度投影（重力向量 + 射线投射）、里程计 warp（grid shift）——这些都是确定性变换，零学习成本
- **学习负责**：去噪补全（CNN）、地形理解（AME-2 Encoder）、注意力聚焦（MHA）、运动控制（Actor MLP）

这不是"不够端到端"的妥协——这是目前领域内最优方法（AME-2、PBF、DreamWaQ++）的共同设计哲学。纯端到端在这个问题上目前尚无成功先例，且理论上存在根本性困难（隐式学习投影几何）。

AME-2 证明了即使在 ETH 的顶级实验室，也是选择了"轻量几何 + 学习"的混合路线，而非强行端到端。

---

## 八、关键启发与设计哲学

### 8.1 AME-2 给我们的三个核心启发

**启发一：「投影」不是「SLAM」——不要混淆几何变换与状态估计**

AME-2 建图流水线的第一步是"深度点云投影到局部网格"。这是一个纯几何操作：已知相机内参和当前姿态，三角求交——高中数学，5 行代码，< 0.1ms 耗时。这不是 SLAM，不需要优化，不需要特征匹配，不需要回环检测。

我们 v0.2.0 的设计试图跳过这一步，让 CNN 隐式学习投影几何，结果就是空间失配——整个管线的根本问题。

**启发二：「持久网格 + 里程计 warp」比「帧间预测」更优雅地解决多频率问题**

AME-2 的学生输入是 10Hz 深度 + 50Hz 控制。它不试图 "预测" 中间帧——它维护一个持久的世界网格，每收到新深度就更新，每个控制步就用里程计做一次 grid shift 然后读取。这个思路直接、可靠、零学习成本。

我们 v0.2.0 的 TerrainTokenPredictor 试图从 77-d 输入预测 11,968-d 输出，155:1 的信息压缩比——本质上是要求网络做不可能的事。

**启发三：「全局 + 局部注意力」比「slot routing」更适合单 query 地形理解**

AME-2 Encoder 的设计非常清晰：
- CNN 提取局部特征（每个 grid cell 的地形细节）
- GlobalPool 提取全局特征（整体地形类型）
- 全局特征 + 本体状态 → query → 与局部特征做 MHA

这个设计的优雅之处在于：全局特征回答 "这是什么地形"（楼梯？碎石？斜坡？），query 回答 "我现在什么状态、要去哪里"，MHA 回答 "哪些局部区域对我现在最重要"。三个问题被显式分离，各司其职。

SlotMiTA 试图用一个 SlotEncoder 统一处理所有这些——在单 query 场景下引入了不必要的复杂度。

### 8.2 设计哲学：几何与学习的边界

成功方案（AME-2、PBF、DreamWaQ++、GRU 管线）的共同模式：

```
确定性几何（不应让网络学习）:
  ├─ 深度射线投影（已知内参 + 重力向量）
  ├─ 帧间 warp（已知里程计增量）
  └─ 重力对齐（已知 IMU）

学习式推理（几何做不好的）:
  ├─ 去噪与补全（遮挡区域、传感器噪声）
  ├─ 地形语义理解（这是什么类型的地形？）
  ├─ 注意力聚焦（当前状态下哪些区域重要？）
  └─ 运动策略（给定地形理解，怎么迈腿？）
```

判断一个操作应该放在哪边的标准：

| 问题 | 答案 |
|------|------|
| 这个操作有已知的数学公式吗？ | 是 → 几何 |
| 这个操作的输入-输出映射是确定性的吗？ | 是 → 几何 |
| 这个操作涉及噪声/不确定性/模糊性吗？ | 是 → 学习 |
| 这个操作需要语义理解或上下文推理吗？ | 是 → 学习 |

### 8.3 我们对"端到端"的误解修正

"端到端学习"的原始含义是：从原始传感器到最终动作，所有**可学习的参数**联合优化。它不等于"把所有几何知识都扔掉，让网络从零发现一切"。

事实上，最好的"端到端"系统都内置了适当的几何归纳偏置：
- **AME-2**：显式投影 + 里程计融合
- **PBF**：显式 motion warp
- **DreamWaQ++**：显式重力对齐的特征提取
- **GRU 管线**：循环 CNN 的水平 wraparound（对 360° 深度图的结构化先验）

这些都不是"不够端到端"——它们是"在正确的地方使用了正确的归纳偏置"。把几何交给几何，不是妥协，是智慧。

---

## 九、推荐方案速查

### 一句话描述

> 深度图经重力投影到世界系高程网格，浅层 U-Net (gated residual) 去噪补全后融合进持久机器人中心网格，50Hz 用里程计 warp 读取，AME-2 Encoder (全局+局部 MHA) 提取地图嵌入，与 prop_all (282-d, 无 LSIO 压缩) 拼接后直送 Actor MLP。

### 管线数据流

```
┌─────────────────────────────────────────────────────────────┐
│  10Hz 深度帧到达时：                                         │
│    depth [5760]                                              │
│      → 射线投影 (重力向量, 纯几何)                             │
│      → 局部高程网格 [17×11×3]                                 │
│      → NeuralElevationPredictor (U-Net, ~15-25K params)      │
│      → clean elevation + uncertainty [17×11×2]               │
│      → 融合进 PersistentWorldGrid [31×31×3]                   │
│        (概率胜者通吃, 同 AME-2 Eq.6-8)                        │
│                                                              │
│  50Hz 控制步：                                               │
│    里程计增量 (Δx, Δy, Δψ)                                    │
│      → warp PersistentWorldGrid (双线性插值 grid shift)        │
│      → 裁剪 robot-centric window [17×11×3]                    │
│      → AME-2 Encoder                                         │
│          ├─ CNN → 局部特征 [187×64]                           │
│          ├─ GlobalPool + MLP → 全局特征 [64]                  │
│          ├─ MLP(全局 + 本体嵌入[64]) → query                   │
│          └─ MHA(query, 局部, 局部) → map_emb [64]             │
│      → concat(prop_all[282], map_emb[64]) = [346]            │
│      → Actor MLP(346→512→256→128→12) → 动作                  │
└─────────────────────────────────────────────────────────────┘
```

### 解决的核心问题

| # | 问题 | 如何解决 |
|---|------|---------|
| 1 | 空间失配 | 重力投影使所有特征在世界系、重力对齐 |
| 2 | 10→50Hz 预测欠定 | 持久网格 + 里程计 warp，不预测 |
| 3 | 本体路径过长 | prop_all(282) 直连 actor，无 LSIO 压缩 |
| 4 | SlotMiTA 过度设计 | 标准 MHA，全局+局部分离 |
| 5 | 密集 token 对齐无效 | 改为网格层 masked MSE + map_emb MSE |

### 关键参数

| 参数 | 值 | 说明 |
|------|-----|------|
| 持久网格尺寸 | 31×31 | 机器人中心，覆盖 ~3m×3m, 分辨率 ~10cm |
| 局部窗口 | 17×11 | 与教师一致 |
| 网格通道 | 3 | elevation + uncertainty + age |
| U-Net 参数量 | ~15-25K | 浅层 U-Net + gated residual，去噪补全 |
| AME-2 Encoder 参数量 | ~50K | MHA 8 heads, 64 dim |
| Actor | 346→512→256→128→12 | 约 300K |
| 学生总参数（部署） | ~350K | 远小于当前 v0.2.0 的 567K |
| 教师总参数 | ~665K | 不变（ActorCriticAttention） |

### 损失权重参考

| 损失项 | 权重 | 阶段 |
|--------|------|------|
| PPO surrogate | 1.0 | 全程（warmup 期间关闭） |
| Action MSE | 0.5 → 0.1 | warmup 大 → 正常训练衰减 |
| Map Embedding MSE | 0.1 | 全程 |
| Masked Elevation MSE | 0.05 | 全程 |
| Entropy bonus | 0.01 | 全程 |

### 训练超参参考

| 参数 | warmup | 正常训练 |
|------|--------|---------|
| 迭代数 | 500-1000 | 至收敛 (~8000) |
| 学习率 | 1e-3 | 5e-4 |
| PPO epochs | 关闭 | 5 |
| 深度 dropout | 0.3 | 0.1 → 0.0 |
| 深度延迟随机化 | 0-3 帧 | 0-1 帧 |

---

> **文档结束** — 下一步：评审本方案，确认 P0/P1/P2 优先级，开始实施。
