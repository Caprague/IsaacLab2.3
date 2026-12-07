# 总结：Go2 自定义 USD 修复与负载模型校正

> **日期**：2026-12-07
> **适用范围**：Isaac Lab 2.3 / Isaac Sim 5.1 / 项目分支 v0.1.9
> **涉及模型**：
> - `go2_mid360.usd`
> - `go2_orin_nx_mid360.usd`
> - `go2_orin_nx_d435x2.usd`

## 一、问题由来

### 1.1 为什么需要修复自定义 USD

项目最初是在原生 Unitree Go2 模型上添加 L1、Mid360、Orin NX 和 D435X2 等负载。
这些负载通常由 CAD 导出工具生成，再以完整组件 USD 的形式附加到机器人 Stage 上。
导出过程保留了 CAD 的层级、单位和刚体信息，但没有自动适配 Isaac Sim/PhysX 对
articulation、碰撞体、质量和惯量的要求。

旧模型中的传感器和负载往往包含：

- 独立的 `PhysicsRigidBodyAPI`；
- 通过 `PhysicsFixedJoint` 连接到 `base` 的固定刚体；
- `0.001` 的非单位根缩放；
- 零质量、极小质量或未显式设置质量的子刚体；
- 直接由复杂 CAD 网格生成的碰撞体；
- 与原生 L1 头部重叠的视觉和碰撞几何；
- 已合并进 `base/visuals/mesh_0`、但无法再通过 Prim 路径删除的原 L1 几何；
- 无效的 UV 面变量，例如 `primvars:st` 和 `primvars:st_1`。

这些问题不一定导致 USD 无法打开，但会改变 PhysX 对 articulation 的解释，进而使
同一份策略配置在训练和部署中面对不同的机器人拓扑与动力学。

### 1.2 典型故障与根因

| 现象 | 根因 | 后果 |
|------|------|------|
| articulation link 数远大于标准 Go2 | 传感器、支架和负载被导出为独立刚体 | 机器人拓扑与部署模型不一致 |
| 出现 `imu=1 kg`、`radar=1 kg` 等异常质量 | 零质量动态刚体被 PhysX 使用默认质量 | 总质量、惯量和接触响应失真 |
| 传感器 COM 为 `inf` 或未定义 | CAD 组件未提供可信质心 | PhysX 自动推断结果不可控 |
| 机器人网格冻结或接触异常 | 固定关节、零质量 body 和重叠碰撞共同作用 | 训练及回放行为不稳定 |
| 原 L1 黑色外壳仍然显示 | L1 视觉已合并进 base 的合并 Mesh | 仅删除 `Head_upper` 等 Prim 不足 |
| 机器人行走时出现持续额外冲量 | 新旧头部碰撞体重叠 | 接触力奖励和终止条件被污染 |
| Hydra 报告 UV 缓冲区长度不匹配 | 常量材质仍携带无效面 UV 数组 | 日志噪声，严重时影响渲染 |
| 表面总质量看似正常，但姿态响应异常 | 只改总质量，没有同步质心和惯量 | 重心、转动惯量与真实负载不符 |

本项目在修复前记录到的 articulation 规模如下：

| 资产 | bodies | joints | PhysX 总质量 |
|------|-------:|-------:|-------------:|
| 本地原生 Go2 导入件 `go2_native.usd` | 39 | 12 | `17.019009 kg` |
| 旧 `go2_orin_nx_mid360.usd` | 41 | 12 | `18.759670 kg` |
| 旧 `go2_orin_nx_d435x2.usd` | 43 | 12 | `18.800453 kg` |

原生文件中同样存在 L1、radar、imu 和保护件占位刚体，因此“原生文件名”并不等于
“可直接用于训练的干净 articulation”。修复后三个正式模型的 bodies 均收敛为
`17`，joints 均保持为 `12`。

### 1.3 修复前的关键原则

修复的核心不是简单删除文件或提高质量，而是保证以下四件事同时成立：

1. **拓扑一致**：传感器和负载不能再扩大 articulation；
2. **动力学一致**：质量、质心和惯量必须反映新增或替换的负载；
3. **几何一致**：视觉组件位置、旋转、单位和碰撞包络必须与安装方式一致；
4. **部署一致**：训练、回放和部署引用同一套修复后形态。

## 二、修复过程

### 2.1 原生资产与旧模型盘点

先从 IsaacLab 原生 Go2 资产开始，记录：

- 原始 RigidBody 和 joint 列表；
- 总质量、`base` 质量、COM 和主惯量；
- 旧 L1、radar、imu 等占位 Prim；
- 合并视觉 Mesh 的面数、GeomSubset 和 UV 数据；
- 每个自定义组件的安装矩阵、质量、包围盒和引用路径。

不能直接把 `User/Go2/go2.usd` 的完整层级当作训练基准，因为它包含旧头部、固定刚体
和占位 frame。当前无负载训练主线的底盘基准来自 IsaacLab 原生 Go2：

```text
Assets5.1/Assets/Isaac/5.1/Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd
```

### 2.2 保留旧资产可恢复性

正式覆盖前保存原始模型：

```text
User/Go2/rebuild/originals/
```

备份同时包含根 USD 和相对引用的组件，保证原始模型以后仍能重新打开。构建报告记录
原始文件的 SHA-256，重复构建不再依赖已经被覆盖的正式资产。

### 2.3 从原生 Go2 重建底盘

无负载 Mid360 模型采用“原生 Go2 + 新头部组件”重建，而不是继续修补旧组合资产。

主要步骤：

1. 复制原生 `go2.usd` 和 `Props/instanceable_meshes.usd`；
2. 删除 `Head_upper`、`Head_lower`、`base/radar` 和对应 fixed joint；
3. 删除 base 合并 Mesh 中残留的原 L1 前端连通块；
4. 清理 GeomSubset、法线、面变量和 extent；
5. 将 Mid360 与安装支架直接挂到 `base` 下；
6. 组件根节点移除 `PhysicsRigidBodyAPI`、`PhysicsMassAPI` 和
   `PhysicsCollisionAPI`；
7. 只引用组件的内部几何子树，不引用组件根部的刚体属性。

原 L1 几何清理结果：

```text
删除连通块：8
删除三角面：21,064
保留三角面：56,864
```

### 2.4 合并组件但不合并刚体

传感器和负载仍需保留原始视觉几何和安装矩阵，因此不能把组件 Mesh 永久压平到
`base`。当前做法是：

- 在 `base` 下重建一个普通 `Xform`；
- 从组件 USD 引用内部几何子树；
- 将旧模型中的“组件根相对 base 的安装矩阵”复制到新 `Xform`；
- 保留组件内部 CAD 的 `0.001` 缩放；
- 禁止 `base` 下的组件根成为 articulation body。

这种方式同时满足：

- 视觉外观不变；
- 安装位置和旋转不变；
- 不增加 articulation link；
- 后续仍可通过相对路径替换组件资产。

### 2.5 清理碰撞

复杂 CAD Mesh 不适合直接作为机器人负载碰撞体。当前规范是：

- 关闭所有原始 CAD Mesh 的碰撞；
- 在组件局部坐标系中创建简化 Shape；
- 让 Shape 继承组件的平移、旋转和毫米到米的缩放；
- 不使用世界轴对齐的大 Box；
- 不使用会填平凹槽的复杂 `convexHull`；
- 最终必须通过 collision guide 或实际接触场景检查。

对于固定在同一 `base` 刚体上的多个重叠碰撞 Shape，同一刚体内部不会产生类似旧式
独立 body 的持续求解冲量，但代理包络仍应尽量贴合真实外壳。

### 2.6 质量、质心和惯量合并

当组件不再作为独立刚体时，其质量不能只留在被移除的组件根部，否则 PhysX 会完全
忽略负载。当前构建流程执行以下合并：

1. 读取组件源 USD 的 `MassAPI`；
2. 使用组件包围盒中心作为临时 COM；
3. 将组件 COM 通过安装矩阵变换到 `base` 坐标系；
4. 使用加权平均更新 `base` COM；
5. 使用点质量平行轴定理更新 `base` 惯量；
6. 重新求主惯量和主轴；
7. 将结果写回 `base` 的 `physics:mass`、`physics:centerOfMass`、
   `physics:diagonalInertia` 和 `physics:principalAxes`。

合并公式为：

$$
M = M_0 + \sum_i m_i
$$

$$
c = \frac{M_0 c_0 + \sum_i m_i c_i}{M}
$$

$$
I_c = I_0 + M_0\left[(r_0\cdot r_0)E-r_0r_0^T\right]
      + \sum_i m_i\left[(r_i\cdot r_i)E-r_ir_i^T\right]
$$

其中：

- $M_0, c_0, I_0$：原 base 的质量、COM 和惯量；
- $m_i, c_i$：第 $i$ 个负载质量与 COM；
- $r_i=c_i-c$：负载 COM 相对新 base COM 的偏移。

当前组件没有可信的真实惯量，因此采用点质量平行轴近似。它比“只改总质量”更合理，
但仍应在获得 CAD 惯性张量或实测摆锤数据后进一步修正。

### 2.7 清理无效 UV

底盘 `Props/instanceable_meshes.usd` 中有 12 个腿部视觉 Mesh 带有无效的
`primvars:st`/`primvars:st_1`。这些 Mesh 使用常量颜色材质，没有纹理贴图。

因此删除全部无效 UV 面变量：

```text
清理 Mesh：12
清理属性：primvars:st、primvars:st_1
```

处理后 Hydra 不再报告：

```text
buffer size ... doesn't match expected size ... in faceVarying primvars
```

该修复同时作用于共享底盘的三个模型。

### 2.8 部署与验收

每个变体必须完成以下验收：

1. **结构检查**
   - 旧 L1 Prim 不存在；
   - 所有组件根节点没有 RigidBody/Mass API；
   - 所有 RigidBody scale 为 1；
   - 原始 CAD 碰撞关闭；
   - 简化碰撞代理启用。
2. **PhysX 检查**
   - articulation 可成功创建；
   - body/joint 数正确；
   - 总质量、base 质量、COM 和惯量与构建报告一致。
3. **渲染检查**
   - 前、侧、顶视图确认组件方向和位置；
   - collision guide 确认碰撞包络；
   - Hydra 无 Mesh、UV、法线或面索引错误。
4. **可重复性检查**
   - 覆盖正式文件后再次构建；
   - 新生成结果与正式文件逐字节一致。

当前工具：

- 构建：`User/Go2/rebuild/build_rebuilt_asset.py`
- 变体构建：`User/Go2/rebuild/build_variant_assets.py`
- 结构检查：`User/Go2/rebuild/inspect_rebuilt_asset.py`
- PhysX 检查：`User/Go2/rebuild/runtime_probe.py`
- 渲染检查：`User/Go2/rebuild/render_probe.py`
- 无负载报告：`User/Go2/rebuild/build_report.json`
- 负载变体报告：`User/Go2/rebuild/variant_build_report.json`

## 三、后续新建自定义 USD 的标准流程

后续新增头部、雷达、相机、计算单元或其他负载时，推荐使用以下组合流程。

### 3.1 第一步：人工调整安装组件位置

组件安装关系不能只依赖文件中的原点或自动包围盒推断。必须人工在 Isaac Sim GUI 中
完成视觉和坐标复核：

1. 确认 Stage 单位为米、Up Axis 为 Z、机器人 forward 方向为 X；
2. 在组件局部坐标系中调整 Transform，不要直接改内部 Mesh 顶点；
3. 将 CAD 的 `0.001` 缩放保留在非刚体组件节点；
4. 使用前视图、侧视图、顶视图和 collision guide 检查；
5. 确认组件与安装板、机身、其他传感器没有不期望的穿插；
6. 记录最终 Transform，不在每次构建时依赖 GUI 手工拖动；
7. 将确认后的 Transform 固化到旧资产或显式配置中。

需要人工确认的典型错误：

- 90° 或 180° 轴旋转错误；
- 组件原点位于 CAD 世界原点而不是安装中心；
- CAD 毫米与 USD 米之间重复缩放；
- 视觉位置正确但碰撞 Shape 未继承同一旋转；
- 相机或雷达朝向与训练配置中假设的轴向不一致。

### 3.2 第二步：大模型辅助 USD 结构解析审核

“大模型审核”应作为结构审计辅助，而不是替代 Isaac Sim/PhysX。推荐先生成结构化
清单，再交给大模型检查异常：

- 所有 Prim 路径、类型和父子关系；
- 所有 external references 及是否成功解析；
- 所有 RigidBody、joint 和 articulation 根；
- 所有 MassAPI 的质量、COM、主惯量和主轴；
- 所有 CollisionAPI 及其启用状态；
- 所有非单位 scale；
- 每个组件根的世界矩阵、base 局部矩阵和包围盒；
- 视觉网格数量、面数、GeomSubset、UV、法线和 extent；
- 旧 L1 名称、零质量 body、未连接 body 和重复 body；
- 结构检查与 PhysX 检查的数值差异。

大模型审核重点回答：

1. 是否正确区分“视觉组件”“碰撞代理”和“articulation body”；
2. 是否仍有固定关节把负载扩展成额外 link；
3. 是否有零质量或自动 `1 kg` 风险；
4. 质量变化是否能由组件质量和替换关系解释；
5. COM 偏移方向是否符合机械安装位置；
6. 视觉安装矩阵与碰撞代理是否一致；
7. 新旧模型差异是否仅来自预期组件；
8. 文档中的 body 名称、质量、COM 和配置入口是否一致。

大模型不得直接决定“模型已经正确”。最终结论必须由以下证据闭环支撑：

```text
人工视图确认
  + 静态 USD 检查
  + PhysX 运行时数值
  + 渲染/碰撞预览
  + 重复构建一致性
```

### 3.3 新建模型验收清单

- [ ] 旧头部、旧传感器和旧 fixed joint 已删除。
- [ ] 新组件安装 Transform 已人工确认并固化。
- [ ] 组件根不是 RigidBody。
- [ ] articulation body/joint 数符合标准 Go2 基线。
- [ ] 所有 RigidBody scale 为 1。
- [ ] 原始 CAD 碰撞关闭。
- [ ] 碰撞代理使用组件局部坐标并继承安装旋转。
- [ ] 组件质量已合并到 base。
- [ ] base COM 和惯量已同步更新。
- [ ] 大模型结构审核未发现未解释的 body、reference 或质量变化。
- [ ] PhysX 查询质量与构建报告一致。
- [ ] Hydra 无 UV/法线/面索引错误。
- [ ] 重复构建结果一致。
- [ ] 训练、回放和部署统一引用新资产。

## 四、三个已修复模型的差异

### 4.1 总体对比

| 项目 | 原生/旧导入 Go2 | 修复版 Mid360 | 修复版 NX + Mid360 | 修复版 NX + D435X2 |
|------|-----------------|---------------|--------------------|---------------------|
| bodies | 39 | 17 | 17 | 17 |
| joints | 12 | 12 | 12 | 12 |
| 总质量 | `17.019009 kg` | `15.016998 kg` | `16.211498 kg` | `16.252285 kg` |
| base 质量 | `6.921000 kg` | `6.921000 kg` | `8.115500 kg` | `8.156286 kg` |
| base COM X | `0.021112 m` | `0.021112 m` | `0.013899 m` | `0.015053 m` |
| base COM Y | `0 m` | `0 m` | `-0.000007 m` | `-0.000362 m` |
| base COM Z | `-0.005366 m` | `-0.005366 m` | `0.011550 m` | `0.025312 m` |
| 主要负载 | 旧 L1/占位刚体 | Mid360 + 支架 | Orin NX + Mid360 + 支架 | Orin NX + D435X2 |
| 正式配置 | 仅作为重建基础 | `UNITREE_GO2_MID360_CFG` | `UNITREE_GO2_MID360_NX_CFG` | `UNITREE_GO2_D435X2_NX_CFG` |

> 表中的“原生/旧导入 Go2”保留旧 L1 与占位 frame，因此不能作为干净训练基线。

### 4.2 修复版 Mid360

正式文件：

```text
User/Go2/Go2HeadMid360/go2_mid360.usd
```

#### 与基础 Go2 的差异

- 删除旧 `Head_upper`、`Head_lower`、`base/radar` 和固定关节；
- 删除 base 合并 Mesh 中的原 L1 前端几何；
- 增加 `base/HeadMid360Loader` 和 `base/HeadMid360`；
- 两个组件只作为 base 的视觉子节点；
- 原始 Mid360 和支架 CAD 碰撞关闭；
- 使用安装板 Box 和传感器 Cylinder 碰撞代理。

#### 碰撞代理

安装板：

```text
局部平移：(-5.7, 0, 10.0) mm
局部尺寸：(112, 92, 78) mm
```

Mid360：

```text
局部平移：(3.73, 8.32, 0.0) mm
局部轴线：Y
半径：36.4 mm
高度：60.1 mm
```

#### 质量和重心

Mid360 与支架的 CAD 质量分别为：

```text
Mid360：0.270000 kg
支架：  0.276160 kg
合计：  0.546160 kg
```

当前采用“质量中性替换”策略：

```text
原 L1 + 金属罩 ≈ Mid360 + 支架
```

因为没有可信的 L1+金属罩实测质量，组件质量只记录在报告中，不额外加到 base。
因此：

```text
base 质量：6.921000 kg
base COM： (0.021112, 0, -0.005366) m
base 惯量：保持原生值
整机质量：15.016998 kg
```

该策略避免了旧模型中 IMU/radar 占位 body 被解释成默认 `1 kg`，也避免了新增
articulation link。

### 4.3 修复版 Orin NX + Mid360

正式文件：

```text
User/Go2/Go2HeadMid360/go2_orin_nx_mid360.usd
```

#### 与修复版 Mid360 的差异

- 保留 Mid360 与安装支架；
- 新增 `base/OrinNxLoader`；
- Orin NX 不再作为独立 RigidBody；
- Orin NX 质量、COM 和惯量计入 base；
- 新增 `OrinNxCollision` 简化碰撞代理。

#### Orin NX 参数

```text
质量：1.194500 kg
base 坐标 COM：(-0.027896, -0.000048, 0.109564) m
局部包围盒中心：(-0.0479, 3.2556, 8.1937) mm
局部包围盒尺寸：(186.70, 188.00, 121.91) mm
```

当前 COM 使用 CAD 包围盒中心估计，并非实物称重或 CAD 惯性属性给出的精确 COM。

#### 质量与重心修正

```text
base 质量 = 6.921000 + 1.194500
          = 8.115500 kg
```

新 COM：

```text
(0.013899, -0.000007, 0.011550) m
```

相对原 base 的偏移：

```text
ΔX = -7.213 mm
ΔY = -0.007 mm
ΔZ = +16.916 mm
总偏移 ≈ 18.39 mm
```

新主惯量：

```text
(0.037683, 0.109699, 0.113980) kg·m²
```

PhysX 验证：

```text
bodies：17
joints：12
总质量：16.211498 kg
base 质量：8.115499 kg
```

### 4.4 修复版 Orin NX + D435X2

正式文件：

```text
User/Go2/Go2HeadD435X2/go2_orin_nx_d435x2.usd
```

#### 与修复版 Mid360 的差异

- 删除模板中的 `HeadMid360Loader` 和 `HeadMid360`；
- 新增 `base/OrinNxLoader`；
- 新增 `base/HeadD435X2Loader`；
- 新增 `base/HeadD435Cam0` 和 `base/HeadD435Cam1`；
- 所有组件均为 base 的非刚体视觉子节点；
- 原始 D435X2 CAD 碰撞关闭；
- 增加支架 Box 和两个相机 Box 碰撞代理。

#### 组件质量

| 组件 | 质量 |
|------|-----:|
| Orin NX | `1.194500 kg` |
| D435X2 支架 | `0.442946 kg` |
| 相机 0 | `0.072000 kg` |
| 相机 1 | `0.072000 kg` |
| D435X2 总成 | `0.586946 kg` |

#### 质量替换关系

D435X2 总成本身替换 Mid360 总成，因此质量增量为：

$$
\Delta M_{\text{head}}
= 0.586946 - 0.546160
= 0.040786\text{ kg}
$$

再加入 Orin NX：

$$
\Delta M_{\text{payload}}
= 1.194500 + 0.040786
= 1.235286\text{ kg}
$$

最终：

```text
base 质量 = 6.921000 + 1.235286
          = 8.156286 kg
```

#### 重心修正

最终 base COM：

```text
(0.015053, -0.000362, 0.025312) m
```

相对原 base 的偏移：

```text
ΔX = -6.059 mm
ΔY = -0.362 mm
ΔZ = +30.678 mm
总偏移 ≈ 31.27 mm
```

Z 方向偏移明显大于 NX+Mid360，原因是 D435X2 支架和两个相机安装在更高的头部位置。

新主惯量：

```text
(0.032917, 0.120070, 0.120612) kg·m²
```

PhysX 验证：

```text
bodies：17
joints：12
总质量：16.252285 kg
base 质量：8.156286 kg
```

#### 碰撞代理

D435X2 支架：

```text
局部中心：(-3.781, -8.597, -3.285) mm
局部尺寸：(116.400, 74.734, 153.287) mm
```

两个 D435 相机使用相同本体包络：

```text
局部尺寸：(89.915, 25.052, 25.000) mm
```

相机 1 的组件根带有不同的安装旋转，因此虽然局部 Box 尺寸相同，世界空间方向不同。

### 4.5 三个修复模型的共同变化

三个模型相对于旧导入资产的共同修正包括：

1. 删除旧 L1 视觉、刚体和固定关节；
2. 自定义组件不再作为独立 articulation body；
3. 原始 CAD 碰撞关闭并替换为局部 Shape；
4. 组件质量、COM 和惯量统一合并到 base；
5. 清理共享底盘 12 个 Mesh 的无效 UV；
6. 补齐组件相对引用和 `Props` 依赖；
7. 通过静态、PhysX、渲染和重复构建四类检查。

## 五、对训练管线的影响

- Stage1、Stage2 和 Stage3 当前统一使用修复后的无 Orin NX Mid360 形态；
- 旧 checkpoint 即使 `env_stage` 元数据匹配，也可能是在旧底盘或旧负载形态上训练，
  不能只依赖 stage 字段判断兼容性；
- 更换负载模型后，应至少重新验证 Stage1/Stage2，再重新蒸馏或 DAgger；
- NX 和 D435X2 模型属于新增自定义形态，使用前应确认对应任务的环境配置、
  raycast target、接触惩罚和部署资产完全一致；
- 后续若改变组件质量或 COM，应重新记录训练所用的精确资产哈希和参数。

## 六、当前边界

- Orin NX 和 D435X2 的 COM 是 CAD 包围盒中心估计；
- 惯量使用点质量平行轴近似，尚未使用完整 CAD 惯性张量；
- 碰撞代理采用 Box/Cylinder 简化，仍需在实际接触场景中验证；
- “质量中性替换”依赖对原 L1 总成质量的假设；
- 大模型 USD 审核目前属于建议流程，尚未形成自动报告生成器；
- 后续新增模型必须继续遵循“人工位置确认 + 大模型结构审核 + Isaac/PhysX 实测”
  的组合门禁。
