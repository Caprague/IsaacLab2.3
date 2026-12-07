## Go2 Mid360 USD 模型重建与部署流程

> 状态：Mid360、Orin NX+Mid360、Orin NX+D435X2 已完成结构、PhysX 与渲染检查。
> 当前无负载正式部署文件为
> `User/Go2/Go2HeadMid360/go2_mid360.usd`。

### 本次产物

- 正式资产：`User/Go2/Go2HeadMid360/go2_mid360.usd`
- 正式视觉依赖：`User/Go2/Go2HeadMid360/Props/instanceable_meshes.usd`
- 组件依赖：同目录下 `mid360.usd`、`mid360_loader.usd`
- 可重建目录：`User/Go2/rebuild/`
- 构建报告：`User/Go2/rebuild/build_report.json`
- 视觉预览：`User/Go2/rebuild/rebuilt/go2_mid360_preview.png`
- 构建脚本：`User/Go2/rebuild/build_rebuilt_asset.py`
- USD 检查：`User/Go2/rebuild/inspect_rebuilt_asset.py`
- PhysX 检查：`User/Go2/rebuild/runtime_probe.py`
- 渲染检查：`User/Go2/rebuild/render_probe.py`

### 标准修复流程

1. **确认代码实际使用的原生资产**
   - Stage1 使用 `ISAACLAB_NUCLEUS_DIR/Robots/Unitree/Go2/go2.usd`。
   - 不要误用 `User/Go2/go2.usd`：后者是未优化合并资产，包含大量零质量固定刚体。
   - 先记录原模型的链接数、总质量、`base` 质量/质心/惯性、碰撞体和关节。

2. **保留旧模型可恢复性**
   - 正式覆盖前记录 Git/LFS 状态，或保留旧资产备份。
   - 只替换当前需要使用的模型，不要顺带改动 NX 版本和其他机器人资产。

3. **从原生优化资产重建**
   - 复制原生 `go2.usd` 及其 `Props/instanceable_meshes.usd`。
   - 删除原 L1 头部刚体、fixed joint、传感器占位 frame 和视觉几何。
   - 注意：原 L1 视觉可能合并在 `base/visuals/mesh_0` 中，不能只删除
     `Head_upper`、`Head_lower` 或 `radar` prim。

4. **清理合并 Mesh 中的原 L1 几何**
   - 合并 Mesh 的三角面顶点可能逐面复制，直接按顶点索引做连通分量会得到
     每个三角面一个分量。
   - 先按位置焊接顶点，再做连通分量分析。
   - Go2 base 主体连通块通常很大，不能整块删除；只删除前端独立块：
     原 L1 传感器、黑色侧盖、保护罩、安装环和小连接件。
   - 本次删除了 8 个连通块、21,064 个三角面，保留 56,864 个机身三角面。
   - 修改面数组后必须同步处理 `GeomSubset` 面索引、法线、UV/面变量和 extent。
     若材质全部是常量颜色，可移除导入器产生的无效 `primvars:st*`。

5. **将新传感器并入 `base`**
   - Mid360 和安装支架只作为 `base` 下的视觉/碰撞子节点。
   - 新组件根节点不要保留 `PhysicsRigidBodyAPI` 或 `PhysicsMassAPI`。
   - 优先直接引用组件内部几何子树，避免把源文件根部的刚体属性带入组合。
   - 保留原组件平移、旋转和 0.001 CAD 单位缩放。

6. **处理替换件的质量策略**
   - 无可靠 L1+金属罩标称质量时，本次采用“质量中性替换”：
     Mid360+支架视为与原 L1 头部总成等重。
   - `base` 保持原生 `6.921 kg`，质心和主惯性保持不变。
   - Mid360 0.270 kg 与支架 0.27616 kg 只记录在构建报告中，不重复加到 base。
   - 不要保留 `mass=0` 的动态刚体；否则不同 articulation 拓扑下 PhysX 可能
     将其解释为默认 `1 kg`。

7. **构造与安装姿态一致的碰撞体**
   - 不使用世界轴对齐的单个大 Box。
   - 碰撞体应作为组件子 prim，继承组件位置、旋转和单位缩放。
   - 组件使用毫米 CAD 坐标时，子碰撞体也使用毫米尺寸，由父级 0.001 scale 转米。
   - 推荐组合：
     - 安装板：局部 `112 × 92 × 78 mm` Box；
     - Mid360：局部 Y 轴 Cylinder，半径 `36.4 mm`、高 `60.1 mm`；
     - 原始复杂 CAD 网格碰撞关闭。
   - 碰撞体外包络偏小或姿态错误时，先在 Isaac GUI 中打开 collision guide 检查。

8. **部署和引用修复**
   - 将重建根 USD 复制为 `go2_mid360.usd`。
   - 将过滤后的 `Props/instanceable_meshes.usd` 放到同级 `Props/`。
   - 组件引用改为正式目录内的 `./mid360.usd` 和 `./mid360_loader.usd`。
   - 移动资产后必须重新打开 Stage，确认所有相对引用有效。

### 关键注意事项

- `RigidBody` 根节点不要保留非单位 scale；CAD 的 0.001 scale 放在非刚体组件
  节点下更安全。
- 独立 Mid360 子刚体容易扩大 articulation，并触发零质量 link、IMU/radar
  `1 kg`、惯性异常等问题。
- 新旧头部碰撞体重叠会产生持续接触冲量；旧 L1 碰撞必须删除或禁用。
- 复杂网格直接使用 `convexHull` 会填平凹槽，使碰撞体虚大且加载变慢。
- USD 中删除 `RigidBodyAPI` 不代表引用的刚体属性全部消失；优先只引用内部
  几何子树。
- 修改 `instanceable` 资产的合并 Mesh 时，要在对应 `Props` 层修改，并检查
  Hydra 是否报告 UV、法线或面索引长度不匹配。
- 碰撞测试不能只看世界 AABB；旋转 Box 的 AABB 会变大，但定向碰撞体本身可能
  是贴合的。

### 本次验收结果

- [x] 原 `Head_upper`、`Head_lower`、`base/radar` 和
  `Head_upper_joint` 不存在。
- [x] Mid360 与支架不再创建独立 articulation link。
- [x] Articulation：17 bodies、12 joints。
- [x] 总质量：`15.016998 kg`。
- [x] `base`：`6.921 kg`，COM `(0.021112, 0, -0.005366)`。
- [x] `base` 惯性保持原生值。
- [x] 无 `imu=1 kg`、`radar=1 kg`。
- [x] 所有 RigidBody scale 为 1。
- [x] 原始 Mid360 CAD 网格碰撞关闭。
- [x] 安装板 Box 和传感器 Cylinder 启用，并继承安装旋转。
- [x] 渲染预览确认原 L1 黑色传感器、外壳和安装环不再显示。

### 后续待办

- [x] GRU Stage1/Stage2/Stage3 已全部切换到修复版 `UNITREE_GO2_MID360_CFG`。
- [x] 已删除 Stage3 对旧 body 名称 `head_mid360_loader`、`head_mid360` 的
  质量随机化和接触惩罚依赖。
- [x] Stage3 raycast 自遮挡目标已改为 `HeadMid360Loader`/`HeadMid360`
  视觉路径。
- [x] Stage2 已删除 `push_jump` 脱困推力，仅 Stage1 保留。
- [x] Stage3 已移除旧教师阶段遗留的奖励、质量和 COM 随机化覆盖，统一沿用
  Stage2 的 MDP 配置。
- [ ] 获得可信的 L1+金属罩实测质量后，可把“质量中性替换”改为实际质量差修正。
- [ ] 通过真实碰撞测试确认安装板 Box 是否仍有过大/过小区域；优先调整局部
  尺寸，不要恢复世界轴对齐大 Box。
- [x] 修复其他头部模型（如 D435X2、Orin NX）时，复用本流程，并保持各阶段
  body 名称与配置一致。

---

## Go2 Orin NX 组合资产修复

> 完成日期：2026-12-07
> 正式资产：
> - `User/Go2/Go2HeadMid360/go2_orin_nx_mid360.usd`
> - `User/Go2/Go2HeadD435X2/go2_orin_nx_d435x2.usd`

### 构建方式

- 以已修复的 `go2_mid360.usd` 为底盘模板，不重新处理底盘合并网格。
- 从原始资产读取 Orin NX、Mid360、D435X2 和相机的安装矩阵。
- 原始组合资产备份到 `User/Go2/rebuild/originals/`，重复构建不再依赖已被覆盖的
  正式文件。
- 构建脚本：`User/Go2/rebuild/build_variant_assets.py`
- 构建报告：`User/Go2/rebuild/variant_build_report.json`

### 修复策略

- 删除 D435X2 模板中遗留的 Mid360 节点，再添加 D435X2 组件。
- Orin NX、传感器和支架全部作为 `base` 下的非 RigidBody 子节点。
- 原始 CAD 网格碰撞全部关闭，仅保留组件局部坐标下的 Box 碰撞代理：
  - Orin NX：`OrinNxCollision`
  - D435X2 支架：`D435X2MountCollision`
  - 两个 D435 相机：`CameraCollision`
- Orin NX 质量计入 `base`，并按组件质心更新 `base` 的质量、质心和主惯量。
- D435X2 变体按“D435X2 总成替换 Mid360 总成”的质量差修正，再叠加 Orin NX。
- 共享底盘 `Props/instanceable_meshes.usd` 中无纹理用途的 12 组
  `primvars:st*` 面变量已删除，消除 Hydra UV 缓冲区长度不一致警告。

### 验收结果

| 资产 | Articulation | 总质量 | `base` 质量 | `base` 质心 |
|------|--------------|--------|-------------|-------------|
| `go2_orin_nx_mid360.usd` | 17 bodies / 12 joints | `16.211498 kg` | `8.115499 kg` | `(0.013899, -0.000007, 0.011550) m` |
| `go2_orin_nx_d435x2.usd` | 17 bodies / 12 joints | `16.252285 kg` | `8.156286 kg` | `(0.015053, -0.000362, 0.025312) m` |

- [x] 原 `Head_upper`、`Head_lower`、`base/radar` 和固定关节不存在。
- [x] Orin NX、D435X2 和相机不再创建独立 articulation link。
- [x] 所有 RigidBody scale 为 1。
- [x] 组件根节点不含 RigidBody、Mass 或 Collision API。
- [x] 原始 CAD 碰撞关闭，Box 碰撞代理启用。
- [x] Isaac Sim/PhysX 可加载，质量与构建报告一致。
- [x] Hydra 不再报告底盘 UV 面变量长度错误。
- [x] Mid360 和 D435X2 渲染预览均确认组件安装方向正确。

### 仍需实机确认

- [ ] 在 Isaac GUI 中打开 collision guide，确认 Orin NX 与相机 Box 的局部尺寸。
- [ ] 通过实际碰撞场景检查支架和相机代理是否与真实外壳一致。
- [ ] 获得可信 Orin NX 和 D435X2 标称质量后，更新当前由 CAD 质量字段推导的数值。
