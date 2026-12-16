# Attention-Mid360Depth-10Hz 管线改造日志

## 2026-12-14：v0.2.0 Stage4 改为直接深度 token + JEPA 式对齐

- 深度输入改为与 GRU 管线一致的 `mid360_grid_depth_image`：
  单通道 32×180 log-range 图像加 `depth_image_age`，展平为 `[B,5761]`。
- 删除 Stage4 的 teacher-grid / predicted-grid 硬切换、显式高程补全、
  confidence/body-mask 损失和补全误差课程。
- 新增 `DepthTokenEncoder`：复用 GRU 深度 CNN 的方位循环卷积骨干，
  保留空间特征并输出 `[B,187,64]` depth tokens。
- 新增 `TerrainTokenPredictor`：使用 LSIO state、上一动作和 depth age，
  在 50 Hz 控制步预测 state-conditioned terrain tokens。
- 新增冻结教师 token 目标：教师 `mapScans` 经 `ScanCNNEncoder` 生成
  `[B,187,64]` tokens，学生用 masked cosine 损失对齐，不重建稠密高程。
- 保留 `state_embedding -> SlotMiTAEncoder(map tokens, state) -> map_embedding
  -> actor` 注入结构，学生策略始终使用深度 token 路径。
- Stage4 配置调整为 `num_steps_per_env=60`、3 epochs、32 mini-batches、
  学习率 `5e-4`，新增 `terrain_token_weight=1.0`。
- `AttentionDistillation` 日志字段改为 `value_function / surrogate / entropy /
  action_distillation / state_alignment / embedding_alignment /
  terrain_token_alignment`。
- TorchScript 导出接口改为 `(proprio_history, mid360_depth)`，不再回退教师地图。
- 验证：8 项纯 PyTorch/静态测试通过；Stage4 env headless 观测为
  `mid360_depth=(B,5761)`；8 环境 1-iteration 蒸馏成功；JIT 导出输出 `(B,12)`
  并通过重新加载前向。

### 旧教师 checkpoint 兼容性与显存冒烟（2026-12-14）

新管线尚未训练 Stage1~3 教师，因此用旧版 `Go2-Loco-Attention-Walk` 教师
（`logs/rsl_rl/Go2-Loco-Attention-Walk/2026-01-24_03-46-46/model_42000.pt`）
做兼容性冒烟。该 checkpoint 无 `env_stage` 元数据，`train_attention_mid360.py`
会走 legacy 分支跳过 stage 校验，教师权重按 `strict=False` 载入。

冒烟命令（16 / 64 环境各一次，均含完整 rollout + update + backward）：

```bash
TERM=xterm ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train_attention_mid360.py \
  --task Go2-Loco-Attention-Walk-Mid360Depth-10Hz-Stage4Student \
  --agent rsl_rl_distillation_cfg_entry_point --headless \
  --num_envs 64 --max_iterations 1 \
  --run_name <run_name> \
  --load_run 2026-01-24_03-46-46 --checkpoint model_42000.pt \
  agent.teacher_experiment_name=Go2-Loco-Attention-Walk
```

| 配置 | 迭代耗时 | 吞吐 | 峰值 allocated | 峰值 reserved | 损失 |
|---|---|---|---|---|---|
| 16 env × 1 iter | 6.39 s | 150 steps/s | 0.35 GiB | 0.41 GiB | 全部有限 |
| 64 env × 1 iter | 10.04 s | 382 steps/s | 1.30 GiB | 1.47 GiB | 全部有限 |
| 64 env × 4 iter | 7.8~10.3 s/iter | 374~493 steps/s | 1.30 GiB | 1.47 GiB | 全部有限 |

- 4 个连续迭代的峰值显存完全持平，未观察到逐迭代增长，说明 rollout 存储与
  自动求导图没有跨迭代滞留；按 64 环境约 20 MiB/env 估算，云端 1024 环境
  约 20 GiB，可在 24 GiB 以上显卡留出余量，但仍建议先用 256/512 环境起步。
- `terrain_token_alignment` 由 0.400 降到 0.237，token 对齐在 4 个迭代内即开始下降。
- 早期 `action_distillation` 由 2.75 升到 4.15，属于深度 token 路径刚接入时的
  短程波动，需在正式训练的前 100 迭代观察是否回落。

### 训练日志格式恢复

- `AttentionDistillationRunner` 终端输出恢复为 rsl_rl 标准区块：
  `Learning iteration i/N`、`Computation: steps/s (collection/learning)`、
  `Mean action noise std`、各损失项、`Mean reward`、`Mean episode length`、
  `Total timesteps`、`Iteration time`、`Time elapsed`、`ETA`。
- 追加 `Peak CUDA memory`（allocated / reserved）一行，便于大批次迁移前评估显存。
- 每次迭代均执行 `print(..., flush=True)`，`print_interval` 默认 1，
  确保每次运行都能实时刷新输出；TensorBoard 同步新增 `Perf/total_fps`。

## 回滚基线

- 记录时间：2026-12-10 18:27:35 CST
- 分支：`v0.1.9`
- HEAD：`b8a0b227db57a3526934a71c31ce6c07ba71fab6`
- 回滚命令：`git reset --hard b8a0b227db57a3526934a71c31ce6c07ba71fab6`

> 注意：该命令会丢弃本基线之后的所有未提交改动，执行前先确认工作区状态。

## 改造目标

- 在不动既有 `Go2-Loco-Attention-Walk` 管线的前提下，新增独立管线
  `Go2-Loco-Attention-Walk-Mid360Depth-10Hz`。
- Stage1/2/3 为教师 PPO，Actor 使用 AME-2 注意力编码器，Critic 使用特权 MLP。
- Stage4 为学生蒸馏，学生直接消费 Mid360 射线点云，使用 MH-MiTA 地形自编码
  与 AME-2 编码器；训练损失为 PPO + 动作蒸馏 + map embedding 对齐。

## 执行记录

| 时间 | 步骤 | 文件 | 验证 | 结果 |
|---|---|---|---|---|
| 2026-12-10 18:27 CST | 记录 git HEAD 与回滚基线 | 本文件 | `git rev-parse HEAD` | 通过 |
| 2026-12-10 18:35 CST | 新增 MH-MiTA 与 AME-2 编码器 | `rsl_rl/networks/mh_mita.py`、`rsl_rl/networks/ame2_encoder.py` | `py_compile` | 通过 |
| 2026-12-10 18:38 CST | 新增教师/学生策略、蒸馏算法与 runner | `rsl_rl/modules/*_mid360.py`、`rsl_rl/algorithms/attention_distillation.py`、`rsl_rl/runners/attention_distillation_runner.py` | `py_compile` | 通过 |
| 2026-12-10 18:40 CST | 新增 isaaclab_rl 配置类与导出器 | `rl_cfg_attention_mid360.py`、`exporter_attention_mid360.py` | `py_compile` | 通过 |
| 2026-12-10 18:41 CST | 新增独立环境配置、教师/学生 agent 配置与任务注册 | `go2_loco_attention_walk_mid360_depth_10hz_cfg.py`、`agents/*attention_walk_mid360_depth_10hz.py`、`go2/__init__.py` | `py_compile` | 通过 |
| 2026-12-10 18:42 CST | 新增训练/回放脚本 | `train_attention_mid360.py`、`play_attention_mid360.py` | `py_compile` | 通过 |
| 2026-12-10 18:43 CST | 新增单元测试与静态检查 | `source/isaaclab_rl/test/test_*`、`scripts/tools/test/test_attention_mid360_pipeline.py` | `pytest -q` | 9 passed |
| 2026-12-10 18:44 CST | Stage1 真实 Isaac Sim 冒烟启动 | 新管线 Stage1Teacher | `--max_iterations 0 --num_envs 16 --headless` | 通过 |
| 2026-12-10 18:44 CST | Stage4 完整仿真冒烟未执行 | 依赖真实 Stage3 teacher checkpoint | 记录为待办 | 待验证 |
| 2026-12-10 18:52 CST | 修复 Stage4 注意力可视化 | `ray_caster_lidar.py`、`attention_distillation_runner.py`、`play_attention_mid360.py`、Stage4 环境配置 | `py_compile`、`pytest` | 通过 |

## 需要后续执行的验证

- 使用 Stage3 教师 checkpoint 运行 Stage4 蒸馏启动冒烟。
- 运行 `play_attention_mid360.py` 验证 Stage4 学生导出与注意力可视化。
- 回归旧任务 `Go2-Loco-Attention-Walk` 与 `-Play`。

## 关键实现说明

- 共享文件只做追加式修改：`rsl_rl/*/__init__.py` 追加导出，
  `rsl_rl/runners/on_policy_runner_attention.py` 追加导入新教师策略，
  `rsl_rl/storage/rollout_storage.py` 追加 `attention_distillation` 训练类型分支，
  `isaaclab_rl/rsl_rl/__init__.py` 追加配置与导出器。
- 新训练/回放脚本在 AppLauncher 启动前后均会把仓库根目录置入 `sys.path`，
  并清掉已被 site-packages 预导入的 `rsl_rl` 模块缓存，以加载仓库内新增模块。
- Mid360 Go2 修复版无 `Head.*` 刚体，因此新环境关闭 `undesired_contacts_head` 奖励项。
- `RayCasterLidar` 新增逐点 attention 标记接口，Stage4 使用 101 色 attention 标记，
  训练与回放均将 5760 点 AME-2 注意力写回 `head_mid360_scanner`。


---

## 2026-12-11 第二轮改造：地形局部编码器(CNN+位置编码) + 学生 LSIO 本体编码

- 执行前 git HEAD: `git rev-parse HEAD` = 91b1ef021097b2b1bfb4c13892a32174d11f324e
- 执行前分支: v0.1.9
- 回滚命令: `git checkout 91b1ef021097b2b1bfb4c13892a32174d11f324e -- <path>` 或整体 `git reset --hard 91b1ef0`（慎用，会丢失后续未提交改动）

### 变更目标
1. 教师地形局部编码器由“纯 point MLP”改为论文式“CNN(高程) + 位置编码(FC over xyz)”，并去掉中间 fusion MLP（MH-MiTA/单 query MHA 的 QKV 投影已承担通道混合）。
2. 学生本体编码由“6 帧 flatten + MLP”改为论文式 LSIO（Long-Short I/O）双支路，历史步长 6 -> 20。

### 文件清单（将在下面逐步追加）
- 新增 `rsl_rl/networks/terrain_local_encoder.py`
- 新增 `rsl_rl/networks/lsio_encoder.py`
- 修改 `rsl_rl/networks/__init__.py`
- 修改 `rsl_rl/modules/actor_critic_attention_mid360.py`
- 修改 `rsl_rl/modules/student_attention_mid360.py`
- 修改 `source/isaaclab_rl/isaaclab_rl/rsl_rl/exporter_attention_mid360.py`
- 修改 `source/isaaclab_rl/isaaclab_rl/rsl_rl/rl_cfg_attention_mid360.py`
- 修改 `source/isaaclab_tasks/.../config/go2/go2_loco_attention_walk_mid360_depth_10hz_cfg.py`
- 修改 `source/isaaclab_tasks/.../config/go2/agents/rsl_rl_ppo_cfg_attention_walk_mid360_depth_10hz.py`
- 修改 `source/isaaclab_tasks/.../config/go2/agents/rsl_rl_distillation_cfg_attention_walk_mid360_depth_10hz.py`
- 新增测试 `source/isaaclab_rl/test/test_terrain_local_encoder.py`
- 新增测试 `source/isaaclab_rl/test/test_lsio_encoder.py`

### 实施内容
- `TerrainLocalEncoder`（grid / point 双模式）落地；教师走 grid 模式：`pos_mlp(3→16)` + `Conv2d(1→8→48, k5)`，`use_fusion=False` 时直接 concat 为 64 维 token。
- 教师 `ActorCriticAttentionAME2` 改用 `TerrainLocalEncoder` + `encode_from_features`；顺带修复了 `scan_obs_normalizer` 计算结果未被使用的旧问题。
- `LSIOEncoder`（Long: Conv1d(42→16,k5) over 20 步 → 64；Short: 最近 3 步 → 60；+ command_dim=3 → MLP[256,128]→64）落地。
- 学生 `StudentAttentionAME2` 的 `student_state_mlp` -> `student_state_encoder`(LSIO)，`student_point_mlp` -> `student_local_encoder`(TerrainLocalEncoder point 模式)。
- 环境 `ProprioceptionNoised.history_length` 6 -> 20（flatten_history_dim 保持 False）。
- 导出器 `exporter_attention_mid360.py` 同步改名 `state_encoder` / `local_encoder`。

### 验证命令与结果
- `_isaac_sim/python.sh -` 纯 torch 冒烟：TerrainLocalEncoder(grid/point/fusion) 与 LSIOEncoder 形状、有限性、梯度均通过。
- `_isaac_sim/python.sh -` 合成 TensorDict 冒烟：教师 `act_inference/evaluate/_encode`、学生 `act_inference/evaluate/get_*_map_embedding`（含 5760 点带 mask）均通过。
- `_isaac_sim/python.sh -m py_compile` 全部改动文件通过。
- pytest 因本机 ROS `launch_testing` 插件在 kit python 下缺 `lark` 无法收集，未用 pytest；等价断言已用直连脚本覆盖。

### 回滚/兼容性提示
- 教师与学生的网络参数名发生变化：旧 stage1 教师 checkpoint（`terrain_encoder.point_mlp.*`）与新结构不兼容，stage1~3 需要重新训练；stage4 尚无 checkpoint，不受影响。
- 旧管线（`actor_critic_attention.py` / `go2_loco_attention_walk_cfg.py`）未改动。
- 未改动未跟踪项 `.mineru-service.lock`。

---

## 2026-12-11 第三轮改造：Slot-based Cross-MiTA 替换 AME-2 全局/局部特征

- 执行前 git HEAD（第二轮之后、本轮开始前）: 91b1ef0 基础上叠加第二轮未提交改动（见上一节）。

### 变更目标
1. 新增 `SlotMiTAEncoder`：以 Slot Encoder 从状态/指令融合嵌入生成 m 个锚点(slot)，作为 MiTA 的路由 landmark。
   - 全局特征 = 各 slot 对全部地形 token 的 softmax 压缩值（共享专家）池化。
   - 局部特征 = 单一状态 query 路由到 s 个 slot，对其各自 top-k 地形专家做注意力。
   - map embedding = fuse([global; local])，替代原 AME2Encoder 的 max-pool 全局 + 单 query 交叉注意力。
2. 教师与学生的地形编码都切换为 `SlotMiTAEncoder`。
3. 移除学生端原先的地形自注意力 `MHMiTA`（`student_mh_mita`）。
4. `AME2Encoder` 与 `MHMiTA` 模块保留在代码库中但不再被新管线引用（旧管线不受影响）。

### 文件清单
- 新增 `rsl_rl/networks/slot_mita_encoder.py`
- 修改 `rsl_rl/networks/__init__.py`（导出 SlotMiTAEncoder）
- 修改 `rsl_rl/modules/actor_critic_attention_mid360.py`（AME2Encoder -> SlotMiTAEncoder）
- 修改 `rsl_rl/modules/student_attention_mid360.py`（去掉 MHMiTA，AME2Encoder -> SlotMiTAEncoder）
- 修改 `source/isaaclab_rl/isaaclab_rl/rsl_rl/exporter_attention_mid360.py`（去掉 mh_mita 分支）
- 修改 `source/isaaclab_rl/isaaclab_rl/rsl_rl/rl_cfg_attention_mid360.py`（slot 参数）
- 修改两个 agent cfg（slot 参数）
- 修改 `scripts/tools/test/test_attention_mid360_pipeline.py`（slot_num_slots 断言）
- 新增 `source/isaaclab_rl/test/test_slot_mita_encoder.py`

### 关键实现说明
- Slot Encoder 用可学习 slot basis + 对状态/指令融合嵌入的 broadcast 条件化（因上下文为单个融合向量，多头 Perceiver 交叉注意力会退化为线性条件化；保留 1 层交叉注意力 + FFN 形式以便后续扩展为多 token 上下文）。
- 共享专家：`anchors·K^T` softmax 压缩 V → landmark_values；全局 = mean over slots。
- 局部专家：每个 slot top-k 选地形 KV；状态 query 路由 top-s slot，对局部 KV 做 masked softmax 注意力。
- 注意力可视化：把局部注意力 scatter 回地形 token 轴，输出 [B,H,1,P]，兼容既有 play/runner 的 `_set_vis_attention`。

### 验证命令与结果
- `_isaac_sim/python.sh -`：SlotMiTAEncoder 形状/梯度/无效点零注意力通过。
- `_isaac_sim/python.sh -`：教师 `act_inference/evaluate/_encode/mha_attention_weights` 与学生的 `act_inference/evaluate/get_*_map_embedding/mha_attention_weights`（含 5760 点带 mask）通过。
- `_isaac_sim/python.sh -m py_compile` 全部改动文件与测试文件通过。

### 兼容性提示
- 教师/学生 checkpoint 与本轮前均不兼容，stage1~3 需重新训练；stage4 无既有 checkpoint。

---

## 2026-12-11 第四轮改造：Stage4 学生改为 Mid360 深度图 → 2.5D 高程补全

- 执行前 git HEAD: `3bf5c61b5cc45d7bfa0fbdb70ac2957583c33b6c`（分支 `v0.1.9`，工作区干净）。
- 回滚命令：`git reset --hard 3bf5c61b`（如仅撤销本轮未提交改动：`git checkout -- .`）。

### 变更目标
1. 学生 Stage4 输入由 5760 无序点云改为结构化深度图 `[B,32,180,4]`（x,y,z,valid）。
2. 新增 `Mid360ElevationCompletion`，从带自遮挡的深度图直接回归教师同格式
   `17×11` 机器人中心高程网格 + 置信度 + 自遮挡 mask。
3. 学生局部编码器切换为与教师一致的 `TerrainLocalEncoder(grid)`；下游
   `SlotMiTAEncoder` 不变。
4. Stage4 蒸馏加入两段课程：前期用教师网格 + 补全监督损失，后期切换为预测网格。
5. 自遮挡 mask 头仅在 Play 时可视化。
6. `head_mid360_scanner` 增加机器人腿连杆 mesh；当时开启 `update_mesh_ids=True`
   以生成逐射线 mesh id（body-label 用），使深度图包含身体自遮挡点并对齐真实部署环境。
   > 注：v0.2.0（2026-12-14）移除 body-label 观测后已改为 `update_mesh_ids=False`；
   > 腿连杆仍在 `mesh_prim_paths` 中，深度图的自遮挡点保留，只是不再返回逐射线 mesh id。

### 文件清单
- 新增 `rsl_rl/networks/mid360_elevation_completion.py`
- 修改 `rsl_rl/networks/__init__.py`（导出 Mid360ElevationCompletion）
- 重写 `rsl_rl/modules/student_attention_mid360.py`（深度图 → 补全 → grid 编码）
- 修改 `rsl_rl/algorithms/attention_distillation.py`（补全监督损失 + 网格源切换）
- 修改 `rsl_rl/runners/attention_distillation_runner.py`（切换状态保存/恢复、身体 mask 暴露）
- 修改 `source/isaaclab_rl/isaaclab_rl/rsl_rl/exporter_attention_mid360.py`（新导出图）
- 修改 `source/isaaclab_rl/isaaclab_rl/rsl_rl/rl_cfg_attention_mid360.py`（新增补全/切换参数）
- 修改 `source/isaaclab_tasks/.../go2_loco_attention_walk_mid360_depth_10hz_cfg.py`
  （深度图/身体标签观测组、自遮挡 mesh、update_mesh_ids）
- 修改 `source/isaaclab_tasks/.../agents/rsl_rl_distillation_cfg_attention_walk_mid360_depth_10hz.py`
  （obs_groups 与 policy/algorithm 参数）
- 修改 `scripts/reinforcement_learning/rsl_rl/play_attention_mid360.py`（注意力画到
  base_map_scanner、自遮挡 mask 画到 head_mid360_scanner）
- 修改 `source/isaaclab/isaaclab/sensors/ray_caster/ray_caster_lidar.py`
  （update_mesh_ids=True 时补分配 ray_mesh_ids 缓冲，修复 LiDAR 数据容器缺失该字段的问题）
- 新增/更新测试：`test_mid360_elevation_completion.py`、`test_attention_distillation.py`、
  `test_attention_mid360_pipeline.py`、`smoke_attention_mid360_stage4_env.py`
- 更新 `docs/记录文档/训练管线/总结-Go2-Attention-Mid360Depth-10Hz-训练管线.md`

### 关键实现说明
- 深度图按 `Mid360GridPatternCfg` 的 azimuth-major 展平顺序重组：`view(B,180,32,·).transpose(1,2)`。
- 补全网络的 z 目标与教师 `mapScans` 使用同一归一化空间（scale=2.0 后，z∈[-3,3]），
  固定 x/y 坐标为 `linspace(-1.6,1.6,17)`、`linspace(-1.0,1.0,11)`。
- 网格源切换：算法维护补全误差 EMA，warmup 后 EMA 连续低于阈值 `min_hold_iters`
  次才把 `policy.use_teacher_grid` 置 False；该状态随 checkpoint 保存/恢复。
- 自遮挡标签来自 `ray_mesh_ids`：mesh id 0 为地面，其余为机器人连杆，无需第二个 raycast。

### 验证命令与结果
- `_isaac_sim/python.sh -m py_compile`：全部改动文件通过。
- 纯 PyTorch：`Mid360ElevationCompletion` 形状/梯度、学生前向（教师网格与预测网格两路径）、
  蒸馏 update（含补全损失）通过。
- Isaac Sim headless：`smoke_attention_mid360_stage4_env.py --num_envs 2 --headless`
  成功构建 Stage4 环境，`mid360_depth_image=(2,32,180,4)`、`mid360_body_label=(2,32,180)`、
  `proprioception_noised=(2,20,45)` 均正确。

### 兼容性提示
- 教师（stage1~3）checkpoint 不受本轮影响；stage4 无既有 checkpoint。
- 学生导出图与旧版不兼容，需重新 `play` 导出 JIT。
- 对 `ray_caster_lidar.py` 的改动是纯增量（仅 `update_mesh_ids=True` 时生效），
  默认管线行为不变。

### 第四轮补充（同一次改造内）
- `TerrainLocalEncoder` 收敛为 grid-only：删除不再被引用的无序点云 point 分支
  （`point_hidden_dims`/`point_mlp`），教师与学生均只使用 grid 模式。
- 补全网络 confidence 头补充监督：以 `|z_pred - z_teacher| < margin` 构造 inlier
  二值标签做 BCE，解决此前 confidence 无 loss、切换后 token gate 近似随机的问题。
  新增算法参数 `completion_conf_weight=0.5`、`completion_conf_error_margin=0.1`。
- confidence 由硬阈值 `>0.5` 改为软门控：地形 token 乘以连续置信度做值缩放，
  仅对 `< completion_conf_floor`（默认 0.05）保留硬掩码；教师侧与 SlotMiTAEncoder
  架构不变，只改学生前向与 JIT 导出。
- 为使 JIT 导出可用，修复 `lsio_encoder/slot_mita_encoder/terrain_local_encoder/
  mid360_elevation_completion` 中 TorchScript 不支持的写法（错误信息 `tuple(shape)`、
  `torch.finfo`），均为行为中性改动。学生 JIT 导出已验证成功。
- 路由专家 `top_k` 由 32 降为 8：187 个地形 token 下，8 slot × 8 = 64 < 187，
  恢复 MiTA 的稀疏压缩/路由区分度，并减少 gather 计算与显存；教师与学生同步修改，
  对应模块默认值与 cfg 默认值一并更新。

### 训练视频改为周期短时渲染
- `train_attention_mid360.py` 开启 `--video` 时不再全程实时渲染：把环境
  `sim.render_interval` 拉大以关闭每步自动渲染，仅在 `RecordVideo` 触发的短
  记录窗口内通过 `render(recompute=True)` 强制渲染并保存视频。
- 默认 `--video_interval` 由 5000 上调为 20000；云训练指令同步加 `--video`，
  run_name/日志名由 `no_video` 改为 `video`。
- 验证：`--video --video_interval 1 --video_length 5` 的 4 环境 1 轮冒烟通过，
  生成 `videos/train/rl-video-step-*.mp4`。
- 修复视频全黑：`ManagerBasedRLEnv.render(recompute=True)` 在存在 RTX 相机时并
  不会真正触发渲染，改用 wrapper 显式调用 `env.sim.render()` 后再读相机
  annotator，并加最多 4 次重试吸收渲染器预热；复验帧 mean≈164、std≈44，非黑。

---

## 2026-12-13 第六轮改造：补全网络 50Hz 状态条件化 + LSIO/补全瘦身

### 目标
- 让 Mid360 补全网络接受 10 Hz 深度内容与 50 Hz 本体状态嵌入，输出跟随本体状态
  更新的 50 Hz 高程/置信度网格，消除"10 Hz 冻结预测对齐 50 Hz 移动教师网格"的失配。
- 缩减 LSIO 历史长度（20 → 10 步）与补全网络参数量。

### 改动文件
- `rsl_rl/networks/mid360_elevation_completion.py`
  - 新增 `state_dim=64`、`state_cond_dim=32` 与 `state_proj=Linear(64→32)`；
    elevation/confidence 解码头输入由 `bottleneck+coord` 扩展为
    `bottleneck+coord+state_cond`，`forward(x, state=None)` 支持状态条件（None 时补零）。
- `rsl_rl/modules/student_attention_mid360.py`
  - `_student_encode` 先算 `state_embedding`，再以 `_completion_forward(obs, state_embedding)`
    得到 50 Hz 补全网格；新增 `completion_state_cond_dim` 参数并透传给补全网络。
- `source/isaaclab_rl/isaaclab_rl/rsl_rl/rl_cfg_attention_mid360.py`
  - `RslRlAttentionDistillationPolicyCfg` 新增 `completion_state_cond_dim: int = 32`。
- `agents/rsl_rl_distillation_cfg_attention_walk_mid360_depth_10hz.py`
  - `history_length=20 → 10`；`completion_encoder_channels=(32,64,128) → (16,32,64)`；
    `completion_bottleneck_dim=128 → 64`；新增 `completion_state_cond_dim=32`。
- `go2_loco_attention_walk_mid360_depth_10hz_cfg.py`
  - `ProprioceptionNoised.history_length = 20 → 10`。
- `scripts/tools/test/test_attention_mid360_pipeline.py`
  - 静态断言 `history_length=20` → `history_length=10`。

### 监督更新机制
- 教师 `mapScans`（`base_map_scanner`，50 Hz）在 Stage4 仍作为 teacher/critic 观测存在；
  `attention_distillation.py` 的 `completion_grid_loss` 用 `last_teacher_grid`（50 Hz）
  直接监督 `last_predicted_elevation`（现为状态条件化的 50 Hz 输出），机制无需新增。
- `use_teacher_grid` 课程与误差 EMA 切换逻辑不变。

### 参数量变化
- 补全网络：1,920,659 → 约 526,467（-73%）。
- LSIO（历史 10 步）：101,364 → 91,124（-10%）。

### 验证
- `py_compile` 通过；纯 PyTorch 静态 12 项、LSIO/补全单测 5 项通过。
- 状态条件化验证：固定深度、扰动状态，补全 elevation 输出随之变化。
- 本机 Stage4 蒸馏 0 迭代 headless 冒烟（legacy teacher `model_42000.pt`）通过，
  观测 `proprioception_noised=(2,10,45)`，策略正常构建并加载教师。

### 后续修复（云端 1024 环境 OOM / 训练异常慢）
- 现象：1024 环境启动 OOM，失败点为 `get_student_map_embedding → _completion_forward`，
  分配约 142 MiB 时显存耗尽；去掉 OOM 后 update 阶段又在 BCE 处触发 CUDA
  `device-side assert`。
- 显存根因：`act(obs_batch)` 与 `get_student_map_embedding(obs_batch)` 各跑一次完整补全网络，
  3072 样本 × 187 格 × 64 隐层 ≈140 MiB/张量，且 body-mask 解码在 3072 批次下单个
  上采样中间张量约 1.08 GiB，两份自动求导图叠加；同时 update 计算量翻倍导致"异常慢"。
- 数值根因：`ray_hits_b` 对未命中射线返回 NaN 坐标，`_mid360_depth_image_4ch` 的
  `clamp` 不清除 NaN，补全特征图被污染 → elevation/confidence/body 全 NaN →
  `binary_cross_entropy` 的 CUDA kernel 断言失败。该 NaN 污染此前被 OOM 掩盖。
- 修复：
  - `student_attention_mid360.py` 缓存 `_student_state_embedding` 与
    `_student_map_embedding`，`get_student_*_embedding` 复用最近一次 `_student_encode`
    的结果，使每个 mini-batch 只前向一次补全网络。
  - `go2_loco_attention_walk_mid360_depth_10hz_cfg.py` 的 `_mid360_depth_image_4ch`
    对坐标做 `torch.nan_to_num(..., nan=0.0)` 后再 `clamp`，未命中射线（valid=0）
    的 xyz 置 0。
  - Stage4 `num_mini_batches=8 → 16`，1024 环境下 mini-batch 由 3072 降到 1536。
- 验证：8 环境实测 `mid360_depth_image` NaN 从 34722 降为 0，补全输出全部有限；
  64 环境 1 轮 Stage4 蒸馏（legacy teacher）update/backward 成功，损失有限
  （completion_grid=0.158、completion_conf=0.692、completion_body=0.624）。

---

## 2026-12-16 19:0x — v0.2.1 推送与云端仓库重建

- **本地分支**：`v0.2.1`，HEAD `3a990bb4`（stage4 记忆状态存 rollout + 网格老化/置信衰减）。
- **推送方式**（本机无 PAT、`127.0.0.1:7897` 未开，改用 GNOME 键值里的蓝海加速 `127.0.0.1:17890`
  + GitHub 的 443 端口 SSH）：
  ```bash
  export GIT_SSH_COMMAND="ssh -o ProxyCommand='nc -X connect -x 127.0.0.1:17890 %h %p' -o StrictHostKeyChecking=accept-new"
  git push ssh://git@ssh.github.com:443/Caprague/IsaacLab2.3.git v0.2.1:refs/heads/v0.2.1
  # 结果: d908c4ae..3a990bb4  v0.2.1 -> v0.2.1
  ```
  经验：`ssh -p 22` 走代理超时；`ssh.github.com:443` 正常认证（key 属于 Caprague）。
- **云端重建**：旧目录改名为 `IsaacLab2.3.old.20261216_190818`（恢复点），用本机
  `git bundle`（67 MB，md5 一致）在云端 `git clone -b v0.2.1`；`logs/`(336 MB, 含 v4 `warmup_20000.pt`)、
  `blobs/`、`outputs/` 迁回；`_isaac_sim -> /isaac-sim` 重建。
- **LFS 坑**：bundle 不含 LFS 对象，云端 clone 卡在 smudge。处理方式：
  `git -c filter.lfs.smudge=cat ... restore --source=HEAD :/` 铺平指针 → 再用旧目录的真实文件覆盖
  15 个 LFS 路径 → `git status` 干净（clean filter 校验通过），22 MB `instanceable_meshes.usd` 等资产可用。
- **验证**：本地 / 远端 / 云端三处 HEAD 均为 `3a990bb4`；云端 `git status` 空；
  `elevation_grid_memory.py` / `rollout_storage.py` / `student_attention_mid360.py` / `AGENTS.md`
  的 md5 本地与云端逐一致；云端 `scripts/tools/test/test_persistent_elevation_grid.py` 跑通（PASS）。
