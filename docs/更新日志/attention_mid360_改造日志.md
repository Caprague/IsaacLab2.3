# Attention-Mid360Depth-10Hz 管线改造日志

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
