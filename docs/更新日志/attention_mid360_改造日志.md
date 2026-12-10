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

