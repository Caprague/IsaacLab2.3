# AGENTS.md — AI 编程助手行为准则

本文件为 AI 编程助手（Claude Code、Cursor Agent 等）提供项目级的行为规范，
确保所有自动化代码贡献与 Isaac Lab 项目的人类开发者标准保持一致。

> **如果你是来处理 `Go2-Attention-Mid360Depth-10Hz` 深度高程管线的**（训练、调参、改网络、
> 云端跑任务），先跳到 **第 9 章**；其中 **§9.0「执行闭环」是主工作流**（训练→评估→定位修复→
> 记录→提交→复训，达标即停），其余小节是它的目标、文件地图、启动脚本、评估口径、
> 可部署性检查与强制冒烟细则，优先级高于第 1–8 章的通用规范。

---

## 1. 项目概述

**Isaac Lab** 是 NVIDIA 开源的 GPU 加速机器人研究框架，基于 NVIDIA Isaac Sim 构建。
项目版本：**2.3.2**，依赖 Isaac Sim **5.1.0**。

- 仓库地址：https://github.com/isaac-sim/IsaacLab
- 主许可证：BSD-3-Clause（Mimic 组件使用 Apache-2.0）
- Python 版本：3.11

### 1.1 核心模块

| 目录 | 用途 |
|------|------|
| `source/isaaclab/` | 核心框架：环境、仿真、资产、传感器、地形、管理器 |
| `source/isaaclab_assets/` | 机器人资产定义 |
| `source/isaaclab_contrib/` | 社区贡献代码 |
| `source/isaaclab_rl/` | 强化学习组件 |
| `source/isaaclab_mimic/` | MimicGen 模仿学习（Apache-2.0 许可证） |
| `source/isaaclab_tasks/` | 预定义任务（Manipulation、Locomotion 等） |
| `scripts/` | 独立脚本：基准测试、演示、训练、教程 |
| `docs/` | Sphinx 文档 |

---

## 2. 代码风格与格式

### 2.1 格式化工具

项目使用 **ruff** 进行代码检查与格式化，配置在 `pyproject.toml`：

- **行宽**：120 字符
- **目标版本**：Python 3.10
- **文档字符串风格**：Google-style

AI 助手在生成或修改代码时，必须遵守与 `ruff` 一致的规则。关键规则：

| 规则 | 说明 |
|------|------|
| `E`, `W` | pycodestyle 错误与警告 |
| `F` | pyflakes 检查 |
| `I` | isort 导入排序 |
| `UP` | pyupgrade 现代化语法 |
| `C90` | McCabe 复杂度（上限 30） |
| `SIM` | flake8-simplify 简化建议 |

### 2.2 忽略的规则

以下规则在项目中**有意忽略**，AI 助手不应因这些模式而修改代码：

- `E402` — 模块级导入不必在文件顶部（Isaac Sim 扩展加载需要）
- `D401` — 文档字符串首行不强制祈使语气
- `RET504` — 允许不必要的变量赋值后 return
- `RET505` — 允许 return 后的 elif
- `SIM102/103/108/117/118` — 某些"简化"会使代码可读性降低
- `UP006/UP018` — 允许保留传统类型注解风格

### 2.3 导入顺序

导入必须严格按照以下顺序分组，每组之间用空行分隔：

1. `__future__` 导入
2. 标准库
3. 第三方库
4. Omniverse 扩展（`isaacsim`, `omni`, `pxr`, `carb`, `usdrt`, `curobo`）
5. `isaaclab` 核心
6. `isaaclab_contrib`
7. `isaaclab_rl`
8. `isaaclab_mimic`
9. `isaaclab_tasks`
10. `isaaclab_assets`
11. 本地文件夹

示例：
```python
from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import numpy as np

import omni.kit.app

from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
```

### 2.4 许可证头

所有 `.py`、`.yaml`、`.yml` 文件必须包含许可证头（pre-commit 自动插入）：

```python
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
```

Mimic 相关文件（`source/isaaclab_mimic/`、`scripts/imitation_learning/isaaclab_mimic/`）使用 Apache-2.0 许可证头。

### 2.5 类型注解

- 使用 `from __future__ import annotations` 延迟求值
- 使用 Python 3.10+ 语法：`list[int]`、`dict[str, float]`、`tuple[int, ...]`、`X | None`
- 配置类使用 `@configclass` 装饰器
- 必需字段使用 `MISSING` 哨兵值
- 对外 API 必须有完整类型注解

### 2.6 Google 文档字符串

```python
def my_function(arg1: str, arg2: int = 0) -> bool:
    """一句话概述此函数的功能。

    Args:
        arg1: 参数一的描述。
        arg2: 参数二的描述。默认为 0。

    Returns:
        返回值的描述。

    Raises:
        ValueError: 异常条件的描述。

    Note:
        当需要突出显示重要说明时使用。
    """
```

---

## 3. 测试规范

### 3.1 测试框架

- 使用 **pytest**
- 测试位于 `source/isaaclab/test/` 下，按模块组织
- Isaac Sim CI 中的测试需添加 `@pytest.mark.isaacsim_ci` 标记

### 3.2 运行测试

```bash
# 运行所有测试
./isaaclab.sh -p source/isaaclab/test

# 运行特定模块测试
./isaaclab.sh -p source/isaaclab/test/actuators

# 仅运行 CI 标记的测试
./isaaclab.sh -p -m isaacsim_ci
```

### 3.3 AI 助手的测试规则

- 新增功能必须包含测试
- 修改现有行为必须同时更新相关测试
- 测试应覆盖正常路径与边界条件
- 未在 Isaac Sim 环境中时，至少保证纯 Python 逻辑的单元测试通过

---

## 4. 文档规范

- 使用 **Sphinx** + **reStructuredText** (`.rst`)
- 文档位于 `docs/source/` 下
- 代码中的 docstring 使用 Google 风格
- 文档中引用模块时使用 Sphinx 角色：`:class:`, `:attr:`, `:meth:`, `:mod:`
- 配置文档字符串使用 `"""Configuration for ..."""` 开头

---

## 5. Git 工作流

### 5.1 分支策略

- `main` — 主分支，稳定版本
- 功能分支命名：`feature/<描述>`、`fix/<描述>`、`docs/<描述>`

### 5.2 提交规范

- 提交信息使用**中文**描述（本项目偏好）
- 格式：`<类型>: <简短描述>`
- 类型：`feat`、`fix`、`docs`、`refactor`、`test`、`chore`
- 示例：`fix: 修复 IsaacSim 5.1 暂停/恢复后机器人可视化模型冻结问题`

### 5.3 提交签名

所有提交必须以以下行结尾：
```
Co-Authored-By: Claude <noreply@anthropic.com>
```

### 5.4 PR 规范

- 参考 `.github/PULL_REQUEST_TEMPLATE.md`
- PR 应小而聚焦
- 描述需包含变更摘要、动机、修复的 Issue 编号
- 文档更新 PR 需包含 `docs/` 下的相关修改

---

## 6. 行为准则

### 6.1 通用原则

1. **先读后写** — 修改文件前必须先阅读现有代码，理解项目模式
2. **保持一致** — 新代码的风格、命名、结构与周围代码一致
3. **最小改动** — 只改必要的部分，避免无关的"顺手重构"
4. **完整思考** — 考虑边界情况、错误处理、向后兼容性
5. **可验证** — 产出应该是可测试、可运行的

### 6.2 代码修改规则

- **不要**在没有理解现有模式的情况下引入新的依赖
- **不要**大规模重命名或重构，除非明确要求
- **不要**修改 `_isaac_sim` 符号链接或 Isaac Sim 的内部文件
- **不要**在不理解上下游关系的情况下修改 API 签名
- **要**在添加新类/函数时遵循现有的模块组织方式
- **要**使用 `@configclass` 定义配置类，而不是普通 dataclass

### 6.3 安全规则

- 不要执行任意 shell 代码或下载未经审查的外部资源
- 不要修改 `.github/workflows/` 中的 CI 配置，除非明确要求
- 不要泄露或记录敏感信息（密钥、令牌等）
- 参考 `SECURITY.md` 处理安全相关问题

### 6.4 Isaac Sim 特殊规则

- Isaac Sim 是一个大型二进制发行版，通过 `_isaac_sim` 符号链接引用
- **永远不要**修改 `_isaac_sim/` 下的文件
- Isaac Sim 必须在运行时环境中才能进行仿真测试
- 导入 `isaacsim`/`omni` 包的代码只能在 Isaac Sim 内核中运行
- 纯 Python 逻辑应与 Isaac Sim 依赖分离，以便独立测试

### 6.5 交互准则

- 用户要求用中文回答时，全程使用中文沟通
- 修改代码前，对于超过 3 个文件的变更，先概述方案再执行
- 遇到不确定的情况，主动询问而非猜测
- 对破坏性操作（删除文件、强制推送等）必须先确认

---

## 7. 常用命令参考

```bash
# 启动 Isaac Lab（进入 Isaac Sim Python 环境）
./isaaclab.sh

# 运行脚本
./isaaclab.sh -p scripts/demos/random_agent.py

# 代码检查
pre-commit run --all-files

# 仅检查
ruff check .

# 格式化
ruff format .

# 运行测试
./isaaclab.sh -p -m pytest source/isaaclab/test
```

---

## 8. 工具链

| 工具 | 用途 |
|------|------|
| ruff | 代码检查 + 格式化 |
| pyright | 类型检查 |
| codespell | 拼写检查 |
| pre-commit | 提交前自动检查 |
| pytest | 测试框架 |
| Sphinx | 文档生成 |
| isaacsim | NVIDIA Isaac Sim 运行时 |

---

# 9. Go2 深度高程管线 — 自动化执行准则（云端 Agent 必读）

> 本章针对 **`Go2-Attention-Mid360Depth-10Hz`** 管线（下称"目标管线"）。它与"通用 Isaac Lab 规范"
> 冲突时，**以本章为准**；本章未覆盖的仍按第 1–8 章执行。
>
> 目标管线仍在改造中，`v0.2.1` 分支是唯一有效分支。**动任何代码前先读**
> `docs/记录文档/参考改进/` 下的设计、决策、修复记录——那里记录了已踩过的坑，重复踩坑视为严重错误。

## 9.0 执行闭环（主循环，先读这一节）

目标管线的工作不是"改完就交"，而是**跑一轮闭环、以评估结果决定是否继续**。除明确的一次性任务外，
一律按下面的 `Loop` 执行；每一轮都要留下可复查的记录与数字。

```
L1 对齐设计 ─► L2 训练+评估 ──(达标)──► 停止：写 L4 总结、更新 L6 时间线
                    │
              (不达标 / 异常 / 未实现)
                    ▼
      L3 定位修复 → L4 向量化 → L5 记录 → L6 提交 → L7 复训
                                                       │
                     ┌─────────────────────────────────┘
                     └─► 回到 L2（架构有变则先回 L1）
```

### 9.0.1 七个步骤（每步都有"产出"和"过关条件"）

| # | 步骤 | 做什么 | 产出 | 过关条件（Gate） |
|---|------|--------|------|------------------|
| L1 | **对齐设计** | 读 `docs/记录文档/参考改进/` 的设计/决策/修复记录，核对**代码架构**与设计是否一致（数据流、维度、符号、频率、契约） | 一段"差异清单"（一致处 / 偏差处 / 待确认点） | 无未解释的架构偏差；有偏差必须先归入 L3 |
| L2 | **训练 + 评估** | 用 §9.5 脚本起训练（tmux + tee）；跑完按 §9.6 的规则评估：`diag_warmup_elevation.py`（必做）+ `eval_warmup_visual.py`（定性）+ TB 曲线 | 评估报告（指标表 + 曲线截图/CSV 路径） | 达到 §9.6 的阶段门槛 → **达标即终止训练**，转出总结；否则进入 L3 |
| L3 | **定位与修复** | 按指标链归因（几何→位姿→网络→锐度）；必要时回读设计/参考文档确认原始目标；构造最小复现实验（含 `--memory_oracle_disp` 之类的归因开关）再改代码 | 根因说明 + 最小复现 + 补丁 | L0 单测通过；复现用例从"失败"变"通过" |
| L4 | **向量化与批量化** | 修改完成后做一次性能整理：去掉 python 循环/逐元素 `.item()`、用批量张量运算、热路径避免 host-device 同步、必要时分块控显存 | 改动点清单 + 前后 step/s 与显存对比 | 批量训练不 OOM；单步耗时不变差（±10% 内） |
| L5 | **记录** | 按 §9.0.3 的层级写文档：改了什么、为什么、证据数字、回滚点 | 至少一条 L3 级记录（修复/实现记录） | 记录能被"只看文档的人"复现该轮结论 |
| L6 | **提交** | 提交到本地分支（提交信息含跑了哪几档冒烟与关键数字）；**大改先开新分支**（见 §9.0.2） | commit + 分支 | 工作区干净；`git log` 能看出本轮改了什么 |
| L7 | **复训** | 重新执行 L2（必要时先 L1 复核），进入下一轮 | 新一轮评估报告 | 循环直到 L2 达标 |

> **强制顺序**：L3 的补丁在 L6 之前必须过 §9.10 的 L0+L1 冒烟；影响高程质量的必须补 L2。
> 禁止"先提交再验证"，禁止跳过 L4 直接进入 L6（批量化问题留到训练服务器上才发现代价极高）。

### 9.0.2 分支与版本号规则

- **小改**（单文件/单模块、不改观测与检查点契约）：直接提交当前分支（当前为 `v0.2.1`）。
- **大改**（跨模块、改观测组/输入通道/网络结构/训练目标、或需要与旧权重隔离）：
  新建独立分支，**版本号顺延**：`v0.2.2` → `v0.2.3` …，破坏性变更跳 `v0.3.0`。
  分支创建后立即在 `docs/更新日志/attention_mid360_改造日志.md` 登记：分支名、起始 commit、目标。
- 允许 `codex/<描述>`、`feature/<描述>` 形式并存，但**管线版本分支优先**；PR 前需说明与 `v0.2.x` 的关系。
- 云端（无 git 仓库）以 `<file>.bak.<时间戳>` + `md5sum` 作为等价恢复点。

### 9.0.3 文档分级（写在哪一层）

| 层级 | 位置 | 内容 | 何时写 |
|------|------|------|--------|
| L1 设计 | `docs/记录文档/参考改进/方案设计-*.md` | 长期架构、坐标/符号约定、模块规格、验收阈值 | 仅设计变更时更新（需在记录里说明原因） |
| L2 决策 | `docs/记录文档/参考改进/决策记录-*.md` | 一次决策一条：背景/选项/结论/影响面/待办 | 做出取舍时（**不改写历史**，新决策另起一篇） |
| L3 实施 | `docs/记录文档/参考改进/{修复,实现}记录-*.md` | 问题→根因→改动→证据（数字）→回滚点 | **每轮闭环至少一条** |
| L4 管线总结 | `docs/记录文档/训练管线/总结-*.md` | 跨阶段的稳定结论、当前有效配置、放行状态 | 阶段达标后更新 |
| L5 阶段复盘 | `docs/记录文档/训练总结/*.md` | 经验教训、坑、方法论 | 踩坑或阶段性回顾时 |
| L6 变更日志 | `docs/更新日志/attention_mid360_改造日志.md` | 时间线流水（分支、commit、训练 run、结论） | 每轮 L6 提交时追加一行 |

> 规则：**结论进 L2/L3，方法论进 L5，时间线进 L6**。不要把实验流水账写进设计文档。

### 9.0.4 什么时候可以停

- **达标即停**：L2 通过 §9.6 门槛 → 停止训练与迭代，写 L4 总结 + 更新 L6 时间线。
- **例外停**：连续 3 轮 L3 修复后关键指标无改善（<5%），或触到已知的不可解约束 → 停下汇报，
  附"已排除项清单"，不要无脑继续调参。
- **禁止**：为了"跑满步数"而延长达标后的训练；为了指标好看而放宽评估口径（见 §9.7）。

## 9.1 训练执行目标

一句话：**用 10Hz 的 Mid360 深度帧，在线生成机器人中心 3m×3m 的局部高程图（含不确定性），
并为 50Hz 控制策略提供地形表征**，全程不依赖外部里程计、不依赖仿真真值。

```
10Hz:  depth[5760] ──► PoseEstimator(θ,φ,d) ──► RayProjection ──► 30×30 local_elev(+valid)
                                                                    │
                                          U-Net(4ch) ──► elev + logvar(30×30)
                                                                    │
                     PersistentElevationGrid ──概率融合──► 持久网格(30×30)
50Hz:  proprio ──► DisplacementEstimator(Δx,Δy,Δz,Δψ) ──► warp 持久网格 ──► crop 17×11×3
                                                                    │
                                              AME2EncoderGrid ──► map_emb[64] ──► Actor
```

两阶段训练：

| 阶段 | 目的 | 冻结对象 | 优化对象 | 入口脚本 |
|------|------|----------|----------|----------|
| 1 预热 | 让三网学会几何/补全 | GRU 行走策略 `model_8000.pt` | PoseEstimator / DisplacementEstimator / U-Net | `run_stage1_warmup.sh` |
| 2 联合蒸馏 | 学生接入蒸馏 + 高程联合优化 | stage3 教师 `model_42000.pt` | 上述三网 + AME2Encoder + Actor | `run_stage4_student.sh` |

**必须牢记的三条契约**

1. `mid360_depth`（GRU 环境，`log_k=10` 压缩）是**冻结策略的特征**，禁止改动；
   几何链路一律用米制 `mid360_depth_raw`（`log_k=0`，5761 = 5760 + age）。
2. 高程网格存的是**相对 base 的 z（地面为负）**；GT 用 `hit_z - base_z`。
   正离地高度只出现在 `elev_full` 观测里，由算法内部取负。
3. 位移/航向只能来自 `DisplacementEstimator` 的预测（含 anchor 航向自积分），
   **前向里出现仿真位姿 = 不可部署 = 必须回退**。

## 9.2 涉及文件地图

| 角色 | 路径 | 注意 |
|------|------|------|
| 预热环境 | `source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/go2_loco_elevation_warmup_cfg.py` | `height_scanner_full`(30×30 GT)、`mid360_depth_raw` |
| 目标环境（4 阶段） | `.../go2/go2_loco_attention_walk_mid360_depth_10hz_cfg.py` | `elev_full`(900) 只给算法；`mid360_depth_raw` 只给 policy 组 |
| GRU 载体环境 | `.../go2/go2_loco_skill_walk_mid360_depth_10hz_gru_cfg.py` | 载体，尽量不改 |
| agent 配置 | `.../go2/agents/rsl_rl_distillation_cfg_attention_walk_mid360_depth_10hz.py`、`..._walk_mid360_depth_10hz_gru.py` | `obs_groups` / `depth_obs_group` |
| 网络 | `rsl_rl/networks/{pose_estimator,displacement_estimator,ray_projection,neural_elevation_predictor,elevation_grid_memory,ame2_encoder_grid}.py` | 纯 torch，禁止 import isaaclab |
| 模块 | `rsl_rl/modules/student_attention_mid360.py`（学生）、`actor_critic_attention.py`（教师） | 学生含几何前端 |
| 算法 | `rsl_rl/algorithms/{elevation_warmup,attention_distillation}.py` | 损失与指标在此 |
| 训练脚本 | `scripts/reinforcement_learning/rsl_rl/{train_elevation_warmup,train_attention_mid360}.py` | 观测→GT→loss 的胶水 |
| 评估 | `scripts/experiments/diag_warmup_elevation.py`（量化）、`eval_warmup_visual.py`（可视化） | 见 §9.6 |
| 单测 | `scripts/tools/test/test_persistent_elevation_grid.py` 等 | 免仿真，秒级 |
| 启动脚本 | `scripts/train-cmd/Go2-Attention-Mid360Depth-10Hz/GPUFree_4090_24g/*.sh` | 见 §9.5 |
| 文档 | `docs/记录文档/参考改进/*`、`docs/记录文档/训练管线/*` | 必读+必更新 |
| 弃用但保留 | `rsl_rl/networks/slot_mita_encoder.py`、`terrain_local_encoder.py` | 冻结教师依赖，**禁止删除** |

## 9.3 观测契约速查

| obs group | 形状 | 语义 | 消费者 |
|-----------|------|------|--------|
| `proprioception_noised` | 6×47（GRU）/ 10×45（Attention） | 重力三元组下标 **GRU `[8:11]` / Attention `[6:9]`** | 所有网络 |
| `mid360_depth` | 5761 | `2·log(1+10r)/log(26)·2.5`，仅供冻结 GRU 策略 | GRU 策略 |
| `mid360_depth_raw` | 5761 | 米制 range + `depth_image_age` | 高程前端 / stage4 学生 |
| `height_scanner` | 187 | 17×11 特权扫描（critic/教师） | critic/teacher |
| `height_scanner_full` | 900 | 30×30 米制 GT，符号 `hit_z-base_z`（负） | 预热监督 |
| `elev_full` | 900 | 30×30 正离地高度（算法内取负） | stage4 监督 |
| `mapScans` | 187 | 教师地图 token | teacher |

> `ObservationManager` 的顺序是 **noise → clip → scale**。判断"是否被截断"必须按此顺序算，
> 且任何"把观测当物理量继续算"的下游都必须吃米制副本。

## 9.4 训练管线要点

**阶段 1（`train_elevation_warmup.py`）** 每控制步：
`PoseEstimator → RayProjection → 4 通道输入(当前投影/valid/warp 后先验/先验 valid) → U-Net →
(深度帧新鲜时) grid.fuse → 融合读出`；
损失 = `MSE(θ,φ,d) + MSE(δ) + β-NLL(β=0.5) + 1.0·L1 + 0.5·水平梯度 + 0.05·门控透传 + 0.25·memory L1`；
每 100 步存 `warmup_<step>.pt`（含三网 + ray_projection state）。

**阶段 2（`train_attention_mid360.py`）**：
冻结教师蒸馏（action/state/map_emb）+ 高程补全项；warmup 三网以 `.pt` 预加载
（47→45 维裁剪、2→4 通道零填充均已在 `load_warmup` / `--init_checkpoint` 中处理）。

**常用可调项（一次只动一个）**：损失权重、LR/余弦调度、网络宽度（≤2×）、env 数量。
**禁止**：改监督 mask 让指标好看、把 GT 塞进前向、在评估脚本里用 GT 喂网络。

## 9.5 启动脚本规范

```bash
export ISAACSIM_PATH=/root/isaacsim
export ISAACLAB_PATH=/root/gpufree-data/IsaacLab2.3     # 本机为 /home/robot/Isaac/IsaacLab2.3
bash scripts/train-cmd/Go2-Attention-Mid360Depth-10Hz/GPUFree_4090_24g/run_stage1_warmup.sh
```

- **只支持 tmux**：单 window 三 pane（左=训练，右上=`watch -n 1 nvidia-smi`，右下=tensorboard）；
  pane 用 `#{pane_id}` 定位（兼容 base-index 0/1 差异）。
- 支持 `DRY_RUN=1` 打印而不启动；可覆盖 `NUM_ENVS / MAX_STEPS / LR / LR_MIN / SEED / TAG / TB_PORT`。
- 长跑必须 `tee -a logs/<name>.log`；**禁止 `nohup … &`**（会话结束会被回收，日志会"凭空消失"）。
- 显存参考：warmup 2048 env ≈ **22.6 GiB / 24 GiB**（临界）；stage4 2048 env ≈ 11 GiB；
  OOM 时先降 env（1536 → 1024），不要先砍 batch/episode。

## 9.6 评估方式与验收口径

**量化（首选）**：`diag_warmup_elevation.py --num_envs 8 --frames 20 --headless --seed 1234 --warmup_checkpoint <pt>`

| 指标 | 含义 | 健康值 |
|------|------|--------|
| `mae_all` / `mae_centre` / `mae_periphery` | 全网格 / 中心 17×11 / 外围 | 收敛 < 0.05 / < 0.04 / < 0.08 m |
| `mae_measured_obs` | **纯几何投影**误差（不经网络） | < 0.10 m（旧 bug 时 1.18 m） |
| `mae_observed` / `mae_hole` | 有回波 / 需补全 | 前者≈几何误差，后者越小越好 |
| `grad_ratio` | `E\|Δpred\| / E\|Δgt\|` | 0.7–1.3（<0.6 变糊，>2 是噪声） |
| `edge_gain` / `flat_pred_abs` | 阶跃保真 / 平坦区虚假起伏 | 越大越好 / < 0.03 m |
| `gate_observed` | 有回波处门控（0=透传测量） | 0.2–0.5 |
| `pitch_err` / `roll_err`（含 bias） | 位姿估计 | < 0.03 rad，bias≈0 |
| `mae_fused` vs `mae_single_same` / `fused_gain` | 记忆融合收益（同 cell 比较） | `fused_gain > 0` 才开记忆 |

**口径纪律**：只在 `GT mask ∧ 有效 cell` 上求均值，绝不把 `-3` 哨兵混进误差；跨 run 比较必须固定 `--seed`。
`--memory_oracle_disp` 用真值 warp，仅用于归因（逻辑错 vs 估计器弱），不得作为成绩。

**定性**：`eval_warmup_visual.py`（三类点云 + 实时曲线），只做视觉确认。
**训练曲线**：`pose_loss/angle_loss/d_loss/displacement_loss/elevation_{nll,l1,grad,gate,memory,mse,mae}/skipped/lr`。
`elevation_nll` 为负是 β-NLL 的正常现象，**不要**当成 bug。

**阶段1 放行门槛**：全网格 MAE < 0.05 m（或中心 <0.04 且外围 <0.08）、pitch/roll < 0.03 rad、
δ 位移 < 5 mm/step、`skipped=0` 连续 3 个 eval 点。
**阶段2 放行门槛**：`elevation_completion` 稳定下降、`action_distillation` 不发散、无 NaN、
`Peak CUDA` 不触顶、导出 `policy.pt` 可 forward。

## 9.7 自主优化训练效果的准则

1. **先诊断再调参**：按指标链定位——几何(`mae_measured_obs`) → 位姿(`pitch/roll`) →
   网络(`mae_observed/hole`) → 锐度(`edge_gain/grad_ratio`)。哪一环最差先修哪一环。
2. **一次只改一个变量**，写清假设、预期指标变化、回滚点；改完必须 A/B（同 seed、同 env 数）。
3. 允许：损失权重、LR/调度、宽度、env 数、损失项增删（需 A/B 证据）。
4. 禁止：放宽/缩小监督 mask 提升指标、任何 GT 进前向、用仿真真值替代预测位移、
   在评估口径里"只算好看的子集"。
5. 若 A/B 无显著差异（<10%），**默认保留更简单/更可部署的实现**。

## 9.8 可部署性检查清单（每次改动过一遍）

- [ ] 前向只吃观测 + 自身预测；**无** `robot.data.*` / GT / 仿真时间
- [ ] 网络层不 import `isaaclab`/`omni`（依赖只许出现在 env 与脚本层）
- [ ] 单位与归一化明确：米制 vs 策略特征分开，`scale/clip` 语义写进注释
- [ ] 频率契约：10Hz 深度 / 50Hz 控制；新鲜度用数据变化或驱动时间戳判定
- [ ] 有状态模块（持久网格）随 `dones` 清零，batch 维 = env 数
- [ ] 退化输入有界：depth 全 0 / inf / NaN 时输出仍有限（不能 NaN 传播）
- [ ] 导出路径（TorchScript/ONNX）形状一致、无 Python 分支依赖
- [ ] 显存/算力：单步开销可接受，2048 env 训练不 OOM

## 9.9 改完必须自查（Review 清单）

形状与广播（尤其 `[B,H,W]` vs `[B,1,H,W]`）、单位与符号、mask 语义（valid 是"有回波"还是"GT 有效"）、
边界（空 mask / 全空洞 / 全 reset / 单 env）、随机性（WTA 采样需可复现/可关闭）、dtype 与 device、
`no_grad` 使用是否恰当（状态更新要 `no_grad`，可微读出要保留梯度）、
输入通道数一致性、checkpoint 兼容（state_dict 形状变化必须提供热启动方案，如 `--init_checkpoint`）。

## 9.10 冒烟测试强制规则

| 档 | 内容 | 时长 | 通过标准 |
|----|------|------|----------|
| L0 | 纯 torch 单测（形状/梯度/恒等性/收敛） | 秒级 | 断言全过 |
| L1 | 8 env × 25 step 预热；8 env × 2 iter stage4 | ≤2 min | 无 NaN、loss 有限、`skipped=0`、关键 obs 组形状正确 |
| L2 | `diag_warmup_elevation.py` 8 env × 20 帧（固定 seed） | ~5 min | 指标不劣于改动前基线 |

**规则**：任何影响前向/监督/观测的改动，L0+L1 必须通过才允许提交；涉及高程质量的改动追加 L2。
提交信息里写明"跑了哪几档、关键数字"。禁止"先提交再测"。

## 9.11 提交与记录

- 提交信息：`<type>: <中文描述>`（feat/fix/docs/refactor/test/chore），末尾
  `Co-Authored-By: Claude <noreply@anthropic.com>`。
- 结构性改动必须同步更新 `docs/记录文档/参考改进/`：问题 → 根因 → 改动 → 证据（数字）→ 回滚点。
- 改动前把 `git rev-parse HEAD` 写进记录；云端改动前先 `cp x x.bak.<时间戳>` 并 `md5sum` 校验。
- **禁止**修改 `_isaac_sim/`；**禁止** force push。

## 9.12 云端执行注意

- 密码/令牌不入库、不进日志；连接用交互式或 paramiko（密码走环境变量）。
- sim 退出可能挂住：`pkill -9 -f <script>` 后确认 `nvidia-smi` 显存归零再起下一个任务
  （否则会报 `CUDA error: an illegal memory access`，那是显存被占，不是代码 bug）。
- 2048 env 首次初始化约 **30–35 min**（O(env) 的 mesh 注册，两轮），不要误判卡死；
  进度看 `/tmp/isaaclab/logs/isaaclab_*.log` 里的 `env_XXXX`。
- checkpoint 兼容矩阵：`v1–v3`(2ch，已废) / `v4`(2ch) / 记忆版(4ch，需 `--init_checkpoint` 热启动)。
- 训练完成后先 `diag` 再上 stage4；不要拿未验收的 warmup 权重开蒸馏。
- **短信通知**：云端已装 `sms-notify` 技能（`/root/.codex/skills/sms-notify`，Node v22.16.0 在
  `/usr/local/bin/node`）。长训练/蒸馏结束后可执行
  `cd /root/.codex/skills/sms-notify && node scripts/send.cjs "<内容>" --channel codex`
  通知用户；⚠️ `send.cjs` **没有 `--help`**，第一个参数就是短信正文，误用会造成真实短信。

## 9.13 已知坑（历史教训，勿重犯）

| 坑 | 现象 | 正确做法 |
|----|------|----------|
| 深度用压缩特征当米 | 纯投影误差 1.18 m，网络学会忽略测量 | 几何链路用 `mid360_depth_raw` |
| GT 符号与网格相反 | gated 透传失效，台阶被抹平 | GT = `hit_z - base_z`（负） |
| 时间平均估位姿 | 2Hz 步态下相位滞后，误差卡 0.05 rad | 取最新帧 + 重力解析先验 |
| 两级 stride-2 U-Net | 最细特征 0.4 m/格，无法表示一格台阶 | 单级 stride-2 + 全分辨率解码 |
| gate 初值≈0.5 | 把自身平滑值混进观测 | 门控权重零初始化 + bias −5 |
| `meshgrid` 同名参数 | warp 把地图转置，融合反而更差 | 显式广播 + 恒等 warp 断言 |
| `grid_sample(padding_mode="border")` | 边界值漫灌，覆盖率 58%→93% 假有效 | zero padding + 同步 warp 掩码 |
| reset 帧进位移 GT | loss 冲到 20+，污染权重 | 用 `dones` 掩码剔除 |
| 位移真值/仿真 yaw | 训练好看、实机不可用 | 一律用估计值，航向自积分 |
| `nohup &` 起训练 | 进程随会话被回收，日志消失 | tmux + `tee` |

---

> **最后更新**: 2026-12-16（新增第 9 章：Go2 深度高程管线自动化执行准则）
> **维护者**: Isaac Lab Project Developers
