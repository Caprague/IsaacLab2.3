# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Test episode logging without importing the simulator or constructing a policy."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


def test_episode_statistics_logging() -> None:
    source = Path(__file__).resolve().parents[3] / "rsl_rl/runners/attention_distillation_runner.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_log_episode_infos")
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    recorded = {}
    runner = SimpleNamespace(
        device="cpu", writer=SimpleNamespace(add_scalar=lambda tag, value, step: recorded.update({tag: (value, step)}))
    )
    log = namespace["_log_episode_infos"]
    log(
        runner,
        [
            {"Episode_Reward/tracking": torch.tensor(2.0), "Curriculum/terrain_levels": 3.0, "empty": []},
            {"Episode_Reward/tracking": torch.tensor([4.0, 6.0]), "length": 10},
            {"Curriculum/terrain_levels": torch.tensor(5), "Episode_Termination/time_out": 1.0},
        ],
        7,
    )
    assert recorded == {
        "Episode_Reward/tracking": (4.0, 7),
        "Curriculum/terrain_levels": (4.0, 7),
        "Episode/length": (10.0, 7),
        "Episode_Termination/time_out": (1.0, 7),
    }
    log(runner, [], 8)
    runner.writer = None
    log(runner, [{"unused": 1}], 9)
