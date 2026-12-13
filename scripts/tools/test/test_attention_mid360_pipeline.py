# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Static checks for the Attention-Mid360Depth-10Hz pipeline."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
GO2_DIR = (
    PROJECT_ROOT
    / "source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2"
)


def test_env_stage_classes_and_robot():
    source = (GO2_DIR / "go2_loco_attention_walk_mid360_depth_10hz_cfg.py").read_text(encoding="utf-8")
    assert "class Go2AttentionMid360EnvCfg_Stage1Teacher" in source
    assert "class Go2AttentionMid360EnvCfg_Stage2Teacher" in source
    assert "class Go2AttentionMid360EnvCfg_Stage3Teacher" in source
    assert "class Go2AttentionMid360EnvCfg_Stage4Student" in source
    assert "UNITREE_GO2_MID360_CFG.replace" in source
    assert "mid360_points_mask" in source
    assert "mid360_depth_image" in source
    assert "mid360_body_label" in source
    assert "update_mesh_ids=True" in source
    assert "RayCasterLidarCfg" in source


def test_task_registrations():
    registry = (GO2_DIR / "__init__.py").read_text(encoding="utf-8")
    for task_id in (
        "Go2-Loco-Attention-Walk-Mid360Depth-10Hz-Stage1Teacher",
        "Go2-Loco-Attention-Walk-Mid360Depth-10Hz-Stage2Teacher",
        "Go2-Loco-Attention-Walk-Mid360Depth-10Hz-Stage3Teacher",
        "Go2-Loco-Attention-Walk-Mid360Depth-10Hz-Stage4Student",
        "Go2-Loco-Attention-Walk-Mid360Depth-10Hz-Play",
    ):
        assert task_id in registry


def test_teacher_and_student_agent_configs():
    teacher = (GO2_DIR / "agents/rsl_rl_ppo_cfg_attention_walk_mid360_depth_10hz.py").read_text(encoding="utf-8")
    student = (GO2_DIR / "agents/rsl_rl_distillation_cfg_attention_walk_mid360_depth_10hz.py").read_text(
        encoding="utf-8"
    )
    assert "RslRlPpoActorCriticCfgAttention" in teacher
    assert "ActorCriticAttentionAME2" not in teacher
    assert '"basic": ["proprioception"]' in teacher
    assert "mha_num_heads=8" in teacher
    assert "basic_obs_dims_list=[3, 3, 3, 12, 12, 12]" in teacher
    assert "basic_obs_history_length=3" in teacher
    assert "RslRlAttentionDistillationPolicyCfg" in student
    assert "required_teacher_stage = \"stage3\"" in student
    assert "history_length=10" in student
    assert "slot_num_slots=8" in student
    assert "slot_top_k=8" in student
    assert "action_distill_weight=1.0" in student
    assert "state_align_weight=0.5" in student
    assert "depth_obs_group=\"mid360_depth_image\"" in student
    assert "completion_switch_warmup_iters=500" in student
    assert "print_interval = 1" in student


def test_training_disables_debug_visualization_and_video_defaults_off():
    """Training avoids expensive markers while Play configs retain visualization."""
    env_cfg = (GO2_DIR / "go2_loco_attention_walk_mid360_depth_10hz_cfg.py").read_text(encoding="utf-8")
    train_script = (PROJECT_ROOT / "scripts/reinforcement_learning/rsl_rl/train_attention_mid360.py").read_text(
        encoding="utf-8"
    )

    assert "self._set_debug_visualization(False)" in env_cfg
    assert env_cfg.count("self._set_debug_visualization(True)") == 2
    assert 'parser.add_argument("--video", action="store_true", default=False' in train_script


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("has_lidar", [False, True])
def test_debug_visualization_toggle_updates_all_sensors(enabled: bool, has_lidar: bool) -> None:
    """The toggle preserves sensors and handles teacher scenes without a LiDAR."""
    config_path = GO2_DIR / "go2_loco_attention_walk_mid360_depth_10hz_cfg.py"
    module = ast.parse(config_path.read_text(encoding="utf-8"))
    env_class = next(
        node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "Go2AttentionMid360EnvCfg"
    )
    toggle = next(
        node
        for node in env_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "_set_debug_visualization"
    )
    namespace = {}
    exec(compile(ast.Module(body=[toggle], type_ignores=[]), str(config_path), "exec"), namespace)
    sensors = {
        name: SimpleNamespace(debug_vis=not enabled)
        for name in (
            "base_height_scanner",
            "base_map_scanner",
            "FL_foot_height_scanner",
            "FR_foot_height_scanner",
            "RL_foot_height_scanner",
            "RR_foot_height_scanner",
            "FL_foot_edge_detecter",
            "FR_foot_edge_detecter",
            "RL_foot_edge_detecter",
            "RR_foot_edge_detecter",
        )
    }
    lidar = SimpleNamespace(debug_vis=not enabled) if has_lidar else None
    scene = SimpleNamespace(**sensors, head_mid360_scanner=lidar)
    command = SimpleNamespace(debug_vis=not enabled)
    env = SimpleNamespace(scene=scene, commands=SimpleNamespace(base_velocity=command))

    namespace["_set_debug_visualization"](env, enabled)

    assert command.debug_vis is enabled
    assert all(sensor.debug_vis is enabled for sensor in sensors.values())
    assert scene.head_mid360_scanner is lidar
    if lidar is not None:
        assert lidar.debug_vis is enabled

