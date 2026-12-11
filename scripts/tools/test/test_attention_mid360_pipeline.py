# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Static checks for the Attention-Mid360Depth-10Hz pipeline."""

from pathlib import Path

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
    assert "ActorCriticAttentionAME2" in teacher
    assert '"basic": ["proprioception", "privileged"]' in teacher
    assert "terrain_use_fusion=False" in teacher
    assert "slot_num_slots=8" in teacher
    assert "slot_top_k=8" in teacher
    assert "RslRlAttentionDistillationPolicyCfg" in student
    assert "required_teacher_stage = \"stage3\"" in student
    assert "history_length=20" in student
    assert "slot_num_slots=8" in student
    assert "slot_top_k=8" in student
    assert "action_distill_weight=1.0" in student
    assert "depth_obs_group=\"mid360_depth_image\"" in student
    assert "completion_switch_warmup_iters=500" in student

