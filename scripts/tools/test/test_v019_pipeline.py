# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Static consistency checks for the v0.1.9 Go2 three-stage pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
GRU_CONFIG = (
    PROJECT_ROOT / "source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/"
    "go2_loco_skill_walk_mid360_depth_10hz_gru_cfg.py"
)
DAGGER_CONFIG = (
    PROJECT_ROOT / "source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/"
    "go2_loco_skill_walk_mid360_depth_10hz_gru_dagger_cfg.py"
)
UNITREE_CONFIG = PROJECT_ROOT / "source/isaaclab_assets/isaaclab_assets/robots/unitree.py"
TASK_REGISTRY = (
    PROJECT_ROOT / "source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/__init__.py"
)
STAGE3_AGENT = (
    PROJECT_ROOT / "source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/agents/"
    "rsl_rl_distillation_cfg_walk_mid360_depth_10hz_gru.py"
)
DAGGER_AGENT = (
    PROJECT_ROOT / "source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/agents/"
    "rsl_rl_distillation_dagger_cfg_walk_mid360_depth_10hz_gru.py"
)


def test_gru_stage_mapping_uses_stage3_for_student_distillation():
    """The GRU pipeline no longer has a Stage3 teacher or Stage4 student branch."""
    source = GRU_CONFIG.read_text(encoding="utf-8")

    assert "class Go2LocomotionSkillEnvCfg_Stage3Student" in source
    assert 'stage: str = "stage3"' in source
    assert "_apply_stage4_config" not in source
    assert "orin_nx_loader" not in source
    assert "add_nx_loader_mass" not in source
    assert "random_loader_com" not in source


def test_dagger_uses_stage3_and_requires_stage2_teacher_metadata():
    """DAgger owns the Stage3 student config and validates a Stage2 teacher checkpoint."""
    dagger_source = DAGGER_CONFIG.read_text(encoding="utf-8")
    train_source = (PROJECT_ROOT / "scripts/reinforcement_learning/rsl_rl/train.py").read_text(encoding="utf-8")
    dagger_agent = (
        PROJECT_ROOT / "source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/agents/"
        "rsl_rl_distillation_dagger_cfg_walk_mid360_depth_10hz_gru.py"
    ).read_text(encoding="utf-8")

    assert "Go2LocomotionSkillEnvCfg_Stage3Student" in dagger_source
    assert 'stage: str = "stage4"' not in dagger_source
    assert 'required_teacher_stage: str = "stage2"' in dagger_agent
    assert "_validate_teacher_checkpoint_stage" in train_source


def test_new_mid360_asset_and_student_task_are_registered():
    """The simplified Mid360 robot and dedicated student task are available."""
    unitree_source = UNITREE_CONFIG.read_text(encoding="utf-8")
    registry_source = TASK_REGISTRY.read_text(encoding="utf-8")

    assert "UNITREE_GO2_MID360_CFG = UNITREE_GO2_SELF_COLIISIONS_CFG.replace" in unitree_source
    assert "Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-Student" in registry_source
    assert "Go2-Loco-Skill-Walk-Mid360Depth-10Hz-GRU-Stage2Teacher" in registry_source


def test_stage2_teacher_has_forward_facing_heading_majority():
    """Stage2 mixes velocity-facing headings with auxiliary sampled headings."""
    source = GRU_CONFIG.read_text(encoding="utf-8")
    command_block = source.split("def _apply_omnidirectional_commands", 1)[1].split("def _apply_stage2_config", 1)[0]

    assert "class Go2LocomotionSkillEnvCfg_Stage2Teacher" in source
    assert "self.commands.base_velocity.rel_vel_world_envs = 0.75" in command_block
    assert "lin_vel_x=(-1.0, 1.0)" in command_block
    assert "lin_vel_y=(-1.0, 1.0)" in command_block
    assert "heading=(-math.pi, math.pi)" in command_block


def test_all_stages_use_repaired_mid360_morphology():
    """All teacher and student stages use the repaired Mid360 asset without head-link dependencies."""
    source = GRU_CONFIG.read_text(encoding="utf-8")
    stage1_block = source.split("def _apply_stage1_config", 1)[1].split("def _apply_omnidirectional_commands", 1)[0]
    stage2_block = source.split("def _apply_stage2_config", 1)[1].split("def _apply_stage3_robot_config", 1)[0]
    stage3_block = source.split("def _apply_stage3_robot_config", 1)[1].split("def _apply_stage3_config", 1)[0]

    assert "UNITREE_GO2_MID360_CFG.replace" in stage1_block
    assert "UNITREE_GO2_MID360_CFG.replace" in stage2_block
    assert "UNITREE_GO2_MID360_CFG.replace" in stage3_block
    assert 'body_names="head_mid360_loader"' not in source
    assert 'body_names="head_mid360"' not in source
    assert "{ENV_REGEX_NS}/Robot/base/HeadMid360Loader" in source
    assert "{ENV_REGEX_NS}/Robot/base/HeadMid360" in source


def test_only_stage1_uses_stuck_assistance_push():
    """Stage1 retains push_jump; Stage2 and Stage3 use the standard random push only."""
    source = GRU_CONFIG.read_text(encoding="utf-8")
    stage1_block = source.split("def _apply_stage1_config", 1)[1].split("def _apply_omnidirectional_commands", 1)[0]
    stage2_block = source.split("def _apply_stage2_config", 1)[1].split("def _apply_stage3_robot_config", 1)[0]
    stage3_block = source.split("def _apply_stage3_robot_config", 1)[1].split("def _apply_stage3_config", 1)[0]

    assert "self.events.push_jump = EventTerm" in stage1_block
    assert "push_jump" not in stage2_block
    assert "push_jump" not in stage3_block


def test_stage3_distillation_preserves_stage2_mdp_settings():
    """Stage3 changes observations/sensors but retains the teacher rewards and randomizations."""
    source = GRU_CONFIG.read_text(encoding="utf-8")
    stage3_block = source.split("def _apply_stage3_robot_config", 1)[1].split("def _apply_stage3_config", 1)[0]

    assert "self.rewards." not in stage3_block
    assert "self.events." not in stage3_block
    assert "self._apply_omnidirectional_commands()" in stage3_block


def test_stage3_is_fully_student_driven():
    """Standard Stage3 distillation does not mix teacher-driven environments into rollouts."""
    source = STAGE3_AGENT.read_text(encoding="utf-8")

    assert "teacher_driving = False" in source
    assert "teacher_driving_mode" not in source
    assert "teacher_driving_ratio" not in source


def test_dagger_shared_training_profile_matches_stage3():
    """DAgger keeps replay, but its live training profile matches Stage3 distillation."""
    stage3_source = STAGE3_AGENT.read_text(encoding="utf-8")
    dagger_source = DAGGER_AGENT.read_text(encoding="utf-8")

    for expected in (
        "num_steps_per_env = 120",
        "num_learning_epochs=2",
        "gradient_length=10",
        "learning_rate=1.0e-3",
        'loss_type="mse"',
        "align_weight_depth=1.0",
        "align_weight_privilege=1.0",
    ):
        assert expected in stage3_source
        assert expected in dagger_source

    assert "burn_in_steps=16" in dagger_source
