from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from envs.region_autonomous.no_expert_isaac_binding import (
    BINDING_SCHEMA_VERSION,
    STEP_ORDER,
    IsaacBindingConfig,
    NoExpertIsaacBinding,
    binding_contract_hash,
    binding_contract_payload,
    reject_training_until_reward_weights_are_frozen,
    runtime_source_audit,
)
from envs.tool_frames import TCP_FRAME_CONTRACT_HASH, TCP_FRAME_PHYSICAL_CONFIRMATION
from planning.deposition_contract import DEPOSITION_MODEL_CONTRACT_HASH
from planning.no_expert_observation_contract import OBSERVATION_DIM, OBSERVATION_SCHEMA_HASH
from planning.no_expert_region_mdp import PROBLEM_SCHEMA_HASH
from planning.no_expert_reward_model import REWARD_SCHEMA_HASH


ROOT = Path(__file__).resolve().parents[1]


def _config() -> IsaacBindingConfig:
    return IsaacBindingConfig(
        robot_usd_path=str(ROOT / "source/arm_project/arm_project/robots/moxing2/PRO.usd"),
        robot_usd_hash="a" * 64,
        robot_prim_path="{ENV_REGEX_NS}/Robot",
        region_archive_hash="b" * 64,
    )


def test_binding_hash_is_deterministic_and_schema_is_frozen() -> None:
    config = _config()
    assert binding_contract_hash(config) == binding_contract_hash(config)
    assert binding_contract_payload(config)["schema_version"] == BINDING_SCHEMA_VERSION


def test_binding_references_all_m70_hashes() -> None:
    contracts = binding_contract_payload(_config())["m70_contracts"]
    assert contracts["problem_hash"] == PROBLEM_SCHEMA_HASH
    assert contracts["observation_hash"] == OBSERVATION_SCHEMA_HASH
    assert contracts["reward_hash"] == REWARD_SCHEMA_HASH
    assert contracts["tcp_frame_contract_hash"] == TCP_FRAME_CONTRACT_HASH
    assert contracts["deposition_model_contract_hash"] == DEPOSITION_MODEL_CONTRACT_HASH


@pytest.mark.parametrize("field,value", [("seed", 1), ("device", "cuda:1"), ("region_archive_hash", "c" * 64)])
def test_binding_hash_changes_with_runtime_or_region_contract(field: str, value) -> None:
    original = _config()
    if field == "device":
        with pytest.raises(ValueError):
            replace(original, **{field: value})
        return
    assert binding_contract_hash(original) != binding_contract_hash(replace(original, **{field: value}))


def test_environment_type_and_single_cuda_environment_are_explicit() -> None:
    environment = binding_contract_payload(_config())["environment"]
    assert environment["type"] == "ManagerBasedRLEnv"
    assert environment["num_envs"] == 1 and environment["device"] == "cuda:0"


def test_action_reference_scale_and_normal_actuator_are_explicit() -> None:
    actuator = binding_contract_payload(_config())["actuator"]
    assert actuator["relative_reference"] == "current_actual_joint_position"
    assert actuator["joint_delta_scale"] == 0.025
    assert actuator["mode"] == "normal_implicit_absolute_joint_position_target"


def test_control_step_order_has_one_post_physics_deposition_update() -> None:
    assert STEP_ORDER.index("simulate_control_decimation_physics_steps") < STEP_ORDER.index("one_canonical_deposition_update")
    assert STEP_ORDER.count("one_canonical_deposition_update") == 1
    assert binding_contract_payload(_config())["deposition_updates_per_control_step"] == 1


def test_observation_dimension_and_hash_are_not_changed() -> None:
    assert OBSERVATION_DIM == 465
    assert len(OBSERVATION_SCHEMA_HASH) == 64


def test_runtime_sources_use_actual_joint_link5_and_tcp() -> None:
    sources = runtime_source_audit()
    assert "robot.data.joint_pos" in sources["joint_position"]
    assert "Link_5" in sources["tcp"]
    assert sources["command_state_used_for_observation"] is False
    assert sources["legacy_sensor_used_for_spray_tcp"] is False


def test_local_patch_semantics_are_explicit_and_actual_tcp_centered() -> None:
    sources = runtime_source_audit()
    assert "actual TCP" in sources["local_patch_center"]
    assert sources["local_patch_interpolation"] == "nearest_cell_round"
    assert sources["local_patch_boundary_padding"] == "constant_zero"


def test_training_is_rejected_while_reward_weights_are_unfrozen() -> None:
    payload = binding_contract_payload(_config())
    assert payload["reward_mode"] == "diagnostic_components_only"
    assert payload["reward_weights_frozen"] is False and payload["training_allowed"] is False
    with pytest.raises(RuntimeError, match="training is disabled"):
        reject_training_until_reward_weights_are_frozen()


def test_physical_confirmation_pending_is_preserved() -> None:
    assert TCP_FRAME_PHYSICAL_CONFIRMATION is False
    assert binding_contract_payload(_config())["physical_confirmation_pending"] is True


def test_binding_control_step_contains_no_direct_joint_state_write() -> None:
    source = (ROOT / "envs/region_autonomous/no_expert_isaac_binding.py").read_text(encoding="utf-8")
    step_source = source[source.index("    def step(self, action:"):]
    assert "write_joint_position_to_sim" not in step_source
    assert "write_joint_velocity_to_sim" not in step_source
    assert "action_manager.process_action" in step_source


def test_binding_uses_runtime_link5_for_tcp_and_canonical_updater() -> None:
    source = (ROOT / "envs/region_autonomous/no_expert_isaac_binding.py").read_text(encoding="utf-8")
    assert "robot.data.body_pos_w" in source and "robot.data.body_quat_w" in source
    assert "link5_spray_tcp_pose_torch" in source
    assert "self.updater.update(self.env, dt=self.config.control_dt_s)" in source


def test_reset_state_clears_episode_history_and_counters() -> None:
    binding = object.__new__(NoExpertIsaacBinding)
    binding.env = type("FakeEnv", (), {"device": torch.device("cpu")})()
    binding.elapsed_steps = 8
    binding.previous_spray_request = True
    binding.total_deposition_updates = 12
    binding.reset_state_only()
    assert binding.elapsed_steps == 0 and not binding.previous_spray_request
    assert torch.equal(binding.previous_action, torch.zeros(6))
    assert binding.episode_deposition_updates == 0
    assert binding.total_deposition_updates == 12


def test_region_source_is_canonical_and_not_a_replay_archive() -> None:
    payload = binding_contract_payload(_config())["region"]
    assert payload["source"] == "RegionTaskLoader"
    source = (ROOT / "envs/region_autonomous/no_expert_isaac_binding.py").read_text(encoding="utf-8")
    assert "full_region_replay_archive" not in source
    assert "source_rollout" not in source


def test_probe_script_is_diagnostic_and_does_not_load_training_components() -> None:
    source = (ROOT / "scripts/run_m71_isaac_binding.py").read_text(encoding="utf-8")
    assert "scripted_diagnostic_probe" in source
    assert '"training_started": False' in source
    assert '"actor_loaded": False' in source
    assert "rsl_rl" not in source.lower().replace('"rsl_rl_used": false', "")


def test_probe_script_covers_valid_invalid_tail_and_repeatability() -> None:
    source = (ROOT / "scripts/run_m71_isaac_binding.py").read_text(encoding="utf-8")
    for token in ("valid_spray_pulse_first", "no_valid_footprint_pulse", "no_tail_spray", "m71_repeatability.json"):
        assert token in source


def test_termination_order_is_frozen_in_step_order_contract() -> None:
    assert STEP_ORDER.index("compute_raw_reward_components") < STEP_ORDER.index("evaluate_constraints_and_termination")
    assert STEP_ORDER.index("evaluate_constraints_and_termination") < STEP_ORDER.index("build_465_dimensional_next_observation")


def test_app_dependent_environment_exposes_465_and_diagnostic_reward_only() -> None:
    source = (ROOT / "envs/region_autonomous/no_expert_isaac_env.py").read_text(encoding="utf-8")
    assert "OBSERVATION_DIM" in source and "no_expert_state" in source
    assert "diagnostic_components_only" in source
    assert "reject_training_until_reward_weights_are_frozen" in source
    assert "RegionAutonomousRewardsCfg" not in source


def test_public_environment_step_delegates_to_binding_without_state_write() -> None:
    source = (ROOT / "envs/region_autonomous/no_expert_isaac_env.py").read_text(encoding="utf-8")
    step = source[source.index("    def step(self, action:"):]
    assert "binding.step(action)" in step
    assert "write_joint_position_to_sim" not in step
    assert "write_joint_velocity_to_sim" not in step


def test_post_process_finalizer_records_exit_and_error_scan() -> None:
    source = (ROOT / "scripts/finalize_m71_results.py").read_text(encoding="utf-8")
    assert 'checks["error_scan"]' in source
    assert 'checks["application_closed"]' in source
    assert '"allow_m72_random_policy_diagnostics"' in source
