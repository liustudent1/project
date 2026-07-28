from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from envs.region_autonomous.no_expert_isaac_binding import IsaacBindingConfig
from envs.region_autonomous.no_expert_isaac_binding_v2 import BINDING_V2_SCHEMA_VERSION, binding_v2_contract_hash, binding_v2_contract_payload
from envs.tool_frames import TCP_FRAME_CONTRACT_HASH, TCP_FRAME_PHYSICAL_CONFIRMATION
from planning.deposition_contract import DEPOSITION_MODEL_CONTRACT_HASH
from planning.no_expert_observation_contract import OBSERVATION_SCHEMA_HASH
from planning.no_expert_region_mdp import PROBLEM_SCHEMA_HASH as V1_PROBLEM_HASH
from planning.no_expert_region_mdp_v2 import PROBLEM_V2_SCHEMA_VERSION, problem_v2_contract_hash, problem_v2_contract_payload
from planning.no_expert_reward_model import REWARD_SCHEMA_HASH as V1_REWARD_HASH, RewardState
from planning.no_expert_reward_model_v2 import (
    REWARD_V2_SCHEMA_VERSION,
    RewardV2Normalization,
    calibrate_quality_reference,
    completion_score,
    compute_reward_components_v2,
    exit_quality_gate,
    normalized_motion_cost,
    quality_potential_v2,
    quality_progress_raw,
    reject_training_until_v2_weights_are_frozen,
    reward_v2_contract_hash,
    reward_v2_contract_payload,
)


V1_PROBLEM_HASH_FROZEN = "6d0233d42c68b48337488e6b4a3e55e8519d17d39dd7b628c82d19ebc3d063c9"
V1_REWARD_HASH_FROZEN = "fbe6aa26de80a95fdaec4f7736fc796566f169c252f97dfc5a41476a50843cae"


def _state(thickness: torch.Tensor, *, target: torch.Tensor | None = None, allowed: torch.Tensor | None = None) -> RewardState:
    n = thickness.numel()
    return RewardState(
        thickness=thickness.clone(),
        target_mask=torch.ones(n, dtype=torch.bool) if target is None else target.clone(),
        forbidden_mask=torch.zeros(n, dtype=torch.bool),
        valid_mask=torch.ones(n, dtype=torch.bool),
        allowed_deposition_mask=torch.ones(n, dtype=torch.bool) if allowed is None else allowed.clone(),
        nearest_legal_exit_distance_m=1.0,
    )


def _normalization() -> RewardV2Normalization:
    return RewardV2Normalization(quality_reference=0.01, nominal_actual_joint_delta=(0.01,) * 5, region_length_scale_m=1.0)


def test_v1_contract_hashes_are_preserved() -> None:
    assert V1_PROBLEM_HASH == V1_PROBLEM_HASH_FROZEN
    assert V1_REWARD_HASH == V1_REWARD_HASH_FROZEN


def test_reward_v2_hash_is_deterministic_and_changes_with_normalization() -> None:
    first = _normalization()
    assert reward_v2_contract_hash(first) == reward_v2_contract_hash(first)
    assert reward_v2_contract_hash(first) != reward_v2_contract_hash(replace(first, quality_reference=0.02))
    assert reward_v2_contract_payload(first)["schema_version"] == REWARD_V2_SCHEMA_VERSION


def test_v2_problem_and_binding_hashes_are_deterministic() -> None:
    normalization = _normalization()
    problem = problem_v2_contract_payload(normalization, region_archive_hash="a" * 64, robot_usd_hash="b" * 64)
    assert problem["schema_version"] == PROBLEM_V2_SCHEMA_VERSION
    assert problem_v2_contract_hash(normalization, region_archive_hash="a" * 64, robot_usd_hash="b" * 64) == problem_v2_contract_hash(normalization, region_archive_hash="a" * 64, robot_usd_hash="b" * 64)
    config = IsaacBindingConfig(robot_usd_path="D:/robot.usd", robot_usd_hash="b" * 64, robot_prim_path="{ENV_REGEX_NS}/Robot", region_archive_hash="a" * 64)
    assert binding_v2_contract_payload(config, normalization)["schema_version"] == BINDING_V2_SCHEMA_VERSION
    assert binding_v2_contract_hash(config, normalization) == binding_v2_contract_hash(config, normalization)


def test_observation_tcp_deposition_and_region_hashes_are_not_reformulated() -> None:
    normalization = _normalization()
    problem = problem_v2_contract_payload(normalization, region_archive_hash="a" * 64, robot_usd_hash="b" * 64)
    assert problem["observation_schema_hash"] == OBSERVATION_SCHEMA_HASH
    assert problem["tcp_frame_contract_hash"] == TCP_FRAME_CONTRACT_HASH
    assert problem["deposition_model_contract_hash"] == DEPOSITION_MODEL_CONTRACT_HASH
    assert problem["region_archive_hash"] == "a" * 64


@pytest.mark.parametrize("start", [0.0, 0.4, 0.79])
def test_underpaint_increment_has_positive_quality_progress(start: float) -> None:
    current = _state(torch.full((16,), start))
    next_state = _state(torch.full((16,), start + 0.01))
    assert quality_progress_raw(current, next_state, target_thickness=1.0, h_min=0.8, h_max=1.25) > 0.0


def test_near_target_progress_magnitude_decreases() -> None:
    under = quality_progress_raw(_state(torch.zeros(16)), _state(torch.full((16,), 0.01)), target_thickness=1.0, h_min=0.8, h_max=1.25)
    near = quality_progress_raw(_state(torch.full((16,), 0.99)), _state(torch.ones(16)), target_thickness=1.0, h_min=0.8, h_max=1.25)
    assert near > 0.0 and near < under


def test_overpaint_increment_has_negative_quality_progress() -> None:
    current = _state(torch.full((16,), 1.30))
    next_state = _state(torch.full((16,), 1.31))
    assert quality_progress_raw(current, next_state, target_thickness=1.0, h_min=0.8, h_max=1.25) < 0.0


def test_no_thickness_change_is_strictly_zero() -> None:
    state = _state(torch.linspace(0.0, 2.0, 16))
    assert quality_progress_raw(state, _state(state.thickness), target_thickness=1.0, h_min=0.8, h_max=1.25) == 0.0


def test_forbidden_only_or_non_target_deposition_has_no_legal_quality_gain() -> None:
    target = torch.tensor([True, True, False, False])
    current = _state(torch.zeros(4), target=target)
    next_state = _state(torch.tensor([0.0, 0.0, 0.2, 0.2]), target=target)
    assert quality_progress_raw(current, next_state, target_thickness=1.0, h_min=0.8, h_max=1.25) == 0.0


def test_quality_potential_is_finite_and_continuous_near_bounds() -> None:
    values = [quality_potential_v2(torch.full((32,), x), torch.ones(32, dtype=torch.bool)) for x in (0.799999, 0.8, 0.800001, 1.249999, 1.25, 1.250001)]
    assert all(torch.isfinite(torch.tensor(values)))
    assert max(abs(values[i + 1] - values[i]) for i in range(len(values) - 1)) < 0.5


def test_quality_reference_is_median_positive_and_has_no_m6_source() -> None:
    assert calibrate_quality_reference([-1.0, 0.01, 0.03, 0.02]) == pytest.approx(0.02)
    source = reward_v2_contract_payload(_normalization())["normalization"]["quality_reference_source"]
    assert "canonical_valid_pulses" in source and "m6" not in source.lower()


def test_normalized_motion_cost_is_dimensionless_and_joint_balanced() -> None:
    normalization = _normalization()
    costs = []
    for index in range(5):
        delta = torch.zeros(5); delta[index] = 0.01
        costs.append(normalized_motion_cost(delta, normalization.nominal_actual_joint_delta))
    assert costs == pytest.approx([-0.2] * 5)


def test_exit_gate_suppresses_low_completion_and_is_continuous() -> None:
    assert exit_quality_gate(0.0) == 0.0
    assert exit_quality_gate(0.79) == 0.0
    assert 0.0 < exit_quality_gate(0.875) < 1.0
    assert exit_quality_gate(0.95) == 1.0
    assert completion_score(-1.0, -1.0) == pytest.approx(0.0, abs=1e-7)


def test_v2_scalarization_excludes_duplicate_threshold_metrics() -> None:
    membership = reward_v2_contract_payload(_normalization())["future_scalarization_membership"]
    eligible = membership["eligible_nonterminal"]
    assert "quality_progress_normalized" in eligible
    for name in ("coverage_progress_diagnostic", "underpaint_reduction_diagnostic", "overpaint_increase_diagnostic"):
        assert name in membership["diagnostic_only"] and name not in eligible


def test_v2_reward_has_zero_quality_for_motion_only() -> None:
    state = _state(torch.zeros(8))
    result = compute_reward_components_v2(state, _state(torch.zeros(8)), torch.full((5,), 0.01), previous_spray_request=False, spray_request=False, reset_quality_potential=quality_potential_v2(state.thickness, state.target_mask), normalization=_normalization())
    assert result.quality_progress_raw == 0.0
    assert result.quality_progress_normalized == 0.0
    assert result.motion_cost_normalized < 0.0


def test_training_guard_rejects_unfrozen_v2_weights() -> None:
    assert reward_v2_contract_payload(_normalization())["final_reward_weights_frozen"] is False
    with pytest.raises(RuntimeError, match="training is disabled"):
        reject_training_until_v2_weights_are_frozen()


def test_no_m6_dependency_and_physical_confirmation_pending() -> None:
    sources = " ".join(str(value) for value in reward_v2_contract_payload(_normalization()).values()).lower()
    assert "m6" not in sources
    assert TCP_FRAME_PHYSICAL_CONFIRMATION is False
