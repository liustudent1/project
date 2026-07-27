from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from envs.region_autonomous.action_adapter import RegionActionContext
from envs.tool_frames import TCP_FRAME_PHYSICAL_CONFIRMATION
from planning.no_expert_leakage_audit import (
    PROHIBITED_POLICY_TOKENS,
    audit_no_expert_policy_boundary,
)
from planning.no_expert_observation_contract import (
    OBSERVATION_DIM,
    OBSERVATION_FIELDS,
    OBSERVATION_SCHEMA_HASH,
    NoExpertObservationState,
    build_no_expert_observation,
    observation_contract_payload,
    observation_dependency_registry,
)
from planning.no_expert_region_mdp import (
    ActualRuntimeState,
    ConstraintSnapshot,
    NoExpertCMDPConfig,
    NoExpertSingleEnvSkeleton,
    action_contract_payload,
    constraint_contract_payload,
    evaluate_termination,
    problem_contract_payload,
    termination_contract_payload,
)
from planning.no_expert_reward_model import (
    REWARD_COMPONENT_DEFINITIONS,
    RewardEvents,
    RewardState,
    compute_reward_components,
    reward_contract_payload,
    reward_dependency_registry,
)


class FakeNormalActuator:
    def __init__(self, state: ActualRuntimeState) -> None:
        self.state = state
        self.target = state.joint_position.clone()
        self.step_calls = 0

    def write_joint_position_target(self, target: torch.Tensor) -> None:
        self.target = target.clone()

    def step_physics(self, substeps: int) -> None:
        self.step_calls += 1
        old = self.state.joint_position
        self.state = replace(
            self.state,
            joint_position=self.target.clone(),
            joint_velocity=(self.target - old) / 0.02,
        )

    def read_actual_runtime_state(self) -> ActualRuntimeState:
        return self.state


def _observation_state() -> NoExpertObservationState:
    shape = (40, 40)
    thickness = torch.zeros(shape, dtype=torch.float32)
    target = torch.ones(shape, dtype=torch.bool)
    forbidden = torch.zeros(shape, dtype=torch.bool)
    valid = torch.ones(shape, dtype=torch.bool)
    rows = torch.arange(40, dtype=torch.float32)
    columns = torch.arange(40, dtype=torch.float32)
    rr, cc = torch.meshgrid(rows, columns, indexing="ij")
    boundary = torch.minimum(torch.minimum(rr, 39 - rr), torch.minimum(cc, 39 - cc)) * 0.035
    return NoExpertObservationState(
        thickness=thickness,
        target_mask=target,
        forbidden_mask=forbidden,
        valid_mask=valid,
        boundary_distance_m=boundary,
        actual_joint_position=torch.zeros(5),
        actual_joint_velocity=torch.zeros(5),
        joint_lower=-torch.ones(5),
        joint_upper=torch.ones(5),
        joint_velocity_limit=torch.full((5,), 2.0),
        actual_tcp_local=torch.tensor([0.0, 0.0, 0.35]),
        actual_spray_axis=torch.tensor([1.0, 0.0, 0.0]),
        surface_normal=torch.tensor([1.0, 0.0, 0.0]),
        legal_exit_local=torch.tensor([[0.0, -0.4, 0.35], [0.0, 0.4, 0.35]]),
        previous_action=torch.zeros(6),
        spray_enabled=False,
        consecutive_spray_on_steps=0,
        consecutive_spray_off_steps=3,
        elapsed_steps=10,
        episode_steps=100,
        half_extent_u_m=0.7,
        half_extent_v_m=0.7,
        maximum_allowed_standoff_m=0.70,
        deposition_max_thickness=2.0,
        minimum_thickness=0.8,
        maximum_thickness=1.25,
    )


def _skeleton(*, tcp: torch.Tensor | None = None, collision: bool = False):
    actual = ActualRuntimeState(
        joint_position=torch.zeros(5),
        joint_velocity=torch.zeros(5),
        spray_tcp_position=torch.tensor([0.0, 0.0, 0.0]) if tcp is None else tcp.clone(),
        spray_axis=torch.tensor([1.0, 0.0, 0.0]),
        collision=collision,
    )
    actuator = FakeNormalActuator(actual)
    positions = torch.tensor([
        [0.35, -0.01, -0.01], [0.35, -0.01, 0.01],
        [0.35, 0.01, -0.01], [0.35, 0.01, 0.01],
    ])
    normal = torch.tensor([[1.0, 0.0, 0.0]]).repeat(4, 1)
    context = RegionActionContext(
        joint_lower=-torch.ones(5), joint_upper=torch.ones(5),
        frame_origin=torch.zeros(3), frame_u=torch.tensor([0.0, 1.0, 0.0]),
        frame_v=torch.tensor([0.0, 0.0, 1.0]), frame_normal=torch.tensor([1.0, 0.0, 0.0]),
        standoff_m=0.35,
    )
    env = NoExpertSingleEnvSkeleton(
        actuator=actuator, action_context=context,
        surface_positions=positions, surface_normals=normal,
        valid_mask=torch.ones(4, dtype=torch.bool), target_mask=torch.ones(4, dtype=torch.bool),
        forbidden_mask=torch.zeros(4, dtype=torch.bool), allowed_deposition_mask=torch.ones(4, dtype=torch.bool),
        legal_exit_positions=torch.tensor([[0.0, -0.4, 0.0], [0.0, 0.4, 0.0]]),
        initial_thickness=torch.zeros(4), episode_steps=100,
    )
    return env, actuator


def _reward_state(thickness: torch.Tensor, *, forbidden: torch.Tensor | None = None, exit_distance: float = 1.0) -> RewardState:
    mask = torch.ones_like(thickness, dtype=torch.bool)
    return RewardState(
        thickness=thickness,
        target_mask=mask,
        forbidden_mask=torch.zeros_like(mask) if forbidden is None else forbidden,
        valid_mask=mask,
        allowed_deposition_mask=mask,
        nearest_legal_exit_distance_m=exit_distance,
    )


def _constraints(**changes) -> ConstraintSnapshot:
    values = dict(
        collision=False, joint_limit_violation=False, workspace_violation=False,
        standoff_violation=False, spray_axis_violation=False,
        forbidden_deposition=0.0, invalid_deposition=0.0,
        allowed_mask_outside_deposition=0.0,
    )
    values.update(changes)
    return ConstraintSnapshot(**values)


def test_observation_schema_and_hash_are_deterministic() -> None:
    assert observation_contract_payload() == observation_contract_payload()
    assert OBSERVATION_SCHEMA_HASH == OBSERVATION_SCHEMA_HASH
    assert len(OBSERVATION_SCHEMA_HASH) == 64
    assert OBSERVATION_DIM == 465


def test_observation_order_shape_dtype_and_range() -> None:
    fields, vector = build_no_expert_observation(_observation_state())
    assert tuple(fields) == tuple(field.name for field in OBSERVATION_FIELDS)
    assert vector.shape == (465,)
    assert vector.dtype == torch.float32
    assert torch.isfinite(vector).all()
    for spec in OBSERVATION_FIELDS:
        assert tuple(fields[spec.name].shape) == spec.shape
        assert float(fields[spec.name].min()) >= spec.minimum - 1.0e-6
        assert float(fields[spec.name].max()) <= spec.maximum + 1.0e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_all_observation_fields_follow_state_cuda_device() -> None:
    state = _observation_state()
    cuda_state = replace(state, **{
        field: getattr(state, field).cuda()
        for field in (
            "thickness", "target_mask", "forbidden_mask", "valid_mask", "boundary_distance_m",
            "actual_joint_position", "actual_joint_velocity", "joint_lower", "joint_upper",
            "joint_velocity_limit", "actual_tcp_local", "actual_spray_axis", "surface_normal",
            "legal_exit_local", "previous_action",
        )
    })
    fields, vector = build_no_expert_observation(cuda_state)
    assert vector.device.type == "cuda"
    assert all(value.device.type == "cuda" for value in fields.values())


@pytest.mark.parametrize("token", PROHIBITED_POLICY_TOKENS)
def test_observation_fields_contain_no_prohibited_policy_token(token: str) -> None:
    assert all(token not in field.name for field in OBSERVATION_FIELDS)


def test_identical_state_produces_identical_observation() -> None:
    _, first = build_no_expert_observation(_observation_state())
    _, second = build_no_expert_observation(_observation_state())
    assert torch.equal(first, second)


def test_thickness_change_only_changes_thickness_and_quality_fields() -> None:
    state = _observation_state()
    first_fields, _ = build_no_expert_observation(state)
    changed = replace(state, thickness=torch.full_like(state.thickness, 0.9))
    second_fields, _ = build_no_expert_observation(changed)
    allowed = {"global_thickness", "local_thickness", "coverage_ratio", "underpaint_ratio", "overpaint_ratio"}
    changed_names = {name for name in first_fields if not torch.equal(first_fields[name], second_fields[name])}
    assert changed_names <= allowed
    assert {"global_thickness", "local_thickness", "coverage_ratio", "underpaint_ratio"} <= changed_names


def test_exit_set_change_only_changes_exit_encoding() -> None:
    state = _observation_state()
    first_fields, _ = build_no_expert_observation(state)
    changed = replace(state, legal_exit_local=state.legal_exit_local + torch.tensor([0.0, 0.2, 0.0]))
    second_fields, _ = build_no_expert_observation(changed)
    changed_names = {name for name in first_fields if not torch.equal(first_fields[name], second_fields[name])}
    assert changed_names == {"legal_exit_distance"}


def test_problem_and_action_contract_freeze_no_training_semantics() -> None:
    problem = problem_contract_payload()
    action = action_contract_payload()
    assert problem["schema_version"] == "no_expert_regional_spraying_cmdp_v1"
    assert problem["training"] == {"started": False, "actor_loaded": False, "ppo_used": False, "bc_used": False}
    assert action["shape"] == [6] and action["range"] == [-1.0, 1.0]
    assert NoExpertCMDPConfig().control_mode == "normal_actuator_relative_joint_target"


def test_zero_action_has_no_unexpected_joint_motion() -> None:
    env, actuator = _skeleton()
    result = env.step(torch.zeros(6))
    assert torch.equal(result.actual_state.joint_position, torch.zeros(5))
    assert torch.equal(result.actual_state.joint_velocity, torch.zeros(5))
    assert actuator.step_calls == 1


def test_spray_off_deposition_is_strictly_zero() -> None:
    env, _ = _skeleton()
    result = env.step(torch.zeros(6))
    assert not result.spray_request and not result.spray_enabled and not result.spray_effective
    assert torch.count_nonzero(result.deposition.delta_thickness) == 0


def test_spray_on_without_valid_footprint_is_not_effective() -> None:
    env, _ = _skeleton(tcp=torch.tensor([0.0, 1.0, 0.0]))
    action = torch.zeros(6); action[5] = 1.0
    result = env.step(action)
    assert result.spray_request and result.spray_enabled
    assert not result.spray_effective
    assert torch.count_nonzero(result.deposition.delta_thickness) == 0


def test_spray_on_valid_actual_tcp_increases_thickness() -> None:
    env, _ = _skeleton()
    action = torch.zeros(6); action[5] = 1.0
    result = env.step(action)
    assert result.spray_effective
    assert float(result.deposition.delta_thickness.sum()) > 0.0


def test_deposition_uses_actual_tcp_not_joint_command() -> None:
    env, _ = _skeleton(tcp=torch.tensor([0.0, 1.0, 0.0]))
    action = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    result = env.step(action)
    assert not torch.equal(result.joint_target, torch.zeros(5))
    assert not result.spray_effective
    assert torch.count_nonzero(result.deposition.delta_thickness) == 0


def test_one_control_step_has_one_deposition_update() -> None:
    env, _ = _skeleton()
    first = env.step(torch.zeros(6))
    second = env.step(torch.zeros(6))
    assert first.deposition_update_count == second.deposition_update_count == 1
    assert env.deposition_update_count == 2


def test_underpaint_reduction_has_positive_quality_progress() -> None:
    current = _reward_state(torch.zeros(4))
    next_state = _reward_state(torch.full((4,), 0.9))
    reward = compute_reward_components(
        current, next_state, torch.zeros(6), previous_spray_request=False,
        spray_request=True, target_thickness=1.0, h_min=0.8, h_max=1.25,
    )
    assert reward.quality_progress > 0.0
    assert reward.underpaint_reduction > 0.0


def test_overpaint_increase_component_is_negative() -> None:
    current = _reward_state(torch.ones(4))
    next_state = _reward_state(torch.full((4,), 1.5))
    reward = compute_reward_components(
        current, next_state, torch.zeros(6), previous_spray_request=True,
        spray_request=True, target_thickness=1.0, h_min=0.8, h_max=1.25,
    )
    assert reward.quality_progress < 0.0
    assert reward.overpaint_increase < 0.0


def test_forbidden_deposition_is_independently_recorded() -> None:
    forbidden = torch.tensor([True, False, False, False])
    current = _reward_state(torch.zeros(4), forbidden=forbidden)
    next_state = _reward_state(torch.tensor([0.2, 0.0, 0.0, 0.0]), forbidden=forbidden)
    reward = compute_reward_components(
        current, next_state, torch.zeros(6), previous_spray_request=False,
        spray_request=False, target_thickness=1.0, h_min=0.8, h_max=1.25,
    )
    assert reward.forbidden_deposition == pytest.approx(-0.2)


def test_reward_components_are_individually_auditable() -> None:
    assert set(REWARD_COMPONENT_DEFINITIONS) == {
        "quality_progress", "coverage_progress", "underpaint_reduction", "overpaint_increase",
        "forbidden_deposition", "invalid_deposition", "motion_cost", "spray_switch_cost",
        "exit_progress", "terminal_success", "terminal_failure",
    }
    assert reward_contract_payload()["weights_frozen"] is False


def test_collision_is_safety_failure_not_success_or_timeout() -> None:
    result = evaluate_termination(
        constraints=_constraints(collision=True), thickness=torch.ones(4),
        target_mask=torch.ones(4, dtype=torch.bool), actual_tcp_position=torch.zeros(3),
        legal_exit_positions=torch.zeros((2, 3)), spray_enabled=False,
        elapsed_steps=100, episode_steps=100, h_min=0.8, h_max=1.25,
    )
    assert result.category == "safety_failure" and not result.success


@pytest.mark.parametrize("field", ["standoff_violation", "spray_axis_violation"])
def test_process_constraint_violation_is_safety_failure(field: str) -> None:
    result = evaluate_termination(
        constraints=_constraints(**{field: True}), thickness=torch.ones(4),
        target_mask=torch.ones(4, dtype=torch.bool), actual_tcp_position=torch.zeros(3),
        legal_exit_positions=torch.zeros((2, 3)), spray_enabled=False,
        elapsed_steps=1, episode_steps=100, h_min=0.8, h_max=1.25,
    )
    assert result.category == "safety_failure" and not result.success


def test_timeout_and_success_are_not_confused() -> None:
    result = evaluate_termination(
        constraints=_constraints(), thickness=torch.zeros(4),
        target_mask=torch.ones(4, dtype=torch.bool), actual_tcp_position=torch.ones(3),
        legal_exit_positions=torch.zeros((2, 3)), spray_enabled=False,
        elapsed_steps=100, episode_steps=100, h_min=0.8, h_max=1.25,
    )
    assert result.category == "timeout" and not result.success


def test_success_uses_quality_and_legal_exit_only() -> None:
    result = evaluate_termination(
        constraints=_constraints(), thickness=torch.ones(4),
        target_mask=torch.ones(4, dtype=torch.bool), actual_tcp_position=torch.zeros(3),
        legal_exit_positions=torch.zeros((2, 3)), spray_enabled=False,
        elapsed_steps=17, episode_steps=100, h_min=0.8, h_max=1.25,
    )
    assert result.category == "success" and result.success


def test_constraint_and_termination_contracts_are_explicit() -> None:
    assert set(constraint_contract_payload()["constraints"]) == {
        "collision", "joint_limits", "workspace", "standoff", "spray_axis_angle",
        "forbidden_deposition", "invalid_deposition", "allowed_mask_outside_deposition",
    }
    assert set(termination_contract_payload()["categories"]) == {"success", "safety_failure", "timeout"}


def test_static_and_runtime_dependency_audit_passes() -> None:
    root = Path(__file__).resolve().parents[1]
    runtime = {**observation_dependency_registry(), **reward_dependency_registry()}
    audit = audit_no_expert_policy_boundary(root, runtime_access_log=runtime)
    assert audit["status"] == "PASS"
    assert all(audit["checks"].values())
    assert not audit["token_hits"] and not audit["import_hits"]


def test_m6_baseline_restrictions_and_physical_pending_remain_frozen() -> None:
    from planning.full_region_replay_archive import FULL_REGION_CANDIDATE_KIND

    assert FULL_REGION_CANDIDATE_KIND == "rule_based_full_region_baseline"
    assert TCP_FRAME_PHYSICAL_CONFIRMATION is False


def test_m70_smoke_restores_process_streams_before_closing_tees() -> None:
    source = (Path(__file__).resolve().parents[1] / "scripts" / "run_m70_contract_smoke.py").read_text(encoding="utf-8")
    restore = "sys.stdout = stdout_tee.primary; sys.stderr = stderr_tee.primary"
    close = "stdout_tee.close(); stderr_tee.close()"
    assert source.index(restore) < source.index(close)
