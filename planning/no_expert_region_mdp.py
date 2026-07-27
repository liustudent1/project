"""M7.0 constrained regional spraying problem and single-environment skeleton."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Protocol

import torch

from envs.region_autonomous.action_adapter import ActionState, JointDeltaAdapter, RegionActionContext
from envs.tool_frames import TCP_FRAME_CONTRACT_HASH, TCP_FRAME_SCHEMA_VERSION
from planning.deposition_contract import (
    CANONICAL_DEPOSITION_MODEL_CONFIG,
    DEPOSITION_MODEL_CONTRACT_HASH,
    DEPOSITION_MODEL_SCHEMA_VERSION,
)
from planning.deposition_kernel import DepositionStepResult, canonical_deposition_step
from planning.no_expert_observation_contract import OBSERVATION_SCHEMA_HASH, OBSERVATION_SCHEMA_VERSION
from planning.no_expert_reward_model import REWARD_SCHEMA_HASH, REWARD_SCHEMA_VERSION


PROBLEM_SCHEMA_VERSION = "no_expert_regional_spraying_cmdp_v1"
ACTION_SCHEMA_VERSION = "normalized_relative_joint_spray_v1"
CONSTRAINT_SCHEMA_VERSION = "regional_spraying_constraints_v1"
TERMINATION_SCHEMA_VERSION = "regional_spraying_termination_v1"


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


@dataclass(frozen=True)
class NoExpertCMDPConfig:
    control_mode: str = "normal_actuator_relative_joint_target"
    action_dimension: int = 6
    joint_delta_scale: float = 0.025
    physics_dt_s: float = 0.01
    control_decimation: int = 2
    control_dt_s: float = 0.02
    num_envs: int = 1
    simulation_device: str = "cuda:0"
    fixed_seed: int = 20260727
    deterministic_reset: bool = True
    deposition_updates_per_control_step: int = 1

    def __post_init__(self) -> None:
        if self.action_dimension != 6 or self.num_envs != 1:
            raise ValueError("M7.0 supports one environment and six actions")
        if self.control_mode != "normal_actuator_relative_joint_target":
            raise ValueError("M7.0 must use the normal actuator")
        if not math.isclose(self.physics_dt_s * self.control_decimation, self.control_dt_s, rel_tol=0.0, abs_tol=1.0e-12):
            raise ValueError("physics/control timing is inconsistent")
        if self.deposition_updates_per_control_step != 1:
            raise ValueError("deposition must update exactly once per control step")


def problem_contract_payload(config: NoExpertCMDPConfig = NoExpertCMDPConfig()) -> dict[str, object]:
    return {
        "schema_version": PROBLEM_SCHEMA_VERSION,
        "problem_type": "constrained_regional_spraying_mdp",
        "state": [
            "actual_robot_state", "current_thickness", "region_geometry",
            "target_forbidden_valid_masks", "entry_exit_conditions",
            "limited_action_history", "remaining_time",
        ],
        "action_schema_version": ACTION_SCHEMA_VERSION,
        "action": {
            "shape": [6], "dtype": "float32", "range": [-1.0, 1.0],
            "channels": ["relative_joint_0", "relative_joint_1", "relative_joint_2", "relative_joint_3", "relative_joint_4", "spray_control"],
            "joint_semantics": "five normalized relative commands applied through the normal actuator",
            "spray_semantics": "positive requests spray; request is distinct from enabled and effective",
        },
        "transition": [
            "normalized_command", "normal_actuator", "actual_robot_state",
            "canonical_actual_tcp_and_axis", "spray_request_to_enabled_state",
            "canonical_deposition_step", "next_thickness",
        ],
        "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
        "observation_schema_hash": OBSERVATION_SCHEMA_HASH,
        "reward_schema_version": REWARD_SCHEMA_VERSION,
        "reward_schema_hash": REWARD_SCHEMA_HASH,
        "constraint_schema_version": CONSTRAINT_SCHEMA_VERSION,
        "termination_schema_version": TERMINATION_SCHEMA_VERSION,
        "tcp_frame_schema_version": TCP_FRAME_SCHEMA_VERSION,
        "tcp_frame_contract_hash": TCP_FRAME_CONTRACT_HASH,
        "deposition_model_schema_version": DEPOSITION_MODEL_SCHEMA_VERSION,
        "deposition_model_contract_hash": DEPOSITION_MODEL_CONTRACT_HASH,
        "runtime": asdict(config),
        "training": {"started": False, "actor_loaded": False, "ppo_used": False, "bc_used": False},
    }


PROBLEM_SCHEMA_HASH = hashlib.sha256(_canonical_bytes(problem_contract_payload())).hexdigest()


def action_contract_payload(config: NoExpertCMDPConfig = NoExpertCMDPConfig()) -> dict[str, object]:
    return {
        "schema_version": ACTION_SCHEMA_VERSION,
        "shape": [6],
        "dtype": "float32",
        "range": [-1.0, 1.0],
        "joint_channels": 5,
        "spray_channels": 1,
        "joint_delta_scale": config.joint_delta_scale,
        "actuation": "normal_actuator_absolute_target_after_relative_adapter",
        "spray_request_threshold": 0.0,
    }


def constraint_contract_payload() -> dict[str, object]:
    return {
        "schema_version": CONSTRAINT_SCHEMA_VERSION,
        "constraints": {
            "collision": "runtime contact/collision event must be false",
            "joint_limits": "actual and target joints remain inside runtime/design limits",
            "workspace": "actual canonical TCP remains in configured workspace",
            "standoff": "actual standoff remains in deposition contract range",
            "spray_axis_angle": "actual axis/normal angle remains within alignment threshold while enabled",
            "forbidden_deposition": "increment on forbidden cells is zero",
            "invalid_deposition": "increment on invalid cells is zero",
            "allowed_mask_outside_deposition": "increment outside allowed deposition mask is zero",
        },
    }


def termination_contract_payload() -> dict[str, object]:
    return {
        "schema_version": TERMINATION_SCHEMA_VERSION,
        "categories": {
            "success": "quality thresholds met, spray disabled, and actual TCP at a legal exit",
            "safety_failure": "collision, joint-limit, workspace, or prohibited-deposition violation",
            "timeout": "elapsed control steps reach episode limit without success or safety failure",
        },
        "precedence": ["safety_failure", "success", "timeout", "running"],
        "uses_episode_clock_only": True,
    }


@dataclass(frozen=True)
class ActualRuntimeState:
    joint_position: torch.Tensor
    joint_velocity: torch.Tensor
    spray_tcp_position: torch.Tensor
    spray_axis: torch.Tensor
    collision: bool = False
    workspace_valid: bool = True


class NormalActuatorInterface(Protocol):
    def write_joint_position_target(self, target: torch.Tensor) -> None: ...
    def step_physics(self, substeps: int) -> None: ...
    def read_actual_runtime_state(self) -> ActualRuntimeState: ...


@dataclass(frozen=True)
class ConstraintSnapshot:
    collision: bool
    joint_limit_violation: bool
    workspace_violation: bool
    standoff_violation: bool
    spray_axis_violation: bool
    forbidden_deposition: float
    invalid_deposition: float
    allowed_mask_outside_deposition: float

    @property
    def safety_failure(self) -> bool:
        return bool(
            self.collision or self.joint_limit_violation or self.workspace_violation
            or self.standoff_violation or self.spray_axis_violation
            or self.forbidden_deposition > 0.0 or self.invalid_deposition > 0.0
            or self.allowed_mask_outside_deposition > 0.0
        )


@dataclass(frozen=True)
class TerminationResult:
    done: bool
    category: str
    reason: str
    success: bool


@dataclass(frozen=True)
class NoExpertStepResult:
    actual_state: ActualRuntimeState
    joint_target: torch.Tensor
    spray_request: bool
    spray_enabled: bool
    spray_effective: bool
    deposition: DepositionStepResult
    constraints: ConstraintSnapshot
    termination: TerminationResult
    deposition_update_count: int


def evaluate_termination(
    *,
    constraints: ConstraintSnapshot,
    thickness: torch.Tensor,
    target_mask: torch.Tensor,
    actual_tcp_position: torch.Tensor,
    legal_exit_positions: torch.Tensor,
    spray_enabled: bool,
    elapsed_steps: int,
    episode_steps: int,
    h_min: float,
    h_max: float,
    coverage_threshold: float = 0.95,
    underpaint_limit: float = 0.05,
    overpaint_limit: float = 0.05,
    exit_tolerance_m: float = 0.04,
) -> TerminationResult:
    if constraints.safety_failure:
        reasons = [name for name, value in asdict(constraints).items() if (isinstance(value, bool) and value) or (isinstance(value, float) and value > 0.0)]
        return TerminationResult(True, "safety_failure", "+".join(reasons), False)
    target = target_mask.to(torch.bool)
    count = max(int(target.sum().item()), 1)
    coverage = float(((thickness >= h_min) & target).sum().item()) / count
    underpaint = float(((thickness < h_min) & target).sum().item()) / count
    overpaint = float(((thickness > h_max) & target).sum().item()) / count
    at_exit = bool(torch.any(torch.linalg.vector_norm(legal_exit_positions - actual_tcp_position, dim=1) <= exit_tolerance_m).item())
    if coverage >= coverage_threshold and underpaint <= underpaint_limit and overpaint <= overpaint_limit and not spray_enabled and at_exit:
        return TerminationResult(True, "success", "quality_and_legal_exit", True)
    if elapsed_steps >= episode_steps:
        return TerminationResult(True, "timeout", "episode_clock", False)
    return TerminationResult(False, "running", "running", False)


class NoExpertSingleEnvSkeleton:
    """One-environment causal adapter; Isaac binding is intentionally deferred to M7.1."""

    def __init__(
        self,
        *,
        actuator: NormalActuatorInterface,
        action_context: RegionActionContext,
        surface_positions: torch.Tensor,
        surface_normals: torch.Tensor,
        valid_mask: torch.Tensor,
        target_mask: torch.Tensor,
        forbidden_mask: torch.Tensor,
        allowed_deposition_mask: torch.Tensor,
        legal_exit_positions: torch.Tensor,
        initial_thickness: torch.Tensor,
        episode_steps: int,
        config: NoExpertCMDPConfig = NoExpertCMDPConfig(),
    ) -> None:
        self.actuator = actuator
        self.context = action_context
        self.surface_positions = surface_positions.to(torch.float32)
        self.surface_normals = surface_normals.to(torch.float32)
        self.valid_mask = valid_mask.to(torch.bool)
        self.target_mask = target_mask.to(torch.bool)
        self.forbidden_mask = forbidden_mask.to(torch.bool)
        self.allowed_deposition_mask = allowed_deposition_mask.to(torch.bool)
        self.legal_exit_positions = legal_exit_positions.to(torch.float32)
        self.initial_thickness = initial_thickness.to(torch.float32).reshape(1, -1).clone()
        self.episode_steps = int(episode_steps)
        self.config = config
        self.adapter = JointDeltaAdapter(config.joint_delta_scale)
        self.reset()

    def reset(self, thickness: torch.Tensor | None = None) -> ActualRuntimeState:
        self.thickness = self.initial_thickness.clone() if thickness is None else thickness.to(torch.float32).reshape(1, -1).clone()
        self.elapsed_steps = 0
        self.previous_action = torch.zeros(6, dtype=torch.float32, device=self.thickness.device)
        self.previous_spray_request = False
        self.deposition_update_count = 0
        return self.actuator.read_actual_runtime_state()

    def step(
        self,
        action: torch.Tensor,
        *,
        gun_available: bool = True,
        global_safety_interlock: bool = False,
    ) -> NoExpertStepResult:
        bounded = torch.clamp(action.to(torch.float32).reshape(6), -1.0, 1.0)
        before_actual = self.actuator.read_actual_runtime_state()
        command = self.adapter.adapt(
            bounded,
            ActionState(before_actual.joint_position, before_actual.spray_tcp_position, self.previous_spray_request),
            self.context,
        )
        self.actuator.write_joint_position_target(command.joint_target)
        self.actuator.step_physics(self.config.control_decimation)
        actual = self.actuator.read_actual_runtime_state()
        request = bool(command.spray_command.item() > 0.0)
        enabled = bool(request and gun_available and not global_safety_interlock)
        deposition = canonical_deposition_step(
            surface_positions=self.surface_positions,
            surface_normals=self.surface_normals,
            valid_cell_mask=self.allowed_deposition_mask,
            tcp_position=actual.spray_tcp_position.reshape(1, 3),
            spray_axis=actual.spray_axis.reshape(1, 3),
            spray_enabled=torch.tensor([enabled], dtype=torch.bool, device=self.thickness.device),
            dt=self.config.control_dt_s,
            current_thickness=self.thickness,
            config=CANONICAL_DEPOSITION_MODEL_CONFIG,
        )
        self.deposition_update_count += 1
        delta = deposition.delta_thickness[0]
        normal = self.surface_normals[0] / torch.clamp(torch.linalg.vector_norm(self.surface_normals[0]), min=1.0e-8)
        standoff = float(torch.dot(self.surface_positions[0] - actual.spray_tcp_position, normal).item())
        axis = actual.spray_axis / torch.clamp(torch.linalg.vector_norm(actual.spray_axis), min=1.0e-8)
        alignment = float(torch.dot(axis, normal).item())
        joint_violation = bool(torch.any(actual.joint_position < self.context.joint_lower).item() or torch.any(actual.joint_position > self.context.joint_upper).item())
        constraints = ConstraintSnapshot(
            collision=actual.collision,
            joint_limit_violation=joint_violation or not command.valid,
            workspace_violation=not actual.workspace_valid,
            standoff_violation=not (CANONICAL_DEPOSITION_MODEL_CONFIG.allowed_standoff_min_m <= standoff <= CANONICAL_DEPOSITION_MODEL_CONFIG.allowed_standoff_max_m),
            spray_axis_violation=enabled and alignment < CANONICAL_DEPOSITION_MODEL_CONFIG.alignment_threshold,
            forbidden_deposition=float(delta[self.forbidden_mask].sum().item()),
            invalid_deposition=float(delta[~self.valid_mask].sum().item()),
            allowed_mask_outside_deposition=float(delta[~self.allowed_deposition_mask].sum().item()),
        )
        self.thickness = deposition.next_thickness
        self.elapsed_steps += 1
        termination = evaluate_termination(
            constraints=constraints,
            thickness=self.thickness[0],
            target_mask=self.target_mask,
            actual_tcp_position=actual.spray_tcp_position,
            legal_exit_positions=self.legal_exit_positions,
            spray_enabled=enabled,
            elapsed_steps=self.elapsed_steps,
            episode_steps=self.episode_steps,
            h_min=CANONICAL_DEPOSITION_MODEL_CONFIG.h_min,
            h_max=CANONICAL_DEPOSITION_MODEL_CONFIG.h_max,
        )
        self.previous_action = bounded.clone()
        self.previous_spray_request = request
        return NoExpertStepResult(
            actual_state=actual,
            joint_target=command.joint_target,
            spray_request=request,
            spray_enabled=enabled,
            spray_effective=bool(deposition.spray_effective[0].item()),
            deposition=deposition,
            constraints=constraints,
            termination=termination,
            deposition_update_count=1,
        )
