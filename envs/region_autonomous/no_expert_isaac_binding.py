"""Single-environment Isaac binding for the frozen M7.0 no-expert CMDP."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from envs.gantry_kinematics import JOINT_LIMITS, JOINT_NAMES
from envs.isaaclab3_compat import torch_snapshot, torch_view
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from envs.tool_frames import (
    SPRAY_AXIS_TCP,
    TCP_FRAME_CONTRACT_HASH,
    TCP_FRAME_PHYSICAL_CONFIRMATION,
    TCP_FRAME_SCHEMA_VERSION,
    link5_spray_tcp_pose_torch,
    quat_rotate_wxyz_torch,
)
from planning.archive_schema import file_hash
from planning.deposition_contract import (
    CANONICAL_DEPOSITION_MODEL_CONFIG,
    DEPOSITION_MODEL_CONTRACT_HASH,
    DEPOSITION_MODEL_SCHEMA_VERSION,
)
from planning.no_expert_observation_contract import (
    OBSERVATION_DIM,
    OBSERVATION_SCHEMA_HASH,
    NoExpertObservationState,
    build_no_expert_observation,
)
from planning.no_expert_region_mdp import (
    PROBLEM_SCHEMA_HASH,
    PROBLEM_SCHEMA_VERSION,
    ConstraintSnapshot,
    NoExpertCMDPConfig,
    TerminationResult,
    evaluate_termination,
)
from planning.no_expert_reward_model import (
    REWARD_SCHEMA_HASH,
    RewardComponents,
    RewardEvents,
    RewardState,
    compute_reward_components,
)


BINDING_SCHEMA_VERSION = "no_expert_regional_spraying_isaac_env_v1"
STEP_ORDER = (
    "validate_and_clip_action",
    "convert_to_normal_actuator_target_and_spray_request",
    "apply_normal_actuator_target",
    "simulate_control_decimation_physics_steps",
    "read_actual_joint_and_link5_state",
    "compute_canonical_actual_tcp_and_axis",
    "derive_spray_request_enabled_effective",
    "one_canonical_deposition_update",
    "build_next_state_and_thickness",
    "compute_raw_reward_components",
    "evaluate_constraints_and_termination",
    "build_465_dimensional_next_observation",
    "update_action_duration_and_episode_clock",
)


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")


def _sha256(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


@dataclass(frozen=True)
class IsaacBindingConfig:
    robot_usd_path: str
    robot_usd_hash: str
    robot_prim_path: str
    region_archive_hash: str
    part_id: str = "plane_fixture_001"
    region_id: str = "region_m6_reachable_001"
    seed: int = 20260727
    device: str = "cuda:0"
    physics_dt_s: float = 0.01
    control_decimation: int = 2
    control_dt_s: float = 0.02
    link5_body_index: int = 5

    def __post_init__(self) -> None:
        if self.device != "cuda:0":
            raise ValueError("M7.1 requires cuda:0")
        if not math.isclose(
            self.physics_dt_s * self.control_decimation,
            self.control_dt_s,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ValueError("M7.1 physics/control timing mismatch")


def binding_contract_payload(config: IsaacBindingConfig) -> dict[str, object]:
    return {
        "schema_version": BINDING_SCHEMA_VERSION,
        "m70_contracts": {
            "problem_schema_version": PROBLEM_SCHEMA_VERSION,
            "problem_hash": PROBLEM_SCHEMA_HASH,
            "observation_hash": OBSERVATION_SCHEMA_HASH,
            "reward_hash": REWARD_SCHEMA_HASH,
            "tcp_frame_schema_version": TCP_FRAME_SCHEMA_VERSION,
            "tcp_frame_contract_hash": TCP_FRAME_CONTRACT_HASH,
            "deposition_model_schema_version": DEPOSITION_MODEL_SCHEMA_VERSION,
            "deposition_model_contract_hash": DEPOSITION_MODEL_CONTRACT_HASH,
        },
        "environment": {
            "type": "ManagerBasedRLEnv",
            "num_envs": 1,
            "headless": True,
            "seed": config.seed,
            "device": config.device,
            "physics_dt_s": config.physics_dt_s,
            "control_decimation": config.control_decimation,
            "control_dt_s": config.control_dt_s,
        },
        "robot": {
            "usd_path": str(Path(config.robot_usd_path).resolve()),
            "usd_sha256": config.robot_usd_hash,
            "prim_path": config.robot_prim_path,
            "joint_order": list(JOINT_NAMES),
            "joint_sign_contract": {
                "move1": -1.0,
                "move2": 1.0,
                "move3": -1.0,
                "rotate1": 1.0,
                "rotate2": 1.0,
            },
            "runtime_joint_limits": [list(JOINT_LIMITS[name]) for name in JOINT_NAMES],
            "link5_body_index": config.link5_body_index,
        },
        "actuator": {
            "mode": "normal_implicit_absolute_joint_position_target",
            "relative_reference": "current_actual_joint_position",
            "joint_delta_scale": 0.025,
            "effort_limit_sim": 400.0,
            "velocity_limit_sim": 2.0,
            "stiffness": 100000.0,
            "damping": 1000.0,
            "drive_type": "implicit_position",
        },
        "region": {
            "part_id": config.part_id,
            "region_id": config.region_id,
            "region_archive_hash": config.region_archive_hash,
            "geometry_reused": True,
            "source": "RegionTaskLoader",
        },
        "step_order": list(STEP_ORDER),
        "deposition_updates_per_control_step": 1,
        "reward_mode": "diagnostic_components_only",
        "reward_weights_frozen": False,
        "training_allowed": False,
        "physical_confirmation_pending": not TCP_FRAME_PHYSICAL_CONFIRMATION,
    }


def binding_contract_hash(config: IsaacBindingConfig) -> str:
    return _sha256(binding_contract_payload(config))


def make_binding_config(
    task: RectangularRegionTaskSpec,
    robot_usd_path: str | Path,
    *,
    seed: int = 20260727,
    device: str = "cuda:0",
) -> IsaacBindingConfig:
    path = Path(robot_usd_path).resolve()
    return IsaacBindingConfig(
        robot_usd_path=str(path),
        robot_usd_hash=file_hash(path),
        robot_prim_path="{ENV_REGEX_NS}/Robot",
        region_archive_hash=task.region_archive_hash,
        part_id=task.part_id,
        region_id=task.region_id,
        seed=seed,
        device=device,
    )


def reject_training_until_reward_weights_are_frozen() -> None:
    raise RuntimeError(
        "M7.1 is diagnostic_components_only; reward weights are not frozen and training is disabled"
    )


@dataclass(frozen=True)
class BindingStepResult:
    observation: torch.Tensor
    fields: dict[str, torch.Tensor]
    bounded_action: torch.Tensor
    joint_target: torch.Tensor
    actual_joint_position: torch.Tensor
    actual_joint_velocity: torch.Tensor
    actual_tcp_position: torch.Tensor
    actual_spray_axis: torch.Tensor
    spray_request: bool
    spray_enabled: bool
    spray_effective: bool
    affected_cell_count: int
    reward_components: RewardComponents
    constraints: ConstraintSnapshot
    termination: TerminationResult
    deposition_update_count: int
    thickness_delta: torch.Tensor


class NoExpertIsaacBinding:
    """Bind the frozen CMDP to one already-created ManagerBased Isaac environment."""

    def __init__(self, env: Any, task: RectangularRegionTaskSpec, updater: Any, config: IsaacBindingConfig) -> None:
        self.env = env
        self.task = task
        self.updater = updater
        self.config = config
        env.m71_binding = self
        self.cmdp = NoExpertCMDPConfig(fixed_seed=config.seed, simulation_device=config.device)
        self._validate_runtime()
        self.episode_steps = int(round(float(env.cfg.episode_length_s) / float(env.step_dt)))
        self.reset_count = 0
        self.total_deposition_updates = 0
        self.reset_state_only()

    def _validate_runtime(self) -> None:
        env = self.env
        if env.__class__.__mro__[1].__name__ not in {"RegionAutonomousIsaacEnv", "ManagerBasedRLEnv"} and "ManagerBasedRLEnv" not in {item.__name__ for item in env.__class__.__mro__}:
            raise ValueError("M7.1 requires the existing ManagerBasedRLEnv architecture")
        if env.num_envs != 1 or str(env.device) != self.config.device:
            raise ValueError("M7.1 runtime must be one environment on cuda:0")
        if not math.isclose(float(env.physics_dt), self.config.physics_dt_s, abs_tol=1.0e-12):
            raise ValueError("M7.1 physics dt mismatch")
        if int(env.cfg.decimation) != self.config.control_decimation:
            raise ValueError("M7.1 decimation mismatch")
        if not math.isclose(float(env.step_dt), self.config.control_dt_s, abs_tol=1.0e-12):
            raise ValueError("M7.1 control dt mismatch")
        robot = env.scene["robot"]
        if robot.joint_names[:5] != list(JOINT_NAMES):
            raise ValueError("M7.1 joint order mismatch")
        if self.updater.link5_body_index != self.config.link5_body_index or robot.body_names[self.updater.link5_body_index] != "Link_5":
            raise ValueError("M7.1 Link_5 binding mismatch")
        runtime_limits = torch_snapshot(robot.data.joint_pos_limits, name="robot.data.joint_pos_limits")[0, :5]
        expected = torch.tensor([JOINT_LIMITS[name] for name in JOINT_NAMES], device=env.device)
        if not torch.allclose(runtime_limits, expected, rtol=0.0, atol=1.0e-6):
            raise ValueError("M7.1 runtime joint limits disagree with the frozen joint contract")

    def reset_state_only(self) -> None:
        device = self.env.device
        self.elapsed_steps = 0
        self.previous_action = torch.zeros(6, dtype=torch.float32, device=device)
        self.previous_spray_request = False
        self.consecutive_spray_on_steps = 0
        self.consecutive_spray_off_steps = 0
        self.episode_deposition_updates = 0
        self.reward_accumulators = {name: 0.0 for name in RewardComponents.__dataclass_fields__}
        self.termination = TerminationResult(False, "running", "running", False)

    def reset(self) -> BindingStepResult:
        self.env.reset()
        self.env.sim.forward()
        self.env.scene.update(dt=0.0)
        zero = torch.zeros((1, 6), dtype=torch.float32, device=self.env.device)
        self.env.action_manager.process_action(zero)
        self.env.action_manager.apply_action()
        self.reset_state_only()
        self.reset_count += 1
        actual = self._actual_state()
        fields, observation = self._observation(actual)
        empty_reward = RewardComponents(**{name: 0.0 for name in RewardComponents.__dataclass_fields__})
        empty_constraints = ConstraintSnapshot(False, False, False, False, False, 0.0, 0.0, 0.0)
        return BindingStepResult(
            observation=observation.unsqueeze(0), fields=dict(fields), bounded_action=zero[0],
            joint_target=actual[0], actual_joint_position=actual[0], actual_joint_velocity=actual[1],
            actual_tcp_position=actual[2], actual_spray_axis=actual[3], spray_request=False,
            spray_enabled=False, spray_effective=False, affected_cell_count=0,
            reward_components=empty_reward, constraints=empty_constraints, termination=self.termination,
            deposition_update_count=0, thickness_delta=torch.zeros_like(self.env.autonomous_paint_grid[0]),
        )

    def _actual_state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        robot = self.env.scene["robot"]
        joint = torch_snapshot(robot.data.joint_pos, name="robot.data.joint_pos")[0, :5]
        velocity = torch_snapshot(robot.data.joint_vel, name="robot.data.joint_vel")[0, :5]
        link_position = torch_view(robot.data.body_pos_w, name="robot.data.body_pos_w")[:, self.updater.link5_body_index] - self.env.scene.env_origins
        link_quat_xyzw = torch_view(robot.data.body_quat_w, name="robot.data.body_quat_w")[:, self.updater.link5_body_index]
        tcp, quat_wxyz = link5_spray_tcp_pose_torch(link_position, link_quat_xyzw)
        axis = quat_rotate_wxyz_torch(
            quat_wxyz, torch.as_tensor(SPRAY_AXIS_TCP, dtype=torch.float32, device=self.env.device)
        )
        axis = axis / torch.clamp(torch.linalg.vector_norm(axis, dim=1, keepdim=True), min=1.0e-8)
        return joint.detach().clone(), velocity.detach().clone(), tcp[0].detach().clone(), axis[0].detach().clone()

    def _local(self, position: torch.Tensor) -> torch.Tensor:
        origin = torch.tensor(self.task.surface_center, dtype=torch.float32, device=self.env.device)
        u = torch.tensor(self.task.surface_u, dtype=torch.float32, device=self.env.device)
        v = torch.tensor(self.task.surface_v, dtype=torch.float32, device=self.env.device)
        normal = torch.tensor(self.task.surface_normal, dtype=torch.float32, device=self.env.device)
        relative = position - origin
        return torch.stack((relative @ u, relative @ v, -(relative @ normal)))

    def _exit_local(self) -> torch.Tensor:
        return torch.stack([self._local(item) for item in self.task.exit_tcp_positions().to(self.env.device)])

    def _observation(self, actual: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]):
        joint, velocity, tcp, axis = actual
        lower = torch.tensor([JOINT_LIMITS[name][0] for name in JOINT_NAMES], device=self.env.device)
        upper = torch.tensor([JOINT_LIMITS[name][1] for name in JOINT_NAMES], device=self.env.device)
        state = NoExpertObservationState(
            thickness=self.env.autonomous_paint_grid[0],
            target_mask=self.env.autonomous_target_mask,
            forbidden_mask=self.env.autonomous_forbidden_mask,
            valid_mask=self.env.autonomous_valid_mask,
            boundary_distance_m=self.env.autonomous_boundary_distance,
            actual_joint_position=joint,
            actual_joint_velocity=velocity,
            joint_lower=lower,
            joint_upper=upper,
            joint_velocity_limit=torch.full((5,), 2.0, device=self.env.device),
            actual_tcp_local=self._local(tcp),
            actual_spray_axis=axis,
            surface_normal=torch.tensor(self.task.surface_normal, device=self.env.device),
            legal_exit_local=self._exit_local(),
            previous_action=self.previous_action,
            spray_enabled=bool(self.env.spray_enabled[0].item()),
            consecutive_spray_on_steps=self.consecutive_spray_on_steps,
            consecutive_spray_off_steps=self.consecutive_spray_off_steps,
            elapsed_steps=self.elapsed_steps,
            episode_steps=self.episode_steps,
            half_extent_u_m=self.task.half_extent_u,
            half_extent_v_m=self.task.half_extent_v,
            maximum_allowed_standoff_m=CANONICAL_DEPOSITION_MODEL_CONFIG.allowed_standoff_max_m,
            deposition_max_thickness=CANONICAL_DEPOSITION_MODEL_CONFIG.max_accumulated_thickness,
            minimum_thickness=CANONICAL_DEPOSITION_MODEL_CONFIG.h_min,
            maximum_thickness=CANONICAL_DEPOSITION_MODEL_CONFIG.h_max,
        )
        fields, vector = build_no_expert_observation(state)
        if vector.shape != (OBSERVATION_DIM,):
            raise RuntimeError("M7.1 observation shape drift")
        return fields, vector

    def _reward_state(self, thickness: torch.Tensor, tcp: torch.Tensor) -> RewardState:
        exits = self.task.exit_tcp_positions().to(self.env.device)
        distance = float(torch.linalg.vector_norm(exits - tcp, dim=1).min().item())
        return RewardState(
            thickness=thickness,
            target_mask=self.env.autonomous_target_mask,
            forbidden_mask=self.env.autonomous_forbidden_mask,
            valid_mask=self.env.autonomous_valid_mask,
            allowed_deposition_mask=self.env.autonomous_deposition_allowed_mask,
            nearest_legal_exit_distance_m=distance,
        )

    def step(self, action: torch.Tensor) -> BindingStepResult:
        if action.shape != (1, 6) or action.dtype != torch.float32 or not torch.isfinite(action).all():
            raise ValueError("M7.1 action must be finite float32 with shape [1,6]")
        bounded = torch.clamp(action.to(self.env.device), -1.0, 1.0)
        before_actual = self._actual_state()
        before_thickness = self.env.autonomous_paint_grid[0].detach().clone()
        previous_reward_state = self._reward_state(before_thickness, before_actual[2])
        self.env.action_manager.process_action(bounded)
        joint_target = self.env.command_joint_target[0].detach().clone()
        for _ in range(self.config.control_decimation):
            self.env.action_manager.apply_action()
            self.env.scene.write_data_to_sim()
            self.env.sim.step(render=False)
            self.env.scene.update(dt=float(self.env.physics_dt))
        self.updater.update(self.env, dt=self.config.control_dt_s)
        self.total_deposition_updates += 1
        self.episode_deposition_updates += 1
        actual = self._actual_state()
        request = bool(self.env.spray_request[0].item())
        enabled = bool(self.env.spray_enabled[0].item())
        effective = bool(self.env.spray_effective[0].item())
        delta = self.env.autonomous_last_deposit[0].detach().clone()
        local = self._local(actual[2])
        normal = torch.tensor(self.task.surface_normal, device=self.env.device)
        alignment = float(torch.dot(actual[3], normal).item())
        lower = torch.tensor([JOINT_LIMITS[name][0] for name in JOINT_NAMES], device=self.env.device)
        upper = torch.tensor([JOINT_LIMITS[name][1] for name in JOINT_NAMES], device=self.env.device)
        command_valid = bool(self.env.autonomous_action_valid[0].item())
        joint_violation = bool(torch.any(actual[0] < lower).item() or torch.any(actual[0] > upper).item() or not command_valid)
        footprint = CANONICAL_DEPOSITION_MODEL_CONFIG.footprint_radius_max_m
        workspace_valid = bool(abs(float(local[0])) <= self.task.half_extent_u + footprint and abs(float(local[1])) <= self.task.half_extent_v + footprint)
        standoff = float(local[2].item())
        collision = bool(standoff < 0.02)
        constraints = ConstraintSnapshot(
            collision=collision,
            joint_limit_violation=joint_violation,
            workspace_violation=not workspace_valid,
            standoff_violation=not (
                CANONICAL_DEPOSITION_MODEL_CONFIG.allowed_standoff_min_m
                <= standoff
                <= CANONICAL_DEPOSITION_MODEL_CONFIG.allowed_standoff_max_m
            ),
            spray_axis_violation=enabled and alignment < CANONICAL_DEPOSITION_MODEL_CONFIG.alignment_threshold,
            forbidden_deposition=float(delta[self.env.autonomous_forbidden_mask].sum().item()),
            invalid_deposition=float(delta[~self.env.autonomous_valid_mask].sum().item()),
            allowed_mask_outside_deposition=float(delta[~self.env.autonomous_deposition_allowed_mask].sum().item()),
        )
        self.elapsed_steps += 1
        termination = evaluate_termination(
            constraints=constraints,
            thickness=self.env.autonomous_paint_grid[0],
            target_mask=self.env.autonomous_target_mask,
            actual_tcp_position=actual[2],
            legal_exit_positions=self.task.exit_tcp_positions().to(self.env.device),
            spray_enabled=enabled,
            elapsed_steps=self.elapsed_steps,
            episode_steps=self.episode_steps,
            h_min=CANONICAL_DEPOSITION_MODEL_CONFIG.h_min,
            h_max=CANONICAL_DEPOSITION_MODEL_CONFIG.h_max,
        )
        next_reward_state = self._reward_state(self.env.autonomous_paint_grid[0], actual[2])
        rewards = compute_reward_components(
            previous_reward_state,
            next_reward_state,
            bounded[0],
            previous_spray_request=self.previous_spray_request,
            spray_request=request,
            target_thickness=CANONICAL_DEPOSITION_MODEL_CONFIG.target_thickness,
            h_min=CANONICAL_DEPOSITION_MODEL_CONFIG.h_min,
            h_max=CANONICAL_DEPOSITION_MODEL_CONFIG.h_max,
            events=RewardEvents(success=termination.success, safety_failure=constraints.safety_failure),
        )
        for name, value in rewards.as_dict().items():
            self.reward_accumulators[name] += value
        self.previous_action = bounded[0].detach().clone()
        self.previous_spray_request = request
        if enabled:
            self.consecutive_spray_on_steps += 1
            self.consecutive_spray_off_steps = 0
        else:
            self.consecutive_spray_off_steps += 1
            self.consecutive_spray_on_steps = 0
        self.termination = termination
        fields, observation = self._observation(actual)
        return BindingStepResult(
            observation=observation.unsqueeze(0), fields=dict(fields), bounded_action=bounded[0].detach().clone(),
            joint_target=joint_target, actual_joint_position=actual[0], actual_joint_velocity=actual[1],
            actual_tcp_position=actual[2], actual_spray_axis=actual[3], spray_request=request,
            spray_enabled=enabled, spray_effective=effective,
            affected_cell_count=int(self.env.autonomous_affected_cell_count[0].item()),
            reward_components=rewards, constraints=constraints, termination=termination,
            deposition_update_count=1, thickness_delta=delta,
        )


def runtime_source_audit() -> dict[str, object]:
    return {
        "joint_position": "robot.data.joint_pos actual post-physics",
        "joint_velocity": "robot.data.joint_vel actual post-physics",
        "tcp": "robot.data.body_pos_w/body_quat_w Link_5 plus canonical TCP contract",
        "spray_axis": "canonical TCP local +X rotated by actual Link_5 pose",
        "thickness": "canonical Torch kernel current post-update map",
        "local_patch_center": "nearest grid cell to actual TCP RegionTask surface projection",
        "local_patch_interpolation": "nearest_cell_round",
        "local_patch_boundary_padding": "constant_zero",
        "invalid_projection": "clamp_to_nearest_boundary_cell_and_report_workspace_constraint",
        "legal_exit_distance": "two ordered Euclidean distances in RegionTask local u-v-standoff coordinates normalized by region diagonal",
        "previous_action": "immediately preceding bounded action, updated after transition",
        "remaining_time": "post-transition elapsed control-step clock",
        "command_state_used_for_observation": False,
        "legacy_sensor_used_for_spray_tcp": False,
    }
