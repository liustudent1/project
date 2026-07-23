"""Deterministic execution contract for Isaac actuated archive replay.

The contract deliberately contains only inputs which can affect an actuated
replay.  Run identifiers, output directories, timestamps at which an archive
was created, and other provenance-only fields belong in the archive manifest
and are excluded from this hash.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from envs.tool_frames import TCP_FRAME_CONTRACT_HASH, TCP_FRAME_SCHEMA_VERSION
from envs.project_paths import ROBOT_USD_PATH
from planning.actuated_diagnostic import array_sha256
from planning.deposition_contract import (
    DEPOSITION_MODEL_CONTRACT_HASH,
    DEPOSITION_MODEL_SCHEMA_VERSION,
)


EXECUTION_REPLAY_SCHEMA_VERSION = "isaac_actuated_absolute_joint_replay_v1"
EXECUTION_REPLAY_CONTROL_MODE = "absolute_joint_position_target"
EXECUTION_REPLAY_COMMAND_TIMING = "target_before_physics_poststep_state_read"
EXECUTION_REPLAY_DEPOSITION_UPDATES_PER_CONTROL_STEP = 1

EXECUTION_REPLAY_LEGACY_UNSPECIFIED_SCHEMA_VERSION = "execution_replay_legacy_unspecified"
EXECUTION_REPLAY_LEGACY_UNSPECIFIED_CONTRACT_HASH = "execution_replay_legacy_unspecified"

_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")

# These values are the resolved M5.3 configuration, not a second tuning path.
# The M5.4 writer and M5.5 preflight both use the builder below so changes to a
# replay-affecting value necessarily change the same execution contract hash.
M53_ROBOT_PRIM_PATH = "/World/envs/env_0/Robot"
M53_JOINT_ORDER = ("move1", "move2", "move3", "rotate1", "rotate2")
M53_JOINT_SIGN_CONTRACT = (-1.0, -1.0, -1.0, 1.0, 1.0)
M53_DESIGN_JOINT_LOWER = (-0.8, -0.6, -0.8, -3.14, -3.14)
M53_DESIGN_JOINT_UPPER = (4.3, 2.2, 0.0, 3.14, 3.14)
M53_RUNTIME_JOINT_LOWER = (-4.3, -2.2, 0.0, -3.14, -3.14)
M53_RUNTIME_JOINT_UPPER = (0.8, 0.6, 0.75, 3.14, 3.14)
M53_ACTUATOR_CONFIG = {
    "class": "ImplicitActuatorCfg",
    "drive_type": "acceleration",
    "drive_type_source": "USD PhysicsDriveAPI linear/angular",
    "joint_names_expr": ["move.*", "rotate.*"],
    "stiffness": 1.0e5,
    "damping": 1.0e3,
    "effort_limit_sim": 400.0,
    "velocity_limit_sim": 2.0,
}
M53_PHYSX_DETERMINISM_SETTINGS = {
    "backend": "physx",
    "solver_type": "TGS",
    "enable_enhanced_determinism": False,
    "enable_stabilization": False,
    "enable_external_forces_every_iteration": False,
    "enable_ccd": False,
    "bounce_threshold_velocity": 0.5,
    "friction_offset_threshold": 0.04,
    "friction_correlation_distance": 0.025,
    "min_position_iteration_count": 1,
    "max_position_iteration_count": 255,
    "min_velocity_iteration_count": 0,
    "max_velocity_iteration_count": 255,
    "articulation_solver_position_iteration_count": 8,
    "articulation_solver_velocity_iteration_count": 0,
    "replicate_physics": True,
    "use_fabric": True,
}
M53_PHYSICS_DT_S = 0.01
M53_CONTROL_DECIMATION = 2
M53_CONTROL_DT_S = 0.02
M53_SIMULATION_DEVICE = "cuda:0"
M53_LINK5_BODY_INDEX = 5


def _as_float_tuple(values: Sequence[float], *, name: str) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if not result or not all(math.isfinite(value) for value in result):
        raise ValueError(f"{name} must contain finite values")
    return result


def _require_sha256(value: str, *, name: str) -> str:
    normalized = str(value).lower()
    if not _SHA256.fullmatch(normalized):
        raise ValueError(f"{name} must be a SHA-256 hex digest")
    return normalized


def _canonicalize(value: object) -> object:
    """Convert nested contract values into deterministic JSON primitives."""

    if isinstance(value, Mapping):
        return {
            str(key): _canonicalize(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_canonicalize(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("execution replay contract cannot contain NaN or Inf")
        return value
    raise TypeError(f"unsupported execution contract value: {type(value).__name__}")


@dataclass(frozen=True)
class ExecutionReplayContract:
    """All physical/configuration inputs required to reproduce one rollout."""

    robot_usd_canonical_path: str
    robot_usd_sha256: str
    robot_prim_path: str
    joint_order: tuple[str, ...]
    joint_sign_contract: tuple[float, ...]
    design_joint_lower: tuple[float, ...]
    design_joint_upper: tuple[float, ...]
    runtime_joint_lower: tuple[float, ...]
    runtime_joint_upper: tuple[float, ...]
    actuator_config: Mapping[str, object]
    physics_dt_s: float
    control_decimation: int
    control_dt_s: float
    simulation_device: str
    physx_determinism_settings: Mapping[str, object]
    random_seed: int
    link5_body_index: int
    region_archive_hash: str
    reset_joint_position: tuple[float, ...]
    reset_joint_velocity: tuple[float, ...]
    reset_tcp_position_world: tuple[float, ...]
    reset_spray_axis_world: tuple[float, ...]
    plan_combined_hash: str
    absolute_joint_target_hash: str
    timestamps_hash: str
    phase_hash: str
    spray_request_hash: str
    step_dt_hash: str
    schema_version: str = EXECUTION_REPLAY_SCHEMA_VERSION
    control_mode: str = EXECUTION_REPLAY_CONTROL_MODE
    command_timing_semantics: str = EXECUTION_REPLAY_COMMAND_TIMING
    deposition_updates_per_control_step: int = (
        EXECUTION_REPLAY_DEPOSITION_UPDATES_PER_CONTROL_STEP
    )
    tcp_frame_schema_version: str = TCP_FRAME_SCHEMA_VERSION
    tcp_frame_contract_hash: str = TCP_FRAME_CONTRACT_HASH
    deposition_model_schema_version: str = DEPOSITION_MODEL_SCHEMA_VERSION
    deposition_model_contract_hash: str = DEPOSITION_MODEL_CONTRACT_HASH

    def __post_init__(self) -> None:
        if self.schema_version != EXECUTION_REPLAY_SCHEMA_VERSION:
            raise ValueError(f"unsupported execution replay schema: {self.schema_version}")
        if self.control_mode != EXECUTION_REPLAY_CONTROL_MODE:
            raise ValueError(f"unsupported replay control mode: {self.control_mode}")
        if self.command_timing_semantics != EXECUTION_REPLAY_COMMAND_TIMING:
            raise ValueError("unsupported command timing semantics")
        if (
            int(self.deposition_updates_per_control_step)
            != EXECUTION_REPLAY_DEPOSITION_UPDATES_PER_CONTROL_STEP
        ):
            raise ValueError("replay requires exactly one deposition update per control step")
        path = Path(self.robot_usd_canonical_path)
        if not path.is_absolute():
            raise ValueError("robot_usd_canonical_path must be absolute")
        if not self.robot_prim_path:
            raise ValueError("robot_prim_path is required")

        joint_order = tuple(str(value) for value in self.joint_order)
        if not joint_order or len(set(joint_order)) != len(joint_order):
            raise ValueError("joint_order must contain unique joint names")
        object.__setattr__(self, "joint_order", joint_order)
        count = len(joint_order)
        for name in (
            "joint_sign_contract",
            "design_joint_lower",
            "design_joint_upper",
            "runtime_joint_lower",
            "runtime_joint_upper",
            "reset_joint_position",
            "reset_joint_velocity",
        ):
            values = _as_float_tuple(getattr(self, name), name=name)
            if len(values) != count:
                raise ValueError(f"{name} must contain one value per joint")
            object.__setattr__(self, name, values)
        if any(value not in (-1.0, 1.0) for value in self.joint_sign_contract):
            raise ValueError("joint_sign_contract values must be -1 or +1")
        if any(
            lower > upper
            for lower, upper in zip(self.design_joint_lower, self.design_joint_upper)
        ) or any(
            lower > upper
            for lower, upper in zip(self.runtime_joint_lower, self.runtime_joint_upper)
        ):
            raise ValueError("joint lower limits must not exceed upper limits")
        if any(
            value < lower or value > upper
            for value, lower, upper in zip(
                self.reset_joint_position,
                self.runtime_joint_lower,
                self.runtime_joint_upper,
            )
        ):
            raise ValueError("reset joint position is outside runtime limits")

        reset_tcp = _as_float_tuple(
            self.reset_tcp_position_world, name="reset_tcp_position_world"
        )
        reset_axis = _as_float_tuple(
            self.reset_spray_axis_world, name="reset_spray_axis_world"
        )
        if len(reset_tcp) != 3 or len(reset_axis) != 3:
            raise ValueError("reset TCP position and spray axis must have three values")
        axis_norm = math.sqrt(sum(value * value for value in reset_axis))
        if not math.isclose(axis_norm, 1.0, rel_tol=0.0, abs_tol=1.0e-5):
            raise ValueError("reset_spray_axis_world must be normalized")
        object.__setattr__(self, "reset_tcp_position_world", reset_tcp)
        object.__setattr__(self, "reset_spray_axis_world", reset_axis)

        physics_dt = float(self.physics_dt_s)
        control_dt = float(self.control_dt_s)
        decimation = int(self.control_decimation)
        if physics_dt <= 0.0 or control_dt <= 0.0 or decimation <= 0:
            raise ValueError("physics/control timing values must be positive")
        if not math.isclose(
            control_dt,
            physics_dt * decimation,
            rel_tol=0.0,
            abs_tol=1.0e-8,
        ):
            raise ValueError("control_dt_s must equal physics_dt_s * control_decimation")
        if not self.simulation_device:
            raise ValueError("simulation_device is required")
        if int(self.link5_body_index) < 0:
            raise ValueError("link5_body_index must be non-negative")

        object.__setattr__(
            self,
            "robot_usd_sha256",
            _require_sha256(self.robot_usd_sha256, name="robot_usd_sha256"),
        )
        for name in (
            "region_archive_hash",
            "plan_combined_hash",
            "absolute_joint_target_hash",
            "timestamps_hash",
            "phase_hash",
            "spray_request_hash",
            "step_dt_hash",
            "tcp_frame_contract_hash",
            "deposition_model_contract_hash",
        ):
            object.__setattr__(
                self,
                name,
                _require_sha256(getattr(self, name), name=name),
            )
        # Fail early if a caller supplied non-JSON or non-finite nested values.
        _canonicalize(self.actuator_config)
        _canonicalize(self.physx_determinism_settings)

    def canonical_payload(self) -> dict[str, object]:
        return _canonicalize(
            {
                "schema_version": self.schema_version,
                "robot": {
                    "usd_canonical_path": self.robot_usd_canonical_path,
                    "usd_sha256": self.robot_usd_sha256,
                    "prim_path": self.robot_prim_path,
                    "joint_order": self.joint_order,
                    "joint_sign_contract": self.joint_sign_contract,
                    "design_joint_lower": self.design_joint_lower,
                    "design_joint_upper": self.design_joint_upper,
                    "runtime_joint_lower": self.runtime_joint_lower,
                    "runtime_joint_upper": self.runtime_joint_upper,
                },
                "control": {
                    "mode": self.control_mode,
                    "actuator": self.actuator_config,
                    "command_timing_semantics": self.command_timing_semantics,
                },
                "simulation": {
                    "physics_dt_s": self.physics_dt_s,
                    "control_decimation": self.control_decimation,
                    "control_dt_s": self.control_dt_s,
                    "device": self.simulation_device,
                    "physx_determinism_settings": self.physx_determinism_settings,
                    "random_seed": self.random_seed,
                },
                "deposition_updates_per_control_step": (
                    self.deposition_updates_per_control_step
                ),
                "link5_body_index": self.link5_body_index,
                "tcp_frame_schema_version": self.tcp_frame_schema_version,
                "tcp_frame_contract_hash": self.tcp_frame_contract_hash,
                "deposition_model_schema_version": (
                    self.deposition_model_schema_version
                ),
                "deposition_model_contract_hash": (
                    self.deposition_model_contract_hash
                ),
                "region_archive_hash": self.region_archive_hash,
                "reset": {
                    "joint_position": self.reset_joint_position,
                    "joint_velocity": self.reset_joint_velocity,
                    "tcp_position_world": self.reset_tcp_position_world,
                    "spray_axis_world": self.reset_spray_axis_world,
                },
                "plan_hashes": {
                    "combined": self.plan_combined_hash,
                    "absolute_joint_target": self.absolute_joint_target_hash,
                    "timestamps": self.timestamps_hash,
                    "phase": self.phase_hash,
                    "spray_request": self.spray_request_hash,
                    "step_dt": self.step_dt_hash,
                },
            }
        )

    def canonical_json(self) -> str:
        return json.dumps(
            self.canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )

    @property
    def contract_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def archive_metadata(self) -> dict[str, object]:
        return {
            "execution_replay_contract_schema_version": self.schema_version,
            "execution_replay_contract_hash": self.contract_hash,
        }

    @classmethod
    def from_canonical_payload(cls, payload: Mapping[str, object]) -> "ExecutionReplayContract":
        robot = payload["robot"]
        control = payload["control"]
        simulation = payload["simulation"]
        reset = payload["reset"]
        hashes = payload["plan_hashes"]
        if not all(
            isinstance(value, Mapping)
            for value in (robot, control, simulation, reset, hashes)
        ):
            raise ValueError("malformed execution replay contract payload")
        return cls(
            schema_version=str(payload["schema_version"]),
            robot_usd_canonical_path=str(robot["usd_canonical_path"]),
            robot_usd_sha256=str(robot["usd_sha256"]),
            robot_prim_path=str(robot["prim_path"]),
            joint_order=tuple(str(value) for value in robot["joint_order"]),
            joint_sign_contract=tuple(robot["joint_sign_contract"]),
            design_joint_lower=tuple(robot["design_joint_lower"]),
            design_joint_upper=tuple(robot["design_joint_upper"]),
            runtime_joint_lower=tuple(robot["runtime_joint_lower"]),
            runtime_joint_upper=tuple(robot["runtime_joint_upper"]),
            control_mode=str(control["mode"]),
            actuator_config=dict(control["actuator"]),
            command_timing_semantics=str(control["command_timing_semantics"]),
            physics_dt_s=float(simulation["physics_dt_s"]),
            control_decimation=int(simulation["control_decimation"]),
            control_dt_s=float(simulation["control_dt_s"]),
            simulation_device=str(simulation["device"]),
            physx_determinism_settings=dict(
                simulation["physx_determinism_settings"]
            ),
            random_seed=int(simulation["random_seed"]),
            deposition_updates_per_control_step=int(
                payload["deposition_updates_per_control_step"]
            ),
            link5_body_index=int(payload["link5_body_index"]),
            tcp_frame_schema_version=str(payload["tcp_frame_schema_version"]),
            tcp_frame_contract_hash=str(payload["tcp_frame_contract_hash"]),
            deposition_model_schema_version=str(
                payload["deposition_model_schema_version"]
            ),
            deposition_model_contract_hash=str(
                payload["deposition_model_contract_hash"]
            ),
            region_archive_hash=str(payload["region_archive_hash"]),
            reset_joint_position=tuple(reset["joint_position"]),
            reset_joint_velocity=tuple(reset["joint_velocity"]),
            reset_tcp_position_world=tuple(reset["tcp_position_world"]),
            reset_spray_axis_world=tuple(reset["spray_axis_world"]),
            plan_combined_hash=str(hashes["combined"]),
            absolute_joint_target_hash=str(hashes["absolute_joint_target"]),
            timestamps_hash=str(hashes["timestamps"]),
            phase_hash=str(hashes["phase"]),
            spray_request_hash=str(hashes["spray_request"]),
            step_dt_hash=str(hashes["step_dt"]),
        )


def execution_replay_metadata_from_mapping(data: Mapping[str, object]) -> dict[str, str]:
    if "execution_replay_contract_schema_version" not in data:
        return {
            "execution_replay_contract_schema_version": (
                EXECUTION_REPLAY_LEGACY_UNSPECIFIED_SCHEMA_VERSION
            ),
            "execution_replay_contract_hash": (
                EXECUTION_REPLAY_LEGACY_UNSPECIFIED_CONTRACT_HASH
            ),
        }
    return {
        "execution_replay_contract_schema_version": str(
            data["execution_replay_contract_schema_version"]
        ),
        "execution_replay_contract_hash": str(
            data.get(
                "execution_replay_contract_hash",
                EXECUTION_REPLAY_LEGACY_UNSPECIFIED_CONTRACT_HASH,
            )
        ),
    }


def require_matching_execution_replay_contracts(
    expected: ExecutionReplayContract | Mapping[str, object],
    actual: ExecutionReplayContract | Mapping[str, object],
) -> None:
    left = (
        expected.archive_metadata()
        if isinstance(expected, ExecutionReplayContract)
        else execution_replay_metadata_from_mapping(expected)
    )
    right = (
        actual.archive_metadata()
        if isinstance(actual, ExecutionReplayContract)
        else execution_replay_metadata_from_mapping(actual)
    )
    if left != right:
        raise ValueError(
            "execution replay contract mismatch: "
            f"left={left['execution_replay_contract_schema_version']}/"
            f"{left['execution_replay_contract_hash']} right="
            f"{right['execution_replay_contract_schema_version']}/"
            f"{right['execution_replay_contract_hash']}"
        )


def require_execution_physical_replay(
    data: ExecutionReplayContract | Mapping[str, object],
    *,
    expected: ExecutionReplayContract | Mapping[str, object] | None = None,
) -> None:
    metadata = (
        data.archive_metadata()
        if isinstance(data, ExecutionReplayContract)
        else execution_replay_metadata_from_mapping(data)
    )
    if metadata["execution_replay_contract_schema_version"] == (
        EXECUTION_REPLAY_LEGACY_UNSPECIFIED_SCHEMA_VERSION
    ):
        raise ValueError(
            "execution_replay_legacy_unspecified archives cannot enter physical replay"
        )
    if expected is not None:
        require_matching_execution_replay_contracts(expected, data)


def changed_contract(
    contract: ExecutionReplayContract, **changes: object
) -> ExecutionReplayContract:
    """Small test/helper wrapper around :func:`dataclasses.replace`."""

    return replace(contract, **changes)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _m53_plan_hashes(trajectory: Mapping[str, np.ndarray]) -> dict[str, str]:
    required = {
        "absolute_joint_target",
        "timestamps",
        "step_dt",
        "diagnostic_phase",
        "spray_request",
    }
    missing = sorted(required - set(trajectory))
    if missing:
        raise ValueError(f"cannot build execution contract; missing arrays: {missing}")
    hashes = {
        "absolute_joint_targets_sha256": array_sha256(
            np.asarray(trajectory["absolute_joint_target"])
        ),
        "timestamps_sha256": array_sha256(np.asarray(trajectory["timestamps"])),
        "step_dt_sha256": array_sha256(np.asarray(trajectory["step_dt"])),
        "diagnostic_phase_sha256": array_sha256(
            np.asarray(trajectory["diagnostic_phase"])
        ),
        "spray_request_sha256": array_sha256(
            np.asarray(trajectory["spray_request"])
        ),
    }
    combined = hashlib.sha256()
    for name in sorted(hashes):
        combined.update(name.encode("ascii"))
        combined.update(hashes[name].encode("ascii"))
    hashes["combined_plan_arrays_sha256"] = combined.hexdigest()
    return hashes


def build_m53_execution_replay_contract(
    *,
    trajectory: Mapping[str, np.ndarray],
    region_archive_hash: str,
    reset_joint_position: Sequence[float],
    reset_joint_velocity: Sequence[float],
    reset_tcp_position_world: Sequence[float],
    reset_spray_axis_world: Sequence[float],
    random_seed: int,
    simulation_device: str = M53_SIMULATION_DEVICE,
    robot_usd_path: str | Path = ROBOT_USD_PATH,
    actuator_config: Mapping[str, object] = M53_ACTUATOR_CONFIG,
    physx_determinism_settings: Mapping[str, object] = (
        M53_PHYSX_DETERMINISM_SETTINGS
    ),
) -> ExecutionReplayContract:
    """Build the current M5.3/M5.5 contract from one archived command stream.

    Reset values and command arrays are replay inputs and therefore come from
    the archive.  Robot, actuator, timing, joint, and PhysX values come from
    the current migration baseline above.  This split lets M5.5 detect a local
    environment/configuration change without regenerating the original plan.
    """

    usd = Path(robot_usd_path).resolve()
    if not usd.is_file():
        raise FileNotFoundError(f"robot USD not found: {usd}")
    hashes = _m53_plan_hashes(trajectory)
    return ExecutionReplayContract(
        robot_usd_canonical_path=str(usd),
        robot_usd_sha256=_sha256_file(usd),
        robot_prim_path=M53_ROBOT_PRIM_PATH,
        joint_order=M53_JOINT_ORDER,
        joint_sign_contract=M53_JOINT_SIGN_CONTRACT,
        design_joint_lower=M53_DESIGN_JOINT_LOWER,
        design_joint_upper=M53_DESIGN_JOINT_UPPER,
        runtime_joint_lower=M53_RUNTIME_JOINT_LOWER,
        runtime_joint_upper=M53_RUNTIME_JOINT_UPPER,
        actuator_config=dict(actuator_config),
        physics_dt_s=M53_PHYSICS_DT_S,
        control_decimation=M53_CONTROL_DECIMATION,
        control_dt_s=M53_CONTROL_DT_S,
        simulation_device=str(simulation_device),
        physx_determinism_settings=dict(physx_determinism_settings),
        random_seed=int(random_seed),
        link5_body_index=M53_LINK5_BODY_INDEX,
        region_archive_hash=str(region_archive_hash),
        reset_joint_position=tuple(reset_joint_position),
        reset_joint_velocity=tuple(reset_joint_velocity),
        reset_tcp_position_world=tuple(reset_tcp_position_world),
        reset_spray_axis_world=tuple(reset_spray_axis_world),
        plan_combined_hash=hashes["combined_plan_arrays_sha256"],
        absolute_joint_target_hash=hashes["absolute_joint_targets_sha256"],
        timestamps_hash=hashes["timestamps_sha256"],
        phase_hash=hashes["diagnostic_phase_sha256"],
        spray_request_hash=hashes["spray_request_sha256"],
        step_dt_hash=hashes["step_dt_sha256"],
    )
