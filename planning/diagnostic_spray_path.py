"""Deterministic, archive-driven straight-line spray diagnostic planning.

This module is deliberately independent of a running Isaac application.  It
selects one safe central line from a loaded RegionTask, solves the existing
analytic gantry IK, and emits a diagnostic-only joint sequence.  It is not a
CandidateWriter and its artifacts are ineligible for global planning or replay.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from envs.gantry_kinematics import (
    DEFAULT_KINEMATICS,
    JOINT_NAMES,
    joint_positions_to_spray_tcp_pose,
    quat_rotate_wxyz,
    surface_targets_to_joints,
)
from envs.tool_frames import (
    SPRAY_AXIS_TCP,
    TCP_FRAME_CONTRACT_HASH,
    TCP_FRAME_SCHEMA_VERSION,
)
from planning.deposition_contract import (
    CANONICAL_DEPOSITION_MODEL_CONFIG,
    DEPOSITION_MODEL_CONTRACT_HASH,
    DEPOSITION_MODEL_SCHEMA_VERSION,
    DepositionModelConfig,
)


ARTIFACT_KIND = "diagnostic_straight_line_plan"
DIAGNOSTIC_PHASES = (
    "home_off",
    "entry_off",
    "approach_off",
    "settle_off",
    "spray_line",
    "exit_off",
    "return_home_off",
)


@dataclass(frozen=True)
class DiagnosticJointContract:
    """Runtime/design limits and diagnostic interpolation bounds.

    The runtime limits are the limits read and verified from the migrated USD.
    The design limits use the documented positive-coordinate convention.  The
    actuator exposes a 2.0 units/s simulation velocity limit but no project
    acceleration contract; the explicit diagnostic acceleration bound below is
    therefore recorded as a path-generation constraint, not an actuator change.
    """

    joint_names: tuple[str, ...] = JOINT_NAMES
    runtime_lower: tuple[float, ...] = (-4.3, -2.2, 0.0, -3.14, -3.14)
    runtime_upper: tuple[float, ...] = (0.8, 0.6, 0.75, 3.14, 3.14)
    design_coordinate_sign: tuple[float, ...] = (-1.0, -1.0, -1.0, 1.0, 1.0)
    design_lower: tuple[float, ...] = (-0.8, -0.6, -0.8, -3.14, -3.14)
    design_upper: tuple[float, ...] = (4.3, 2.2, 0.0, 3.14, 3.14)
    max_velocity: tuple[float, ...] = (2.0, 2.0, 2.0, 2.0, 2.0)
    diagnostic_max_acceleration: tuple[float, ...] = (
        20.0,
        20.0,
        20.0,
        20.0,
        20.0,
    )
    minimum_tcp_clearance_m: float = 0.20
    source: str = "m0_usd_runtime_limits_plus_design_record_and_diagnostic_bounds"

    def as_dict(self) -> dict[str, object]:
        return {
            "joint_names": list(self.joint_names),
            "runtime_lower": list(self.runtime_lower),
            "runtime_upper": list(self.runtime_upper),
            "design_coordinate_sign": list(self.design_coordinate_sign),
            "design_lower": list(self.design_lower),
            "design_upper": list(self.design_upper),
            "max_velocity": list(self.max_velocity),
            "diagnostic_max_acceleration": list(
                self.diagnostic_max_acceleration
            ),
            "minimum_tcp_clearance_m": self.minimum_tcp_clearance_m,
            "source": self.source,
        }


DEFAULT_DIAGNOSTIC_JOINT_CONTRACT = DiagnosticJointContract()


@dataclass(frozen=True)
class DiagnosticSprayPath:
    absolute_joint_targets: np.ndarray
    expected_tcp_positions: np.ndarray
    expected_spray_axes: np.ndarray
    surface_reference_points: np.ndarray
    surface_centerline_points: np.ndarray
    centerline_surface_normals: np.ndarray
    selected_global_cell_ids: np.ndarray
    spray_request: np.ndarray
    spray_enabled_expected: np.ndarray
    step_dt: np.ndarray
    timestamps: np.ndarray
    diagnostic_phase: np.ndarray
    selected_entry: str
    selected_exit: str
    expected_standoff: float
    metadata: dict[str, object]

    @property
    def spray_slice(self) -> slice:
        indices = np.flatnonzero(self.diagnostic_phase == "spray_line")
        if not len(indices):
            raise ValueError("diagnostic path has no spray_line phase")
        return slice(int(indices[0]), int(indices[-1]) + 1)


def footprint_radius_at_standard_standoff(
    config: DepositionModelConfig = CANONICAL_DEPOSITION_MODEL_CONFIG,
) -> float:
    raw = config.standard_standoff_m * math.tan(
        math.radians(config.cone_half_angle_deg)
    )
    return float(
        np.clip(
            raw,
            config.footprint_radius_min_m,
            config.footprint_radius_max_m,
        )
    )


def nominal_straight_line_speed(
    config: DepositionModelConfig = CANONICAL_DEPOSITION_MODEL_CONFIG,
) -> float:
    radius = footprint_radius_at_standard_standoff(config)
    return float(
        2.0
        * radius
        * config.deposition_rate_per_second
        / config.target_thickness
    )


def _normalized(vector: np.ndarray, *, name: str) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if not math.isfinite(norm) or norm <= 1.0e-12:
        raise ValueError(f"{name} is not a finite non-zero vector")
    return value / norm


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.pad(np.asarray(mask, dtype=np.int8), (1, 1))
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1) - 1
    return [(int(start), int(stop)) for start, stop in zip(starts, stops)]


def _grid_geometry(task) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grid = task.region.grid
    ids = np.asarray(grid["global_cell_id_grid"], dtype=np.int64)
    table_ids = np.asarray(task.part.surface_cells["global_cell_id"], dtype=np.int64)
    centers = np.asarray(task.part.surface_cells["cell_center"], dtype=np.float64)
    normals = np.asarray(task.part.surface_cells["cell_normal"], dtype=np.float64)
    if ids.shape != tuple(task.grid_shape):
        raise ValueError("region grid shape disagrees with the task manifest")
    lookup = {int(cell_id): index for index, cell_id in enumerate(table_ids)}
    try:
        order = np.asarray([lookup[int(value)] for value in ids.reshape(-1)])
    except KeyError as exc:
        raise ValueError(f"grid references absent global cell id {exc.args[0]}") from exc
    return ids, centers[order].reshape(*ids.shape, 3), normals[order].reshape(*ids.shape, 3)


def _contract_check(task, config: DepositionModelConfig) -> None:
    if task.part_id != "plane_fixture_001" or task.region_id != "region_001":
        raise ValueError("M5.1 requires plane_fixture_001/region_001")
    for label, manifest in (
        ("part", task.part.manifest),
        ("region", task.region.manifest),
    ):
        if manifest.get("tcp_frame_schema_version") != TCP_FRAME_SCHEMA_VERSION:
            raise ValueError(f"{label} TCP frame schema mismatch")
        if manifest.get("tcp_frame_contract_hash") != TCP_FRAME_CONTRACT_HASH:
            raise ValueError(f"{label} TCP frame contract hash mismatch")
        if (
            manifest.get("deposition_model_schema_version")
            != DEPOSITION_MODEL_SCHEMA_VERSION
        ):
            raise ValueError(f"{label} deposition schema mismatch")
        if (
            manifest.get("deposition_model_contract_hash")
            != config.contract_hash
        ):
            raise ValueError(f"{label} deposition contract hash mismatch")


def _select_central_line(
    task,
    config: DepositionModelConfig,
) -> dict[str, object]:
    ids, centers, normals = _grid_geometry(task)
    grid = task.region.grid
    valid = np.asarray(grid["valid_mask"], dtype=bool)
    target = np.asarray(grid["current_target_mask"], dtype=bool)
    forbidden = np.asarray(grid["hard_forbidden_mask"], dtype=bool)
    boundary = np.asarray(grid["boundary_distance_grid"], dtype=np.float64)
    spacing_axis0 = float(np.linalg.norm(np.mean(centers[1:] - centers[:-1], axis=(0, 1))))
    spacing_axis1 = float(np.linalg.norm(np.mean(centers[:, 1:] - centers[:, :-1], axis=(0, 1))))
    if not math.isclose(spacing_axis0, task.grid_spacing_u, abs_tol=1.0e-9):
        raise ValueError("cell centers disagree with grid_spacing_u")
    if not math.isclose(spacing_axis1, task.grid_spacing_v, abs_tol=1.0e-9):
        raise ValueError("cell centers disagree with grid_spacing_v")
    radius = footprint_radius_at_standard_standoff(config)
    half_diagonal = 0.5 * math.hypot(spacing_axis0, spacing_axis1)
    safe_margin = radius + half_diagonal
    safe = valid & target & ~forbidden & (boundary >= safe_margin - 1.0e-12)

    scan_local = np.asarray(task.scan_direction, dtype=np.float64)
    if scan_local.shape != (2,) or np.linalg.norm(scan_local) <= 1.0e-12:
        raise ValueError("scan direction must be a non-zero local u/v vector")
    scan_axis = 0 if abs(scan_local[0]) >= abs(scan_local[1]) else 1
    scan_sign = 1 if scan_local[scan_axis] >= 0.0 else -1
    cross_axis = 1 - scan_axis
    origin = np.asarray(task.surface_center, dtype=np.float64)
    cross_vector = _normalized(
        np.asarray(task.surface_v if cross_axis == 1 else task.surface_u),
        name="cross grid direction",
    )
    candidates: list[tuple[tuple[float, float, int, int], int, int, int]] = []
    cross_count = safe.shape[cross_axis]
    for cross_index in range(cross_count):
        line_mask = safe[:, cross_index] if scan_axis == 0 else safe[cross_index, :]
        for start, stop in _runs(line_mask):
            count = stop - start + 1
            if count < 2:
                continue
            if scan_axis == 0:
                midpoint = np.mean(centers[start : stop + 1, cross_index], axis=0)
                spacing = spacing_axis0
            else:
                midpoint = np.mean(centers[cross_index, start : stop + 1], axis=0)
                spacing = spacing_axis1
            cross_distance = abs(float(np.dot(midpoint - origin, cross_vector)))
            # Longest physical segment, then closest to center, then stable index.
            key = (-(count - 1) * spacing, cross_distance, cross_index, start)
            candidates.append((key, cross_index, start, stop))
    if not candidates:
        raise ValueError(
            "no continuous central segment survives footprint plus half-cell margin"
        )
    _, cross_index, start, stop = min(candidates, key=lambda item: item[0])
    along_indices = np.arange(start, stop + 1, dtype=np.int64)
    if scan_sign < 0:
        along_indices = along_indices[::-1]
    if scan_axis == 0:
        line_centers = centers[along_indices, cross_index]
        line_normals = normals[along_indices, cross_index]
        line_ids = ids[along_indices, cross_index]
    else:
        line_centers = centers[cross_index, along_indices]
        line_normals = normals[cross_index, along_indices]
        line_ids = ids[cross_index, along_indices]
    line_direction = _normalized(line_centers[-1] - line_centers[0], name="scan line")
    mean_normal = _normalized(np.mean(line_normals, axis=0), name="surface normal")
    normal_dots = line_normals @ mean_normal
    if float(np.min(normal_dots)) < math.cos(math.radians(0.1)):
        raise ValueError("selected line normals are not planar within 0.1 degree")
    return {
        "ids": line_ids.astype(np.int64),
        "centers": line_centers,
        "normals": line_normals,
        "mean_normal": mean_normal,
        "direction": line_direction,
        "safe_mask": safe,
        "scan_axis": scan_axis,
        "cross_axis": cross_axis,
        "cross_index": cross_index,
        "start_index": start,
        "stop_index": stop,
        "scan_sign": scan_sign,
        "spacing_axis0": spacing_axis0,
        "spacing_axis1": spacing_axis1,
        "radius": radius,
        "half_diagonal": half_diagonal,
        "safe_margin": safe_margin,
    }


def _minimum_jerk_transition(
    start: np.ndarray,
    stop: np.ndarray,
    *,
    dt: float,
    max_velocity: np.ndarray,
    max_acceleration: np.ndarray,
) -> np.ndarray:
    delta = np.asarray(stop, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    velocity_time = np.max(1.875 * np.abs(delta) / max_velocity)
    acceleration_time = np.max(
        np.sqrt(5.78 * np.abs(delta) / max_acceleration)
    )
    count = max(2, int(math.ceil(max(velocity_time, acceleration_time) / dt)))
    tau = np.arange(1, count + 1, dtype=np.float64) / count
    blend = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
    return start + blend[:, None] * delta


def _check_joint_contract(
    joints: np.ndarray,
    *,
    dt: float,
    contract: DiagnosticJointContract,
    task,
) -> dict[str, object]:
    if not np.isfinite(joints).all():
        raise ValueError("joint trajectory contains NaN/Inf")
    lower = np.asarray(contract.runtime_lower)
    upper = np.asarray(contract.runtime_upper)
    if np.any(joints < lower - 1.0e-7) or np.any(joints > upper + 1.0e-7):
        first = np.argwhere((joints < lower) | (joints > upper))[0]
        raise ValueError(f"runtime joint limit failure at step/joint {first.tolist()}")
    signs = np.asarray(contract.design_coordinate_sign)
    design = joints * signs
    design_lower = np.asarray(contract.design_lower)
    design_upper = np.asarray(contract.design_upper)
    if np.any(design < design_lower - 1.0e-7) or np.any(
        design > design_upper + 1.0e-7
    ):
        first = np.argwhere((design < design_lower) | (design > design_upper))[0]
        raise ValueError(f"design joint limit failure at step/joint {first.tolist()}")
    velocity = np.diff(joints, axis=0) / dt
    acceleration = np.diff(velocity, axis=0) / dt
    max_velocity = np.max(np.abs(velocity), axis=0)
    max_acceleration = np.max(np.abs(acceleration), axis=0)
    if np.any(max_velocity > np.asarray(contract.max_velocity) + 1.0e-5):
        raise ValueError(f"joint velocity bound failed: {max_velocity.tolist()}")
    if np.any(
        max_acceleration
        > np.asarray(contract.diagnostic_max_acceleration) + 1.0e-3
    ):
        raise ValueError(
            f"diagnostic joint acceleration bound failed: {max_acceleration.tolist()}"
        )
    tensor = torch.as_tensor(joints, dtype=torch.float32)
    tcp, _ = joint_positions_to_spray_tcp_pose(tensor)
    center = torch.tensor(task.surface_center, dtype=torch.float32)
    normal = torch.tensor(task.surface_normal, dtype=torch.float32)
    clearance = (center - tcp) @ normal
    if float(torch.min(clearance).item()) <= contract.minimum_tcp_clearance_m:
        raise ValueError("joint interpolation violates the TCP clearance heuristic")
    return {
        "joint_min": np.min(joints, axis=0).tolist(),
        "joint_max": np.max(joints, axis=0).tolist(),
        "velocity_abs_max": max_velocity.tolist(),
        "acceleration_abs_max": max_acceleration.tolist(),
        "minimum_tcp_clearance_m": float(torch.min(clearance).item()),
    }


def build_diagnostic_spray_path(
    task,
    *,
    control_dt: float = 0.02,
    deposition_config: DepositionModelConfig = CANONICAL_DEPOSITION_MODEL_CONFIG,
    joint_contract: DiagnosticJointContract = DEFAULT_DIAGNOSTIC_JOINT_CONTRACT,
    settle_steps: int = 5,
    home_hold_steps: int = 3,
) -> DiagnosticSprayPath:
    """Build one deterministic, diagnostic-only central spray line."""

    _contract_check(task, deposition_config)
    dt = float(np.float32(control_dt))
    if dt <= 0.0 or settle_steps < 2 or home_hold_steps < 1:
        raise ValueError("control dt and hold counts must be positive")
    line = _select_central_line(task, deposition_config)
    nominal_speed = nominal_straight_line_speed(deposition_config)
    sample_spacing = nominal_speed * dt
    smaller_grid_spacing = min(line["spacing_axis0"], line["spacing_axis1"])
    if sample_spacing > 0.5 * smaller_grid_spacing + 1.0e-12:
        raise ValueError("nominal spray sampling exceeds half the smaller grid spacing")
    safe_centers = np.asarray(line["centers"])
    available_length = float(np.linalg.norm(safe_centers[-1] - safe_centers[0]))
    interval_count = int(math.floor(available_length / sample_spacing + 1.0e-12))
    if interval_count < 2:
        raise ValueError("safe central segment is too short for the nominal sampling")
    used_length = interval_count * sample_spacing
    inward = 0.5 * (available_length - used_length)
    distances = inward + np.arange(interval_count + 1, dtype=np.float64) * sample_spacing
    surface_points = safe_centers[0] + distances[:, None] * np.asarray(line["direction"])
    normals = np.broadcast_to(
        np.asarray(line["mean_normal"]), surface_points.shape
    ).copy()
    tcp_points = surface_points - deposition_config.standard_standoff_m * normals
    expected_axes = normals.copy()

    target = torch.as_tensor(surface_points, dtype=torch.float32)
    target_normal = torch.as_tensor(normals, dtype=torch.float32)
    preferred_tool_y = torch.as_tensor(
        np.broadcast_to(np.asarray(line["direction"]), normals.shape).copy(),
        dtype=torch.float32,
    )
    spray_joints_t = surface_targets_to_joints(
        target,
        target_normal,
        standoff=deposition_config.standard_standoff_m,
        positions_are="surface",
        kin=DEFAULT_KINEMATICS,
        preferred_tool_y=preferred_tool_y,
    )
    spray_joints = spray_joints_t.detach().cpu().numpy().astype(np.float64)
    spray_joints[:, 3] = np.unwrap(spray_joints[:, 3])
    spray_joints[:, 4] = np.unwrap(spray_joints[:, 4])
    fk_tcp_t, fk_quat_t = joint_positions_to_spray_tcp_pose(
        torch.as_tensor(spray_joints, dtype=torch.float32)
    )
    fk_axis_t = quat_rotate_wxyz(fk_quat_t, SPRAY_AXIS_TCP)
    fk_axis_t = torch.nn.functional.normalize(fk_axis_t, dim=1)
    fk_tcp = fk_tcp_t.detach().cpu().numpy()
    fk_axis = fk_axis_t.detach().cpu().numpy()
    fk_position_error = np.linalg.norm(fk_tcp - tcp_points, axis=1)
    fk_axis_error = np.degrees(
        np.arccos(np.clip(np.sum(fk_axis * expected_axes, axis=1), -1.0, 1.0))
    )
    if float(np.max(fk_position_error)) >= 0.001:
        index = int(np.argmax(fk_position_error))
        raise ValueError(
            "IK/FK position validation failed at point "
            f"{index}: target={tcp_points[index].tolist()} "
            f"solution={spray_joints[index].tolist()} "
            f"error={fk_position_error[index]}"
        )
    if float(np.max(fk_axis_error)) >= 0.5:
        index = int(np.argmax(fk_axis_error))
        raise ValueError(
            "IK/FK axis validation failed at point "
            f"{index}: solution={spray_joints[index].tolist()} "
            f"error_deg={fk_axis_error[index]}"
        )

    entry = task.entry_joints().detach().cpu().numpy().astype(np.float64)
    exits = task.exit_joints().detach().cpu().numpy().astype(np.float64)
    exit_distances = np.linalg.norm(exits - spray_joints[-1], axis=1)
    exit_index = int(np.argmin(exit_distances))
    selected_exit = task.exit_ids[exit_index]
    selected_exit_joint = exits[exit_index]
    home = np.asarray(task.home_joints, dtype=np.float64)
    vmax = np.asarray(joint_contract.max_velocity, dtype=np.float64)
    amax = np.asarray(
        joint_contract.diagnostic_max_acceleration, dtype=np.float64
    )

    joint_sections: list[np.ndarray] = []
    phase_sections: list[np.ndarray] = []

    def add(values: np.ndarray, phase: str) -> None:
        values = np.atleast_2d(np.asarray(values, dtype=np.float64))
        joint_sections.append(values)
        phase_sections.append(np.full(len(values), phase, dtype="U24"))

    add(np.repeat(home[None], home_hold_steps, axis=0), "home_off")
    add(
        _minimum_jerk_transition(
            home, entry, dt=dt, max_velocity=vmax, max_acceleration=amax
        ),
        "entry_off",
    )
    add(
        _minimum_jerk_transition(
            entry,
            spray_joints[0],
            dt=dt,
            max_velocity=vmax,
            max_acceleration=amax,
        ),
        "approach_off",
    )
    add(np.repeat(spray_joints[0:1], settle_steps, axis=0), "settle_off")
    add(spray_joints, "spray_line")
    add(
        _minimum_jerk_transition(
            spray_joints[-1],
            selected_exit_joint,
            dt=dt,
            max_velocity=vmax,
            max_acceleration=amax,
        ),
        "exit_off",
    )
    add(
        _minimum_jerk_transition(
            selected_exit_joint,
            home,
            dt=dt,
            max_velocity=vmax,
            max_acceleration=amax,
        ),
        "return_home_off",
    )
    joints = np.concatenate(joint_sections, axis=0)
    phases = np.concatenate(phase_sections)
    joint_metrics = _check_joint_contract(
        joints, dt=dt, contract=joint_contract, task=task
    )
    all_joints_t = torch.as_tensor(joints, dtype=torch.float32)
    all_tcp_t, all_quat_t = joint_positions_to_spray_tcp_pose(all_joints_t)
    all_axis_t = quat_rotate_wxyz(all_quat_t, SPRAY_AXIS_TCP)
    all_axis_t = torch.nn.functional.normalize(all_axis_t, dim=1)
    all_tcp = all_tcp_t.detach().cpu().numpy().astype(np.float32)
    all_axes = all_axis_t.detach().cpu().numpy().astype(np.float32)
    surface_reference = all_tcp + np.float32(
        deposition_config.standard_standoff_m
    ) * all_axes
    spray_indices = np.flatnonzero(phases == "spray_line")
    surface_reference[spray_indices] = surface_points.astype(np.float32)
    request = phases == "spray_line"
    step_dt = np.full(len(joints), np.float32(dt), dtype=np.float32)
    timestamps = np.cumsum(step_dt, dtype=np.float32)
    unique_phases, phase_starts = np.unique(phases, return_index=True)
    del unique_phases
    ordered_starts = sorted((int(index), str(phases[index])) for index in phase_starts)
    phase_ranges: dict[str, list[int]] = {}
    for order, (start_index, phase) in enumerate(ordered_starts):
        stop_index = (
            ordered_starts[order + 1][0] - 1
            if order + 1 < len(ordered_starts)
            else len(phases) - 1
        )
        phase_ranges[phase] = [start_index, stop_index]
    local_u = (surface_points - np.asarray(task.surface_center)) @ _normalized(
        np.asarray(task.surface_u), name="surface u"
    )
    local_v = (surface_points - np.asarray(task.surface_center)) @ _normalized(
        np.asarray(task.surface_v), name="surface v"
    )
    metadata: dict[str, object] = {
        "artifact_kind": ARTIFACT_KIND,
        "full_region_candidate": False,
        "eligible_for_global_planning": False,
        "eligible_for_physical_replay": False,
        "part_id": task.part_id,
        "region_id": task.region_id,
        "region_archive_hash": task.region_archive_hash,
        "tcp_frame_schema_version": TCP_FRAME_SCHEMA_VERSION,
        "tcp_frame_contract_hash": TCP_FRAME_CONTRACT_HASH,
        "deposition_model_schema_version": DEPOSITION_MODEL_SCHEMA_VERSION,
        "deposition_model_contract_hash": DEPOSITION_MODEL_CONTRACT_HASH,
        "entry_id": task.entry_id,
        "exit_id": selected_exit,
        "scan_direction_local": list(task.scan_direction),
        "scan_grid_axis": int(line["scan_axis"]),
        "scan_grid_sign": int(line["scan_sign"]),
        "selected_cross_grid_index": int(line["cross_index"]),
        "safe_run_start_index": int(line["start_index"]),
        "safe_run_stop_index": int(line["stop_index"]),
        "selected_global_cell_ids": np.asarray(line["ids"]).tolist(),
        "surface_local_u_range_m": [float(np.min(local_u)), float(np.max(local_u))],
        "surface_local_v_range_m": [float(np.min(local_v)), float(np.max(local_v))],
        "grid_spacing_u_m": float(line["spacing_axis0"]),
        "grid_spacing_v_m": float(line["spacing_axis1"]),
        "half_cell_diagonal_m": float(line["half_diagonal"]),
        "footprint_radius_m": float(line["radius"]),
        "spray_safe_margin_m": float(line["safe_margin"]),
        "nominal_speed_m_per_s": nominal_speed,
        "actual_spray_sample_spacing_m": sample_spacing,
        "control_dt_s": dt,
        "expected_standoff_m": deposition_config.standard_standoff_m,
        "spray_line_steps": int(len(surface_points)),
        "total_steps": int(len(joints)),
        "phase_ranges_inclusive": phase_ranges,
        "phase_definitions": list(DIAGNOSTIC_PHASES),
        "ik_solver": "envs.gantry_kinematics.surface_targets_to_joints",
        "fk_validator": "envs.gantry_kinematics.joint_positions_to_spray_tcp_pose",
        "fk_position_max_error_m": float(np.max(fk_position_error)),
        "fk_axis_max_error_deg": float(np.max(fk_axis_error)),
        "joint_contract": joint_contract.as_dict(),
        "joint_validation": joint_metrics,
    }
    return DiagnosticSprayPath(
        absolute_joint_targets=joints.astype(np.float32),
        expected_tcp_positions=all_tcp,
        expected_spray_axes=all_axes,
        surface_reference_points=surface_reference.astype(np.float32),
        surface_centerline_points=surface_points.astype(np.float32),
        centerline_surface_normals=normals.astype(np.float32),
        selected_global_cell_ids=np.asarray(line["ids"], dtype=np.int64),
        spray_request=request.astype(bool),
        spray_enabled_expected=request.astype(bool),
        step_dt=step_dt,
        timestamps=timestamps,
        diagnostic_phase=phases,
        selected_entry=task.entry_id,
        selected_exit=selected_exit,
        expected_standoff=deposition_config.standard_standoff_m,
        metadata=metadata,
    )


def save_diagnostic_spray_path(
    plan: DiagnosticSprayPath,
    output_directory: str | Path,
) -> Path:
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(plan.metadata)
    manifest["files"] = {
        "plan": "diagnostic_path_plan.npz",
        "validation": "diagnostic_path_validation.json",
        "summary": "diagnostic_path_summary.csv",
    }
    (output / "diagnostic_path_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    np.savez_compressed(
        output / "diagnostic_path_plan.npz",
        absolute_joint_targets=plan.absolute_joint_targets,
        expected_tcp_positions=plan.expected_tcp_positions,
        expected_spray_axes=plan.expected_spray_axes,
        surface_reference_points=plan.surface_reference_points,
        surface_centerline_points=plan.surface_centerline_points,
        centerline_surface_normals=plan.centerline_surface_normals,
        selected_global_cell_ids=plan.selected_global_cell_ids,
        spray_request=plan.spray_request,
        spray_enabled_expected=plan.spray_enabled_expected,
        step_dt=plan.step_dt,
        timestamps=plan.timestamps,
        diagnostic_phase=plan.diagnostic_phase,
    )
    validation = {
        "status": "PASS",
        "checks": {
            "contract_hashes": True,
            "safe_central_line": True,
            "single_contiguous_spray_segment": True,
            "joint_runtime_and_design_limits": True,
            "joint_velocity_and_diagnostic_acceleration": True,
            "analytic_ik_fk": True,
            "diagnostic_only_eligibility": True,
        },
    }
    (output / "diagnostic_path_validation.json").write_text(
        json.dumps(validation, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (output / "diagnostic_path_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["phase", "start_step", "end_step", "step_count", "spray_on_steps"])
        for phase in DIAGNOSTIC_PHASES:
            indices = np.flatnonzero(plan.diagnostic_phase == phase)
            writer.writerow(
                [
                    phase,
                    int(indices[0]),
                    int(indices[-1]),
                    int(len(indices)),
                    int(np.count_nonzero(plan.spray_request[indices])),
                ]
            )
    return output


def load_diagnostic_spray_path(directory: str | Path) -> DiagnosticSprayPath:
    root = Path(directory)
    manifest = json.loads((root / "diagnostic_path_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("artifact_kind") != ARTIFACT_KIND:
        raise ValueError("not a diagnostic straight-line plan")
    if any(
        bool(manifest.get(field))
        for field in (
            "full_region_candidate",
            "eligible_for_global_planning",
            "eligible_for_physical_replay",
        )
    ):
        raise ValueError("diagnostic plan has invalid eligibility flags")
    if manifest.get("tcp_frame_contract_hash") != TCP_FRAME_CONTRACT_HASH:
        raise ValueError("diagnostic TCP contract mismatch")
    if manifest.get("deposition_model_contract_hash") != DEPOSITION_MODEL_CONTRACT_HASH:
        raise ValueError("diagnostic deposition contract mismatch")
    with np.load(root / "diagnostic_path_plan.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    return DiagnosticSprayPath(
        absolute_joint_targets=arrays["absolute_joint_targets"],
        expected_tcp_positions=arrays["expected_tcp_positions"],
        expected_spray_axes=arrays["expected_spray_axes"],
        surface_reference_points=arrays["surface_reference_points"],
        surface_centerline_points=arrays["surface_centerline_points"],
        centerline_surface_normals=arrays["centerline_surface_normals"],
        selected_global_cell_ids=arrays["selected_global_cell_ids"],
        spray_request=arrays["spray_request"],
        spray_enabled_expected=arrays["spray_enabled_expected"],
        step_dt=arrays["step_dt"],
        timestamps=arrays["timestamps"],
        diagnostic_phase=arrays["diagnostic_phase"],
        selected_entry=str(manifest["entry_id"]),
        selected_exit=str(manifest["exit_id"]),
        expected_standoff=float(manifest["expected_standoff_m"]),
        metadata=manifest,
    )
