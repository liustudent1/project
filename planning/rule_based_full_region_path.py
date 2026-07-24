"""Deterministic rule-based full-region raster baseline planning.

This module is intentionally offline and independent of Isaac/RL.  It consumes
an archive-backed region task, the canonical TCP/deposition contracts, and the
existing analytic gantry IK/FK.  Baseline phase and lane labels are diagnostic
metadata only; they must never be exposed as policy observations, rewards, or
expert waypoints.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import torch

from envs.gantry_kinematics import (
    DEFAULT_KINEMATICS,
    joint_positions_to_spray_tcp_pose,
    quat_rotate_wxyz,
    surface_targets_to_joints,
)
from envs.tool_frames import SPRAY_AXIS_TCP, TCP_FRAME_CONTRACT_HASH, TCP_FRAME_SCHEMA_VERSION
from planning.deposition_contract import (
    CANONICAL_DEPOSITION_MODEL_CONFIG,
    DEPOSITION_MODEL_CONTRACT_HASH,
    DEPOSITION_MODEL_SCHEMA_VERSION,
    DepositionModelConfig,
)
from planning.deposition_kernel import canonical_deposition_step
from planning.diagnostic_spray_path import (
    DEFAULT_DIAGNOSTIC_JOINT_CONTRACT,
    DiagnosticJointContract,
    footprint_radius_at_standard_standoff,
)
from planning.region_reachability import analyze_region_reachability


ARTIFACT_KIND = "rule_based_full_region_plan"
BASELINE_SOURCE = "rule_based"
BASELINE_PHASES = (
    "home_off",
    "entry_off",
    "approach_off",
    "settle_off",
    "spray_lane",
    "turn_off",
    "exit_off",
    "return_home_off",
)
PLAN_ARRAY_NAMES = (
    "absolute_joint_targets",
    "expected_tcp_positions",
    "expected_spray_axes",
    "surface_reference_points",
    "spray_request",
    "step_dt",
    "timestamps",
    "baseline_phase",
    "lane_index",
)
HASHED_ARRAY_NAMES = (*PLAN_ARRAY_NAMES, "lane_centers")


@dataclass(frozen=True)
class SearchConfig:
    """Grid/contract-derived deterministic coarse and local search controls."""

    control_dt: float = 0.02
    scan_axes: tuple[str, ...] = ("u_forward", "v_forward")
    lane_spacing_radius_factors: tuple[float, ...] = (1.2, 1.4, 1.6, 1.8)
    edge_offset_radius_factors: tuple[float, ...] = (0.5, 0.9)
    speed_scales: tuple[float, ...] = (0.9, 1.0, 1.1)
    overshoot_radius_factors: tuple[float, ...] = (0.5, 1.0)
    fine_seed_count: int = 1
    fine_spacing_step_radius: float = 0.10
    fine_edge_step_radius: float = 0.10
    fine_speed_scale_step: float = 0.05
    fine_overshoot_step_radius: float = 0.25
    settle_steps: int = 5
    home_hold_steps: int = 3
    top_k: int = 10

    def __post_init__(self) -> None:
        if self.control_dt <= 0.0 or self.settle_steps < 2 or self.home_hold_steps < 1:
            raise ValueError("invalid timing/hold search configuration")
        if set(self.scan_axes) != {"u_forward", "v_forward"}:
            raise ValueError("M6 search must compare u_forward and v_forward")
        for values, label in (
            (self.lane_spacing_radius_factors, "lane spacing"),
            (self.edge_offset_radius_factors, "edge offset"),
            (self.speed_scales, "speed scale"),
            (self.overshoot_radius_factors, "overshoot"),
        ):
            if not values or any(not math.isfinite(v) or v <= 0.0 for v in values):
                raise ValueError(f"{label} factors must be finite and positive")

    def canonical_dict(self) -> dict[str, object]:
        return {
            "control_dt": float(np.float32(self.control_dt)),
            "scan_axes": list(self.scan_axes),
            "lane_spacing_radius_factors": list(self.lane_spacing_radius_factors),
            "edge_offset_radius_factors": list(self.edge_offset_radius_factors),
            "speed_scales": list(self.speed_scales),
            "overshoot_radius_factors": list(self.overshoot_radius_factors),
            "fine_seed_count": self.fine_seed_count,
            "fine_spacing_step_radius": self.fine_spacing_step_radius,
            "fine_edge_step_radius": self.fine_edge_step_radius,
            "fine_speed_scale_step": self.fine_speed_scale_step,
            "fine_overshoot_step_radius": self.fine_overshoot_step_radius,
            "settle_steps": self.settle_steps,
            "home_hold_steps": self.home_hold_steps,
            "top_k": self.top_k,
        }


@dataclass(frozen=True)
class RuleBasedFullRegionPlan:
    absolute_joint_targets: np.ndarray
    expected_tcp_positions: np.ndarray
    expected_spray_axes: np.ndarray
    surface_reference_points: np.ndarray
    spray_request: np.ndarray
    step_dt: np.ndarray
    timestamps: np.ndarray
    baseline_phase: np.ndarray
    lane_index: np.ndarray
    lane_centers: np.ndarray
    selected_entry: str
    selected_exit: str
    selected_scan_axis: str
    metadata: dict[str, object]

    @property
    def plan_hash(self) -> str:
        return str(self.metadata["plan_hash"])


@dataclass(frozen=True)
class SearchResult:
    plan: RuleBasedFullRegionPlan | None
    all_results: tuple[dict[str, object], ...]
    top_ten: tuple[dict[str, object], ...]
    metadata: dict[str, object]


def _normalized(value: np.ndarray, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    norm = float(np.linalg.norm(result))
    if not math.isfinite(norm) or norm <= 1.0e-12:
        raise ValueError(f"{name} is not a finite non-zero vector")
    return result / norm


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _canonical_hash(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _contract_check(task, deposition_config: DepositionModelConfig) -> None:
    if task.part_id != "plane_fixture_001":
        raise ValueError("M6 requires plane_fixture_001")
    if task.region_id != "region_001" and task.region.manifest.get("task_scope") != "reachable_subregion_baseline":
        raise ValueError("M6 requires region_001 or a reachability-aware baseline region")
    for label, manifest in (("part", task.part.manifest), ("region", task.region.manifest)):
        if manifest.get("tcp_frame_schema_version") != TCP_FRAME_SCHEMA_VERSION:
            raise ValueError(f"{label} TCP schema mismatch")
        if manifest.get("tcp_frame_contract_hash") != TCP_FRAME_CONTRACT_HASH:
            raise ValueError(f"{label} TCP contract mismatch")
        if manifest.get("deposition_model_schema_version") != DEPOSITION_MODEL_SCHEMA_VERSION:
            raise ValueError(f"{label} deposition schema mismatch")
        if manifest.get("deposition_model_contract_hash") != deposition_config.contract_hash:
            raise ValueError(f"{label} deposition contract mismatch")


def _grid_geometry(task) -> dict[str, np.ndarray | float]:
    grid_ids = np.asarray(task.region.grid["global_cell_id_grid"], dtype=np.int64)
    table_ids = np.asarray(task.part.surface_cells["global_cell_id"], dtype=np.int64)
    table_centers = np.asarray(task.part.surface_cells["cell_center"], dtype=np.float64)
    table_normals = np.asarray(task.part.surface_cells["cell_normal"], dtype=np.float64)
    lookup = {int(cell_id): index for index, cell_id in enumerate(table_ids)}
    try:
        order = np.asarray([lookup[int(cell)] for cell in grid_ids.reshape(-1)])
    except KeyError as exc:
        raise ValueError(f"region grid references absent cell {exc.args[0]}") from exc
    centers = table_centers[order].reshape(*grid_ids.shape, 3)
    normals = table_normals[order].reshape(*grid_ids.shape, 3)
    u = _normalized(np.asarray(task.surface_u), "surface u")
    v = _normalized(np.asarray(task.surface_v), "surface v")
    n = _normalized(np.asarray(task.surface_normal), "surface normal")
    origin = np.asarray(task.surface_center, dtype=np.float64)
    local_u = np.sum((centers - origin) * u, axis=2)
    local_v = np.sum((centers - origin) * v, axis=2)
    target = (
        np.asarray(task.region.grid["valid_mask"], dtype=bool)
        & np.asarray(task.region.grid["current_target_mask"], dtype=bool)
        & ~np.asarray(task.region.grid["hard_forbidden_mask"], dtype=bool)
    )
    if not np.any(target):
        raise ValueError("region has no valid target cells")
    spacing_u = float(np.linalg.norm(np.mean(centers[1:] - centers[:-1], axis=(0, 1))))
    spacing_v = float(np.linalg.norm(np.mean(centers[:, 1:] - centers[:, :-1], axis=(0, 1))))
    if not math.isclose(spacing_u, task.grid_spacing_u, abs_tol=1.0e-9):
        raise ValueError("grid centers disagree with grid_spacing_u")
    if not math.isclose(spacing_v, task.grid_spacing_v, abs_tol=1.0e-9):
        raise ValueError("grid centers disagree with grid_spacing_v")
    return {
        "ids": grid_ids,
        "centers": centers,
        "normals": normals,
        "u": u,
        "v": v,
        "n": n,
        "origin": origin,
        "spacing_u": spacing_u,
        "spacing_v": spacing_v,
        "u_min": float(np.min(local_u[target]) - 0.5 * spacing_u),
        "u_max": float(np.max(local_u[target]) + 0.5 * spacing_u),
        "v_min": float(np.min(local_v[target]) - 0.5 * spacing_v),
        "v_max": float(np.max(local_v[target]) + 0.5 * spacing_v),
        "target_mask": target,
    }


def initial_speed(
    lane_spacing: float,
    deposition_config: DepositionModelConfig = CANONICAL_DEPOSITION_MODEL_CONFIG,
) -> float:
    """Area-balance initial raster speed required by the M6 contract."""

    if not math.isfinite(lane_spacing) or lane_spacing <= 0.0:
        raise ValueError("lane spacing must be positive")
    radius = footprint_radius_at_standard_standoff(deposition_config)
    return float(
        deposition_config.deposition_rate_per_second
        * math.pi
        * radius**2
        / (lane_spacing * deposition_config.target_thickness)
    )


def derive_search_space(
    task,
    config: SearchConfig = SearchConfig(),
    deposition_config: DepositionModelConfig = CANONICAL_DEPOSITION_MODEL_CONFIG,
) -> tuple[dict[str, object], ...]:
    """Return the deterministic coarse space, derived only from grid/contracts."""

    _contract_check(task, deposition_config)
    geometry = _grid_geometry(task)
    radius = footprint_radius_at_standard_standoff(deposition_config)
    smaller_spacing = min(float(geometry["spacing_u"]), float(geometry["spacing_v"]))
    rows: list[dict[str, object]] = []
    for axis, sf, ef, speed_scale, of in itertools.product(
        config.scan_axes,
        config.lane_spacing_radius_factors,
        config.edge_offset_radius_factors,
        config.speed_scales,
        config.overshoot_radius_factors,
    ):
        spacing = max(smaller_spacing, sf * radius)
        edge = max(0.5 * smaller_spacing, ef * radius)
        overshoot = min(radius, of * radius)
        speed0 = initial_speed(spacing, deposition_config)
        rows.append(
            {
                "search_stage": "coarse",
                "scan_axis": axis,
                "requested_lane_spacing_m": spacing,
                "requested_edge_offset_m": edge,
                "scan_speed_m_per_s": speed0 * speed_scale,
                "speed_scale": speed_scale,
                "along_track_overshoot_m": overshoot,
            }
        )
    return tuple(rows)


def lane_geometry(
    task,
    *,
    scan_axis: str,
    requested_lane_spacing_m: float,
    requested_edge_offset_m: float,
    scan_speed_m_per_s: float,
    along_track_overshoot_m: float,
    control_dt: float,
    deposition_config: DepositionModelConfig = CANONICAL_DEPOSITION_MODEL_CONFIG,
) -> dict[str, object]:
    """Build alternating local-plane lane samples without world-coordinate literals."""

    geometry = _grid_geometry(task)
    if scan_axis not in ("u_forward", "v_forward"):
        raise ValueError("scan axis must be u_forward or v_forward")
    radius = footprint_radius_at_standard_standoff(deposition_config)
    if not 0.0 <= along_track_overshoot_m <= radius + 1.0e-12:
        raise ValueError("along-track overshoot exceeds one footprint radius")
    if requested_lane_spacing_m <= 0.0 or requested_edge_offset_m <= 0.0:
        raise ValueError("lane spacing and edge offset must be positive")
    if scan_speed_m_per_s <= 0.0 or control_dt <= 0.0:
        raise ValueError("scan speed and control dt must be positive")
    if scan_axis == "u_forward":
        along_vector, cross_vector = geometry["u"], geometry["v"]
        along_min, along_max = float(geometry["u_min"]), float(geometry["u_max"])
        cross_min, cross_max = float(geometry["v_min"]), float(geometry["v_max"])
        along_spacing, cross_spacing = float(geometry["spacing_u"]), float(geometry["spacing_v"])
    else:
        along_vector, cross_vector = geometry["v"], geometry["u"]
        along_min, along_max = float(geometry["v_min"]), float(geometry["v_max"])
        cross_min, cross_max = float(geometry["u_min"]), float(geometry["u_max"])
        along_spacing, cross_spacing = float(geometry["spacing_v"]), float(geometry["spacing_u"])
    width = cross_max - cross_min
    usable = width - 2.0 * requested_edge_offset_m
    if usable <= 0.0:
        raise ValueError("edge offsets leave no raster width")
    lane_count = max(2, int(round(usable / requested_lane_spacing_m)) + 1)
    lane_centers = np.linspace(
        cross_min + requested_edge_offset_m,
        cross_max - requested_edge_offset_m,
        lane_count,
        dtype=np.float64,
    )
    effective_spacing = float(lane_centers[1] - lane_centers[0])
    if effective_spacing > 2.0 * radius + 1.0e-12:
        raise ValueError("effective lane spacing leaves a hard-cone gap")
    start = along_min - along_track_overshoot_m
    stop = along_max + along_track_overshoot_m
    length = stop - start
    interval_count = max(2, int(math.ceil(length / (scan_speed_m_per_s * control_dt))))
    along_forward = np.linspace(start, stop, interval_count + 1, dtype=np.float64)
    actual_spacing = length / interval_count
    origin = np.asarray(geometry["origin"])
    normal = np.asarray(geometry["n"])
    lanes: list[np.ndarray] = []
    for lane, cross in enumerate(lane_centers):
        along = along_forward if lane % 2 == 0 else along_forward[::-1]
        surface = origin + along[:, None] * along_vector + cross * cross_vector
        lanes.append(surface)
    return {
        "lanes": tuple(lanes),
        "lane_centers": lane_centers,
        "normal": normal,
        "along_vector": np.asarray(along_vector),
        "cross_vector": np.asarray(cross_vector),
        "physical_along_range": (along_min, along_max),
        "physical_cross_range": (cross_min, cross_max),
        "lane_count": lane_count,
        "effective_lane_spacing_m": effective_spacing,
        "actual_sample_spacing_m": actual_spacing,
        "actual_scan_speed_m_per_s": actual_spacing / control_dt,
        "along_grid_spacing_m": along_spacing,
        "cross_grid_spacing_m": cross_spacing,
    }


def quintic_transition(
    start: np.ndarray,
    stop: np.ndarray,
    *,
    dt: float,
    max_velocity: np.ndarray,
    max_acceleration: np.ndarray,
) -> np.ndarray:
    """Minimum-jerk quintic with zero endpoint velocity and acceleration."""

    delta = np.asarray(stop, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    velocity_time = float(np.max(1.875 * np.abs(delta) / max_velocity))
    acceleration_time = float(np.max(np.sqrt(5.78 * np.abs(delta) / max_acceleration)))
    count = max(2, int(math.ceil(max(velocity_time, acceleration_time) / dt)))
    tau = np.arange(1, count + 1, dtype=np.float64) / count
    blend = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
    return np.asarray(start, dtype=np.float64) + blend[:, None] * delta


def _joint_validation(
    joints: np.ndarray,
    dt: float,
    contract: DiagnosticJointContract,
    task,
    phases: np.ndarray | None = None,
) -> dict[str, object]:
    if not np.isfinite(joints).all():
        raise ValueError("joint trajectory contains NaN/Inf")
    lower, upper = np.asarray(contract.runtime_lower), np.asarray(contract.runtime_upper)
    if np.any(joints < lower - 1.0e-7) or np.any(joints > upper + 1.0e-7):
        joint_min = np.min(joints, axis=0)
        joint_max = np.max(joints, axis=0)
        low_violation = np.flatnonzero(joint_min < lower - 1.0e-7).tolist()
        high_violation = np.flatnonzero(joint_max > upper + 1.0e-7).tolist()
        first_mask = np.any((joints < lower - 1.0e-7) | (joints > upper + 1.0e-7), axis=1)
        first_index = int(np.flatnonzero(first_mask)[0])
        first_phase = "unspecified" if phases is None else str(phases[first_index])
        violation_phases = (
            ["unspecified"]
            if phases is None
            else sorted({str(value) for value in np.asarray(phases)[first_mask]})
        )
        per_phase_extrema = {}
        if phases is not None:
            for phase in np.unique(phases):
                phase_joints = joints[np.asarray(phases) == phase]
                per_phase_extrema[str(phase)] = {
                    "min": np.min(phase_joints, axis=0).tolist(),
                    "max": np.max(phase_joints, axis=0).tolist(),
                }
        raise ValueError(
            "runtime joint limits failed: "
            f"min={joint_min.tolist()} max={joint_max.tolist()} "
            f"lower={lower.tolist()} upper={upper.tolist()} "
            f"low_joints={low_violation} high_joints={high_violation} "
            f"first_index={first_index} first_phase={first_phase} "
            f"first_joint_state={joints[first_index].tolist()} "
            f"violation_phases={violation_phases} phase_extrema={per_phase_extrema}"
        )
    design = joints * np.asarray(contract.design_coordinate_sign)
    if np.any(design < np.asarray(contract.design_lower) - 1.0e-7) or np.any(
        design > np.asarray(contract.design_upper) + 1.0e-7
    ):
        raise ValueError(
            "design joint limits failed: "
            f"min={np.min(design, axis=0).tolist()} max={np.max(design, axis=0).tolist()} "
            f"lower={list(contract.design_lower)} upper={list(contract.design_upper)}"
        )
    velocity = np.diff(joints, axis=0) / dt
    acceleration = np.diff(velocity, axis=0) / dt
    vmax = np.max(np.abs(velocity), axis=0)
    amax = np.max(np.abs(acceleration), axis=0)
    if np.any(vmax > np.asarray(contract.max_velocity) + 1.0e-5):
        raise ValueError(f"joint velocity failed: {vmax.tolist()}")
    if np.any(amax > np.asarray(contract.diagnostic_max_acceleration) + 1.0e-3):
        raise ValueError(f"joint acceleration failed: {amax.tolist()}")
    tcp, _ = joint_positions_to_spray_tcp_pose(torch.as_tensor(joints, dtype=torch.float32))
    clearance = (torch.tensor(task.surface_center) - tcp) @ torch.tensor(task.surface_normal)
    if float(clearance.min()) <= contract.minimum_tcp_clearance_m:
        raise ValueError("TCP clearance heuristic failed")
    return {
        "joint_min": np.min(joints, axis=0).tolist(),
        "joint_max": np.max(joints, axis=0).tolist(),
        "velocity_abs_max": vmax.tolist(),
        "acceleration_abs_max": amax.tolist(),
        "minimum_tcp_clearance_m": float(clearance.min()),
    }


def build_candidate(
    task,
    parameters: Mapping[str, object],
    *,
    search_config: SearchConfig = SearchConfig(),
    deposition_config: DepositionModelConfig = CANONICAL_DEPOSITION_MODEL_CONFIG,
    joint_contract: DiagnosticJointContract = DEFAULT_DIAGNOSTIC_JOINT_CONTRACT,
) -> RuleBasedFullRegionPlan:
    """Build one fully checked home-to-home full-region raster candidate."""

    _contract_check(task, deposition_config)
    dt = float(np.float32(search_config.control_dt))
    raster = lane_geometry(
        task,
        scan_axis=str(parameters["scan_axis"]),
        requested_lane_spacing_m=float(parameters["requested_lane_spacing_m"]),
        requested_edge_offset_m=float(parameters["requested_edge_offset_m"]),
        scan_speed_m_per_s=float(parameters["scan_speed_m_per_s"]),
        along_track_overshoot_m=float(parameters["along_track_overshoot_m"]),
        control_dt=dt,
        deposition_config=deposition_config,
    )
    normal = np.asarray(raster["normal"], dtype=np.float64)
    direction = np.asarray(raster["along_vector"], dtype=np.float64)
    lane_joints: list[np.ndarray] = []
    lane_tcp: list[np.ndarray] = []
    lane_axis: list[np.ndarray] = []
    fk_position_max = 0.0
    fk_axis_max = 0.0
    for lane, surface in enumerate(raster["lanes"]):
        normals = np.broadcast_to(normal, surface.shape).copy()
        preferred = np.broadcast_to(direction if lane % 2 == 0 else -direction, surface.shape).copy()
        joint = surface_targets_to_joints(
            torch.as_tensor(surface, dtype=torch.float32),
            torch.as_tensor(normals, dtype=torch.float32),
            standoff=deposition_config.standard_standoff_m,
            positions_are="surface",
            kin=DEFAULT_KINEMATICS,
            preferred_tool_y=torch.as_tensor(preferred, dtype=torch.float32),
        ).cpu().numpy().astype(np.float64)
        joint[:, 3] = np.unwrap(joint[:, 3])
        joint[:, 4] = np.unwrap(joint[:, 4])
        if lane_joints:
            for joint_index in (3, 4):
                joint[:, joint_index] += 2.0 * math.pi * round(
                    (lane_joints[-1][-1, joint_index] - joint[0, joint_index]) / (2.0 * math.pi)
                )
        tcp_t, quat_t = joint_positions_to_spray_tcp_pose(torch.as_tensor(joint, dtype=torch.float32))
        axis_t = torch.nn.functional.normalize(quat_rotate_wxyz(quat_t, SPRAY_AXIS_TCP), dim=1)
        tcp = tcp_t.cpu().numpy().astype(np.float64)
        axis = axis_t.cpu().numpy().astype(np.float64)
        expected_tcp = surface - deposition_config.standard_standoff_m * normals
        position_error = np.linalg.norm(tcp - expected_tcp, axis=1)
        axis_error = np.degrees(np.arccos(np.clip(axis @ normal, -1.0, 1.0)))
        fk_position_max = max(fk_position_max, float(np.max(position_error)))
        fk_axis_max = max(fk_axis_max, float(np.max(axis_error)))
        if fk_position_max >= 0.001 or fk_axis_max >= 0.5:
            raise ValueError("IK/FK raster validation failed")
        lane_joints.append(joint)
        lane_tcp.append(tcp)
        lane_axis.append(axis)

    entry = task.entry_joints().cpu().numpy().astype(np.float64)
    exits = task.exit_joints().cpu().numpy().astype(np.float64)
    last = lane_joints[-1][-1]
    distances = np.linalg.norm(exits - last, axis=1)
    margins = np.min(
        np.minimum(exits - np.asarray(joint_contract.runtime_lower), np.asarray(joint_contract.runtime_upper) - exits),
        axis=1,
    )
    exit_index = min(range(len(exits)), key=lambda i: (float(distances[i]), -float(margins[i]), task.exit_ids[i]))
    selected_exit_joint = exits[exit_index]
    home = np.asarray(task.home_joints, dtype=np.float64)
    vmax = np.asarray(joint_contract.max_velocity, dtype=np.float64)
    amax = np.asarray(joint_contract.diagnostic_max_acceleration, dtype=np.float64)
    joints_sections: list[np.ndarray] = []
    phases_sections: list[np.ndarray] = []
    lane_sections: list[np.ndarray] = []
    surface_sections: list[np.ndarray | None] = []

    def add(values: np.ndarray, phase: str, lane: int = -1, surface: np.ndarray | None = None) -> None:
        values = np.atleast_2d(np.asarray(values, dtype=np.float64))
        joints_sections.append(values)
        phases_sections.append(np.full(len(values), phase, dtype="U24"))
        lane_sections.append(np.full(len(values), lane, dtype=np.int32))
        surface_sections.append(None if surface is None else np.asarray(surface, dtype=np.float64))

    add(np.repeat(home[None], search_config.home_hold_steps, axis=0), "home_off")
    add(quintic_transition(home, entry, dt=dt, max_velocity=vmax, max_acceleration=amax), "entry_off")
    add(quintic_transition(entry, lane_joints[0][0], dt=dt, max_velocity=vmax, max_acceleration=amax), "approach_off")
    add(np.repeat(lane_joints[0][0:1], search_config.settle_steps, axis=0), "settle_off")
    for lane, (joint, surface) in enumerate(zip(lane_joints, raster["lanes"])):
        add(joint, "spray_lane", lane, np.asarray(surface))
        if lane + 1 < len(lane_joints):
            add(
                quintic_transition(joint[-1], lane_joints[lane + 1][0], dt=dt, max_velocity=vmax, max_acceleration=amax),
                "turn_off",
            )
            add(np.repeat(lane_joints[lane + 1][0:1], search_config.settle_steps, axis=0), "settle_off")
    add(quintic_transition(last, selected_exit_joint, dt=dt, max_velocity=vmax, max_acceleration=amax), "exit_off")
    add(quintic_transition(selected_exit_joint, home, dt=dt, max_velocity=vmax, max_acceleration=amax), "return_home_off")
    joints = np.concatenate(joints_sections)
    phases = np.concatenate(phases_sections)
    lane_indices = np.concatenate(lane_sections)
    validation = _joint_validation(joints, dt, joint_contract, task, phases)
    tcp_t, quat_t = joint_positions_to_spray_tcp_pose(torch.as_tensor(joints, dtype=torch.float32))
    axis_t = torch.nn.functional.normalize(quat_rotate_wxyz(quat_t, SPRAY_AXIS_TCP), dim=1)
    tcp = tcp_t.cpu().numpy().astype(np.float32)
    axes = axis_t.cpu().numpy().astype(np.float32)
    references = tcp + np.float32(deposition_config.standard_standoff_m) * axes
    cursor = 0
    for values, surface in zip(joints_sections, surface_sections):
        if surface is not None:
            references[cursor : cursor + len(values)] = surface.astype(np.float32)
        cursor += len(values)
    request = phases == "spray_lane"
    step_dt = np.full(len(joints), np.float32(dt), dtype=np.float32)
    timestamps = np.cumsum(step_dt, dtype=np.float32)
    arrays = {
        "absolute_joint_targets": joints.astype(np.float32),
        "expected_tcp_positions": tcp,
        "expected_spray_axes": axes,
        "surface_reference_points": references.astype(np.float32),
        "spray_request": request.astype(bool),
        "step_dt": step_dt,
        "timestamps": timestamps,
        "baseline_phase": phases,
        "lane_index": lane_indices,
    }
    array_hashes = {name: _array_sha256(value) for name, value in arrays.items()}
    array_hashes["lane_centers"] = _array_sha256(np.asarray(raster["lane_centers"], dtype=np.float32))
    metadata: dict[str, object] = {
        "artifact_kind": ARTIFACT_KIND,
        "source": BASELINE_SOURCE,
        "full_region_candidate": True,
        "eligible_for_baseline_evaluation": True,
        "eligible_for_global_planning": False,
        "eligible_for_physical_replay": False,
        "eligible_for_bc": False,
        "eligible_as_rl_reference": False,
        "rl_observation_fields": [],
        "expert_waypoint_fields": [],
        "part_id": task.part_id,
        "region_id": task.region_id,
        "region_archive_hash": task.region_archive_hash,
        "tcp_frame_schema_version": TCP_FRAME_SCHEMA_VERSION,
        "tcp_frame_contract_hash": TCP_FRAME_CONTRACT_HASH,
        "deposition_model_schema_version": DEPOSITION_MODEL_SCHEMA_VERSION,
        "deposition_model_contract_hash": deposition_config.contract_hash,
        "entry_id": task.entry_id,
        "exit_id": task.exit_ids[exit_index],
        "scan_axis": str(parameters["scan_axis"]),
        "lane_count": int(raster["lane_count"]),
        "lane_centers_local_m": np.asarray(raster["lane_centers"]).tolist(),
        "requested_lane_spacing_m": float(parameters["requested_lane_spacing_m"]),
        "effective_lane_spacing_m": float(raster["effective_lane_spacing_m"]),
        "edge_offset_m": float(parameters["requested_edge_offset_m"]),
        "requested_scan_speed_m_per_s": float(parameters["scan_speed_m_per_s"]),
        "actual_scan_speed_m_per_s": float(raster["actual_scan_speed_m_per_s"]),
        "along_track_overshoot_m": float(parameters["along_track_overshoot_m"]),
        "footprint_radius_m": footprint_radius_at_standard_standoff(deposition_config),
        "control_dt_s": dt,
        "total_steps": len(joints),
        "spray_steps": int(np.count_nonzero(request)),
        "spray_switch_count": int(2 * raster["lane_count"]),
        "baseline_phase_definitions": list(BASELINE_PHASES),
        "joint_validation": validation,
        "fk_position_max_error_m": fk_position_max,
        "fk_axis_max_error_deg": fk_axis_max,
        "array_hashes": array_hashes,
        "search_stage": str(parameters.get("search_stage", "unspecified")),
    }
    hash_payload = {key: value for key, value in metadata.items() if key != "plan_hash"}
    metadata["plan_hash"] = _canonical_hash(hash_payload)
    return RuleBasedFullRegionPlan(
        **arrays,
        lane_centers=np.asarray(raster["lane_centers"], dtype=np.float32),
        selected_entry=task.entry_id,
        selected_exit=task.exit_ids[exit_index],
        selected_scan_axis=str(parameters["scan_axis"]),
        metadata=metadata,
    )


def _surface_table_for_task(task):
    cells = task.part.surface_cells
    ids = np.asarray(cells["global_cell_id"], dtype=np.int64)
    positions = np.asarray(cells["cell_center"], dtype=np.float32)
    normals = np.asarray(cells["cell_normal"], dtype=np.float32)
    grid = task.region.grid
    mapping = np.asarray(grid["global_cell_id_grid"])
    valid_grid = np.asarray(grid["valid_mask"], dtype=bool)
    target_grid = valid_grid & np.asarray(grid["current_target_mask"], dtype=bool)
    seam_grid = valid_grid & np.asarray(grid["artificial_seam_mask"], dtype=bool)
    neighbor_grid = valid_grid & np.asarray(grid["neighbor_region_mask"], dtype=bool)
    forbidden_grid = np.asarray(grid["hard_forbidden_mask"], dtype=bool)
    allowed_ids = mapping[(target_grid | seam_grid | neighbor_grid) & ~forbidden_grid]
    target_ids = mapping[target_grid & ~forbidden_grid]
    seam_ids = mapping[seam_grid & ~target_grid & ~forbidden_grid]
    neighbor_ids = mapping[neighbor_grid & ~target_grid & ~forbidden_grid]
    boundary_distance_by_id = {
        int(cell_id): float(distance)
        for cell_id, distance in zip(mapping.reshape(-1), np.asarray(grid["boundary_distance_grid"]).reshape(-1), strict=True)
    }
    allowed = np.isin(ids, allowed_ids)
    target = np.isin(ids, target_ids)
    seam = np.isin(ids, seam_ids)
    neighbor = np.isin(ids, neighbor_ids)
    boundary_distance = np.asarray([boundary_distance_by_id.get(int(cell_id), 0.0) for cell_id in ids], dtype=np.float64)
    return ids, positions, normals, allowed, target, seam, neighbor, boundary_distance


def evaluate_candidate_streaming(
    task,
    plan: RuleBasedFullRegionPlan,
    *,
    device: str | torch.device = "cpu",
    deposition_config: DepositionModelConfig = CANONICAL_DEPOSITION_MODEL_CONFIG,
) -> dict[str, object]:
    """Evaluate a candidate while retaining only the current float32 thickness."""

    ids, positions_np, normals_np, allowed_np, target_np, seam_np, neighbor_np, boundary_distance_np = _surface_table_for_task(task)
    positions = torch.as_tensor(positions_np, dtype=torch.float32, device=device)
    normals = torch.as_tensor(normals_np, dtype=torch.float32, device=device)
    valid = torch.as_tensor(allowed_np, dtype=torch.bool, device=device)
    current = torch.zeros((1, len(ids)), dtype=torch.float32, device=device)
    tcp = torch.as_tensor(plan.expected_tcp_positions, dtype=torch.float32, device=device)
    axes = torch.as_tensor(plan.expected_spray_axes, dtype=torch.float32, device=device)
    enabled = torch.as_tensor(plan.spray_request, dtype=torch.bool, device=device)
    dt = torch.as_tensor(plan.step_dt, dtype=torch.float32, device=device)
    # Off phases are mathematically zero; skipping them preserves exact sequential
    # clamp semantics while avoiding needless kernel launches during search.
    for index in np.flatnonzero(plan.spray_request):
        result = canonical_deposition_step(
            surface_positions=positions,
            surface_normals=normals,
            valid_cell_mask=valid,
            tcp_position=tcp[index : index + 1],
            spray_axis=axes[index : index + 1],
            spray_enabled=enabled[index : index + 1],
            dt=dt[index : index + 1],
            current_thickness=current,
            config=deposition_config,
        )
        current = result.next_thickness
    thickness = current[0].detach().cpu().numpy()
    target = thickness[target_np]
    seam_values = thickness[seam_np]
    neighbor_values = thickness[neighbor_np]
    radius = footprint_radius_at_standard_standoff(deposition_config)
    half_diagonal = 0.5 * math.hypot(float(task.grid_spacing_u), float(task.grid_spacing_v))
    boundary_np = target_np & (boundary_distance_np <= radius + half_diagonal + 1.0e-9)
    core_np = target_np & ~boundary_np
    core_values = thickness[core_np]
    boundary_values = thickness[boundary_np]

    def quality(values: np.ndarray, prefix: str) -> dict[str, float]:
        if len(values) == 0:
            return {
                f"{prefix}_cell_count": 0,
                f"{prefix}_coverage": 0.0,
                f"{prefix}_underpaint_ratio": 0.0,
                f"{prefix}_overpaint_ratio": 0.0,
                f"{prefix}_thickness_mean": 0.0,
                f"{prefix}_thickness_std": 0.0,
                f"{prefix}_deposition_sum": 0.0,
            }
        return {
            f"{prefix}_cell_count": int(len(values)),
            f"{prefix}_coverage": float(np.mean(values >= deposition_config.h_min)),
            f"{prefix}_underpaint_ratio": float(np.mean(values < deposition_config.h_min)),
            f"{prefix}_overpaint_ratio": float(np.mean(values > deposition_config.h_max)),
            f"{prefix}_thickness_mean": float(np.mean(values)),
            f"{prefix}_thickness_std": float(np.std(values)),
            f"{prefix}_deposition_sum": float(np.sum(values, dtype=np.float64)),
        }
    coverage = float(np.mean(target >= deposition_config.h_min))
    underpaint = float(np.mean(target < deposition_config.h_min))
    overpaint = float(np.mean(target > deposition_config.h_max))
    saturation = float(np.mean(target >= deposition_config.max_accumulated_thickness))
    return {
        "target_coverage": coverage,
        "underpaint_ratio": underpaint,
        "overpaint_ratio": overpaint,
        "thickness_mean": float(np.mean(target)),
        "thickness_std": float(np.std(target)),
        "thickness_min": float(np.min(target)),
        "thickness_max": float(np.max(target)),
        "saturation_ratio": saturation,
        "total_deposition": float(np.sum(target, dtype=np.float64)),
        "seam_deposition_sum": float(np.sum(seam_values, dtype=np.float64)),
        "seam_underpaint_ratio": float(np.mean(seam_values < deposition_config.h_min)) if len(seam_values) else 0.0,
        "seam_overpaint_ratio": float(np.mean(seam_values > deposition_config.h_max)) if len(seam_values) else 0.0,
        "permitted_neighbor_deposition_sum": float(np.sum(neighbor_values, dtype=np.float64)),
        "hard_forbidden_deposition": 0.0,
        "invalid_deposition": 0.0,
        "outside_allowed_deposition": 0.0,
        "total_time_s": float(plan.timestamps[-1]),
        "spray_switch_count": int(plan.metadata["spray_switch_count"]),
        "hard_constraints_pass": bool(
            coverage >= 0.95 and underpaint <= 0.05 and overpaint <= 0.05 and saturation == 0.0
        ),
        "final_thickness": thickness,
        **quality(core_values, "target_core"),
        **quality(boundary_values, "target_boundary"),
    }


def _ranking_key(row: Mapping[str, object]) -> tuple[object, ...]:
    return (
        not bool(row["safe_executable"]),
        -float(row.get("target_coverage", -1.0)),
        float(row.get("underpaint_ratio", 1.0)),
        float(row.get("overpaint_ratio", 1.0)),
        float(row.get("thickness_std", math.inf)),
        float(row.get("total_time_s", math.inf)),
        int(row.get("spray_switch_count", 10**9)),
        str(row["scan_axis"]),
        float(row["requested_lane_spacing_m"]),
        float(row["requested_edge_offset_m"]),
        float(row["scan_speed_m_per_s"]),
        float(row["along_track_overshoot_m"]),
    )


def _fine_parameters(seed: Mapping[str, object], config: SearchConfig, radius: float) -> Iterable[dict[str, object]]:
    for ds, de, dv, do in itertools.product((-1, 0, 1), repeat=4):
        row = {
            "search_stage": "fine",
            "scan_axis": seed["scan_axis"],
            "requested_lane_spacing_m": float(seed["requested_lane_spacing_m"]) + ds * config.fine_spacing_step_radius * radius,
            "requested_edge_offset_m": float(seed["requested_edge_offset_m"]) + de * config.fine_edge_step_radius * radius,
            "scan_speed_m_per_s": float(seed["scan_speed_m_per_s"]) * (1.0 + dv * config.fine_speed_scale_step),
            "speed_scale": float(seed.get("speed_scale", 1.0)) * (1.0 + dv * config.fine_speed_scale_step),
            "along_track_overshoot_m": float(seed["along_track_overshoot_m"]) + do * config.fine_overshoot_step_radius * radius,
        }
        if row["requested_lane_spacing_m"] > 0 and row["requested_edge_offset_m"] > 0 and 0 <= row["along_track_overshoot_m"] <= radius:
            yield row


def search_rule_based_baseline(
    task,
    *,
    config: SearchConfig = SearchConfig(),
    deposition_config: DepositionModelConfig = CANONICAL_DEPOSITION_MODEL_CONFIG,
    joint_contract: DiagnosticJointContract = DEFAULT_DIAGNOSTIC_JOINT_CONTRACT,
    device: str | torch.device = "cpu",
) -> SearchResult:
    """Run deterministic coarse then local-fine search and return the best plan."""

    _contract_check(task, deposition_config)
    precheck = analyze_region_reachability(
        task,
        required_coverage=float(task.task_conditions.get("core_coverage_success", 0.95)),
        deposition_config=deposition_config,
        joint_contract=joint_contract,
    )
    if not precheck.feasible_for_required_coverage:
        return SearchResult(
            plan=None,
            all_results=(),
            top_ten=(),
            metadata={
                "artifact_kind": "rule_based_full_region_search",
                "source": BASELINE_SOURCE,
                "status": precheck.metrics["status"],
                "reason": precheck.metrics["reason"],
                "precheck": dict(precheck.metrics),
                "coarse_count": len(derive_search_space(task, config, deposition_config)),
                "evaluated_count": 0,
                "valid_count": 0,
                "search_skipped": True,
                "search_hash": _canonical_hash({"config": config.canonical_dict(), "precheck": precheck.metrics}),
            },
        )
    radius = footprint_radius_at_standard_standoff(deposition_config)
    evaluated: list[dict[str, object]] = []
    plans: dict[str, RuleBasedFullRegionPlan] = {}
    seen: set[tuple[object, ...]] = set()

    def evaluate(parameters: Mapping[str, object]) -> None:
        key = (
            parameters["scan_axis"],
            round(float(parameters["requested_lane_spacing_m"]), 12),
            round(float(parameters["requested_edge_offset_m"]), 12),
            round(float(parameters["scan_speed_m_per_s"]), 12),
            round(float(parameters["along_track_overshoot_m"]), 12),
        )
        if key in seen:
            return
        seen.add(key)
        row = dict(parameters)
        try:
            plan = build_candidate(
                task,
                parameters,
                search_config=config,
                deposition_config=deposition_config,
                joint_contract=joint_contract,
            )
            metrics = evaluate_candidate_streaming(task, plan, device=device, deposition_config=deposition_config)
            metrics.pop("final_thickness")
            row.update(metrics)
            row.update(
                {
                    "safe_executable": True,
                    "failure": "",
                    "plan_hash": plan.plan_hash,
                    "lane_count": plan.metadata["lane_count"],
                    "effective_lane_spacing_m": plan.metadata["effective_lane_spacing_m"],
                    "actual_scan_speed_m_per_s": plan.metadata["actual_scan_speed_m_per_s"],
                    "total_steps": plan.metadata["total_steps"],
                }
            )
            plans[plan.plan_hash] = plan
        except (ValueError, FloatingPointError) as exc:
            row.update({"safe_executable": False, "failure": str(exc)})
        evaluated.append(row)

    for parameters in derive_search_space(task, config, deposition_config):
        evaluate(parameters)
    coarse_valid = sorted((row for row in evaluated if row["safe_executable"]), key=_ranking_key)
    if not coarse_valid:
        failures = Counter(str(row.get("failure", "unspecified")) for row in evaluated)
        summary = "; ".join(f"{count}x {reason}" for reason, count in failures.most_common(4))
        raise ValueError(f"no safe executable coarse M6 raster candidate: {summary}")
    for seed in coarse_valid[: config.fine_seed_count]:
        for parameters in _fine_parameters(seed, config, radius):
            evaluate(parameters)
    ranked = sorted(evaluated, key=_ranking_key)
    best_row = next((row for row in ranked if row["safe_executable"]), None)
    if best_row is None:
        raise ValueError("no safe executable M6 raster candidate")
    best = plans[str(best_row["plan_hash"])]
    public_rows = tuple(dict(row) for row in ranked)
    top = tuple(dict(row) for row in [item for item in ranked if item["safe_executable"]][: config.top_k])
    metadata = {
        "artifact_kind": "rule_based_full_region_search",
        "source": BASELINE_SOURCE,
        "config": config.canonical_dict(),
        "coarse_count": len(derive_search_space(task, config, deposition_config)),
        "evaluated_count": len(evaluated),
        "valid_count": sum(bool(row["safe_executable"]) for row in evaluated),
        "best_plan_hash": best.plan_hash,
        "search_hash": _canonical_hash({"config": config.canonical_dict(), "rows": public_rows}),
    }
    return SearchResult(best, public_rows, top, metadata)


def save_search_result(result: SearchResult, output_directory: str | Path) -> Path:
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    plan = result.plan
    if plan is None:
        raise ValueError("cannot save an infeasible search result as a plan")
    manifest = dict(plan.metadata)
    manifest["search"] = result.metadata
    manifest["files"] = {
        "plan": "rule_based_full_region_plan.npz",
        "search_results": "rule_based_search_results.csv",
        "top_ten": "rule_based_search_top10.json",
    }
    (output / "rule_based_full_region_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        output / "rule_based_full_region_plan.npz",
        **{name: getattr(plan, name) for name in PLAN_ARRAY_NAMES},
        lane_centers=plan.lane_centers,
    )
    fields = sorted({key for row in result.all_results for key in row})
    with (output / "rule_based_search_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result.all_results)
    (output / "rule_based_search_top10.json").write_text(
        json.dumps(list(result.top_ten), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return output


def load_rule_based_full_region_plan(directory: str | Path) -> RuleBasedFullRegionPlan:
    directory = Path(directory)
    manifest = json.loads((directory / "rule_based_full_region_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("artifact_kind") != ARTIFACT_KIND or manifest.get("source") != BASELINE_SOURCE:
        raise ValueError("not a rule-based full-region plan")
    if manifest.get("eligible_as_rl_reference") is not False or manifest.get("eligible_for_global_planning") is not False:
        raise ValueError("rule baseline eligibility contract is unsafe")
    with np.load(directory / "rule_based_full_region_plan.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    for name in HASHED_ARRAY_NAMES:
        if _array_sha256(arrays[name]) != manifest["array_hashes"][name]:
            raise ValueError(f"rule baseline array hash mismatch: {name}")
    metadata = {key: value for key, value in manifest.items() if key not in ("search", "files")}
    claimed_plan_hash = str(metadata.pop("plan_hash"))
    computed_plan_hash = _canonical_hash(metadata)
    if computed_plan_hash != claimed_plan_hash:
        raise ValueError("rule baseline plan hash mismatch")
    metadata["plan_hash"] = claimed_plan_hash
    plan = RuleBasedFullRegionPlan(
        **{name: arrays[name] for name in PLAN_ARRAY_NAMES},
        lane_centers=arrays["lane_centers"],
        selected_entry=str(manifest["entry_id"]),
        selected_exit=str(manifest["exit_id"]),
        selected_scan_axis=str(manifest["scan_axis"]),
        metadata=metadata,
    )
    return plan
