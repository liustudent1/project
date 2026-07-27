"""Deterministic first observation contract for the regional spraying CMDP."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
from typing import Mapping

import torch
import torch.nn.functional as F


OBSERVATION_SCHEMA_VERSION = "no_expert_regional_observation_v1"
GLOBAL_GRID_SHAPE = (8, 8)
LOCAL_PATCH_SHAPE = (9, 9)


@dataclass(frozen=True)
class ObservationField:
    name: str
    shape: tuple[int, ...]
    dtype: str
    minimum: float
    maximum: float
    normalization: str
    semantic: str
    source_of_truth: tuple[str, ...]

    def payload(self) -> dict[str, object]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "valid_range": [self.minimum, self.maximum],
            "normalization": self.normalization,
            "semantic": self.semantic,
            "source_of_truth": list(self.source_of_truth),
        }


OBSERVATION_FIELDS = (
    ObservationField("global_thickness", GLOBAL_GRID_SHAPE, "float32", 0.0, 1.0, "average_pool(thickness / deposition_max)", "Coarse current film thickness.", ("current_thickness", "deposition_contract")),
    ObservationField("local_thickness", LOCAL_PATCH_SHAPE, "float32", 0.0, 1.0, "local_patch(thickness / deposition_max)", "Film around the actual TCP surface projection.", ("current_thickness", "actual_tcp", "region_geometry", "deposition_contract")),
    ObservationField("global_target", GLOBAL_GRID_SHAPE, "float32", 0.0, 1.0, "average_pool(binary_mask)", "Target occupancy fraction.", ("region_target_mask",)),
    ObservationField("global_forbidden", GLOBAL_GRID_SHAPE, "float32", 0.0, 1.0, "max_pool(binary_mask)", "Presence of forbidden cells in each coarse bin.", ("region_forbidden_mask",)),
    ObservationField("local_valid", LOCAL_PATCH_SHAPE, "float32", 0.0, 1.0, "local_patch(binary_mask)", "Valid surface cells near the actual TCP.", ("region_valid_mask", "actual_tcp", "region_geometry")),
    ObservationField("local_boundary_distance", LOCAL_PATCH_SHAPE, "float32", 0.0, 1.0, "local_patch(distance / region_max_distance)", "Physical/seam boundary distance near the actual TCP.", ("region_boundary_distance", "actual_tcp", "region_geometry")),
    ObservationField("joint_position", (5,), "float32", -1.0, 1.0, "2*(q-lower)/(upper-lower)-1", "Actual joint positions.", ("actual_joint_position", "runtime_joint_limits")),
    ObservationField("joint_velocity", (5,), "float32", -1.0, 1.0, "clip(qd/velocity_limit)", "Actual joint velocities.", ("actual_joint_velocity", "runtime_velocity_limits")),
    ObservationField("tcp_local", (3,), "float32", -1.0, 1.0, "clip([u/half_u,v/half_v,d/max_standoff])", "Actual canonical spray TCP in RegionTask coordinates.", ("actual_tcp", "region_frame", "deposition_contract")),
    ObservationField("standoff", (1,), "float32", 0.0, 1.0, "clip(standoff/max_allowed_standoff)", "Actual TCP-to-surface distance.", ("actual_tcp", "region_geometry", "deposition_contract")),
    ObservationField("spray_axis_angle", (1,), "float32", 0.0, 1.0, "angle_deg/180", "Angle between actual spray axis and surface normal.", ("actual_spray_axis", "region_surface_normal")),
    ObservationField("spray_state", (1,), "float32", 0.0, 1.0, "boolean", "Current globally enabled spray state.", ("spray_enabled",)),
    ObservationField("coverage_ratio", (1,), "float32", 0.0, 1.0, "target cell ratio", "Target cells at or above h_min.", ("current_thickness", "region_target_mask", "deposition_contract")),
    ObservationField("underpaint_ratio", (1,), "float32", 0.0, 1.0, "target cell ratio", "Target cells below h_min.", ("current_thickness", "region_target_mask", "deposition_contract")),
    ObservationField("overpaint_ratio", (1,), "float32", 0.0, 1.0, "target cell ratio", "Target cells above h_max.", ("current_thickness", "region_target_mask", "deposition_contract")),
    ObservationField("legal_exit_distance", (2,), "float32", 0.0, 1.0, "clip(distance/region_distance_scale)", "Distances from actual TCP to the two legal exits.", ("actual_tcp", "region_exit_set", "region_geometry")),
    ObservationField("previous_action", (6,), "float32", -1.0, 1.0, "clip(raw_action)", "Immediately preceding policy action only.", ("limited_action_history",)),
    ObservationField("spray_on_duration", (1,), "float32", 0.0, 1.0, "clip(consecutive_on_steps/episode_steps)", "Continuous enabled-spray duration.", ("spray_enabled_history", "episode_clock")),
    ObservationField("spray_off_duration", (1,), "float32", 0.0, 1.0, "clip(consecutive_off_steps/episode_steps)", "Continuous disabled-spray duration.", ("spray_enabled_history", "episode_clock")),
    ObservationField("remaining_time", (1,), "float32", 0.0, 1.0, "remaining_steps/episode_steps", "Remaining episode time.", ("episode_clock",)),
)


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def observation_contract_payload() -> dict[str, object]:
    return {
        "schema_version": OBSERVATION_SCHEMA_VERSION,
        "ordered_fields": [field.payload() for field in OBSERVATION_FIELDS],
        "flat_dimension": sum(int(torch.tensor(field.shape).prod().item()) for field in OBSERVATION_FIELDS),
        "online_actual_state_only": True,
    }


OBSERVATION_SCHEMA_HASH = hashlib.sha256(_canonical_bytes(observation_contract_payload())).hexdigest()
OBSERVATION_DIM = int(observation_contract_payload()["flat_dimension"])


@dataclass(frozen=True)
class NoExpertObservationState:
    thickness: torch.Tensor
    target_mask: torch.Tensor
    forbidden_mask: torch.Tensor
    valid_mask: torch.Tensor
    boundary_distance_m: torch.Tensor
    actual_joint_position: torch.Tensor
    actual_joint_velocity: torch.Tensor
    joint_lower: torch.Tensor
    joint_upper: torch.Tensor
    joint_velocity_limit: torch.Tensor
    actual_tcp_local: torch.Tensor
    actual_spray_axis: torch.Tensor
    surface_normal: torch.Tensor
    legal_exit_local: torch.Tensor
    previous_action: torch.Tensor
    spray_enabled: bool
    consecutive_spray_on_steps: int
    consecutive_spray_off_steps: int
    elapsed_steps: int
    episode_steps: int
    half_extent_u_m: float
    half_extent_v_m: float
    maximum_allowed_standoff_m: float
    deposition_max_thickness: float
    minimum_thickness: float
    maximum_thickness: float


def _pool_average(value: torch.Tensor) -> torch.Tensor:
    return F.adaptive_avg_pool2d(value.to(torch.float32)[None, None], GLOBAL_GRID_SHAPE)[0, 0]


def _pool_max(value: torch.Tensor) -> torch.Tensor:
    source = value.to(torch.float32)[None, None]
    rows, columns = value.shape
    if rows % GLOBAL_GRID_SHAPE[0] or columns % GLOBAL_GRID_SHAPE[1]:
        return F.adaptive_max_pool2d(source, GLOBAL_GRID_SHAPE)[0, 0]
    return F.max_pool2d(source, (rows // GLOBAL_GRID_SHAPE[0], columns // GLOBAL_GRID_SHAPE[1]))[0, 0]


def _patch(value: torch.Tensor, row: int, column: int, *, fill: float) -> torch.Tensor:
    radius = LOCAL_PATCH_SHAPE[0] // 2
    padded = F.pad(value.to(torch.float32), (radius, radius, radius, radius), value=fill)
    return padded[row : row + LOCAL_PATCH_SHAPE[0], column : column + LOCAL_PATCH_SHAPE[1]]


def _tcp_grid_index(state: NoExpertObservationState) -> tuple[int, int]:
    rows, columns = state.thickness.shape
    u_fraction = (float(state.actual_tcp_local[0]) + state.half_extent_u_m) / (2.0 * state.half_extent_u_m)
    v_fraction = (float(state.actual_tcp_local[1]) + state.half_extent_v_m) / (2.0 * state.half_extent_v_m)
    column = int(round(max(0.0, min(1.0, u_fraction)) * (columns - 1)))
    row = int(round(max(0.0, min(1.0, v_fraction)) * (rows - 1)))
    return row, column


def build_no_expert_observation(state: NoExpertObservationState) -> tuple[OrderedDict[str, torch.Tensor], torch.Tensor]:
    shape = state.thickness.shape
    for value in (state.target_mask, state.forbidden_mask, state.valid_mask, state.boundary_distance_m):
        if value.shape != shape:
            raise ValueError("surface observation grids must have a common shape")
    if state.legal_exit_local.shape != (2, 3):
        raise ValueError("the first M7 contract requires exactly two legal exits")
    row, column = _tcp_grid_index(state)
    dtype = torch.float32
    device = state.thickness.device
    thickness_normalized = torch.clamp(state.thickness.to(dtype) / state.deposition_max_thickness, 0.0, 1.0)
    boundary_scale = torch.clamp(state.boundary_distance_m.to(dtype).max(), min=1.0e-8)
    joint_span = torch.clamp(state.joint_upper - state.joint_lower, min=1.0e-8)
    joint_position = torch.clamp(2.0 * (state.actual_joint_position - state.joint_lower) / joint_span - 1.0, -1.0, 1.0)
    joint_velocity = torch.clamp(state.actual_joint_velocity / torch.clamp(state.joint_velocity_limit, min=1.0e-8), -1.0, 1.0)
    tcp_local = torch.clamp(torch.stack((
        state.actual_tcp_local[0] / state.half_extent_u_m,
        state.actual_tcp_local[1] / state.half_extent_v_m,
        state.actual_tcp_local[2] / state.maximum_allowed_standoff_m,
    )), -1.0, 1.0)
    normal = state.surface_normal / torch.clamp(torch.linalg.vector_norm(state.surface_normal), min=1.0e-8)
    axis = state.actual_spray_axis / torch.clamp(torch.linalg.vector_norm(state.actual_spray_axis), min=1.0e-8)
    angle = torch.acos(torch.clamp(torch.dot(axis, normal), -1.0, 1.0)) / torch.pi
    target = state.target_mask.to(torch.bool)
    target_count = torch.clamp(target.sum(), min=1)
    coverage = ((state.thickness >= state.minimum_thickness) & target).sum().to(dtype) / target_count
    underpaint = ((state.thickness < state.minimum_thickness) & target).sum().to(dtype) / target_count
    overpaint = ((state.thickness > state.maximum_thickness) & target).sum().to(dtype) / target_count
    exit_scale = max((4.0 * state.half_extent_u_m**2 + 4.0 * state.half_extent_v_m**2 + state.maximum_allowed_standoff_m**2) ** 0.5, 1.0e-8)
    exit_distance = torch.clamp(torch.linalg.vector_norm(state.legal_exit_local - state.actual_tcp_local, dim=1) / exit_scale, 0.0, 1.0)
    episode_steps = max(int(state.episode_steps), 1)
    fields: OrderedDict[str, torch.Tensor] = OrderedDict((
        ("global_thickness", _pool_average(thickness_normalized)),
        ("local_thickness", _patch(thickness_normalized, row, column, fill=0.0)),
        ("global_target", _pool_average(state.target_mask)),
        ("global_forbidden", _pool_max(state.forbidden_mask)),
        ("local_valid", _patch(state.valid_mask, row, column, fill=0.0)),
        ("local_boundary_distance", _patch(torch.clamp(state.boundary_distance_m / boundary_scale, 0.0, 1.0), row, column, fill=0.0)),
        ("joint_position", joint_position.to(dtype)),
        ("joint_velocity", joint_velocity.to(dtype)),
        ("tcp_local", tcp_local.to(dtype)),
        ("standoff", torch.tensor([max(0.0, min(1.0, float(state.actual_tcp_local[2]) / state.maximum_allowed_standoff_m))], dtype=dtype, device=device)),
        ("spray_axis_angle", angle.reshape(1).to(dtype)),
        ("spray_state", torch.tensor([float(state.spray_enabled)], dtype=dtype, device=device)),
        ("coverage_ratio", coverage.reshape(1)),
        ("underpaint_ratio", underpaint.reshape(1)),
        ("overpaint_ratio", overpaint.reshape(1)),
        ("legal_exit_distance", exit_distance.to(dtype)),
        ("previous_action", torch.clamp(state.previous_action.to(dtype), -1.0, 1.0)),
        ("spray_on_duration", torch.tensor([min(state.consecutive_spray_on_steps / episode_steps, 1.0)], dtype=dtype, device=device)),
        ("spray_off_duration", torch.tensor([min(state.consecutive_spray_off_steps / episode_steps, 1.0)], dtype=dtype, device=device)),
        ("remaining_time", torch.tensor([max(0.0, min(1.0, 1.0 - state.elapsed_steps / episode_steps))], dtype=dtype, device=device)),
    ))
    if tuple(fields) != tuple(field.name for field in OBSERVATION_FIELDS):
        raise RuntimeError("observation field order drifted from its contract")
    for spec in OBSERVATION_FIELDS:
        value = fields[spec.name]
        if tuple(value.shape) != spec.shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise RuntimeError(f"observation field contract violation: {spec.name}")
        if torch.any(value < spec.minimum - 1.0e-6) or torch.any(value > spec.maximum + 1.0e-6):
            raise RuntimeError(f"observation field range violation: {spec.name}")
    vector = torch.cat([value.reshape(-1) for value in fields.values()])
    if vector.shape != (OBSERVATION_DIM,):
        raise RuntimeError("flattened observation dimension mismatch")
    return fields, vector


def observation_dependency_registry() -> Mapping[str, tuple[str, ...]]:
    return {field.name: field.source_of_truth for field in OBSERVATION_FIELDS}
