from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import torch

from envs.tool_frames import SPRAY_AXIS_TCP

from planning.candidate_archive import CandidateTrajectoryData, ThicknessDeltaData
from planning.deposition_contract import (
    CANONICAL_DEPOSITION_MODEL_CONFIG,
    DepositionModelConfig,
    canonical_deposition_model_metadata,
    require_deposition_model_exact_replay,
)
from planning.surface_cells import GlobalSurfaceCellTable


@dataclass(frozen=True)
class DepositionKernelConfig:
    deposit_rate_per_second: float
    cone_half_angle_deg: float = 12.0
    target_standoff: float = 0.35
    min_standoff: float = 0.28
    max_standoff: float = 0.70
    min_alignment_cos: float = math.cos(math.radians(10.0))
    gaussian_sigma_factor: float = 0.0
    min_footprint_radius: float = 0.03
    max_footprint_radius: float = 0.20

    def __post_init__(self) -> None:
        if self.deposit_rate_per_second < 0.0:
            raise ValueError("deposit rate must be non-negative")
        if not 0.0 < self.min_standoff < self.max_standoff:
            raise ValueError("standoff bounds are invalid")


@dataclass(frozen=True)
class ThicknessErrorMetrics:
    max_abs_error: float
    mean_abs_error: float
    rmse: float
    relative_l1_error: float


@dataclass(frozen=True)
class DepositionStepResult:
    delta_thickness: torch.Tensor
    next_thickness: torch.Tensor
    active_cell_mask: torch.Tensor
    spray_effective: torch.Tensor
    standoff_per_cell: torch.Tensor
    alignment_per_cell: torch.Tensor
    footprint_radius: torch.Tensor
    affected_cell_count: torch.Tensor
    deposition_sum: torch.Tensor


@dataclass(frozen=True)
class ExactDepositionReplayResult:
    final_thickness: torch.Tensor
    delta_per_step: torch.Tensor
    active_cell_mask_per_step: torch.Tensor
    spray_effective: torch.Tensor
    affected_cell_count: torch.Tensor
    deposition_sum_per_step: torch.Tensor
    step_dt: torch.Tensor


def canonical_deposition_step(
    *,
    surface_positions: torch.Tensor,
    surface_normals: torch.Tensor,
    valid_cell_mask: torch.Tensor,
    tcp_position: torch.Tensor,
    spray_axis: torch.Tensor,
    spray_enabled: torch.Tensor,
    dt: torch.Tensor | float,
    current_thickness: torch.Tensor,
    config: DepositionModelConfig = CANONICAL_DEPOSITION_MODEL_CONFIG,
) -> DepositionStepResult:
    """Apply one authoritative float32 deposition step without mutating inputs."""

    device = current_thickness.device
    current = current_thickness.to(device=device, dtype=torch.float32)
    if current.ndim != 2:
        raise ValueError("current_thickness must have shape [B,N]")
    batch, cell_count = current.shape

    def surface(value: torch.Tensor, name: str) -> torch.Tensor:
        result = value.to(device=device, dtype=torch.float32)
        if result.ndim == 2:
            result = result.unsqueeze(0).expand(batch, -1, -1)
        if result.shape != (batch, cell_count, 3):
            raise ValueError(f"{name} must broadcast to [B,N,3]")
        return result

    positions = surface(surface_positions, "surface_positions")
    normals = surface(surface_normals, "surface_normals")
    valid = valid_cell_mask.to(device=device, dtype=torch.bool)
    if valid.ndim == 1:
        valid = valid.unsqueeze(0).expand(batch, -1)
    if valid.shape != (batch, cell_count):
        raise ValueError("valid_cell_mask must broadcast to [B,N]")
    tcp = tcp_position.to(device=device, dtype=torch.float32)
    axis = spray_axis.to(device=device, dtype=torch.float32)
    if tcp.shape != (batch, 3) or axis.shape != (batch, 3):
        raise ValueError("tcp_position and spray_axis must have shape [B,3]")
    axis = axis / torch.linalg.vector_norm(axis, dim=1, keepdim=True).clamp_min(
        1.0e-12
    )
    enabled = spray_enabled.to(device=device, dtype=torch.bool).reshape(-1)
    if enabled.shape != (batch,):
        raise ValueError("spray_enabled must have shape [B]")
    step_dt = torch.as_tensor(dt, device=device, dtype=torch.float32)
    if step_dt.ndim == 0:
        step_dt = step_dt.expand(batch)
    step_dt = step_dt.reshape(-1)
    if step_dt.shape != (batch,) or bool((step_dt < 0.0).any().item()):
        raise ValueError("dt must be a non-negative scalar or [B]")

    to_cells = positions - tcp.unsqueeze(1)
    axial = torch.sum(to_cells * axis.unsqueeze(1), dim=2)
    radial_vector = to_cells - axial.unsqueeze(2) * axis.unsqueeze(1)
    radial = torch.linalg.vector_norm(radial_vector, dim=2)
    alignment = torch.clamp(
        torch.sum(normals * axis.unsqueeze(1), dim=2), min=0.0, max=1.0
    )
    tan_half_angle = math.tan(math.radians(config.cone_half_angle_deg))
    radius = torch.clamp(
        axial * tan_half_angle,
        min=config.footprint_radius_min_m,
        max=config.footprint_radius_max_m,
    )
    geometry_valid = (
        valid
        & (axial >= config.allowed_standoff_min_m)
        & (axial <= config.allowed_standoff_max_m)
        & (alignment >= config.alignment_threshold)
        & (radial <= radius)
    )
    distance_quality = torch.exp(
        -0.5
        * (
            (axial - config.standard_standoff_m)
            / config.distance_quality_sigma_m
        ).square()
    )
    normalized_alignment = torch.clamp(
        (alignment - config.alignment_threshold)
        / max(1.0e-9, 1.0 - config.alignment_threshold),
        min=0.0,
        max=1.0,
    )
    alignment_quality = (
        config.alignment_quality_floor
        + config.alignment_quality_scale * normalized_alignment.square()
    )
    raw_delta = (
        geometry_valid.to(torch.float32)
        * enabled.unsqueeze(1).to(torch.float32)
        * distance_quality
        * alignment_quality
        * config.deposition_rate_per_second
        * step_dt.unsqueeze(1)
    )
    next_thickness = torch.clamp(
        current + raw_delta,
        max=config.max_accumulated_thickness,
    )
    delta = next_thickness - current
    active = delta > 0.0
    effective = enabled & active.any(dim=1)
    affected_count = active.sum(dim=1)
    deposition_sum = delta.sum(dim=1)
    finite_outputs = (
        delta,
        next_thickness,
        axial,
        alignment,
        radius,
        deposition_sum,
    )
    if not all(bool(torch.isfinite(value).all().item()) for value in finite_outputs):
        raise FloatingPointError("canonical deposition kernel produced NaN/Inf")
    return DepositionStepResult(
        delta_thickness=delta,
        next_thickness=next_thickness,
        active_cell_mask=active,
        spray_effective=effective,
        standoff_per_cell=axial,
        alignment_per_cell=alignment,
        footprint_radius=radius,
        affected_cell_count=affected_count,
        deposition_sum=deposition_sum,
    )


def recompute_thickness_exact(
    *,
    surface_positions: torch.Tensor | np.ndarray,
    surface_normals: torch.Tensor | np.ndarray,
    valid_cell_mask: torch.Tensor | np.ndarray,
    actual_spray_tcp_position: torch.Tensor | np.ndarray,
    actual_spray_axis: torch.Tensor | np.ndarray,
    spray_enabled: torch.Tensor | np.ndarray,
    initial_thickness: torch.Tensor | np.ndarray,
    timestamps: torch.Tensor | np.ndarray | None = None,
    step_dt: torch.Tensor | np.ndarray | float | None = None,
    deposition_metadata: dict[str, object] | None = None,
    device: torch.device | str = "cpu",
    config: DepositionModelConfig = CANONICAL_DEPOSITION_MODEL_CONFIG,
) -> ExactDepositionReplayResult:
    """Sequential exact replay using archived actual TCP/axis/enabled state only."""

    require_deposition_model_exact_replay(
        canonical_deposition_model_metadata()
        if deposition_metadata is None
        else deposition_metadata,
        expected=config.archive_metadata(),
    )
    positions = torch.as_tensor(surface_positions, dtype=torch.float32, device=device)
    normals = torch.as_tensor(surface_normals, dtype=torch.float32, device=device)
    valid = torch.as_tensor(valid_cell_mask, dtype=torch.bool, device=device)
    tcp = torch.as_tensor(
        actual_spray_tcp_position, dtype=torch.float32, device=device
    )
    axis = torch.as_tensor(actual_spray_axis, dtype=torch.float32, device=device)
    enabled = torch.as_tensor(spray_enabled, dtype=torch.bool, device=device).reshape(-1)
    initial = torch.as_tensor(initial_thickness, dtype=torch.float32, device=device)
    if initial.ndim == 1:
        initial = initial.unsqueeze(0)
    if tcp.ndim != 2 or axis.shape != tcp.shape or len(enabled) != len(tcp):
        raise ValueError("archived TCP, axis, and spray_enabled arrays disagree")
    count = len(tcp)
    if step_dt is None:
        if timestamps is None:
            raise ValueError("timestamps or step_dt is required for exact replay")
        time = torch.as_tensor(timestamps, dtype=torch.float32, device=device).reshape(-1)
        if len(time) != count or bool((torch.diff(time) < 0.0).any().item()):
            raise ValueError("timestamps must match steps and be monotonic")
        dt_values = torch.empty_like(time)
        if count:
            dt_values[0] = time[0] if time[0] > 0.0 else config.default_control_dt_s
        if count > 1:
            dt_values[1:] = torch.diff(time)
    else:
        dt_values = torch.as_tensor(step_dt, dtype=torch.float32, device=device)
        if dt_values.ndim == 0:
            dt_values = dt_values.expand(count)
        dt_values = dt_values.reshape(-1)
        if len(dt_values) != count:
            raise ValueError("step_dt must be scalar or match archived steps")
    current = initial.clone()
    if current.shape[0] != 1:
        raise ValueError("exact replay currently expects one archived rollout")
    deltas: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    effective: list[torch.Tensor] = []
    counts: list[torch.Tensor] = []
    sums: list[torch.Tensor] = []
    for index in range(count):
        result = canonical_deposition_step(
            surface_positions=positions,
            surface_normals=normals,
            valid_cell_mask=valid,
            tcp_position=tcp[index : index + 1],
            spray_axis=axis[index : index + 1],
            spray_enabled=enabled[index : index + 1],
            dt=dt_values[index : index + 1],
            current_thickness=current,
            config=config,
        )
        current = result.next_thickness
        deltas.append(result.delta_thickness[0])
        masks.append(result.active_cell_mask[0])
        effective.append(result.spray_effective[0])
        counts.append(result.affected_cell_count[0])
        sums.append(result.deposition_sum[0])
    empty_float = torch.empty((0, current.shape[1]), dtype=torch.float32, device=device)
    empty_bool = torch.empty((0, current.shape[1]), dtype=torch.bool, device=device)
    return ExactDepositionReplayResult(
        final_thickness=current,
        delta_per_step=torch.stack(deltas) if deltas else empty_float,
        active_cell_mask_per_step=torch.stack(masks) if masks else empty_bool,
        spray_effective=torch.stack(effective)
        if effective
        else torch.empty(0, dtype=torch.bool, device=device),
        affected_cell_count=torch.stack(counts)
        if counts
        else torch.empty(0, dtype=torch.int64, device=device),
        deposition_sum_per_step=torch.stack(sums)
        if sums
        else torch.empty(0, dtype=torch.float32, device=device),
        step_dt=dt_values,
    )


def quaternion_rotate_wxyz(
    quaternion: np.ndarray,
    vector: np.ndarray,
) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    v = np.asarray(vector, dtype=np.float64)
    q_xyz = q[..., 1:4]
    q_w = q[..., 0:1]
    broadcast_v = np.broadcast_to(v, q_xyz.shape)
    t = 2.0 * np.cross(q_xyz, broadcast_v)
    return broadcast_v + q_w * t + np.cross(q_xyz, t)


def recompute_thickness_from_trajectory(
    trajectory: CandidateTrajectoryData,
    global_cells: GlobalSurfaceCellTable,
    config: DepositionKernelConfig,
    *,
    local_to_global_surface_cell_id: np.ndarray,
) -> ThicknessDeltaData:
    """Compatibility wrapper over the canonical Torch exact replay path.

    The historic public name is retained for callers, but it is no longer a
    separate NumPy deposition implementation.
    """

    count = trajectory.step_count
    global_delta = np.zeros(global_cells.cell_count, dtype=np.float32)
    if count == 0:
        return _to_thickness_data(
            global_delta,
            global_cells,
            local_to_global_surface_cell_id,
        )
    if config.gaussian_sigma_factor != 0.0:
        raise ValueError(
            "canonical hard_cone_uniform_v1 does not permit a Gaussian radial profile"
        )
    exact_config = replace(
        CANONICAL_DEPOSITION_MODEL_CONFIG,
        deposition_rate_per_second=config.deposit_rate_per_second,
        cone_half_angle_deg=config.cone_half_angle_deg,
        standard_standoff_m=config.target_standoff,
        allowed_standoff_min_m=config.min_standoff,
        allowed_standoff_max_m=config.max_standoff,
        alignment_threshold=config.min_alignment_cos,
        footprint_radius_min_m=config.min_footprint_radius,
        footprint_radius_max_m=config.max_footprint_radius,
    )
    directions = getattr(trajectory, "actual_spray_axis", None)
    if directions is None:
        directions = quaternion_rotate_wxyz(
            trajectory.tcp_pose_base[:, 3:7],
            np.asarray(SPRAY_AXIS_TCP, dtype=np.float64),
        )
    enabled = getattr(trajectory, "spray_enabled", trajectory.spray_state)
    exact = recompute_thickness_exact(
        surface_positions=global_cells.position_base,
        surface_normals=global_cells.normal_base,
        valid_cell_mask=np.ones(global_cells.cell_count, dtype=bool),
        actual_spray_tcp_position=getattr(
            trajectory,
            "actual_spray_tcp_position",
            trajectory.tcp_pose_base[:, :3],
        ),
        actual_spray_axis=directions,
        spray_enabled=enabled,
        initial_thickness=np.zeros(global_cells.cell_count, dtype=np.float32),
        timestamps=trajectory.timestamps,
        deposition_metadata=exact_config.archive_metadata(),
        config=exact_config,
    )
    global_delta = exact.final_thickness[0].cpu().numpy()
    return _to_thickness_data(
        global_delta,
        global_cells,
        local_to_global_surface_cell_id,
    )


def compare_thickness(
    reference: ThicknessDeltaData,
    comparison: ThicknessDeltaData,
    global_cells: GlobalSurfaceCellTable,
) -> ThicknessErrorMetrics:
    reference_dense = sparse_to_global_dense(reference, global_cells)
    comparison_dense = sparse_to_global_dense(comparison, global_cells)
    error = comparison_dense - reference_dense
    absolute = np.abs(error)
    denominator = np.sum(np.abs(reference_dense))
    return ThicknessErrorMetrics(
        max_abs_error=float(np.max(absolute)) if len(absolute) else 0.0,
        mean_abs_error=float(np.mean(absolute)) if len(absolute) else 0.0,
        rmse=float(np.sqrt(np.mean(error**2))) if len(error) else 0.0,
        relative_l1_error=float(np.sum(absolute) / max(denominator, 1.0e-12)),
    )


def sparse_to_global_dense(
    thickness: ThicknessDeltaData,
    global_cells: GlobalSurfaceCellTable,
) -> np.ndarray:
    dense = np.zeros(global_cells.cell_count, dtype=np.float64)
    index = global_cells.dense_index()
    for cell_id, value in zip(
        thickness.global_surface_cell_id,
        thickness.global_delta_thickness,
    ):
        if int(cell_id) not in index:
            raise ValueError(f"unknown global surface cell id: {cell_id}")
        dense[index[int(cell_id)]] += float(value)
    return dense


def _to_thickness_data(
    global_dense: np.ndarray,
    global_cells: GlobalSurfaceCellTable,
    local_to_global_surface_cell_id: np.ndarray,
) -> ThicknessDeltaData:
    mapping = np.asarray(local_to_global_surface_cell_id, dtype=np.int64)
    global_index = global_cells.dense_index()
    local = np.zeros(mapping.shape, dtype=np.float64)
    valid_local = mapping >= 0
    for local_index in zip(*np.nonzero(valid_local)):
        local[local_index] = global_dense[global_index[int(mapping[local_index])]]
    nonzero = global_dense != 0.0
    return ThicknessDeltaData(
        global_surface_cell_id=global_cells.global_surface_cell_id[nonzero],
        global_delta_thickness=global_dense[nonzero],
        local_dense_region_grid=local,
        local_to_global_surface_cell_id=mapping,
    )
