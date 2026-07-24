"""Offline reachability analysis for archive-backed region tasks.

The implementation deliberately reuses the project's analytic IK/FK and the
canonical TCP/deposition contracts.  It does not launch Isaac and does not
define a second robot or spray model.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np
import torch

from envs.gantry_kinematics import (
    DEFAULT_KINEMATICS,
    joint_positions_to_spray_tcp_pose,
    quat_rotate_wxyz,
    surface_targets_to_joints,
)
from envs.tool_frames import SPRAY_AXIS_TCP
from planning.deposition_contract import (
    CANONICAL_DEPOSITION_MODEL_CONFIG,
    DepositionModelConfig,
)
from planning.diagnostic_spray_path import (
    DEFAULT_DIAGNOSTIC_JOINT_CONTRACT,
    DiagnosticJointContract,
    footprint_radius_at_standard_standoff,
)


INFEASIBLE_SINGLE_SETUP_STATUS = "infeasible_for_single_setup_full_region"
WORKSPACE_SPAN_REASON = "workspace_span_exceeds_runtime_limits"


@dataclass(frozen=True)
class RegionReachabilityResult:
    global_cell_id_grid: np.ndarray
    valid_mask: np.ndarray
    target_mask: np.ndarray
    center_reachable_mask: np.ndarray
    continuous_reachable_mask: np.ndarray
    spray_coverable_mask: np.ndarray
    selected_joint_solution: np.ndarray
    failure_reason: np.ndarray
    joint_margin: np.ndarray
    component_ids: np.ndarray
    metrics: dict[str, object]

    @property
    def feasible_for_required_coverage(self) -> bool:
        return bool(self.metrics["feasible_for_required_coverage"])


def _grid_surface_arrays(task) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grid_ids = np.asarray(task.region.grid["global_cell_id_grid"], dtype=np.int64)
    table_ids = np.asarray(task.part.surface_cells["global_cell_id"], dtype=np.int64)
    table_centers = np.asarray(task.part.surface_cells["cell_center"], dtype=np.float64)
    table_normals = np.asarray(task.part.surface_cells["cell_normal"], dtype=np.float64)
    lookup = {int(cell_id): index for index, cell_id in enumerate(table_ids)}
    try:
        order = np.asarray([lookup[int(cell_id)] for cell_id in grid_ids.reshape(-1)])
    except KeyError as exc:
        raise ValueError(f"region grid references absent global cell {exc.args[0]}") from exc
    shape = grid_ids.shape
    return (
        grid_ids,
        table_centers[order].reshape(*shape, 3),
        table_normals[order].reshape(*shape, 3),
    )


def _normalized_joint_margin(
    joints: np.ndarray,
    contract: DiagnosticJointContract,
) -> np.ndarray:
    runtime_lower = np.asarray(contract.runtime_lower, dtype=np.float64)
    runtime_upper = np.asarray(contract.runtime_upper, dtype=np.float64)
    runtime_span = runtime_upper - runtime_lower
    runtime_margin = np.minimum(
        (joints - runtime_lower) / runtime_span,
        (runtime_upper - joints) / runtime_span,
    )
    signs = np.asarray(contract.design_coordinate_sign, dtype=np.float64)
    design = joints * signs
    design_lower = np.asarray(contract.design_lower, dtype=np.float64)
    design_upper = np.asarray(contract.design_upper, dtype=np.float64)
    design_span = design_upper - design_lower
    design_margin = np.minimum(
        (design - design_lower) / design_span,
        (design_upper - design) / design_span,
    )
    return np.minimum(runtime_margin, design_margin).min(axis=1)


def _component_labels(mask: np.ndarray, joints: np.ndarray, spacing: float) -> tuple[np.ndarray, dict[int, int]]:
    labels = np.full(mask.shape, -1, dtype=np.int32)
    component_sizes: dict[int, int] = {}
    threshold = np.asarray(
        (max(4.0 * spacing, 0.10), max(4.0 * spacing, 0.10), max(4.0 * spacing, 0.10), math.pi / 2.0, math.pi / 2.0),
        dtype=np.float64,
    )
    next_label = 0
    rows, cols = mask.shape
    for row in range(rows):
        for col in range(cols):
            if not mask[row, col] or labels[row, col] >= 0:
                continue
            queue = deque([(row, col)])
            labels[row, col] = next_label
            size = 0
            while queue:
                current_row, current_col = queue.popleft()
                size += 1
                current = joints[current_row, current_col]
                for neighbor_row, neighbor_col in (
                    (current_row - 1, current_col),
                    (current_row + 1, current_col),
                    (current_row, current_col - 1),
                    (current_row, current_col + 1),
                ):
                    if not (0 <= neighbor_row < rows and 0 <= neighbor_col < cols):
                        continue
                    if not mask[neighbor_row, neighbor_col] or labels[neighbor_row, neighbor_col] >= 0:
                        continue
                    delta = np.abs(joints[neighbor_row, neighbor_col] - current)
                    delta[3:] = np.abs((delta[3:] + math.pi) % (2.0 * math.pi) - math.pi)
                    if np.all(delta <= threshold + 1.0e-9):
                        labels[neighbor_row, neighbor_col] = next_label
                        queue.append((neighbor_row, neighbor_col))
            component_sizes[next_label] = size
            next_label += 1
    return labels, component_sizes


def analyze_region_reachability(
    task,
    *,
    required_coverage: float | None = None,
    deposition_config: DepositionModelConfig = CANONICAL_DEPOSITION_MODEL_CONFIG,
    joint_contract: DiagnosticJointContract = DEFAULT_DIAGNOSTIC_JOINT_CONTRACT,
) -> RegionReachabilityResult:
    """Evaluate center, continuous and hard-cone coverability cell by cell."""

    if not 0.0 < deposition_config.standard_standoff_m:
        raise ValueError("standard standoff must be positive")
    required = float(
        task.task_conditions.get("core_coverage_success", 0.95)
        if required_coverage is None
        else required_coverage
    )
    if not 0.0 <= required <= 1.0:
        raise ValueError("required coverage must lie in [0, 1]")
    grid_ids, centers, normals = _grid_surface_arrays(task)
    grid = task.region.grid
    valid = np.asarray(grid["valid_mask"], dtype=bool)
    target = np.asarray(grid["current_target_mask"], dtype=bool) & valid
    flat_centers = centers.reshape(-1, 3)
    flat_normals = normals.reshape(-1, 3)
    normal_norm = np.linalg.norm(flat_normals, axis=1)
    unit_normals = flat_normals / np.maximum(normal_norm[:, None], 1.0e-12)
    preferred = np.broadcast_to(np.asarray(task.surface_u, dtype=np.float64), flat_centers.shape).copy()
    joints = surface_targets_to_joints(
        torch.as_tensor(flat_centers, dtype=torch.float32),
        torch.as_tensor(unit_normals, dtype=torch.float32),
        standoff=deposition_config.standard_standoff_m,
        positions_are="surface",
        kin=DEFAULT_KINEMATICS,
        preferred_tool_y=torch.as_tensor(preferred, dtype=torch.float32),
    ).detach().cpu().numpy().astype(np.float64)
    for joint_index in (3, 4):
        joints[:, joint_index] = np.unwrap(joints[:, joint_index])
    finite = np.isfinite(joints).all(axis=1) & np.isfinite(flat_centers).all(axis=1)
    runtime_lower = np.asarray(joint_contract.runtime_lower, dtype=np.float64)
    runtime_upper = np.asarray(joint_contract.runtime_upper, dtype=np.float64)
    runtime_ok = np.all((joints >= runtime_lower - 1.0e-7) & (joints <= runtime_upper + 1.0e-7), axis=1)
    design = joints * np.asarray(joint_contract.design_coordinate_sign, dtype=np.float64)
    design_ok = np.all(
        (design >= np.asarray(joint_contract.design_lower) - 1.0e-7)
        & (design <= np.asarray(joint_contract.design_upper) + 1.0e-7),
        axis=1,
    )
    fk_tcp_t, fk_quat_t = joint_positions_to_spray_tcp_pose(torch.as_tensor(joints, dtype=torch.float32))
    fk_axis_t = torch.nn.functional.normalize(quat_rotate_wxyz(fk_quat_t, SPRAY_AXIS_TCP), dim=1)
    expected_tcp = flat_centers - deposition_config.standard_standoff_m * unit_normals
    position_error = np.linalg.norm(fk_tcp_t.detach().cpu().numpy() - expected_tcp, axis=1)
    alignment = np.sum(fk_axis_t.detach().cpu().numpy() * unit_normals, axis=1)
    axis_error = np.degrees(np.arccos(np.clip(alignment, -1.0, 1.0)))
    fk_ok = (position_error < 0.001) & (axis_error < 0.5)
    flat_valid = valid.reshape(-1)
    center_reachable = flat_valid & finite & runtime_ok & design_ok & fk_ok
    reasons = np.full(len(joints), "reachable", dtype="U48")
    reasons[~flat_valid] = "invalid_region_cell"
    reasons[flat_valid & ~finite] = "non_finite_ik"
    reasons[flat_valid & finite & ~runtime_ok] = "runtime_joint_limit"
    reasons[flat_valid & finite & runtime_ok & ~design_ok] = "design_joint_limit"
    reasons[flat_valid & finite & runtime_ok & design_ok & ~fk_ok] = "fk_validation"
    margin = _normalized_joint_margin(joints, joint_contract)
    margin[~center_reachable] = np.minimum(margin[~center_reachable], 0.0)
    joint_grid = joints.reshape(*valid.shape, 5)
    spacing = max(float(task.grid_spacing_u), float(task.grid_spacing_v))
    component_ids, component_sizes = _component_labels(center_reachable.reshape(valid.shape), joint_grid, spacing)
    if component_sizes:
        largest_component = max(component_sizes, key=lambda key: (component_sizes[key], -key))
        continuous = component_ids == largest_component
        largest_size = component_sizes[largest_component]
    else:
        largest_component = -1
        continuous = np.zeros_like(valid)
        largest_size = 0

    radius = footprint_radius_at_standard_standoff(deposition_config)
    coverable = np.zeros(len(joints), dtype=bool)
    candidate_indices = np.flatnonzero(center_reachable)
    target_indices = np.flatnonzero(target.reshape(-1))
    if len(candidate_indices) and len(target_indices):
        candidate_centers = flat_centers[candidate_indices]
        candidate_axes = unit_normals[candidate_indices]
        for start in range(0, len(target_indices), 256):
            chunk = target_indices[start : start + 256]
            displacement = flat_centers[chunk, None, :] - candidate_centers[None, :, :]
            axial = np.sum(displacement * candidate_axes[None, :, :], axis=2)
            radial = np.linalg.norm(displacement - axial[:, :, None] * candidate_axes[None, :, :], axis=2)
            normal_alignment = unit_normals[chunk] @ candidate_axes.T
            geometrically_hit = (
                (np.abs(axial) <= 1.0e-6)
                & (radial <= radius + 1.0e-9)
                & (normal_alignment >= deposition_config.alignment_threshold - 1.0e-7)
            )
            coverable[chunk] = np.any(geometrically_hit, axis=1)
    center_target = center_reachable & target.reshape(-1)
    continuous_target = continuous.reshape(-1) & target.reshape(-1)
    coverable_target = coverable & target.reshape(-1)
    target_count = int(np.count_nonzero(target))
    center_ratio = float(np.count_nonzero(center_target) / target_count)
    continuous_ratio = float(np.count_nonzero(continuous_target) / target_count)
    coverable_ratio = float(np.count_nonzero(coverable_target) / target_count)
    failure_counts = Counter(str(value) for value in reasons[target.reshape(-1)])
    infeasible = coverable_ratio + 1.0e-12 < required
    metrics: dict[str, object] = {
        "status": INFEASIBLE_SINGLE_SETUP_STATUS if infeasible else "reachability_precheck_pass",
        "reason": WORKSPACE_SPAN_REASON if infeasible else "",
        "part_id": task.part_id,
        "region_id": task.region_id,
        "target_cell_count": target_count,
        "center_reachable_count": int(np.count_nonzero(center_target)),
        "center_reachable_ratio": center_ratio,
        "continuous_reachable_count": int(np.count_nonzero(continuous_target)),
        "continuous_reachable_ratio": continuous_ratio,
        "largest_component_id": int(largest_component),
        "largest_component_size": int(largest_size),
        "largest_component_ratio": continuous_ratio,
        "spray_coverable_count": int(np.count_nonzero(coverable_target)),
        "spray_coverable_upper_bound": coverable_ratio,
        "required_coverage": required,
        "feasible_for_required_coverage": not infeasible,
        "footprint_radius_m": radius,
        "failure_reason_counts": dict(sorted(failure_counts.items())),
        "unreachable_global_cell_ids": grid_ids.reshape(-1)[target.reshape(-1) & ~coverable].tolist(),
    }
    return RegionReachabilityResult(
        global_cell_id_grid=grid_ids.copy(),
        valid_mask=valid.copy(),
        target_mask=target.copy(),
        center_reachable_mask=center_reachable.reshape(valid.shape),
        continuous_reachable_mask=continuous,
        spray_coverable_mask=coverable.reshape(valid.shape),
        selected_joint_solution=joint_grid.astype(np.float32),
        failure_reason=reasons.reshape(valid.shape),
        joint_margin=margin.reshape(valid.shape).astype(np.float32),
        component_ids=component_ids,
        metrics=metrics,
    )


def maximal_true_rectangle(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Return inclusive ``row_min,row_max,col_min,col_max`` for the largest rectangle."""

    values = np.asarray(mask, dtype=bool)
    if values.ndim != 2:
        raise ValueError("rectangle mask must be two-dimensional")
    rows, cols = values.shape
    heights = np.zeros(cols, dtype=np.int32)
    best = (0, -1, 0, -1)
    best_area = 0
    for row in range(rows):
        heights = np.where(values[row], heights + 1, 0)
        stack: list[int] = []
        for col in range(cols + 1):
            height = 0 if col == cols else int(heights[col])
            while stack and int(heights[stack[-1]]) > height:
                top = stack.pop()
                rectangle_height = int(heights[top])
                left = stack[-1] + 1 if stack else 0
                right = col - 1
                area = rectangle_height * (right - left + 1)
                candidate = (row - rectangle_height + 1, row, left, right)
                if area > best_area or (area == best_area and candidate < best):
                    best_area = area
                    best = candidate
            stack.append(col)
    if best_area == 0:
        raise ValueError("no reachable rectangle exists")
    return best


def select_reachable_subregion(
    task,
    analysis: RegionReachabilityResult,
    *,
    deposition_config: DepositionModelConfig = CANONICAL_DEPOSITION_MODEL_CONFIG,
) -> dict[str, object]:
    """Choose a deterministic, margin-trimmed rectangle in the largest component."""

    radius = footprint_radius_at_standard_standoff(deposition_config)
    half_diagonal = 0.5 * math.hypot(float(task.grid_spacing_u), float(task.grid_spacing_v))
    minimum_span = min(
        np.asarray(DEFAULT_DIAGNOSTIC_JOINT_CONTRACT.runtime_upper)[:3]
        - np.asarray(DEFAULT_DIAGNOSTIC_JOINT_CONTRACT.runtime_lower)[:3]
    )
    minimum_margin = min(0.20, (radius + half_diagonal) / float(minimum_span))
    eligible = analysis.continuous_reachable_mask & (analysis.joint_margin >= minimum_margin)
    row_min, row_max, col_min, col_max = maximal_true_rectangle(eligible)
    target = np.zeros_like(eligible)
    target[row_min : row_max + 1, col_min : col_max + 1] = True
    if min(row_max - row_min + 1, col_max - col_min + 1) < 3:
        raise ValueError("reachable rectangle cannot support multiple spray lanes")
    seam_distance = radius + half_diagonal
    centers = _grid_surface_arrays(task)[1]
    target_centers = centers[target]
    distance = np.linalg.norm(centers.reshape(-1, 1, 3) - target_centers.reshape(1, -1, 3), axis=2)
    seam = (np.min(distance, axis=1).reshape(target.shape) <= seam_distance + 1.0e-9) & ~target
    target_ids = analysis.global_cell_id_grid[target]
    coverable_ratio = float(np.mean(analysis.spray_coverable_mask[target]))
    return {
        "target_mask": target,
        "artificial_seam_buffer_mask": seam,
        "allowed_deposition_mask": target | seam,
        "row_range": (row_min, row_max),
        "column_range": (col_min, col_max),
        "selected_global_cell_ids": target_ids.copy(),
        "minimum_normalized_joint_margin": float(np.min(analysis.joint_margin[target])),
        "selection_margin_threshold": float(minimum_margin),
        "seam_buffer_width_m": float(seam_distance),
        "direct_reachable_ratio": float(np.mean(analysis.center_reachable_mask[target])),
        "spray_coverable_upper_bound": coverable_ratio,
        "physical_extent_u_m": float((row_max - row_min + 1) * task.grid_spacing_u),
        "physical_extent_v_m": float((col_max - col_min + 1) * task.grid_spacing_v),
    }


def reachability_metrics_jsonable(result: RegionReachabilityResult) -> Mapping[str, object]:
    return dict(result.metrics)


def _boundary_row(
    cell_ids: np.ndarray,
    centers_by_id: Mapping[int, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    ids = np.asarray(cell_ids, dtype=np.int64).reshape(-1)
    points = np.asarray([centers_by_id[int(cell_id)] for cell_id in ids], dtype=np.float64)
    arc = np.zeros(len(ids), dtype=np.float64)
    if len(ids) > 1:
        arc[1:] = np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))
    return ids, arc


def build_reachable_region_payload(
    task,
    analysis: RegionReachabilityResult,
    selection: Mapping[str, object],
    *,
    region_id: str = "region_m6_reachable_001",
) -> dict[str, object]:
    """Build Writer-ready arrays without changing the part surface table."""

    target = np.asarray(selection["target_mask"], dtype=bool)
    seam = np.asarray(selection["artificial_seam_buffer_mask"], dtype=bool)
    original_grid = task.region.grid
    mapping = np.asarray(original_grid["global_cell_id_grid"], dtype=np.int64).copy()
    valid = np.asarray(original_grid["valid_mask"], dtype=bool).copy()
    forbidden = np.asarray(original_grid["hard_forbidden_mask"], dtype=bool).copy()
    seam &= valid & ~forbidden & ~target
    neighbor = seam.copy()
    rows, cols = target.shape
    row_min, row_max = selection["row_range"]
    col_min, col_max = selection["column_range"]
    local_boundary_distance = np.zeros(target.shape, dtype=np.float64)
    for row in range(row_min, row_max + 1):
        for col in range(col_min, col_max + 1):
            local_boundary_distance[row, col] = min(
                (row - row_min + 0.5) * float(task.grid_spacing_u),
                (row_max - row + 0.5) * float(task.grid_spacing_u),
                (col - col_min + 0.5) * float(task.grid_spacing_v),
                (col_max - col + 0.5) * float(task.grid_spacing_v),
            )
    grid = {
        "global_cell_id_grid": mapping,
        "valid_mask": valid,
        "current_target_mask": target,
        "neighbor_region_mask": neighbor,
        "hard_forbidden_mask": forbidden,
        "artificial_seam_mask": seam,
        "height_grid": np.asarray(original_grid["height_grid"]).copy(),
        "normal_grid": np.asarray(original_grid["normal_grid"]).copy(),
        "curvature_grid": np.asarray(original_grid["curvature_grid"]).copy(),
        "boundary_distance_grid": local_boundary_distance,
        "reachability_grid": analysis.center_reachable_mask.astype(np.float64),
    }
    original_cells = task.region.cells
    cells = {name: np.asarray(value).copy() for name, value in original_cells.items()}
    cell_ids = np.asarray(cells["global_cell_ids"], dtype=np.int64)
    id_to_grid = {int(mapping[row, col]): (row, col) for row in range(rows) for col in range(cols)}
    cells["boundary_distance"] = np.asarray(
        [local_boundary_distance[id_to_grid[int(cell_id)]] for cell_id in cell_ids],
        dtype=np.float64,
    )
    cells["neighbor_region_id_per_cell"] = np.asarray(
        ["region_001" if neighbor[id_to_grid[int(cell_id)]] else "" for cell_id in cell_ids],
        dtype="U32",
    )

    table_ids = np.asarray(task.part.surface_cells["global_cell_id"], dtype=np.int64)
    table_centers = np.asarray(task.part.surface_cells["cell_center"], dtype=np.float64)
    centers_by_id = {int(cell_id): table_centers[index] for index, cell_id in enumerate(table_ids)}
    perimeter = np.asarray(
        [mapping[0, col] for col in range(cols)]
        + [mapping[row, cols - 1] for row in range(1, rows)]
        + [mapping[rows - 1, col] for col in range(cols - 2, -1, -1)]
        + [mapping[row, 0] for row in range(rows - 2, 0, -1)],
        dtype=np.int64,
    )
    descriptors: list[tuple[str, str, str, np.ndarray]] = [
        ("physical_outer", "outer_boundary", "", perimeter)
    ]
    if row_min > 0:
        descriptors.append(("seam_u_min", "artificial_seam", "region_001", mapping[row_min, col_min : col_max + 1]))
    if row_max < rows - 1:
        descriptors.append(("seam_u_max", "artificial_seam", "region_001", mapping[row_max, col_min : col_max + 1]))
    if col_min > 0:
        descriptors.append(("seam_v_min", "artificial_seam", "region_001", mapping[row_min : row_max + 1, col_min]))
    if col_max < cols - 1:
        descriptors.append(("seam_v_max", "artificial_seam", "region_001", mapping[row_min : row_max + 1, col_max]))
    boundary_rows = [_boundary_row(item[3], centers_by_id) for item in descriptors]
    width = max(len(item[0]) for item in boundary_rows)
    boundary_ids = np.full((len(descriptors), width), -1, dtype=np.int64)
    arc = np.zeros((len(descriptors), width), dtype=np.float64)
    inward = np.zeros((len(descriptors), width), dtype=np.float64)
    for index, (ids, distances) in enumerate(boundary_rows):
        boundary_ids[index, : len(ids)] = ids
        arc[index, : len(ids)] = distances
    boundaries = {
        "boundary_id": np.asarray([item[0] for item in descriptors], dtype="U32"),
        "boundary_type": np.asarray([item[1] for item in descriptors], dtype="U32"),
        "global_cell_ids": boundary_ids,
        "arc_length_s": arc,
        "inward_distance": inward,
        "neighbor_region_id": np.asarray([item[2] for item in descriptors], dtype="U32"),
    }
    manifest_metadata = {
        "task_scope": "reachable_subregion_baseline",
        "full_part_coverage": False,
        "single_setup_full_part_feasible": False,
        "source_region_id": "region_001",
        "construction_reason": "reachability_aware_region_task",
        "allowed_deposition_semantics": "target_or_artificial_seam_buffer_or_permitted_neighbor",
        "selected_row_range": list(selection["row_range"]),
        "selected_column_range": list(selection["column_range"]),
        "selected_target_cell_count": int(np.count_nonzero(target)),
        "direct_center_reachable_ratio": float(selection["direct_reachable_ratio"]),
        "spray_coverable_upper_bound": float(selection["spray_coverable_upper_bound"]),
        "minimum_normalized_joint_margin": float(selection["minimum_normalized_joint_margin"]),
        "seam_buffer_width_m": float(selection["seam_buffer_width_m"]),
    }
    return {
        "part_id": task.part_id,
        "region_id": region_id,
        "atom_ids": ("stable_rectangular_board_reachable_subregion",),
        "base_type": task.region.manifest["base_type"],
        "modifiers": ("reachability_aware",),
        "neighbor_region_ids": ("region_001",),
        "region_frame": dict(task.region.manifest["region_frame"]),
        "cells": cells,
        "grid": grid,
        "boundaries": boundaries,
        "entry_exit": task.region.entry_exit,
        "task_conditions": dict(task.task_conditions),
        "grid_spacing_u": float(task.grid_spacing_u),
        "grid_spacing_v": float(task.grid_spacing_v),
        "grid_schema_version": int(task.region.manifest["grid_schema_version"]),
        "manifest_metadata": manifest_metadata,
    }
