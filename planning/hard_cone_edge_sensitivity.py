"""Offline evidence helpers for Gate M6.2R hard-cone edge sensitivity.

The canonical Torch deposition kernel remains the only source of thickness
values.  The NumPy geometry below is diagnostic only: it exposes the signed
hard-cone margin that explains discrete cell inclusion changes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np

from planning.deposition_contract import (
    CANONICAL_DEPOSITION_MODEL_CONFIG,
    DepositionModelConfig,
)
from planning.deposition_kernel import ExactDepositionReplayResult, recompute_thickness_exact


@dataclass(frozen=True)
class ReplayPair:
    expected: ExactDepositionReplayResult
    runtime: ExactDepositionReplayResult


def recompute_expected_runtime_pair(
    *,
    surface_positions: np.ndarray,
    surface_normals: np.ndarray,
    allowed_mask: np.ndarray,
    expected_tcp: np.ndarray,
    runtime_tcp: np.ndarray,
    expected_axis: np.ndarray,
    runtime_axis: np.ndarray,
    spray_enabled: np.ndarray,
    step_dt: np.ndarray,
    initial_thickness: np.ndarray,
    config: DepositionModelConfig = CANONICAL_DEPOSITION_MODEL_CONFIG,
) -> ReplayPair:
    """Recompute both maps with the same authoritative sequential Torch path."""

    common = {
        "surface_positions": surface_positions,
        "surface_normals": surface_normals,
        "valid_cell_mask": allowed_mask,
        "spray_enabled": spray_enabled,
        "initial_thickness": initial_thickness,
        "step_dt": step_dt,
        "deposition_metadata": config.archive_metadata(),
        "device": "cpu",
        "config": config,
    }
    expected = recompute_thickness_exact(
        actual_spray_tcp_position=expected_tcp,
        actual_spray_axis=expected_axis,
        **common,
    )
    runtime = recompute_thickness_exact(
        actual_spray_tcp_position=runtime_tcp,
        actual_spray_axis=runtime_axis,
        **common,
    )
    return ReplayPair(expected=expected, runtime=runtime)


def hard_cone_geometry(
    *,
    cell_position: np.ndarray,
    cell_normal: np.ndarray,
    tcp_position: np.ndarray,
    spray_axis: np.ndarray,
    config: DepositionModelConfig = CANONICAL_DEPOSITION_MODEL_CONFIG,
) -> dict[str, object]:
    """Return diagnostic geometry with signed margin: negative is inside."""

    cell = np.asarray(cell_position, dtype=np.float64)
    normal = np.asarray(cell_normal, dtype=np.float64)
    tcp = np.asarray(tcp_position, dtype=np.float64)
    axis = np.asarray(spray_axis, dtype=np.float64)
    axis /= max(float(np.linalg.norm(axis)), 1.0e-15)
    normal /= max(float(np.linalg.norm(normal)), 1.0e-15)
    to_cell = cell - tcp
    axial = float(np.dot(to_cell, axis))
    radial_vector = to_cell - axial * axis
    radial = float(np.linalg.norm(radial_vector))
    unclamped_radius = axial * math.tan(math.radians(config.cone_half_angle_deg))
    radius = float(
        np.clip(
            unclamped_radius,
            config.footprint_radius_min_m,
            config.footprint_radius_max_m,
        )
    )
    alignment = float(np.clip(np.dot(normal, axis), 0.0, 1.0))
    cone_inside = radial <= radius
    process_valid = (
        axial >= config.allowed_standoff_min_m
        and axial <= config.allowed_standoff_max_m
        and alignment >= config.alignment_threshold
    )
    return {
        "axial_distance_m": axial,
        "radial_distance_m": radial,
        "effective_radius_m": radius,
        "unclamped_radius_m": float(unclamped_radius),
        "signed_cone_margin_m": radial - radius,
        "alignment": alignment,
        "cone_inside": bool(cone_inside),
        "process_valid": bool(process_valid),
        "geometry_included": bool(cone_inside and process_valid),
        "radial_vector": radial_vector,
        "axis": axis,
        "normal": normal,
    }


def derived_edge_band(
    *,
    expected_geometry: Mapping[str, object],
    runtime_geometry: Mapping[str, object],
    expected_tcp: np.ndarray,
    runtime_tcp: np.ndarray,
    cell_position: np.ndarray,
    cell_position_kernel: np.ndarray | None = None,
) -> dict[str, float]:
    """Derive a per-cell edge band from measured perturbations and ULPs.

    The measured signed-margin change captures translation, axis rotation and
    radius changes exactly for this cell.  Separate components are retained as
    audit evidence; no user-selected spatial tolerance is introduced.
    """

    exp_axis = np.asarray(expected_geometry["axis"], dtype=np.float64)
    delta_tcp = np.asarray(runtime_tcp, dtype=np.float64) - np.asarray(
        expected_tcp, dtype=np.float64
    )
    axial_component = float(np.dot(delta_tcp, exp_axis))
    lateral_component = float(np.linalg.norm(delta_tcp - axial_component * exp_axis))
    radius_change = abs(
        float(runtime_geometry["effective_radius_m"])
        - float(expected_geometry["effective_radius_m"])
    )
    margin_change = abs(
        float(runtime_geometry["signed_cone_margin_m"])
        - float(expected_geometry["signed_cone_margin_m"])
    )
    kernel_cell = (
        np.asarray(cell_position, dtype=np.float32).astype(np.float64)
        if cell_position_kernel is None
        else np.asarray(cell_position_kernel, dtype=np.float64)
    )
    center_precision = float(
        np.linalg.norm(np.asarray(cell_position, dtype=np.float64) - kernel_cell)
    )
    scale = max(
        abs(float(expected_geometry["radial_distance_m"])),
        abs(float(runtime_geometry["radial_distance_m"])),
        abs(float(expected_geometry["effective_radius_m"])),
        abs(float(runtime_geometry["effective_radius_m"])),
        1.0e-3,
    )
    float32_ulp = float(np.spacing(np.float32(scale)))
    float32_tolerance = 8.0 * abs(float32_ulp)
    pose_radius_bound = lateral_component + abs(axial_component) + radius_change
    spatial_band = max(margin_change, pose_radius_bound) + center_precision + float32_tolerance
    return {
        "tcp_position_delta_m": float(np.linalg.norm(delta_tcp)),
        "tcp_axial_component_m": axial_component,
        "tcp_lateral_component_m": lateral_component,
        "effective_radius_change_m": radius_change,
        "measured_signed_margin_change_m": margin_change,
        "cell_center_precision_m": center_precision,
        "float32_ulp_m": float32_ulp,
        "float32_tolerance_m": float32_tolerance,
        "edge_band_m": float(spatial_band),
    }


def classify_edge_ambiguity(
    *,
    expected_geometry: Mapping[str, object],
    runtime_geometry: Mapping[str, object],
    band: Mapping[str, float],
) -> bool:
    """Only a hard-cone inclusion switch inside its derived band is ambiguous."""

    inclusion_changed = bool(expected_geometry["cone_inside"]) != bool(
        runtime_geometry["cone_inside"]
    )
    process_valid = bool(expected_geometry["process_valid"]) and bool(
        runtime_geometry["process_valid"]
    )
    closest_margin = min(
        abs(float(expected_geometry["signed_cone_margin_m"])),
        abs(float(runtime_geometry["signed_cone_margin_m"])),
    )
    return bool(
        inclusion_changed
        and process_valid
        and closest_margin <= float(band["edge_band_m"])
    )


def integer_step_multiple(
    difference: float,
    canonical_step_delta: float,
    *,
    ulps: int = 8,
) -> tuple[bool, int, float]:
    """Test whether a difference is an integer number of canonical increments."""

    if canonical_step_delta <= 0.0:
        raise ValueError("canonical_step_delta must be positive")
    ratio = float(difference) / float(canonical_step_delta)
    nearest = int(np.rint(ratio))
    tolerance = ulps * abs(float(np.spacing(np.float32(canonical_step_delta))))
    residual = float(difference) - nearest * float(canonical_step_delta)
    return abs(residual) <= tolerance, nearest, residual


def classify_edge_difference(
    *,
    expected_delta: float,
    runtime_delta: float,
    strict_edge_ambiguous: bool,
    cell_index: int,
    edge_ambiguous_cells: set[int],
    inclusion_state_equal: bool,
    canonical_step_delta: float,
) -> dict[str, object]:
    """Classify exact delta differences without hiding float32 residues."""

    difference = float(runtime_delta) - float(expected_delta)
    delta_scale = max(
        abs(float(expected_delta)),
        abs(float(runtime_delta)),
        float(canonical_step_delta),
    )
    tolerance = 8.0 * abs(float(np.spacing(np.float32(delta_scale))))
    causal_residue = (
        not strict_edge_ambiguous
        and int(cell_index) in edge_ambiguous_cells
        and inclusion_state_equal
        and abs(difference) <= tolerance
    )
    explained = bool(strict_edge_ambiguous or causal_residue)
    return {
        "delta_float32_ulp_tolerance": tolerance,
        "edge_causal_float32_residue": causal_residue,
        "edge_explained": explained,
        "difference_classification": (
            "hard_cone_inclusion_switch"
            if strict_edge_ambiguous
            else "edge_causal_float32_accumulation_residue"
            if causal_residue
            else "unexplained_internal_difference"
        ),
    }


def request_without_effective_indices(
    spray_request: np.ndarray,
    spray_effective: np.ndarray,
) -> np.ndarray:
    request = np.asarray(spray_request, dtype=bool).reshape(-1)
    effective = np.asarray(spray_effective, dtype=bool).reshape(-1)
    if request.shape != effective.shape:
        raise ValueError("spray request/effective sequences disagree")
    return np.flatnonzero(request & ~effective)


def lane_endpoint_kind(step: int, lane_steps: np.ndarray) -> str:
    indices = np.asarray(lane_steps, dtype=np.int64).reshape(-1)
    if not len(indices):
        raise ValueError("lane has no steps")
    if int(step) == int(indices[0]):
        return "start"
    if int(step) == int(indices[-1]):
        return "end"
    return "interior"


def stable_cell_metrics(
    expected: np.ndarray,
    runtime: np.ndarray,
    stable_mask: np.ndarray,
) -> dict[str, object]:
    expected_values = np.asarray(expected, dtype=np.float32).reshape(-1)
    runtime_values = np.asarray(runtime, dtype=np.float32).reshape(-1)
    mask = np.asarray(stable_mask, dtype=bool).reshape(-1)
    if expected_values.shape != runtime_values.shape or mask.shape != expected_values.shape:
        raise ValueError("stable-cell arrays and mask disagree")
    difference = runtime_values[mask].astype(np.float64) - expected_values[mask].astype(
        np.float64
    )
    expected_affected = expected_values[mask] > 0.0
    runtime_affected = runtime_values[mask] > 0.0
    return {
        "stable_cell_count": int(np.count_nonzero(mask)),
        "map_rmse": float(np.sqrt(np.mean(difference**2))) if len(difference) else 0.0,
        "map_max_abs_difference": float(np.max(np.abs(difference))) if len(difference) else 0.0,
        "mean_difference": float(np.mean(difference)) if len(difference) else 0.0,
        "total_difference": float(np.sum(difference, dtype=np.float64)),
        "affected_set_equal": bool(np.array_equal(expected_affected, runtime_affected)),
        "affected_set_difference_count": int(np.count_nonzero(expected_affected != runtime_affected)),
    }


def resolution_recommendation(checks: Mapping[str, bool]) -> dict[str, object]:
    required = (
        "runtime_geometry_pass",
        "runtime_quality_pass",
        "online_offline_exact_pass",
        "aggregate_difference_pass",
        "affected_jaccard_pass",
        "quality_class_unchanged",
        "all_differences_edge_explained",
        "stable_cells_strict_pass",
        "forbidden_invalid_outside_zero",
        "recomputations_match_archives",
        "ineffective_steps_explained",
    )
    missing = [name for name in required if not bool(checks.get(name, False))]
    resolved = not missing
    return {
        "m62_original_gate_result": "fail_raw_rmse",
        "m62_resolution_status": (
            "resolved_edge_discretization" if resolved else "unresolved"
        ),
        "recommendation": "allow_m63a" if resolved else "do_not_allow_m63a",
        "required_checks": {name: bool(checks.get(name, False)) for name in required},
        "failed_resolution_checks": missing,
        "raw_rmse_threshold_changed": False,
    }
