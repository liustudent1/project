"""Pure contracts and metrics for the M5.3 actuated straight-line diagnostic."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Callable, Mapping

import numpy as np

from envs.tool_frames import TCP_FRAME_CONTRACT_HASH
from planning.deposition_contract import DEPOSITION_MODEL_CONTRACT_HASH


ACTUATED_ARTIFACT_KIND = "diagnostic_actuated_straight_line"
M53_EXPECTED_STEPS = 444
M53_EXPECTED_SPRAY_STEPS = 260


def array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def plan_array_hashes(plan) -> dict[str, str]:
    hashes = {
        "absolute_joint_targets_sha256": array_sha256(plan.absolute_joint_targets),
        "timestamps_sha256": array_sha256(plan.timestamps),
        "step_dt_sha256": array_sha256(plan.step_dt),
        "diagnostic_phase_sha256": array_sha256(plan.diagnostic_phase),
        "spray_request_sha256": array_sha256(plan.spray_request),
    }
    combined = hashlib.sha256()
    for name in sorted(hashes):
        combined.update(name.encode("ascii"))
        combined.update(hashes[name].encode("ascii"))
    hashes["combined_plan_arrays_sha256"] = combined.hexdigest()
    return hashes


def validate_m53_plan(plan, task, *, expected_hashes: Mapping[str, str] | None = None) -> dict[str, str]:
    if len(plan.absolute_joint_targets) != M53_EXPECTED_STEPS:
        raise ValueError(f"M5.3 requires {M53_EXPECTED_STEPS} plan steps")
    if int(np.count_nonzero(plan.spray_request)) != M53_EXPECTED_SPRAY_STEPS:
        raise ValueError(f"M5.3 requires {M53_EXPECTED_SPRAY_STEPS} planned spray steps")
    if plan.metadata.get("tcp_frame_contract_hash") != TCP_FRAME_CONTRACT_HASH:
        raise ValueError("M5.3 TCP contract mismatch")
    if plan.metadata.get("deposition_model_contract_hash") != DEPOSITION_MODEL_CONTRACT_HASH:
        raise ValueError("M5.3 deposition contract mismatch")
    if plan.metadata.get("region_archive_hash") != task.region_archive_hash:
        raise ValueError("M5.3 RegionTask archive hash mismatch")
    if plan.selected_entry != task.entry_id or plan.selected_exit not in task.exit_ids:
        raise ValueError("M5.3 entry/exit mismatch")
    if not np.all(plan.step_dt == plan.step_dt[0]) or not math.isclose(
        float(plan.step_dt[0]),
        float(plan.metadata["control_dt_s"]),
        rel_tol=0.0,
        abs_tol=1.0e-9,
    ):
        raise ValueError("M5.3 control dt mismatch")
    hashes = plan_array_hashes(plan)
    if expected_hashes is not None:
        for name, expected in expected_hashes.items():
            if name in hashes and hashes[name] != expected:
                raise ValueError(f"M5.3 plan array hash mismatch: {name}")
    return hashes


def requested_spray_sequences(plan, mode: str) -> tuple[np.ndarray, np.ndarray]:
    planned = np.asarray(plan.spray_request, dtype=bool).copy()
    if mode == "dry_run":
        actual = np.zeros_like(planned)
    elif mode == "spray_run":
        actual = planned.copy()
    else:
        raise ValueError("mode must be dry_run or spray_run")
    return planned, actual


def actuated_artifact_metadata(plan_hashes: Mapping[str, str], *, mode: str) -> dict[str, object]:
    return {
        "artifact_kind": ACTUATED_ARTIFACT_KIND,
        "execution_mode": mode,
        "full_region_candidate": False,
        "eligible_for_global_planning": False,
        "eligible_for_physical_replay": False,
        "plan_array_hashes": dict(plan_hashes),
        "tracking_error_semantics": "command_t_vs_post_step_actual_t",
        "lagged_error_semantics": "command_t_minus_1_vs_post_step_actual_t_diagnostic_only",
        "deposition_updates_per_control_step": 1,
    }


def execute_actuated_control_step(env, action, capture_post_step: Callable[[object], object]):
    """Use the environment's normal action/actuator step, then capture state."""

    step_result = env.step(action)
    captured = capture_post_step(env)
    return step_result, captured


@dataclass
class DepositionUpdateCounter:
    total_updates: int = 0
    updates_per_step: list[int] = field(default_factory=list)
    _step_start: int = 0

    def begin_control_step(self) -> None:
        self._step_start = self.total_updates

    def record_update(self) -> None:
        self.total_updates += 1

    def end_control_step(self) -> int:
        count = self.total_updates - self._step_start
        self.updates_per_step.append(count)
        if count != 1:
            raise RuntimeError(
                f"deposition update count must be one per control step, got {count}"
            )
        return count


def _masked_rows(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    result = np.asarray(values)[np.asarray(mask, dtype=bool)]
    if not len(result):
        raise ValueError("metric mask selects no samples")
    return result


def joint_tracking_metrics(
    command: np.ndarray,
    actual: np.ndarray,
    velocity: np.ndarray,
    mask: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> list[dict[str, object]]:
    command_values = _masked_rows(command, mask)
    actual_values = _masked_rows(actual, mask)
    velocity_values = _masked_rows(velocity, mask)
    error = actual_values - command_values
    result: list[dict[str, object]] = []
    for joint in range(command_values.shape[1]):
        series = error[:, joint]
        nonzero = series[np.abs(series) > 1.0e-6]
        sign_changes = int(
            np.count_nonzero(np.diff(np.sign(nonzero)) != 0)
        ) if len(nonzero) > 1 else 0
        command_delta = np.diff(command_values[:, joint])
        actual_delta = np.diff(actual_values[:, joint])
        moving = np.abs(command_delta) > 1.0e-6
        reversals = int(
            np.count_nonzero(
                moving & (actual_delta * command_delta < -1.0e-10)
            )
        )
        result.append(
            {
                "rmse": float(np.sqrt(np.mean(series.astype(np.float64) ** 2))),
                "max_abs_error": float(np.max(np.abs(series))),
                "mean_error": float(np.mean(series)),
                "final_error": float(series[-1]),
                "velocity_abs_max": float(np.max(np.abs(velocity_values[:, joint]))),
                "limit_violation": bool(
                    np.any(actual_values[:, joint] < lower[joint])
                    or np.any(actual_values[:, joint] > upper[joint])
                ),
                "tracking_error_sign_changes": sign_changes,
                "oscillation_detected": sign_changes > max(4, len(series) // 10),
                "direction_reversal_count": reversals,
            }
        )
    return result


def position_error_metrics(expected: np.ndarray, actual: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    delta = _masked_rows(actual - expected, mask)
    norm = np.linalg.norm(delta, axis=1)
    return {
        "rmse_m": float(np.sqrt(np.mean(norm.astype(np.float64) ** 2))),
        "max_m": float(np.max(norm)),
        "mean_m": float(np.mean(norm)),
        "final_m": float(norm[-1]),
    }


def tracking_report(
    *,
    plan,
    actual_joint: np.ndarray,
    actual_velocity: np.ndarray,
    actual_tcp: np.ndarray,
    actual_axis: np.ndarray,
    joint_lower: np.ndarray,
    joint_upper: np.ndarray,
) -> dict[str, object]:
    count = len(plan.timestamps)
    all_mask = np.ones(count, dtype=bool)
    spray_mask = plan.diagnostic_phase == "spray_line"
    spray_indices = np.flatnonzero(spray_mask)
    interior_mask = np.zeros(count, dtype=bool)
    interior_mask[spray_indices[5:-5]] = True
    phase_masks = {
        phase: plan.diagnostic_phase == phase
        for phase in dict.fromkeys(plan.diagnostic_phase.tolist())
    }
    report: dict[str, object] = {
        "error_semantics": "command_t_vs_post_step_actual_t",
        "full_joint": joint_tracking_metrics(
            plan.absolute_joint_targets,
            actual_joint,
            actual_velocity,
            all_mask,
            joint_lower,
            joint_upper,
        ),
        "spray_line_joint": joint_tracking_metrics(
            plan.absolute_joint_targets,
            actual_joint,
            actual_velocity,
            spray_mask,
            joint_lower,
            joint_upper,
        ),
        "spray_line_interior_joint": joint_tracking_metrics(
            plan.absolute_joint_targets,
            actual_joint,
            actual_velocity,
            interior_mask,
            joint_lower,
            joint_upper,
        ),
        "full_tcp": position_error_metrics(
            plan.expected_tcp_positions, actual_tcp, all_mask
        ),
        "spray_line_tcp": position_error_metrics(
            plan.expected_tcp_positions, actual_tcp, spray_mask
        ),
        "spray_line_interior_tcp": position_error_metrics(
            plan.expected_tcp_positions, actual_tcp, interior_mask
        ),
        "phase": {},
    }
    for phase, mask in phase_masks.items():
        report["phase"][phase] = {
            "joint": joint_tracking_metrics(
                plan.absolute_joint_targets,
                actual_joint,
                actual_velocity,
                mask,
                joint_lower,
                joint_upper,
            ),
            "tcp": position_error_metrics(plan.expected_tcp_positions, actual_tcp, mask),
        }
    lag_mask = np.arange(count) > 0
    report["one_step_lag_diagnostic"] = {
        "error_semantics": "command_t_minus_1_vs_post_step_actual_t",
        "joint": joint_tracking_metrics(
            np.vstack((plan.absolute_joint_targets[0], plan.absolute_joint_targets[:-1])),
            actual_joint,
            actual_velocity,
            lag_mask,
            joint_lower,
            joint_upper,
        ),
        "tcp": position_error_metrics(
            np.vstack((plan.expected_tcp_positions[0], plan.expected_tcp_positions[:-1])),
            actual_tcp,
            lag_mask,
        ),
        "official_gate_metric": False,
    }

    normal = np.asarray(plan.centerline_surface_normals[0], dtype=np.float64)
    normal /= np.linalg.norm(normal)
    expected_line = plan.expected_tcp_positions[spray_mask]
    actual_line = actual_tcp[spray_mask]
    line_direction = expected_line[-1] - expected_line[0]
    line_direction /= np.linalg.norm(line_direction)
    cross_direction = np.cross(normal, line_direction)
    cross_direction /= np.linalg.norm(cross_direction)
    tcp_delta = actual_line - expected_line
    along_error = tcp_delta @ line_direction
    cross_error = tcp_delta @ cross_direction
    standoff = np.sum(
        (plan.surface_reference_points[spray_mask] - actual_line) * normal,
        axis=1,
    )
    axis_dot = np.sum(actual_axis[spray_mask] * plan.expected_spray_axes[spray_mask], axis=1)
    axis_error = np.degrees(np.arccos(np.clip(axis_dot, -1.0, 1.0)))
    displacement = np.diff(actual_line, axis=0)
    along_step = displacement @ line_direction
    speed = np.linalg.norm(displacement, axis=1) / plan.step_dt[spray_indices[1:]]
    nominal = float(plan.metadata["nominal_speed_m_per_s"])
    report["spray_geometry"] = {
        "along_track_error_abs_max_m": float(np.max(np.abs(along_error))),
        "cross_track_error_abs_max_m": float(np.max(np.abs(cross_error))),
        "standoff_min_m": float(np.min(standoff)),
        "standoff_max_m": float(np.max(standoff)),
        "standoff_error_abs_max_m": float(np.max(np.abs(standoff - plan.expected_standoff))),
        "axis_error_max_deg": float(np.max(axis_error)),
        "actual_speed_median_m_per_s": float(np.median(speed)),
        "actual_speed_mean_m_per_s": float(np.mean(speed)),
        "actual_speed_std_m_per_s": float(np.std(speed)),
        "actual_speed_coefficient_of_variation": float(np.std(speed) / max(np.mean(speed), 1.0e-12)),
        "nominal_speed_m_per_s": nominal,
        "speed_within_20_percent_ratio": float(np.mean(np.abs(speed - nominal) <= 0.20 * nominal)),
        "along_track_direction_reversal_count": int(np.count_nonzero(along_step < -1.0e-7)),
    }
    return report


def dry_run_validation(
    *,
    report: Mapping[str, object],
    actual_request: np.ndarray,
    enabled: np.ndarray,
    effective: np.ndarray,
    thickness: np.ndarray,
    completed_steps: int,
    finite: bool,
    terminated: bool,
) -> dict[str, object]:
    full_joint = report["full_joint"]
    spray_joint = report["spray_line_joint"]
    full_tcp = report["full_tcp"]
    spray_tcp = report["spray_line_tcp"]
    geometry = report["spray_geometry"]
    checks: dict[str, bool] = {
        "completed_444_steps": completed_steps == M53_EXPECTED_STEPS,
        "all_values_finite": finite,
        "no_joint_limit_violation": not any(item["limit_violation"] for item in full_joint),
        "no_termination": not terminated,
        "prismatic_full_rmse": all(item["rmse"] <= 0.02 for item in full_joint[:3]),
        "prismatic_full_max": all(item["max_abs_error"] <= 0.05 for item in full_joint[:3]),
        "prismatic_spray_rmse": all(item["rmse"] <= 0.01 for item in spray_joint[:3]),
        "revolute_full_rmse": all(item["rmse"] <= 0.02 for item in full_joint[3:]),
        "revolute_full_max": all(item["max_abs_error"] <= 0.05 for item in full_joint[3:]),
        "revolute_spray_rmse": all(item["rmse"] <= 0.01 for item in spray_joint[3:]),
        "tcp_full_max": full_tcp["max_m"] <= 0.05,
        "tcp_spray_rmse": spray_tcp["rmse_m"] <= 0.01,
        "tcp_spray_max": spray_tcp["max_m"] <= 0.02,
        "standoff_allowed": geometry["standoff_min_m"] >= 0.28 and geometry["standoff_max_m"] <= 0.70,
        "standoff_error": geometry["standoff_error_abs_max_m"] <= 0.03,
        "axis_error": geometry["axis_error_max_deg"] <= 2.0,
        "cross_track": geometry["cross_track_error_abs_max_m"] <= 0.0175,
        "no_along_track_reversal": geometry["along_track_direction_reversal_count"] == 0,
        "median_speed": abs(geometry["actual_speed_median_m_per_s"] - geometry["nominal_speed_m_per_s"]) <= 0.10 * geometry["nominal_speed_m_per_s"],
        "speed_95_percent": geometry["speed_within_20_percent_ratio"] >= 0.95,
        "dry_actual_request_false": not np.any(actual_request),
        "dry_enabled_false": not np.any(enabled),
        "dry_effective_false": not np.any(effective),
        "dry_thickness_zero": bool(np.max(np.abs(thickness)) == 0.0),
    }
    failed = [name for name, value in checks.items() if not value]
    return {"status": "PASS" if not failed else "FAIL", "checks": checks, "failed_checks": failed}


def classify_dry_run_failure(validation: Mapping[str, object], report: Mapping[str, object]) -> list[str]:
    failed = set(validation.get("failed_checks", []))
    categories: list[str] = []
    if any(name.startswith("reset") for name in failed):
        categories.append("A_reset_state_mismatch")
    same_tcp = report["full_tcp"]["rmse_m"]
    lag_tcp = report["one_step_lag_diagnostic"]["tcp"]["rmse_m"]
    if same_tcp > 0.0 and lag_tcp < 0.75 * same_tcp:
        categories.append("D_one_step_control_delay")
    if any("speed" in name for name in failed):
        categories.append("E_transition_or_command_sampling_too_fast")
    if any(name.startswith(("prismatic", "revolute", "tcp_")) for name in failed):
        categories.append("G_actuator_dynamic_tracking_insufficient")
    if any(name in failed for name in ("standoff_error", "axis_error", "cross_track")):
        categories.append("H_joint_index_or_sign_or_pose_tracking")
    if "no_termination" in failed:
        categories.append("I_collision_or_safety_limit")
    return categories or (["J_undetermined"] if failed else [])


def _connected_components(mask: np.ndarray) -> int:
    remaining = np.asarray(mask, dtype=bool).copy()
    count = 0
    rows, columns = remaining.shape
    while np.any(remaining):
        start = tuple(np.argwhere(remaining)[0])
        stack = [start]
        remaining[start] = False
        count += 1
        while stack:
            row, column = stack.pop()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = row + dr, column + dc
                if 0 <= nr < rows and 0 <= nc < columns and remaining[nr, nc]:
                    remaining[nr, nc] = False
                    stack.append((nr, nc))
    return count


def deposition_geometry_metrics(
    *,
    plan,
    actual_tcp: np.ndarray,
    final_thickness: np.ndarray,
    cell_positions: np.ndarray,
    valid: np.ndarray,
    target: np.ndarray,
    forbidden: np.ndarray,
    grid_shape: tuple[int, int],
) -> tuple[dict[str, object], dict[str, bool]]:
    thickness = np.asarray(final_thickness, dtype=np.float32).reshape(-1)
    positions = np.asarray(cell_positions, dtype=np.float64)
    spray = plan.diagnostic_phase == "spray_line"
    normal = np.asarray(plan.centerline_surface_normals[0], dtype=np.float64)
    normal /= np.linalg.norm(normal)
    actual_surface = np.asarray(actual_tcp)[spray] + plan.expected_standoff * normal
    origin = actual_surface[0]
    line_vector = actual_surface[-1] - origin
    line_length = float(np.linalg.norm(line_vector))
    line_direction = line_vector / line_length
    cross_direction = np.cross(normal, line_direction)
    cross_direction /= np.linalg.norm(cross_direction)
    relative = positions - origin
    along = relative @ line_direction
    cross = relative @ cross_direction
    normal_offset = relative @ normal
    affected = thickness > 0.0
    if not np.any(affected):
        raise ValueError("actuated spray run produced no affected cells")
    radius = float(plan.metadata["footprint_radius_m"])
    half_diagonal = float(plan.metadata["half_cell_diagonal_m"])
    weights = thickness[affected]
    centroid = np.average(positions[affected], axis=0, weights=weights)
    centroid_error = abs(float((centroid - origin) @ cross_direction))
    corridor_distance = np.sqrt(
        cross[affected] ** 2
        + normal_offset[affected] ** 2
        + np.maximum(-along[affected], 0.0) ** 2
        + np.maximum(along[affected] - line_length, 0.0) ** 2
    )
    cross_spacing = (
        float(plan.metadata["grid_spacing_v_m"])
        if int(plan.metadata["scan_grid_axis"]) == 0
        else float(plan.metadata["grid_spacing_u_m"])
    )
    interior = (
        np.asarray(valid, dtype=bool)
        & np.asarray(target, dtype=bool)
        & (np.abs(cross) <= 0.5 * cross_spacing + 1.0e-9)
        & (along >= radius)
        & (along <= line_length - radius)
    )
    values = thickness[interior]
    if not len(values):
        raise ValueError("actuated internal evaluation segment is empty")
    metrics: dict[str, object] = {
        "affected_cell_count": int(np.count_nonzero(affected)),
        "affected_flat_indices": np.flatnonzero(affected).tolist(),
        "deposition_centroid_world": centroid.tolist(),
        "cross_track_centroid_error_m": centroid_error,
        "observed_band_width_m": float(np.ptp(cross[affected])),
        "expected_band_width_m": 2.0 * radius,
        "band_width_error_m": abs(float(np.ptp(cross[affected])) - 2.0 * radius),
        "along_track_extent_m": float(np.ptp(along[affected])),
        "corridor_max_distance_m": float(np.max(corridor_distance)),
        "corridor_tolerance_m": radius + half_diagonal,
        "affected_component_count": _connected_components(affected.reshape(grid_shape)),
        "hard_forbidden_deposition": float(np.sum(thickness[np.asarray(forbidden, dtype=bool)])),
        "invalid_deposition": float(np.sum(thickness[~np.asarray(valid, dtype=bool)])),
        "non_target_deposition": float(np.sum(thickness[~np.asarray(target, dtype=bool)])),
        "interior_cell_count": int(len(values)),
        "interior_mean": float(np.mean(values)),
        "interior_median": float(np.median(values)),
        "interior_min": float(np.min(values)),
        "interior_max": float(np.max(values)),
        "interior_h_ge_0_8_ratio": float(np.mean(values >= 0.8)),
        "interior_h_gt_1_25_ratio": float(np.mean(values > 1.25)),
        "along_line_thickness_std": float(np.std(values)),
        "saturation_ratio": float(np.mean(thickness >= 2.0)),
        "total_deposition": float(np.sum(thickness)),
    }
    checks = {
        "hard_forbidden_zero": metrics["hard_forbidden_deposition"] == 0.0,
        "invalid_zero": metrics["invalid_deposition"] == 0.0,
        "non_target_zero": metrics["non_target_deposition"] == 0.0,
        "single_affected_component": metrics["affected_component_count"] == 1,
        "centroid_cross_track": centroid_error <= 0.0175,
        "band_width": metrics["band_width_error_m"] <= 0.035,
        "corridor": metrics["corridor_max_distance_m"] <= metrics["corridor_tolerance_m"] + 1.0e-7,
        "finite_and_clamped": bool(np.isfinite(thickness).all() and np.max(thickness) <= 2.0),
        "interior_median": 0.90 <= metrics["interior_median"] <= 1.10,
        "interior_h_min_ratio": metrics["interior_h_ge_0_8_ratio"] >= 0.95,
        "interior_overpaint_ratio": metrics["interior_h_gt_1_25_ratio"] <= 0.05,
        "no_saturation": metrics["saturation_ratio"] == 0.0,
    }
    return metrics, checks


def compare_oracle_actuated(
    oracle_thickness: np.ndarray,
    actuated_thickness: np.ndarray,
    oracle_geometry: Mapping[str, object],
    actuated_geometry: Mapping[str, object],
) -> tuple[dict[str, float], dict[str, bool]]:
    oracle = np.asarray(oracle_thickness, dtype=np.float32)
    actuated = np.asarray(actuated_thickness, dtype=np.float32)
    difference = actuated - oracle
    oracle_sum = float(np.sum(oracle))
    total_relative = abs(float(np.sum(actuated)) - oracle_sum) / max(abs(oracle_sum), 1.0e-12)
    oracle_mean = float(oracle_geometry["interior_mean"])
    interior_relative = abs(float(actuated_geometry["interior_mean"]) - oracle_mean) / max(abs(oracle_mean), 1.0e-12)
    oracle_centroid = np.asarray(oracle_geometry["deposition_centroid_world"])
    actuated_centroid = np.asarray(actuated_geometry["deposition_centroid_world"])
    oracle_affected = oracle > 0.0
    actuated_affected = actuated > 0.0
    union = np.count_nonzero(oracle_affected | actuated_affected)
    metrics = {
        "total_deposition_relative_difference": total_relative,
        "interior_mean_relative_difference": interior_relative,
        "centroid_distance_m": float(np.linalg.norm(actuated_centroid - oracle_centroid)),
        "thickness_map_rmse": float(np.sqrt(np.mean(difference.astype(np.float64) ** 2))),
        "thickness_map_max_abs_difference": float(np.max(np.abs(difference))),
        "affected_cell_jaccard": float(np.count_nonzero(oracle_affected & actuated_affected) / max(union, 1)),
    }
    checks = {
        "total_deposition": total_relative <= 0.05,
        "interior_mean": interior_relative <= 0.05,
        "centroid": metrics["centroid_distance_m"] <= 0.0175,
    }
    return metrics, checks
