"""Pure validation helpers for Gate M6.3B full-region actuated spraying."""

from __future__ import annotations

import hashlib
import json
from typing import Mapping

import numpy as np

from planning.full_region_kinematic_oracle import (
    FROZEN_LANE_COUNT,
    FROZEN_PLAN_HASH,
    FROZEN_SPRAY_STEPS,
    FROZEN_TOTAL_STEPS,
    compare_thickness_maps,
)
from planning.hard_cone_edge_sensitivity import (
    classify_edge_ambiguity,
    classify_edge_difference,
    derived_edge_band,
    hard_cone_geometry,
    recompute_expected_runtime_pair,
    stable_cell_metrics,
)


EXECUTION_REPLAY_SCHEMA_VERSION = "isaac_actuated_absolute_joint_replay_v1"
EXECUTION_REPLAY_CONTRACT_HASH = "b796dd1ebb985c2b08e80ddb2b882f931ce45158ce82207998a7b74ad7c89d88"


def array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def array_metadata(arrays: Mapping[str, np.ndarray]) -> dict[str, dict[str, object]]:
    return {
        name: {
            "dtype": str(np.asarray(value).dtype),
            "shape": list(np.asarray(value).shape),
            "sha256": array_sha256(np.asarray(value)),
        }
        for name, value in arrays.items()
    }


def spray_run_sequences(plan_request: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    planned = np.asarray(plan_request, dtype=bool).copy()
    actual = planned.copy()
    return planned, actual


def compare_array_exact(left: np.ndarray, right: np.ndarray) -> dict[str, object]:
    left_value = np.asarray(left)
    right_value = np.asarray(right)
    if left_value.shape != right_value.shape:
        raise ValueError("comparison array shapes differ")
    difference = right_value.astype(np.float64) - left_value.astype(np.float64)
    return {
        "bitwise_equal": bool(np.array_equal(left_value, right_value)),
        "exact_nonzero_count": int(np.count_nonzero(left_value != right_value)),
        "max_abs_difference": float(np.max(np.abs(difference))) if difference.size else 0.0,
        "rmse": float(np.sqrt(np.mean(difference**2))) if difference.size else 0.0,
    }


def dry_spray_motion_comparison(dry: Mapping[str, np.ndarray], spray: Mapping[str, np.ndarray]) -> dict[str, object]:
    mapping = {
        "actual_joint_state": "joint_position",
        "actual_joint_velocity": "joint_velocity",
        "actual_spray_tcp_position": "tcp_position",
        "actual_spray_axis": "spray_axis_components",
    }
    result = {label: compare_array_exact(dry[name], spray[name]) for name, label in mapping.items()}
    dry_axis = np.asarray(dry["actual_spray_axis"], dtype=np.float64)
    spray_axis = np.asarray(spray["actual_spray_axis"], dtype=np.float64)
    dry_axis /= np.linalg.norm(dry_axis, axis=1, keepdims=True)
    spray_axis /= np.linalg.norm(spray_axis, axis=1, keepdims=True)
    angle = np.degrees(np.arccos(np.clip(np.sum(dry_axis * spray_axis, axis=1), -1.0, 1.0)))
    result["spray_axis_angle"] = {
        "max_difference_deg": float(np.max(angle)),
        "rmse_deg": float(np.sqrt(np.mean(angle**2))),
    }
    result["thresholds"] = {
        "joint_position_max": 1.0e-6,
        "joint_velocity_max": 1.0e-6,
        "tcp_position_max_m": 1.0e-6,
        "spray_axis_max_deg": 1.0e-5,
    }
    result["pass"] = bool(
        result["joint_position"]["max_abs_difference"] <= 1.0e-6
        and result["joint_velocity"]["max_abs_difference"] <= 1.0e-6
        and result["tcp_position"]["max_abs_difference"] <= 1.0e-6
        and result["spray_axis_angle"]["max_difference_deg"] <= 1.0e-5
    )
    return result


def spray_state_metrics(plan, request: np.ndarray, enabled: np.ndarray, effective: np.ndarray, delta: np.ndarray) -> dict[str, object]:
    phases = np.asarray(plan.baseline_phase)
    lanes = np.asarray(plan.lane_index)
    request_value = np.asarray(request, dtype=bool)
    enabled_value = np.asarray(enabled, dtype=bool)
    effective_value = np.asarray(effective, dtype=bool)
    delta_value = np.asarray(delta, dtype=np.float32)
    lane_rows: list[dict[str, object]] = []
    for lane in range(FROZEN_LANE_COUNT):
        mask = (phases == "spray_lane") & (lanes == lane)
        indices = np.flatnonzero(mask)
        effective_indices = np.flatnonzero(mask & effective_value)
        lane_rows.append({
            "lane_index": lane,
            "request_count": int(np.count_nonzero(request_value[mask])),
            "enabled_count": int(np.count_nonzero(enabled_value[mask])),
            "effective_count": int(np.count_nonzero(effective_value[mask])),
            "request_without_effective_steps": np.flatnonzero(mask & request_value & ~effective_value).tolist(),
            "first_request_step": int(indices[0]),
            "last_request_step": int(indices[-1]),
            "first_effective_step": int(effective_indices[0]) if len(effective_indices) else None,
            "last_effective_step": int(effective_indices[-1]) if len(effective_indices) else None,
        })
    off = phases != "spray_lane"
    first_off_after_request = np.flatnonzero((~request_value) & np.r_[False, request_value[:-1]])
    phase = {}
    for name in dict.fromkeys(phases.tolist()):
        mask = phases == name
        phase[str(name)] = {
            "request_count": int(np.count_nonzero(request_value[mask])),
            "enabled_count": int(np.count_nonzero(enabled_value[mask])),
            "effective_count": int(np.count_nonzero(effective_value[mask])),
            "deposition_sum": float(np.sum(delta_value[mask], dtype=np.float64)),
            "deposition_max": float(np.max(delta_value[mask])),
        }
    return {
        "plan_request_count": int(np.count_nonzero(plan.spray_request)),
        "actual_request_count": int(np.count_nonzero(request_value)),
        "enabled_count": int(np.count_nonzero(enabled_value)),
        "effective_count": int(np.count_nonzero(effective_value)),
        "lane": lane_rows,
        "phase": phase,
        "off_phase_deposition_sum": float(np.sum(delta_value[off], dtype=np.float64)),
        "off_phase_deposition_max": float(np.max(delta_value[off])),
        "post_request_first_off_step_deposition_max": float(np.max(delta_value[first_off_after_request])) if len(first_off_after_request) else 0.0,
        "request_without_effective_steps": np.flatnonzero(request_value & ~effective_value).tolist(),
    }


def target_statistics(thickness: np.ndarray, masks: Mapping[str, np.ndarray]) -> dict[str, object]:
    values = np.asarray(thickness, dtype=np.float32).reshape(-1)
    result: dict[str, object] = {}
    for name in ("target", "core", "boundary", "seam", "neighbor", "forbidden", "invalid", "outside_allowed"):
        selected = values[np.asarray(masks[name], dtype=bool)]
        result[name] = {
            "cell_count": int(len(selected)),
            "sum": float(np.sum(selected, dtype=np.float64)) if len(selected) else 0.0,
            "mean": float(np.mean(selected)) if len(selected) else 0.0,
            "std": float(np.std(selected)) if len(selected) else 0.0,
            "min": float(np.min(selected)) if len(selected) else 0.0,
            "max": float(np.max(selected)) if len(selected) else 0.0,
            "coverage": float(np.mean(selected >= 0.8)) if len(selected) else 0.0,
            "underpaint_ratio": float(np.mean(selected < 0.8)) if len(selected) else 0.0,
            "overpaint_ratio": float(np.mean(selected > 1.25)) if len(selected) else 0.0,
            "saturation_ratio": float(np.mean(selected >= 2.0)) if len(selected) else 0.0,
        }
    result["total_deposition"] = float(np.sum(values, dtype=np.float64))
    result["nonzero_cell_count"] = int(np.count_nonzero(values > 0.0))
    result["all_finite"] = bool(np.isfinite(values).all())
    return result


def edge_aware_oracle_actuated_comparison(
    *,
    task,
    surface_positions_archive: np.ndarray,
    surface_normals: np.ndarray,
    masks: Mapping[str, np.ndarray],
    oracle_rollout: Mapping[str, np.ndarray],
    actuated_rollout: Mapping[str, np.ndarray],
    oracle_map: np.ndarray,
    actuated_map: np.ndarray,
) -> dict[str, object]:
    """Apply the established M6.2R edge analysis to Oracle/actuated poses.

    The diagnostic pair is deliberately recomputed on CPU, as in M6.2R.
    The authoritative M6.3B online/offline exact comparison remains on the
    runtime CUDA device and is reported independently.
    """

    if not np.array_equal(oracle_rollout["spray_enabled"], actuated_rollout["spray_enabled"]):
        raise ValueError("Oracle/M6.3B spray_enabled sequences differ")
    positions64 = np.asarray(surface_positions_archive, dtype=np.float64)
    normals = np.asarray(surface_normals, dtype=np.float32)
    pair = recompute_expected_runtime_pair(
        surface_positions=positions64.astype(np.float32),
        surface_normals=normals,
        allowed_mask=np.asarray(masks["allowed"], dtype=bool),
        expected_tcp=oracle_rollout["actual_spray_tcp_position"],
        runtime_tcp=actuated_rollout["actual_spray_tcp_position"],
        expected_axis=oracle_rollout["actual_spray_axis"],
        runtime_axis=actuated_rollout["actual_spray_axis"],
        spray_enabled=actuated_rollout["spray_enabled"],
        step_dt=actuated_rollout["step_dt"],
        initial_thickness=np.zeros(len(positions64), dtype=np.float32),
    )
    expected_final = pair.expected.final_thickness[0].cpu().numpy()
    runtime_final = pair.runtime.final_thickness[0].cpu().numpy()
    oracle_grid = np.asarray(oracle_map, dtype=np.float32)
    actuated_grid = np.asarray(actuated_map, dtype=np.float32)
    if not np.array_equal(expected_final.reshape(oracle_grid.shape), oracle_grid):
        raise RuntimeError("edge-aware canonical recomputation does not reproduce M6.2 Oracle map")
    runtime_archive_difference = runtime_final.reshape(actuated_grid.shape) - actuated_grid
    runtime_archive_metrics = {
        "array_equal": bool(np.array_equal(runtime_final.reshape(actuated_grid.shape), actuated_grid)),
        "nonzero_count": int(np.count_nonzero(runtime_archive_difference)),
        "rmse": float(np.sqrt(np.mean(runtime_archive_difference.astype(np.float64) ** 2))),
        "max_abs_difference": float(np.max(np.abs(runtime_archive_difference))),
        "interpretation": "cpu_edge_analysis_vs_cuda_authoritative_exact",
    }
    expected_delta = pair.expected.delta_per_step.cpu().numpy()
    runtime_delta = pair.runtime.delta_per_step.cpu().numpy()
    expected_active = pair.expected.active_cell_mask_per_step.cpu().numpy()
    runtime_active = pair.runtime.active_cell_mask_per_step.cpu().numpy()
    steps, cells = np.nonzero(expected_active != runtime_active)
    smooth_difference = (expected_delta != runtime_delta) & (expected_active == runtime_active)
    unexpected_inactive_difference = smooth_difference & ~expected_active
    strict_cells: set[int] = set()
    rows: list[dict[str, object]] = []
    canonical_delta = float(np.float32(2.04) * np.float32(0.02))
    for step, cell in zip(steps.tolist(), cells.tolist()):
        expected_geometry = hard_cone_geometry(
            cell_position=positions64[cell].astype(np.float32),
            cell_normal=normals[cell],
            tcp_position=oracle_rollout["actual_spray_tcp_position"][step],
            spray_axis=oracle_rollout["actual_spray_axis"][step],
        )
        runtime_geometry = hard_cone_geometry(
            cell_position=positions64[cell].astype(np.float32),
            cell_normal=normals[cell],
            tcp_position=actuated_rollout["actual_spray_tcp_position"][step],
            spray_axis=actuated_rollout["actual_spray_axis"][step],
        )
        band = derived_edge_band(
            expected_geometry=expected_geometry,
            runtime_geometry=runtime_geometry,
            expected_tcp=oracle_rollout["actual_spray_tcp_position"][step],
            runtime_tcp=actuated_rollout["actual_spray_tcp_position"][step],
            cell_position=positions64[cell],
            cell_position_kernel=positions64[cell].astype(np.float32),
        )
        strict = classify_edge_ambiguity(
            expected_geometry=expected_geometry,
            runtime_geometry=runtime_geometry,
            band=band,
        )
        if strict:
            strict_cells.add(cell)
        rows.append({
            "cell": cell,
            "strict": strict,
            "expected_inside": expected_geometry["cone_inside"],
            "runtime_inside": runtime_geometry["cone_inside"],
            "expected_delta": float(expected_delta[step, cell]),
            "runtime_delta": float(runtime_delta[step, cell]),
        })
    explained = True
    for row in rows:
        classification = classify_edge_difference(
            expected_delta=row["expected_delta"],
            runtime_delta=row["runtime_delta"],
            strict_edge_ambiguous=bool(row["strict"]),
            cell_index=int(row["cell"]),
            edge_ambiguous_cells=strict_cells,
            inclusion_state_equal=row["expected_inside"] == row["runtime_inside"],
            canonical_step_delta=canonical_delta,
        )
        row.update(classification)
        explained &= bool(classification["edge_explained"])
    stable_mask = np.ones(len(positions64), dtype=bool)
    if strict_cells:
        stable_mask[np.asarray(sorted(strict_cells), dtype=np.int64)] = False
    stable = stable_cell_metrics(oracle_grid, actuated_grid, stable_mask & masks["target"])
    compare = compare_thickness_maps(
        oracle_grid,
        actuated_grid,
        task,
        positions64.astype(np.float32),
    )
    unexplained_active_switches = int(sum(not bool(row.get("edge_explained")) for row in rows))
    unexplained_internal = unexplained_active_switches + int(np.count_nonzero(unexpected_inactive_difference))
    difference = (actuated_grid - oracle_grid).reshape(-1)
    return {
        "raw_metrics": compare,
        "oracle_cpu_recomputation_matches_archive": True,
        "actuated_cpu_recomputation_vs_cuda_archive": runtime_archive_metrics,
        "material_active_mask_switch_count": len(rows),
        "smooth_canonical_quality_step_cell_difference_count": int(np.count_nonzero(smooth_difference)),
        "smooth_canonical_quality_difference_semantics": "both_paths_active_same_contract_distance_and_alignment_quality_response",
        "strict_edge_switch_count": int(sum(bool(row["strict"]) for row in rows)),
        "edge_ambiguous_cell_count": len(strict_cells),
        "all_substantive_differences_edge_explained": explained,
        "all_nonzero_differences_edge_explained": explained and not np.any(unexpected_inactive_difference),
        "stable_internal_differences_explained_by_canonical_quality": not np.any(unexpected_inactive_difference),
        "unexplained_internal_difference_count": unexplained_internal,
        "stable_target_metrics": stable,
        "hard_forbidden_difference_sum": float(np.sum(difference[masks["forbidden"]], dtype=np.float64)),
        "invalid_difference_sum": float(np.sum(difference[masks["invalid"]], dtype=np.float64)),
        "outside_allowed_difference_sum": float(np.sum(difference[masks["outside_allowed"]], dtype=np.float64)),
        "quality_class_unchanged": compare["coverage_difference"] == 0.0 and compare["underpaint_difference"] == 0.0 and compare["overpaint_difference"] == 0.0,
    }


def validate_m63b(*, input_ok: bool, reset_ok: bool, completed_steps: int, deposition_updates: int, terminated: bool, collision: bool, limit_violation: bool, finite: bool, motion: Mapping[str, object], tracking_ok: bool, spray: Mapping[str, object], quality: Mapping[str, object], exact: Mapping[str, object], oracle_comparison: Mapping[str, object], edge: Mapping[str, object]) -> dict[str, object]:
    target = quality["target"]
    checks = {
        "frozen_input": input_ok,
        "reset": reset_ok,
        "completed_1623_steps": completed_steps == FROZEN_TOTAL_STEPS,
        "deposition_update_once_per_step": deposition_updates == FROZEN_TOTAL_STEPS,
        "no_termination": not terminated,
        "no_collision": not collision,
        "no_limit_violation": not limit_violation,
        "finite": finite,
        "dry_spray_motion_equal": bool(motion["pass"]),
        "tracking_regression": tracking_ok,
        "request_1360": spray["actual_request_count"] == FROZEN_SPRAY_STEPS,
        "enabled_1360": spray["enabled_count"] == FROZEN_SPRAY_STEPS,
        "off_phase_zero": spray["off_phase_deposition_max"] == 0.0,
        "no_tail_spray": spray["post_request_first_off_step_deposition_max"] == 0.0,
        "target_coverage": target["coverage"] >= 0.95,
        "target_underpaint": target["underpaint_ratio"] <= 0.05,
        "target_overpaint": target["overpaint_ratio"] <= 0.05,
        "saturation_zero": target["saturation_ratio"] == 0.0,
        "forbidden_zero": quality["forbidden"]["sum"] == 0.0,
        "invalid_zero": quality["invalid"]["sum"] == 0.0,
        "outside_allowed_zero": quality["outside_allowed"]["sum"] == 0.0,
        "online_offline_rmse": exact["rmse"] <= 1.0e-7,
        "online_offline_max": exact["max_abs_error"] <= 1.0e-6,
        "online_offline_sets": bool(exact["affected_set_equal"] and exact["spray_effective_equal"] and exact["final_cellwise_equal"]),
        "oracle_total": oracle_comparison["target_total_deposition_relative_difference"] <= 0.02,
        "oracle_mean": oracle_comparison["target_mean_relative_difference"] <= 0.02,
        "oracle_affected": oracle_comparison["affected_cell_jaccard"] >= 0.95,
        "edge_explained": bool(edge["all_nonzero_differences_edge_explained"]),
        "edge_no_internal": edge["unexplained_internal_difference_count"] == 0,
    }
    failed = [name for name, passed in checks.items() if not passed]
    return {
        "status": "PASS" if not failed else "FAIL",
        "checks": checks,
        "failed_checks": failed,
        "recommendation": "allow_m64" if not failed else "do_not_allow_m64",
        "m64_started": False,
        "frozen_plan_hash": FROZEN_PLAN_HASH,
        "execution_replay_contract_schema": EXECUTION_REPLAY_SCHEMA_VERSION,
        "execution_replay_contract_hash": EXECUTION_REPLAY_CONTRACT_HASH,
    }


def classify_failure(validation: Mapping[str, object], motion: Mapping[str, object]) -> list[str]:
    failed = set(validation.get("failed_checks", []))
    categories: list[str] = []
    groups = (
        ({"frozen_input"}, "A_checkpoint_input_mismatch"),
        ({"reset"}, "B_reset_mismatch"),
        ({"dry_spray_motion_equal"}, "C_unexpected_spray_motion_coupling"),
        ({"tracking_regression"}, "E_actuator_tracking_regression"),
        ({"request_1360", "enabled_1360"}, "F_spray_phase_mismatch"),
        ({"off_phase_zero", "no_tail_spray"}, "G_tail_spray_or_off_phase_deposition"),
        ({"target_coverage", "target_underpaint", "target_overpaint", "saturation_zero"}, "H_target_quality_failure"),
        ({"forbidden_zero", "invalid_zero", "outside_allowed_zero"}, "I_forbidden_invalid_deposition"),
        ({"online_offline_rmse", "online_offline_max", "online_offline_sets"}, "J_online_offline_replay_mismatch"),
        ({"edge_explained", "edge_no_internal"}, "K_unexplained_interior_thickness_difference"),
        ({"no_collision", "no_limit_violation", "no_termination"}, "L_collision_or_limit_violation"),
    )
    for names, category in groups:
        if failed & names:
            categories.append(category)
    if "dry_spray_motion_equal" in failed and all(item["exact_nonzero_count"] == 0 for key, item in motion.items() if isinstance(item, dict) and "exact_nonzero_count" in item):
        categories.append("D_runtime_nondeterminism")
    return categories or ([] if not failed else ["N_cannot_determine"])
