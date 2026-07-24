"""Pure Gate M6.3A metrics for the frozen full-region actuator dry-run."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Mapping

import numpy as np

from envs.tool_frames import TCP_FRAME_CONTRACT_HASH
from planning.deposition_contract import DEPOSITION_MODEL_CONTRACT_HASH
from planning.full_region_kinematic_oracle import (
    FROZEN_LANE_COUNT,
    FROZEN_PLAN_HASH,
    FROZEN_SPRAY_STEPS,
    FROZEN_TOTAL_STEPS,
    angle_error_deg,
)


JOINT_NAMES = ("move1", "move2", "move3", "rotate1", "rotate2")


M63A_ERROR_PATTERNS = (
    "Warp CUDA error", "CUDA error", "cuDeviceGetUuid", "unsupported architecture",
    "http://", "https://", "omniverse://", "legacy_sensor_used_for_spray_tcp=True",
    "D:\\arm_project\\", "D:\\IsaacLab\\", "D:\\isaacsim\\", "NaN", "Inf",
)


def scan_m63a_error_logs(output: str | Path, kit_root: str | Path) -> dict[str, object]:
    directory = Path(output).resolve()
    root = Path(kit_root).resolve()
    kit_logs = sorted(root.rglob("*.log"), key=lambda path: path.stat().st_mtime, reverse=True) if root.is_dir() else []
    files = [directory / "stdout.txt", directory / "stderr.txt"]
    if kit_logs:
        files.append(kit_logs[0])
    matches: dict[str, list[dict[str, object]]] = {pattern: [] for pattern in M63A_ERROR_PATTERNS}
    for path in files:
        if not path.is_file():
            continue
        for line_number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            for pattern in M63A_ERROR_PATTERNS:
                matched = (
                    re.search(r"(?<![A-Za-z])(?:NaN|Inf)(?![A-Za-z])", line) is not None
                    if pattern in {"NaN", "Inf"}
                    else pattern in line
                )
                if matched:
                    matches[pattern].append({"file": str(path), "line": line_number, "text": line[:500]})
    return {
        "status": "PASS" if not any(matches.values()) else "FAIL",
        "files_scanned": [str(path) for path in files if path.is_file()],
        "kit_log": str(kit_logs[0]) if kit_logs else None,
        "matches": matches,
    }


def validate_m63a_plan_contract(plan, task) -> dict[str, object]:
    checks = {
        "plan_hash": plan.plan_hash == FROZEN_PLAN_HASH,
        "total_steps": len(plan.timestamps) == FROZEN_TOTAL_STEPS,
        "spray_steps": int(np.count_nonzero(plan.spray_request)) == FROZEN_SPRAY_STEPS,
        "lane_count": int(plan.metadata.get("lane_count", -1)) == FROZEN_LANE_COUNT,
        "source_rule_based": plan.metadata.get("source") == "rule_based",
        "tcp_contract": plan.metadata.get("tcp_frame_contract_hash") == TCP_FRAME_CONTRACT_HASH,
        "deposition_contract": plan.metadata.get("deposition_model_contract_hash") == DEPOSITION_MODEL_CONTRACT_HASH,
        "region_archive": plan.metadata.get("region_archive_hash") == task.region_archive_hash,
        "region_id": plan.metadata.get("region_id") == "region_m6_reachable_001",
        "full_region_candidate": plan.metadata.get("full_region_candidate") is True,
        "not_rl_reference": plan.metadata.get("eligible_as_rl_reference") is False,
        "not_full_part": task.region.manifest.get("full_part_coverage") is False,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"M6.3A frozen plan contract mismatch: {failed}")
    return {"status": "PASS", "checks": checks, "plan_generation_performed": False}


@dataclass
class DepositionUpdateCounter:
    total: int = 0
    per_step: list[int] = field(default_factory=list)
    _start: int = 0

    def begin(self) -> None:
        self._start = self.total

    def record(self) -> None:
        self.total += 1

    def end(self) -> None:
        count = self.total - self._start
        self.per_step.append(count)
        if count != 1:
            raise RuntimeError(f"expected one deposition update per control step, got {count}")


def dry_run_spray_sequences(plan_request: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    planned = np.asarray(plan_request, dtype=bool).copy()
    actual = np.zeros_like(planned)
    return planned, actual


def contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    selected = np.asarray(mask, dtype=bool).reshape(-1)
    indices = np.flatnonzero(selected)
    if not len(indices):
        return []
    breaks = np.flatnonzero(np.diff(indices) != 1)
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, len(indices) - 1]
    return [(int(indices[start]), int(indices[end])) for start, end in zip(starts, ends)]


def identify_phase_runs(phases: np.ndarray) -> dict[str, list[tuple[int, int]]]:
    values = np.asarray(phases)
    return {
        str(phase): contiguous_runs(values == phase)
        for phase in dict.fromkeys(values.tolist())
    }


def joint_error_metrics(command: np.ndarray, actual: np.ndarray, mask: np.ndarray) -> list[dict[str, float]]:
    selected = np.asarray(mask, dtype=bool)
    if not np.any(selected):
        raise ValueError("joint metric mask is empty")
    error = np.asarray(actual, dtype=np.float64)[selected] - np.asarray(command, dtype=np.float64)[selected]
    return [
        {
            "rmse": float(np.sqrt(np.mean(error[:, joint] ** 2))),
            "max_abs_error": float(np.max(np.abs(error[:, joint]))),
            "mean_error": float(np.mean(error[:, joint])),
            "final_error": float(error[-1, joint]),
        }
        for joint in range(error.shape[1])
    ]


def tcp_error_metrics(expected: np.ndarray, actual: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    selected = np.asarray(mask, dtype=bool)
    if not np.any(selected):
        raise ValueError("TCP metric mask is empty")
    error = np.linalg.norm(
        np.asarray(actual, dtype=np.float64)[selected]
        - np.asarray(expected, dtype=np.float64)[selected],
        axis=1,
    )
    return {
        "rmse_m": float(np.sqrt(np.mean(error**2))),
        "max_m": float(np.max(error)),
        "mean_m": float(np.mean(error)),
        "final_m": float(error[-1]),
    }


def same_and_lag_tracking(plan, actual_joint: np.ndarray, actual_tcp: np.ndarray) -> tuple[dict[str, object], dict[str, object]]:
    count = len(plan.timestamps)
    full = np.ones(count, dtype=bool)
    lane = np.asarray(plan.baseline_phase) == "spray_lane"
    turn = np.asarray(plan.baseline_phase) == "turn_off"
    same = {
        "semantics": "command_t_vs_post_step_actual_t",
        "official_gate_metric": True,
        "full_joint": joint_error_metrics(plan.absolute_joint_targets, actual_joint, full),
        "lane_joint": joint_error_metrics(plan.absolute_joint_targets, actual_joint, lane),
        "turn_joint": joint_error_metrics(plan.absolute_joint_targets, actual_joint, turn),
        "full_tcp": tcp_error_metrics(plan.expected_tcp_positions, actual_tcp, full),
        "lane_tcp": tcp_error_metrics(plan.expected_tcp_positions, actual_tcp, lane),
        "turn_tcp": tcp_error_metrics(plan.expected_tcp_positions, actual_tcp, turn),
    }
    lag_mask = np.arange(count) > 0
    lag_joint = np.vstack((plan.absolute_joint_targets[0], plan.absolute_joint_targets[:-1]))
    lag_tcp = np.vstack((plan.expected_tcp_positions[0], plan.expected_tcp_positions[:-1]))
    lag_lane = lane & lag_mask
    lag_turn = turn & lag_mask
    lag = {
        "semantics": "command_t_minus_1_vs_post_step_actual_t_diagnostic_only",
        "official_gate_metric": False,
        "full_joint": joint_error_metrics(lag_joint, actual_joint, lag_mask),
        "lane_joint": joint_error_metrics(lag_joint, actual_joint, lag_lane),
        "turn_joint": joint_error_metrics(lag_joint, actual_joint, lag_turn),
        "full_tcp": tcp_error_metrics(lag_tcp, actual_tcp, lag_mask),
        "lane_tcp": tcp_error_metrics(lag_tcp, actual_tcp, lag_lane),
        "turn_tcp": tcp_error_metrics(lag_tcp, actual_tcp, lag_turn),
    }
    same_joint_rms = float(np.sqrt(np.mean([item["rmse"] ** 2 for item in same["full_joint"]])))
    lag_joint_rms = float(np.sqrt(np.mean([item["rmse"] ** 2 for item in lag["full_joint"]])))
    lag["timing_comparison"] = {
        "same_joint_combined_rmse": same_joint_rms,
        "lag_joint_combined_rmse": lag_joint_rms,
        "same_tcp_rmse_m": same["full_tcp"]["rmse_m"],
        "lag_tcp_rmse_m": lag["full_tcp"]["rmse_m"],
        "lag_clearly_better": bool(
            lag_joint_rms < 0.75 * max(same_joint_rms, 1.0e-12)
            and lag["full_tcp"]["rmse_m"] < 0.75 * max(same["full_tcp"]["rmse_m"], 1.0e-12)
        ),
    }
    return same, lag


def _direction_reversals(displacement: np.ndarray, direction: np.ndarray) -> int:
    along = np.asarray(displacement, dtype=np.float64) @ np.asarray(direction, dtype=np.float64)
    return int(np.count_nonzero(along < -1.0e-7))


def lane_tracking_rows(plan, actual_joint: np.ndarray, actual_tcp: np.ndarray, actual_axis: np.ndarray, task) -> list[dict[str, object]]:
    phases = np.asarray(plan.baseline_phase)
    lane_ids = np.asarray(plan.lane_index)
    normal = np.asarray(task.surface_normal, dtype=np.float64)
    normal /= np.linalg.norm(normal)
    rows: list[dict[str, object]] = []
    nominal = float(plan.metadata["actual_scan_speed_m_per_s"])
    trim_steps = max(1, int(np.ceil(0.10 / float(plan.step_dt[0]))))
    for lane in range(FROZEN_LANE_COUNT):
        indices = np.flatnonzero((phases == "spray_lane") & (lane_ids == lane))
        if len(indices) < 2:
            raise ValueError(f"lane {lane} is missing")
        mask = np.zeros(len(phases), dtype=bool)
        mask[indices] = True
        expected_line = np.asarray(plan.expected_tcp_positions[indices], dtype=np.float64)
        actual_line = np.asarray(actual_tcp[indices], dtype=np.float64)
        direction = expected_line[-1] - expected_line[0]
        direction /= np.linalg.norm(direction)
        cross = np.cross(normal, direction)
        cross /= np.linalg.norm(cross)
        delta = actual_line - expected_line
        along_error = delta @ direction
        cross_error = delta @ cross
        standoff = np.sum(
            (np.asarray(plan.surface_reference_points[indices], dtype=np.float64) - actual_line)
            * np.asarray(plan.expected_spray_axes[indices], dtype=np.float64),
            axis=1,
        )
        axis_error = angle_error_deg(actual_axis[indices], plan.expected_spray_axes[indices])
        speed = np.linalg.norm(np.diff(actual_line, axis=0), axis=1) / np.asarray(plan.step_dt[indices[1:]], dtype=np.float64)
        interior_speed = speed[trim_steps - 1 : -trim_steps] if len(speed) > 2 * trim_steps else speed
        joint = joint_error_metrics(plan.absolute_joint_targets, actual_joint, mask)
        tcp = tcp_error_metrics(plan.expected_tcp_positions, actual_tcp, mask)
        rows.append({
            "lane_index": lane,
            "first_step": int(indices[0]),
            "last_step": int(indices[-1]),
            "step_count": int(len(indices)),
            "direction": "forward" if float(direction @ np.asarray(task.surface_u)) > 0.0 else "reverse",
            "joint_metrics": joint,
            "joint_rmse_max": float(max(item["rmse"] for item in joint)),
            "joint_error_max": float(max(item["max_abs_error"] for item in joint)),
            "tcp_rmse_m": tcp["rmse_m"],
            "tcp_max_m": tcp["max_m"],
            "along_track_error_max_m": float(np.max(np.abs(along_error))),
            "cross_track_error_max_m": float(np.max(np.abs(cross_error))),
            "standoff_min_m": float(np.min(standoff)),
            "standoff_max_m": float(np.max(standoff)),
            "standoff_error_max_m": float(np.max(np.abs(standoff - 0.35))),
            "axis_error_max_deg": float(np.max(axis_error)),
            "actual_speed_median_m_per_s": float(np.median(interior_speed)),
            "actual_speed_mean_m_per_s": float(np.mean(interior_speed)),
            "nominal_speed_m_per_s": nominal,
            "median_speed_relative_error": abs(float(np.median(interior_speed)) - nominal) / nominal,
            "speed_within_20_percent_ratio": float(np.mean(np.abs(interior_speed - nominal) <= 0.20 * nominal)),
            "interior_trim_steps_each_end": trim_steps,
            "direction_reversal_count": _direction_reversals(np.diff(actual_line, axis=0), direction),
        })
    return rows


def settle_tracking_rows(plan, actual_joint: np.ndarray, actual_velocity: np.ndarray, actual_tcp: np.ndarray) -> list[dict[str, object]]:
    runs = identify_phase_runs(plan.baseline_phase).get("settle_off", [])
    rows: list[dict[str, object]] = []
    for run_index, (start, end) in enumerate(runs):
        indices = np.arange(start, end + 1)
        joint_error = np.asarray(actual_joint[indices], dtype=np.float64) - np.asarray(plan.absolute_joint_targets[indices], dtype=np.float64)
        tcp_error = np.linalg.norm(np.asarray(actual_tcp[indices]) - np.asarray(plan.expected_tcp_positions[indices]), axis=1)
        split = max(1, len(indices) // 2)
        first = joint_error[:split]
        second = joint_error[split:] if split < len(indices) else joint_error[-1:]
        first_rmse = float(np.sqrt(np.mean(first**2)))
        second_rmse = float(np.sqrt(np.mean(second**2)))
        zero_crossings = int(sum(np.count_nonzero(np.diff(np.sign(joint_error[:, joint])) != 0) for joint in range(5)))
        velocity = np.asarray(actual_velocity[indices], dtype=np.float64)
        velocity_reversals = int(sum(np.count_nonzero(np.diff(np.sign(velocity[:, joint])) != 0) for joint in range(5)))
        end_error = np.abs(joint_error[-1])
        rows.append({
            "settle_index": run_index,
            "first_step": start,
            "last_step": end,
            "step_count": len(indices),
            "preceded_by_turn": start > 0 and str(plan.baseline_phase[start - 1]) == "turn_off",
            "tracking_error_peak": float(np.max(np.abs(joint_error))),
            "first_half_rmse": first_rmse,
            "second_half_rmse": second_rmse,
            "second_half_not_worse": second_rmse <= first_rmse + 1.0e-12,
            "tracking_error_zero_crossing_count": zero_crossings,
            "actual_joint_velocity_sign_reversal_count": velocity_reversals,
            "end_tcp_error_m": float(tcp_error[-1]),
            "end_prismatic_error_max_m": float(np.max(end_error[:3])),
            "end_revolute_error_max_rad": float(np.max(end_error[3:])),
            "sustained_oscillation": bool(second_rmse > first_rmse + 1.0e-12),
        })
    return rows


def turn_tracking_rows(plan, actual_joint: np.ndarray, actual_velocity: np.ndarray, actual_tcp: np.ndarray, lower: np.ndarray, upper: np.ndarray, settle_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    runs = identify_phase_runs(plan.baseline_phase).get("turn_off", [])
    rows: list[dict[str, object]] = []
    for turn_index, (start, end) in enumerate(runs):
        indices = np.arange(start, end + 1)
        joint_error = np.asarray(actual_joint[indices], dtype=np.float64) - np.asarray(plan.absolute_joint_targets[indices], dtype=np.float64)
        tcp_error = np.linalg.norm(np.asarray(actual_tcp[indices]) - np.asarray(plan.expected_tcp_positions[indices]), axis=1)
        velocity = np.asarray(actual_velocity[indices], dtype=np.float64)
        acceleration = np.diff(velocity, axis=0) / np.asarray(plan.step_dt[indices[1:]], dtype=np.float64)[:, None]
        command_delta = np.diff(np.asarray(plan.absolute_joint_targets[indices], dtype=np.float64), axis=0)
        actual_delta = np.diff(np.asarray(actual_joint[indices], dtype=np.float64), axis=0)
        next_settle = next((row for row in settle_rows if row["first_step"] == end + 1), None)
        rows.append({
            "turn_index": turn_index,
            "first_step": start,
            "last_step": end,
            "step_count": len(indices),
            "start_command_joint": plan.absolute_joint_targets[start].tolist(),
            "end_command_joint": plan.absolute_joint_targets[end].tolist(),
            "start_actual_joint": actual_joint[start].tolist(),
            "end_actual_joint": actual_joint[end].tolist(),
            "tcp_rmse_m": float(np.sqrt(np.mean(tcp_error**2))),
            "tcp_max_m": float(np.max(tcp_error)),
            "prismatic_error_max_m": float(np.max(np.abs(joint_error[:, :3]))),
            "revolute_error_max_rad": float(np.max(np.abs(joint_error[:, 3:]))),
            "joint_velocity_peak": np.max(np.abs(velocity), axis=0).tolist(),
            "joint_acceleration_peak": np.max(np.abs(acceleration), axis=0).tolist() if len(acceleration) else [0.0] * 5,
            "joint_limit_touched": bool(np.any(actual_joint[indices] <= lower + 1.0e-6) or np.any(actual_joint[indices] >= upper - 1.0e-6)),
            "abnormal_direction_reversal_count": int(np.count_nonzero(command_delta * actual_delta < -1.0e-10)),
            "following_settle_index": None if next_settle is None else next_settle["settle_index"],
            "following_settle_converged": bool(next_settle and next_settle["second_half_not_worse"] and not next_settle["sustained_oscillation"]),
        })
    return rows


def validate_m63a(*, same: Mapping[str, object], lag: Mapping[str, object], lanes: list[Mapping[str, object]], turns: list[Mapping[str, object]], settles: list[Mapping[str, object]], completed_steps: int, deposition_updates: int, plan_request: np.ndarray, actual_request: np.ndarray, enabled: np.ndarray, effective: np.ndarray, thickness: np.ndarray, finite: bool, terminated: bool, collision: bool, limit_violation: bool, reset_pass: bool, full_region_not_full_part: bool) -> dict[str, object]:
    full_joint = same["full_joint"]
    checks = {
        "reset": reset_pass,
        "completed_1623_steps": completed_steps == FROZEN_TOTAL_STEPS,
        "deposition_update_once_per_step": deposition_updates == FROZEN_TOTAL_STEPS,
        "plan_request_preserved_1360": int(np.count_nonzero(plan_request)) == FROZEN_SPRAY_STEPS,
        "actual_request_zero": not np.any(actual_request),
        "enabled_zero": not np.any(enabled),
        "effective_zero": not np.any(effective),
        "thickness_zero": float(np.max(np.abs(thickness))) == 0.0 and float(np.sum(np.abs(thickness))) == 0.0,
        "finite": finite,
        "no_termination": not terminated,
        "no_collision": not collision,
        "no_limit_violation": not limit_violation,
        "prismatic_full_rmse": all(item["rmse"] <= 0.02 for item in full_joint[:3]),
        "prismatic_full_max": all(item["max_abs_error"] <= 0.05 for item in full_joint[:3]),
        "revolute_full_rmse": all(item["rmse"] <= 0.02 for item in full_joint[3:]),
        "revolute_full_max": all(item["max_abs_error"] <= 0.05 for item in full_joint[3:]),
        "five_lanes": len(lanes) == FROZEN_LANE_COUNT,
        "lane_tcp_rmse": all(row["tcp_rmse_m"] <= 0.01 for row in lanes),
        "lane_tcp_max": all(row["tcp_max_m"] <= 0.02 for row in lanes),
        "lane_cross_track": all(row["cross_track_error_max_m"] <= 0.01 for row in lanes),
        "lane_standoff": all(row["standoff_error_max_m"] <= 0.03 for row in lanes),
        "lane_axis": all(row["axis_error_max_deg"] <= 2.0 for row in lanes),
        "lane_direction": all(row["direction_reversal_count"] == 0 for row in lanes),
        "lane_median_speed": all(row["median_speed_relative_error"] <= 0.10 for row in lanes),
        "lane_speed_95_percent": all(row["speed_within_20_percent_ratio"] >= 0.95 for row in lanes),
        "four_turns": len(turns) == 4,
        "turn_tcp": all(row["tcp_max_m"] <= 0.05 for row in turns),
        "turn_prismatic": all(row["prismatic_error_max_m"] <= 0.05 for row in turns),
        "turn_revolute": all(row["revolute_error_max_rad"] <= 0.05 for row in turns),
        "turns_followed_by_converged_settle": all(row["following_settle_converged"] for row in turns),
        "settle_tcp": all(row["end_tcp_error_m"] <= 0.01 for row in settles),
        "settle_prismatic": all(row["end_prismatic_error_max_m"] <= 0.005 for row in settles),
        "settle_revolute": all(row["end_revolute_error_max_rad"] <= 0.005 for row in settles),
        "settle_not_worse": all(row["second_half_not_worse"] for row in settles),
        "no_sustained_oscillation": not any(row["sustained_oscillation"] for row in settles),
        "same_step_timing_valid": not bool(lag["timing_comparison"]["lag_clearly_better"]),
        "full_region_not_full_part": full_region_not_full_part,
    }
    failed = [name for name, passed in checks.items() if not passed]
    return {
        "status": "PASS" if not failed else "FAIL",
        "checks": checks,
        "failed_checks": failed,
        "recommendation": "allow_m63b" if not failed else "do_not_allow_m63b",
        "m63b_started": False,
        "frozen_plan_hash": FROZEN_PLAN_HASH,
    }


def classify_failure(validation: Mapping[str, object], lag: Mapping[str, object]) -> list[str]:
    failed = set(validation.get("failed_checks", []))
    categories: list[str] = []
    mapping = {
        "reset": "A_reset_mismatch",
        "same_step_timing_valid": "C_same_step_command_timing_mismatch",
        "lane_tcp_rmse": "D_straight_lane_tracking_error",
        "lane_tcp_max": "D_straight_lane_tracking_error",
        "four_turns": "E_turn_trajectory_too_aggressive",
        "turn_tcp": "E_turn_trajectory_too_aggressive",
        "turns_followed_by_converged_settle": "F_settle_duration_insufficient",
        "settle_not_worse": "F_settle_duration_insufficient",
        "no_sustained_oscillation": "G_sustained_actuator_oscillation",
        "no_limit_violation": "I_joint_limit_violation",
        "no_collision": "J_collision_or_safety_termination",
        "no_termination": "J_collision_or_safety_termination",
        "thickness_zero": "K_unexpected_deposition_during_dry_run",
    }
    for check, category in mapping.items():
        if check in failed and category not in categories:
            categories.append(category)
    if lag.get("timing_comparison", {}).get("lag_clearly_better") and "C_same_step_command_timing_mismatch" not in categories:
        categories.append("C_same_step_command_timing_mismatch")
    return categories or ([] if not failed else ["M_cannot_determine"])
