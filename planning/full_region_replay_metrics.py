"""Pure NumPy comparison metrics for Gate M6.4 full-region replay."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from planning.diagnostic_replay_metrics import axis_angle_error_deg


def exact_array_report(source: np.ndarray, replay: np.ndarray) -> dict[str, object]:
    expected = np.asarray(source)
    actual = np.asarray(replay)
    if expected.shape != actual.shape:
        raise ValueError(f"source/replay shape mismatch: {expected.shape} != {actual.shape}")
    if expected.dtype != actual.dtype:
        raise ValueError(f"source/replay dtype mismatch: {expected.dtype} != {actual.dtype}")
    numeric = np.issubdtype(expected.dtype, np.number)
    difference = actual.astype(np.float64) - expected.astype(np.float64) if numeric else None
    return {
        "shape": list(expected.shape),
        "dtype": str(expected.dtype),
        "array_equal": bool(np.array_equal(expected, actual)),
        "different_elements": int(np.count_nonzero(expected != actual)),
        "rmse": float(np.sqrt(np.mean(difference**2))) if numeric else None,
        "max_abs_error": float(np.max(np.abs(difference))) if numeric else None,
    }


def _selection_metrics(
    source_joint: np.ndarray,
    replay_joint: np.ndarray,
    source_tcp: np.ndarray,
    replay_tcp: np.ndarray,
    source_axis: np.ndarray,
    replay_axis: np.ndarray,
    selection: np.ndarray,
    joint_names: Sequence[str],
) -> dict[str, object]:
    chosen = np.asarray(selection, dtype=bool)
    if not np.any(chosen):
        raise ValueError("full-region replay selection is empty")
    joint_error = replay_joint[chosen].astype(np.float64) - source_joint[chosen].astype(np.float64)
    tcp_distance = np.linalg.norm(
        replay_tcp[chosen].astype(np.float64) - source_tcp[chosen].astype(np.float64), axis=1
    )
    axis_error = axis_angle_error_deg(source_axis[chosen], replay_axis[chosen])
    return {
        "sample_count": int(np.count_nonzero(chosen)),
        "joint": {
            str(name): {
                "rmse": float(np.sqrt(np.mean(joint_error[:, index] ** 2))),
                "max_abs_error": float(np.max(np.abs(joint_error[:, index]))),
            }
            for index, name in enumerate(joint_names)
        },
        "tcp": {
            "rmse_m": float(np.sqrt(np.mean(tcp_distance**2))),
            "max_m": float(np.max(tcp_distance)),
        },
        "spray_axis": {
            "rmse_deg": float(np.sqrt(np.mean(axis_error**2))),
            "max_deg": float(np.max(axis_error)),
        },
    }


def full_region_motion_metrics(
    *,
    source_joint: np.ndarray,
    replay_joint: np.ndarray,
    source_tcp: np.ndarray,
    replay_tcp: np.ndarray,
    source_axis: np.ndarray,
    replay_axis: np.ndarray,
    phase: np.ndarray,
    lane_index: np.ndarray,
    joint_names: Sequence[str] = ("move1", "move2", "move3", "rotate1", "rotate2"),
) -> dict[str, object]:
    arrays = tuple(np.asarray(value) for value in (
        source_joint, replay_joint, source_tcp, replay_tcp, source_axis, replay_axis,
    ))
    count = len(arrays[0])
    if any(len(value) != count for value in arrays) or arrays[0].shape != arrays[1].shape:
        raise ValueError("full-region motion arrays have inconsistent lengths or shapes")
    phases = np.asarray(phase).astype(str)
    lanes = np.asarray(lane_index, dtype=np.int32)
    if len(phases) != count or len(lanes) != count:
        raise ValueError("phase/lane arrays have inconsistent lengths")
    report: dict[str, object] = {
        "full": _selection_metrics(*arrays, np.ones(count, dtype=bool), joint_names),
        "phase": {},
        "lane": {},
    }
    for name in dict.fromkeys(phases.tolist()):
        report["phase"][name] = _selection_metrics(*arrays, phases == name, joint_names)
    for lane in sorted(int(value) for value in np.unique(lanes) if value >= 0):
        selection = (phases == "spray_lane") & (lanes == lane)
        report["lane"][str(lane)] = _selection_metrics(*arrays, selection, joint_names)
    full_joint_error = arrays[1].astype(np.float64) - arrays[0].astype(np.float64)
    report["joint_groups"] = {
        "prismatic": {
            "rmse_m": float(np.sqrt(np.mean(full_joint_error[:, :3] ** 2))),
            "max_m": float(np.max(np.abs(full_joint_error[:, :3]))),
        },
        "revolute": {
            "rmse_rad": float(np.sqrt(np.mean(full_joint_error[:, 3:] ** 2))),
            "max_rad": float(np.max(np.abs(full_joint_error[:, 3:]))),
        },
    }
    return report


def full_region_thickness_metrics(
    source: np.ndarray,
    replay: np.ndarray,
    *,
    positions: np.ndarray,
    masks: Mapping[str, np.ndarray],
) -> dict[str, object]:
    expected = np.asarray(source, dtype=np.float32).reshape(-1)
    actual = np.asarray(replay, dtype=np.float32).reshape(-1)
    points = np.asarray(positions, dtype=np.float64)
    if expected.shape != actual.shape or points.shape != (len(expected), 3):
        raise ValueError("full-region thickness/cell-position shape mismatch")
    difference = actual.astype(np.float64) - expected.astype(np.float64)
    expected_affected = expected > 0.0
    actual_affected = actual > 0.0
    union = int(np.count_nonzero(expected_affected | actual_affected))

    def centroid(values: np.ndarray, affected: np.ndarray) -> np.ndarray:
        if not np.any(affected):
            return np.full(3, np.nan)
        return np.average(points[affected], axis=0, weights=values[affected].astype(np.float64))

    expected_sum = float(np.sum(expected, dtype=np.float64))
    actual_sum = float(np.sum(actual, dtype=np.float64))
    expected_centroid = centroid(expected, expected_affected)
    actual_centroid = centroid(actual, actual_affected)
    result: dict[str, object] = {
        "array_equal": bool(np.array_equal(expected, actual)),
        "rmse": float(np.sqrt(np.mean(difference**2))),
        "max_abs_difference": float(np.max(np.abs(difference))),
        "source_total": expected_sum,
        "replay_total": actual_sum,
        "total_relative_difference": abs(actual_sum - expected_sum) / max(abs(expected_sum), 1.0e-12),
        "affected_cell_jaccard": float(
            np.count_nonzero(expected_affected & actual_affected) / max(union, 1)
        ),
        "centroid_distance_m": float(np.linalg.norm(actual_centroid - expected_centroid)),
    }
    for name in ("target", "seam", "neighbor", "forbidden", "invalid", "outside_allowed"):
        mask = np.asarray(masks[name], dtype=bool).reshape(-1)
        result[f"replay_{name}_deposition"] = float(np.sum(actual[mask], dtype=np.float64))
    return result


def full_region_replay_checks(
    *,
    command_equality: Mapping[str, bool],
    source_actual_equality: Mapping[str, bool],
    motion: Mapping[str, object],
    thickness: Mapping[str, object],
    exact: Mapping[str, object],
    spray: Mapping[str, object],
    runtime: Mapping[str, bool],
) -> dict[str, bool]:
    full = motion["full"]
    joint = full["joint"]
    ordered = [joint[name] for name in ("move1", "move2", "move3", "rotate1", "rotate2")]
    checks = {
        "command_arrays_exact": all(command_equality.values()),
        "source_actual_arrays_exact": all(source_actual_equality.values()),
        "prismatic_replay_rmse": all(item["rmse"] < 0.001 for item in ordered[:3]),
        "prismatic_replay_max": all(item["max_abs_error"] < 0.003 for item in ordered[:3]),
        "revolute_replay_rmse": all(item["rmse"] < 0.001 for item in ordered[3:]),
        "revolute_replay_max": all(item["max_abs_error"] < 0.003 for item in ordered[3:]),
        "tcp_replay_rmse": full["tcp"]["rmse_m"] < 0.001,
        "tcp_replay_max": full["tcp"]["max_m"] < 0.003,
        "spray_axis_replay": full["spray_axis"]["max_deg"] < 0.5,
        "thickness_exact": bool(thickness["array_equal"]),
        "thickness_rmse": thickness["rmse"] < 0.005,
        "thickness_max": thickness["max_abs_difference"] < 0.02,
        "total_deposition": thickness["total_relative_difference"] < 0.01,
        "affected_jaccard": thickness["affected_cell_jaccard"] >= 0.99,
        "centroid": thickness["centroid_distance_m"] < 0.005,
        "hard_forbidden_zero": thickness["replay_forbidden_deposition"] == 0.0,
        "invalid_zero": thickness["replay_invalid_deposition"] == 0.0,
        "outside_allowed_zero": thickness["replay_outside_allowed_deposition"] == 0.0,
        "request_1360": spray["request_count"] == 1360,
        "enabled_1360": spray["enabled_count"] == 1360,
        "effective_matches_source": bool(spray["effective_exact"]),
        "off_phase_zero": spray["off_phase_deposition_max"] == 0.0,
        "no_tail_spray": spray["first_off_step_deposition_max"] == 0.0,
        "offline_rmse": exact["rmse"] <= 1.0e-7,
        "offline_max": exact["max_abs_error"] <= 1.0e-6,
        "offline_affected": bool(exact["affected_set_equal"]),
        "offline_effective": bool(exact["spray_effective_equal"]),
        "offline_cellwise": bool(exact["final_cellwise_equal"]),
        **{name: bool(value) for name, value in runtime.items()},
    }
    return checks

