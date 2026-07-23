"""Pure NumPy metrics for Gate M5.5 diagnostic physical replay.

This module deliberately has no Isaac Lab dependency.  It compares the source
post-step state archived by M5.3 with a fresh M5.5 post-step rollout and keeps
all phase masks explicit so replay reports cannot accidentally substitute
command tracking error for source-versus-replay error.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


PRISMATIC_JOINT_COUNT = 3
SPRAY_PHASE = "spray_line"


def input_array_equality(
    archived: Mapping[str, np.ndarray],
    replayed: Mapping[str, np.ndarray],
) -> dict[str, bool]:
    """Require bitwise/value identity for all replay-driving arrays."""

    names = (
        "absolute_joint_target",
        "spray_request",
        "timestamps",
        "step_dt",
        "diagnostic_phase",
    )
    missing = [name for name in names if name not in archived or name not in replayed]
    if missing:
        raise ValueError(f"missing replay input arrays: {missing}")
    return {
        name: bool(np.array_equal(np.asarray(archived[name]), np.asarray(replayed[name])))
        for name in names
    }


def _as_float(value: np.ndarray, *, ndim: int | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"expected {ndim} dimensions, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("metric input contains NaN or Inf")
    return array


def _mask(values: np.ndarray, selection: np.ndarray | None) -> np.ndarray:
    if selection is None:
        result = np.ones(len(values), dtype=bool)
    else:
        result = np.asarray(selection, dtype=bool).reshape(-1)
    if len(result) != len(values) or not np.any(result):
        raise ValueError("metric mask is empty or has the wrong length")
    return result


def scalar_error_metrics(
    reference: np.ndarray,
    replay: np.ndarray,
    selection: np.ndarray | None = None,
) -> dict[str, float]:
    """Return signed and absolute scalar error statistics."""

    expected = _as_float(reference)
    actual = _as_float(replay)
    if expected.shape != actual.shape:
        raise ValueError(f"reference/replay shape mismatch: {expected.shape} != {actual.shape}")
    chosen = _mask(expected, selection)
    error = actual[chosen] - expected[chosen]
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "max_abs": float(np.max(np.abs(error))),
        "mean": float(np.mean(error)),
        "final": float(error[-1]),
    }


def vector_distance_metrics(
    reference: np.ndarray,
    replay: np.ndarray,
    selection: np.ndarray | None = None,
) -> dict[str, float]:
    expected = _as_float(reference, ndim=2)
    actual = _as_float(replay, ndim=2)
    if expected.shape != actual.shape:
        raise ValueError(f"reference/replay shape mismatch: {expected.shape} != {actual.shape}")
    chosen = _mask(expected, selection)
    distance = np.linalg.norm(actual[chosen] - expected[chosen], axis=1)
    return {
        "rmse_m": float(np.sqrt(np.mean(distance**2))),
        "max_m": float(np.max(distance)),
        "mean_m": float(np.mean(distance)),
        "final_m": float(distance[-1]),
    }


def axis_angle_error_deg(reference: np.ndarray, replay: np.ndarray) -> np.ndarray:
    expected = _as_float(reference, ndim=2)
    actual = _as_float(replay, ndim=2)
    if expected.shape != actual.shape or expected.shape[1] != 3:
        raise ValueError("spray axes must have matching shape [N,3]")
    expected_norm = np.linalg.norm(expected, axis=1, keepdims=True)
    actual_norm = np.linalg.norm(actual, axis=1, keepdims=True)
    if np.any(expected_norm <= 0.0) or np.any(actual_norm <= 0.0):
        raise ValueError("spray axes must be non-zero")
    cosine = np.sum(expected / expected_norm * (actual / actual_norm), axis=1)
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _phase_masks(phases: np.ndarray) -> dict[str, np.ndarray]:
    phase = np.asarray(phases).astype(str).reshape(-1)
    result = {"full": np.ones(len(phase), dtype=bool)}
    for name in dict.fromkeys(phase.tolist()):
        result[name] = phase == name
    spray_indices = np.flatnonzero(phase == SPRAY_PHASE)
    if len(spray_indices) < 11:
        raise ValueError("spray_line must contain at least 11 samples for the interior metric")
    interior = np.zeros(len(phase), dtype=bool)
    interior[spray_indices[5:-5]] = True
    result["spray_line_interior"] = interior
    return result


def trajectory_replay_metrics(
    *,
    source_joint: np.ndarray,
    replay_joint: np.ndarray,
    source_tcp: np.ndarray,
    replay_tcp: np.ndarray,
    source_axis: np.ndarray,
    replay_axis: np.ndarray,
    diagnostic_phase: np.ndarray,
    step_dt: np.ndarray,
    surface_normal: Sequence[float],
    joint_names: Sequence[str] = ("move1", "move2", "move3", "rotate1", "rotate2"),
) -> dict[str, object]:
    """Compare source and replay post-step trajectories in each diagnostic phase."""

    expected_joint = _as_float(source_joint, ndim=2)
    actual_joint = _as_float(replay_joint, ndim=2)
    if expected_joint.shape != actual_joint.shape or expected_joint.shape[1] != len(joint_names):
        raise ValueError("joint trajectory shape or joint order mismatch")
    expected_tcp = _as_float(source_tcp, ndim=2)
    actual_tcp = _as_float(replay_tcp, ndim=2)
    if expected_tcp.shape != actual_tcp.shape or expected_tcp.shape != (len(expected_joint), 3):
        raise ValueError("TCP trajectory must have shape [N,3]")
    axis_error = axis_angle_error_deg(source_axis, replay_axis)
    dt = _as_float(step_dt).reshape(-1)
    if len(dt) != len(expected_joint) or np.any(dt <= 0.0):
        raise ValueError("step_dt must contain one positive value per trajectory sample")
    masks = _phase_masks(diagnostic_phase)
    report: dict[str, object] = {"phase": {}}
    for phase_name, selection in masks.items():
        per_joint = {
            str(name): scalar_error_metrics(expected_joint[:, index], actual_joint[:, index], selection)
            for index, name in enumerate(joint_names)
        }
        phase_axis = axis_error[selection]
        report["phase"][phase_name] = {
            "joint": per_joint,
            "tcp": vector_distance_metrics(expected_tcp, actual_tcp, selection),
            "spray_axis": {
                "rmse_deg": float(np.sqrt(np.mean(phase_axis**2))),
                "max_deg": float(np.max(phase_axis)),
                "mean_deg": float(np.mean(phase_axis)),
            },
        }

    full_joint_error = actual_joint - expected_joint
    prism = full_joint_error[:, :PRISMATIC_JOINT_COUNT]
    revolute = full_joint_error[:, PRISMATIC_JOINT_COUNT:]
    report["joint_groups"] = {
        "prismatic": {
            "rmse_m": float(np.sqrt(np.mean(prism**2))),
            "max_m": float(np.max(np.abs(prism))),
        },
        "revolute": {
            "rmse_rad": float(np.sqrt(np.mean(revolute**2))),
            "max_rad": float(np.max(np.abs(revolute))),
        },
    }

    spray = masks[SPRAY_PHASE]
    spray_source = expected_tcp[spray]
    delta_line = spray_source[-1] - spray_source[0]
    line_norm = float(np.linalg.norm(delta_line))
    if line_norm <= 0.0:
        raise ValueError("source spray_line has zero length")
    along_axis = delta_line / line_norm
    normal = np.asarray(surface_normal, dtype=np.float64).reshape(3)
    normal /= np.linalg.norm(normal)
    cross_axis = np.cross(normal, along_axis)
    cross_axis /= np.linalg.norm(cross_axis)
    difference = actual_tcp[spray] - spray_source
    along_difference = difference @ along_axis
    cross_difference = difference @ cross_axis
    standoff_difference = difference @ normal

    pair_mask = spray[1:] & spray[:-1]
    source_speed = np.linalg.norm(np.diff(expected_tcp, axis=0), axis=1) / dt[1:]
    replay_speed = np.linalg.norm(np.diff(actual_tcp, axis=0), axis=1) / dt[1:]
    source_velocity = np.diff(expected_tcp, axis=0)[pair_mask]
    replay_velocity = np.diff(actual_tcp, axis=0)[pair_mask]
    direction_dot = np.sum(source_velocity * replay_velocity, axis=1)
    report["spray_geometry"] = {
        "along_track_difference": scalar_error_metrics(
            np.zeros_like(along_difference), along_difference
        ),
        "cross_track_difference": scalar_error_metrics(
            np.zeros_like(cross_difference), cross_difference
        ),
        "standoff_difference": scalar_error_metrics(
            np.zeros_like(standoff_difference), standoff_difference
        ),
        "speed_difference": scalar_error_metrics(
            source_speed[pair_mask], replay_speed[pair_mask]
        ),
        "source_speed_mean_m_per_s": float(np.mean(source_speed[pair_mask])),
        "replay_speed_mean_m_per_s": float(np.mean(replay_speed[pair_mask])),
        "direction_reversed": bool(np.any(direction_dot < 0.0)),
    }
    return report


def connected_components_4(mask: np.ndarray) -> int:
    remaining = np.asarray(mask, dtype=bool).copy()
    if remaining.ndim != 2:
        raise ValueError("connected-component mask must be two-dimensional")
    count = 0
    rows, columns = remaining.shape
    while np.any(remaining):
        start = tuple(np.argwhere(remaining)[0])
        remaining[start] = False
        stack = [start]
        count += 1
        while stack:
            row, column = stack.pop()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = row + dr, column + dc
                if 0 <= nr < rows and 0 <= nc < columns and remaining[nr, nc]:
                    remaining[nr, nc] = False
                    stack.append((nr, nc))
    return count


def thickness_replay_metrics(
    *,
    source_thickness: np.ndarray,
    replay_thickness: np.ndarray,
    cell_positions: np.ndarray,
    grid_shape: Sequence[int],
    valid_mask: np.ndarray,
    target_mask: np.ndarray,
    hard_forbidden_mask: np.ndarray,
) -> dict[str, float | int]:
    source = _as_float(source_thickness).reshape(-1)
    replay = _as_float(replay_thickness).reshape(-1)
    positions = _as_float(cell_positions, ndim=2)
    if source.shape != replay.shape or positions.shape != (len(source), 3):
        raise ValueError("thickness and cell-position shapes disagree")
    valid = np.asarray(valid_mask, dtype=bool).reshape(-1)
    target = np.asarray(target_mask, dtype=bool).reshape(-1)
    forbidden = np.asarray(hard_forbidden_mask, dtype=bool).reshape(-1)
    if any(len(mask) != len(source) for mask in (valid, target, forbidden)):
        raise ValueError("surface masks and thickness shapes disagree")
    difference = replay - source
    source_affected = source > 0.0
    replay_affected = replay > 0.0
    union = np.count_nonzero(source_affected | replay_affected)
    source_sum = float(np.sum(source))
    replay_sum = float(np.sum(replay))
    if not np.any(source_affected):
        raise ValueError("source diagnostic archive has no deposited cells")
    source_centroid = np.average(positions[source_affected], axis=0, weights=source[source_affected])
    replay_centroid = (
        np.average(positions[replay_affected], axis=0, weights=replay[replay_affected])
        if np.any(replay_affected)
        else source_centroid + np.asarray((1.0e9, 0.0, 0.0))
    )
    return {
        "rmse": float(np.sqrt(np.mean(difference**2))),
        "max_abs_difference": float(np.max(np.abs(difference))),
        "source_total": source_sum,
        "replay_total": replay_sum,
        "total_relative_difference": abs(replay_sum - source_sum) / max(abs(source_sum), 1.0e-12),
        "affected_cell_jaccard": float(
            np.count_nonzero(source_affected & replay_affected) / max(union, 1)
        ),
        "deposition_centroid_distance_m": float(np.linalg.norm(replay_centroid - source_centroid)),
        "hard_forbidden_deposition": float(np.sum(replay[forbidden])),
        "invalid_deposition": float(np.sum(replay[~valid])),
        "non_target_deposition": float(np.sum(replay[~target])),
        "connected_components": connected_components_4(
            replay_affected.reshape(tuple(int(value) for value in grid_shape))
        ),
    }


def phase_deposition_metrics(
    diagnostic_phase: np.ndarray,
    delta_per_step: np.ndarray,
    spray_request: np.ndarray,
    spray_enabled: np.ndarray,
    spray_effective: np.ndarray,
) -> dict[str, dict[str, float | int]]:
    phases = np.asarray(diagnostic_phase).astype(str).reshape(-1)
    delta = _as_float(delta_per_step, ndim=2)
    if len(phases) != len(delta):
        raise ValueError("phase and deposition step counts disagree")
    sequences = [np.asarray(value, dtype=bool).reshape(-1) for value in (spray_request, spray_enabled, spray_effective)]
    if any(len(value) != len(phases) for value in sequences):
        raise ValueError("spray sequence and phase counts disagree")
    result: dict[str, dict[str, float | int]] = {}
    for phase_name in dict.fromkeys(phases.tolist()):
        selected = phases == phase_name
        result[phase_name] = {
            "deposition_sum": float(np.sum(delta[selected])),
            "max_step_cell": float(np.max(delta[selected])),
            "request_steps": int(np.count_nonzero(sequences[0][selected])),
            "enabled_steps": int(np.count_nonzero(sequences[1][selected])),
            "effective_steps": int(np.count_nonzero(sequences[2][selected])),
        }
    return result


def exact_recompute_metrics(
    online_thickness: np.ndarray,
    offline_thickness: np.ndarray,
    online_effective: np.ndarray,
    offline_effective: np.ndarray,
) -> dict[str, float | bool]:
    online = _as_float(online_thickness).reshape(-1)
    offline = _as_float(offline_thickness).reshape(-1)
    if online.shape != offline.shape:
        raise ValueError("online/offline thickness shapes disagree")
    difference = offline - online
    return {
        "rmse": float(np.sqrt(np.mean(difference**2))),
        "max_abs_error": float(np.max(np.abs(difference))),
        "affected_set_equal": bool(np.array_equal(online > 0.0, offline > 0.0)),
        "spray_effective_equal": bool(
            np.array_equal(
                np.asarray(online_effective, dtype=bool),
                np.asarray(offline_effective, dtype=bool),
            )
        ),
        "final_cellwise_equal": bool(np.array_equal(online, offline)),
    }


def replay_gate_checks(
    trajectory: Mapping[str, object],
    thickness: Mapping[str, object],
    exact: Mapping[str, object],
    phase_deposition: Mapping[str, Mapping[str, object]],
) -> dict[str, bool]:
    """Apply the fixed M5.5 acceptance thresholds without mutating metrics."""

    joint = trajectory["joint_groups"]
    phase = trajectory["phase"]
    per_joint = list(phase["full"]["joint"].values())
    off_phases = [name for name in phase_deposition if name != SPRAY_PHASE]
    return {
        "prismatic_joint_rmse": all(
            float(item["rmse"]) < 0.001 for item in per_joint[:PRISMATIC_JOINT_COUNT]
        ),
        "prismatic_joint_max": all(
            float(item["max_abs"]) < 0.003 for item in per_joint[:PRISMATIC_JOINT_COUNT]
        ),
        "revolute_joint_rmse": all(
            float(item["rmse"]) < 0.001 for item in per_joint[PRISMATIC_JOINT_COUNT:]
        ),
        "revolute_joint_max": all(
            float(item["max_abs"]) < 0.003 for item in per_joint[PRISMATIC_JOINT_COUNT:]
        ),
        "tcp_rmse": float(phase["full"]["tcp"]["rmse_m"]) < 0.001,
        "tcp_max": float(phase["full"]["tcp"]["max_m"]) < 0.003,
        "spray_axis": float(phase["full"]["spray_axis"]["max_deg"]) < 0.5,
        "thickness_rmse": float(thickness["rmse"]) < 0.005,
        "thickness_max": float(thickness["max_abs_difference"]) < 0.02,
        "total_deposition": float(thickness["total_relative_difference"]) < 0.01,
        "affected_jaccard": float(thickness["affected_cell_jaccard"]) >= 0.99,
        "centroid": float(thickness["deposition_centroid_distance_m"]) < 0.005,
        "hard_forbidden_zero": float(thickness["hard_forbidden_deposition"]) == 0.0,
        "invalid_zero": float(thickness["invalid_deposition"]) == 0.0,
        "non_target_zero": float(thickness["non_target_deposition"]) == 0.0,
        "single_component": int(thickness["connected_components"]) == 1,
        "request_count": int(phase_deposition[SPRAY_PHASE]["request_steps"]) == 260,
        "enabled_count": int(phase_deposition[SPRAY_PHASE]["enabled_steps"]) == 260,
        "effective_count": int(phase_deposition[SPRAY_PHASE]["effective_steps"]) == 260,
        "off_phase_zero": all(
            float(phase_deposition[name]["deposition_sum"]) == 0.0 for name in off_phases
        ),
        "offline_rmse": float(exact["rmse"]) <= 1.0e-7,
        "offline_max": float(exact["max_abs_error"]) <= 1.0e-6,
        "offline_affected": bool(exact["affected_set_equal"]),
        "offline_effective": bool(exact["spray_effective_equal"]),
        "offline_final": bool(exact["final_cellwise_equal"]),
    }
