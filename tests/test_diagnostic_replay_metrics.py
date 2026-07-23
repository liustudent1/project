from __future__ import annotations

import numpy as np

from planning.diagnostic_replay_metrics import (
    exact_recompute_metrics,
    input_array_equality,
    phase_deposition_metrics,
    replay_gate_checks,
    thickness_replay_metrics,
    trajectory_replay_metrics,
)


def _trajectory_case(error: float = 0.0):
    count = 264
    phase = np.asarray(["home_off"] * 2 + ["spray_line"] * 260 + ["exit_off"] * 2)
    source_joint = np.zeros((count, 5), dtype=np.float32)
    replay_joint = source_joint.copy()
    replay_joint[:, 0] += error
    source_tcp = np.zeros((count, 3), dtype=np.float32)
    source_tcp[:, 0] = np.arange(count, dtype=np.float32) * 0.001
    replay_tcp = source_tcp.copy()
    replay_tcp[:, 2] += error
    axis = np.tile(np.asarray((0.0, 1.0, 0.0), dtype=np.float32), (count, 1))
    metrics = trajectory_replay_metrics(
        source_joint=source_joint,
        replay_joint=replay_joint,
        source_tcp=source_tcp,
        replay_tcp=replay_tcp,
        source_axis=axis,
        replay_axis=axis.copy(),
        diagnostic_phase=phase,
        step_dt=np.full(count, 0.02, dtype=np.float32),
        surface_normal=(0.0, 1.0, 0.0),
    )
    return phase, metrics


def _thickness_case(replay_delta: float = 0.0):
    source = np.zeros((4, 4), dtype=np.float32)
    source[1:3, 1:3] = 1.0
    replay = source.copy()
    replay[1, 1] += replay_delta
    x, z = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
    positions = np.column_stack((x.reshape(-1), np.zeros(16), z.reshape(-1)))
    metrics = thickness_replay_metrics(
        source_thickness=source,
        replay_thickness=replay,
        cell_positions=positions,
        grid_shape=(4, 4),
        valid_mask=np.ones((4, 4), dtype=bool),
        target_mask=np.ones((4, 4), dtype=bool),
        hard_forbidden_mask=np.zeros((4, 4), dtype=bool),
    )
    return source, replay, metrics


def test_trajectory_reports_full_phase_and_spray_interior() -> None:
    _phase, metrics = _trajectory_case(error=0.0005)
    assert {"full", "home_off", "spray_line", "exit_off", "spray_line_interior"}.issubset(
        metrics["phase"]
    )
    assert metrics["phase"]["full"]["joint"]["move1"]["max_abs"] == np.float32(
        0.0005
    )
    assert metrics["phase"]["spray_line_interior"]["tcp"]["max_m"] < 0.001
    assert metrics["phase"]["full"]["spray_axis"]["max_deg"] == 0.0
    assert metrics["spray_geometry"]["direction_reversed"] is False


def test_phase_deposition_and_exact_semantics() -> None:
    phase, _metrics = _trajectory_case()
    request = phase == "spray_line"
    delta = np.zeros((len(phase), 4), dtype=np.float32)
    delta[request, 0] = 0.1
    report = phase_deposition_metrics(phase, delta, request, request, request)
    assert report["spray_line"]["request_steps"] == 260
    assert report["spray_line"]["deposition_sum"] > 0.0
    assert report["home_off"]["deposition_sum"] == 0.0
    exact = exact_recompute_metrics(
        np.asarray((0.0, 1.0), dtype=np.float32),
        np.asarray((0.0, 1.0), dtype=np.float32),
        request,
        request.copy(),
    )
    assert exact == {
        "rmse": 0.0,
        "max_abs_error": 0.0,
        "affected_set_equal": True,
        "spray_effective_equal": True,
        "final_cellwise_equal": True,
    }


def test_gate_thresholds_pass_and_reject_replay_drift() -> None:
    phase, good_trajectory = _trajectory_case(error=0.0005)
    source, _replay, good_thickness = _thickness_case()
    request = phase == "spray_line"
    delta = np.zeros((len(phase), 16), dtype=np.float32)
    delta[request, 5] = 0.01
    phase_metrics = phase_deposition_metrics(phase, delta, request, request, request)
    exact = exact_recompute_metrics(source, source.copy(), request, request.copy())
    checks = replay_gate_checks(good_trajectory, good_thickness, exact, phase_metrics)
    assert all(checks.values())

    _phase, bad_trajectory = _trajectory_case(error=0.004)
    _source, _bad, bad_thickness = _thickness_case(replay_delta=0.1)
    failed = replay_gate_checks(bad_trajectory, bad_thickness, exact, phase_metrics)
    assert failed["prismatic_joint_max"] is False
    assert failed["tcp_max"] is False
    assert failed["thickness_max"] is False


def test_off_phase_deposition_fails_gate() -> None:
    phase, trajectory = _trajectory_case()
    source, _replay, thickness = _thickness_case()
    request = phase == "spray_line"
    delta = np.zeros((len(phase), 16), dtype=np.float32)
    delta[request, 5] = 0.01
    delta[0, 5] = 0.01
    phase_metrics = phase_deposition_metrics(phase, delta, request, request, request)
    exact = exact_recompute_metrics(source, source.copy(), request, request.copy())
    assert replay_gate_checks(trajectory, thickness, exact, phase_metrics)["off_phase_zero"] is False


def test_input_array_equality_is_strict_for_all_replay_inputs() -> None:
    archived = {
        "absolute_joint_target": np.zeros((3, 5), dtype=np.float32),
        "spray_request": np.asarray((False, True, False)),
        "timestamps": np.asarray((0.0, 0.02, 0.04), dtype=np.float32),
        "step_dt": np.full(3, 0.02, dtype=np.float32),
        "diagnostic_phase": np.asarray(("home_off", "spray_line", "exit_off")),
    }
    replayed = {name: value.copy() for name, value in archived.items()}
    assert all(input_array_equality(archived, replayed).values())
    replayed["timestamps"][1] += np.float32(1.0e-4)
    checks = input_array_equality(archived, replayed)
    assert checks["timestamps"] is False
    assert all(checks[name] for name in checks if name != "timestamps")
