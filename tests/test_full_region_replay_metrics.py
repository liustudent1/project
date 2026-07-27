from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pytest

from planning.full_region_replay_metrics import (
    exact_array_report,
    full_region_motion_metrics,
    full_region_replay_checks,
    full_region_thickness_metrics,
)
from scripts.finalize_m64_physical_replay import finalize


def _motion(count: int = 12):
    joint = np.zeros((count, 5), dtype=np.float32)
    tcp = np.column_stack((np.arange(count, dtype=np.float32), np.zeros(count), np.zeros(count)))
    axis = np.tile(np.asarray([[1.0, 0.0, 0.0]], np.float32), (count, 1))
    phase = np.asarray(["spray_lane"] * 6 + ["turn_off"] * 6)
    lane = np.asarray([0] * 6 + [-1] * 6, dtype=np.int32)
    return joint, tcp, axis, phase, lane


def test_exact_array_report_detects_bitwise_equality() -> None:
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    report = exact_array_report(values, values.copy())
    assert report["array_equal"] is True
    assert report["different_elements"] == 0
    assert report["max_abs_error"] == 0.0


def test_exact_array_report_rejects_dtype_drift() -> None:
    with pytest.raises(ValueError, match="dtype mismatch"):
        exact_array_report(np.zeros(2, np.float32), np.zeros(2, np.float64))


def test_motion_metrics_report_full_phase_and_lane() -> None:
    joint, tcp, axis, phase, lane = _motion()
    report = full_region_motion_metrics(
        source_joint=joint,
        replay_joint=joint.copy(),
        source_tcp=tcp,
        replay_tcp=tcp.copy(),
        source_axis=axis,
        replay_axis=axis.copy(),
        phase=phase,
        lane_index=lane,
    )
    assert report["full"]["tcp"]["max_m"] == 0.0
    assert set(report["phase"]) == {"spray_lane", "turn_off"}
    assert set(report["lane"]) == {"0"}
    assert report["joint_groups"]["prismatic"]["rmse_m"] == 0.0


def test_motion_metrics_detects_nonzero_tcp_and_joint_error() -> None:
    joint, tcp, axis, phase, lane = _motion()
    replay_joint = joint.copy(); replay_joint[:, 0] = np.float32(0.001)
    replay_tcp = tcp.copy(); replay_tcp[:, 1] = np.float32(0.002)
    report = full_region_motion_metrics(
        source_joint=joint, replay_joint=replay_joint,
        source_tcp=tcp, replay_tcp=replay_tcp,
        source_axis=axis, replay_axis=axis,
        phase=phase, lane_index=lane,
    )
    assert report["full"]["joint"]["move1"]["max_abs_error"] > 0.0
    assert report["full"]["tcp"]["max_m"] == pytest.approx(0.002)


def test_thickness_metrics_preserve_masks_and_centroid() -> None:
    thickness = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    positions = np.asarray([[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]], dtype=np.float32)
    masks = {
        "target": np.asarray([False, True, True, False]),
        "seam": np.zeros(4, bool), "neighbor": np.zeros(4, bool),
        "forbidden": np.zeros(4, bool), "invalid": np.zeros(4, bool),
        "outside_allowed": np.zeros(4, bool),
    }
    report = full_region_thickness_metrics(thickness, thickness.copy(), positions=positions, masks=masks)
    assert report["array_equal"] is True
    assert report["rmse"] == 0.0
    assert report["affected_cell_jaccard"] == 1.0
    assert report["centroid_distance_m"] == 0.0


def test_replay_checks_accept_exact_full_region_reproduction() -> None:
    joint, tcp, axis, phase, lane = _motion()
    motion = full_region_motion_metrics(
        source_joint=joint, replay_joint=joint,
        source_tcp=tcp, replay_tcp=tcp,
        source_axis=axis, replay_axis=axis,
        phase=phase, lane_index=lane,
    )
    checks = full_region_replay_checks(
        command_equality={"all": True},
        source_actual_equality={"all": True},
        motion=motion,
        thickness={
            "array_equal": True, "rmse": 0.0, "max_abs_difference": 0.0,
            "total_relative_difference": 0.0, "affected_cell_jaccard": 1.0,
            "centroid_distance_m": 0.0, "replay_forbidden_deposition": 0.0,
            "replay_invalid_deposition": 0.0, "replay_outside_allowed_deposition": 0.0,
        },
        exact={
            "rmse": 0.0, "max_abs_error": 0.0, "affected_set_equal": True,
            "spray_effective_equal": True, "final_cellwise_equal": True,
        },
        spray={
            "request_count": 1360, "enabled_count": 1360, "effective_exact": True,
            "off_phase_deposition_max": 0.0, "first_off_step_deposition_max": 0.0,
        },
        runtime={"runtime_contract": True},
    )
    assert all(checks.values())


def test_m64_script_accepts_only_archive_and_keeps_actual_out_of_commands() -> None:
    source = (Path(__file__).resolve().parents[1] / "scripts" / "run_m64_full_region_physical_replay.py").read_text(encoding="utf-8")
    assert '_pre_parser.add_argument("--archive-dir", required=True)' in source
    assert "--plan-root" not in source
    assert "--source-dir" not in source
    assert 'command = LOADED_ARCHIVE.command_plan' in source
    assert 'source = LOADED_ARCHIVE.source_rollout' in source
    assert 'command["absolute_joint_targets"][step]' in source
    assert 'source["actual_joint_positions"]' not in source.split("for step in range(count):", 1)[1].split("online =", 1)[0]


def test_m64_script_declares_all_required_outputs() -> None:
    source = (Path(__file__).resolve().parents[1] / "scripts" / "run_m64_full_region_physical_replay.py").read_text(encoding="utf-8")
    for name in (
        "replay_rollout.npz", "source_reference.npz", "source_thickness_online.npy",
        "replay_thickness_online.npy", "replay_thickness_offline_exact.npy",
        "source_vs_replay_motion.json", "source_vs_replay_thickness.json",
        "replay_offline_exact_metrics.json", "replay_quality_metrics.json",
        "replay_boundary_signature.npz", "replay_validation.json",
        "replay_stdout.txt", "replay_stderr.txt", "replay_environment.json",
        "error_scan.json", "execution_counter.json",
    ):
        assert name in source


def test_m64_post_exit_finalizer_scans_and_marks_closed(tmp_path: Path) -> None:
    replay = tmp_path / "replay_001"; replay.mkdir()
    kit = tmp_path / "kit"; kit.mkdir()
    now = datetime.now(timezone.utc).isoformat()
    (replay / "replay_validation.json").write_text(
        json.dumps({"status": "PASS", "failed_checks": [], "checks": {"runtime": True}}),
        encoding="utf-8",
    )
    (replay / "replay_environment.json").write_text(
        json.dumps({"replay_process": {"started_utc": now, "ended_utc": now}}),
        encoding="utf-8",
    )
    (replay / "replay_stdout.txt").write_text("M6.4 PASS\n", encoding="utf-8")
    (replay / "replay_stderr.txt").write_text("", encoding="utf-8")
    (kit / "kit_test.log").write_text("local replay complete\n", encoding="utf-8")
    result = finalize(replay, process_exit_code=0, kit_log_root=kit)
    validation = json.loads((replay / "replay_validation.json").read_text(encoding="utf-8"))
    scan = json.loads((replay / "error_scan.json").read_text(encoding="utf-8"))
    assert result["status"] == "PASS"
    assert validation["application_closed"] is True
    assert validation["checks"]["process_exit_code_zero"] is True
    assert scan["status"] == "PASS"


def test_m64_post_exit_finalizer_rejects_error_pattern(tmp_path: Path) -> None:
    replay = tmp_path / "replay_001"; replay.mkdir()
    kit = tmp_path / "kit"; kit.mkdir()
    now = datetime.now(timezone.utc).isoformat()
    (replay / "replay_validation.json").write_text(
        json.dumps({"status": "PASS", "failed_checks": [], "checks": {}}), encoding="utf-8"
    )
    (replay / "replay_environment.json").write_text(
        json.dumps({"replay_process": {"started_utc": now, "ended_utc": now}}), encoding="utf-8"
    )
    (replay / "replay_stdout.txt").write_text("CUDA error\n", encoding="utf-8")
    (replay / "replay_stderr.txt").write_text("", encoding="utf-8")
    (kit / "kit_test.log").write_text("local\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="finalization failed"):
        finalize(replay, process_exit_code=0, kit_log_root=kit)
