from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from envs.project_paths import REGION_ARCHIVE_ROOT
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from planning.full_region_actuated_diagnostic import (
    DepositionUpdateCounter,
    contiguous_runs,
    dry_run_spray_sequences,
    identify_phase_runs,
    lane_tracking_rows,
    scan_m63a_error_logs,
    same_and_lag_tracking,
    settle_tracking_rows,
    validate_m63a,
    validate_m63a_plan_contract,
)
from planning.full_region_kinematic_oracle import FROZEN_PLAN_HASH, load_frozen_full_region_input


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FROZEN_ROOT = PROJECT_ROOT / "logs" / "gate_m6r_20260724_static_final_v2"


@pytest.fixture(scope="module")
def frozen():
    return load_frozen_full_region_input(FROZEN_ROOT)


@pytest.fixture(scope="module")
def plan(frozen):
    return frozen.plan


@pytest.fixture(scope="module")
def task():
    return RectangularRegionTaskSpec(
        archive_root=REGION_ARCHIVE_ROOT,
        part_id="plane_fixture_001",
        region_id="region_m6_reachable_001",
    )


def test_frozen_plan_hash_and_contract(plan, task):
    assert plan.plan_hash == FROZEN_PLAN_HASH
    assert validate_m63a_plan_contract(plan, task)["status"] == "PASS"


def test_frozen_loader_does_not_regenerate_or_modify_plan(frozen):
    before = {path: path.read_bytes() for path in frozen.plan_directory.iterdir() if path.is_file()}
    second = load_frozen_full_region_input(FROZEN_ROOT)
    after = {path: path.read_bytes() for path in frozen.plan_directory.iterdir() if path.is_file()}
    assert before == after
    assert second.integrity["plan_generation_performed"] is False


def test_plan_request_and_actual_request_are_separate(plan):
    planned, actual = dry_run_spray_sequences(plan.spray_request)
    assert int(planned.sum()) == 1360
    assert not np.any(actual)
    assert not np.shares_memory(planned, actual)


def test_actual_request_is_forced_false(plan):
    _, actual = dry_run_spray_sequences(plan.spray_request)
    assert actual.dtype == np.bool_
    assert np.array_equal(actual, np.zeros(1623, dtype=bool))


def test_deposition_counter_accepts_exactly_1623_updates():
    counter = DepositionUpdateCounter()
    for _ in range(1623):
        counter.begin()
        counter.record()
        counter.end()
    assert counter.total == 1623
    assert set(counter.per_step) == {1}


def test_deposition_counter_rejects_skipped_update():
    counter = DepositionUpdateCounter()
    counter.begin()
    with pytest.raises(RuntimeError, match="one deposition"):
        counter.end()


def test_contiguous_runs_are_detected_without_hardcoded_steps():
    assert contiguous_runs(np.asarray([False, True, True, False, True])) == [(1, 2), (4, 4)]


def test_five_lanes_are_identified(plan, task):
    rows = lane_tracking_rows(
        plan, plan.absolute_joint_targets, plan.expected_tcp_positions,
        plan.expected_spray_axes, task,
    )
    assert len(rows) == 5
    assert [row["lane_index"] for row in rows] == list(range(5))


def test_turn_and_settle_runs_are_automatically_identified(plan):
    runs = identify_phase_runs(plan.baseline_phase)
    assert len(runs["turn_off"]) == 4
    assert len(runs["settle_off"]) == 5


def test_same_step_and_lag_metrics_are_distinct(plan):
    same, lag = same_and_lag_tracking(plan, plan.absolute_joint_targets, plan.expected_tcp_positions)
    assert same["full_tcp"]["rmse_m"] == 0.0
    assert lag["official_gate_metric"] is False
    assert lag["full_tcp"]["rmse_m"] > 0.0
    assert lag["timing_comparison"]["lag_clearly_better"] is False


def test_lane_direction_reversal_is_zero_for_frozen_plan(plan, task):
    rows = lane_tracking_rows(plan, plan.absolute_joint_targets, plan.expected_tcp_positions, plan.expected_spray_axes, task)
    assert all(row["direction_reversal_count"] == 0 for row in rows)


def test_settle_analysis_reports_convergence_for_exact_tracking(plan):
    velocity = np.zeros_like(plan.absolute_joint_targets)
    rows = settle_tracking_rows(plan, plan.absolute_joint_targets, velocity, plan.expected_tcp_positions)
    assert len(rows) == 5
    assert all(row["second_half_not_worse"] for row in rows)
    assert not any(row["sustained_oscillation"] for row in rows)


def test_m63a_validation_never_starts_m63b(plan, task):
    same, lag = same_and_lag_tracking(plan, plan.absolute_joint_targets, plan.expected_tcp_positions)
    lanes = lane_tracking_rows(plan, plan.absolute_joint_targets, plan.expected_tcp_positions, plan.expected_spray_axes, task)
    settles = settle_tracking_rows(plan, plan.absolute_joint_targets, np.zeros_like(plan.absolute_joint_targets), plan.expected_tcp_positions)
    turns = []
    result = validate_m63a(
        same=same, lag=lag, lanes=lanes, turns=turns, settles=settles,
        completed_steps=1623, deposition_updates=1623,
        plan_request=plan.spray_request, actual_request=np.zeros(1623, dtype=bool),
        enabled=np.zeros(1623, dtype=bool), effective=np.zeros(1623, dtype=bool),
        thickness=np.zeros(1600, dtype=np.float32), finite=True, terminated=False,
        collision=False, limit_violation=False, reset_pass=True, full_region_not_full_part=True,
    )
    assert result["m63b_started"] is False
    assert result["recommendation"] == "do_not_allow_m63b"


def test_full_region_is_not_full_part(plan, task):
    assert plan.metadata["full_region_candidate"] is True
    assert task.region.manifest["full_part_coverage"] is False


def test_contract_mismatch_is_rejected(plan, task):
    metadata = dict(plan.metadata)
    metadata["tcp_frame_contract_hash"] = "bad"
    altered = replace(plan, metadata=metadata)
    with pytest.raises(ValueError, match="tcp_contract"):
        validate_m63a_plan_contract(altered, task)


def test_dry_run_zero_request_cannot_create_thickness(plan):
    _, actual = dry_run_spray_sequences(plan.spray_request)
    thickness = np.zeros(1600, dtype=np.float32)
    for enabled in actual:
        thickness += np.float32(enabled) * np.float32(0.0408)
    assert np.array_equal(thickness, np.zeros_like(thickness))


def test_error_scan_reports_clean_local_logs(tmp_path):
    output = tmp_path / "output"
    kit = tmp_path / "kit"
    output.mkdir()
    kit.mkdir()
    (output / "stdout.txt").write_text("Simulation Joint Information\n", encoding="utf-8")
    (output / "stderr.txt").write_text("", encoding="utf-8")
    (kit / "kit.log").write_text("clean\n", encoding="utf-8")
    result = scan_m63a_error_logs(output, kit)
    assert result["status"] == "PASS"
    assert result["kit_log"].endswith("kit.log")


def test_error_scan_detects_numeric_inf_token(tmp_path):
    output = tmp_path / "output"
    kit = tmp_path / "kit"
    output.mkdir()
    kit.mkdir()
    (output / "stdout.txt").write_text("value=Inf\n", encoding="utf-8")
    (output / "stderr.txt").write_text("", encoding="utf-8")
    result = scan_m63a_error_logs(output, kit)
    assert result["status"] == "FAIL"
    assert len(result["matches"]["Inf"]) == 1
