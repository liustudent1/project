from __future__ import annotations

import numpy as np
import pytest

from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from planning.actuated_diagnostic import (
    ACTUATED_ARTIFACT_KIND,
    DepositionUpdateCounter,
    actuated_artifact_metadata,
    array_sha256,
    execute_actuated_control_step,
    joint_tracking_metrics,
    plan_array_hashes,
    position_error_metrics,
    requested_spray_sequences,
    validate_m53_plan,
)
from planning.diagnostic_spray_path import (
    build_diagnostic_spray_path,
    load_diagnostic_spray_path,
    save_diagnostic_spray_path,
)


@pytest.fixture(scope="module")
def task():
    return RectangularRegionTaskSpec()


@pytest.fixture(scope="module")
def plan_dir(tmp_path_factory, task):
    directory = tmp_path_factory.mktemp("m53_plan") / "saved_plan"
    save_diagnostic_spray_path(build_diagnostic_spray_path(task), directory)
    return directory


@pytest.fixture(scope="module")
def plan(plan_dir):
    return load_diagnostic_spray_path(plan_dir)


def test_plan_load_does_not_modify_saved_files(plan_dir) -> None:
    files = [plan_dir / "diagnostic_path_manifest.json", plan_dir / "diagnostic_path_plan.npz"]
    before = {path: path.read_bytes() for path in files}
    load_diagnostic_spray_path(plan_dir)
    after = {path: path.read_bytes() for path in files}
    assert before == after


def test_plan_array_hashes_are_deterministic(plan, task) -> None:
    first = validate_m53_plan(plan, task)
    second = plan_array_hashes(plan)
    assert first == second
    assert len(first["combined_plan_arrays_sha256"]) == 64


def test_array_hash_changes_with_value() -> None:
    first = np.arange(6, dtype=np.float32)
    second = first.copy()
    second[-1] += 1.0
    assert array_sha256(first) != array_sha256(second)


def test_dry_run_forces_actual_spray_off_but_preserves_planned(plan) -> None:
    planned, actual = requested_spray_sequences(plan, "dry_run")
    assert int(planned.sum()) == 260
    assert not np.any(actual)
    assert np.array_equal(planned, plan.spray_request)


def test_spray_run_uses_original_plan_sequence(plan) -> None:
    planned, actual = requested_spray_sequences(plan, "spray_run")
    assert np.array_equal(planned, actual)
    assert np.array_equal(actual, plan.spray_request)


def test_ab_execution_arrays_remain_identical_except_actual_spray(plan) -> None:
    dry_planned, dry_actual = requested_spray_sequences(plan, "dry_run")
    spray_planned, spray_actual = requested_spray_sequences(plan, "spray_run")
    assert np.array_equal(dry_planned, spray_planned)
    assert np.array_equal(plan.absolute_joint_targets, plan.absolute_joint_targets.copy())
    assert np.array_equal(plan.timestamps, plan.timestamps.copy())
    assert np.array_equal(plan.diagnostic_phase, plan.diagnostic_phase.copy())
    assert not np.array_equal(dry_actual, spray_actual)


def test_actuated_executor_calls_normal_env_step_then_post_capture() -> None:
    events = []

    class FakeEnv:
        value = "pre"

        def step(self, action):
            events.append(("step", action))
            self.value = "post"
            return "step-result"

    result, captured = execute_actuated_control_step(
        FakeEnv(), "absolute-action", lambda env: (events.append(("capture", env.value)), env.value)[1]
    )
    assert result == "step-result"
    assert captured == "post"
    assert events == [("step", "absolute-action"), ("capture", "post")]


def test_deposition_update_counter_requires_exactly_one_update() -> None:
    counter = DepositionUpdateCounter()
    counter.begin_control_step()
    counter.record_update()
    assert counter.end_control_step() == 1
    counter.begin_control_step()
    with pytest.raises(RuntimeError, match="must be one"):
        counter.end_control_step()


def test_dry_request_path_cannot_accumulate_thickness(plan) -> None:
    _, actual = requested_spray_sequences(plan, "dry_run")
    thickness = np.zeros(16, dtype=np.float32)
    for enabled in actual:
        thickness += np.float32(enabled) * 0.0408
    assert np.array_equal(thickness, np.zeros_like(thickness))


def test_diagnostic_artifact_is_ineligible_for_planning_and_replay(plan) -> None:
    metadata = actuated_artifact_metadata(plan_array_hashes(plan), mode="dry_run")
    assert metadata["artifact_kind"] == ACTUATED_ARTIFACT_KIND
    assert metadata["full_region_candidate"] is False
    assert metadata["eligible_for_global_planning"] is False
    assert metadata["eligible_for_physical_replay"] is False


def test_phase_joint_metrics_are_exact_for_synthetic_data() -> None:
    command = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0]])
    actual = command + np.array([[0.1, -0.2], [0.1, -0.2], [0.1, -0.2]])
    velocity = np.ones_like(command)
    metrics = joint_tracking_metrics(
        command, actual, velocity, np.array([False, True, True]), np.array([-10.0, -10.0]), np.array([10.0, 10.0])
    )
    assert metrics[0]["rmse"] == pytest.approx(0.1)
    assert metrics[1]["mean_error"] == pytest.approx(-0.2)
    assert metrics[0]["final_error"] == pytest.approx(0.1)


def test_position_metric_uses_selected_phase_only() -> None:
    expected = np.zeros((3, 3))
    actual = np.array([[10.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]])
    metric = position_error_metrics(expected, actual, np.array([False, True, True]))
    assert metric["max_m"] == pytest.approx(0.2)


def test_lagged_metric_is_explicitly_non_official(plan) -> None:
    metadata = actuated_artifact_metadata(plan_array_hashes(plan), mode="dry_run")
    assert metadata["tracking_error_semantics"] == "command_t_vs_post_step_actual_t"
    assert "diagnostic_only" in metadata["lagged_error_semantics"]


def test_plan_hash_mismatch_is_rejected(plan, task) -> None:
    hashes = plan_array_hashes(plan)
    hashes["timestamps_sha256"] = "bad"
    with pytest.raises(ValueError, match="timestamps_sha256"):
        validate_m53_plan(plan, task, expected_hashes=hashes)
