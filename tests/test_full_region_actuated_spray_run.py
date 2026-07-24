from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from envs.project_paths import REGION_ARCHIVE_ROOT
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from planning.full_region_actuated_spray import (
    EXECUTION_REPLAY_CONTRACT_HASH,
    EXECUTION_REPLAY_SCHEMA_VERSION,
    array_metadata,
    array_sha256,
    compare_array_exact,
    dry_spray_motion_comparison,
    edge_aware_oracle_actuated_comparison,
    spray_run_sequences,
    spray_state_metrics,
    target_statistics,
    validate_m63b,
)
from planning.full_region_kinematic_oracle import (
    FROZEN_PLAN_HASH,
    FROZEN_SPRAY_STEPS,
    FROZEN_TOTAL_STEPS,
    load_frozen_full_region_input,
    region_flat_masks,
)
from planning.hard_cone_edge_sensitivity import recompute_expected_runtime_pair


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FROZEN_ROOT = PROJECT_ROOT / "logs" / "gate_m6r_20260724_static_final_v2"
DRY_ROOT = PROJECT_ROOT / "logs" / "gate_m63a_20260724_154609"
RUN_SCRIPT = PROJECT_ROOT / "scripts" / "run_m63b_full_region_actuated_spray_run.py"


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


def _zero_delta() -> np.ndarray:
    return np.zeros((FROZEN_TOTAL_STEPS, 1600), dtype=np.float32)


def test_frozen_plan_identity(plan):
    assert plan.plan_hash == FROZEN_PLAN_HASH
    assert len(plan.timestamps) == FROZEN_TOTAL_STEPS
    assert int(np.count_nonzero(plan.spray_request)) == FROZEN_SPRAY_STEPS


def test_spray_run_restores_frozen_request(plan):
    planned, actual = spray_run_sequences(plan.spray_request)
    assert np.array_equal(planned, plan.spray_request)
    assert np.array_equal(actual, plan.spray_request)
    assert not np.shares_memory(planned, actual)


def test_spray_run_does_not_force_request_false(plan):
    _, actual = spray_run_sequences(plan.spray_request)
    assert int(np.count_nonzero(actual)) == 1360


def test_execution_contract_is_frozen():
    assert EXECUTION_REPLAY_SCHEMA_VERSION == "isaac_actuated_absolute_joint_replay_v1"
    assert EXECUTION_REPLAY_CONTRACT_HASH == "b796dd1ebb985c2b08e80ddb2b882f931ce45158ce82207998a7b74ad7c89d88"


def test_array_hash_is_deterministic_and_shape_sensitive():
    value = np.arange(12, dtype=np.float32).reshape(3, 4)
    assert array_sha256(value) == array_sha256(value.copy())
    assert array_sha256(value) != array_sha256(value.reshape(2, 6))


def test_array_metadata_records_dtype_shape_hash():
    value = np.arange(4, dtype=np.int64)
    metadata = array_metadata({"value": value})["value"]
    assert metadata == {"dtype": "int64", "shape": [4], "sha256": array_sha256(value)}


def test_exact_array_comparison_reports_identity_and_difference():
    left = np.asarray([1.0, 2.0], dtype=np.float32)
    assert compare_array_exact(left, left.copy())["bitwise_equal"] is True
    changed = compare_array_exact(left, left + np.float32(0.25))
    assert changed["exact_nonzero_count"] == 2
    assert changed["max_abs_difference"] == pytest.approx(0.25)


def test_dry_and_spray_motion_comparison_accepts_identical_actual_motion():
    motion = {
        "actual_joint_state": np.zeros((4, 5), dtype=np.float32),
        "actual_joint_velocity": np.zeros((4, 5), dtype=np.float32),
        "actual_spray_tcp_position": np.zeros((4, 3), dtype=np.float32),
        "actual_spray_axis": np.tile(np.asarray([1.0, 0.0, 0.0], dtype=np.float32), (4, 1)),
    }
    assert dry_spray_motion_comparison(motion, {key: value.copy() for key, value in motion.items()})["pass"] is True


def test_dry_and_spray_motion_comparison_rejects_tcp_change():
    dry = {
        "actual_joint_state": np.zeros((2, 5), dtype=np.float32),
        "actual_joint_velocity": np.zeros((2, 5), dtype=np.float32),
        "actual_spray_tcp_position": np.zeros((2, 3), dtype=np.float32),
        "actual_spray_axis": np.tile(np.asarray([1.0, 0.0, 0.0], dtype=np.float32), (2, 1)),
    }
    spray = {key: value.copy() for key, value in dry.items()}
    spray["actual_spray_tcp_position"][0, 0] = 2.0e-6
    assert dry_spray_motion_comparison(dry, spray)["pass"] is False


def test_spray_state_counts_follow_frozen_plan(plan):
    delta = _zero_delta()
    delta[plan.spray_request, 0] = np.float32(0.0408)
    metrics = spray_state_metrics(plan, plan.spray_request, plan.spray_request, plan.spray_request, delta)
    assert metrics["actual_request_count"] == 1360
    assert metrics["enabled_count"] == 1360
    assert metrics["effective_count"] == 1360
    assert len(metrics["lane"]) == 5


def test_all_non_lane_phases_are_spray_off(plan):
    off = np.asarray(plan.baseline_phase) != "spray_lane"
    assert not np.any(np.asarray(plan.spray_request)[off])


def test_off_phase_and_first_off_step_deposition_are_zero(plan):
    delta = _zero_delta()
    delta[plan.spray_request, 0] = np.float32(0.0408)
    metrics = spray_state_metrics(plan, plan.spray_request, plan.spray_request, plan.spray_request, delta)
    assert metrics["off_phase_deposition_max"] == 0.0
    assert metrics["post_request_first_off_step_deposition_max"] == 0.0


def test_target_statistics_keep_seam_separate(task):
    masks = region_flat_masks(task)
    thickness = np.zeros(1600, dtype=np.float32)
    thickness[masks["seam"]] = np.float32(0.5)
    metrics = target_statistics(thickness, masks)
    assert metrics["seam"]["sum"] > 0.0
    assert metrics["forbidden"]["sum"] == 0.0
    assert metrics["invalid"]["sum"] == 0.0
    assert metrics["outside_allowed"]["sum"] == 0.0


def test_full_region_still_does_not_mean_full_part(plan, task):
    assert plan.metadata["full_region_candidate"] is True
    assert task.region.manifest["full_part_coverage"] is False


def test_m63a_reference_commands_equal_frozen_plan(plan):
    with np.load(DRY_ROOT / "dry_run_rollout.npz", allow_pickle=False) as dry:
        assert np.array_equal(dry["absolute_joint_target"], plan.absolute_joint_targets)
        assert np.array_equal(dry["timestamps"], plan.timestamps)
        assert np.array_equal(dry["step_dt"], plan.step_dt)
        assert np.array_equal(dry["baseline_phase"], plan.baseline_phase)
        assert np.array_equal(dry["lane_index"], plan.lane_index)


def test_runtime_script_uses_actual_tcp_for_exact_recompute():
    source = RUN_SCRIPT.read_text(encoding="utf-8")
    exact_call = source[source.index("exact_result = recompute_thickness_exact"):source.index("exact_metrics =")]
    assert 'actual_spray_tcp_position=arrays["actual_spray_tcp_position"]' in exact_call
    assert 'actual_spray_axis=arrays["actual_spray_axis"]' in exact_call
    assert 'spray_enabled=arrays["spray_enabled"]' in exact_call
    assert "expected_tcp" not in exact_call


def test_runtime_script_reads_actual_link5_and_canonical_tcp():
    source = RUN_SCRIPT.read_text(encoding="utf-8")
    runtime = source[source.index("def _runtime_tcp"):source.index("def _capture")]
    assert "robot.data.body_pos_w" in runtime
    assert "robot.data.body_quat_w" in runtime
    assert "link5_spray_tcp_pose_torch" in runtime
    assert "legacy" not in runtime.lower()


def test_edge_analysis_separates_active_switches_from_smooth_quality():
    source = (PROJECT_ROOT / "planning" / "full_region_actuated_spray.py").read_text(encoding="utf-8")
    assert "expected_active != runtime_active" in source
    assert "smooth_canonical_quality_step_cell_difference_count" in source
    assert "all_substantive_differences_edge_explained" in source
    assert "cpu_edge_analysis_vs_cuda_authoritative_exact" in source


def test_edge_aware_oracle_actuated_comparison_explains_frozen_motion(task):
    masks = region_flat_masks(task)
    positions = np.asarray(task.part.surface_cells["cell_center"], dtype=np.float32)
    normals = np.asarray(task.part.surface_cells["cell_normal"], dtype=np.float32)
    with np.load(PROJECT_ROOT / "logs" / "gate_m62_20260724_oracle_001" / "oracle_rollout.npz", allow_pickle=False) as loaded:
        oracle = {name: loaded[name].copy() for name in loaded.files}
    with np.load(DRY_ROOT / "dry_run_rollout.npz", allow_pickle=False) as loaded:
        dry = {name: loaded[name].copy() for name in loaded.files}
    dry["spray_enabled"] = oracle["spray_enabled"].copy()
    pair = recompute_expected_runtime_pair(
        surface_positions=positions,
        surface_normals=normals,
        allowed_mask=masks["allowed"],
        expected_tcp=oracle["actual_spray_tcp_position"],
        runtime_tcp=dry["actual_spray_tcp_position"],
        expected_axis=oracle["actual_spray_axis"],
        runtime_axis=dry["actual_spray_axis"],
        spray_enabled=oracle["spray_enabled"],
        step_dt=oracle["step_dt"],
        initial_thickness=np.zeros(len(positions), dtype=np.float32),
    )
    oracle_map = pair.expected.final_thickness[0].cpu().numpy().reshape(task.grid_shape)
    dry_map = pair.runtime.final_thickness[0].cpu().numpy().reshape(task.grid_shape)
    result = edge_aware_oracle_actuated_comparison(
        task=task,
        surface_positions_archive=np.asarray(task.part.surface_cells["cell_center"], dtype=np.float64),
        surface_normals=normals,
        masks=masks,
        oracle_rollout=oracle,
        actuated_rollout={**dry, "step_dt": oracle["step_dt"]},
        oracle_map=oracle_map,
        actuated_map=dry_map,
    )
    assert result["material_active_mask_switch_count"] > 0
    assert result["strict_edge_switch_count"] == result["material_active_mask_switch_count"]
    assert result["all_substantive_differences_edge_explained"] is True
    assert result["unexplained_internal_difference_count"] == 0


def test_runtime_capture_fields_are_explicitly_mapped():
    source = RUN_SCRIPT.read_text(encoding="utf-8")
    for archive_name, capture_name in (
        ("spray_request", "request"),
        ("spray_enabled", "enabled"),
        ("spray_effective", "effective"),
    ):
        assert f'"{archive_name}": "{capture_name}"' in source


def test_validation_passes_complete_synthetic_gate(plan, task):
    masks = region_flat_masks(task)
    thickness = np.zeros(1600, dtype=np.float32)
    thickness[masks["target"]] = np.float32(1.0)
    quality = target_statistics(thickness, masks)
    delta = _zero_delta()
    delta[plan.spray_request, 0] = np.float32(0.0408)
    spray = spray_state_metrics(plan, plan.spray_request, plan.spray_request, plan.spray_request, delta)
    motion = {"pass": True}
    exact = {"rmse": 0.0, "max_abs_error": 0.0, "affected_set_equal": True, "spray_effective_equal": True, "final_cellwise_equal": True}
    oracle = {"target_total_deposition_relative_difference": 0.0, "target_mean_relative_difference": 0.0, "affected_cell_jaccard": 1.0}
    edge = {"all_nonzero_differences_edge_explained": True, "unexplained_internal_difference_count": 0}
    result = validate_m63b(
        input_ok=True, reset_ok=True, completed_steps=1623, deposition_updates=1623,
        terminated=False, collision=False, limit_violation=False, finite=True,
        motion=motion, tracking_ok=True, spray=spray, quality=quality,
        exact=exact, oracle_comparison=oracle, edge=edge,
    )
    assert result["status"] == "PASS"
    assert result["recommendation"] == "allow_m64"
    assert result["m64_started"] is False


def test_validation_blocks_quality_failure_without_starting_m64(plan, task):
    masks = region_flat_masks(task)
    quality = target_statistics(np.zeros(1600, dtype=np.float32), masks)
    spray = spray_state_metrics(plan, plan.spray_request, plan.spray_request, plan.spray_request, _zero_delta())
    result = validate_m63b(
        input_ok=True, reset_ok=True, completed_steps=1623, deposition_updates=1623,
        terminated=False, collision=False, limit_violation=False, finite=True,
        motion={"pass": True}, tracking_ok=True, spray=spray, quality=quality,
        exact={"rmse": 0.0, "max_abs_error": 0.0, "affected_set_equal": True, "spray_effective_equal": True, "final_cellwise_equal": True},
        oracle_comparison={"target_total_deposition_relative_difference": 0.0, "target_mean_relative_difference": 0.0, "affected_cell_jaccard": 1.0},
        edge={"all_nonzero_differences_edge_explained": True, "unexplained_internal_difference_count": 0},
    )
    assert result["status"] == "FAIL"
    assert result["recommendation"] == "do_not_allow_m64"
    assert result["m64_started"] is False
