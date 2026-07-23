from __future__ import annotations

import copy
import inspect
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from envs.gantry_kinematics import joint_positions_to_spray_tcp_pose, quat_rotate_wxyz
from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from envs.tool_frames import SPRAY_AXIS_TCP, TCP_FRAME_CONTRACT_HASH
from planning.deposition_contract import (
    CANONICAL_DEPOSITION_MODEL_CONFIG,
    DEPOSITION_MODEL_CONTRACT_HASH,
)
from planning.diagnostic_spray_path import (
    ARTIFACT_KIND,
    DEFAULT_DIAGNOSTIC_JOINT_CONTRACT,
    DIAGNOSTIC_PHASES,
    build_diagnostic_spray_path,
    footprint_radius_at_standard_standoff,
    nominal_straight_line_speed,
)


@pytest.fixture(scope="module")
def task() -> RectangularRegionTaskSpec:
    return RectangularRegionTaskSpec()


@pytest.fixture(scope="module")
def plan(task):
    return build_diagnostic_spray_path(task)


def test_same_input_is_deterministic(task) -> None:
    first = build_diagnostic_spray_path(task)
    second = build_diagnostic_spray_path(task)
    for name in (
        "absolute_joint_targets",
        "expected_tcp_positions",
        "surface_centerline_points",
        "spray_request",
        "timestamps",
        "diagnostic_phase",
    ):
        assert np.array_equal(getattr(first, name), getattr(second, name))
    assert first.metadata == second.metadata


def test_generator_has_no_fixture_world_tcp_literals() -> None:
    import planning.diagnostic_spray_path as module

    source = inspect.getsource(module)
    for fixture_literal in ("0.675", "1.625", "2.325"):
        assert fixture_literal not in source


def test_contract_hash_validation(task) -> None:
    assert task.region.manifest["tcp_frame_contract_hash"] == TCP_FRAME_CONTRACT_HASH
    assert task.region.manifest["deposition_model_contract_hash"] == DEPOSITION_MODEL_CONTRACT_HASH
    bad = copy.copy(task)
    bad_manifest = dict(task.region.manifest)
    bad_manifest["tcp_frame_contract_hash"] = "bad"
    bad.region = replace(task.region, manifest=bad_manifest)
    with pytest.raises(ValueError, match="TCP frame contract hash mismatch"):
        build_diagnostic_spray_path(bad)


def test_central_line_comes_from_region_grid(task, plan) -> None:
    ids = np.asarray(task.region.grid["global_cell_id_grid"])
    axis = plan.metadata["scan_grid_axis"]
    cross = plan.metadata["selected_cross_grid_index"]
    selected = ids[:, cross] if axis == 0 else ids[cross, :]
    assert set(plan.selected_global_cell_ids).issubset(set(selected))


def test_safe_mask_margin_is_satisfied(task, plan) -> None:
    ids = np.asarray(task.region.grid["global_cell_id_grid"])
    boundary = np.asarray(task.region.grid["boundary_distance_grid"])
    selected_boundary = boundary[np.isin(ids, plan.selected_global_cell_ids)]
    assert np.min(selected_boundary) >= plan.metadata["spray_safe_margin_m"] - 1.0e-12


def test_centerline_uses_valid_target_cells_only(task, plan) -> None:
    grid = task.region.grid
    ids = np.asarray(grid["global_cell_id_grid"])
    selected = np.isin(ids, plan.selected_global_cell_ids)
    assert np.all(np.asarray(grid["valid_mask"])[selected])
    assert np.all(np.asarray(grid["current_target_mask"])[selected])


def test_hard_forbidden_cells_are_not_selected(task, plan) -> None:
    ids = np.asarray(task.region.grid["global_cell_id_grid"])
    selected = np.isin(ids, plan.selected_global_cell_ids)
    assert not np.any(np.asarray(task.region.grid["hard_forbidden_mask"])[selected])


def test_tcp_is_on_negative_normal_side_at_standard_standoff(plan) -> None:
    spray = plan.spray_slice
    offset = plan.surface_reference_points[spray] - plan.expected_tcp_positions[spray]
    projected = np.sum(offset * plan.expected_spray_axes[spray], axis=1)
    assert np.allclose(projected, 0.35, atol=1.0e-6)


def test_expected_axis_matches_surface_normal(plan) -> None:
    dots = np.sum(plan.expected_spray_axes[plan.spray_slice] * plan.centerline_surface_normals, axis=1)
    assert np.min(dots) >= math.cos(math.radians(0.1))


def test_nominal_speed_is_derived_from_contract(plan) -> None:
    config = CANONICAL_DEPOSITION_MODEL_CONFIG
    radius = footprint_radius_at_standard_standoff(config)
    expected = 2.0 * radius * config.deposition_rate_per_second / config.target_thickness
    assert nominal_straight_line_speed(config) == expected
    assert plan.metadata["nominal_speed_m_per_s"] == expected


def test_sampling_interval_is_constant_and_bounded(plan) -> None:
    distance = np.linalg.norm(np.diff(plan.surface_centerline_points, axis=0), axis=1)
    expected = plan.metadata["nominal_speed_m_per_s"] * plan.metadata["control_dt_s"]
    assert np.allclose(distance, expected, atol=2.0e-7)
    assert np.max(distance) <= 0.5 * min(
        plan.metadata["grid_spacing_u_m"], plan.metadata["grid_spacing_v_m"]
    )


def test_exactly_one_contiguous_spray_segment(plan) -> None:
    request = plan.spray_request.astype(np.int8)
    transitions = np.diff(np.pad(request, (1, 1)))
    assert np.count_nonzero(transitions == 1) == 1
    assert np.count_nonzero(transitions == -1) == 1


def test_every_other_phase_is_spray_off(plan) -> None:
    for phase in DIAGNOSTIC_PHASES:
        mask = plan.diagnostic_phase == phase
        assert np.any(mask)
        if phase != "spray_line":
            assert not np.any(plan.spray_request[mask])


def test_ik_and_fk_are_finite_and_accurate(plan) -> None:
    assert np.isfinite(plan.absolute_joint_targets).all()
    assert plan.metadata["fk_position_max_error_m"] < 0.001
    assert plan.metadata["fk_axis_max_error_deg"] < 0.5


def test_joint_runtime_and_design_limits(plan) -> None:
    contract = DEFAULT_DIAGNOSTIC_JOINT_CONTRACT
    joints = plan.absolute_joint_targets
    assert np.all(joints >= np.asarray(contract.runtime_lower) - 1.0e-7)
    assert np.all(joints <= np.asarray(contract.runtime_upper) + 1.0e-7)
    design = joints * np.asarray(contract.design_coordinate_sign)
    assert np.all(design >= np.asarray(contract.design_lower) - 1.0e-7)
    assert np.all(design <= np.asarray(contract.design_upper) + 1.0e-7)


def test_joint_sequence_velocity_and_acceleration(plan) -> None:
    dt = plan.step_dt[0]
    velocity = np.diff(plan.absolute_joint_targets, axis=0) / dt
    acceleration = np.diff(velocity, axis=0) / dt
    contract = DEFAULT_DIAGNOSTIC_JOINT_CONTRACT
    assert np.all(np.max(np.abs(velocity), axis=0) <= np.asarray(contract.max_velocity) + 1.0e-5)
    assert np.all(
        np.max(np.abs(acceleration), axis=0)
        <= np.asarray(contract.diagnostic_max_acceleration) + 1.0e-3
    )


def test_fk_revalidation_matches_saved_expected_pose(plan) -> None:
    joint = torch.as_tensor(plan.absolute_joint_targets)
    tcp, quat = joint_positions_to_spray_tcp_pose(joint)
    axis = torch.nn.functional.normalize(quat_rotate_wxyz(quat, SPRAY_AXIS_TCP), dim=1)
    assert np.max(np.linalg.norm(tcp.numpy() - plan.expected_tcp_positions, axis=1)) < 1.0e-6
    assert np.min(np.sum(axis.numpy() * plan.expected_spray_axes, axis=1)) > 1.0 - 1.0e-6


def test_entry_and_exit_are_archive_derived(task, plan) -> None:
    assert plan.selected_entry == task.entry_id
    assert plan.selected_exit in task.exit_ids
    spray_end = plan.absolute_joint_targets[plan.spray_slice.stop - 1]
    distances = np.linalg.norm(task.exit_joints().numpy() - spray_end, axis=1)
    assert plan.selected_exit == task.exit_ids[int(np.argmin(distances))]


def test_artifact_is_diagnostic_only(plan) -> None:
    assert plan.metadata["artifact_kind"] == ARTIFACT_KIND
    assert plan.metadata["full_region_candidate"] is False
    assert plan.metadata["eligible_for_global_planning"] is False
    assert plan.metadata["eligible_for_physical_replay"] is False


def test_spray_enabled_expected_is_request_without_delay(plan) -> None:
    assert np.array_equal(plan.spray_request, plan.spray_enabled_expected)


def test_phase_timestamps_and_dt_are_finite(plan) -> None:
    assert np.all(plan.step_dt == np.float32(0.02))
    assert np.all(np.diff(plan.timestamps) > 0.0)
    assert np.isfinite(plan.timestamps).all()


def test_path_metadata_contains_selected_grid_range(plan) -> None:
    assert plan.metadata["safe_run_start_index"] < plan.metadata["safe_run_stop_index"]
    assert len(plan.metadata["selected_global_cell_ids"]) == len(plan.selected_global_cell_ids)
