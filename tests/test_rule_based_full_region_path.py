from __future__ import annotations

import inspect
import json
import math

import numpy as np
import pytest

from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from planning.deposition_contract import CANONICAL_DEPOSITION_MODEL_CONFIG
from planning.diagnostic_spray_path import (
    DEFAULT_DIAGNOSTIC_JOINT_CONTRACT,
    footprint_radius_at_standard_standoff,
)
from planning.rule_based_full_region_path import (
    BASELINE_PHASES,
    BASELINE_SOURCE,
    SearchConfig,
    _fine_parameters,
    derive_search_space,
    initial_speed,
    lane_geometry,
    quintic_transition,
    load_rule_based_full_region_plan,
    save_search_result,
    search_rule_based_baseline,
)


@pytest.fixture(scope="module")
def original_task() -> RectangularRegionTaskSpec:
    return RectangularRegionTaskSpec()


@pytest.fixture(scope="module")
def task() -> RectangularRegionTaskSpec:
    """Use the Writer-produced reachability-aware RegionTask."""

    loaded = RectangularRegionTaskSpec(region_id="region_m6_reachable_001")
    assert loaded.grid_shape == (40, 40)
    return loaded


@pytest.fixture(scope="module")
def search_config() -> SearchConfig:
    """Two real coarse candidates, while leaving the exhaustive run to Gate M6."""

    return SearchConfig(
        lane_spacing_radius_factors=(1.2,),
        edge_offset_radius_factors=(0.5,),
        speed_scales=(1.0,),
        overshoot_radius_factors=(0.5,),
        fine_seed_count=0,
        top_k=2,
    )


@pytest.fixture(scope="module")
def search_result(task, search_config):
    # Shared across the module because this invokes IK/FK and the canonical
    # deposition kernel over all 1,600 real surface cells.
    return search_rule_based_baseline(task, config=search_config, device="cpu")


def _local_coordinates(task, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    origin = np.asarray(task.surface_center, dtype=np.float64)
    u = np.asarray(task.surface_u, dtype=np.float64)
    v = np.asarray(task.surface_v, dtype=np.float64)
    relative = np.asarray(positions, dtype=np.float64) - origin
    return relative @ u, relative @ v


def _target_local_bounds(task) -> tuple[float, float, float, float]:
    ids = np.asarray(task.part.surface_cells["global_cell_id"], dtype=np.int64)
    centers = np.asarray(task.part.surface_cells["cell_center"], dtype=np.float64)
    lookup = {int(cell_id): centers[index] for index, cell_id in enumerate(ids)}
    mapping = np.asarray(task.region.grid["global_cell_id_grid"], dtype=np.int64)
    target = np.asarray(task.region.grid["current_target_mask"], dtype=bool)
    target_centers = np.asarray([lookup[int(cell_id)] for cell_id in mapping[target]])
    local_u, local_v = _local_coordinates(task, target_centers)
    return (
        float(local_u.min() - 0.5 * task.grid_spacing_u),
        float(local_u.max() + 0.5 * task.grid_spacing_u),
        float(local_v.min() - 0.5 * task.grid_spacing_v),
        float(local_v.max() + 0.5 * task.grid_spacing_v),
    )


def test_original_region_is_structurally_rejected_before_search(original_task) -> None:
    result = search_rule_based_baseline(original_task, config=SearchConfig(fine_seed_count=0))
    assert result.plan is None
    assert result.metadata["status"] == "infeasible_for_single_setup_full_region"
    assert result.metadata["reason"] == "workspace_span_exceeds_runtime_limits"
    assert result.metadata["evaluated_count"] == 0
    assert result.metadata["search_skipped"] is True


def test_same_input_search_space_is_deterministic(task, search_config) -> None:
    assert derive_search_space(task, search_config) == derive_search_space(task, search_config)


def test_planner_has_no_fixture_world_tcp_literals() -> None:
    import planning.rule_based_full_region_path as module

    source = inspect.getsource(module)
    for fixture_literal in ("0.675", "1.625", "2.325"):
        assert fixture_literal not in source


def test_search_compares_both_scan_directions(task, search_config) -> None:
    axes = {row["scan_axis"] for row in derive_search_space(task, search_config)}
    assert axes == {"u_forward", "v_forward"}


def test_search_ranges_are_derived_from_grid_and_contract(task, search_config) -> None:
    rows = derive_search_space(task, search_config)
    radius = footprint_radius_at_standard_standoff(CANONICAL_DEPOSITION_MODEL_CONFIG)
    smaller_grid_spacing = min(task.grid_spacing_u, task.grid_spacing_v)
    for row in rows:
        assert row["requested_lane_spacing_m"] == max(smaller_grid_spacing, 1.2 * radius)
        assert row["requested_edge_offset_m"] == max(0.5 * smaller_grid_spacing, 0.5 * radius)
        assert row["along_track_overshoot_m"] == 0.5 * radius


def test_area_balance_initial_speed_formula() -> None:
    config = CANONICAL_DEPOSITION_MODEL_CONFIG
    radius = footprint_radius_at_standard_standoff(config)
    spacing = 1.4 * radius
    expected = config.deposition_rate_per_second * math.pi * radius**2 / (
        spacing * config.target_thickness
    )
    assert initial_speed(spacing, config) == expected


def test_coarse_and_fine_parameter_generation_is_deterministic(task, search_config) -> None:
    seed = derive_search_space(task, search_config)[0]
    radius = footprint_radius_at_standard_standoff(CANONICAL_DEPOSITION_MODEL_CONFIG)
    first = tuple(_fine_parameters(seed, search_config, radius))
    second = tuple(_fine_parameters(seed, search_config, radius))
    assert first == second
    assert first
    assert {row["search_stage"] for row in first} == {"fine"}


def test_shared_real_search_is_small_and_ranked(search_result) -> None:
    assert search_result.metadata["coarse_count"] == 2
    assert search_result.metadata["evaluated_count"] == 2
    assert 1 <= len(search_result.top_ten) <= 2
    assert search_result.top_ten[0]["plan_hash"] == search_result.plan.plan_hash


def test_search_reports_core_boundary_seam_and_neighbor_metrics(search_result) -> None:
    best = search_result.top_ten[0]
    for name in (
        "target_core_coverage",
        "target_boundary_coverage",
        "seam_deposition_sum",
        "permitted_neighbor_deposition_sum",
        "hard_forbidden_deposition",
        "invalid_deposition",
        "outside_allowed_deposition",
    ):
        assert name in best
    assert best["target_core_cell_count"] + best["target_boundary_cell_count"] == 555


def test_all_lanes_stay_within_cross_axis_planning_bounds(task, search_result) -> None:
    plan = search_result.plan
    spray = plan.baseline_phase == "spray_lane"
    lane_positions = plan.surface_reference_points[spray]
    local_u, local_v = _local_coordinates(task, lane_positions)
    u_min, u_max, v_min, v_max = _target_local_bounds(task)
    if plan.selected_scan_axis == "u_forward":
        assert np.all((local_v >= v_min - 1.0e-7) & (local_v <= v_max + 1.0e-7))
    else:
        assert np.all((local_u >= u_min - 1.0e-7) & (local_u <= u_max + 1.0e-7))


def test_lane_spacing_and_edge_offset_match_plan_geometry(task, search_result) -> None:
    plan = search_result.plan
    centers = np.asarray(plan.lane_centers, dtype=np.float64)
    assert len(centers) == plan.metadata["lane_count"]
    assert np.allclose(np.diff(centers), plan.metadata["effective_lane_spacing_m"], atol=1.0e-7)
    u_min, u_max, v_min, v_max = _target_local_bounds(task)
    cross_min, cross_max = (v_min, v_max) if plan.selected_scan_axis == "u_forward" else (u_min, u_max)
    assert math.isclose(
        centers[0] - cross_min,
        plan.metadata["edge_offset_m"],
        abs_tol=1.0e-6,
    )
    assert math.isclose(
        cross_max - centers[-1],
        plan.metadata["edge_offset_m"],
        abs_tol=1.0e-6,
    )


def test_along_track_extension_does_not_exceed_footprint(task, search_result) -> None:
    plan = search_result.plan
    assert 0.0 <= plan.metadata["along_track_overshoot_m"] <= plan.metadata["footprint_radius_m"]
    spray = plan.baseline_phase == "spray_lane"
    local_u, local_v = _local_coordinates(task, plan.surface_reference_points[spray])
    along = local_u if plan.selected_scan_axis == "u_forward" else local_v
    u_min, u_max, v_min, v_max = _target_local_bounds(task)
    along_min, along_max = (u_min, u_max) if plan.selected_scan_axis == "u_forward" else (v_min, v_max)
    excess = max(0.0, along_min - float(np.min(along)), float(np.max(along)) - along_max)
    assert excess <= plan.metadata["footprint_radius_m"] + 1.0e-6


def test_only_spray_lane_requests_spray(search_result) -> None:
    plan = search_result.plan
    assert np.array_equal(plan.spray_request, plan.baseline_phase == "spray_lane")
    assert set(np.unique(plan.baseline_phase)).issubset(set(BASELINE_PHASES))


def test_each_lane_is_one_contiguous_spray_segment(search_result) -> None:
    plan = search_result.plan
    sprayed_lanes = np.unique(plan.lane_index[plan.spray_request])
    assert np.array_equal(sprayed_lanes, np.arange(plan.metadata["lane_count"]))
    for lane in sprayed_lanes:
        indices = np.flatnonzero(plan.spray_request & (plan.lane_index == lane))
        assert np.all(np.diff(indices) == 1)


def test_turns_use_quintic_minimum_jerk() -> None:
    start = np.zeros(5, dtype=np.float64)
    stop = np.asarray((0.3, -0.2, 0.1, 0.4, -0.25), dtype=np.float64)
    dt = 0.02
    trajectory = quintic_transition(
        start,
        stop,
        dt=dt,
        max_velocity=np.ones(5),
        max_acceleration=np.full(5, 2.0),
    )
    count = len(trajectory)
    tau = np.arange(1, count + 1, dtype=np.float64) / count
    blend = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
    assert np.allclose(trajectory, start + blend[:, None] * (stop - start))
    assert np.array_equal(trajectory[-1], stop)


def test_plan_contains_off_quintic_turns_between_lanes(search_result) -> None:
    plan = search_result.plan
    assert np.count_nonzero(plan.baseline_phase == "turn_off") > 0
    assert not np.any(plan.spray_request[plan.baseline_phase == "turn_off"])
    assert np.all(plan.lane_index[plan.baseline_phase == "turn_off"] == -1)


def test_joint_runtime_and_design_limits_pass(search_result) -> None:
    joints = search_result.plan.absolute_joint_targets
    contract = DEFAULT_DIAGNOSTIC_JOINT_CONTRACT
    assert np.all(joints >= np.asarray(contract.runtime_lower) - 1.0e-7)
    assert np.all(joints <= np.asarray(contract.runtime_upper) + 1.0e-7)
    design = joints * np.asarray(contract.design_coordinate_sign)
    assert np.all(design >= np.asarray(contract.design_lower) - 1.0e-7)
    assert np.all(design <= np.asarray(contract.design_upper) + 1.0e-7)


def test_joint_velocity_and_acceleration_pass(search_result) -> None:
    validation = search_result.plan.metadata["joint_validation"]
    contract = DEFAULT_DIAGNOSTIC_JOINT_CONTRACT
    assert np.all(
        np.asarray(validation["velocity_abs_max"]) <= np.asarray(contract.max_velocity) + 1.0e-5
    )
    assert np.all(
        np.asarray(validation["acceleration_abs_max"])
        <= np.asarray(contract.diagnostic_max_acceleration) + 1.0e-3
    )


def test_all_ik_results_are_finite(search_result) -> None:
    plan = search_result.plan
    assert np.isfinite(plan.absolute_joint_targets).all()
    assert np.isfinite(plan.expected_tcp_positions).all()
    assert np.isfinite(plan.expected_spray_axes).all()


def test_fk_revalidation_passes_required_thresholds(search_result) -> None:
    metadata = search_result.plan.metadata
    assert metadata["fk_position_max_error_m"] < 0.001
    assert metadata["fk_axis_max_error_deg"] < 0.5


def test_plan_and_search_hashes_are_deterministic_sha256(search_result) -> None:
    assert len(search_result.plan.plan_hash) == 64
    assert len(search_result.metadata["search_hash"]) == 64
    int(search_result.plan.plan_hash, 16)
    int(search_result.metadata["search_hash"], 16)


def test_plan_archive_round_trip_checks_all_hashed_arrays(tmp_path, search_result) -> None:
    output = save_search_result(search_result, tmp_path / "m6_plan")
    loaded = load_rule_based_full_region_plan(output)
    assert loaded.plan_hash == search_result.plan.plan_hash
    assert np.array_equal(loaded.lane_centers, search_result.plan.lane_centers)
    assert np.array_equal(loaded.absolute_joint_targets, search_result.plan.absolute_joint_targets)


def test_plan_archive_rejects_manifest_tampering(tmp_path, search_result) -> None:
    output = save_search_result(search_result, tmp_path / "m6_plan_tampered")
    manifest_path = output / "rule_based_full_region_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["edge_offset_m"] = float(manifest["edge_offset_m"]) + 1.0e-4
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="plan hash mismatch"):
        load_rule_based_full_region_plan(output)


def test_baseline_phase_is_not_an_rl_observation(search_result) -> None:
    metadata = search_result.plan.metadata
    assert metadata["eligible_as_rl_reference"] is False
    assert metadata["rl_observation_fields"] == []
    assert "baseline_phase" not in metadata["rl_observation_fields"]


def test_baseline_is_not_an_expert_waypoint_source(search_result) -> None:
    metadata = search_result.plan.metadata
    assert metadata["expert_waypoint_fields"] == []
    assert metadata["eligible_for_bc"] is False
    assert metadata["eligible_for_global_planning"] is False


def test_plan_is_explicitly_rule_based(search_result) -> None:
    plan = search_result.plan
    assert plan.metadata["source"] == BASELINE_SOURCE == "rule_based"
    assert plan.metadata["full_region_candidate"] is True
    assert plan.metadata["eligible_for_baseline_evaluation"] is True


def test_entry_and_exit_are_loaded_from_region_archive(task, search_result) -> None:
    plan = search_result.plan
    assert plan.selected_entry == task.entry_id
    assert plan.selected_exit in task.exit_ids


def test_surface_standoff_and_axis_follow_contract(task, search_result) -> None:
    plan = search_result.plan
    sprayed = plan.spray_request
    offset = plan.surface_reference_points[sprayed] - plan.expected_tcp_positions[sprayed]
    projected = np.sum(offset * plan.expected_spray_axes[sprayed], axis=1)
    assert np.allclose(projected, CANONICAL_DEPOSITION_MODEL_CONFIG.standard_standoff_m, atol=1.0e-6)
    normal = np.asarray(task.surface_normal, dtype=np.float32)
    dots = plan.expected_spray_axes[sprayed] @ normal
    assert np.min(dots) >= math.cos(math.radians(0.5))
