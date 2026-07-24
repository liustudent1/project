from __future__ import annotations

import numpy as np
import pytest

from envs.region_autonomous.first_task import RectangularRegionTaskSpec
from planning.region_reachability import (
    INFEASIBLE_SINGLE_SETUP_STATUS,
    WORKSPACE_SPAN_REASON,
    analyze_region_reachability,
    build_reachable_region_payload,
    select_reachable_subregion,
)
from planning.rule_based_full_region_path import SearchConfig, search_rule_based_baseline


@pytest.fixture(scope="module")
def original_task() -> RectangularRegionTaskSpec:
    return RectangularRegionTaskSpec(region_id="region_001")


@pytest.fixture(scope="module")
def original_analysis(original_task):
    return analyze_region_reachability(original_task)


@pytest.fixture(scope="module")
def selection(original_task, original_analysis):
    return select_reachable_subregion(original_task, original_analysis)


@pytest.fixture(scope="module")
def reachable_task() -> RectangularRegionTaskSpec:
    return RectangularRegionTaskSpec(region_id="region_m6_reachable_001")


@pytest.fixture(scope="module")
def reachable_analysis(reachable_task):
    return analyze_region_reachability(reachable_task)


def test_original_region_is_infeasible_for_single_setup(original_analysis) -> None:
    assert original_analysis.metrics["status"] == INFEASIBLE_SINGLE_SETUP_STATUS
    assert original_analysis.metrics["reason"] == WORKSPACE_SPAN_REASON
    assert original_analysis.metrics["feasible_for_required_coverage"] is False


def test_original_search_is_skipped_before_parameter_evaluation(original_task) -> None:
    result = search_rule_based_baseline(original_task, config=SearchConfig(fine_seed_count=0))
    assert result.plan is None
    assert result.all_results == ()
    assert result.metadata["evaluated_count"] == 0
    assert result.metadata["search_skipped"] is True


def test_center_reachability_matches_selected_joint_limits(original_analysis) -> None:
    joints = original_analysis.selected_joint_solution
    inside_move3 = (joints[..., 2] >= -1.0e-7) & (joints[..., 2] <= 0.75 + 1.0e-7)
    assert np.array_equal(original_analysis.center_reachable_mask, inside_move3)
    assert original_analysis.metrics["center_reachable_ratio"] == pytest.approx(0.525)


def test_continuous_reachable_component_is_connected_and_largest(original_analysis) -> None:
    assert np.array_equal(
        original_analysis.continuous_reachable_mask,
        original_analysis.center_reachable_mask,
    )
    assert original_analysis.metrics["largest_component_size"] == 840
    assert original_analysis.metrics["continuous_reachable_ratio"] == pytest.approx(0.525)


def test_hard_cone_coverability_upper_bound_is_exact(original_analysis) -> None:
    assert original_analysis.metrics["spray_coverable_count"] == 1000
    assert original_analysis.metrics["spray_coverable_upper_bound"] == pytest.approx(0.625)
    assert np.all(original_analysis.spray_coverable_mask >= original_analysis.center_reachable_mask)


def test_selection_is_deterministic(original_task, original_analysis, selection) -> None:
    again = select_reachable_subregion(original_task, original_analysis)
    for name in ("target_mask", "artificial_seam_buffer_mask", "allowed_deposition_mask", "selected_global_cell_ids"):
        assert np.array_equal(selection[name], again[name])
    assert selection["row_range"] == again["row_range"]
    assert selection["column_range"] == again["column_range"]


def test_new_region_references_only_original_global_cell_ids(original_task, reachable_task) -> None:
    original_ids = np.asarray(original_task.part.surface_cells["global_cell_id"])
    new_ids = np.asarray(reachable_task.region.cells["global_cell_ids"])
    assert set(new_ids.tolist()) == set(original_ids.tolist())


def test_part_surface_geometry_is_identical_for_both_regions(original_task, reachable_task) -> None:
    for name in original_task.part.surface_cells:
        assert np.array_equal(
            original_task.part.surface_cells[name],
            reachable_task.part.surface_cells[name],
        )


def test_original_region_remains_full_1600_cell_target(original_task) -> None:
    grid = original_task.region.grid
    assert int(np.count_nonzero(grid["current_target_mask"])) == 1600
    assert not np.any(grid["neighbor_region_mask"])
    assert not np.any(grid["artificial_seam_mask"])


def test_new_target_is_a_strict_subset_of_original_surface(reachable_task) -> None:
    grid = reachable_task.region.grid
    target_ids = np.asarray(grid["global_cell_id_grid"])[np.asarray(grid["current_target_mask"], dtype=bool)]
    part_ids = np.asarray(reachable_task.part.surface_cells["global_cell_id"])
    assert len(target_ids) == 555
    assert set(target_ids.tolist()).issubset(set(part_ids.tolist()))


def test_artificial_seam_is_distinct_from_physical_boundary(reachable_task) -> None:
    boundaries = reachable_task.region.boundaries
    types = set(np.asarray(boundaries["boundary_type"]).tolist())
    assert "outer_boundary" in types
    assert "artificial_seam" in types
    target = np.asarray(reachable_task.region.grid["current_target_mask"], dtype=bool)
    seam = np.asarray(reachable_task.region.grid["artificial_seam_mask"], dtype=bool)
    assert not np.any(target & seam)


def test_artificial_seam_is_permitted_neighbor_not_hard_forbidden(reachable_task) -> None:
    grid = reachable_task.region.grid
    seam = np.asarray(grid["artificial_seam_mask"], dtype=bool)
    neighbor = np.asarray(grid["neighbor_region_mask"], dtype=bool)
    forbidden = np.asarray(grid["hard_forbidden_mask"], dtype=bool)
    assert np.any(seam)
    assert np.array_equal(seam, neighbor)
    assert not np.any(seam & forbidden)


def test_allowed_deposition_mask_semantics(original_task, original_analysis, selection) -> None:
    payload = build_reachable_region_payload(original_task, original_analysis, selection)
    grid = payload["grid"]
    expected = np.asarray(grid["current_target_mask"]) | np.asarray(grid["artificial_seam_mask"]) | np.asarray(grid["neighbor_region_mask"])
    assert np.array_equal(selection["allowed_deposition_mask"], expected)
    assert not np.any(expected & np.asarray(grid["hard_forbidden_mask"]))


def test_reachable_region_upper_bound_meets_requirement(reachable_analysis) -> None:
    assert reachable_analysis.metrics["spray_coverable_upper_bound"] == pytest.approx(1.0)
    assert reachable_analysis.metrics["feasible_for_required_coverage"] is True


def test_reachable_region_manifest_scope_is_explicit(reachable_task) -> None:
    manifest = reachable_task.region.manifest
    assert manifest["task_scope"] == "reachable_subregion_baseline"
    assert manifest["full_part_coverage"] is False
    assert manifest["single_setup_full_part_feasible"] is False
    assert manifest["source_region_id"] == "region_001"
    assert manifest["construction_reason"] == "reachability_aware_region_task"


def test_reachable_rectangle_has_multiple_lane_capacity(selection) -> None:
    row_min, row_max = selection["row_range"]
    col_min, col_max = selection["column_range"]
    assert row_max - row_min + 1 >= 3
    assert col_max - col_min + 1 >= 3
    assert selection["minimum_normalized_joint_margin"] >= selection["selection_margin_threshold"]


def test_reachability_outputs_are_finite(original_analysis, reachable_analysis) -> None:
    assert np.isfinite(original_analysis.selected_joint_solution).all()
    assert np.isfinite(original_analysis.joint_margin).all()
    assert np.isfinite(reachable_analysis.selected_joint_solution).all()
    assert np.isfinite(reachable_analysis.joint_margin).all()

