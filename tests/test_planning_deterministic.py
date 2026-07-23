from __future__ import annotations

import numpy as np
import pytest

from planning.global_beam_planner import beam_plan
from planning.global_greedy_planner import greedy_plan
from planning.global_milp_reference import solve_milp_reference
from planning.graph_dataset import candidate_graph_record, save_candidate_graph_record
from planning.residual_repair_task import build_residual_repair_tasks, choose_minimum_insertion_index
from planning.synthetic_fixtures import (
    curved_plate_with_hole_case,
    plane_to_smooth_surface_case,
    two_adjacent_planes_case,
)
from planning.thickness_replay import replay_global_thickness
from planning.trajectory_candidate import CandidateKey, TrajectoryCandidate


def test_three_minimal_cases_have_expected_graphs_and_bands() -> None:
    cases = (
        (two_adjacent_planes_case(), (4, 4), "artificial_seam"),
        (plane_to_smooth_surface_case(), (4, 6), "fold"),
        (curved_plate_with_hole_case(), (6, 6), "hole_boundary"),
    )
    for case, counts, required_band in cases:
        assert tuple(len(case.candidate_graph.candidates_for_region(region)) for region in case.expected_region_order) == counts
        assert len(case.region_graph.nodes) == 2
        assert np.any(case.evaluation_masks.bands["outer_boundary"])
        assert np.any(case.evaluation_masks.bands[required_band])
        assert set(case.evaluation_masks.bands) == {
            "core",
            "outer_boundary",
            "hole_boundary",
            "fold",
            "artificial_seam",
        }


def test_route_and_seam_edges_are_decoupled_and_connections_are_spray_off() -> None:
    graph = two_adjacent_planes_case().candidate_graph
    assert graph.route_edges is not graph.seam_edges
    assert all(not edge.spray_enabled for edge in graph.route_edges.values())
    assert all(not edge.spray_enabled for edge in graph.start_edges.values())
    assert all(not edge.spray_enabled for edge in graph.end_edges.values())
    route_key = next(iter(graph.route_edges))
    seam_snapshot = dict(graph.seam_edges)
    graph.route_edges.pop(route_key)
    assert graph.seam_edges == seam_snapshot


def test_reverse_candidates_are_independent_rollouts() -> None:
    case = two_adjacent_planes_case()
    reverse = [candidate for candidate in case.candidate_graph.nodes.values() if candidate.reverse_variant_of is not None]
    assert reverse
    assert all(candidate.generation_mode == "independent_rollout" for candidate in reverse)
    assert all(candidate.rollout_id != str(candidate.reverse_variant_of) for candidate in reverse)
    sample = next(iter(case.candidate_graph.nodes.values()))
    with pytest.raises(ValueError, match="independent rollout"):
        TrajectoryCandidate(
            key=CandidateKey("r", "bad_reverse"),
            rollout_id="bad",
            entry_pose=sample.entry_pose,
            exit_pose=sample.exit_pose,
            selected_scan_direction=sample.selected_scan_direction,
            task_space_path=sample.task_space_path,
            joint_space_path=sample.joint_space_path,
            spray_state_sequence=sample.spray_state_sequence,
            thickness_delta=sample.thickness_delta,
            intrinsic_cost=0.0,
            generation_mode="array_reverse",
        )


def test_greedy_beam_and_milp_agree_on_small_reference_case() -> None:
    case = two_adjacent_planes_case()
    plans = (
        greedy_plan(case.candidate_graph),
        beam_plan(case.candidate_graph, width=32),
        solve_milp_reference(case.candidate_graph, time_limit_s=5.0),
    )
    for plan in plans:
        assert tuple(key.region_id for key in plan.route) == case.expected_region_order
        assert tuple(key.candidate_id for key in plan.route) == ("c0", "c0")
    assert plans[1].total_cost == pytest.approx(plans[2].total_cost, abs=1.0e-8)


def test_global_replay_evaluates_all_bands_and_builds_residual_repairs() -> None:
    case = two_adjacent_planes_case()
    under_candidates = [
        case.candidate_graph.nodes[CandidateKey(region, "c1")] for region in case.expected_region_order
    ]
    replay = replay_global_thickness(
        under_candidates,
        case.base_thickness,
        case.evaluation_masks,
        case.thresholds,
        min_residual_area_cells=2,
    )
    assert set(replay.band_metrics) == set(case.evaluation_masks.bands)
    assert replay.band_metrics["artificial_seam"].underpaint_fraction > 0.0
    assert replay.residual_components
    tasks = build_residual_repair_tasks(replay, h_max=case.thresholds.h_max)
    assert len(tasks) == len(replay.residual_components)
    assert all(np.any(task.residual_mask) for task in tasks)
    assert choose_minimum_insertion_index([(2.0, 2.0), (1.0, 1.0)], [1.0, 0.5]) == 1


def test_hole_cells_remain_forbidden_during_replay() -> None:
    case = curved_plate_with_hole_case()
    selected = [
        case.candidate_graph.nodes[CandidateKey(region, "c0")] for region in case.expected_region_order
    ]
    replay = replay_global_thickness(selected, case.base_thickness, case.evaluation_masks, case.thresholds)
    assert replay.forbidden_affected_area_ratio == 0.0
    assert replay.forbidden_deposition_ratio == 0.0
    assert np.all(replay.thickness[case.evaluation_masks.forbidden] == 0.0)


def test_graph_dataset_keeps_route_seam_and_exact_labels_separate(tmp_path) -> None:
    graph = two_adjacent_planes_case().candidate_graph
    record = candidate_graph_record(graph, exact_simulation_labels={"painted": 0.97})
    assert record["route_edges"] and record["seam_edges"]
    assert all(not edge["spray_enabled"] for edge in record["route_edges"])
    assert record["exact_simulation_labels"]["painted"] == 0.97
    output = save_candidate_graph_record(graph, tmp_path / "candidate_graph.json")
    assert output.is_file()
