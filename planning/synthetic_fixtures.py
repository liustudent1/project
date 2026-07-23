from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from planning.boundary_signature import combine_adjacent_signatures, signature_from_global_grid
from planning.candidate_graph import CandidateGraph, HomeTransition, RouteTransition, SeamCompatibility
from planning.region_graph import RegionGraph, RegionGraphEdge
from planning.region_schema import BoundaryDescriptor, BoundaryType, GeometryType, LocalFrame, RegionTask
from planning.thickness_replay import EvaluationMasks, FilmThresholds
from planning.trajectory_candidate import CandidateKey, CandidateMetrics, TrajectoryCandidate


FRAME = LocalFrame((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0))


@dataclass(frozen=True)
class SyntheticPlanningCase:
    name: str
    region_graph: RegionGraph
    candidate_graph: CandidateGraph
    base_thickness: np.ndarray
    evaluation_masks: EvaluationMasks
    thresholds: FilmThresholds
    expected_region_order: tuple[str, ...]


def _outer_band(shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[[0, -1], :] = True
    mask[:, [0, -1]] = True
    return mask


def _dilate(mask: np.ndarray) -> np.ndarray:
    result = mask.copy()
    for axis in (0, 1):
        result |= np.roll(mask, 1, axis=axis)
        result |= np.roll(mask, -1, axis=axis)
    return result


def _candidate(
    region_id: str,
    variant: int,
    region_mask: np.ndarray,
    seam_mask: np.ndarray,
    shape: tuple[int, int],
) -> TrajectoryCandidate:
    delta = np.zeros(shape, dtype=np.float64)
    delta[region_mask] = 0.90
    seam_levels = (0.50, 0.35, 0.68, 0.48, 0.52, 0.44)
    delta[seam_mask] = seam_levels[variant]
    key = CandidateKey(region_id, f"c{variant}")
    reverse_of = CandidateKey(region_id, f"c{variant - 1}") if variant % 2 == 1 else None
    return TrajectoryCandidate(
        key=key,
        rollout_id=f"rollout_{region_id}_{variant}",
        entry_pose=np.array([variant, 0.0, 0.35, 0.0, 0.0]),
        exit_pose=np.array([variant + 0.5, 0.0, 0.35, 0.0, 0.0]),
        selected_scan_direction=np.array([1.0, 0.0]),
        task_space_path=np.array([[0.0, 0.0, 0.35, 0.0, 0.0, 0.0], [1.0, 0.0, 0.35, 0.0, 0.0, 1.0]]),
        joint_space_path=np.zeros((2, 5), dtype=np.float64),
        spray_state_sequence=np.array([False, True]),
        thickness_delta=delta,
        intrinsic_cost=0.05 * variant,
        metrics=CandidateMetrics(coverage=0.9, underpaint=0.1, safety_score=1.0),
        generation_mode="independent_rollout",
        reverse_variant_of=reverse_of,
        metadata={"direction": "reverse" if reverse_of is not None else "forward"},
    )


def _build_case(
    *,
    name: str,
    region_specs: list[tuple[str, GeometryType, np.ndarray, int]],
    seam_mask: np.ndarray,
    boundary_type: BoundaryType,
    hole_mask: np.ndarray | None = None,
) -> SyntheticPlanningCase:
    shape = seam_mask.shape
    hole = np.zeros(shape, dtype=bool) if hole_mask is None else hole_mask.astype(bool)
    target = ~hole
    outer = _outer_band(shape) & target
    hole_band = (_dilate(hole) & ~hole) if np.any(hole) else np.zeros(shape, dtype=bool)
    seam = seam_mask & target
    core = target & ~outer & ~hole_band & ~seam
    bands = {
        "core": core,
        "outer_boundary": outer,
        "hole_boundary": hole_band,
        "fold": np.zeros(shape, dtype=bool),
        "artificial_seam": seam if boundary_type == BoundaryType.ARTIFICIAL_SEAM else np.zeros(shape, dtype=bool),
    }
    if boundary_type == BoundaryType.FOLD:
        bands["fold"] = seam
    masks = EvaluationMasks(target, hole, core, bands)
    thresholds = FilmThresholds()
    region_graph = RegionGraph()
    candidate_graph = CandidateGraph()
    seam_cells = tuple(np.flatnonzero(seam.reshape(-1)).tolist())

    candidates_by_region = {}
    for region_id, geometry_type, region_mask, count in region_specs:
        boundary = BoundaryDescriptor(
            boundary_id="shared_0",
            boundary_type=boundary_type,
            region_id=region_id,
            cell_indices=seam_cells,
            length=float(np.count_nonzero(seam)),
        )
        task = RegionTask(
            region_id=region_id,
            geometry_type=geometry_type,
            atom_ids=(f"atom_{region_id}",),
            frame=FRAME,
            target_cell_indices=tuple(np.flatnonzero(region_mask.reshape(-1)).tolist()),
            forbidden_cell_indices=tuple(np.flatnonzero(hole.reshape(-1)).tolist()),
            boundaries=(boundary,),
            grid_shape=shape,
        )
        region_graph.add_region(task)
        candidates = [_candidate(region_id, variant, region_mask, seam, shape) for variant in range(count)]
        candidates_by_region[region_id] = candidates
        for candidate in candidates:
            candidate_graph.add_candidate(candidate)

    region_ids = [spec[0] for spec in region_specs]
    for left, right in zip(region_ids, region_ids[1:]):
        region_graph.add_edge(
            RegionGraphEdge(left, right, "shared_0", boundary_type, float(np.count_nonzero(seam)))
        )

    for source in candidate_graph.nodes:
        start_bias = 0.1 if source.region_id == region_ids[0] else 2.0 + region_ids.index(source.region_id)
        end_bias = 0.1 if source.region_id == region_ids[-1] else 2.0 + len(region_ids) - region_ids.index(source.region_id)
        candidate_graph.add_home_start(HomeTransition(source, start_bias + 0.01 * int(source.candidate_id[1:])))
        candidate_graph.add_home_end(HomeTransition(source, end_bias + 0.01 * int(source.candidate_id[1:])))
        for target_key in candidate_graph.nodes:
            if source.region_id == target_key.region_id:
                continue
            direction_penalty = 0.2 if region_ids.index(source.region_id) < region_ids.index(target_key.region_id) else 1.0
            candidate_graph.add_route_edge(RouteTransition(source, target_key, direction_penalty + 0.01 * int(target_key.candidate_id[1:])))

    base = np.zeros(shape, dtype=np.float64)
    for left, right in zip(region_ids, region_ids[1:]):
        for candidate_left in candidates_by_region[left]:
            for candidate_right in candidates_by_region[right]:
                sig_left = signature_from_global_grid(
                    boundary_id="shared_0",
                    boundary_type=boundary_type,
                    region_id=left,
                    neighbor_region_id=right,
                    cell_ids=np.asarray(seam_cells),
                    thickness_delta=candidate_left.thickness_delta,
                )
                sig_right = signature_from_global_grid(
                    boundary_id="shared_0",
                    boundary_type=boundary_type,
                    region_id=right,
                    neighbor_region_id=left,
                    cell_ids=np.asarray(seam_cells),
                    thickness_delta=candidate_right.thickness_delta,
                )
                seam_metrics = combine_adjacent_signatures(sig_left, sig_right, base_thickness=base)
                candidate_graph.add_seam_edge(
                    SeamCompatibility(
                        candidate_left.key,
                        candidate_right.key,
                        "shared_0",
                        seam_metrics.cost,
                        seam_metrics.integrated_underpaint,
                        seam_metrics.integrated_overpaint,
                    )
                )
    return SyntheticPlanningCase(name, region_graph, candidate_graph, base, masks, thresholds, tuple(region_ids))


def two_adjacent_planes_case() -> SyntheticPlanningCase:
    shape = (8, 12)
    seam = np.zeros(shape, dtype=bool)
    seam[:, 5:7] = True
    left = np.zeros(shape, dtype=bool)
    left[:, :6] = True
    right = np.zeros(shape, dtype=bool)
    right[:, 6:] = True
    return _build_case(
        name="two_adjacent_planes",
        region_specs=[("plane_left", GeometryType.PLANE, left, 4), ("plane_right", GeometryType.PLANE, right, 4)],
        seam_mask=seam,
        boundary_type=BoundaryType.ARTIFICIAL_SEAM,
    )


def plane_to_smooth_surface_case() -> SyntheticPlanningCase:
    shape = (8, 12)
    seam = np.zeros(shape, dtype=bool)
    seam[:, 5:7] = True
    plane = np.zeros(shape, dtype=bool)
    plane[:, :6] = True
    curve = np.zeros(shape, dtype=bool)
    curve[:, 6:] = True
    return _build_case(
        name="plane_to_smooth_surface",
        region_specs=[("plane", GeometryType.PLANE, plane, 4), ("smooth", GeometryType.SMOOTH_SURFACE, curve, 6)],
        seam_mask=seam,
        boundary_type=BoundaryType.FOLD,
    )


def curved_plate_with_hole_case() -> SyntheticPlanningCase:
    shape = (10, 14)
    seam = np.zeros(shape, dtype=bool)
    seam[:, 6:8] = True
    hole = np.zeros(shape, dtype=bool)
    hole[3:6, 3:5] = True
    left = np.zeros(shape, dtype=bool)
    left[:, :7] = True
    left &= ~hole
    right = np.zeros(shape, dtype=bool)
    right[:, 7:] = True
    return _build_case(
        name="curved_plate_with_hole",
        region_specs=[
            ("curve_left", GeometryType.SMOOTH_SURFACE, left, 6),
            ("curve_right", GeometryType.SMOOTH_SURFACE, right, 6),
        ],
        seam_mask=seam,
        boundary_type=BoundaryType.ARTIFICIAL_SEAM,
        hole_mask=hole,
    )
