from __future__ import annotations

import numpy as np
import pytest

from planning.archive_schema import ArchiveMetadata, canonical_config_hash
from planning.boundary_signature import signature_from_global_grid
from planning.candidate_archive import (
    CandidateLoader,
    CandidateTrajectoryData,
    CandidateWriter,
    ThicknessDeltaData,
)
from planning.candidate_graph import CandidateGraph, HomeTransition
from planning.deposition_kernel import (
    DepositionKernelConfig,
    compare_thickness,
    recompute_thickness_from_trajectory,
)
from planning.region_schema import BoundaryType
from planning.surface_cells import GlobalSurfaceCellTable
from planning.trajectory_candidate import (
    CandidateKey,
    CandidateMetrics,
    TrajectoryCandidate,
)


def _metadata() -> ArchiveMetadata:
    return ArchiveMetadata(
        control_dt=0.02,
        config_hash=canonical_config_hash({"mode": "region_autonomous"}),
    )


def _surface_cells() -> GlobalSurfaceCellTable:
    return GlobalSurfaceCellTable.from_unordered_cells(
        position_base=np.array(
            [
                [0.35, -0.01, -0.01],
                [0.35, -0.01, 0.01],
                [0.35, 0.01, -0.01],
                [0.35, 0.01, 0.01],
            ]
        ),
        normal_base=np.tile(np.array([[1.0, 0.0, 0.0]]), (4, 1)),
        area=np.full(4, 1.0e-4),
        source_geometry_hash="mesh-v1",
        mesh_hash="mesh-v1",
        subdivision_config_hash=canonical_config_hash({"grid": [2, 2]}),
        coordinate_frame="robot_base",
    )


def _trajectory() -> CandidateTrajectoryData:
    count = 3
    tcp_pose = np.tile(
        np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]),
        (count, 1),
    )
    return CandidateTrajectoryData(
        raw_action=np.zeros((count, 6)),
        absolute_joint_target=np.zeros((count, 5)),
        actual_joint_state=np.zeros((count, 5)),
        tcp_pose_base=tcp_pose,
        tcp_pose_region=tcp_pose,
        spray_state=np.ones(count, dtype=bool),
        timestamps=np.arange(count) * 0.02,
        distance_to_surface=np.full(count, 0.35),
        normal_error=np.zeros(count),
        joint_limit_margin=np.full(count, 0.1),
        collision_state=np.zeros(count, dtype=bool),
        feasibility_state=np.ones(count, dtype=bool),
    )


def _candidate(
    key: CandidateKey,
    trajectory: CandidateTrajectoryData,
    thickness: ThicknessDeltaData,
) -> TrajectoryCandidate:
    return TrajectoryCandidate(
        key=key,
        rollout_id=f"rollout-{key.candidate_id}",
        entry_pose=trajectory.tcp_pose_region[0],
        exit_pose=trajectory.tcp_pose_region[-1],
        selected_scan_direction=np.array([1.0, 0.0]),
        task_space_path=trajectory.tcp_pose_region,
        joint_space_path=trajectory.actual_joint_state,
        spray_state_sequence=trajectory.spray_state,
        thickness_delta=thickness.local_dense_region_grid,
        intrinsic_cost=0.1,
        metrics=CandidateMetrics(
            coverage=1.0,
            underpaint=0.0,
            overpaint=0.0,
            uniformity=1.0,
            spray_time=0.06,
            total_time=0.04,
        ),
        metadata={"direction": "forward"},
    )


def test_three_thickness_layers_round_trip_and_compare(tmp_path) -> None:
    metadata = _metadata()
    cells = _surface_cells()
    mapping = cells.global_surface_cell_id.reshape(2, 2)
    trajectory = _trajectory()
    offline = recompute_thickness_from_trajectory(
        trajectory,
        cells,
        DepositionKernelConfig(
            deposit_rate_per_second=1.0,
            cone_half_angle_deg=12.0,
            min_alignment_cos=0.99,
        ),
        local_to_global_surface_cell_id=mapping,
    )
    original = ThicknessDeltaData.from_local_dense(
        offline.local_dense_region_grid.copy(),
        mapping,
    )
    isaac = ThicknessDeltaData.from_local_dense(
        offline.local_dense_region_grid * 1.01,
        mapping,
    )
    key = CandidateKey("region0", "candidate0")
    candidate = _candidate(key, trajectory, original)
    signature = signature_from_global_grid(
        boundary_id="outer0",
        boundary_type=BoundaryType.OUTER,
        region_id=key.region_id,
        neighbor_region_id=None,
        cell_ids=np.array([0, 1, 2, 3]),
        thickness_delta=original.local_dense_region_grid,
    )
    writer = CandidateWriter(
        tmp_path,
        metadata,
        cells,
        part_reference="synthetic-part",
        process_config={"deposit_rate_per_second": 1.0},
        archive_mode="evaluation",
    )
    writer.write(
        candidate,
        trajectory,
        original,
        (signature,),
        validation={"valid": True, "status": "PASS"},
        offline_recomputed_thickness=offline,
        isaac_replayed_thickness=isaac,
    )

    loaded = CandidateLoader(tmp_path).load_full(key)
    assert loaded.offline_recomputed_thickness is not None
    assert loaded.isaac_replayed_thickness is not None
    assert loaded.trajectory.distance_to_surface.tolist() == [0.35] * 3
    assert compare_thickness(original, loaded.offline_recomputed_thickness, cells).rmse == 0.0
    assert compare_thickness(original, loaded.isaac_replayed_thickness, cells).rmse > 0.0


def test_invalid_candidate_is_archived_but_excluded_from_graph(tmp_path) -> None:
    metadata = _metadata()
    cells = _surface_cells()
    mapping = cells.global_surface_cell_id.reshape(2, 2)
    trajectory = _trajectory()
    thickness = ThicknessDeltaData.from_local_dense(
        np.full((2, 2), 0.9),
        mapping,
    )
    writer = CandidateWriter(
        tmp_path, metadata, cells, archive_mode="evaluation"
    )
    valid_key = CandidateKey("region0", "valid")
    invalid_key = CandidateKey("region0", "invalid")
    for key, valid in ((valid_key, True), (invalid_key, False)):
        writer.write(
            _candidate(key, trajectory, thickness),
            trajectory,
            thickness,
            (),
            validation={
                "valid": valid,
                "status": "PASS" if valid else "FAIL",
            },
        )

    graph = CandidateGraph()
    graph.add_candidate(_candidate(valid_key, trajectory, thickness))
    graph.add_home_start(HomeTransition(valid_key, 0.0))
    graph.add_home_end(HomeTransition(valid_key, 0.0))
    writer.write_graph(graph)

    loader = CandidateLoader(tmp_path)
    index = loader.load_index_by_key()
    assert index[valid_key].valid
    assert not index[invalid_key].valid
    assert set(loader.load_candidate_graph().nodes) == {valid_key}
    with pytest.raises(ValueError, match="binding mismatch"):
        loader.validate_part_binding(
            mesh_hash="wrong-mesh",
            subdivision_config_hash=cells.subdivision_config_hash,
            coordinate_frame=cells.coordinate_frame,
        )


def test_candidate_archive_modes_gate_parallel_environment_writes(tmp_path) -> None:
    metadata = _metadata()
    cells = _surface_cells()
    default_root = tmp_path / "default_disabled"
    default_disabled = CandidateWriter(default_root, metadata, cells)
    assert not default_disabled.should_archive(0)
    assert not default_root.exists()

    disabled_root = tmp_path / "disabled"
    disabled = CandidateWriter(
        disabled_root,
        metadata,
        cells,
        archive_mode="disabled",
    )
    assert not disabled.should_archive(0)
    assert not disabled_root.exists()

    sampled = CandidateWriter(
        tmp_path / "sampled",
        metadata,
        cells,
        archive_mode="sampled",
        sampled_env_ids=(0,),
    )
    assert sampled.should_archive(0)
    assert not sampled.should_archive(1)

    evaluation = CandidateWriter(
        tmp_path / "evaluation",
        metadata,
        cells,
        archive_mode="evaluation",
    )
    assert evaluation.should_archive(0)
    assert evaluation.should_archive(4095)
