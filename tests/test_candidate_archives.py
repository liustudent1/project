from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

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
from planning.candidate_graph import CandidateGraph
from planning.global_beam_planner import beam_plan
from planning.global_plan_archive import (
    HOME_NODE_ID,
    GlobalPlanLoader,
    GlobalPlanWriter,
    TransitionSegment,
    candidate_node_id,
)
from planning.robot_exporter import RobotExporter
from planning.surface_cells import GlobalSurfaceCellTable
from planning.synthetic_fixtures import SyntheticPlanningCase, two_adjacent_planes_case
from planning.trajectory_candidate import CandidateKey, TrajectoryCandidate
from envs.tool_frames import TCP_FRAME_CONTRACT_HASH, TCP_FRAME_SCHEMA_VERSION
from planning.deposition_contract import (
    DEPOSITION_MODEL_CONTRACT_HASH,
    DEPOSITION_MODEL_SCHEMA_VERSION,
)


def _metadata() -> ArchiveMetadata:
    return ArchiveMetadata(
        control_dt=0.02,
        config_hash=canonical_config_hash(
            {
                "fixture": "two_adjacent_planes",
                "control_dt": 0.02,
                "spray_model": "deterministic_test",
            }
        ),
    )


def _global_cells(shape: tuple[int, int]) -> GlobalSurfaceCellTable:
    rows, cols = np.indices(shape)
    positions = np.column_stack(
        (
            cols.reshape(-1) * 0.01,
            np.zeros(rows.size),
            rows.reshape(-1) * 0.01,
        )
    )
    normals = np.tile(np.array([[0.0, 1.0, 0.0]]), (rows.size, 1))
    return GlobalSurfaceCellTable(
        global_surface_cell_id=np.arange(rows.size, dtype=np.int64),
        position_base=positions,
        normal_base=normals,
        area=np.full(rows.size, 1.0e-4),
        source_geometry_hash="synthetic-two-plane-v1",
    )


def _trajectory(candidate: TrajectoryCandidate, metadata: ArchiveMetadata) -> CandidateTrajectoryData:
    count = len(candidate.spray_state_sequence)
    raw_action = np.zeros((count, 6), dtype=np.float64)
    raw_action[:, 5] = np.where(candidate.spray_state_sequence, 1.0, -1.0)
    base = 0.01 * int(candidate.key.candidate_id[1:])
    actual = np.zeros((count, 5), dtype=np.float64)
    actual[:, 0] = base + np.arange(count) * 0.002
    target = actual.copy()
    pose_base = np.zeros((count, 7), dtype=np.float64)
    pose_region = np.zeros((count, 7), dtype=np.float64)
    pose_base[:, 0] = actual[:, 0]
    pose_region[:, 0] = actual[:, 0]
    pose_base[:, 3] = 1.0
    pose_region[:, 3] = 1.0
    return CandidateTrajectoryData(
        raw_action=raw_action,
        absolute_joint_target=target,
        actual_joint_state=actual,
        tcp_pose_base=pose_base,
        tcp_pose_region=pose_region,
        spray_state=candidate.spray_state_sequence,
        timestamps=np.arange(count, dtype=np.float64) * metadata.control_dt,
    )


def _write_candidate_archive(
    root: Path,
    case: SyntheticPlanningCase,
) -> tuple[CandidateLoader, ArchiveMetadata, GlobalSurfaceCellTable]:
    metadata = _metadata()
    cells = _global_cells(case.base_thickness.shape)
    writer = CandidateWriter(root, metadata, cells, archive_mode="evaluation")
    mapping = cells.global_surface_cell_id.reshape(case.base_thickness.shape)
    for candidate in case.candidate_graph.nodes.values():
        thickness = ThicknessDeltaData.from_local_dense(candidate.thickness_delta, mapping)
        region = case.region_graph.nodes[candidate.key.region_id]
        signatures = tuple(
            signature_from_global_grid(
                boundary_id=boundary.boundary_id,
                boundary_type=boundary.boundary_type,
                region_id=boundary.region_id,
                neighbor_region_id=boundary.neighbor_region_id,
                cell_ids=np.asarray(boundary.cell_indices, dtype=np.int64),
                thickness_delta=candidate.thickness_delta,
            )
            for boundary in region.boundaries
        )
        writer.write(
            candidate,
            _trajectory(candidate, metadata),
            thickness,
            signatures,
            validation={
                "status": "PASS",
                "joint_limits": True,
                "collision_free": True,
                "independent_rollout": True,
            },
        )
    writer.write_graph(case.candidate_graph)
    return CandidateLoader(root), metadata, cells


def _transition(
    source: str,
    target: str,
    start_joint: np.ndarray,
    end_joint: np.ndarray,
    metadata: ArchiveMetadata,
) -> TransitionSegment:
    states = np.stack((start_joint, end_joint))
    pose = np.zeros((2, 7), dtype=np.float64)
    pose[:, 3] = 1.0
    return TransitionSegment(
        source,
        target,
        CandidateTrajectoryData(
            raw_action=np.column_stack((np.zeros((2, 5)), -np.ones(2))),
            absolute_joint_target=states,
            actual_joint_state=states,
            tcp_pose_base=pose,
            tcp_pose_region=pose,
            spray_state=np.zeros(2, dtype=bool),
            timestamps=np.arange(2, dtype=np.float64) * metadata.control_dt,
        ),
    )


def test_global_surface_cell_ids_are_stable_under_input_reordering() -> None:
    cells = _global_cells((4, 5))
    order = np.array([7, 3, 11, 0, 18, 2, 5, 14, 1, 9, 4, 16, 8, 6, 12, 10, 15, 13, 17, 19])
    first = GlobalSurfaceCellTable.from_unordered_cells(
        cells.position_base,
        cells.normal_base,
        cells.area,
        source_geometry_hash="same",
    )
    second = GlobalSurfaceCellTable.from_unordered_cells(
        cells.position_base[order],
        cells.normal_base[order],
        cells.area[order],
        source_geometry_hash="same",
    )
    assert first.content_hash == second.content_hash
    assert np.array_equal(
        first.lookup_ids(cells.position_base, cells.normal_base),
        second.lookup_ids(cells.position_base, cells.normal_base),
    )


def test_candidate_writer_creates_required_files_and_round_trips(tmp_path) -> None:
    case = two_adjacent_planes_case()
    loader, metadata, _ = _write_candidate_archive(tmp_path / "archive", case)
    entry = loader.load_index()[0]
    directory = loader.root / entry.relative_path
    assert {
        "manifest.json",
        "trajectory.npz",
        "thickness_delta.npz",
        "boundary_signature.npz",
        "metrics.json",
        "validation.json",
    }.issubset({path.name for path in directory.iterdir()})
    loaded = loader.load_full(entry.key)
    assert loaded.trajectory.raw_action.shape[1] == 6
    assert loaded.trajectory.absolute_joint_target.shape[1] == 5
    assert loaded.trajectory.actual_joint_state.shape[1] == 5
    assert loaded.trajectory.tcp_pose_base.shape[1] == 7
    assert loaded.trajectory.tcp_pose_region.shape[1] == 7
    assert loaded.thickness.local_dense_region_grid.shape == case.base_thickness.shape
    assert loaded.thickness.global_surface_cell_id.size > 0
    assert loaded.metadata == metadata
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["units"]["length"] == "m"
    assert manifest["quaternion_order"] == "wxyz"
    assert manifest["tcp_frame_schema_version"] == TCP_FRAME_SCHEMA_VERSION
    assert manifest["tcp_frame_contract_hash"] == TCP_FRAME_CONTRACT_HASH
    assert loader.metadata.tcp_frame_schema_version == TCP_FRAME_SCHEMA_VERSION
    assert loader.metadata.tcp_frame_contract_hash == TCP_FRAME_CONTRACT_HASH
    assert manifest["deposition_model_schema_version"] == DEPOSITION_MODEL_SCHEMA_VERSION
    assert manifest["deposition_model_contract_hash"] == DEPOSITION_MODEL_CONTRACT_HASH
    assert loader.metadata.deposition_model_contract_hash == DEPOSITION_MODEL_CONTRACT_HASH
    loader.validate_deposition_model_contract(metadata)
    loader.require_physical_replay()


def test_repair_candidate_requires_and_saves_baseline_binding(tmp_path) -> None:
    case = two_adjacent_planes_case()
    metadata = _metadata()
    cells = _global_cells(case.base_thickness.shape)
    writer = CandidateWriter(
        tmp_path / "archive", metadata, cells, archive_mode="evaluation"
    )
    candidate = next(iter(case.candidate_graph.nodes.values()))
    thickness = ThicknessDeltaData.from_local_dense(
        candidate.thickness_delta,
        cells.global_surface_cell_id.reshape(case.base_thickness.shape),
    )
    with pytest.raises(ValueError, match="baseline_plan_id"):
        writer.write(
            candidate,
            _trajectory(candidate, metadata),
            thickness,
            (),
            validation={"status": "PASS"},
            candidate_kind="repair",
        )
    directory = writer.write(
        candidate,
        _trajectory(candidate, metadata),
        thickness,
        (),
        validation={"status": "PASS"},
        candidate_kind="repair",
        baseline_plan_id="plan_baseline_001",
        baseline_thickness_hash="abc123",
    )
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["baseline_plan_id"] == "plan_baseline_001"
    assert manifest["baseline_thickness_hash"] == "abc123"


def test_beam_search_uses_lightweight_archive_without_trajectory_arrays(tmp_path) -> None:
    case = two_adjacent_planes_case()
    loader, _, _ = _write_candidate_archive(tmp_path / "archive", case)
    for entry in loader.load_index():
        (loader.root / entry.relative_path / "trajectory.npz").unlink()
    graph = loader.load_candidate_graph()
    plan = beam_plan(graph, width=32)
    assert tuple(key.candidate_id for key in plan.route) == ("c0", "c0")
    assert loader.load_planning_record(plan.route[0]).boundary_signatures
    with (loader.root / "candidate_index.csv").open(newline="", encoding="utf-8") as handle:
        fields = csv.DictReader(handle).fieldnames
    assert fields is not None
    assert "raw_action" not in fields and "actual_joint_state" not in fields


def test_global_plan_export_load_replay_and_robot_csv(tmp_path) -> None:
    case = two_adjacent_planes_case()
    loader, metadata, cells = _write_candidate_archive(tmp_path / "candidate_archive", case)
    graph = loader.load_candidate_graph()
    plan = beam_plan(graph, width=32)
    home = np.zeros(5, dtype=np.float64)
    loaded_candidates = {key: loader.load_full(key) for key in plan.route}
    first = plan.route[0]
    second = plan.route[1]
    first_start = loaded_candidates[first].trajectory.actual_joint_state[0]
    first_end = loaded_candidates[first].trajectory.actual_joint_state[-1]
    second_start = loaded_candidates[second].trajectory.actual_joint_state[0]
    second_end = loaded_candidates[second].trajectory.actual_joint_state[-1]
    transitions = (
        _transition(HOME_NODE_ID, candidate_node_id(first), home, first_start, metadata),
        _transition(candidate_node_id(first), candidate_node_id(second), first_end, second_start, metadata),
        _transition(candidate_node_id(second), HOME_NODE_ID, second_end, home, metadata),
    )
    output = GlobalPlanWriter(tmp_path / "global_plan", metadata, cells).write(
        plan_id="synthetic_plan_001",
        plan=plan,
        candidate_loader=loader,
        transitions=transitions,
        base_thickness=np.zeros(cells.cell_count),
        final_metrics={"coverage": 1.0, "overpaint": 0.0},
        home_joint_position=home,
    )
    assert {
        "selected_candidates.json",
        "transitions.npz",
        "final_trajectory.npz",
        "final_thickness.npz",
        "final_metrics.json",
    }.issubset({path.name for path in output.iterdir()})
    plan_loader = GlobalPlanLoader(output)
    loaded = plan_loader.load()
    selected_manifest = json.loads(
        (output / "selected_candidates.json").read_text(encoding="utf-8")
    )
    assert selected_manifest["tcp_frame_schema_version"] == TCP_FRAME_SCHEMA_VERSION
    assert selected_manifest["tcp_frame_contract_hash"] == TCP_FRAME_CONTRACT_HASH
    assert loaded.metadata.tcp_frame_schema_version == TCP_FRAME_SCHEMA_VERSION
    assert loaded.metadata.tcp_frame_contract_hash == TCP_FRAME_CONTRACT_HASH
    assert selected_manifest["deposition_model_schema_version"] == DEPOSITION_MODEL_SCHEMA_VERSION
    assert selected_manifest["deposition_model_contract_hash"] == DEPOSITION_MODEL_CONTRACT_HASH
    assert loaded.metadata.deposition_model_contract_hash == DEPOSITION_MODEL_CONTRACT_HASH
    plan_loader.require_physical_replay(loaded)
    plan_loader.validate_home_and_transitions(loaded)
    comparison = plan_loader.validate_archive_replay(loaded, loader)
    assert comparison.max_abs_error == pytest.approx(0.0)
    assert comparison.rmse == pytest.approx(0.0)
    robot_csv = RobotExporter().export_csv(loaded, tmp_path / "robot_plan.csv")
    with robot_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert rows
    assert {"time", "move1", "move2", "move3", "rotate1", "rotate2", "spray"}.issubset(
        reader.fieldnames or ()
    )
    assert rows[0]["spray"] == "0" and rows[-1]["spray"] == "0"
    assert rows[0]["deposition_model_contract_hash"] == DEPOSITION_MODEL_CONTRACT_HASH
    command = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "scripts" / "play_global_plan.py"),
        "--plan",
        str(output),
        "--robot_csv",
        str(tmp_path / "robot_plan_cli.csv"),
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    assert "Home start/end verified" in completed.stdout
