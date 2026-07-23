from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from planning.archive_schema import (
    ArchiveMetadata,
    array_hash,
    validate_metadata,
    write_json_atomic,
    write_npz_atomic,
)
from planning.candidate_archive import CandidateLoader, CandidateTrajectoryData
from planning.candidate_graph import GlobalPlan
from planning.surface_cells import GlobalSurfaceCellTable
from planning.trajectory_candidate import CandidateKey


HOME_NODE_ID = "HOME"


def candidate_node_id(key: CandidateKey) -> str:
    return f"{key.region_id}/{key.candidate_id}"


@dataclass(frozen=True)
class TransitionSegment:
    source_node_id: str
    target_node_id: str
    trajectory: CandidateTrajectoryData

    def __post_init__(self) -> None:
        if np.any(self.trajectory.spray_state):
            raise ValueError("all global plan transition segments must keep spray off")


@dataclass(frozen=True)
class GlobalTrajectoryData:
    trajectory: CandidateTrajectoryData
    block_offsets: np.ndarray
    block_kind: np.ndarray
    block_id: np.ndarray


@dataclass(frozen=True)
class ThicknessReplayComparison:
    max_abs_error: float
    rmse: float
    predicted_hash: str
    replayed_hash: str


@dataclass(frozen=True)
class LoadedGlobalPlan:
    plan_id: str
    plan: GlobalPlan
    selected_candidates: tuple[CandidateKey, ...]
    candidate_archive_reference: str
    home_joint_position: np.ndarray
    trajectory: GlobalTrajectoryData
    base_thickness: np.ndarray
    predicted_thickness: np.ndarray
    final_metrics: dict[str, object]
    metadata: ArchiveMetadata
    part_reference: str = ""
    process_config: dict[str, object] | None = None
    global_surface_binding_hash: str = ""
    mesh_hash: str = ""
    subdivision_config_hash: str = ""
    surface_cell_coordinate_frame: str = "robot_base"
    surface_cell_schema_version: int = 1


class GlobalPlanWriter:
    def __init__(
        self,
        output_directory: str | Path,
        metadata: ArchiveMetadata,
        global_cells: GlobalSurfaceCellTable,
    ) -> None:
        self.output_directory = Path(output_directory)
        self.metadata = metadata
        self.global_cells = global_cells

    def write(
        self,
        *,
        plan_id: str,
        plan: GlobalPlan,
        candidate_loader: CandidateLoader,
        transitions: Iterable[TransitionSegment],
        base_thickness: np.ndarray,
        final_metrics: Mapping[str, object],
        home_joint_position: np.ndarray,
    ) -> Path:
        validate_metadata(self.metadata, candidate_loader.metadata)
        if candidate_loader.global_cells.binding_hash != self.global_cells.binding_hash:
            raise ValueError(
                "candidate archive and global plan use different part/surface "
                "cell bindings"
            )
        route = tuple(plan.route)
        transition_segments = tuple(transitions)
        self._validate_transition_chain(route, transition_segments)
        base = np.asarray(base_thickness, dtype=np.float64).reshape(-1)
        if len(base) != self.global_cells.cell_count:
            raise ValueError("base thickness must contain one value per global surface cell")
        home = np.asarray(home_joint_position, dtype=np.float64).reshape(-1)
        if home.shape != (5,):
            raise ValueError("Home joint position must have five values")

        loaded = {key: candidate_loader.load_full(key) for key in route}
        blocks: list[tuple[str, str, CandidateTrajectoryData]] = []
        for index, key in enumerate(route):
            transition = transition_segments[index]
            blocks.append(("transition", f"{transition.source_node_id}->{transition.target_node_id}", transition.trajectory))
            blocks.append(("candidate", candidate_node_id(key), loaded[key].trajectory))
        final_transition = transition_segments[-1]
        blocks.append(
            (
                "transition",
                f"{final_transition.source_node_id}->{final_transition.target_node_id}",
                final_transition.trajectory,
            )
        )
        final_trajectory = self._concatenate_blocks(blocks)
        predicted = base.copy()
        dense_index = self.global_cells.dense_index()
        for key in route:
            thickness = loaded[key].thickness
            for cell_id, value in zip(thickness.global_surface_cell_id, thickness.global_delta_thickness):
                predicted[dense_index[int(cell_id)]] += float(value)

        output = self.output_directory
        output.mkdir(parents=True, exist_ok=True)
        archive_reference = os.path.relpath(candidate_loader.root, output).replace("\\", "/")
        selected_payload = {
            **self.metadata.to_dict(),
            "artifact_type": "global_plan_selection",
            "plan_id": plan_id,
            "solver": plan.solver,
            "candidate_archive_reference": archive_reference,
            "part_reference": candidate_loader.part_reference,
            "process_config": candidate_loader.process_config,
            "global_surface_cell_hash": self.global_cells.content_hash,
            "global_surface_binding_hash": self.global_cells.binding_hash,
            "mesh_hash": self.global_cells.mesh_hash,
            "surface_cell_schema_version": self.global_cells.schema_version,
            "subdivision_config_hash": self.global_cells.subdivision_config_hash,
            "surface_cell_coordinate_frame": self.global_cells.coordinate_frame,
            "home_node_id": HOME_NODE_ID,
            "home_joint_position": home.tolist(),
            "route": [
                {
                    "order": index,
                    "region_id": key.region_id,
                    "candidate_id": key.candidate_id,
                    "node_id": candidate_node_id(key),
                }
                for index, key in enumerate(route)
            ],
            "costs": {
                "node": plan.node_cost,
                "transition": plan.transition_cost,
                "seam": plan.seam_cost,
                "start": plan.start_cost,
                "end": plan.end_cost,
                "total": plan.total_cost,
            },
        }
        write_json_atomic(output / "selected_candidates.json", selected_payload)
        self._write_transitions(output / "transitions.npz", transition_segments)
        write_npz_atomic(
            output / "final_trajectory.npz",
            **self.metadata.to_npz_fields(),
            raw_action=final_trajectory.trajectory.raw_action,
            absolute_joint_target=final_trajectory.trajectory.absolute_joint_target,
            actual_joint_state=final_trajectory.trajectory.actual_joint_state,
            tcp_pose_base=final_trajectory.trajectory.tcp_pose_base,
            tcp_pose_region=final_trajectory.trajectory.tcp_pose_region,
            spray_state=final_trajectory.trajectory.spray_state,
            timestamps=final_trajectory.trajectory.timestamps,
            distance_to_surface=final_trajectory.trajectory.distance_to_surface,
            normal_error=final_trajectory.trajectory.normal_error,
            joint_limit_margin=final_trajectory.trajectory.joint_limit_margin,
            collision_state=final_trajectory.trajectory.collision_state,
            feasibility_state=final_trajectory.trajectory.feasibility_state,
            block_offsets=final_trajectory.block_offsets,
            block_kind=final_trajectory.block_kind,
            block_id=final_trajectory.block_id,
        )
        write_npz_atomic(
            output / "final_thickness.npz",
            **self.metadata.to_npz_fields(),
            global_surface_cell_id=self.global_cells.global_surface_cell_id,
            base_thickness=base,
            predicted_thickness=predicted,
            predicted_thickness_hash=np.asarray(array_hash(predicted)),
            global_surface_cell_hash=np.asarray(self.global_cells.content_hash),
            global_surface_binding_hash=np.asarray(self.global_cells.binding_hash),
            mesh_hash=np.asarray(self.global_cells.mesh_hash),
            surface_cell_schema_version=np.asarray(
                self.global_cells.schema_version,
                dtype=np.int32,
            ),
            subdivision_config_hash=np.asarray(
                self.global_cells.subdivision_config_hash
            ),
            surface_cell_coordinate_frame=np.asarray(
                self.global_cells.coordinate_frame
            ),
        )
        write_json_atomic(
            output / "final_metrics.json",
            {
                **self.metadata.to_dict(),
                "artifact_type": "global_plan_metrics",
                "plan_id": plan_id,
                "metrics": dict(final_metrics),
            },
        )
        return output

    def _validate_transition_chain(
        self,
        route: tuple[CandidateKey, ...],
        transitions: tuple[TransitionSegment, ...],
    ) -> None:
        if not route:
            raise ValueError("global plan route cannot be empty")
        if len(transitions) != len(route) + 1:
            raise ValueError("global plan requires Home start, inter-candidate, and Home end transitions")
        expected = [(HOME_NODE_ID, candidate_node_id(route[0]))]
        expected.extend(
            (candidate_node_id(source), candidate_node_id(target))
            for source, target in zip(route, route[1:])
        )
        expected.append((candidate_node_id(route[-1]), HOME_NODE_ID))
        actual = [(item.source_node_id, item.target_node_id) for item in transitions]
        if actual != expected:
            raise ValueError(f"transition chain mismatch: expected={expected} actual={actual}")

    def _concatenate_blocks(
        self,
        blocks: list[tuple[str, str, CandidateTrajectoryData]],
    ) -> GlobalTrajectoryData:
        offsets = [0]
        kinds = []
        ids = []
        arrays = {
            "raw_action": [],
            "absolute_joint_target": [],
            "actual_joint_state": [],
            "tcp_pose_base": [],
            "tcp_pose_region": [],
            "spray_state": [],
            "distance_to_surface": [],
            "normal_error": [],
            "joint_limit_margin": [],
            "collision_state": [],
            "feasibility_state": [],
        }
        for kind, block_id, trajectory in blocks:
            kinds.append(kind)
            ids.append(block_id)
            for name in arrays:
                arrays[name].append(getattr(trajectory, name))
            offsets.append(offsets[-1] + trajectory.step_count)
        total = offsets[-1]
        timestamps = np.arange(total, dtype=np.float64) * self.metadata.control_dt
        trajectory = CandidateTrajectoryData(
            raw_action=np.concatenate(arrays["raw_action"], axis=0),
            absolute_joint_target=np.concatenate(arrays["absolute_joint_target"], axis=0),
            actual_joint_state=np.concatenate(arrays["actual_joint_state"], axis=0),
            tcp_pose_base=np.concatenate(arrays["tcp_pose_base"], axis=0),
            tcp_pose_region=np.concatenate(arrays["tcp_pose_region"], axis=0),
            spray_state=np.concatenate(arrays["spray_state"], axis=0),
            timestamps=timestamps,
            distance_to_surface=np.concatenate(
                arrays["distance_to_surface"], axis=0
            ),
            normal_error=np.concatenate(arrays["normal_error"], axis=0),
            joint_limit_margin=np.concatenate(
                arrays["joint_limit_margin"], axis=0
            ),
            collision_state=np.concatenate(arrays["collision_state"], axis=0),
            feasibility_state=np.concatenate(
                arrays["feasibility_state"], axis=0
            ),
        )
        return GlobalTrajectoryData(
            trajectory,
            np.asarray(offsets, dtype=np.int64),
            np.asarray(kinds),
            np.asarray(ids),
        )

    def _write_transitions(
        self,
        path: Path,
        transitions: tuple[TransitionSegment, ...],
    ) -> None:
        combined = self._concatenate_blocks(
            [
                ("transition", f"{item.source_node_id}->{item.target_node_id}", item.trajectory)
                for item in transitions
            ]
        )
        write_npz_atomic(
            path,
            **self.metadata.to_npz_fields(),
            source_node_id=np.asarray([item.source_node_id for item in transitions]),
            target_node_id=np.asarray([item.target_node_id for item in transitions]),
            segment_offsets=combined.block_offsets,
            raw_action=combined.trajectory.raw_action,
            absolute_joint_target=combined.trajectory.absolute_joint_target,
            actual_joint_state=combined.trajectory.actual_joint_state,
            tcp_pose_base=combined.trajectory.tcp_pose_base,
            tcp_pose_region=combined.trajectory.tcp_pose_region,
            spray_state=combined.trajectory.spray_state,
            timestamps=combined.trajectory.timestamps,
            distance_to_surface=combined.trajectory.distance_to_surface,
            normal_error=combined.trajectory.normal_error,
            joint_limit_margin=combined.trajectory.joint_limit_margin,
            collision_state=combined.trajectory.collision_state,
            feasibility_state=combined.trajectory.feasibility_state,
        )


class GlobalPlanLoader:
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    @staticmethod
    def require_physical_replay(loaded: LoadedGlobalPlan) -> None:
        loaded.metadata.require_physical_replay()

    def load(self) -> LoadedGlobalPlan:
        selected = json.loads((self.directory / "selected_candidates.json").read_text(encoding="utf-8"))
        metadata = ArchiveMetadata.from_dict(selected)
        route = tuple(CandidateKey(item["region_id"], item["candidate_id"]) for item in selected["route"])
        costs = selected["costs"]
        plan = GlobalPlan(
            route=route,
            node_cost=float(costs["node"]),
            transition_cost=float(costs["transition"]),
            seam_cost=float(costs["seam"]),
            start_cost=float(costs["start"]),
            end_cost=float(costs["end"]),
            solver=str(selected["solver"]),
        )
        trajectory = self._load_final_trajectory(metadata)
        with np.load(self.directory / "final_thickness.npz", allow_pickle=False) as archive:
            validate_metadata(metadata, ArchiveMetadata.from_npz(archive))
            base = archive["base_thickness"].copy()
            predicted = archive["predicted_thickness"].copy()
            stored_hash = str(archive["predicted_thickness_hash"].item())
            stored_binding = str(
                archive["global_surface_binding_hash"].item()
            )
            stored_mesh_hash = str(archive["mesh_hash"].item())
        if array_hash(predicted) != stored_hash:
            raise ValueError("stored final thickness hash mismatch")
        selected_binding = str(selected.get("global_surface_binding_hash", ""))
        if selected_binding and stored_binding != selected_binding:
            raise ValueError("global plan surface binding mismatch")
        selected_mesh_hash = str(selected.get("mesh_hash", ""))
        if selected_mesh_hash and stored_mesh_hash != selected_mesh_hash:
            raise ValueError("global plan mesh hash mismatch")
        metrics_payload = json.loads((self.directory / "final_metrics.json").read_text(encoding="utf-8"))
        validate_metadata(metadata, ArchiveMetadata.from_dict(metrics_payload))
        return LoadedGlobalPlan(
            plan_id=str(selected["plan_id"]),
            plan=plan,
            selected_candidates=route,
            candidate_archive_reference=str(selected["candidate_archive_reference"]),
            home_joint_position=np.asarray(selected["home_joint_position"], dtype=np.float64),
            trajectory=trajectory,
            base_thickness=base,
            predicted_thickness=predicted,
            final_metrics=dict(metrics_payload["metrics"]),
            metadata=metadata,
            part_reference=str(selected.get("part_reference", "")),
            process_config=dict(selected.get("process_config", {})),
            global_surface_binding_hash=str(
                selected.get("global_surface_binding_hash", "")
            ),
            mesh_hash=str(selected.get("mesh_hash", "")),
            subdivision_config_hash=str(
                selected.get("subdivision_config_hash", "")
            ),
            surface_cell_coordinate_frame=str(
                selected.get("surface_cell_coordinate_frame", metadata.base_frame)
            ),
            surface_cell_schema_version=int(
                selected.get("surface_cell_schema_version", 1)
            ),
        )

    def _load_final_trajectory(self, metadata: ArchiveMetadata) -> GlobalTrajectoryData:
        with np.load(self.directory / "final_trajectory.npz", allow_pickle=False) as archive:
            validate_metadata(metadata, ArchiveMetadata.from_npz(archive))
            trajectory = CandidateTrajectoryData(
                archive["raw_action"],
                archive["absolute_joint_target"],
                archive["actual_joint_state"],
                archive["tcp_pose_base"],
                archive["tcp_pose_region"],
                archive["spray_state"],
                archive["timestamps"],
                archive["distance_to_surface"],
                archive["normal_error"],
                archive["joint_limit_margin"],
                archive["collision_state"],
                archive["feasibility_state"],
            )
            return GlobalTrajectoryData(
                trajectory,
                archive["block_offsets"].copy(),
                archive["block_kind"].copy(),
                archive["block_id"].copy(),
            )

    def load_transitions(self, metadata: ArchiveMetadata) -> tuple[TransitionSegment, ...]:
        with np.load(self.directory / "transitions.npz", allow_pickle=False) as archive:
            validate_metadata(metadata, ArchiveMetadata.from_npz(archive))
            offsets = archive["segment_offsets"]
            result = []
            for index, (source, target) in enumerate(zip(archive["source_node_id"], archive["target_node_id"])):
                section = slice(int(offsets[index]), int(offsets[index + 1]))
                result.append(
                    TransitionSegment(
                        str(source),
                        str(target),
                        CandidateTrajectoryData(
                            archive["raw_action"][section].copy(),
                            archive["absolute_joint_target"][section].copy(),
                            archive["actual_joint_state"][section].copy(),
                            archive["tcp_pose_base"][section].copy(),
                            archive["tcp_pose_region"][section].copy(),
                            archive["spray_state"][section].copy(),
                            archive["timestamps"][section].copy(),
                            archive["distance_to_surface"][section].copy(),
                            archive["normal_error"][section].copy(),
                            archive["joint_limit_margin"][section].copy(),
                            archive["collision_state"][section].copy(),
                            archive["feasibility_state"][section].copy(),
                        ),
                    )
                )
        return tuple(result)

    def validate_archive_replay(
        self,
        loaded: LoadedGlobalPlan,
        candidate_loader: CandidateLoader,
    ) -> ThicknessReplayComparison:
        validate_metadata(loaded.metadata, candidate_loader.metadata)
        if candidate_loader.global_cells.binding_hash != str(
            json.loads(
                (self.directory / "selected_candidates.json").read_text(
                    encoding="utf-8"
                )
            )["global_surface_binding_hash"]
        ):
            raise ValueError("global plan and candidate archive part binding mismatch")
        replayed = loaded.base_thickness.copy()
        dense_index = candidate_loader.global_cells.dense_index()
        candidate_blocks = {
            str(block_id)
            for kind, block_id in zip(loaded.trajectory.block_kind, loaded.trajectory.block_id)
            if str(kind) == "candidate"
        }
        expected_blocks = {candidate_node_id(key) for key in loaded.selected_candidates}
        if candidate_blocks != expected_blocks:
            raise ValueError("final trajectory candidate blocks do not match selected candidates")
        for key in loaded.selected_candidates:
            delta = candidate_loader.load_full(key).thickness
            for cell_id, value in zip(delta.global_surface_cell_id, delta.global_delta_thickness):
                replayed[dense_index[int(cell_id)]] += float(value)
        error = replayed - loaded.predicted_thickness
        return ThicknessReplayComparison(
            max_abs_error=float(np.max(np.abs(error))) if len(error) else 0.0,
            rmse=float(np.sqrt(np.mean(error**2))) if len(error) else 0.0,
            predicted_hash=array_hash(loaded.predicted_thickness),
            replayed_hash=array_hash(replayed),
        )

    def validate_home_and_transitions(
        self,
        loaded: LoadedGlobalPlan,
        *,
        joint_tolerance: float = 1.0e-8,
    ) -> None:
        states = loaded.trajectory.trajectory.actual_joint_state
        if not len(states):
            raise ValueError("final trajectory is empty")
        if not np.allclose(states[0], loaded.home_joint_position, atol=joint_tolerance):
            raise ValueError("final trajectory does not start at fixed Home")
        if not np.allclose(states[-1], loaded.home_joint_position, atol=joint_tolerance):
            raise ValueError("final trajectory does not return to fixed Home")
        transitions = self.load_transitions(loaded.metadata)
        if any(np.any(item.trajectory.spray_state) for item in transitions):
            raise ValueError("one or more transition segments enable spray")
