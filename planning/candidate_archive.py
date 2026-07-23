from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from envs.tool_frames import (
    require_matching_tcp_frame_contracts,
    tcp_frame_metadata_from_mapping,
)

from planning.archive_schema import (
    ArchiveMetadata,
    array_hash,
    validate_metadata,
    write_json_atomic,
    write_npz_atomic,
)
from planning.deposition_contract import (
    deposition_model_metadata_from_mapping,
    require_matching_deposition_model_contracts,
)
from planning.boundary_signature import BoundaryThicknessSignature
from planning.candidate_graph import (
    CandidateGraph,
    HomeTransition,
    RouteTransition,
    SeamCompatibility,
)
from planning.graph_dataset import candidate_graph_record
from planning.region_schema import BoundaryType
from planning.surface_cells import GlobalSurfaceCellTable
from planning.trajectory_candidate import CandidateKey, CandidateMetrics, TrajectoryCandidate


_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9._-]+$")
_INDEX_FIELDS = (
    "schema_version",
    "units",
    "base_frame",
    "region_frame",
    "quaternion_order",
    "control_dt",
    "config_hash",
    "tcp_frame_schema_version",
    "tcp_frame_contract_hash",
    "tcp_frame_source",
    "tcp_frame_physical_confirmation",
    "deposition_model_schema_version",
    "deposition_model_contract_hash",
    "deposition_model_source",
    "deposition_model_dtype",
    "deposition_accumulation_semantics",
    "deposition_max_thickness",
    "region_id",
    "candidate_id",
    "candidate_kind",
    "relative_path",
    "rollout_id",
    "generation_mode",
    "direction",
    "intrinsic_cost",
    "coverage",
    "underpaint",
    "overpaint",
    "uniformity",
    "total_time",
    "safety_score",
    "failure_probability",
    "boundary_count",
    "valid",
    "baseline_plan_id",
    "baseline_thickness_hash",
)


def _safe_component(value: str) -> str:
    if not _SAFE_COMPONENT.fullmatch(value):
        raise ValueError(f"archive identifier contains unsupported characters: {value!r}")
    return value


@dataclass(frozen=True)
class CandidateTrajectoryData:
    raw_action: np.ndarray
    absolute_joint_target: np.ndarray
    actual_joint_state: np.ndarray
    tcp_pose_base: np.ndarray
    tcp_pose_region: np.ndarray
    spray_state: np.ndarray
    timestamps: np.ndarray
    distance_to_surface: np.ndarray | None = None
    normal_error: np.ndarray | None = None
    joint_limit_margin: np.ndarray | None = None
    collision_state: np.ndarray | None = None
    feasibility_state: np.ndarray | None = None
    actual_spray_tcp_position: np.ndarray | None = None
    actual_spray_axis: np.ndarray | None = None
    spray_request: np.ndarray | None = None
    spray_enabled: np.ndarray | None = None
    spray_effective: np.ndarray | None = None
    affected_cell_count: np.ndarray | None = None
    step_dt: np.ndarray | None = None

    def __post_init__(self) -> None:
        arrays = {
            "raw_action": np.asarray(self.raw_action, dtype=np.float64),
            "absolute_joint_target": np.asarray(self.absolute_joint_target, dtype=np.float64),
            "actual_joint_state": np.asarray(self.actual_joint_state, dtype=np.float64),
            "tcp_pose_base": np.asarray(self.tcp_pose_base, dtype=np.float64),
            "tcp_pose_region": np.asarray(self.tcp_pose_region, dtype=np.float64),
            "spray_state": np.asarray(self.spray_state, dtype=bool).reshape(-1),
            "timestamps": np.asarray(self.timestamps, dtype=np.float64).reshape(-1),
        }
        lengths = {len(value) for value in arrays.values()}
        if len(lengths) != 1:
            raise ValueError(f"trajectory arrays disagree: {lengths}")
        count = lengths.pop()
        if arrays["raw_action"].shape != (count, 6):
            raise ValueError("raw_action must have shape [N, 6]")
        if arrays["absolute_joint_target"].shape != (count, 5):
            raise ValueError("absolute_joint_target must have shape [N, 5]")
        if arrays["actual_joint_state"].shape != (count, 5):
            raise ValueError("actual_joint_state must have shape [N, 5]")
        if arrays["tcp_pose_base"].shape != (count, 7) or arrays["tcp_pose_region"].shape != (count, 7):
            raise ValueError("TCP pose arrays must have shape [N, 7] as xyz+wxyz")
        if count and (np.any(np.diff(arrays["timestamps"]) < 0.0) or arrays["timestamps"][0] < 0.0):
            raise ValueError("timestamps must be non-negative and monotonic")
        for name, value in arrays.items():
            object.__setattr__(self, name, value)
        optional = {
            "distance_to_surface": (
                np.full(count, np.nan, dtype=np.float64)
                if self.distance_to_surface is None
                else np.asarray(self.distance_to_surface, dtype=np.float64).reshape(-1)
            ),
            "normal_error": (
                np.full(count, np.nan, dtype=np.float64)
                if self.normal_error is None
                else np.asarray(self.normal_error, dtype=np.float64).reshape(-1)
            ),
            "joint_limit_margin": (
                np.full(count, np.nan, dtype=np.float64)
                if self.joint_limit_margin is None
                else np.asarray(self.joint_limit_margin, dtype=np.float64).reshape(-1)
            ),
            "collision_state": (
                np.zeros(count, dtype=bool)
                if self.collision_state is None
                else np.asarray(self.collision_state, dtype=bool).reshape(-1)
            ),
            "feasibility_state": (
                np.ones(count, dtype=bool)
                if self.feasibility_state is None
                else np.asarray(self.feasibility_state, dtype=bool).reshape(-1)
            ),
        }
        if any(len(value) != count for value in optional.values()):
            raise ValueError("trajectory diagnostic arrays must match trajectory length")
        for name, value in optional.items():
            object.__setattr__(self, name, value)
        runtime = {
            "actual_spray_tcp_position": (
                arrays["tcp_pose_base"][:, :3].copy()
                if self.actual_spray_tcp_position is None
                else np.asarray(self.actual_spray_tcp_position, dtype=np.float32)
            ),
            "actual_spray_axis": (
                _spray_axis_from_wxyz(arrays["tcp_pose_base"][:, 3:7])
                if self.actual_spray_axis is None
                else np.asarray(self.actual_spray_axis, dtype=np.float32)
            ),
            "spray_request": (
                arrays["spray_state"].copy()
                if self.spray_request is None
                else np.asarray(self.spray_request, dtype=bool).reshape(-1)
            ),
            "spray_enabled": (
                arrays["spray_state"].copy()
                if self.spray_enabled is None
                else np.asarray(self.spray_enabled, dtype=bool).reshape(-1)
            ),
            "spray_effective": (
                arrays["spray_state"].copy()
                if self.spray_effective is None
                else np.asarray(self.spray_effective, dtype=bool).reshape(-1)
            ),
            "affected_cell_count": (
                np.full(count, -1, dtype=np.int64)
                if self.affected_cell_count is None
                else np.asarray(self.affected_cell_count, dtype=np.int64).reshape(-1)
            ),
            "step_dt": (
                _step_dt_from_timestamps(arrays["timestamps"])
                if self.step_dt is None
                else np.asarray(self.step_dt, dtype=np.float32).reshape(-1)
            ),
        }
        if runtime["actual_spray_tcp_position"].shape != (count, 3):
            raise ValueError("actual_spray_tcp_position must have shape [N,3]")
        if runtime["actual_spray_axis"].shape != (count, 3):
            raise ValueError("actual_spray_axis must have shape [N,3]")
        if any(len(value) != count for value in runtime.values()):
            raise ValueError("runtime deposition arrays must match trajectory length")
        for name, value in runtime.items():
            object.__setattr__(self, name, value)

    @property
    def step_count(self) -> int:
        return len(self.timestamps)


def _spray_axis_from_wxyz(quaternion: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float32)
    xyz = q[:, 1:4]
    w = q[:, 0:1]
    axis = np.zeros_like(xyz)
    axis[:, 0] = 1.0
    t = 2.0 * np.cross(xyz, axis)
    rotated = axis + w * t + np.cross(xyz, t)
    norm = np.linalg.norm(rotated, axis=1, keepdims=True)
    return rotated / np.maximum(norm, 1.0e-12)


def _step_dt_from_timestamps(timestamps: np.ndarray) -> np.ndarray:
    values = np.asarray(timestamps, dtype=np.float32).reshape(-1)
    result = np.empty_like(values)
    if len(values) == 0:
        return result
    result[0] = values[0] if values[0] > 0.0 else 0.02
    if len(values) > 1:
        result[1:] = np.diff(values)
    return result


@dataclass(frozen=True)
class ThicknessDeltaData:
    global_surface_cell_id: np.ndarray
    global_delta_thickness: np.ndarray
    local_dense_region_grid: np.ndarray
    local_to_global_surface_cell_id: np.ndarray

    def __post_init__(self) -> None:
        ids = np.asarray(self.global_surface_cell_id, dtype=np.int64).reshape(-1)
        values = np.asarray(self.global_delta_thickness, dtype=np.float64).reshape(-1)
        dense = np.asarray(self.local_dense_region_grid, dtype=np.float64)
        mapping = np.asarray(self.local_to_global_surface_cell_id, dtype=np.int64)
        if len(ids) != len(values):
            raise ValueError("sparse thickness ids and values disagree")
        if len(np.unique(ids)) != len(ids):
            raise ValueError("sparse global surface cell ids must be unique")
        if np.any(values < 0.0):
            raise ValueError("delta thickness must be non-negative")
        if dense.shape != mapping.shape:
            raise ValueError("local dense grid and local-to-global map must share one shape")
        object.__setattr__(self, "global_surface_cell_id", ids)
        object.__setattr__(self, "global_delta_thickness", values)
        object.__setattr__(self, "local_dense_region_grid", dense)
        object.__setattr__(self, "local_to_global_surface_cell_id", mapping)

    @property
    def thickness_hash(self) -> str:
        return array_hash(
            np.column_stack((self.global_surface_cell_id, self.global_delta_thickness))
        )

    @classmethod
    def from_local_dense(
        cls,
        local_dense_region_grid: np.ndarray,
        local_to_global_surface_cell_id: np.ndarray,
    ) -> "ThicknessDeltaData":
        dense = np.asarray(local_dense_region_grid, dtype=np.float64)
        mapping = np.asarray(local_to_global_surface_cell_id, dtype=np.int64)
        if dense.shape != mapping.shape:
            raise ValueError("local dense grid and global id map must share one shape")
        valid = (mapping >= 0) & (dense != 0.0)
        ids = mapping[valid]
        values = dense[valid]
        if len(np.unique(ids)) != len(ids):
            raise ValueError("one local candidate grid must map each global cell at most once")
        ordering = np.argsort(ids)
        return cls(ids[ordering], values[ordering], dense, mapping)


@dataclass(frozen=True)
class CandidateIndexEntry:
    key: CandidateKey
    candidate_kind: str
    relative_path: str
    rollout_id: str
    generation_mode: str
    direction: str
    intrinsic_cost: float
    metrics: CandidateMetrics
    boundary_count: int
    valid: bool
    baseline_plan_id: str | None
    baseline_thickness_hash: str | None
    metadata: ArchiveMetadata


@dataclass(frozen=True)
class LoadedCandidate:
    candidate: TrajectoryCandidate
    trajectory: CandidateTrajectoryData
    thickness: ThicknessDeltaData
    offline_recomputed_thickness: ThicknessDeltaData | None
    isaac_replayed_thickness: ThicknessDeltaData | None
    boundary_signatures: tuple[BoundaryThicknessSignature, ...]
    validation: dict[str, object]
    metadata: ArchiveMetadata


@dataclass(frozen=True)
class CandidatePlanningRecord:
    index: CandidateIndexEntry
    candidate: TrajectoryCandidate
    boundary_signatures: tuple[BoundaryThicknessSignature, ...]


class CandidateWriter:
    def __init__(
        self,
        root: str | Path,
        metadata: ArchiveMetadata,
        global_cells: GlobalSurfaceCellTable,
        *,
        part_reference: str = "",
        process_config: Mapping[str, object] | None = None,
        archive_mode: str = "disabled",
        sampled_env_ids: Iterable[int] = (0,),
    ) -> None:
        if archive_mode not in {"disabled", "sampled", "evaluation"}:
            raise ValueError(
                "archive_mode must be disabled, sampled, or evaluation"
            )
        self.root = Path(root)
        self.metadata = metadata
        self.global_cells = global_cells
        self.part_reference = part_reference
        self.process_config = dict(process_config or {})
        self.archive_mode = archive_mode
        self.sampled_env_ids = frozenset(int(value) for value in sampled_env_ids)
        if self.archive_mode == "sampled" and not self.sampled_env_ids:
            raise ValueError("sampled archive mode requires at least one env_id")
        if self.archive_mode == "disabled":
            return
        self.root.mkdir(parents=True, exist_ok=True)
        cells_path = self.root / "global_surface_cells.npz"
        if cells_path.exists():
            stored, _ = GlobalSurfaceCellTable.load(cells_path, expected_metadata=metadata)
            if stored.binding_hash != global_cells.binding_hash:
                raise ValueError(
                    "candidate archive already uses a different part/surface "
                    "cell binding"
                )
        else:
            global_cells.save(cells_path, metadata)
        archive_manifest = {
            **metadata.to_dict(),
            "artifact_type": "candidate_archive",
            "global_surface_cell_file": "global_surface_cells.npz",
            "global_surface_cell_count": global_cells.cell_count,
            "global_surface_cell_hash": global_cells.content_hash,
            "global_surface_binding_hash": global_cells.binding_hash,
            "mesh_hash": global_cells.mesh_hash,
            "surface_cell_schema_version": global_cells.schema_version,
            "subdivision_config_hash": global_cells.subdivision_config_hash,
            "surface_cell_coordinate_frame": global_cells.coordinate_frame,
            "part_reference": part_reference,
            "process_config": self.process_config,
            "archive_mode": self.archive_mode,
            "sampled_env_ids": sorted(self.sampled_env_ids),
            "candidate_index": "candidate_index.csv",
        }
        write_json_atomic(self.root / "archive_manifest.json", archive_manifest)

    def should_archive(self, env_id: int | None = None) -> bool:
        if self.archive_mode == "disabled":
            return False
        if self.archive_mode == "evaluation":
            return True
        return env_id is not None and int(env_id) in self.sampled_env_ids

    def candidate_directory(self, key: CandidateKey) -> Path:
        return self.root / "candidates" / _safe_component(key.region_id) / _safe_component(key.candidate_id)

    def write(
        self,
        candidate: TrajectoryCandidate,
        trajectory: CandidateTrajectoryData,
        thickness: ThicknessDeltaData,
        boundary_signatures: Iterable[BoundaryThicknessSignature],
        *,
        validation: Mapping[str, object],
        candidate_kind: str = "normal",
        baseline_plan_id: str | None = None,
        baseline_thickness_hash: str | None = None,
        offline_recomputed_thickness: ThicknessDeltaData | None = None,
        isaac_replayed_thickness: ThicknessDeltaData | None = None,
    ) -> Path:
        if self.archive_mode == "disabled":
            raise RuntimeError("candidate archiving is disabled")
        if candidate_kind not in {"normal", "repair"}:
            raise ValueError("candidate_kind must be normal or repair")
        if candidate_kind == "repair" and (not baseline_plan_id or not baseline_thickness_hash):
            raise ValueError("repair candidates require baseline_plan_id and baseline_thickness_hash")
        if not set(thickness.global_surface_cell_id).issubset(set(self.global_cells.global_surface_cell_id)):
            raise ValueError("candidate thickness references unknown global surface cells")
        signatures = tuple(boundary_signatures)
        valid_candidate = bool(validation.get("valid", validation.get("status") == "PASS"))
        directory = self.candidate_directory(candidate.key)
        directory.mkdir(parents=True, exist_ok=True)
        relative_path = directory.relative_to(self.root).as_posix()
        manifest = {
            **self.metadata.to_dict(),
            "artifact_type": "trajectory_candidate",
            "region_id": candidate.key.region_id,
            "candidate_id": candidate.key.candidate_id,
            "candidate_kind": candidate_kind,
            "rollout_id": candidate.rollout_id,
            "generation_mode": candidate.generation_mode,
            "reverse_variant_of": None
            if candidate.reverse_variant_of is None
            else asdict(candidate.reverse_variant_of),
            "entry_pose": candidate.entry_pose.tolist(),
            "exit_pose": candidate.exit_pose.tolist(),
            "selected_scan_direction": candidate.selected_scan_direction.tolist(),
            "intrinsic_cost": candidate.intrinsic_cost,
            "baseline_plan_id": baseline_plan_id,
            "baseline_thickness_hash": baseline_thickness_hash,
            "delta_thickness_hash": thickness.thickness_hash,
            "mesh_hash": self.global_cells.mesh_hash,
            "global_surface_binding_hash": self.global_cells.binding_hash,
            "surface_cell_schema_version": self.global_cells.schema_version,
            "subdivision_config_hash": self.global_cells.subdivision_config_hash,
            "surface_cell_coordinate_frame": self.global_cells.coordinate_frame,
            "files": {
                "trajectory": "trajectory.npz",
                "thickness_delta": "thickness_delta.npz",
                "boundary_signature": "boundary_signature.npz",
                "metrics": "metrics.json",
                "validation": "validation.json",
            },
            "metadata": candidate.metadata,
        }
        write_json_atomic(directory / "manifest.json", manifest)
        write_npz_atomic(
            directory / "trajectory.npz",
            **self.metadata.to_npz_fields(),
            raw_action=trajectory.raw_action,
            absolute_joint_target=trajectory.absolute_joint_target,
            actual_joint_state=trajectory.actual_joint_state,
            tcp_pose_base=trajectory.tcp_pose_base,
            tcp_pose_region=trajectory.tcp_pose_region,
            spray_state=trajectory.spray_state,
            timestamps=trajectory.timestamps,
            distance_to_surface=trajectory.distance_to_surface,
            normal_error=trajectory.normal_error,
            joint_limit_margin=trajectory.joint_limit_margin,
            collision_state=trajectory.collision_state,
            feasibility_state=trajectory.feasibility_state,
            actual_spray_tcp_position=trajectory.actual_spray_tcp_position,
            actual_spray_axis=trajectory.actual_spray_axis,
            spray_request=trajectory.spray_request,
            spray_enabled=trajectory.spray_enabled,
            spray_effective=trajectory.spray_effective,
            affected_cell_count=trajectory.affected_cell_count,
            step_dt=trajectory.step_dt,
        )
        thickness_arrays = {
            **self.metadata.to_npz_fields(),
            "global_surface_binding_hash": np.asarray(self.global_cells.binding_hash),
            "global_surface_cell_id": thickness.global_surface_cell_id,
            "global_delta_thickness": thickness.global_delta_thickness,
            "local_dense_region_grid": thickness.local_dense_region_grid,
            "local_to_global_surface_cell_id": thickness.local_to_global_surface_cell_id,
            "delta_thickness_hash": np.asarray(thickness.thickness_hash),
        }
        self._append_thickness_layer(thickness_arrays, "original_rollout", thickness)
        if offline_recomputed_thickness is not None:
            self._append_thickness_layer(
                thickness_arrays,
                "offline_recomputed",
                offline_recomputed_thickness,
            )
        if isaac_replayed_thickness is not None:
            self._append_thickness_layer(
                thickness_arrays,
                "isaac_replayed",
                isaac_replayed_thickness,
            )
        write_npz_atomic(directory / "thickness_delta.npz", **thickness_arrays)
        self._write_boundary_signatures(directory / "boundary_signature.npz", signatures)
        write_json_atomic(
            directory / "metrics.json",
            {
                **self.metadata.to_dict(),
                "artifact_type": "candidate_metrics",
                "metrics": asdict(candidate.metrics),
            },
        )
        write_json_atomic(
            directory / "validation.json",
            {
                **self.metadata.to_dict(),
                "artifact_type": "candidate_validation",
                "validation": dict(validation),
            },
        )
        self._update_index(
            CandidateIndexEntry(
                key=candidate.key,
                candidate_kind=candidate_kind,
                relative_path=relative_path,
                rollout_id=candidate.rollout_id,
                generation_mode=candidate.generation_mode,
                direction=str(candidate.metadata.get("direction", "")),
                intrinsic_cost=candidate.intrinsic_cost,
                metrics=candidate.metrics,
                boundary_count=len(signatures),
                valid=valid_candidate,
                baseline_plan_id=baseline_plan_id,
                baseline_thickness_hash=baseline_thickness_hash,
                metadata=self.metadata,
            )
        )
        return directory

    @staticmethod
    def _append_thickness_layer(
        arrays: dict[str, np.ndarray],
        prefix: str,
        thickness: ThicknessDeltaData,
    ) -> None:
        arrays[f"{prefix}_global_surface_cell_id"] = thickness.global_surface_cell_id
        arrays[f"{prefix}_global_delta_thickness"] = thickness.global_delta_thickness
        arrays[f"{prefix}_local_dense_region_grid"] = thickness.local_dense_region_grid
        arrays[f"{prefix}_local_to_global_surface_cell_id"] = (
            thickness.local_to_global_surface_cell_id
        )
        arrays[f"{prefix}_thickness_hash"] = np.asarray(thickness.thickness_hash)

    def write_graph(self, graph: CandidateGraph) -> Path:
        archived_keys = {
            key
            for key, entry in CandidateLoader(self.root).load_index_by_key().items()
            if entry.valid
        }
        if set(graph.nodes) != archived_keys:
            raise ValueError("candidate graph nodes must match valid archived candidates")
        return write_json_atomic(
            self.root / "candidate_graph.json",
            {
                **self.metadata.to_dict(),
                "artifact_type": "candidate_graph",
                "graph": candidate_graph_record(graph),
            },
        )

    def _write_boundary_signatures(
        self,
        path: Path,
        signatures: tuple[BoundaryThicknessSignature, ...],
    ) -> None:
        offsets = [0]
        arrays: dict[str, list[np.ndarray]] = {
            "global_surface_cell_id": [],
            "arc_s": [],
            "inward_offsets": [],
            "delta_thickness": [],
            "target_thickness": [],
            "h_min": [],
            "h_max": [],
            "valid_mask": [],
        }
        for signature in signatures:
            arrays["global_surface_cell_id"].append(np.asarray(signature.global_cell_ids, dtype=np.int64))
            arrays["arc_s"].append(np.asarray(signature.arc_s, dtype=np.float64))
            arrays["inward_offsets"].append(np.asarray(signature.inward_offsets, dtype=np.float64))
            arrays["delta_thickness"].append(np.asarray(signature.delta_thickness, dtype=np.float64))
            arrays["target_thickness"].append(np.asarray(signature.target_thickness, dtype=np.float64))
            arrays["h_min"].append(np.asarray(signature.h_min, dtype=np.float64))
            arrays["h_max"].append(np.asarray(signature.h_max, dtype=np.float64))
            arrays["valid_mask"].append(np.asarray(signature.valid_mask, dtype=bool))
            offsets.append(offsets[-1] + len(signature.global_cell_ids))

        def concatenate(name: str, dtype: np.dtype) -> np.ndarray:
            values = arrays[name]
            return np.concatenate(values).astype(dtype, copy=False) if values else np.empty(0, dtype=dtype)

        write_npz_atomic(
            path,
            **self.metadata.to_npz_fields(),
            signature_count=np.asarray(len(signatures), dtype=np.int32),
            boundary_id=np.asarray([item.boundary_id for item in signatures]),
            boundary_type=np.asarray([item.boundary_type.value for item in signatures]),
            region_id=np.asarray([item.region_id for item in signatures]),
            neighbor_region_id=np.asarray([item.neighbor_region_id or "" for item in signatures]),
            offsets=np.asarray(offsets, dtype=np.int64),
            global_surface_cell_id=concatenate("global_surface_cell_id", np.int64),
            arc_s=concatenate("arc_s", np.float64),
            inward_offsets=concatenate("inward_offsets", np.float64),
            delta_thickness=concatenate("delta_thickness", np.float64),
            target_thickness=concatenate("target_thickness", np.float64),
            h_min=concatenate("h_min", np.float64),
            h_max=concatenate("h_max", np.float64),
            valid_mask=concatenate("valid_mask", bool),
        )

    def _update_index(self, entry: CandidateIndexEntry) -> None:
        path = self.root / "candidate_index.csv"
        entries: dict[CandidateKey, CandidateIndexEntry] = {}
        if path.exists():
            entries.update(CandidateLoader(self.root).load_index_by_key())
        entries[entry.key] = entry
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=_INDEX_FIELDS)
            writer.writeheader()
            for item in (entries[key] for key in sorted(entries)):
                writer.writerow(_index_row(item))
        temporary.replace(path)


class CandidateLoader:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        archive_manifest = json.loads((self.root / "archive_manifest.json").read_text(encoding="utf-8"))
        self.metadata = ArchiveMetadata.from_dict(archive_manifest)
        self.part_reference = str(archive_manifest.get("part_reference", ""))
        self.process_config = dict(archive_manifest.get("process_config", {}))
        self.global_cells, _ = GlobalSurfaceCellTable.load(
            self.root / str(archive_manifest["global_surface_cell_file"]),
            expected_metadata=self.metadata,
        )
        expected_binding = str(
            archive_manifest.get(
                "global_surface_binding_hash",
                self.global_cells.binding_hash,
            )
        )
        if self.global_cells.binding_hash != expected_binding:
            raise ValueError("candidate archive surface binding hash mismatch")

    @property
    def physical_replay_allowed(self) -> bool:
        return self.metadata.physical_replay_allowed

    def require_physical_replay(self) -> None:
        self.metadata.require_physical_replay()

    def validate_tcp_frame_contract(self, expected: ArchiveMetadata) -> None:
        require_matching_tcp_frame_contracts(
            expected.tcp_frame_metadata,
            self.metadata.tcp_frame_metadata,
        )

    def validate_deposition_model_contract(self, expected: ArchiveMetadata) -> None:
        require_matching_deposition_model_contracts(
            expected.deposition_model_metadata,
            self.metadata.deposition_model_metadata,
        )

    def validate_part_binding(
        self,
        *,
        mesh_hash: str,
        subdivision_config_hash: str,
        coordinate_frame: str,
        schema_version: int = 1,
    ) -> None:
        expected = (
            mesh_hash,
            subdivision_config_hash,
            coordinate_frame,
            schema_version,
        )
        actual = (
            self.global_cells.mesh_hash,
            self.global_cells.subdivision_config_hash,
            self.global_cells.coordinate_frame,
            self.global_cells.schema_version,
        )
        if actual != expected:
            raise ValueError(f"part/surface cell binding mismatch: expected={expected} actual={actual}")

    def load_index(self) -> tuple[CandidateIndexEntry, ...]:
        path = self.root / "candidate_index.csv"
        if not path.exists():
            return ()
        with path.open(newline="", encoding="utf-8") as handle:
            entries = tuple(_entry_from_row(row) for row in csv.DictReader(handle))
        for entry in entries:
            validate_metadata(self.metadata, entry.metadata)
        return entries

    def load_index_by_key(self) -> dict[CandidateKey, CandidateIndexEntry]:
        return {entry.key: entry for entry in self.load_index()}

    def load_candidate_graph(self) -> CandidateGraph:
        payload = json.loads((self.root / "candidate_graph.json").read_text(encoding="utf-8"))
        validate_metadata(self.metadata, ArchiveMetadata.from_dict(payload))
        graph_payload = payload["graph"]
        nodes = {
            entry.key: self.load_planning_record(entry.key).candidate
            for entry in self.load_index()
            if entry.valid
        }
        graph = CandidateGraph(nodes=nodes)
        for item in graph_payload["route_edges"]:
            source = CandidateKey(*item["source"])
            target = CandidateKey(*item["target"])
            graph.add_route_edge(
                RouteTransition(
                    source=source,
                    target=target,
                    cost=float(item["cost"]),
                    connection_time=float(item["connection_time"]),
                    joint_distance=float(item["joint_distance"]),
                    min_clearance=float("inf")
                    if item["min_clearance"] is None
                    else float(item["min_clearance"]),
                    spray_enabled=bool(item["spray_enabled"]),
                )
            )
        for item in graph_payload["seam_edges"]:
            graph.add_seam_edge(
                SeamCompatibility(
                    candidate_a=CandidateKey(*item["candidate_a"]),
                    candidate_b=CandidateKey(*item["candidate_b"]),
                    boundary_id=str(item["boundary_id"]),
                    cost=float(item["cost"]),
                    underpaint=float(item["underpaint"]),
                    overpaint=float(item["overpaint"]),
                )
            )
        for key_text, cost in graph_payload["home_start"].items():
            region_id, candidate_id = key_text.split("/", maxsplit=1)
            graph.add_home_start(HomeTransition(CandidateKey(region_id, candidate_id), float(cost)))
        for key_text, cost in graph_payload["home_end"].items():
            region_id, candidate_id = key_text.split("/", maxsplit=1)
            graph.add_home_end(HomeTransition(CandidateKey(region_id, candidate_id), float(cost)))
        graph.validate_complete()
        return graph

    def load_planning_candidate(self, key: CandidateKey) -> TrajectoryCandidate:
        entry = self.load_index_by_key()[key]
        directory = self.root / entry.relative_path
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        manifest_metadata = ArchiveMetadata.from_dict(manifest)
        validate_metadata(self.metadata, manifest_metadata)
        manifest_binding = str(
            manifest.get(
                "global_surface_binding_hash",
                self.global_cells.binding_hash,
            )
        )
        if manifest_binding != self.global_cells.binding_hash:
            raise ValueError(f"candidate {key} surface binding mismatch")
        if str(manifest.get("mesh_hash", self.global_cells.mesh_hash)) != (
            self.global_cells.mesh_hash
        ):
            raise ValueError(f"candidate {key} mesh hash mismatch")
        metrics_payload = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        validate_metadata(self.metadata, ArchiveMetadata.from_dict(metrics_payload))
        metrics = CandidateMetrics(**metrics_payload["metrics"])
        reverse_payload = manifest["reverse_variant_of"]
        reverse_key = None if reverse_payload is None else CandidateKey(**reverse_payload)
        return TrajectoryCandidate(
            key=key,
            rollout_id=str(manifest["rollout_id"]),
            entry_pose=np.asarray(manifest["entry_pose"], dtype=np.float64),
            exit_pose=np.asarray(manifest["exit_pose"], dtype=np.float64),
            selected_scan_direction=np.asarray(manifest["selected_scan_direction"], dtype=np.float64),
            task_space_path=np.empty((0, 7), dtype=np.float64),
            joint_space_path=np.empty((0, 5), dtype=np.float64),
            spray_state_sequence=np.empty(0, dtype=bool),
            thickness_delta=np.empty(0, dtype=np.float64),
            intrinsic_cost=float(manifest["intrinsic_cost"]),
            metrics=metrics,
            generation_mode=str(manifest["generation_mode"]),
            reverse_variant_of=reverse_key,
            metadata=dict(manifest.get("metadata", {})),
        )

    def load_boundary_signatures(self, key: CandidateKey) -> tuple[BoundaryThicknessSignature, ...]:
        entry = self.load_index_by_key()[key]
        path = self.root / entry.relative_path / "boundary_signature.npz"
        with np.load(path, allow_pickle=False) as archive:
            validate_metadata(self.metadata, ArchiveMetadata.from_npz(archive))
            count = int(archive["signature_count"].item())
            offsets = archive["offsets"]
            signatures = []
            for index in range(count):
                section = slice(int(offsets[index]), int(offsets[index + 1]))
                neighbor = str(archive["neighbor_region_id"][index])
                signatures.append(
                    BoundaryThicknessSignature(
                        boundary_id=str(archive["boundary_id"][index]),
                        boundary_type=BoundaryType(str(archive["boundary_type"][index])),
                        region_id=str(archive["region_id"][index]),
                        neighbor_region_id=neighbor or None,
                        global_cell_ids=archive["global_surface_cell_id"][section].copy(),
                        arc_s=archive["arc_s"][section].copy(),
                        inward_offsets=archive["inward_offsets"][section].copy(),
                        delta_thickness=archive["delta_thickness"][section].copy(),
                        target_thickness=archive["target_thickness"][section].copy(),
                        h_min=archive["h_min"][section].copy(),
                        h_max=archive["h_max"][section].copy(),
                        valid_mask=archive["valid_mask"][section].copy(),
                    )
                )
        return tuple(signatures)

    def load_planning_record(self, key: CandidateKey) -> CandidatePlanningRecord:
        entry = self.load_index_by_key()[key]
        return CandidatePlanningRecord(
            index=entry,
            candidate=self.load_planning_candidate(key),
            boundary_signatures=self.load_boundary_signatures(key),
        )

    def load_full(self, key: CandidateKey) -> LoadedCandidate:
        entry = self.load_index_by_key()[key]
        directory = self.root / entry.relative_path
        candidate = self.load_planning_candidate(key)
        with np.load(directory / "trajectory.npz", allow_pickle=False) as archive:
            validate_metadata(self.metadata, ArchiveMetadata.from_npz(archive))
            trajectory = CandidateTrajectoryData(
                archive["raw_action"],
                archive["absolute_joint_target"],
                archive["actual_joint_state"],
                archive["tcp_pose_base"],
                archive["tcp_pose_region"],
                archive["spray_state"],
                archive["timestamps"],
                archive["distance_to_surface"]
                if "distance_to_surface" in archive.files
                else None,
                archive["normal_error"] if "normal_error" in archive.files else None,
                archive["joint_limit_margin"]
                if "joint_limit_margin" in archive.files
                else None,
                archive["collision_state"]
                if "collision_state" in archive.files
                else None,
                archive["feasibility_state"]
                if "feasibility_state" in archive.files
                else None,
                actual_spray_tcp_position=(
                    archive["actual_spray_tcp_position"]
                    if "actual_spray_tcp_position" in archive.files
                    else None
                ),
                actual_spray_axis=(
                    archive["actual_spray_axis"]
                    if "actual_spray_axis" in archive.files
                    else None
                ),
                spray_request=(
                    archive["spray_request"]
                    if "spray_request" in archive.files
                    else None
                ),
                spray_enabled=(
                    archive["spray_enabled"]
                    if "spray_enabled" in archive.files
                    else None
                ),
                spray_effective=(
                    archive["spray_effective"]
                    if "spray_effective" in archive.files
                    else None
                ),
                affected_cell_count=(
                    archive["affected_cell_count"]
                    if "affected_cell_count" in archive.files
                    else None
                ),
                step_dt=archive["step_dt"] if "step_dt" in archive.files else None,
            )
        with np.load(directory / "thickness_delta.npz", allow_pickle=False) as archive:
            validate_metadata(self.metadata, ArchiveMetadata.from_npz(archive))
            thickness = ThicknessDeltaData(
                archive["global_surface_cell_id"],
                archive["global_delta_thickness"],
                archive["local_dense_region_grid"],
                archive["local_to_global_surface_cell_id"],
            )
            stored_hash = str(archive["delta_thickness_hash"].item())
            offline = self._load_optional_thickness_layer(archive, "offline_recomputed")
            isaac_replayed = self._load_optional_thickness_layer(archive, "isaac_replayed")
        if thickness.thickness_hash != stored_hash:
            raise ValueError(f"candidate {key} thickness hash mismatch")
        validation_payload = json.loads((directory / "validation.json").read_text(encoding="utf-8"))
        validate_metadata(self.metadata, ArchiveMetadata.from_dict(validation_payload))
        full_candidate = TrajectoryCandidate(
            key=candidate.key,
            rollout_id=candidate.rollout_id,
            entry_pose=candidate.entry_pose,
            exit_pose=candidate.exit_pose,
            selected_scan_direction=candidate.selected_scan_direction,
            task_space_path=trajectory.tcp_pose_region,
            joint_space_path=trajectory.actual_joint_state,
            spray_state_sequence=trajectory.spray_state,
            thickness_delta=thickness.local_dense_region_grid,
            intrinsic_cost=candidate.intrinsic_cost,
            metrics=candidate.metrics,
            generation_mode=candidate.generation_mode,
            reverse_variant_of=candidate.reverse_variant_of,
            metadata=candidate.metadata,
        )
        return LoadedCandidate(
            full_candidate,
            trajectory,
            thickness,
            offline,
            isaac_replayed,
            self.load_boundary_signatures(key),
            dict(validation_payload["validation"]),
            self.metadata,
        )

    @staticmethod
    def _load_optional_thickness_layer(
        archive: Mapping[str, np.ndarray],
        prefix: str,
    ) -> ThicknessDeltaData | None:
        id_key = f"{prefix}_global_surface_cell_id"
        if id_key not in archive:
            return None
        thickness = ThicknessDeltaData(
            archive[id_key],
            archive[f"{prefix}_global_delta_thickness"],
            archive[f"{prefix}_local_dense_region_grid"],
            archive[f"{prefix}_local_to_global_surface_cell_id"],
        )
        stored_hash = str(archive[f"{prefix}_thickness_hash"].item())
        if thickness.thickness_hash != stored_hash:
            raise ValueError(f"{prefix} thickness hash mismatch")
        return thickness


def _index_row(entry: CandidateIndexEntry) -> dict[str, object]:
    return {
        "schema_version": entry.metadata.schema_version,
        "units": "SI",
        "base_frame": entry.metadata.base_frame,
        "region_frame": entry.metadata.region_frame,
        "quaternion_order": entry.metadata.quaternion_order,
        "control_dt": entry.metadata.control_dt,
        "config_hash": entry.metadata.config_hash,
        **entry.metadata.tcp_frame_metadata,
        **entry.metadata.deposition_model_metadata,
        "region_id": entry.key.region_id,
        "candidate_id": entry.key.candidate_id,
        "candidate_kind": entry.candidate_kind,
        "relative_path": entry.relative_path,
        "rollout_id": entry.rollout_id,
        "generation_mode": entry.generation_mode,
        "direction": entry.direction,
        "intrinsic_cost": entry.intrinsic_cost,
        "coverage": entry.metrics.coverage,
        "underpaint": entry.metrics.underpaint,
        "overpaint": entry.metrics.overpaint,
        "uniformity": entry.metrics.uniformity,
        "total_time": entry.metrics.total_time,
        "safety_score": entry.metrics.safety_score,
        "failure_probability": entry.metrics.failure_probability,
        "boundary_count": entry.boundary_count,
        "valid": int(entry.valid),
        "baseline_plan_id": entry.baseline_plan_id or "",
        "baseline_thickness_hash": entry.baseline_thickness_hash or "",
    }


def _entry_from_row(row: Mapping[str, str]) -> CandidateIndexEntry:
    metadata = ArchiveMetadata(
        control_dt=float(row["control_dt"]),
        config_hash=row["config_hash"],
        base_frame=row["base_frame"],
        region_frame=row["region_frame"],
        quaternion_order=row["quaternion_order"],
        schema_version=int(row["schema_version"]),
        **tcp_frame_metadata_from_mapping(row),
        **deposition_model_metadata_from_mapping(row),
    )
    return CandidateIndexEntry(
        key=CandidateKey(row["region_id"], row["candidate_id"]),
        candidate_kind=row["candidate_kind"],
        relative_path=row["relative_path"],
        rollout_id=row["rollout_id"],
        generation_mode=row["generation_mode"],
        direction=row["direction"],
        intrinsic_cost=float(row["intrinsic_cost"]),
        metrics=CandidateMetrics(
            coverage=float(row["coverage"]),
            underpaint=float(row["underpaint"]),
            overpaint=float(row["overpaint"]),
            uniformity=float(row["uniformity"]),
            total_time=float(row["total_time"]),
            safety_score=float(row["safety_score"]),
            failure_probability=float(row["failure_probability"]),
        ),
        boundary_count=int(row["boundary_count"]),
        valid=bool(int(row.get("valid", "1"))),
        baseline_plan_id=row["baseline_plan_id"] or None,
        baseline_thickness_hash=row["baseline_thickness_hash"] or None,
        metadata=metadata,
    )
