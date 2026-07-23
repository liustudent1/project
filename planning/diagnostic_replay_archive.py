"""Immutable diagnostic actuated-rollout archives for physical replay.

This format is intentionally separate from :mod:`planning.candidate_archive`.
It preserves the M5.3 float32 rollout arrays exactly, cannot enter the global
candidate graph, and can enter Isaac replay only after all three physical
contracts and every stored content hash have been verified.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from envs.tool_frames import (
    TCP_FRAME_CONTRACT_HASH,
    TCP_FRAME_SCHEMA_VERSION,
    require_matching_tcp_frame_contracts,
    require_tcp_frame_physical_replay,
)
from planning.actuated_diagnostic import array_sha256
from planning.archive_schema import file_hash
from planning.deposition_contract import (
    DEPOSITION_MODEL_CONTRACT_HASH,
    DEPOSITION_MODEL_SCHEMA_VERSION,
    require_deposition_model_exact_replay,
    require_matching_deposition_model_contracts,
)
from planning.execution_replay_contract import (
    ExecutionReplayContract,
    require_execution_physical_replay,
    require_matching_execution_replay_contracts,
)


DIAGNOSTIC_REPLAY_ARCHIVE_SCHEMA_VERSION = "diagnostic_actuated_replay_archive_v1"
DIAGNOSTIC_REPLAY_INTEGRITY_SCHEMA_VERSION = "diagnostic_replay_integrity_v1"
DIAGNOSTIC_REPLAY_CANDIDATE_KIND = "diagnostic_partial_straight_line"
DIAGNOSTIC_REPLAY_ARTIFACT_KIND = "diagnostic_actuated_replay_archive"
DIAGNOSTIC_REPLAY_VALIDATION_SCOPE = "actuator_deposition_and_replay"

_CONTENT_FILES = (
    "manifest.json",
    "trajectory.npz",
    "thickness_online.npy",
    "thickness_offline_exact.npy",
    "metrics.json",
    "validation.json",
)
_ALL_FILES = frozenset((*_CONTENT_FILES, "integrity.json"))
_TRAJECTORY_DTYPES = {
    "absolute_joint_target": np.dtype(np.float32),
    "actual_joint_state": np.dtype(np.float32),
    "actual_joint_velocity": np.dtype(np.float32),
    "expected_tcp_position": np.dtype(np.float32),
    "actual_spray_tcp_position": np.dtype(np.float32),
    "expected_spray_axis": np.dtype(np.float32),
    "actual_spray_axis": np.dtype(np.float32),
    "spray_request": np.dtype(np.bool_),
    "spray_enabled": np.dtype(np.bool_),
    "spray_effective": np.dtype(np.bool_),
    "affected_cell_count": np.dtype(np.int64),
    "step_dt": np.dtype(np.float32),
    "timestamps": np.dtype(np.float32),
}
_VECTOR5 = {
    "absolute_joint_target",
    "actual_joint_state",
    "actual_joint_velocity",
}
_VECTOR3 = {
    "expected_tcp_position",
    "actual_spray_tcp_position",
    "expected_spray_axis",
    "actual_spray_axis",
}
_SCALAR = {
    "spray_request",
    "spray_enabled",
    "spray_effective",
    "affected_cell_count",
    "step_dt",
    "timestamps",
    "diagnostic_phase",
}
_ALLOWED_PHASES = frozenset(
    {
        "home_off",
        "entry_off",
        "approach_off",
        "settle_off",
        "spray_line",
        "exit_off",
        "return_home_off",
    }
)
_REQUIRED_PROVENANCE = frozenset(
    {
        "source_m52_commit_sha",
        "source_m53_commit_sha",
        "source_output_directory",
        "part_id",
        "region_id",
        "entry_id",
        "exit_id",
        "seed",
    }
)


def _json_bytes(payload: Mapping[str, object]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _array_record(value: np.ndarray) -> dict[str, object]:
    array = np.asarray(value)
    return {
        "dtype": array.dtype.str,
        "dtype_name": str(array.dtype),
        "shape": list(array.shape),
        "sha256": array_sha256(array),
    }


def _file_record(path: Path) -> dict[str, object]:
    return {"size_bytes": path.stat().st_size, "sha256": file_hash(path)}


def compute_archive_hash(file_records: Mapping[str, Mapping[str, object]]) -> str:
    """Hash canonical content-file records; integrity.json is not self-hashed."""

    normalized = {
        str(name): {
            "sha256": str(record["sha256"]).lower(),
            "size_bytes": int(record["size_bytes"]),
        }
        for name, record in sorted(file_records.items())
    }
    return hashlib.sha256(_json_bytes({"content_files": normalized})).hexdigest()


def _combined_plan_hash(trajectory: Mapping[str, np.ndarray]) -> str:
    named = {
        "absolute_joint_targets_sha256": array_sha256(
            trajectory["absolute_joint_target"]
        ),
        "timestamps_sha256": array_sha256(trajectory["timestamps"]),
        "step_dt_sha256": array_sha256(trajectory["step_dt"]),
        "diagnostic_phase_sha256": array_sha256(trajectory["diagnostic_phase"]),
        "spray_request_sha256": array_sha256(trajectory["spray_request"]),
    }
    digest = hashlib.sha256()
    for name in sorted(named):
        digest.update(name.encode("ascii"))
        digest.update(named[name].encode("ascii"))
    return digest.hexdigest()


def _validate_trajectory_arrays(
    values: Mapping[str, np.ndarray],
    *,
    contract: ExecutionReplayContract | None = None,
) -> dict[str, np.ndarray]:
    required = frozenset((*_TRAJECTORY_DTYPES, "diagnostic_phase"))
    missing = sorted(required - set(values))
    extra = sorted(set(values) - required)
    if missing or extra:
        raise ValueError(
            f"diagnostic trajectory array set mismatch: missing={missing} extra={extra}"
        )
    arrays = {name: np.asarray(values[name]) for name in required}
    lengths = {len(value) for value in arrays.values()}
    if len(lengths) != 1 or not lengths or next(iter(lengths)) <= 0:
        raise ValueError("diagnostic trajectory arrays must share a positive step count")
    count = next(iter(lengths))
    for name, expected in _TRAJECTORY_DTYPES.items():
        if arrays[name].dtype != expected:
            raise ValueError(
                f"{name} dtype mismatch: expected={expected} actual={arrays[name].dtype}"
            )
    phase = arrays["diagnostic_phase"]
    if phase.dtype.kind not in {"U", "S"} or phase.ndim != 1:
        raise ValueError("diagnostic_phase must be a non-object string vector")
    for name in _VECTOR5:
        if arrays[name].shape != (count, 5):
            raise ValueError(f"{name} must have shape [N,5]")
    for name in _VECTOR3:
        if arrays[name].shape != (count, 3):
            raise ValueError(f"{name} must have shape [N,3]")
    for name in _SCALAR:
        if arrays[name].shape != (count,):
            raise ValueError(f"{name} must have shape [N]")
    for name, array in arrays.items():
        if array.dtype.kind == "f" and not np.isfinite(array).all():
            raise ValueError(f"{name} contains NaN or Inf")
    if np.any(arrays["affected_cell_count"] < 0):
        raise ValueError("affected_cell_count must be non-negative")
    if np.any(arrays["step_dt"] <= 0.0):
        raise ValueError("step_dt must be positive")
    if np.any(np.diff(arrays["timestamps"]) < 0.0):
        raise ValueError("timestamps must be monotonic")
    phases = {str(value) for value in phase.tolist()}
    if not phases.issubset(_ALLOWED_PHASES) or "spray_line" not in phases:
        raise ValueError(f"unsupported diagnostic phases: {sorted(phases)}")
    if np.any(arrays["spray_effective"] & ~arrays["spray_enabled"]):
        raise ValueError("spray_effective cannot be true when spray_enabled is false")
    for name in ("expected_spray_axis", "actual_spray_axis"):
        norms = np.linalg.norm(arrays[name].astype(np.float64), axis=1)
        if not np.allclose(norms, 1.0, atol=1.0e-4, rtol=0.0):
            raise ValueError(f"{name} must be normalized")
    if contract is not None:
        checks = {
            "absolute_joint_target": contract.absolute_joint_target_hash,
            "timestamps": contract.timestamps_hash,
            "diagnostic_phase": contract.phase_hash,
            "spray_request": contract.spray_request_hash,
            "step_dt": contract.step_dt_hash,
        }
        for name, expected in checks.items():
            actual = array_sha256(arrays[name])
            if actual != expected:
                raise ValueError(f"execution contract plan hash mismatch: {name}")
        if _combined_plan_hash(arrays) != contract.plan_combined_hash:
            raise ValueError("execution contract combined plan hash mismatch")
    # Copies sever memory maps/live views and preserve source dtype exactly.
    return {name: np.ascontiguousarray(value).copy() for name, value in arrays.items()}


def _validate_thickness(value: np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != np.dtype(np.float32):
        raise ValueError(f"{name} must use float32")
    if array.ndim not in (1, 2) or array.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D or 2D grid")
    if not np.isfinite(array).all() or np.any(array < 0.0):
        raise ValueError(f"{name} must contain finite non-negative values")
    return np.ascontiguousarray(array).copy()


@dataclass(frozen=True)
class LoadedDiagnosticReplayArchive:
    directory: Path
    manifest: dict[str, object]
    execution_contract: ExecutionReplayContract
    trajectory: dict[str, np.ndarray]
    thickness_online: np.ndarray
    thickness_offline_exact: np.ndarray
    metrics: dict[str, object]
    validation: dict[str, object]
    integrity: dict[str, object]

    @property
    def archive_hash(self) -> str:
        return str(self.integrity["archive_hash"])

    def require_global_planning(self) -> None:
        raise ValueError(
            "diagnostic_partial_straight_line archives are explicitly ineligible "
            "for global planning"
        )

    def require_physical_replay(
        self,
        *,
        expected_execution_contract: ExecutionReplayContract | None = None,
        verify_robot_usd: bool = True,
    ) -> None:
        if self.manifest.get("eligible_for_physical_replay") is not True:
            raise ValueError("diagnostic archive is not eligible for physical replay")
        if self.manifest.get("eligible_for_global_planning") is not False:
            raise ValueError("diagnostic replay archive global-planning flag is unsafe")
        if self.manifest.get("full_region_candidate") is not False:
            raise ValueError("diagnostic replay archive cannot be a full-region candidate")
        require_tcp_frame_physical_replay(self.manifest)
        require_matching_tcp_frame_contracts(
            {
                "tcp_frame_schema_version": TCP_FRAME_SCHEMA_VERSION,
                "tcp_frame_contract_hash": TCP_FRAME_CONTRACT_HASH,
            },
            self.manifest,
        )
        require_deposition_model_exact_replay(self.manifest)
        require_matching_deposition_model_contracts(
            {
                "deposition_model_schema_version": DEPOSITION_MODEL_SCHEMA_VERSION,
                "deposition_model_contract_hash": DEPOSITION_MODEL_CONTRACT_HASH,
            },
            self.manifest,
        )
        require_execution_physical_replay(
            self.manifest,
            expected=expected_execution_contract,
        )
        if expected_execution_contract is not None:
            require_matching_execution_replay_contracts(
                expected_execution_contract,
                self.execution_contract,
            )
        if verify_robot_usd:
            usd = Path(self.execution_contract.robot_usd_canonical_path)
            if not usd.is_file():
                raise ValueError(f"replay robot USD is missing: {usd}")
            if file_hash(usd).lower() != self.execution_contract.robot_usd_sha256:
                raise ValueError("replay robot USD hash mismatch")


class DiagnosticReplayArchiveWriter:
    """Write a new diagnostic replay archive exactly once."""

    def __init__(
        self,
        output_directory: str | Path,
        execution_contract: ExecutionReplayContract,
    ) -> None:
        self.output_directory = Path(output_directory)
        self.execution_contract = execution_contract

    def write(
        self,
        *,
        trajectory: Mapping[str, np.ndarray],
        thickness_online: np.ndarray,
        thickness_offline_exact: np.ndarray,
        metrics: Mapping[str, object],
        validation: Mapping[str, object],
        provenance: Mapping[str, object],
    ) -> Path:
        if self.output_directory.exists():
            raise FileExistsError(
                f"diagnostic replay archive already exists: {self.output_directory}"
            )
        missing = sorted(_REQUIRED_PROVENANCE - set(provenance))
        if missing:
            raise ValueError(f"diagnostic replay provenance is missing: {missing}")
        arrays = _validate_trajectory_arrays(
            trajectory, contract=self.execution_contract
        )
        online = _validate_thickness(thickness_online, name="thickness_online")
        offline = _validate_thickness(
            thickness_offline_exact, name="thickness_offline_exact"
        )
        if online.shape != offline.shape:
            raise ValueError("online and offline thickness shapes disagree")
        self.output_directory.parent.mkdir(parents=True, exist_ok=True)
        staging = self.output_directory.with_name(
            f".{self.output_directory.name}.tmp-{uuid.uuid4().hex}"
        )
        staging.mkdir()
        try:
            manifest = self._manifest(arrays, online, offline, provenance)
            _write_json(staging / "manifest.json", manifest)
            np.savez_compressed(staging / "trajectory.npz", **arrays)
            np.save(staging / "thickness_online.npy", online, allow_pickle=False)
            np.save(
                staging / "thickness_offline_exact.npy",
                offline,
                allow_pickle=False,
            )
            _write_json(staging / "metrics.json", dict(metrics))
            _write_json(staging / "validation.json", dict(validation))
            records = {
                name: _file_record(staging / name) for name in _CONTENT_FILES
            }
            integrity = {
                "integrity_schema_version": (
                    DIAGNOSTIC_REPLAY_INTEGRITY_SCHEMA_VERSION
                ),
                "content_files": records,
                "archive_hash": compute_archive_hash(records),
            }
            _write_json(staging / "integrity.json", integrity)
            os.replace(staging, self.output_directory)
        except Exception:
            if staging.exists():
                shutil.rmtree(staging)
            raise
        return self.output_directory

    def _manifest(
        self,
        arrays: Mapping[str, np.ndarray],
        online: np.ndarray,
        offline: np.ndarray,
        provenance: Mapping[str, object],
    ) -> dict[str, object]:
        reserved = {
            "archive_schema_version",
            "candidate_kind",
            "artifact_kind",
            "full_region_candidate",
            "eligible_for_global_planning",
            "eligible_for_physical_replay",
            "validation_scope",
            "execution_replay_contract",
            "execution_replay_contract_schema_version",
            "execution_replay_contract_hash",
            "tcp_frame_schema_version",
            "tcp_frame_contract_hash",
            "deposition_model_schema_version",
            "deposition_model_contract_hash",
            "files",
            "arrays",
        }
        overlap = reserved & set(provenance)
        if overlap:
            raise ValueError(f"provenance attempts to override reserved fields: {sorted(overlap)}")
        contract = self.execution_contract
        return {
            "archive_schema_version": DIAGNOSTIC_REPLAY_ARCHIVE_SCHEMA_VERSION,
            "candidate_kind": DIAGNOSTIC_REPLAY_CANDIDATE_KIND,
            "artifact_kind": DIAGNOSTIC_REPLAY_ARTIFACT_KIND,
            "full_region_candidate": False,
            "eligible_for_global_planning": False,
            "eligible_for_physical_replay": True,
            "validation_scope": DIAGNOSTIC_REPLAY_VALIDATION_SCOPE,
            **dict(provenance),
            "tcp_frame_schema_version": contract.tcp_frame_schema_version,
            "tcp_frame_contract_hash": contract.tcp_frame_contract_hash,
            "deposition_model_schema_version": (
                contract.deposition_model_schema_version
            ),
            "deposition_model_contract_hash": (
                contract.deposition_model_contract_hash
            ),
            **contract.archive_metadata(),
            "execution_replay_contract": contract.canonical_payload(),
            "robot_usd_sha256": contract.robot_usd_sha256,
            "region_archive_hash": contract.region_archive_hash,
            "control_mode": contract.control_mode,
            "physics_dt_s": contract.physics_dt_s,
            "control_decimation": contract.control_decimation,
            "control_dt_s": contract.control_dt_s,
            "simulation_device": contract.simulation_device,
            "link5_body_index": contract.link5_body_index,
            "reset_joint_position": list(contract.reset_joint_position),
            "reset_joint_velocity": list(contract.reset_joint_velocity),
            "reset_tcp_position_world": list(contract.reset_tcp_position_world),
            "reset_spray_axis_world": list(contract.reset_spray_axis_world),
            "files": {
                "trajectory": "trajectory.npz",
                "thickness_online": "thickness_online.npy",
                "thickness_offline_exact": "thickness_offline_exact.npy",
                "metrics": "metrics.json",
                "validation": "validation.json",
                "integrity": "integrity.json",
            },
            "arrays": {
                **{name: _array_record(value) for name, value in arrays.items()},
                "thickness_online": _array_record(online),
                "thickness_offline_exact": _array_record(offline),
            },
        }


class DiagnosticReplayArchiveLoader:
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    def load(self) -> LoadedDiagnosticReplayArchive:
        integrity = self._verify_file_integrity()
        manifest = json.loads(
            (self.directory / "manifest.json").read_text(encoding="utf-8")
        )
        if manifest.get("archive_schema_version") != (
            DIAGNOSTIC_REPLAY_ARCHIVE_SCHEMA_VERSION
        ):
            raise ValueError("unsupported or legacy diagnostic replay archive")
        if manifest.get("candidate_kind") != DIAGNOSTIC_REPLAY_CANDIDATE_KIND:
            raise ValueError("diagnostic replay candidate_kind mismatch")
        if manifest.get("artifact_kind") != DIAGNOSTIC_REPLAY_ARTIFACT_KIND:
            raise ValueError("diagnostic replay artifact_kind mismatch")
        payload = manifest.get("execution_replay_contract")
        if not isinstance(payload, Mapping):
            raise ValueError(
                "execution_replay_legacy_unspecified archives cannot enter physical replay"
            )
        contract = ExecutionReplayContract.from_canonical_payload(payload)
        declared = str(manifest.get("execution_replay_contract_hash", ""))
        if declared != contract.contract_hash:
            raise ValueError("stored execution replay contract hash mismatch")
        embedded_checks = {
            "tcp_frame_schema_version": contract.tcp_frame_schema_version,
            "tcp_frame_contract_hash": contract.tcp_frame_contract_hash,
            "deposition_model_schema_version": (
                contract.deposition_model_schema_version
            ),
            "deposition_model_contract_hash": (
                contract.deposition_model_contract_hash
            ),
            "region_archive_hash": contract.region_archive_hash,
            "robot_usd_sha256": contract.robot_usd_sha256,
            "link5_body_index": contract.link5_body_index,
        }
        for name, expected in embedded_checks.items():
            if manifest.get(name) != expected:
                raise ValueError(
                    f"manifest/execution contract field mismatch: {name}"
                )
        with np.load(self.directory / "trajectory.npz", allow_pickle=False) as archive:
            trajectory = _validate_trajectory_arrays(
                {name: archive[name] for name in archive.files},
                contract=contract,
            )
        online = _validate_thickness(
            np.load(self.directory / "thickness_online.npy", allow_pickle=False),
            name="thickness_online",
        )
        offline = _validate_thickness(
            np.load(
                self.directory / "thickness_offline_exact.npy", allow_pickle=False
            ),
            name="thickness_offline_exact",
        )
        if online.shape != offline.shape:
            raise ValueError("online and offline thickness shapes disagree")
        stored_arrays = manifest.get("arrays")
        if not isinstance(stored_arrays, Mapping):
            raise ValueError("diagnostic replay manifest lacks array integrity records")
        current_arrays = {
            **trajectory,
            "thickness_online": online,
            "thickness_offline_exact": offline,
        }
        if set(stored_arrays) != set(current_arrays):
            raise ValueError("diagnostic replay manifest array set mismatch")
        for name, array in current_arrays.items():
            if stored_arrays[name] != _array_record(array):
                raise ValueError(f"diagnostic replay array integrity mismatch: {name}")
        metrics = json.loads(
            (self.directory / "metrics.json").read_text(encoding="utf-8")
        )
        validation = json.loads(
            (self.directory / "validation.json").read_text(encoding="utf-8")
        )
        return LoadedDiagnosticReplayArchive(
            directory=self.directory,
            manifest=manifest,
            execution_contract=contract,
            trajectory=trajectory,
            thickness_online=online,
            thickness_offline_exact=offline,
            metrics=metrics,
            validation=validation,
            integrity=integrity,
        )

    def load_for_global_planning(self) -> LoadedDiagnosticReplayArchive:
        raise ValueError(
            "diagnostic_partial_straight_line archives are explicitly ineligible "
            "for global planning"
        )

    def load_for_physical_replay(
        self,
        *,
        expected_execution_contract: ExecutionReplayContract | None = None,
        verify_robot_usd: bool = True,
    ) -> LoadedDiagnosticReplayArchive:
        loaded = self.load()
        loaded.require_physical_replay(
            expected_execution_contract=expected_execution_contract,
            verify_robot_usd=verify_robot_usd,
        )
        return loaded

    def _verify_file_integrity(self) -> dict[str, object]:
        if not self.directory.is_dir():
            raise FileNotFoundError(f"diagnostic replay archive not found: {self.directory}")
        actual_files = {
            path.name for path in self.directory.iterdir() if path.is_file()
        }
        if actual_files != _ALL_FILES:
            raise ValueError(
                "diagnostic replay archive file set mismatch: "
                f"expected={sorted(_ALL_FILES)} actual={sorted(actual_files)}"
            )
        integrity = json.loads(
            (self.directory / "integrity.json").read_text(encoding="utf-8")
        )
        if integrity.get("integrity_schema_version") != (
            DIAGNOSTIC_REPLAY_INTEGRITY_SCHEMA_VERSION
        ):
            raise ValueError("unsupported diagnostic replay integrity schema")
        records = integrity.get("content_files")
        if not isinstance(records, Mapping) or set(records) != set(_CONTENT_FILES):
            raise ValueError("diagnostic replay integrity file set mismatch")
        for name in _CONTENT_FILES:
            if records[name] != _file_record(self.directory / name):
                raise ValueError(f"diagnostic replay file integrity mismatch: {name}")
        expected_hash = compute_archive_hash(records)
        if str(integrity.get("archive_hash", "")) != expected_hash:
            raise ValueError("diagnostic replay archive hash mismatch")
        return dict(integrity)


def load_diagnostic_replay_archive(
    directory: str | Path,
    *,
    expected_execution_contract: ExecutionReplayContract | None = None,
    require_physical_replay: bool = False,
    verify_robot_usd: bool = True,
) -> LoadedDiagnosticReplayArchive:
    """Load and optionally perform all physical replay compatibility checks."""

    loader = DiagnosticReplayArchiveLoader(directory)
    if require_physical_replay:
        return loader.load_for_physical_replay(
            expected_execution_contract=expected_execution_contract,
            verify_robot_usd=verify_robot_usd,
        )
    return loader.load()
